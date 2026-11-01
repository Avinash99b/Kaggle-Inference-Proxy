"""
tests/test_account_deletion_persistence.py
================================================================================
Regression tests for Issue 1: deleted Kaggle accounts must never be
resurrected, and disabled accounts must never be silently re-enabled.

Root cause under test: ``AccountRepository.migrate_legacy_accounts_if_needed``
re-added every username found in the static legacy config
(``config.accounts``) that was missing from Redis on *every* orchestrator
startup. Deleting an account only removed it from Redis, so the next restart
re-imported it -- as enabled, because the static config has no ``enabled`` key.

The fix introduces a persistent "accounts initialized" marker in Redis and
makes Redis authoritative once initialized, so:
  * the legacy static config is migrated exactly once (fresh Redis),
  * an intentionally-empty Redis account list counts as initialized,
  * a stale local state file cannot resurrect a deleted account while Redis is
    available,
  * with Redis unavailable the local disk state (which records deletions) wins
    over the static in-memory legacy list.
"""

import json
import os
import sys
import tempfile
import unittest

# Ensure paths for imports (mirrors the other orchestrator tests).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from Orchestrator.accounts import AccountRepository  # noqa: E402
from Orchestrator.config import AccountState, REDIS_KEY_SUFFIX  # noqa: E402
from Orchestrator.state import RedisStore, StateManager  # noqa: E402


class RecordingFakeRedis:
    """In-memory Redis simulator that records the kwargs of every ``set``."""

    def __init__(self):
        self.data = {}
        self.set_kwargs = {}

    def ping(self):
        return True

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, **kwargs):
        self.data[key] = value
        self.set_kwargs[key] = kwargs
        return True

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def close(self):
        pass


class AccountPersistenceTestBase(unittest.TestCase):
    def setUp(self):
        self.fake_redis = RecordingFakeRedis()
        self.redis_store = RedisStore()
        self.redis_store._client = self.fake_redis
        self.redis_store._disabled = False
        self.repo = AccountRepository(self.redis_store)

    def _stored_accounts(self):
        raw = self.fake_redis.get("account_creds")
        return json.loads(raw) if raw is not None else None


class TestDeletedAccountNotResurrected(AccountPersistenceTestBase):
    def test_deleted_account_not_resurrected_across_restart(self):
        """After deletion, a restart must not re-import the account from the static legacy config."""
        legacy = [
            {"username": "keep_user", "kaggle_api_token": "KGAT_keep"},
            {"username": "delete_user", "kaggle_api_token": "KGAT_delete"},
        ]

        # First startup seeds Redis from legacy config.
        restored = self.repo.restore_and_sync(legacy_accounts_config=legacy)
        self.assertEqual(set(restored), {"keep_user", "delete_user"})

        # User deletes one account (redis + local state are updated).
        self.assertTrue(self.repo.delete_account("delete_user", restored))
        self.assertNotIn("delete_user", restored)

        # Orchestrator restarts: same repo/Redis, static config still lists the
        # deleted account. It must NOT come back.
        restarted_repo = AccountRepository(self.redis_store)
        restarted = restarted_repo.restore_and_sync(legacy_accounts_config=legacy)
        self.assertEqual(set(restarted), {"keep_user"})
        self.assertEqual([a["username"] for a in self._stored_accounts()], ["keep_user"])

    def test_deleted_account_not_resurrected_after_cache_expiry(self):
        """Clearing the quota cache must not let a deleted account return."""
        legacy = [{"username": "cached_user", "kaggle_api_token": "KGAT_cached"}]
        restored = self.repo.restore_and_sync(legacy_accounts_config=legacy)
        self.repo.delete_account("cached_user", restored)

        # Simulate cache/key expiry for the deleted account's quota.
        self.fake_redis.data.pop(self.redis_store.quota_key("cached_user"), None)

        restarted = AccountRepository(self.redis_store).restore_and_sync(
            legacy_accounts_config=legacy
        )
        self.assertEqual(restarted, {})

    def test_stale_local_fallback_cannot_resurrect_deleted_account(self):
        """Redis (authoritative) wins over a stale local state file that still has the account."""
        legacy = [
            {"username": "a_user", "kaggle_api_token": "KGAT_a"},
            {"username": "b_user", "kaggle_api_token": "KGAT_b"},
        ]
        restored = self.repo.restore_and_sync(legacy_accounts_config=legacy)
        self.repo.delete_account("b_user", restored)

        # Stale local disk state still contains b_user (e.g. an old snapshot).
        stale_fallback = {
            "a_user": AccountState(username="a_user", kaggle_api_token="KGAT_a"),
            "b_user": AccountState(username="b_user", kaggle_api_token="KGAT_b"),
        }
        restarted = AccountRepository(self.redis_store).restore_and_sync(
            fallback_accounts=stale_fallback,
            legacy_accounts_config=legacy,
        )
        self.assertEqual(set(restarted), {"a_user"})

    def test_reconciliation_never_readds_missing_legacy_account(self):
        """Direct calls to the migration helper are also idempotent after initialization."""
        legacy = [{"username": "gone_user", "kaggle_api_token": "KGAT_gone"}]
        self.repo.restore_and_sync(legacy_accounts_config=legacy)

        accounts = {"gone_user": AccountState(username="gone_user", kaggle_api_token="KGAT_gone")}
        self.repo.delete_account("gone_user", accounts)

        # A background "sync" that still passes the static config must not re-add it.
        result = self.repo.migrate_legacy_accounts_if_needed(legacy, None)
        self.assertEqual(result, [])


class TestDisabledStatePreserved(AccountPersistenceTestBase):
    def test_disabled_account_stays_disabled_after_restart(self):
        legacy = [
            {"username": "on_user", "kaggle_api_token": "KGAT_on", "enabled": True},
            {"username": "off_user", "kaggle_api_token": "KGAT_off", "enabled": False},
        ]
        restored = self.repo.restore_and_sync(legacy_accounts_config=legacy)
        self.assertFalse(restored["off_user"].enabled)

        restarted = AccountRepository(self.redis_store).restore_and_sync(
            legacy_accounts_config=legacy
        )
        self.assertFalse(restarted["off_user"].enabled)
        self.assertTrue(restarted["on_user"].enabled)

    def test_fresh_migration_preserves_enabled_flag_from_source(self):
        """When migration does run (fresh Redis), the source ``enabled`` value is honored."""
        legacy = [
            {"username": "disabled_src", "kaggle_api_token": "KGAT_d", "enabled": False},
            {"username": "default_src", "kaggle_api_token": "KGAT_x"},
        ]
        migrated = self.repo.migrate_legacy_accounts_if_needed(legacy, None)
        by_name = {a["username"]: a for a in migrated}
        self.assertFalse(by_name["disabled_src"]["enabled"])
        # Missing ``enabled`` defaults to True (historical behavior).
        self.assertTrue(by_name["default_src"]["enabled"])

    def test_update_disabled_then_restart_stays_disabled(self):
        restored = self.repo.restore_and_sync()
        self.repo.add_account(
            {"username": "toggle_user", "kaggle_api_token": "KGAT_t"}, restored
        )
        self.repo.update_account("toggle_user", {"enabled": False}, restored)

        restarted = AccountRepository(self.redis_store).restore_and_sync()
        self.assertFalse(restarted["toggle_user"].enabled)


class TestInitializationMarker(AccountPersistenceTestBase):
    def test_first_time_migration_imports_legacy_accounts(self):
        legacy = [{"username": "first_user", "kaggle_api_token": "KGAT_first"}]
        restored = self.repo.restore_and_sync(legacy_accounts_config=legacy)
        self.assertIn("first_user", restored)
        self.assertTrue(self.redis_store.accounts_initialized())
        self.assertIsNotNone(self._stored_accounts())

    def test_empty_redis_list_is_treated_as_initialized(self):
        """Deleting every account persists an empty list; that is not 'never initialized'."""
        legacy = [
            {"username": "u1", "kaggle_api_token": "KGAT_1"},
            {"username": "u2", "kaggle_api_token": "KGAT_2"},
        ]
        restored = self.repo.restore_and_sync(legacy_accounts_config=legacy)
        self.repo.delete_account("u1", restored)
        self.repo.delete_account("u2", restored)
        self.assertEqual(self._stored_accounts(), [])
        self.assertTrue(self.redis_store.accounts_initialized())

        restarted = AccountRepository(self.redis_store).restore_and_sync(
            legacy_accounts_config=legacy
        )
        self.assertEqual(restarted, {})
        self.assertEqual(self._stored_accounts(), [])

    def test_load_from_redis_distinguishes_empty_from_uninitialized(self):
        self.assertIsNone(self.repo.load_from_redis())
        accounts = {}
        self.repo.add_account({"username": "solo", "kaggle_api_token": "KGAT_s"}, accounts)
        restored = self.repo.restore_and_sync()
        self.assertEqual(set(restored), {"solo"})
        self.repo.delete_account("solo", restored)
        self.assertEqual(self.repo.load_from_redis(), [])

    def test_marker_key_has_no_ttl_and_uses_suffix(self):
        self.repo.restore_and_sync(legacy_accounts_config=[{"username": "m_user"}])
        marker_key = self.redis_store.accounts_initialized_key()
        self.assertEqual(marker_key, f"orchestrator-accounts-initialized-{REDIS_KEY_SUFFIX}")
        self.assertIn(marker_key, self.fake_redis.data)
        self.assertNotIn("ex", self.fake_redis.set_kwargs.get(marker_key, {}))
        # The accounts key is also written without a TTL.
        self.assertNotIn("ex", self.fake_redis.set_kwargs.get(self.redis_store.accounts_key(), {}))

    def test_marker_survives_redis_being_reconstructed(self):
        """The marker lives in Redis, so a fresh repository instance still sees it."""
        self.repo.restore_and_sync(legacy_accounts_config=[{"username": "persisted_user"}])
        self.assertTrue(self.redis_store.accounts_initialized())
        # New repository, same underlying Redis.
        new_repo = AccountRepository(self.redis_store)
        self.assertTrue(new_repo.redis.accounts_initialized())

    def test_initialized_marker_without_accounts_key_is_authoritative_empty(self):
        """Marker present but accounts key missing must not fall back to stale local state."""
        self.redis_store.mark_accounts_initialized()
        self.redis_store.delete(self.redis_store.accounts_key())
        self.redis_store.delete("account_creds")
        self.assertEqual(self.repo.load_from_redis(), [])

        stale_fallback = {"ghost": AccountState(username="ghost", kaggle_api_token="KGAT_ghost")}
        restored = AccountRepository(self.redis_store).restore_and_sync(
            fallback_accounts=stale_fallback,
            legacy_accounts_config=[{"username": "ghost", "kaggle_api_token": "KGAT_ghost"}],
        )
        self.assertEqual(restored, {})


class TestRedisUnavailableFallback(AccountPersistenceTestBase):
    def test_local_state_wins_when_redis_unavailable(self):
        """With Redis down, the local disk state (reflecting deletions) wins over static config."""
        fallback = {
            "kept_user": AccountState(username="kept_user", kaggle_api_token="KGAT_kept"),
        }
        legacy = [
            {"username": "kept_user", "kaggle_api_token": "KGAT_kept"},
            {"username": "deleted_user", "kaggle_api_token": "KGAT_deleted"},
        ]

        offline_repo = AccountRepository(redis_store=None)
        restored = offline_repo.restore_and_sync(
            fallback_accounts=fallback,
            legacy_accounts_config=legacy,
        )
        self.assertEqual(set(restored), {"kept_user"})

    def test_legacy_used_when_redis_unavailable_and_no_local_state(self):
        """Explicit legacy import still works when there is neither Redis nor local state."""
        legacy = [{"username": "legacy_only", "kaggle_api_token": "KGAT_legacy"}]
        offline_repo = AccountRepository(redis_store=None)
        restored = offline_repo.restore_and_sync(
            fallback_accounts=None,
            legacy_accounts_config=legacy,
        )
        self.assertEqual(set(restored), {"legacy_only"})

    def test_empty_local_state_does_not_import_legacy_when_redis_unavailable(self):
        """A present-but-empty local state means all accounts were deleted: no resurrection."""
        legacy = [
            {"username": "deleted_user", "kaggle_api_token": "KGAT_deleted"},
            {"username": "other_user", "kaggle_api_token": "KGAT_other"},
        ]
        offline_repo = AccountRepository(redis_store=None)

        # {} is NOT the same as None: the state file exists but is empty.
        restored = offline_repo.restore_and_sync(
            fallback_accounts={},
            legacy_accounts_config=legacy,
        )
        self.assertEqual(restored, {})

    def test_empty_local_state_with_no_legacy_is_empty(self):
        """Sanity: empty local state + no legacy config yields an empty account set."""
        offline_repo = AccountRepository(redis_store=None)
        restored = offline_repo.restore_and_sync(
            fallback_accounts={},
            legacy_accounts_config=None,
        )
        self.assertEqual(restored, {})


class TestExplicitCreationStillWorks(AccountPersistenceTestBase):
    def test_added_account_survives_restart_not_duplicated(self):
        restored = self.repo.restore_and_sync()
        self.repo.add_account(
            {"username": "gui_user", "kaggle_api_token": "KGAT_gui"}, restored
        )

        # Restart with a legacy config that ALSO mentions gui_user with a
        # different token: the explicit GUI account must win and must not be
        # duplicated or overwritten.
        legacy = [{"username": "gui_user", "kaggle_api_token": "KGAT_stale"}]
        restarted = AccountRepository(self.redis_store).restore_and_sync(
            legacy_accounts_config=legacy
        )
        self.assertEqual(set(restarted), {"gui_user"})
        self.assertEqual(restarted["gui_user"].kaggle_api_token, "KGAT_gui")
        usernames = [a["username"] for a in self._stored_accounts()]
        self.assertEqual(usernames.count("gui_user"), 1)

    def test_add_after_intentional_empty_state_still_works(self):
        """Explicit creation must work even after the store was initialized empty."""
        restored = self.repo.restore_and_sync()
        self.repo.add_account({"username": "temp", "kaggle_api_token": "KGAT_t"}, restored)
        self.repo.delete_account("temp", restored)
        self.assertEqual(self._stored_accounts(), [])

        # Now add a new account explicitly and confirm it persists across restart.
        fresh = self.repo.restore_and_sync()
        self.repo.add_account({"username": "new_user", "kaggle_api_token": "KGAT_n"}, fresh)
        restarted = AccountRepository(self.redis_store).restore_and_sync()
        self.assertEqual(set(restarted), {"new_user"})


class TestStartupSignatureCompatibility(unittest.TestCase):
    """The worker_pool startup call must keep working with the same signature."""

    def test_keyword_call_compatible(self):
        fake = RecordingFakeRedis()
        store = RedisStore()
        store._client = fake
        store._disabled = False
        repo = AccountRepository(store)

        accounts = repo.restore_and_sync(
            fallback_accounts=None,
            legacy_accounts_config=[{"username": "kw_user", "kaggle_api_token": "KGAT_kw"}],
        )
        self.assertIn("kw_user", accounts)


class TestStateManagerLocalStateDistinction(unittest.TestCase):
    """StateManager.load must tell 'no state file' (None) from 'empty state' ({})."""

    def test_missing_state_file_yields_none_accounts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = StateManager(os.path.join(tmpdir, "does_not_exist.json"))
            accounts, deployments, settings = manager.load()
            self.assertIsNone(accounts)
            self.assertEqual(deployments, {})
            self.assertEqual(settings, {})

    def test_existing_empty_state_file_yields_empty_dict_accounts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "state.json")
            manager = StateManager(path)
            # Persist an explicitly-empty account set (all accounts deleted).
            manager.save({}, {})
            accounts, deployments, settings = manager.load()
            self.assertEqual(accounts, {})
            self.assertIsNotNone(accounts)
            self.assertEqual(deployments, {})
            self.assertEqual(settings, {})

    def test_empty_local_state_blocks_legacy_import_end_to_end(self):
        """Reproduce the startup wiring: empty local state + Redis down -> no legacy import."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = StateManager(os.path.join(tmpdir, "state.json"))
            manager.save({}, {})  # user deleted every account while Redis was down
            fallback_accounts, _, _ = manager.load()
            self.assertEqual(fallback_accounts, {})

            repo = AccountRepository(redis_store=None)
            restored = repo.restore_and_sync(
                fallback_accounts=fallback_accounts,
                legacy_accounts_config=[{"username": "resurrect_me", "kaggle_api_token": "KGAT_x"}],
            )
            self.assertEqual(restored, {})

    def test_missing_local_state_still_imports_legacy_end_to_end(self):
        """Fresh install: no state file + Redis down -> legacy config still imports."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = StateManager(os.path.join(tmpdir, "state.json"))
            fallback_accounts, _, _ = manager.load()
            self.assertIsNone(fallback_accounts)

            repo = AccountRepository(redis_store=None)
            restored = repo.restore_and_sync(
                fallback_accounts=fallback_accounts,
                legacy_accounts_config=[{"username": "fresh_user", "kaggle_api_token": "KGAT_f"}],
            )
            self.assertEqual(set(restored), {"fresh_user"})


if __name__ == "__main__":
    unittest.main()
