"""
tests/test_config_bootstrap_and_accounts.py
================================================================================
Comprehensive test suite for the Minimal Bootstrap + GUI Runtime Configuration architecture:
1. Minimal bootstrap configuration loading with safe defaults
2. Rejection of startup when required bootstrap secrets are absent
3. Redis-backed account repository CRUD operations
4. Startup account restoration from Redis
5. Startup with empty accounts and GUI-based addition
6. Idempotent legacy configuration migration into Redis
7. Redis failure / offline resilience (accounts never erased)
8. Runtime settings persistence and hot reload
9. Credential masking and secret security (no raw passwords/tokens exposed)
10. Proxy server runtime settings persistence and hot reload
11. FastAPI settings & accounts endpoints and authorization enforcement
"""

import asyncio
import base64
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from unittest.mock import MagicMock, patch

# Ensure paths for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Orchestrator")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../Proxy-Server")))

from fastapi.testclient import TestClient

from Orchestrator.config import (
    AccountState,
    OrchestratorBootstrapConfig,
    OrchestratorConfig,
    OrchestratorRuntimeSettings,
    load_orchestrator_config,
)
from Orchestrator.accounts import (
    AccountRepository,
    account_to_safe_dict,
    mask_secret,
)
from Orchestrator.state import RedisStore, StateManager
from Orchestrator.worker_pool import Orchestrator
from Orchestrator.server import create_app

import proxy_config


class FakeRedisClient:
    """In-memory Redis client simulator for testing."""

    def __init__(self):
        self.data = {}

    def ping(self):
        return True

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, **kwargs):
        self.data[key] = value
        return True

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def close(self):
        pass


class TestBootstrapConfiguration(unittest.TestCase):
    """Test minimal bootstrap config loading and failure modes."""

    def test_minimal_bootstrap_config_loads_with_defaults(self):
        """Minimal config with only required secrets should start with all defaults populated."""
        minimal_payload = {
            "proxy_url": "http://127.0.0.1:8000",
            "proxy_shared_secret": "test-proxy-secret",
            "orchestrator_api_shared_secret": "test-api-secret",
        }
        encoded = base64.b64encode(json.dumps(minimal_payload).encode()).decode()

        with patch.dict(os.environ, {"ORCHESTRATOR_CONFIG": encoded}, clear=True):
            cfg = load_orchestrator_config()
            self.assertEqual(cfg.proxy_url, "http://127.0.0.1:8000")
            self.assertEqual(cfg.proxy_shared_secret, "test-proxy-secret")
            self.assertEqual(cfg.orchestrator_api_shared_secret, "test-api-secret")
            # Operational settings default safely
            self.assertEqual(cfg.orchestrator_port, 5000)
            self.assertEqual(cfg.accounts, [])
            self.assertIsNone(cfg.hf_token)
            self.assertEqual(cfg.quota_refresh_interval_minutes, 10.0)
            self.assertEqual(cfg.deployment_status_check_interval_seconds, 30)
            self.assertEqual(cfg.machine_shape, "NvidiaTeslaT4")
            self.assertFalse(cfg.enable_tpu)
            self.assertEqual(cfg.max_deployment_age_hours, 24.0)

    def test_missing_required_secret_fails_startup(self):
        """Refuses to start when orchestrator_api_shared_secret is empty/unset."""
        minimal_payload = {
            "proxy_url": "http://127.0.0.1:8000",
            "proxy_shared_secret": "",
            "orchestrator_api_shared_secret": "",
        }
        encoded = base64.b64encode(json.dumps(minimal_payload).encode()).decode()

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_state = os.path.join(tmpdir, "empty_state.json")
            with patch.dict(os.environ, {"ORCHESTRATOR_CONFIG": encoded}, clear=True):
                orch = Orchestrator()
                orch.state = StateManager(empty_state)
                with self.assertRaises(RuntimeError) as ctx:
                    asyncio.run(orch.startup())
                self.assertIn("orchestrator_api_shared_secret is not set", str(ctx.exception))


class TestAccountRepositoryAndSecurity(unittest.TestCase):
    """Test AccountRepository CRUD, secret masking, and Redis synchronization."""

    def setUp(self):
        self.fake_redis = FakeRedisClient()
        self.redis_store = RedisStore()
        self.redis_store._client = self.fake_redis
        self.redis_store._disabled = False
        self.repo = AccountRepository(self.redis_store)

    def test_secret_masking(self):
        """Secrets must be properly masked and never leaked raw."""
        self.assertEqual(mask_secret(None), "")
        self.assertEqual(mask_secret(""), "")
        self.assertEqual(mask_secret("short"), "••••••••")
        # Long token mask
        masked = mask_secret("KGAT_1234567890abcdef1234567890", show_prefix=5, show_suffix=4)
        self.assertTrue(masked.startswith("KGAT_"))
        self.assertTrue(masked.endswith("7890"))
        self.assertIn("••••", masked)
        self.assertNotIn("abcdef", masked)

    def test_account_to_safe_dict_never_exposes_raw_secrets(self):
        """account_to_safe_dict should include boolean configured flags and masked values only."""
        account = AccountState(
            account_id="kaggle_user_1",
            username="user@example.com",
            password="SuperSecretPassword123!",
            kaggle_username="kaggle_user_1",
            kaggle_api_token="KGAT_abcdef1234567890abcdef123456",
            gpu_quota_total_seconds=108000,
            gpu_quota_used_seconds=1000,
            gpu_quota_remaining_seconds=107000,
            gpu_quota_refresh_time="2026-09-25T00:00:00Z",
            last_quota_update=1700000000.0,
            enabled=True,
        )

        safe = account_to_safe_dict(account)
        self.assertEqual(safe["account_id"], "kaggle_user_1")
        self.assertEqual(safe["username"], "user@example.com")
        self.assertTrue(safe["password_configured"])
        self.assertEqual(safe["masked_password"], "••••••••")
        self.assertNotIn("SuperSecretPassword123!", str(safe))
        self.assertTrue(safe["kaggle_token_configured"])
        self.assertNotIn("abcdef1234567890", safe["masked_kaggle_api_token"])
        self.assertTrue(safe["enabled"])

    def test_account_crud_and_redis_persistence(self):
        """Add, update, and delete accounts with Redis persistence."""
        accounts = {}

        # 1. Add account
        new_acc = self.repo.add_account(
            {
                "username": "user1@example.com",
                "password": "Password1!",
                "kaggle_username": "kaggleuser1",
                "kaggle_api_token": "KGAT_1111111111",
                "enabled": True,
            },
            accounts,
        )
        self.assertEqual(new_acc.account_id, "kaggleuser1")
        self.assertIn("kaggleuser1", accounts)

        # Verify persisted to Redis
        redis_data = self.fake_redis.get("account_creds")
        self.assertIsNotNone(redis_data)
        loaded = json.loads(redis_data)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["account_id"], "kaggleuser1")

        # 2. Update account without changing password
        updated = self.repo.update_account(
            "kaggleuser1",
            {
                "username": "newemail@example.com",
                "password": "__UNCHANGED__",  # Unchanged sentinel
                "kaggle_api_token": "KGAT_2222222222",
                "enabled": False,
            },
            accounts,
        )
        self.assertEqual(updated.username, "newemail@example.com")
        self.assertEqual(updated.password, "Password1!")  # Preserved!
        self.assertEqual(updated.kaggle_api_token, "KGAT_2222222222")
        self.assertFalse(updated.enabled)

        # 3. Delete account
        success = self.repo.delete_account("kaggleuser1", accounts)
        self.assertTrue(success)
        self.assertNotIn("kaggleuser1", accounts)
        redis_after_delete = json.loads(self.fake_redis.get("account_creds"))
        self.assertEqual(len(redis_after_delete), 0)


class TestStartupAccountRestorationAndMigration(unittest.TestCase):
    """Test startup account restoration and idempotent migration."""

    def setUp(self):
        self.fake_redis = FakeRedisClient()
        self.redis_store = RedisStore()
        self.redis_store._client = self.fake_redis
        self.redis_store._disabled = False
        self.repo = AccountRepository(self.redis_store)

    def test_startup_restoration_from_redis(self):
        """Existing accounts in Redis should be automatically restored on startup."""
        stored_accounts = [
            {
                "account_id": "restored_user1",
                "username": "user1@example.com",
                "password": "Password1!",
                "kaggle_username": "restored_user1",
                "kaggle_api_token": "KGAT_token1",
                "enabled": True,
            },
            {
                "account_id": "restored_user2",
                "username": "user2@example.com",
                "password": "Password2!",
                "kaggle_username": "restored_user2",
                "kaggle_api_token": "KGAT_token2",
                "enabled": False,
            },
        ]
        self.fake_redis.set("account_creds", json.dumps(stored_accounts))

        # Startup restore
        restored = self.repo.restore_and_sync()
        self.assertEqual(len(restored), 2)
        self.assertIn("restored_user1", restored)
        self.assertIn("restored_user2", restored)
        self.assertEqual(restored["restored_user1"].username, "user1@example.com")
        self.assertEqual(restored["restored_user1"].password, "Password1!")
        self.assertFalse(restored["restored_user2"].enabled)

    def test_empty_startup_and_add(self):
        """Fresh install with no accounts starts empty; accounts added later persist."""
        restored = self.repo.restore_and_sync()
        self.assertEqual(len(restored), 0)

        # Add account
        self.repo.add_account(
            {
                "username": "fresh@example.com",
                "password": "Pwd",
                "kaggle_username": "fresh_user",
            },
            restored,
        )
        self.assertEqual(len(restored), 1)

        # Simulate restart: new repo reading from same Redis
        new_repo = AccountRepository(self.redis_store)
        restarted = new_repo.restore_and_sync()
        self.assertEqual(len(restarted), 1)
        self.assertEqual(restarted["fresh_user"].username, "fresh@example.com")

    def test_legacy_configuration_migration_idempotent(self):
        """Legacy accounts in static config migrate into Redis without creating duplicates."""
        legacy_accounts = [
            {
                "username": "legacy1@example.com",
                "password": "LegacyPassword1",
                "kaggle_username": "legacy_user1",
                "kaggle_api_token": "KGAT_legacy1",
            },
            {
                "username": "legacy2@example.com",
                "password": "LegacyPassword2",
                "kaggle_username": "legacy_user2",
                "kaggle_api_token": "KGAT_legacy2",
            },
        ]

        # 1. First startup with legacy accounts
        restored_1 = self.repo.restore_and_sync(legacy_accounts_config=legacy_accounts)
        self.assertEqual(len(restored_1), 2)
        self.assertIn("legacy_user1", restored_1)

        # Verify persisted into Redis
        redis_content = json.loads(self.fake_redis.get("account_creds"))
        self.assertEqual(len(redis_content), 2)

        # 2. Second startup (idempotent): running again must not create duplicates
        restored_2 = self.repo.restore_and_sync(legacy_accounts_config=legacy_accounts)
        self.assertEqual(len(restored_2), 2)
        redis_content_2 = json.loads(self.fake_redis.get("account_creds"))
        self.assertEqual(len(redis_content_2), 2)

    def test_redis_temporary_offline_preserves_state(self):
        """When Redis is unavailable, accounts must NOT be erased; fallback state is used."""
        fallback = {
            "offline_user": AccountState(
                account_id="offline_user",
                username="offline@example.com",
                password="OfflinePassword",
                kaggle_username="offline_user",
                kaggle_api_token="KGAT_offline",
            )
        }

        # Offline repo (redis=None)
        offline_repo = AccountRepository(redis_store=None)
        restored = offline_repo.restore_and_sync(fallback_accounts=fallback)
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored["offline_user"].account_id, "offline_user")


class TestRuntimeSettingsAndHotReload(unittest.TestCase):
    """Test Orchestrator & Proxy runtime settings persistence and live hot reloading."""

    def test_orchestrator_settings_hot_reload(self):
        """Updating orchestrator runtime settings modifies running state and persists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "state.json")
            orch = Orchestrator()
            orch.state = StateManager(state_file)
            orch.config = OrchestratorConfig(
                proxy_url="http://127.0.0.1:8000",
                proxy_shared_secret="secret",
                orchestrator_api_shared_secret="secret",
            )
            orch.runtime_settings = OrchestratorRuntimeSettings()

            # Update settings
            asyncio.run(
                orch.update_runtime_settings(
                    {
                        "quota_refresh_interval_minutes": 15.0,
                        "hf_token": "hf_NewCustomToken123456",
                        "machine_shape": "NvidiaTeslaP100",
                        "scheduled_auto_kill_enabled": True,
                        "scheduled_auto_kill_time": "04:30",
                    }
                )
            )

            self.assertEqual(orch.runtime_settings.quota_refresh_interval_minutes, 15.0)
            self.assertEqual(orch.runtime_settings.hf_token, "hf_NewCustomToken123456")
            self.assertEqual(orch.hf.hf_token, "hf_NewCustomToken123456")
            self.assertEqual(orch.config.machine_shape, "NvidiaTeslaP100")
            self.assertTrue(orch.scheduled_auto_kill_enabled)
            self.assertEqual(orch.scheduled_auto_kill_time, "04:30")

            # Check state persistence
            with open(state_file, "r") as f:
                saved = json.load(f)
            self.assertEqual(
                saved["settings"]["runtime_settings"]["quota_refresh_interval_minutes"], 15.0
            )
            self.assertEqual(
                saved["settings"]["runtime_settings"]["machine_shape"], "NvidiaTeslaP100"
            )

    def test_proxy_runtime_settings_hot_reload(self):
        """Updating proxy runtime settings updates CONFIG in memory and persists to file."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Update settings
            new_settings = {
                "request_timeout_seconds": 450,
                "max_queue_size_per_worker": 250,
                "client_api_keys": ["sk-test-key-1", "sk-test-key-2"],
                "websocket": {
                    "heartbeat_interval_seconds": 25,
                    "heartbeat_timeout_seconds": 75,
                },
            }
            res = proxy_config.save_proxy_runtime_settings(new_settings, path=tmp_path)

            self.assertEqual(proxy_config.CONFIG["request_timeout_seconds"], 450)
            self.assertEqual(proxy_config.CONFIG["max_queue_size_per_worker"], 250)
            self.assertEqual(
                proxy_config.CONFIG["client_api_keys"], ["sk-test-key-1", "sk-test-key-2"]
            )
            self.assertEqual(
                proxy_config.CONFIG["websocket"]["heartbeat_interval_seconds"], 25
            )

            # Check disk persistence
            with open(tmp_path, "r") as f:
                disk_data = json.load(f)
            self.assertEqual(disk_data["request_timeout_seconds"], 450)
            self.assertEqual(disk_data["max_queue_size_per_worker"], 250)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestSettingsApiEndpoints(unittest.TestCase):
    """Test FastAPI Settings and Accounts endpoints with auth validation."""

    def setUp(self):
        self.orch = Orchestrator()
        self.orch.config = OrchestratorConfig(
            proxy_url="http://127.0.0.1:8000",
            proxy_shared_secret="test_secret",
            orchestrator_api_shared_secret="admin_secret_123",
        )
        self.fake_redis = FakeRedisClient()
        self.redis_store = RedisStore()
        self.redis_store._client = self.fake_redis
        self.redis_store._disabled = False
        self.orch.sessions.redis = self.redis_store
        self.orch.account_repo = AccountRepository(self.redis_store)
        self.orch.accounts = {}

        self.app = create_app(self.orch)
        self.client = TestClient(self.app)

    def tearDown(self):
        try:
            from Orchestrator.orchestrator import orch
            from Orchestrator.server import set_orchestrator
            set_orchestrator(orch)
        except Exception:
            pass

    def test_unauthorized_access_rejected(self):
        """Endpoints reject requests lacking valid Bearer auth."""
        res = self.client.get("/api/settings/orchestrator")
        self.assertEqual(res.status_code, 401)

        res = self.client.get("/api/settings/orchestrator/accounts")
        self.assertEqual(res.status_code, 401)

        res = self.client.get("/api/settings/proxy")
        self.assertEqual(res.status_code, 401)

    def test_orchestrator_settings_get_and_put(self):
        """Authorized client can fetch and update orchestrator settings."""
        headers = {"Authorization": "Bearer admin_secret_123"}

        # GET
        res = self.client.get("/api/settings/orchestrator", headers=headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("general", data)
        self.assertIn("deployment", data)
        self.assertIn("quotas", data)

        # PUT
        put_res = self.client.put(
            "/api/settings/orchestrator",
            headers=headers,
            json={
                "quota_refresh_interval_minutes": 12.5,
                "session_limit_hours": 9.0,
            },
        )
        self.assertEqual(put_res.status_code, 200)
        put_data = put_res.json()
        self.assertEqual(put_data["quotas"]["quota_refresh_interval_minutes"], 12.5)
        self.assertEqual(put_data["general"]["session_limit_hours"], 9.0)

    def test_account_endpoints_full_lifecycle(self):
        """Test POST /accounts, GET /accounts, PUT /accounts/{id}, DELETE /accounts/{id}."""
        headers = {"Authorization": "Bearer admin_secret_123"}

        # 1. Create account
        post_res = self.client.post(
            "/api/settings/orchestrator/accounts",
            headers=headers,
            json={
                "username": "api_user@example.com",
                "password": "SecretPassword99!",
                "kaggle_username": "api_kaggle_user",
                "kaggle_api_token": "KGAT_api_token_12345678",
                "enabled": True,
            },
        )
        self.assertEqual(post_res.status_code, 200)
        created = post_res.json()["account"]
        self.assertEqual(created["account_id"], "api_kaggle_user")
        self.assertTrue(created["password_configured"])
        self.assertNotIn("SecretPassword99!", str(post_res.json()))

        # 2. List accounts
        get_res = self.client.get("/api/settings/orchestrator/accounts", headers=headers)
        self.assertEqual(get_res.status_code, 200)
        accounts = get_res.json()["accounts"]
        self.assertEqual(len(accounts), 1)
        self.assertEqual(accounts[0]["account_id"], "api_kaggle_user")
        # Ensure password not returned in cleartext
        self.assertNotIn("SecretPassword99!", str(get_res.json()))

        # 3. Update account
        put_res = self.client.put(
            "/api/settings/orchestrator/accounts/api_kaggle_user",
            headers=headers,
            json={
                "username": "updated_api@example.com",
                "password": "__UNCHANGED__",
                "enabled": False,
            },
        )
        self.assertEqual(put_res.status_code, 200)
        updated = put_res.json()["account"]
        self.assertEqual(updated["username"], "updated_api@example.com")
        self.assertFalse(updated["enabled"])

        # 4. Delete account
        del_res = self.client.delete(
            "/api/settings/orchestrator/accounts/api_kaggle_user",
            headers=headers,
        )
        self.assertEqual(del_res.status_code, 200)

        # Verify deletion
        list_after = self.client.get("/api/settings/orchestrator/accounts", headers=headers).json()
        self.assertEqual(len(list_after["accounts"]), 0)


if __name__ == "__main__":
    unittest.main()
