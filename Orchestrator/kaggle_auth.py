"""
kaggle_auth.py

Kaggle authentication, API integration, and Playwright session management:
- KaggleSessionError: Raised for session-auth issues.
- KaggleSessionManager: Headless Playwright storage_state manager for scraping GPU quotas.
- KaggleService: Official Kaggle API client (kernel push/status/delete/list) with lazy per-call auth.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import concurrent.futures
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import logging
import os
import random
import sys
import threading
from typing import Any, Dict, List, Optional, Set
from urllib.parse import unquote

from fastapi import HTTPException

# Alias in sys.modules for dual-import compatibility
if __name__ == "kaggle_auth":
    sys.modules.setdefault("Orchestrator.kaggle_auth", sys.modules["kaggle_auth"])
elif __name__ == "Orchestrator.kaggle_auth":
    sys.modules.setdefault("kaggle_auth", sys.modules["Orchestrator.kaggle_auth"])

try:
    from Orchestrator.config import (
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        KAGGLE_BASE,
        KAGGLE_HOMEPAGE_URL,
        KERNELS_WORKDIR,
        NOTEBOOK_SLUG_PREFIX,
        QUOTA_ENDPOINT,
        REAUTH_MAX_DAYS,
        REAUTH_MIN_DAYS,
        SESSIONS_ENV_VAR,
        VALID_MACHINE_SHAPES,
        _normalize_status,
        _parse_iso8601,
    )
    from Orchestrator.state import RedisStore
except (ImportError, ValueError):
    from config import (  # type: ignore
        AccountState,
        DeploymentState,
        OrchestratorConfig,
        KAGGLE_BASE,
        KAGGLE_HOMEPAGE_URL,
        KERNELS_WORKDIR,
        NOTEBOOK_SLUG_PREFIX,
        QUOTA_ENDPOINT,
        REAUTH_MAX_DAYS,
        REAUTH_MIN_DAYS,
        SESSIONS_ENV_VAR,
        VALID_MACHINE_SHAPES,
        _normalize_status,
        _parse_iso8601,
    )
    from state import RedisStore  # type: ignore

logger = logging.getLogger(__name__)


class KaggleSessionError(Exception):
    """Raised internally for session-auth problems; always caught and handled."""


class KaggleSessionManager:
    """
    Owns every account's Playwright `storage_state` in memory.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: Dict[str, dict] = {}
        self._loaded = False
        self._playwright = None
        self.redis: Optional[RedisStore] = None
        self._pw_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kaggle-playwright"
        )

    def _run_on_playwright_thread(self, fn, *args, **kwargs):
        """Runs `fn(*args, **kwargs)` on the single dedicated Playwright thread."""
        future = self._pw_executor.submit(fn, *args, **kwargs)
        return future.result()

    # -- Loading -------------------------------------------------------

    def load_from_env(self) -> None:
        """
        Decodes KAGGLE_SESSIONS_JSON (or the on-disk fallback file) and
        fully replaces self._sessions with its contents.
        """
        raw_env_value = os.environ.get(SESSIONS_ENV_VAR)

        if raw_env_value:
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
            except (binascii.Error, ValueError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} is not valid base64: {e}")

            try:
                payload = json.loads(decoded_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} did not decode to valid JSON: {e}")
        else:
            file_path = os.environ.get("KAGGLE_SESSIONS_PATH", "/app/kaggle_sessions.json")
            if not os.path.exists(file_path):
                raise RuntimeError(
                    f"Neither {SESSIONS_ENV_VAR} env var nor file {file_path} is set. Generate it locally with "
                    f"generate_kaggle_sessions_env.py and set it before starting the "
                    f"orchestrator -- the server no longer logs into Kaggle on its own "
                    f"for quota refreshes."
                )
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"File {file_path} did not decode to valid JSON: {e}")

        if not isinstance(payload, dict):
            raise RuntimeError(f"{SESSIONS_ENV_VAR} must decode to a JSON object.")

        accounts = payload.get("accounts")
        if not isinstance(accounts, dict) or not accounts:
            raise RuntimeError(
                f"{SESSIONS_ENV_VAR} is missing a non-empty 'accounts' object."
            )

        sessions: Dict[str, dict] = {}
        for account_id, entry in accounts.items():
            if not isinstance(entry, dict) or "storage_state" not in entry:
                raise RuntimeError(
                    f"{SESSIONS_ENV_VAR}.accounts[{account_id!r}] is missing "
                    f"required field 'storage_state'."
                )
            storage_state = entry["storage_state"]
            if not isinstance(storage_state, dict):
                raise RuntimeError(
                    f"{SESSIONS_ENV_VAR}.accounts[{account_id!r}].storage_state "
                    f"must be a JSON object (a Playwright storage_state)."
                )

            next_reauth_after = entry.get("next_reauth_after") or self._format_iso(
                self._random_reauth_deadline()
            )

            sessions[account_id] = {
                "storage_state": storage_state,
                "generated_at": entry.get("generated_at"),
                "last_verified": entry.get("last_verified"),
                "next_reauth_after": next_reauth_after,
                "last_auth_failure": entry.get("last_auth_failure"),
                "status": "ok",
            }

        with self._lock:
            self._sessions = sessions
            self._loaded = True

        logger.info(
            f"KaggleSessionManager: loaded {len(sessions)} account session(s) from "
            f"{SESSIONS_ENV_VAR} (decoded once; kept in memory only)."
        )

    def load_sessions_from_redis(self, account_ids: Set[str]) -> Set[str]:
        """
        Loads persisted sessions for `account_ids` from Redis (if a
        RedisStore is configured).
        """
        if self.redis is None:
            return set()

        restored: Set[str] = set()
        for account_id in account_ids:
            entry = self.redis.load_session(account_id)
            if not isinstance(entry, dict) or "storage_state" not in entry:
                continue
            storage_state = entry["storage_state"]
            if not isinstance(storage_state, dict):
                continue
            with self._lock:
                self._sessions[account_id] = {
                    "storage_state": storage_state,
                    "generated_at": entry.get("generated_at"),
                    "last_verified": entry.get("last_verified"),
                    "next_reauth_after": entry.get("next_reauth_after")
                    or self._format_iso(self._random_reauth_deadline()),
                    "last_auth_failure": entry.get("last_auth_failure"),
                    "status": entry.get("status", "ok"),
                }
                self._loaded = True
            restored.add(account_id)

        if restored:
            logger.info(
                f"KaggleSessionManager: restored {len(restored)} session(s) from Redis: "
                f"{sorted(restored)}"
            )
        return restored

    def _persist_session(self, account_id: str) -> None:
        """Writes the current in-memory session for `account_id` back to Redis."""
        if self.redis is None:
            return
        with self._lock:
            entry = self._sessions.get(account_id)
            if entry is None:
                return
            session_copy = dict(entry)
        self.redis.save_session(account_id, session_copy)

    @property
    def loaded(self) -> bool:
        return self._loaded

    def has_session(self, account_id: str) -> bool:
        with self._lock:
            return account_id in self._sessions

    def get_status_snapshot(self, account_id: str) -> dict:
        """Read-only snapshot for API/logging surfaces; never mutated by the caller."""
        with self._lock:
            entry = self._sessions.get(account_id)
            if not entry:
                return {
                    "status": "unknown",
                    "last_verified": None,
                    "next_reauth_after": None,
                    "last_auth_failure": None,
                }
            return {
                "status": entry.get("status", "unknown"),
                "last_verified": entry.get("last_verified"),
                "next_reauth_after": entry.get("next_reauth_after"),
                "last_auth_failure": entry.get("last_auth_failure"),
            }

    # -- Random reauth scheduling ---------------------------------------

    @staticmethod
    def _random_reauth_deadline(now: Optional[datetime] = None) -> datetime:
        now = now or datetime.now(timezone.utc)
        days = random.uniform(REAUTH_MIN_DAYS, REAUTH_MAX_DAYS)
        return now + timedelta(days=days)

    @staticmethod
    def _format_iso(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).isoformat()

    def _reauth_window_open(self, entry: dict) -> bool:
        deadline = _parse_iso8601(entry.get("next_reauth_after"))
        if deadline is None:
            return False
        return datetime.now(timezone.utc) > deadline

    # -- Playwright plumbing ---------------------------------------------

    def _ensure_playwright(self):
        if self._playwright is None:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
        return self._playwright

    def close(self):
        if self._playwright is not None:
            def _stop():
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None

            try:
                self._pw_executor.submit(_stop).result(timeout=10)
            except Exception:
                pass

        self._pw_executor.shutdown(wait=False, cancel_futures=True)

    @contextmanager
    def _browser_context(self, storage_state: Optional[dict]):
        pw = self._ensure_playwright()
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context(storage_state=storage_state) if storage_state else browser.new_context()
            try:
                yield context
            finally:
                context.close()
        finally:
            browser.close()

    # -- Quota scraping using a stored session ---------------------------

    @staticmethod
    def _get_xsrf_token(page) -> str:
        token = page.evaluate(
            """
            () => {
            const cookies = document.cookie.split(';').map(c => c.trim());
            const pick = (name) => {
                const hit = cookies.find(c => c.startsWith(name + '='));
                return hit ? hit.slice(name.length + 1) : '';
            };
            return pick('XSRF-TOKEN') || pick('CSRF-TOKEN') || pick('__Host-XSRF-TOKEN');
            }
            """
        )
        if not token:
            return ""
        try:
            return unquote(token)
        except Exception:
            return token

    def _try_quota_with_storage_state(self, storage_state: dict) -> dict:
        with self._browser_context(storage_state) as context:
            page = context.new_page()
            try:
                response = page.goto(KAGGLE_HOMEPAGE_URL, wait_until="commit", timeout=30_000)
                if response is None:
                    raise KaggleSessionError("No response loading Kaggle homepage.")

                final_url = page.url or ""
                if "/account/login" in final_url or "/account/sign-in" in final_url:
                    raise KaggleSessionError(
                        "Redirected to Kaggle login page -- stored session is no longer authenticated."
                    )

                xsrf = self._get_xsrf_token(page)
                if not xsrf:
                    logger.warning(
                        "No XSRF token found in cookies for quota check; proceeding without "
                        "it (endpoint may reject the request)."
                    )

                try:
                    quota_json = page.evaluate(
                        """
                        async ({ endpoint, xsrf }) => {
                        const res = await fetch(endpoint, {
                            method: 'POST',
                            headers: {
                            'content-type': 'application/json',
                            ...(xsrf ? { 'x-xsrf-token': xsrf } : {})
                            },
                            credentials: 'include',
                            body: '{}'
                        });

                        const text = await res.text();
                        if (!res.ok) {
                            throw new Error(`HTTP ${res.status}: ${text}`);
                        }

                        try {
                            return JSON.parse(text);
                        } catch (e) {
                            throw new Error(`Failed to parse JSON: ${text}`);
                        }
                        }
                        """,
                        {"endpoint": f"{KAGGLE_BASE}{QUOTA_ENDPOINT}", "xsrf": xsrf},
                    )
                except Exception as e:
                    message = str(e)
                    if "HTTP 401" in message or "HTTP 403" in message:
                        raise KaggleSessionError(
                            f"Quota endpoint rejected the request -- session no longer "
                            f"authenticated: {message}"
                        )
                    raise KaggleSessionError(f"Quota endpoint call failed: {message}")

                if not isinstance(quota_json, dict):
                    raise KaggleSessionError(
                        f"Quota endpoint returned unexpected shape (not a JSON object): {quota_json!r}"
                    )

                return quota_json
            finally:
                page.close()

    def reload_session_from_sources(self, account_id: str) -> bool:
        """
        Attempts to reload a fresh storage_state for `account_id` from
        persistent sources (Redis first, then fallback file / env var).
        """
        # 1. Try Redis
        if self.redis and self.redis.available:
            try:
                redis_entry = self.redis.load_session(account_id)
                if isinstance(redis_entry, dict) and "storage_state" in redis_entry:
                    storage_state = redis_entry["storage_state"]
                    if isinstance(storage_state, dict):
                        with self._lock:
                            curr = self._sessions.get(account_id)
                            if (
                                not curr
                                or redis_entry.get("generated_at") != curr.get("generated_at")
                                or (redis_entry.get("status") == "ok" and curr.get("status") != "ok")
                                or curr.get("status") == "SESSION_EXPIRED"
                            ):
                                self._sessions[account_id] = {
                                    "storage_state": storage_state,
                                    "generated_at": redis_entry.get("generated_at"),
                                    "last_verified": redis_entry.get("last_verified"),
                                    "next_reauth_after": redis_entry.get("next_reauth_after")
                                    or self._format_iso(self._random_reauth_deadline()),
                                    "last_auth_failure": redis_entry.get("last_auth_failure"),
                                    "status": redis_entry.get("status", "ok"),
                                }
                                self._loaded = True
                                logger.info(f"[SESSION_RELOAD] account={account_id} source=redis result=found")
                                return True
            except Exception as e:
                logger.warning(f"Failed reloading session for {account_id} from Redis: {e}")

        # 2. Try Fallback file / env var
        raw_env_value = os.environ.get(SESSIONS_ENV_VAR)
        file_path = os.environ.get("KAGGLE_SESSIONS_PATH", "/app/kaggle_sessions.json")
        payload = None
        source_label = None

        if raw_env_value:
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
                payload = json.loads(decoded_bytes.decode("utf-8"))
                source_label = "environment"
            except Exception:
                pass
        elif os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                source_label = "fallback_file"
            except Exception:
                pass

        if isinstance(payload, dict) and "accounts" in payload:
            accounts_dict = payload.get("accounts", {})
            if isinstance(accounts_dict, dict) and account_id in accounts_dict:
                entry = accounts_dict[account_id]
                if isinstance(entry, dict) and "storage_state" in entry:
                    storage_state = entry["storage_state"]
                    if isinstance(storage_state, dict):
                        with self._lock:
                            curr = self._sessions.get(account_id)
                            if (
                                not curr
                                or entry.get("generated_at") != curr.get("generated_at")
                                or curr.get("status") == "SESSION_EXPIRED"
                            ):
                                next_reauth_after = entry.get("next_reauth_after") or self._format_iso(
                                    self._random_reauth_deadline()
                                )
                                self._sessions[account_id] = {
                                    "storage_state": storage_state,
                                    "generated_at": entry.get("generated_at"),
                                    "last_verified": entry.get("last_verified"),
                                    "next_reauth_after": next_reauth_after,
                                    "last_auth_failure": entry.get("last_auth_failure"),
                                    "status": "ok",
                                }
                                self._loaded = True
                        self._persist_session(account_id)
                        logger.info(f"[SESSION_RELOAD] account={account_id} source={source_label} result=found")
                        return True

        logger.info(f"[SESSION_RELOAD] account={account_id} source=none result=not_found")
        return False

    def get_quota(
        self,
        account: AccountState,
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> dict:
        """Main entry point used by KaggleService.refresh_quota."""
        account_id = account.account_id
        logger.info(f"[REFRESH_REQUEST] account={account_id} force_login={force_login} manual={manual_refresh}")

        if self.redis and self.redis.available:
            self.reload_session_from_sources(account_id)

        with self._lock:
            entry = self._sessions.get(account_id)

        if entry is None:
            self.reload_session_from_sources(account_id)
            with self._lock:
                entry = self._sessions.get(account_id)

        storage_state = entry.get("storage_state") if (entry and isinstance(entry, dict)) else None
        last_error: Optional[Exception] = None

        if storage_state and not force_login:
            logger.info(f"[SESSION_LOAD] account={account_id} source=in_memory")
            for attempt in (1, 2):
                try:
                    logger.info(f"[QUOTA_REQUEST] account={account_id} attempt={attempt}")
                    quota_json = self._try_quota_with_storage_state(storage_state)
                    logger.info(f"[SESSION_VALIDATION] account={account_id} result=valid")
                    logger.info(f"[QUOTA_RESULT] account={account_id} result=success")
                    self._mark_verified(account_id)
                    return quota_json
                except KaggleSessionError as e:
                    last_error = e
                    logger.warning(f"[SESSION_VALIDATION] account={account_id} attempt={attempt}/2 result=error: {e}")
                except Exception as e:
                    last_error = e
                    logger.warning(f"[SESSION_VALIDATION] account={account_id} attempt={attempt}/2 unexpected: {e}")

            logger.info(f"[SESSION_VALIDATION] account={account_id} result=invalid -- attempting reload from storage")
            reloaded = self.reload_session_from_sources(account_id)
            if reloaded:
                with self._lock:
                    entry = self._sessions.get(account_id)
                new_storage_state = entry.get("storage_state") if entry else None
                if new_storage_state and new_storage_state != storage_state:
                    try:
                        logger.info(f"[QUOTA_REQUEST] account={account_id} with_reloaded_session")
                        quota_json = self._try_quota_with_storage_state(new_storage_state)
                        logger.info(f"[SESSION_VALIDATION] account={account_id} reloaded_result=valid")
                        logger.info(f"[QUOTA_RESULT] account={account_id} result=success")
                        self._mark_verified(account_id)
                        return quota_json
                    except Exception as e:
                        last_error = e
                        logger.warning(f"[SESSION_VALIDATION] account={account_id} reloaded_result=failed: {e}")

        reauth_open = (
            manual_refresh
            or force_login
            or (entry is None)
            or self._reauth_window_open(entry)
        )

        if not reauth_open:
            self._mark_expired(account_id, str(last_error) if last_error else "Session invalid and reauth window closed")
            raise KaggleSessionError(
                f"Stored session for {account_id} failed and reauth window is "
                f"not yet open (next_reauth_after={entry.get('next_reauth_after') if entry else 'none'}); "
                f"skipping quota refresh for this account without logging in."
            )

        logger.info(f"[REAUTH] account={account_id} started")
        try:
            new_storage_state = self._login_and_capture_storage_state(account)
            logger.info(f"[REAUTH] account={account_id} result=success")
        except Exception as e:
            logger.error(f"[REAUTH] account={account_id} result=failure error={e}")
            self._mark_expired(account_id, str(e))
            raise KaggleSessionError(f"Reauthentication failed for {account_id}: {e}")

        now_iso = self._format_iso(datetime.now(timezone.utc))
        new_deadline = self._format_iso(self._random_reauth_deadline())
        with self._lock:
            self._sessions[account_id] = {
                "storage_state": new_storage_state,
                "generated_at": now_iso,
                "last_verified": now_iso,
                "next_reauth_after": new_deadline,
                "last_auth_failure": None,
                "status": "ok",
            }
        self._persist_session(account_id)
        logger.info(
            f"KaggleSessionManager: session refreshed via Playwright login for "
            f"{account_id}; next_reauth_after={new_deadline}"
        )

        try:
            logger.info(f"[QUOTA_REQUEST] account={account_id} post_reauth")
            quota_json = self._try_quota_with_storage_state(new_storage_state)
            logger.info(f"[QUOTA_RESULT] account={account_id} post_reauth result=success")
            self._mark_verified(account_id)
            return quota_json
        except Exception as e:
            logger.error(f"[QUOTA_RESULT] account={account_id} post_reauth result=error: {e}")
            self._mark_expired(account_id, str(e))
            raise KaggleSessionError(
                f"Quota check failed even immediately after a successful reauth for "
                f"{account_id}: {e}"
            )

    # -- Bulk login at process startup ------------------------------------

    def login_all_accounts(self, accounts: List[AccountState]) -> Set[str]:
        """Runs a headless Playwright login for every account at startup."""
        def _do_login_all() -> Set[str]:
            succeeded: Set[str] = set()

            def _login_single(account: AccountState) -> Optional[str]:
                account_id = account.account_id
                if not account.username or not account.password:
                    logger.warning(
                        f"KaggleSessionManager: skipping startup login for "
                        f"{account_id} -- no username/password configured."
                    )
                    return None

                logger.info(f"KaggleSessionManager: logging into {account_id} at startup...")
                try:
                    storage_state = self._login_and_capture_storage_state(account)
                except Exception as e:
                    logger.error(
                        f"KaggleSessionManager: startup login failed for {account_id} "
                        f"(will fall back to a stored session if one is available): {e}"
                    )
                    return None

                now_iso = self._format_iso(datetime.now(timezone.utc))
                deadline = self._format_iso(self._random_reauth_deadline())
                with self._lock:
                    self._sessions[account_id] = {
                        "storage_state": storage_state,
                        "generated_at": now_iso,
                        "last_verified": now_iso,
                        "next_reauth_after": deadline,
                        "last_auth_failure": None,
                        "status": "ok",
                    }
                    self._loaded = True
                self._persist_session(account_id)
                logger.info(f"KaggleSessionManager: startup login succeeded for {account_id}.")
                return account_id

            if not accounts:
                return succeeded

            for acc in accounts:
                res = _login_single(acc)
                if res:
                    succeeded.add(res)

            return succeeded

        future = self._pw_executor.submit(_do_login_all)
        return future.result()

    def load_fallback_for_missing(self, missing_account_ids: Set[str]) -> Set[str]:
        """Loads KAGGLE_SESSIONS_JSON fallback for missing account sessions."""
        if not missing_account_ids:
            return set()

        raw_env_value = os.environ.get(SESSIONS_ENV_VAR)
        file_path = os.environ.get("KAGGLE_SESSIONS_PATH", "/app/kaggle_sessions.json")

        if raw_env_value:
            source_label = f"{SESSIONS_ENV_VAR} env var"
            try:
                decoded_bytes = base64.b64decode(raw_env_value, validate=True)
            except (binascii.Error, ValueError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} is not valid base64: {e}")
            try:
                payload = json.loads(decoded_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"{SESSIONS_ENV_VAR} did not decode to valid JSON: {e}")
        elif os.path.exists(file_path):
            source_label = f"file {file_path}"
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise RuntimeError(f"File {file_path} did not decode to valid JSON: {e}")
        else:
            logger.info(
                f"KaggleSessionManager: no {SESSIONS_ENV_VAR} env var or fallback file "
                f"found; {len(missing_account_ids)} account(s) without a startup-login "
                f"session will have no session at all: {sorted(missing_account_ids)}"
            )
            return set()

        if not isinstance(payload, dict):
            raise RuntimeError(f"{source_label} must decode to a JSON object.")

        accounts = payload.get("accounts")
        if not isinstance(accounts, dict) or not accounts:
            raise RuntimeError(f"{source_label} is missing a non-empty 'accounts' object.")

        filled: Set[str] = set()
        with self._lock:
            for account_id in missing_account_ids:
                entry = accounts.get(account_id)
                if not isinstance(entry, dict) or "storage_state" not in entry:
                    continue
                storage_state = entry["storage_state"]
                if not isinstance(storage_state, dict):
                    continue

                next_reauth_after = entry.get("next_reauth_after") or self._format_iso(
                    self._random_reauth_deadline()
                )
                self._sessions[account_id] = {
                    "storage_state": storage_state,
                    "generated_at": entry.get("generated_at"),
                    "last_verified": entry.get("last_verified"),
                    "next_reauth_after": next_reauth_after,
                    "last_auth_failure": entry.get("last_auth_failure"),
                    "status": "ok",
                }
                self._loaded = True
                filled.add(account_id)

        if filled:
            logger.info(
                f"KaggleSessionManager: filled in {len(filled)} account(s) from "
                f"{source_label} fallback: {sorted(filled)}"
            )
        still_missing = missing_account_ids - filled
        if still_missing:
            logger.warning(
                f"KaggleSessionManager: {len(still_missing)} account(s) have no session "
                f"at all (startup login failed/skipped and no fallback entry exists): "
                f"{sorted(still_missing)}"
            )
        return filled

    def _login_and_capture_storage_state(self, account: AccountState) -> dict:
        account_id = account.account_id
        if not account.username or not account.password:
            raise KaggleSessionError(
                f"Account {account_id} has no username/password configured; "
                f"cannot reauthenticate."
            )

        pw = self._ensure_playwright()
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context()
            try:
                page = context.new_page()
                logger.info(f"[REAUTH_NAVIGATION] account={account_id} navigating to login page")
                try:
                    response = page.goto(
                        "https://www.kaggle.com/account/login?phase=emailSignIn",
                        wait_until="commit",
                        timeout=30_000,
                    )
                    if response is None:
                        logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=network_error (no response)")
                        raise KaggleSessionError("No response received while loading Kaggle login page.")
                except Exception as e:
                    logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=timeout_or_error: {e}")
                    raise KaggleSessionError(f"Failed to navigate to Kaggle login page: {e}")

                content = page.content() or ""
                if "cf-challenge" in content or "Just a moment..." in content or "Verify you are human" in content:
                    logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=challenge (Cloudflare/Bot protection detected)")
                    raise KaggleSessionError("Cloudflare / Bot protection challenge encountered on login page.")

                try:
                    page.wait_for_selector('input[name="email"]', timeout=15_000)
                except Exception:
                    curr_url = page.url or ""
                    curr_content = page.content() or ""
                    if "challenge" in curr_content.lower() or "captcha" in curr_content.lower() or "verify" in curr_content.lower():
                        logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=challenge (CAPTCHA/Challenge detected on {curr_url})")
                        raise KaggleSessionError(f"Login form not found; bot verification/challenge present on page ({curr_url})")
                    logger.error(f"[REAUTH_NAVIGATION] account={account_id} result=timeout (login form not rendered on {curr_url})")
                    raise KaggleSessionError(f"Login form element 'input[name=\"email\"]' did not appear within 15s on {curr_url}")

                try:
                    page.fill('input[name="email"]', account.username, timeout=10_000)
                    page.fill('input[name="password"]', account.password, timeout=10_000)
                    page.click('button[type="submit"]', timeout=10_000)
                except Exception as e:
                    raise KaggleSessionError(f"Failed to fill/submit login form: {e}")

                try:
                    page.wait_for_url(lambda url: "/account/login" not in url, timeout=30_000)
                except Exception:
                    final_url = page.url or ""
                    post_content = page.content() or ""
                    if "challenge" in post_content.lower() or "captcha" in post_content.lower() or "two-step" in post_content.lower() or "2fa" in post_content.lower():
                        raise KaggleSessionError(f"Interactive CAPTCHA or 2FA challenge presented after submitting login form on {final_url}")
                    raise KaggleSessionError(f"Timed out waiting for post-login redirect (current url: {final_url})")

                final_url = page.url or ""
                if "/account/login" in final_url:
                    raise KaggleSessionError(f"Still on login page after submit -- credentials rejected or CAPTCHA required (url: {final_url})")

                logger.info(f"[REAUTH_NAVIGATION] account={account_id} result=success url={final_url}")
                return context.storage_state()
            finally:
                context.close()
        finally:
            browser.close()

    def _mark_verified(self, account_id: str) -> None:
        with self._lock:
            entry = self._sessions.get(account_id)
            if entry is not None:
                old_status = entry.get("status")
                entry["status"] = "ok"
                entry["last_verified"] = self._format_iso(datetime.now(timezone.utc))
                entry["last_auth_failure"] = None
                if old_status != "ok":
                    logger.info(f"[ACCOUNT_STATE] account={account_id} old={old_status} new=ACTIVE")
        self._persist_session(account_id)

    def _mark_expired(self, account_id: str, error_detail: str) -> None:
        with self._lock:
            entry = self._sessions.get(account_id)
            orig_gen_at = entry.get("generated_at") if entry is not None else None
            if entry is not None:
                old_status = entry.get("status")
                entry["status"] = "SESSION_EXPIRED"
                entry["last_auth_failure"] = self._format_iso(datetime.now(timezone.utc))
                if old_status != "SESSION_EXPIRED":
                    logger.warning(f"[ACCOUNT_STATE] account={account_id} old={old_status} new=SESSION_EXPIRED")

        skip_persist = False
        if self.redis and self.redis.available:
            redis_entry = self.redis.load_session(account_id)
            if isinstance(redis_entry, dict):
                if redis_entry.get("status") == "ok" and redis_entry.get("generated_at") != orig_gen_at:
                    skip_persist = True

        if not skip_persist:
            self._persist_session(account_id)
        logger.error(f"KaggleSessionManager: marking {account_id} SESSION_EXPIRED: {error_detail}")


class KaggleService:
    """
    Kaggle API integration, lazy-loaded per call.
    """

    _KAGGLE_MODULE_PREFIXES = ("kaggle", "kagglesdk")

    def __init__(self, session_manager: Optional[KaggleSessionManager] = None):
        self._kaggle_env_lock = threading.Lock()
        self.session_manager = session_manager

    @staticmethod
    def _parse_seconds(s: Any) -> int:
        """Normalizes a quota value to whole seconds."""
        if isinstance(s, str):
            stripped = s.strip()
            if stripped.endswith("s"):
                return int(float(stripped[:-1]))
            return int(round(float(stripped) * 3600))
        return int(round(float(s) * 3600))

    @staticmethod
    def _log_http_error_detail(e: Exception, context: str):
        """Logs the response body, since requests' default HTTPError str hides it."""
        response = getattr(e, "response", None)
        if response is not None:
            try:
                logger.error(f"{context}: HTTP {response.status_code} body: {response.text[:2000]}")
            except Exception:
                logger.error(f"{context}: HTTP error but response body could not be read")
        else:
            logger.error(f"{context}: {e!r} (no .response attribute)")

    def _purge_kaggle_modules(self):
        """Drops cached kaggle/kagglesdk modules so the next import is fresh."""
        for name in list(sys.modules):
            if name.startswith(self._KAGGLE_MODULE_PREFIXES):
                del sys.modules[name]

    @contextmanager
    def _authenticated_api(self, account: AccountState):
        """Yields a KaggleApi authenticated as `account`."""
        if not account.kaggle_api_token:
            raise HTTPException(
                status_code=400,
                detail=f"Account {account.account_id} has no kaggle_api_token configured. "
                       f"Generate one at kaggle.com/settings/api -> 'Generate New Token'."
            )

        if not account.kaggle_api_token.startswith("KGAT_"):
            logger.warning(
                f"Account {account.account_id}'s kaggle_api_token does not start with "
                f"'KGAT_' -- may not be a valid new-style token."
            )

        with self._kaggle_env_lock:
            previous_token = os.environ.get("KAGGLE_API_TOKEN")
            previous_username = os.environ.get("KAGGLE_USERNAME")
            previous_key = os.environ.get("KAGGLE_KEY")

            os.environ["KAGGLE_API_TOKEN"] = account.kaggle_api_token
            os.environ.pop("KAGGLE_USERNAME", None)
            os.environ.pop("KAGGLE_KEY", None)

            self._purge_kaggle_modules()

            try:
                import kaggle  # noqa: F401
                from kaggle.api.kaggle_api_extended import KaggleApi

                api = KaggleApi()
                api.authenticate()
                yield api
            finally:
                def _restore(var, previous):
                    if previous is not None:
                        os.environ[var] = previous
                    else:
                        os.environ.pop(var, None)

                _restore("KAGGLE_API_TOKEN", previous_token)
                _restore("KAGGLE_USERNAME", previous_username)
                _restore("KAGGLE_KEY", previous_key)

                self._purge_kaggle_modules()

    async def refresh_quota(
        self,
        account: AccountState,
        force_login: bool = False,
        manual_refresh: bool = False,
    ) -> Optional[tuple]:
        """Fetches GPU quota for `account` using Playwright via KaggleSessionManager."""
        if self.session_manager is None:
            logger.error(
                f"refresh_quota: KaggleSessionManager not initialized; cannot fetch quota for {account.account_id}."
            )
            return None

        future = self.session_manager._pw_executor.submit(
            self.session_manager.get_quota,
            account,
            force_login,
            manual_refresh,
        )

        try:
            quota = await asyncio.wrap_future(future)
        except KaggleSessionError as e:
            logger.warning(f"refresh_quota: skipping {account.account_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"refresh_quota: unexpected error for {account.account_id}: {e}", exc_info=True)
            return None

        try:
            gpu_quota = quota["gpuQuota"]
            total = self._parse_seconds(gpu_quota["totalTimeAllowed"])
            used = self._parse_seconds(gpu_quota["timeUsed"])
            remaining = total - used
            refresh_time = quota.get("quotaRefreshTime") or ""
            return total, used, remaining, refresh_time
        except Exception as e:
            logger.error(
                f"refresh_quota: quota JSON for {account.account_id} had unexpected "
                f"shape: {e}. Raw: {quota!r}"
            )
            return None

    async def upload_notebook(
        self,
        account: AccountState,
        notebook_json: dict,
        deployment: DeploymentState,
        config: OrchestratorConfig,
    ) -> tuple:
        """Pushes a notebook (kernel) to Kaggle via kernels_push, returns (notebook_id, notebook_url)."""

        def _push():
            notebook_slug = f"{NOTEBOOK_SLUG_PREFIX}{deployment.deployment_id}"
            kernel_id = f"{account.kaggle_username}/{notebook_slug}"

            kernel_dir = os.path.join(KERNELS_WORKDIR, deployment.deployment_id)
            os.makedirs(kernel_dir, exist_ok=True)

            notebook_filename = f"{notebook_slug}.ipynb"
            notebook_path = os.path.join(kernel_dir, notebook_filename)
            with open(notebook_path, "w") as f:
                json.dump(notebook_json, f, indent=1)

            machine_shape = config.machine_shape or "NvidiaTeslaT4"
            if machine_shape not in VALID_MACHINE_SHAPES:
                logger.warning(
                    f"machine_shape {machine_shape!r} is not a recognized shape "
                    f"({sorted(VALID_MACHINE_SHAPES)}); sending it through as-is."
                )

            metadata = {
                "id": kernel_id,
                "title": notebook_slug,
                "code_file": notebook_filename,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": bool(config.enable_tpu),
                "enable_internet": True,
                "dataset_sources": [],
                "machine_shape": machine_shape,
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            metadata_path = os.path.join(kernel_dir, "kernel-metadata.json")
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            token_len = len(account.kaggle_api_token or "")
            logger.info(
                f"kernels_push: authenticating as kaggle_username="
                f"{account.kaggle_username!r} (token length={token_len}), "
                f"machine_shape={machine_shape!r} for deployment {deployment.deployment_id}"
            )

            try:
                with self._authenticated_api(account) as api:
                    push_result = api.kernels_push(kernel_dir)
                    logger.info(f"kernels_push result for {kernel_id}: {push_result!r}")

                    push_error = getattr(push_result, "error", None)
                    if push_error:
                        raise RuntimeError(f"kernels_push reported an error: {push_error}")
            except Exception as e:
                self._log_http_error_detail(e, f"kernels_push failed for {kernel_id}")
                raise

            notebook_url = f"https://www.kaggle.com/code/{account.kaggle_username}/{notebook_slug}"
            return notebook_slug, notebook_url

        try:
            notebook_id, notebook_url = await asyncio.get_event_loop().run_in_executor(None, _push)
            return notebook_id, notebook_url
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to upload notebook: {e}")
            raise HTTPException(status_code=500, detail=f"Notebook upload failed: {e}")

    async def get_notebook_last_run_time(
        self, notebook_slug: str, account: AccountState
    ) -> Optional[float]:
        """Looks up `notebook_slug`'s last_run_time (epoch seconds) directly from Kaggle."""
        notebooks = await self.list_notebooks(account)
        for nb in notebooks:
            if nb.get("slug") == notebook_slug:
                return nb.get("last_run_time")
        return None

    async def get_notebook_status(self, deployment: DeploymentState, account: Optional[AccountState] = None) -> str:
        """Queries kernels_status; falls back to a timing-based mock if no account is available."""
        if not deployment.notebook_id or account is None:
            if deployment.started_at is None:
                return "idle"
            elapsed = time.time() - deployment.started_at
            return "running" if elapsed < 5 else "completed"

        def _status():
            kernel_ref = f"{account.kaggle_username}/{deployment.notebook_id}"
            with self._authenticated_api(account) as api:
                result = api.kernels_status(kernel_ref)
                raw_status = getattr(result, "status", None)
                if raw_status is None and isinstance(result, dict):
                    raw_status = result.get("status")
                return _normalize_status(raw_status)

        try:
            raw_status = await asyncio.get_event_loop().run_in_executor(None, _status)
        except Exception as e:
            self._log_http_error_detail(e, f"kernels_status failed for {deployment.notebook_id}")
            logger.error(f"Failed to get notebook status: {e}")
            return "error"

        mapping = {
            "complete": "completed",
            "cancelacknowledged": "stopped",
            "cancelAcknowledged": "stopped",
            "error": "error",
            "running": "running",
            "queued": "idle",
        }
        return mapping.get(raw_status, mapping.get(raw_status.lower(), raw_status))

    async def stop_notebook(self, deployment: DeploymentState, account: Optional[AccountState] = None):
        """Deletes the kernel (Kaggle has no separate stop endpoint)."""
        if not deployment.notebook_id:
            logger.info(
                f"stop_notebook: deployment {deployment.deployment_id} has no notebook_id; nothing to delete remotely."
            )
            return

        if account is None:
            logger.warning(
                f"stop_notebook: no account credentials for deployment {deployment.deployment_id}; "
                f"marking stopped locally only."
            )
            return

        kernel_ref = f"{account.kaggle_username}/{deployment.notebook_id}"

        def _delete():
            with self._authenticated_api(account) as api:
                api.kernels_delete(kernel_ref, no_confirm=True)

        try:
            await asyncio.get_event_loop().run_in_executor(None, _delete)
            logger.info(f"Deleted kernel {kernel_ref} for deployment {deployment.deployment_id}")
        except HTTPException:
            raise
        except Exception as e:
            status_code = getattr(getattr(e, "response", None), "status_code", None)
            if status_code == 404 or "not found" in str(e).lower() or "404" in str(e):
                logger.info(
                    f"Kernel {kernel_ref} for deployment {deployment.deployment_id} "
                    f"was already gone on Kaggle; treating delete as successful."
                )
                return
            self._log_http_error_detail(e, f"kernels_delete failed for {kernel_ref}")
            logger.error(
                f"Failed to delete kernel {kernel_ref} for deployment {deployment.deployment_id}: {e}. "
                f"May still be running on Kaggle; delete manually if needed."
            )
            raise

    async def list_notebooks(self, account: AccountState) -> List[dict]:
        """Lists kernels/notebooks owned by `account` via kernels_list."""
        def _get(obj, *names, default=None):
            for name in names:
                if isinstance(obj, dict):
                    if name in obj:
                        return obj[name]
                else:
                    if hasattr(obj, name):
                        return getattr(obj, name)
            return default

        def _list():
            with self._authenticated_api(account) as api:
                raw_kernels = api.kernels_list(mine=True, page_size=200)

            notebooks = []
            for k in raw_kernels or []:
                ref = _get(k, "ref", "kernelSlug", default="") or ""
                slug = ref.split("/")[-1] if "/" in ref else ref
                if not slug:
                    slug = _get(k, "slug", default="") or ""

                title = _get(k, "title", default=slug) or slug

                last_run = _get(k, "lastRunTime", "last_run_time", "lastRunAt")
                last_run_epoch = None
                if last_run:
                    try:
                        if isinstance(last_run, (int, float)):
                            last_run_epoch = float(last_run)
                        else:
                            parsed = datetime.fromisoformat(str(last_run).replace("Z", "+00:00"))
                            last_run_epoch = parsed.timestamp()
                    except Exception:
                        last_run_epoch = None

                notebooks.append({
                    "ref": ref or f"{account.kaggle_username}/{slug}",
                    "slug": slug,
                    "title": title,
                    "last_run_time": last_run_epoch,
                })

            return notebooks

        try:
            return await asyncio.get_event_loop().run_in_executor(None, _list)
        except Exception as e:
            self._log_http_error_detail(e, f"kernels_list failed for account {account.account_id}")
            logger.error(f"Failed to list notebooks for account {account.account_id}: {e}")
            return []
