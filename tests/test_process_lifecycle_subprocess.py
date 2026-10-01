"""
test_process_lifecycle_subprocess.py
================================================================================
Real-subprocess tests proving llama-server children are not orphaned.

Uses a tiny POSIX shell stub as the "binary" so no GPU/model is needed. The
stub traps SIGTERM and exits, mimicking llama-server. We assert:
  * the child runs in its own process group
  * stop() terminates the whole group and reaps the handle
  * a grandchild spawned by the stub is also killed (group teardown)
  * parent-death signal is wired on Linux (prctl preexec present)
"""

import os
import signal
import stat
import sys
import tempfile
import textwrap
import threading
import time
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Proxy-Client"))

from llama_server_supervisor import (  # noqa: E402
    LlamaServerSupervisor,
    make_parent_death_preexec,
)

STUB = """\
#!/bin/sh
# Emulate llama-server: spawn a grandchild, then idle until SIGTERM.
sleep 300 &
GRANDCHILD=$!
trap 'kill -TERM $GRANDCHILD 2>/dev/null; exit 0' TERM
trap 'kill -TERM $GRANDCHILD 2>/dev/null; exit 0' INT
while true; do sleep 0.2; done
"""


def _write_stub(tmpdir):
    path = os.path.join(tmpdir, "fake-llama-server")
    with open(path, "w") as f:
        f.write(STUB)
    os.chmod(path, 0o755)
    return path


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@unittest.skipUnless(os.name == "posix", "process-group tests are POSIX-only")
class TestRealProcessLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="llama-proc-test-")
        self.binary = _write_stub(self.tmp)
        self.model = os.path.join(self.tmp, "model.gguf")
        with open(self.model, "w") as f:
            f.write("x")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _spawn(self, **kwargs):
        sup = LlamaServerSupervisor(
            binary_path=self.binary, model_path=self.model,
            build_flags=[], port=0, startup_timeout=0.5, stop_timeout=3.0,
            **kwargs)
        # Bypass HTTP readiness: just spawn the process.
        sup._spawn()
        return sup

    def test_child_in_own_process_group(self):
        sup = self._spawn()
        try:
            self.assertNotEqual(os.getpgid(sup.proc.pid), os.getpgid(0))
            self.assertEqual(os.getpgid(sup.proc.pid), sup.proc.pid)
        finally:
            sup.stop()

    def test_stop_terminates_group_and_reaps(self):
        sup = self._spawn()
        pid = sup.proc.pid
        self.assertTrue(_pid_alive(pid))
        sup.stop()
        self.assertFalse(_pid_alive(pid))
        self.assertIsNone(sup.proc)

    def test_stop_kills_grandchild(self):
        sup = self._spawn()
        # Find the grandchild (the `sleep 300`) via /proc.
        grandchild = None
        deadline = time.time() + 3
        while time.time() < deadline and grandchild is None:
            for entry in os.listdir("/proc"):
                if not entry.isdigit():
                    continue
                try:
                    with open(f"/proc/{entry}/cmdline", "rb") as f:
                        cmd = f.read().split(b"\x00")
                    with open(f"/proc/{entry}/stat") as f:
                        content = f.read()
                    # stat: "pid (comm) state ppid ..."; comm may contain
                    # spaces/parens, so parse fields after the last ')'.
                    after = content.rsplit(")", 1)[1].split()
                    ppid = int(after[1])
                    if cmd and cmd[0].endswith(b"sleep") and ppid == sup.proc.pid:
                        grandchild = int(entry)
                        break
                except (OSError, ValueError, IndexError):
                    continue
            time.sleep(0.05)
        self.assertIsNotNone(grandchild, "stub grandchild not found")
        self.assertTrue(_pid_alive(grandchild))
        sup.stop()
        # Give the kernel a moment to reap.
        deadline = time.time() + 2
        while time.time() < deadline and _pid_alive(grandchild):
            time.sleep(0.05)
        self.assertFalse(_pid_alive(grandchild))

    def test_parent_death_preexec_on_linux(self):
        if sys.platform != "linux":
            self.skipTest("Linux-only")
        preexec = make_parent_death_preexec(os.getpid())
        self.assertTrue(callable(preexec))


if __name__ == "__main__":
    unittest.main()