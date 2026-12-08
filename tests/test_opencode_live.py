"""Opcional. ORCA_TEST_OPENCODE deve apontar para o binário OpenCode v2."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from orca_gpu.state import State
from orca_gpu.supervisor import Controller
from test_orchestrator import MODEL, gateway, response


@unittest.skipUnless(os.getenv("ORCA_TEST_OPENCODE"), "OpenCode v2 explícito para teste local")
class OpenCodeLive(unittest.TestCase):
    def test_cli_launch_uses_real_opencode_and_fake_ollama(self):
        controller = Controller(Mock(), 180, "orca-integration-test")
        controller.set("ready", {"model": MODEL, "context": 16384})
        controller.complete = Mock(return_value=response("ORCA_LOCAL_OK"))
        root = Path(__file__).resolve().parents[1]
        prompt = "Responda apenas com ORCA_LOCAL_OK."
        with tempfile.TemporaryDirectory() as tmp, gateway(controller) as port:
            work = Path(tmp)
            state = State(work)
            state.write(state.control, {"port": port, "token": "test-key"})
            env = dict(os.environ, ORCA_GPU_STATE=tmp, XDG_CONFIG_HOME=str(work / "config"),
                       XDG_DATA_HOME=str(work / "data"), XDG_CACHE_HOME=str(work / "cache"),
                       XDG_STATE_HOME=str(work / "state"))
            cmd = [sys.executable, str(root / "run_orca_gpu.py"), "launch",
                   "--worktree", tmp, "--opencode", os.environ["ORCA_TEST_OPENCODE"], "--prompt", prompt]
            result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=50)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ORCA_LOCAL_OK", result.stdout)
        self.assertTrue(controller.complete.called)
