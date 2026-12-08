"""Exercise the CLI and authenticated gateway with an offline model substitute."""

import argparse
import json
import logging
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from orca_gpu.gateway import Gateway
from orca_gpu.remote import QWEN_9B
from orca_gpu.state import State
from orca_gpu.supervisor import Controller


class DemoKernel:
    def evaluate(self, _expression, _timeout):
        return {
            "id": "demo",
            "model": QWEN_9B,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Resposta simulada do Qwen."},
                "finish_reason": "stop",
            }],
        }


def cli_json(command, env, *args):
    result = subprocess.run([*command, *args], env=env, check=True, capture_output=True,
                            encoding="utf-8", timeout=15)
    return json.loads(result.stdout)


def connect(workspace, command, env):
    controller = Controller(logging.getLogger(__name__), 60, "demo-local")
    controller.jupyter = DemoKernel()
    controller.set("ready", {"model": QWEN_9B, "context": 8192})
    token = secrets.token_urlsafe(32)
    with Gateway(controller, token) as gateway:
        listener = Thread(target=gateway.serve_forever, daemon=True)
        listener.start()
        try:
            state = State(workspace)
            state.write(state.control, {"port": gateway.server_port, "token": token})
            status = cli_json(command, env, "status")
            if status["phase"] != "ready":
                raise RuntimeError("O status não reconheceu o gateway local.")
            base = f"http://127.0.0.1:{gateway.server_port}"
            client = build_opener(ProxyHandler({}))
            try:
                with client.open(base + "/v1/models", timeout=3):
                    raise RuntimeError("O gateway aceitou uma chamada sem autenticação.")
            except HTTPError as error:
                if error.code != 401:
                    raise
            data = json.dumps({"model": QWEN_9B,
                               "messages": [{"role": "user", "content": "Olá, demo."}]}).encode()
            request = Request(base + "/v1/chat/completions", data=data, headers={
                "Authorization": "Bearer " + token, "Content-Type": "application/json",
            })
            with client.open(request, timeout=3) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            stopped = cli_json(command, env, "stop")
            if stopped["phase"] != "stopped" or not controller.stop.wait(timeout=2):
                raise RuntimeError("O gateway não confirmou o encerramento.")
            return {"status": status["phase"], "host": "127.0.0.1",
                    "without_token": 401, "simulated_reply": answer, "final_status": stopped["phase"]}
        finally:
            gateway.shutdown()
            listener.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", help="Executável instalado, como debrew ou orca-gpu.")
    args = parser.parse_args()
    command = [args.cli] if args.cli else [sys.executable, "-m", "orca_gpu"]
    with TemporaryDirectory(prefix="orca-gpu-demo-") as scratch:
        workspace = Path(scratch)
        env = dict(os.environ, ORCA_GPU_STATE=scratch, PYTHONUTF8="1")
        plan = cli_json(command, env, "start", "--gpu", "T4", "--model", QWEN_9B,
                        "--dry-run", "--balance-ccu", "25", "--rate-ccu-hour", "2",
                        "--approve-ccu", "3")
        if plan["provisioned"] or plan["active_seconds_with_buffer"] != 5280:
            raise RuntimeError("O planejamento retornou um resultado inesperado.")
        launch = cli_json(command, env, "launch", "--dry-run", "--worktree", scratch)
        connected = connect(workspace, command, env)
    print(json.dumps({"mode": "offline", "plan": plan, "opencode_provider": launch["provider"],
                      "gateway": connected},
                     ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
