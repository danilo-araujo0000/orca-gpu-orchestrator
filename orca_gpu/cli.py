import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, ProxyHandler, build_opener

from .cache import DriveCache
from .colab import Colab, Failure
from .remote import PROFILES, QWEN_9B, profile_spec
from .state import State, state_dir
from .supervisor import IDLE_SECONDS, MAX_SECONDS, RESERVE, budget, cleanup, parse_decimal, supervise


def money(value):
    try:
        return parse_decimal(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def parser():
    root = argparse.ArgumentParser(prog="orca-gpu", description="Colab autenticado para Orca e OpenCode.")
    sub = root.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--gpu", choices=PROFILES, default="A100")
    start.add_argument("--model", choices=(QWEN_9B,), help="Perfil alternativo de 9B para a T4.")
    start.add_argument("--shape", choices=("STANDARD", "HIGHMEM"), default="STANDARD")
    start.add_argument("--balance-ccu", type=money)
    start.add_argument("--rate-ccu-hour", type=money)
    start.add_argument("--approve-ccu", type=money)
    start.add_argument("--drive-cache", default=os.getenv("ORCA_GPU_DRIVE"))
    start.add_argument("--dry-run", action="store_true")
    start.add_argument("--interactive", type=Path, metavar="ARQUIVO_IPYNB",
                       help="Gera a alternativa de notebook. Não conecta nem provisiona.")
    status = sub.add_parser("status")
    status.add_argument("--check-colab", action="store_true")
    status.add_argument("--gpu", choices=PROFILES, default="A100")
    status.add_argument("--shape", choices=("STANDARD", "HIGHMEM"), default="STANDARD")
    sub.add_parser("stop")
    launch = sub.add_parser("launch")
    launch.add_argument("--worktree", type=Path, default=Path.cwd())
    launch.add_argument("--opencode", default=os.getenv("ORCA_GPU_OPENCODE", "opencode"))
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--prompt", help="Executa um comando não interativo explicitamente solicitado.")
    return root


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)


def control(session, operation, method="GET"):
    if not session:
        raise Failure("Supervisor local indisponível.")
    url = f"http://127.0.0.1:{int(session['port'])}/control/{operation}"
    req = Request(url, method=method, headers={"Authorization": "Bearer " + session["token"]})
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=4) as res:
            return json.load(res)
    except (ValueError, URLError, OSError):
        raise Failure("Supervisor local indisponível.") from None


def stop(state, session):
    try:
        control(session, "stop", "POST")
    except Failure:
        with state.lock():
            record = state.read(state.record)
            if not record:
                show({"phase": "stopped"})
                return
            cleanup(Colab(), state, record)
            show({"phase": "stopped"})
        return
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if not state.read(state.record):
            show({"phase": "stopped"})
            return
        time.sleep(0.5)
    raise Failure("Desligamento ainda sem confirmação. Consulte status e tente stop novamente.")


def launch_config(port, model, context):
    return {
        "model": "orca-colab/" + model,
        "small_model": "orca-colab/" + model,
        "providers": {"orca-colab": {
            "name": "Colab privado",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": f"http://127.0.0.1:{port}/v1",
                         "apiKey": "{env:ORCA_GPU_BEARER}", "encoding": "none", "headerTimeout": 130000},
            "models": {model: {"capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                               "limit": {"context": context, "output": min(4096, context // 4)}}},
        }},
    }


def launch(args, session):
    cwd = args.worktree.resolve(strict=True)
    if not cwd.is_dir():
        raise Failure("O worktree precisa ser um diretório.")
    if args.dry_run:
        show({"worktree": str(cwd), "provider": "orca-colab", "private": "127.0.0.1", "opencode": args.opencode})
        return 0
    active = control(session, "status")
    if active["phase"] != "ready":
        raise Failure("Aguarde status ready antes de abrir o OpenCode.")
    executable = shutil.which(args.opencode)
    if not executable:
        raise Failure("OpenCode v2 não encontrado. Use --opencode com o caminho do binário.")
    config = launch_config(session["port"], active["model"], active["context"])
    env = dict(os.environ, ORCA_GPU_BEARER=session["token"],
               OPENCODE_CONFIG_CONTENT=json.dumps(config))
    command = [executable, "--standalone"]
    if args.prompt is not None:
        command += ["run", "--model", config["model"], "--", args.prompt]
    else:
        command += ["--model", config["model"]]
    return subprocess.run(command, cwd=cwd, env=env).returncode


def run(args):
    state = State(state_dir())
    session = state.read(state.control)
    if args.command == "start":
        minimum, model, context = profile_spec(args.gpu, args.model)
        estimate = None
        if any(value is not None for value in (args.balance_ccu, args.rate_ccu_hour, args.approve_ccu)):
            estimate = budget(args.balance_ccu, args.rate_ccu_hour, args.approve_ccu)
        if args.dry_run:
            show({"gpu": args.gpu, "shape": args.shape, "idle_seconds": IDLE_SECONDS,
                  "max_seconds": MAX_SECONDS, "reserve_ccu": int(RESERVE), "fallback": False,
                  "reuse": "launch", "active_seconds_with_buffer": estimate,
                  "model_subject_to_vram": model, "minimum_free_vram_mib": minimum,
                  "context": context, "provisioned": False})
            return 0
        if args.interactive:
            from .notebook import write_notebook
            write_notebook(args.interactive, args.gpu, args.model)
            show({"notebook": str(args.interactive), "provisioned": False})
            return 0
        if estimate is None:
            budget(None, None, None)
        if not args.drive_cache:
            raise Failure("Aponte --drive-cache para uma pasta sincronizada no Google Drive.")
        cache = DriveCache(args.drive_cache)
        supervise(Colab(), state, cache, gpu=args.gpu, shape=args.shape, lifespan=estimate,
                  selected_model=args.model)
    elif args.command == "status":
        try:
            status = control(session, "status")
        except Failure:
            record = state.read(state.record)
            status = ({"phase": "cleanup-needed", "runtime": record["runtime"]}
                      if record else {"phase": "stopped"})
        if args.check_colab:
            spec, eligible, tier = Colab(read_only=True).eligibility(args.gpu, args.shape)
            status["colab"] = {"spec": spec, "eligible": eligible, "tier": tier,
                               "balance_ccu": None, "rate_ccu_hour": None}
        show(status)
    elif args.command == "stop":
        stop(state, session)
    elif args.command == "launch":
        return launch(args, session)
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (Failure, OSError, ValueError) as exc:
        parser().exit(1, f"orca-gpu: {exc}\n")
