"""Ciclo de vida de um runtime criado pelo projeto."""

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import secrets
import threading
import time
import uuid

from . import remote
from .colab import Failure, HttpFailure, Jupyter, RESULT
from .gateway import Gateway


RESERVE = Decimal(10)
MAX_SECONDS = 4 * 3600
IDLE_SECONDS = 300
STOP_BUFFER = 120


def parse_decimal(value):
    try:
        parsed = Decimal(value)
        if not parsed.is_finite() or parsed <= 0 or parsed > 1_000_000:
            raise InvalidOperation
        return parsed
    except InvalidOperation:
        raise ValueError("Informe um número positivo e finito.") from None


def budget(balance, rate, approved):
    if any(value is None for value in (balance, rate, approved)):
        raise Failure("Start requer saldo recente, taxa real da GPU e teto explicitamente autorizado.")
    spend = min(balance - RESERVE, approved)
    if spend <= 0:
        raise Failure("Saldo insuficiente para manter a reserva de 10 CCUs.")
    seconds = min(MAX_SECONDS, int(spend * 3600 / rate)) - STOP_BUFFER
    if seconds < 60:
        raise Failure("O orçamento comporta menos de 1 min após a margem de encerramento.")
    return seconds


def cleanup(api, state, record, wait=30):
    name = record["runtime"]
    deadline = time.monotonic() + wait
    while True:
        operation = record.get("operation")
        final = record.get("allocated", False)
        if not final and operation:
            response = api.operation(operation)
            if response.get("done"):
                if "error" in response:
                    state.record.unlink(missing_ok=True)
                    return
                final = True
            else:
                if time.monotonic() >= deadline:
                    raise Failure("A operação de criação ainda está pendente. Execute stop novamente.")
                time.sleep(2)
                continue
        try:
            api.delete(name)
            state.record.unlink(missing_ok=True)
            return
        except HttpFailure as exc:
            if exc.status != 404:
                raise
            if final:
                state.record.unlink(missing_ok=True)
                return
        if time.monotonic() >= deadline:
            raise Failure("Criação sem desfecho confirmado. Execute stop novamente e confira os runtimes no Colab.")
        time.sleep(2)


class Controller:
    def __init__(self, logger, lifespan, name):
        self.logger = logger
        self.name = name
        self.stop = threading.Event()
        self.request_lock = threading.Lock()
        self.guard = threading.Lock()
        self.started = self.last_activity = time.monotonic()
        self.deadline = self.started + lifespan
        self.phase, self.profile, self.problem = "provisioning", {}, None
        self.jupyter = None

    def set(self, phase, profile=None, problem=None):
        with self.guard:
            self.phase = phase
            self.problem = problem
            if profile:
                self.profile = profile
            self.last_activity = time.monotonic()
        self.logger.info("phase=%s diagnosis=%s", phase, problem or "none")

    def status(self):
        now = time.monotonic()
        with self.guard:
            return {"phase": self.phase, "runtime": self.name, **self.profile,
                    "time_left_seconds": max(0, int(self.deadline - now)),
                    "busy": self.request_lock.locked(), "problem": self.problem}

    def exit_reason(self):
        now = time.monotonic()
        if self.stop.is_set():
            return "stop"
        if now >= self.deadline:
            return "budget-or-duration"
        with self.guard:
            if (self.phase == "ready" and not self.request_lock.locked()
                    and now - self.last_activity >= IDLE_SECONDS):
                return "idle"
        return None

    def checkpoint(self):
        if self.exit_reason():
            raise Failure("Sessão encerrando por comando ou limite.")

    def complete(self, payload):
        try:
            self.checkpoint()
            payload = json.dumps(payload, ensure_ascii=True, allow_nan=False)
            timeout = max(1, min(110, int(self.deadline - time.monotonic()) - 2))
            return self.jupyter.evaluate(f"complete(json.loads({payload!r}), {timeout})", timeout + 2)
        except Failure:
            self.logger.warning("inference_failed")
            raise
        finally:
            with self.guard:
                self.last_activity = time.monotonic()

    def bootstrap(self, api, gpu, cache, selected_model=None):
        try:
            self.set("bootstrap")
            self.jupyter = Jupyter(api, self.name)
            source = Path(remote.__file__).read_text("utf-8")
            self.jupyter.execute(source + f"\nprint({RESULT!r} + 'true', flush=True)", 30)
            self.checkpoint()
            self.jupyter.evaluate(f"arm_guard({max(1, int(self.deadline - time.monotonic()))})")
            self.set("installing")
            profile = self.jupyter.evaluate(f"prepare({gpu!r}, {selected_model!r})", 475)
            self.checkpoint()
            model = profile["model"]
            self.set("restoring", profile)
            restored = cache.restore(self.jupyter, model, self.checkpoint)
            self.logger.info("cache=%s", "hit" if restored else "miss")
            self.set("loading", profile)
            result = self.jupyter.evaluate("finish()", 690)
            self.checkpoint()
            # On warm starts the cache is already in Drive. Cold starts must persist it first.
            if not restored:
                self.set("caching", profile)
                cache.publish(self.jupyter, model, result["cache"], self.checkpoint)
            self.checkpoint()
            self.jupyter.evaluate("mark_ready()")
            self.set("ready", {**profile, "size_vram": result["size_vram"]})
        except Exception as exc:
            message = str(exc) if isinstance(exc, Failure) else type(exc).__name__
            self.set("failed", problem=message)
            self.stop.set()


def supervise(api, state, cache, *, gpu, shape, lifespan, selected_model=None):
    with state.lock():
        record = state.read(state.record)
        if record:
            raise Failure("Há um runtime anterior para reconciliar. Use stop antes de criar outro.")
        spec, eligible, tier = api.eligibility(gpu, shape)
        if not eligible:
            raise Failure("A configuração solicitada não está elegível nesta conta. Nenhum fallback.")
        logger, log_handler = state.logger()
        name = "orca-gpu-" + uuid.uuid4().hex[:24]
        controller = Controller(logger, lifespan, name)
        token = secrets.token_urlsafe(32)
        listener = Gateway(controller, token)
        thread = threading.Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        record = {"runtime": name, "request_id": str(uuid.uuid4()), "created": time.time()}
        attempted = False
        try:
            state.write(state.control, {"port": listener.server_port, "token": token})
            state.write(state.record, record)
            print(f"Supervisor em primeiro plano para {name}. Use status, launch ou stop em outro terminal.", flush=True)
            logger.info("tier=%s accelerator=%s active_seconds=%s", tier, gpu, lifespan)
            controller.checkpoint()
            attempted = True
            try:
                operation = api.create(name, record["request_id"], spec)
            except HttpFailure as exc:
                if exc.status in (400, 401, 403, 412, 429):
                    attempted = False
                raise
            record["operation"] = operation["name"]
            state.write(state.record, record)
            while not operation.get("done"):
                if controller.stop.wait(2):
                    controller.checkpoint()
                controller.checkpoint()
                operation = api.operation(record["operation"])
            if operation.get("error"):
                attempted = False
                reasons = {detail.get("reason") for detail in operation["error"].get("details", [])
                           if isinstance(detail, dict)}
                if "NO_RUNTIMES" in reasons:
                    logger.warning("allocation_failed reason=NO_RUNTIMES")
                    raise Failure(f"O Colab não disponibilizou um runtime {gpu} {shape} nesta tentativa (NO_RUNTIMES).")
                logger.warning("allocation_failed")
                raise Failure("O Colab recusou a alocação. Consulte elegibilidade, capacidade e cota.")
            record["allocated"] = True
            state.write(state.record, record)
            worker = threading.Thread(target=controller.bootstrap, args=(api, gpu, cache, selected_model),
                                      daemon=True)
            worker.start()
            while not (reason := controller.exit_reason()):
                controller.stop.wait(1)
            if controller.phase == "failed":
                raise Failure(controller.problem or "Bootstrap falhou.")
            logger.info("shutdown=%s", reason)
        except KeyboardInterrupt:
            logger.info("shutdown=keyboard-interrupt")
        finally:
            controller.stop.set()
            listener.shutdown()
            listener.server_close()
            state.control.unlink(missing_ok=True)
            try:
                if attempted:
                    cleanup(api, state, record)
                    logger.info("runtime_released")
                    print("Runtime encerrado.", flush=True)
                else:
                    state.record.unlink(missing_ok=True)
            except Failure:
                logger.error("runtime_release_unconfirmed")
                raise
            finally:
                logger.removeHandler(log_handler)
                log_handler.close()
