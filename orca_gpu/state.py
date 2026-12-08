"""Estado local atômico e exclusão mútua entre terminais."""

from contextlib import contextmanager
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import tempfile

from .colab import Failure


def state_dir():
    if os.getenv("ORCA_GPU_STATE"):
        return Path(os.environ["ORCA_GPU_STATE"]).expanduser().absolute()
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "orca-gpu-orchestrator"
    return Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state")) / "orca-gpu-orchestrator"


class State:
    def __init__(self, folder):
        self.folder = folder
        self.record = folder / "runtime.json"
        self.control = folder / "control.json"

    def read(self, path):
        try:
            return json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return None

    def write(self, path, value):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.folder, delete=False) as tmp:
            source = Path(tmp.name)
            json.dump(value, tmp)
        try:
            source.replace(path)
        finally:
            source.unlink(missing_ok=True)

    @contextmanager
    def lock(self):
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.folder / "supervisor.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    raise Failure("Já existe um supervisor local em execução. Use status, launch ou stop.") from None
            else:
                import fcntl
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise Failure("Já existe um supervisor local em execução. Use status, launch ou stop.") from None
            yield

    def logger(self):
        logger = logging.getLogger("orca_gpu.supervisor")
        handler = RotatingFileHandler(self.folder / "events.log", maxBytes=512_000, backupCount=3,
                                      encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        return logger, handler
