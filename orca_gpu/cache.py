"""Cache em diretório privado sincronizado pelo Google Drive para computador."""

import hashlib
import json
from pathlib import Path
import re
import tempfile

from .colab import Failure
from .remote import model_manifest_hashes


DOWNLOAD_RANGE_SIZE = 64 * 1024 * 1024


def entries(model, metadata):
    family, tag = model.split(":")
    manifest = f"manifests/registry.ollama.ai/library/{family}/{tag}"
    if not isinstance(metadata, dict) or manifest not in metadata or len(metadata) < 2:
        raise Failure("Índice de cache inválido.")
    blobs = {}
    for name, item in metadata.items():
        if (not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                or not 0 < item[0] < 80 * 1024**3 or not isinstance(item[1], str)
                or not re.fullmatch(r"[0-9a-f]{64}", item[1])):
            raise Failure("Metadados de cache inválidos.")
        if name != manifest:
            if name != "blobs/sha256-" + item[1]:
                raise Failure("Caminho de cache inesperado.")
            blobs[name] = item
    # Ollama must never see a manifest pointing to a half-transferred model.
    if metadata[manifest][1] not in model_manifest_hashes(model):
        raise Failure("O manifesto não corresponde à versão fixada do modelo.")
    return {**blobs, manifest: metadata[manifest]}


class DriveCache:
    def __init__(self, root):
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise Failure("Escolha um diretório acessível sincronizado pelo Google Drive.")
        self.root = root / "orca-gpu-cache-v1"

    def index(self, model):
        return self.root / model.replace(":", "_") / "index.json"

    def restore(self, jupyter, model, checkpoint):
        index = self.index(model)
        if not index.exists():
            return False
        try:
            metadata = entries(model, json.loads(index.read_text("utf-8")))
        except (ValueError, OSError) as exc:
            raise Failure("O índice do cache do Drive não pôde ser lido.") from exc
        for size, checksum in metadata.values():
            source = self.root / "objects" / checksum
            if not source.is_file() or source.stat().st_size != size:
                raise Failure("Cache incompleto. Verifique a sincronização do Google Drive.")
        for name, (_, checksum) in metadata.items():
            checkpoint()
            jupyter.upload(name, self.root / "objects" / checksum, checkpoint)
        jupyter.evaluate(f"verify_restore({metadata!r})", timeout=580)
        return True

    def publish(self, jupyter, model, metadata, checkpoint):
        metadata = entries(model, metadata)
        for name, (size, checksum) in metadata.items():
            checkpoint()
            destination = self.root / "objects" / checksum
            if destination.is_file() and destination.stat().st_size == size:
                continue
            self.write_object(jupyter, name, destination, size, checksum, checkpoint)
        index = self.index(model)
        index.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=index.parent) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(metadata, tmp)
        try:
            tmp_path.replace(index)
        finally:
            tmp_path.unlink(missing_ok=True)

    @staticmethod
    def write_object(jupyter, name, destination, size, checksum, checkpoint):
        destination.parent.mkdir(parents=True, exist_ok=True)
        hashed = hashlib.sha256()
        received = 0
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("wb", delete=False, dir=destination.parent) as tmp:
                tmp_path = Path(tmp.name)
                for start in range(0, size, DOWNLOAD_RANGE_SIZE):
                    checkpoint()
                    end = min(size, start + DOWNLOAD_RANGE_SIZE) - 1
                    byte_range = (start, end) if size > DOWNLOAD_RANGE_SIZE else None
                    with jupyter.download(name, byte_range=byte_range) as source:
                        if byte_range is not None and (source.status_code != 206 or
                                source.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                            raise Failure("O proxy do Colab não confirmou a faixa de bytes solicitada.")
                        for chunk in source.iter_content(4 * 1024 * 1024):
                            checkpoint()
                            received += len(chunk)
                            if received > end + 1:
                                raise Failure("Objeto do Colab maior que o tamanho esperado.")
                            tmp.write(chunk)
                            hashed.update(chunk)
                    if received != end + 1:
                        raise Failure("Objeto do Colab menor que o tamanho esperado.")
            if (received, hashed.hexdigest()) != (size, checksum):
                raise Failure("Integridade do objeto baixado divergente.")
            tmp_path.replace(destination)
        finally:
            if tmp_path:
                tmp_path.unlink(missing_ok=True)
