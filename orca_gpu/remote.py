"""Executado no kernel Colab, sem dependências extras."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from urllib.request import Request, ProxyHandler, build_opener


VERSION = "0.40.21"
ARCHIVE_HASH = "cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b"
ROOT = Path("/content/orca-gpu")
MODELS = ROOT / "models"
ADDRESS = "127.0.0.1:11435"
OPENER = build_opener(ProxyHandler({}))


def disconnect():
    from google.colab import runtime

    runtime.unassign()


def arm_guard(seconds):
    global _lease
    if "_lease" in globals():
        return True
    _lease = {"deadline": time.monotonic() + seconds, "ready": None, "busy": threading.Lock()}
    threading.Thread(target=watch_lease, daemon=True).start()
    return True


def mark_ready():
    _lease["ready"] = time.monotonic()
    return True


def watch_lease():
    while True:
        now = time.monotonic()
        ready = _lease["ready"]
        idle = ready is not None and not _lease["busy"].locked() and now - ready >= 300
        if now >= _lease["deadline"] or idle:
            try:
                disconnect()
                return
            except Exception as exc:
                ROOT.mkdir(parents=True, exist_ok=True)
                with (ROOT / "watchdog.log").open("a") as log:
                    print("Disconnect failed:", type(exc).__name__, file=log)
                time.sleep(15)
        else:
            time.sleep(1)

# accelerator -> (minimum free MiB, model, context)
QWEN_9B = "qwen3.5:9b-q4_K_M"
PROFILES = {
    "A100": (28000, "qwen3-coder:30b-a3b-q4_K_M", 16384),
    "L4": (20500, "qwen3-coder:30b-a3b-q4_K_M", 8192),
    "T4": (10500, "qwen3.5:4b", 8192),
}
MANIFEST_HASHES = {
    "qwen3-coder:30b-a3b-q4_K_M": "06c1097efce0431c2045fe7b2e5108366e43bee1b4603a7aded8f21689e90bca",
    "qwen2.5-coder:7b": "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364",
    "qwen3.5:4b": "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04",
    QWEN_9B: "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90",
}
CANONICAL_MANIFEST_HASHES = {
    "qwen3-coder:30b-a3b-q4_K_M": "b817bfb0a29bea1dab304bf05c308cd9224041bfb9f8403d41c8d85ad6e4bd47",
    "qwen2.5-coder:7b": "4b783d247ae34e73e3fbaabbf824e5239170af754d5177b3f714ba63c780ed69",
}
WRAPPED_MANIFEST_HASHES = {
    "qwen3-coder:30b-a3b-q4_K_M": "39391f5800eab8bbbad232c97f24d932a83499033c0f68c41892e6fbc6a45b77",
    "qwen2.5-coder:7b": "7de20c40ef02096b4b01891346b581e2dc704f105df5bc6765be0a28e5121570",
}
INSTALLED_MANIFEST_HASHES = {
    "qwen3.5:4b": "e0b8c85c75aad2573ff49bec177ebb1013772fba665a53d64c04266439a2222d",
}


def model_manifest_hashes(model):
    return (MANIFEST_HASHES[model], CANONICAL_MANIFEST_HASHES.get(model),
            WRAPPED_MANIFEST_HASHES.get(model), INSTALLED_MANIFEST_HASHES.get(model))


def profile_spec(expected, selected_model=None):
    if selected_model is None:
        return PROFILES[expected]
    if expected == "T4" and selected_model == QWEN_9B:
        return 10500, QWEN_9B, 8192
    raise ValueError("O perfil Qwen3.5 9B está disponível somente para a GPU T4.")


def nvidia_profile(expected, inventory, selected_model=None):
    minimum, model, context = profile_spec(expected, selected_model)
    for line in inventory.splitlines():
        index, name, total, free = [col.strip() for col in line.split(",")]
        if expected in name.split() or any(part.startswith(expected + "-") for part in name.split()):
            if int(total) >= minimum and int(free) >= minimum:
                return {"index": index, "gpu": name, "total_mib": int(total),
                        "free_mib": int(free), "model": model, "context": context}
    raise RuntimeError("A GPU solicitada não foi encontrada com VRAM livre suficiente.")


def detect_gpu(expected, selected_model=None):
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True, timeout=10
    )
    return nvidia_profile(expected, inventory, selected_model)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def get_json(path, payload=None, timeout=5):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request("http://" + ADDRESS + path, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as response:
        return json.load(response)


def extract_ollama(archive, target):
    if shutil.which("zstd"):
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(target)],
                       check=True, capture_output=True)
        return
    try:
        import zstandard
    except ImportError:
        dependency_dir = ROOT / "python-deps"
        subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-input",
                        "install", "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
                        "--no-deps", "--target", str(dependency_dir), "zstandard==0.26.0"],
                       check=True, timeout=60, capture_output=True)
        sys.path.insert(0, str(dependency_dir))
        import zstandard
    with archive.open("rb") as compressed:
        with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as package:
                package.extractall(path=target, filter="data")


def install():
    install_dir = ROOT / ("ollama-" + VERSION)
    exe = install_dir / "bin/ollama"
    if exe.is_file():
        return exe
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        staging = Path(tmp)
        archive = staging / "ollama.tar.zst"
        url = f"https://github.com/ollama/ollama/releases/download/v{VERSION}/ollama-linux-amd64.tar.zst"
        subprocess.run(["curl", "-fLsS", "--proto", "=https", "--proto-redir", "=https",
                        "--max-time", "300", "-o", str(archive), url],
                       check=True, capture_output=True)
        if digest(archive) != ARCHIVE_HASH:
            raise RuntimeError("Checksum do instalador do Ollama divergente.")
        unpacked = staging / "ollama"
        unpacked.mkdir()
        extract_ollama(archive, unpacked)
        if not (unpacked / "bin/ollama").is_file():
            raise RuntimeError("Binário ausente no pacote do Ollama.")
        unpacked.rename(install_dir)
    return exe


def prepare(expected, selected_model=None):
    global service, profile
    if "service" in globals() and service.poll() is None:
        if (profile["requested"] != expected
                or profile["model"] != profile_spec(expected, selected_model)[1]):
            raise RuntimeError("O Ollama do kernel já está associado a outro perfil.")
        get_json("/api/version")
        return profile
    profile = detect_gpu(expected, selected_model)
    profile["requested"] = expected
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "blobs").mkdir(exist_ok=True)
    exe = install()
    env = dict(os.environ, OLLAMA_HOST=ADDRESS, OLLAMA_MODELS=str(MODELS),
               CUDA_VISIBLE_DEVICES=profile["index"], OLLAMA_CONTEXT_LENGTH=str(profile["context"]),
               OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NO_CLOUD="1",
               OLLAMA_KEEP_ALIVE="5m")
    if expected == "T4":
        # The bundled CUDA 12 runner completed warm-up on the Colab T4.
        env["OLLAMA_LLM_LIBRARY"] = "cuda_v12"
    with (ROOT / "ollama.log").open("ab") as log:
        service = subprocess.Popen([str(exe), "serve"], env=env, stdout=log, stderr=log,
                                   start_new_session=True)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if service.poll() is not None:
                break
            if get_json("/api/version").get("version") == VERSION and service.poll() is None:
                return profile
        except OSError:
            pass
        time.sleep(0.5)
    if service.poll() is None:
        service.terminate()
    raise RuntimeError("Ollama não iniciou. Consulte /content/orca-gpu/ollama.log.")


def cache_files(model):
    family, tag = model.split(":")
    manifest = Path("manifests/registry.ollama.ai/library") / family / tag
    path = MODELS / manifest
    if not path.is_file():
        return {}
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    metadata = json.loads(raw)
    if checksum == INSTALLED_MANIFEST_HASHES.get(model):
        original = MODELS / "blobs" / ("sha256-" + MANIFEST_HASHES[model])
        if digest(original) != MANIFEST_HASHES[model]:
            raise RuntimeError("Falha na integridade do manifesto original do Qwen.")
    elif checksum != MANIFEST_HASHES[model]:
        # Ollama can append the original registry manifest as a provenance layer.
        # Both canonical forms pin the config and all ordered layers.
        metadata = {key: metadata[key] for key in ("schemaVersion", "mediaType", "config", "layers")}
        canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        checksum = hashlib.sha256(canonical).hexdigest()
        if checksum not in (CANONICAL_MANIFEST_HASHES.get(model), WRAPPED_MANIFEST_HASHES.get(model)):
            raise RuntimeError("O manifesto da versão Qwen divergiu do digest esperado.")
        if checksum == WRAPPED_MANIFEST_HASHES[model]:
            original = MODELS / "blobs" / ("sha256-" + MANIFEST_HASHES[model])
            if digest(original) != MANIFEST_HASHES[model]:
                raise RuntimeError("Falha na integridade do manifesto original do Qwen.")
        if canonical != raw:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                staged = Path(temp.name)
                temp.write(canonical)
            try:
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    layers = [metadata["config"], *metadata["layers"]]
    return {manifest.as_posix(): [path.stat().st_size, checksum], **{
        "blobs/" + layer["digest"].replace(":", "-"): [layer["size"], layer["digest"].split(":")[1]]
        for layer in layers
    }}


def verify_restore(entries):
    # The manifest is transferred last. A failed restore never replaces a valid blob.
    for name, (size, checksum) in entries.items():
        target = MODELS / name
        partial = target.with_name(target.name + ".orca-part")
        shards = partial.with_name(partial.name + "s")
        if shards.is_dir():
            with partial.open("wb") as joined:
                for shard in sorted(shards.iterdir()):
                    with shard.open("rb") as data:
                        shutil.copyfileobj(data, joined)
        if partial.stat().st_size != size or digest(partial) != checksum:
            raise RuntimeError("Integridade do cache restaurado falhou.")
        partial.replace(target)
        if shards.is_dir():
            shutil.rmtree(shards)
    return True


def finish():
    model = profile["model"]
    entry = next((item for item in get_json("/api/tags")["models"] if item["name"] == model), None)
    if not entry:
        get_json("/api/pull", {"model": model, "stream": False}, timeout=580)
    cache = cache_files(model)
    if not cache:
        raise RuntimeError("O manifesto do Qwen não apareceu no disco.")
    metadata = get_json("/api/show", {"model": model})
    if "tools" not in metadata.get("capabilities", []):
        raise RuntimeError("O modelo selecionado não anunciou suporte a ferramentas.")
    request = {"model": model, "messages": [{"role": "user", "content": "Reply OK."}],
               "stream": False, "options": {"num_ctx": profile["context"], "num_predict": 4}}
    if model in ("qwen3.5:4b", QWEN_9B):
        request["think"] = False
    get_json("/api/chat", request, timeout=90)
    loaded = next((item for item in get_json("/api/ps")["models"] if item["name"] == model), {})
    if not loaded.get("size") or loaded.get("size_vram", 0) < loaded["size"] * .99:
        raise RuntimeError("O modelo não foi carregado integralmente na VRAM.")
    return {"profile": profile, "cache": cache,
            "size_vram": loaded["size_vram"]}


def complete(payload, timeout):
    with _lease["busy"]:
        if time.monotonic() >= _lease["deadline"]:
            raise RuntimeError("Prazo da sessão expirado.")
        try:
            if payload.get("model") in ("qwen3.5:4b", QWEN_9B):
                payload.setdefault("reasoning_effort", "none")
            return get_json("/v1/chat/completions", payload, timeout=timeout)
        finally:
            mark_ready()
