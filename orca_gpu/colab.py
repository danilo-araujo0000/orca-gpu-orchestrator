"""REST do Google Colab e protocolo público do Jupyter."""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
import json
from threading import Lock
import time
from urllib.parse import quote, urlsplit
import uuid


API = "https://colaboratory.googleapis.com"
SCOPE = "https://www.googleapis.com/auth/colaboratory"
TOKEN_HEADER = "X-Colab-Runtime-Proxy-Token"
RESULT = "ORCA_GPU_RESULT="
UPLOAD_CHUNK_SIZE = 16 * 1024 * 1024
UPLOAD_WORKERS = 4


class Failure(RuntimeError):
    pass


class HttpFailure(Failure):
    def __init__(self, http_status, category):
        self.status = http_status
        super().__init__(f"{category} retornou HTTP {http_status}.")


class Colab:
    def __init__(self, read_only=False):
        try:
            import google.auth
            from google.auth.transport.requests import Request
            import requests
        except ImportError:
            raise Failure("Instale os extras com python -m pip install .[colab].") from None
        try:
            self.credentials, _ = google.auth.default(
                scopes=[SCOPE + (".readonly" if read_only else "")]
            )
        except google.auth.exceptions.GoogleAuthError:
            raise Failure("ADC ausente. Autorize o OAuth oficial do Colab conforme o README.") from None
        self.auth_request = Request()
        self.auth_errors = google.auth.exceptions.GoogleAuthError
        self.requests = requests
        self.auth_lock = Lock()

    def request(self, method, url, *, headers, timeout=25, **kwargs):
        try:
            result = self.requests.request(method, url, headers=headers, timeout=timeout,
                                           allow_redirects=False, **kwargs)
        except self.requests.exceptions.RequestException:
            raise Failure("Falha de rede na interface autenticada do Colab.") from None
        if not 200 <= result.status_code < 300:
            result.close()
            raise HttpFailure(result.status_code, "Colab")
        return result

    def api(self, method, path, *, version="v1beta", **kwargs):
        url = f"{API}/{version}/{path}"
        if urlsplit(url).hostname != "colaboratory.googleapis.com":
            raise Failure("Host inesperado da API.")
        headers = {}
        try:
            with self.auth_lock:
                self.credentials.before_request(self.auth_request, method, url, headers)
        except (self.auth_errors, OSError):
            raise Failure("Falha na autenticação Google ADC.") from None
        with self.request(method, url, headers=headers, **kwargs) as result:
            return result.json() if result.content else {}

    def eligibility(self, gpu, shape):
        tier = self.api("GET", "subscription").get("tier")
        specs = self.api("GET", "runtimespecs")["runtimeSpecs"]
        key = {"variant": "VARIANT_GPU", "accelerator": gpu, "shape": "SHAPE_" + shape}
        eligible = any(spec["key"] == key and spec.get("eligible") is True for spec in specs)
        return key, eligible, tier

    def create(self, name, request_id, spec):
        return self.api("POST", "runtimes", params={"runtimeId": name, "requestId": request_id},
                        json={"runtimeSpec": spec})

    def operation(self, name):
        if not name.startswith("operations/"):
            raise Failure("Identificador inválido de operação Colab.")
        return self.api("GET", name, version="v1")

    def runtime(self, name):
        return self.api("GET", "runtimes/" + name)

    def delete(self, name):
        self.api("DELETE", "runtimes/" + name)


def runtime_url(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    trusted = ("r.colab.dev", "google.com", "googleusercontent.com", "googleapis.com")
    if (parts.scheme != "https" or parts.username or parts.password or parts.port not in (443, None)
            or parts.query or parts.fragment or not any(host.endswith("." + x) for x in trusted)):
        raise Failure("URL inesperada no connectionInfo do Colab.")
    return url.rstrip("/")


def execute_reply(socket, request_id, deadline, clock=time.monotonic):
    output = ""
    reply = None
    idle = False
    while reply is None or not idle:
        remaining = deadline - clock()
        if remaining <= 0:
            raise Failure("Tempo limite da execução Jupyter.")
        socket.settimeout(remaining)
        message = json.loads(socket.recv())
        if message.get("parent_header", {}).get("msg_id") != request_id:
            continue
        kind = message.get("msg_type") or message.get("header", {}).get("msg_type")
        content = message.get("content", {})
        if kind == "stream" and content.get("name") == "stdout":
            output += content.get("text", "")
            if len(output) > 8 * 1024 * 1024:
                raise Failure("Resposta Jupyter maior que o limite local.")
        elif kind == "execute_reply":
            reply = content
        elif kind == "status" and content.get("execution_state") == "idle":
            idle = True
    if reply.get("status") != "ok":
        error_type = reply.get("ename", "")
        kind = f" ({error_type})" if isinstance(error_type, str) and error_type.isidentifier() and len(error_type) < 64 else ""
        raise Failure(f"Execução no Colab falhou{kind}. Consulte o log do bootstrap ou encerre a sessão.")
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT):
            return json.loads(line[len(RESULT):])
    raise Failure("O kernel encerrou a execução sem devolver um resultado.")


class Jupyter:
    def __init__(self, api, name):
        self.api, self.name = api, name
        self.connection = None
        self.connection_lock = Lock()
        self.kernel = None
        self.dirs = set()
        self.session = str(uuid.uuid4())
        self.socket = None
        self.socket_credentials = None
        self.last_execution = 0.0

    def connect(self):
        with self.connection_lock:
            if self.connection:
                expires = datetime.fromisoformat(self.connection["expireTime"].replace("Z", "+00:00"))
                if (expires - datetime.now(timezone.utc)).total_seconds() > 90:
                    return self.connection
            self.connection = self.api.runtime(self.name)["connectionInfo"]
            return self.connection

    def http(self, method, path, *, byte_range=None, **kwargs):
        info = self.connect()
        headers = {TOKEN_HEADER: info["token"]}
        if byte_range is not None:
            start, end = byte_range
            headers["Range"] = f"bytes={start}-{end}"
        return self.api.request(method, runtime_url(info["url"]) + path,
                                headers=headers, **kwargs)

    def close_channel(self):
        if self.socket is not None:
            try:
                self.socket.close(timeout=1)
            finally:
                self.socket = None
                self.socket_credentials = None

    def execute(self, code, timeout=60):
        import websocket

        if self.kernel is None:
            with self.http("POST", "/api/kernels", json={"name": "python3"}) as res:
                self.kernel = quote(res.json()["id"], safe="")
        info = self.connect()
        request_id = str(uuid.uuid4())
        try:
            if self.socket_credentials is not info or time.monotonic() - self.last_execution > 60:
                self.close_channel()
            if self.socket is None:
                url = "wss" + runtime_url(info["url"])[5:]
                url += f"/api/kernels/{self.kernel}/channels?session_id={self.session}"
                self.socket = websocket.create_connection(
                    url, timeout=min(timeout, 25), suppress_origin=True,
                    redirect_limit=0, header={TOKEN_HEADER: info["token"]})
                self.socket_credentials = info
            self.socket.settimeout(min(timeout, 25))
            self.socket.send(json.dumps({
                "header": {"msg_id": request_id, "msg_type": "execute_request",
                           "session": self.session, "username": "orca-gpu", "version": "5.3",
                           "date": datetime.now(timezone.utc).isoformat()},
                "parent_header": {}, "metadata": {}, "channel": "shell",
                "content": {"code": code, "silent": False, "store_history": False,
                            "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}
            }))
            return execute_reply(self.socket, request_id, time.monotonic() + timeout)
        except (OSError, ValueError, websocket.WebSocketException) as exc:
            self.close_channel()
            raise Failure(f"Falha no canal autenticado Jupyter ({type(exc).__name__}).") from None
        finally:
            self.last_execution = time.monotonic()

    def evaluate(self, expression, timeout=60):
        return self.execute(f"print({RESULT!r} + json.dumps({expression}), flush=True)", timeout)

    def download(self, remote, *, byte_range=None):
        return self.http("GET", "/files/content/orca-gpu/models/" + quote(remote),
                         byte_range=byte_range, stream=True)

    def upload(self, remote, source, checkpoint):
        path = "content/orca-gpu/models/" + remote + ".orca-part"
        if source.stat().st_size > UPLOAD_CHUNK_SIZE * UPLOAD_WORKERS:
            self.upload_shards(path + "s", source, checkpoint)
            return
        self.ensure_directories(path)
        target = "/api/contents/" + quote(path)
        with source.open("rb") as data:
            first = data.read(UPLOAD_CHUNK_SIZE)
            following = data.read(UPLOAD_CHUNK_SIZE)
            part = 1
            while True:
                checkpoint()
                self.upload_part(target, first, (part if following else -1) if following or part > 1 else None)
                if not following:
                    return
                part += 1
                first, following = following, data.read(UPLOAD_CHUNK_SIZE)

    def ensure_directories(self, path):
        parts = path.split("/")
        for end in range(4, len(parts)):
            directory = "/".join(parts[:end])
            if directory in self.dirs:
                continue
            target = "/api/contents/" + quote(directory)
            try:
                self.http("GET", target, params={"content": 0}).close()
            except HttpFailure as exc:
                if exc.status != 404:
                    raise
                self.http("PUT", target, json={"type": "directory"}).close()
            self.dirs.add(directory)

    def upload_part(self, target, data, chunk=None):
        payload = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}
        if chunk is not None:
            payload["chunk"] = chunk
        self.http("PUT", target, json=payload, timeout=55).close()

    def upload_shards(self, directory, source, checkpoint):
        self.ensure_directories(directory + "/part")
        target = "/api/contents/" + quote(directory)
        with source.open("rb") as data, ThreadPoolExecutor(max_workers=UPLOAD_WORKERS) as pool:
            offset = 0
            parts = iter(lambda: data.read(UPLOAD_CHUNK_SIZE), b"")
            while batch := list(islice(parts, UPLOAD_WORKERS)):
                checkpoint()
                writes = [pool.submit(self.upload_part, f"{target}/{offset + i:08d}", part)
                          for i, part in enumerate(batch)]
                for write in writes:
                    write.result()
                offset += len(batch)
