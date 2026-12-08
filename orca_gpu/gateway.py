"""API OpenAI em loopback. O bearer é local e muda a cada sessão."""

from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time

from .colab import Failure


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, controller, token, port=0):
        self.controller = controller
        self.token = ("Bearer " + token).encode()
        super().__init__(("127.0.0.1", port), Handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(20)
        return connection, address


def stream_events(result):
    shared = {"id": result["id"], "created": result.get("created", int(time.time())),
              "model": result["model"], "object": "chat.completion.chunk"}
    deltas = []
    endings = []
    for choice in result["choices"]:
        message = {key: value for key, value in choice["message"].items() if value is not None}
        if "tool_calls" in message:
            message["tool_calls"] = [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]
        deltas.append({"index": choice["index"], "delta": message, "finish_reason": None})
        endings.append({"index": choice["index"], "delta": {}, "finish_reason": choice["finish_reason"]})
    yield dict(shared, choices=deltas)
    yield dict(shared, choices=endings)
    if result.get("usage"):
        yield dict(shared, choices=[], usage=result["usage"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.json(status, {"error": {"message": message, "type": "orca_gpu_error"}})

    def read_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 2 * 1024 * 1024:
            raise ValueError()
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError()
        return body

    def authenticate(self):
        host = self.headers.get("Host", "")
        expected_host = f"127.0.0.1:{self.server.server_port}"
        auth = self.headers.get("Authorization", "").encode()
        if host == expected_host and compare_digest(auth, self.server.token):
            return True
        self.error(401, "Autenticação local necessária.")
        return False

    def do_GET(self):
        if not self.authenticate():
            return
        status = self.server.controller.status()
        if self.path == "/control/status":
            self.json(200, status)
        elif self.path == "/v1/models" and status["phase"] == "ready":
            self.json(200, {"object": "list", "data": [{"id": status["model"], "object": "model"}]})
        else:
            self.error(404, "Rota indisponível.")

    def do_POST(self):
        if not self.authenticate():
            return
        controller = self.server.controller
        if self.path == "/control/stop":
            try:
                self.read_body()
            except (ValueError, OSError):
                self.error(400, "Corpo do pedido inválido ou acima de 2 MiB.")
                return
            try:
                self.json(202, {"status": "encerrando"})
            finally:
                controller.stop.set()
            return
        if self.path != "/v1/chat/completions":
            self.error(404, "Rota indisponível.")
            return
        try:
            body = json.loads(self.read_body())
            if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
                raise ValueError()
        except (ValueError, OSError):
            self.error(400, "Pedido JSON inválido ou acima de 2 MiB.")
            return
        status = controller.status()
        if status["phase"] != "ready" or controller.stop.is_set():
            self.error(503, "Sessão indisponível.")
            return
        if body.get("model") != status["model"]:
            self.error(400, "O modelo não corresponde à GPU desta sessão.")
            return
        if not controller.request_lock.acquire(blocking=False):
            self.error(429, "A GPU está processando outro pedido. Tente novamente.")
            return
        streaming = body.pop("stream", False)
        body.pop("stream_options", None)
        body["stream"] = False
        body.pop("max_completion_tokens", None)
        if type(body.get("max_tokens")) is int:
            body["max_tokens"] = max(1, min(4096, body["max_tokens"]))
        else:
            body["max_tokens"] = 4096
        try:
            result = controller.complete(body)
            if streaming:
                events = "".join("data: " + json.dumps(event) + "\n\n" for event in stream_events(result))
        except (Failure, KeyError, ValueError):
            self.error(502, "A execução do modelo falhou. Consulte orca-gpu status.")
            return
        finally:
            controller.request_lock.release()
        if not streaming:
            self.json(200, result)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write((events + "data: [DONE]\n\n").encode())
