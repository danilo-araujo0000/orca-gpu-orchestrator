from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from threading import Event, Thread
import time
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from orca_gpu.cache import DriveCache, entries
from orca_gpu.cli import main
from orca_gpu.colab import Failure, HttpFailure, execute_reply, runtime_url
from orca_gpu.gateway import Gateway
from orca_gpu.notebook import write_notebook
from orca_gpu import remote
from orca_gpu.remote import MANIFEST_HASHES, extract_ollama, nvidia_profile
from orca_gpu.state import State
from orca_gpu.supervisor import Controller, budget, cleanup, supervise


MODEL = "qwen3-coder:30b-a3b-q4_K_M"


class BudgetTests(unittest.TestCase):
    def test_reserve_budget_buffer_and_maximum(self):
        self.assertEqual(budget(Decimal(35), Decimal(20), Decimal(50)), 4380)
        self.assertEqual(budget(Decimal(600), Decimal(5), Decimal(2)), 1320)
        self.assertEqual(budget(Decimal(600), Decimal(5), Decimal(200)), 14280)

    def test_budget_fails_closed(self):
        for figures in ((None, Decimal(1), None), (Decimal(10), Decimal(1), Decimal(2)),
                        (Decimal(100), Decimal(50), Decimal(1))):
            with self.subTest(figures=figures), self.assertRaises(Failure):
                budget(*figures)

    def test_nvidia_requires_actual_requested_gpu(self):
        with self.assertRaises(RuntimeError):
            nvidia_profile("A100", "0, NVIDIA L4, 23000, 22000")
        with self.assertRaises(RuntimeError):
            nvidia_profile("A100", "0, NVIDIA A100-SXM4-40GB, 40960, 10000")
        actual = nvidia_profile("A100", "0, NVIDIA A100-SXM4-40GB, 40960, 38000")
        self.assertEqual(actual["model"], MODEL)
        self.assertEqual(actual["context"], 16384)


class StateTests(unittest.TestCase):
    def test_supervisor_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp))
            with state.lock(), self.assertRaises(Failure):
                with state.lock():
                    self.fail("Other supervisor obtained the lock")
            with state.lock():
                self.assertIsNone(state.read(state.record))

    def test_ambiguous_create_preserves_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp))
            record = {"runtime": "orca-test"}
            state.write(state.record, record)
            api = Mock()
            api.delete.side_effect = HttpFailure(404, "Colab")
            with self.assertRaises(Failure):
                cleanup(api, state, record, wait=0)
            self.assertTrue(state.record.exists())

    def test_pending_create_never_assumed_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp))
            record = {"runtime": "orca-test", "operation": "operations/test"}
            state.write(state.record, record)
            api = Mock()
            api.operation.return_value = {"done": False}
            with self.assertRaises(Failure):
                cleanup(api, state, record, wait=0)
            api.delete.assert_not_called()
            self.assertTrue(state.record.exists())

    def test_refused_a100_has_clear_diagnosis_and_leaves_no_local_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp))
            api = Mock()
            api.eligibility.return_value = {"accelerator": "A100"}, True, "SUBSCRIPTION_TIER_PRO"
            api.create.return_value = {
                "name": "operations/test", "done": True,
                "error": {"code": 9, "details": [{"reason": "NO_RUNTIMES"}]},
            }
            with self.assertRaisesRegex(Failure, "NO_RUNTIMES"):
                supervise(api, state, Mock(), gpu="A100", shape="STANDARD", lifespan=120)
            api.delete.assert_not_called()
            self.assertFalse(state.record.exists())
            self.assertFalse(state.control.exists())

    def test_confirmed_absence_clears_recovery_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp))
            record = {"runtime": "orca-test", "allocated": True}
            state.write(state.record, record)
            api = Mock()
            api.delete.side_effect = HttpFailure(404, "Colab")
            cleanup(api, state, record)
            self.assertFalse(state.record.exists())

    def test_idle_excludes_active_request_but_budget_does_not(self):
        con = Controller(Mock(), 1000, "orca-test")
        con.set("ready")
        con.last_activity -= 301
        self.assertEqual(con.exit_reason(), "idle")
        with con.request_lock:
            self.assertIsNone(con.exit_reason())
            con.deadline = time.monotonic() - 1
            self.assertEqual(con.exit_reason(), "budget-or-duration")

    def test_cloud_lifecycle_reuses_a_ready_runtime_and_deletes_it_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp))
            api = Mock()
            spec = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
            api.eligibility.return_value = spec, True, "SUBSCRIPTION_TIER_PRO"
            api.create.return_value = {"name": "operations/test", "done": True}
            remote = Mock()
            remote.evaluate.side_effect = [
                True, {"model": MODEL, "context": 16384}, {"size_vram": 20, "cache": {}}, True,
            ]
            cache = Mock()
            cache.restore.return_value = True
            with patch("orca_gpu.supervisor.Jupyter", return_value=remote), ThreadPoolExecutor() as executor:
                result = executor.submit(supervise, api, state, cache, gpu="A100",
                                         shape="STANDARD", lifespan=120)
                try:
                    deadline = time.monotonic() + 6
                    session = None
                    while time.monotonic() < deadline:
                        session = state.read(state.control)
                        if session:
                            public = json.loads(request(session["port"], "/control/status", token=session["token"]))
                            if public["phase"] == "ready":
                                break
                        time.sleep(0.05)
                    else:
                        self.fail("Supervisor did not become ready")
                    self.assertEqual(public["model"], MODEL)
                    self.assertEqual(api.create.call_count, 1)
                    cache.publish.assert_not_called()
                finally:
                    if session:
                        request(session["port"], "/control/stop", {}, token=session["token"])
                result.result(5)
            api.delete.assert_called_once_with(public["runtime"])
            self.assertFalse(state.record.exists())
            self.assertFalse(state.control.exists())


class KernelTests(unittest.TestCase):
    def test_ollama_archive_extracts_when_zstd_executable_is_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "ollama.tar.zst"
            data = b"test-binary"
            with tarfile.open(archive, "w") as package:
                entry = tarfile.TarInfo("bin/ollama")
                entry.size = len(data)
                package.addfile(entry, io.BytesIO(data))
            module = ModuleType("zstandard")
            module.ZstdDecompressor = Mock()
            module.ZstdDecompressor.return_value.stream_reader.side_effect = lambda compressed: compressed
            with patch("orca_gpu.remote.shutil.which", return_value=None), \
                    patch.dict(sys.modules, {"zstandard": module}):
                extract_ollama(archive, root / "out")
            module.ZstdDecompressor.return_value.stream_reader.assert_called_once()
            self.assertEqual((root / "out/bin/ollama").read_bytes(), data)

    def test_runtime_url_rules(self):
        self.assertEqual(runtime_url("https://host-colab.googleusercontent.com/p/"),
                         "https://host-colab.googleusercontent.com/p")
        self.assertEqual(runtime_url("https://8080-example.us-west4.prod.r.colab.dev"),
                         "https://8080-example.us-west4.prod.r.colab.dev")
        for url in ("https://google.com.evil.test/path", "http://a.google.com/p",
                    "https://u:p@a.google.com/p", "https://a.google.com/p?token=anything",
                    "https://r.colab.dev.evil.test"):
            with self.subTest(url=url), self.assertRaises(Failure):
                runtime_url(url)

    def test_jupyter_request_correlation_and_reply_order(self):
        def message(kind, content, parent="mine"):
            return json.dumps({"msg_type": kind, "parent_header": {"msg_id": parent}, "content": content})

        ws = Mock()
        ws.recv.side_effect = [
            message("stream", {"name": "stdout", "text": "ORCA_GPU_RESULT=false\n"}, "someone"),
            message("stream", {"name": "stdout", "text": 'ORCA_GPU_RESULT={"ok":'}, "mine"),
            message("stream", {"name": "stdout", "text": "true}\n"}, "mine"),
            message("status", {"execution_state": "idle"}),
            message("execute_reply", {"status": "ok"}),
        ]
        self.assertEqual(execute_reply(ws, "mine", time.monotonic() + 10), {"ok": True})


class CacheTests(unittest.TestCase):
    def test_ollama_provenance_layer_requires_the_pinned_original(self):
        model = "qwen2.5-coder:7b"
        registry = b'{"schemaVersion":2}'
        original_sha = hashlib.sha256(registry).hexdigest()
        entry = {"schemaVersion": 2, "mediaType": "test",
                 "config": {"digest": "sha256:" + "a" * 64, "size": 1},
                 "layers": [{"mediaType": "test", "digest": "sha256:" + original_sha,
                             "size": len(registry)}]}
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        wrapped_sha = hashlib.sha256(canonical).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifests/registry.ollama.ai/library/qwen2.5-coder/7b"
            blob = root / "blobs" / ("sha256-" + original_sha)
            manifest.parent.mkdir(parents=True)
            blob.parent.mkdir()
            manifest.write_bytes(canonical)
            blob.write_bytes(registry)
            with patch.object(remote, "MODELS", root), \
                    patch.dict(remote.MANIFEST_HASHES, {model: original_sha}), \
                    patch.dict(remote.WRAPPED_MANIFEST_HASHES, {model: wrapped_sha}):
                cache = remote.cache_files(model)
                self.assertIn("blobs/" + blob.name, cache)
                blob.write_bytes(b"invalid")
                with self.assertRaisesRegex(RuntimeError, "manifesto original"):
                    remote.cache_files(model)

    def test_ollama_manifest_reformatting_preserves_the_pin(self):
        model = "qwen2.5-coder:7b"
        first = "a" * 64
        second = "b" * 64
        entry = {"schemaVersion": 2, "mediaType": "test",
                 "config": {"digest": "sha256:" + first, "size": 2},
                 "layers": [{"digest": "sha256:" + second, "size": 3}]}
        canonical = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        signature = hashlib.sha256(canonical).hexdigest()
        relative = "manifests/registry.ollama.ai/library/qwen2.5-coder/7b"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / relative
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"format": "gguf", **entry}, indent=2), encoding="utf-8")
            with patch.object(remote, "MODELS", root), \
                    patch.dict(remote.CANONICAL_MANIFEST_HASHES, {model: signature}):
                self.assertEqual(remote.cache_files(model)[relative][1], signature)
                self.assertEqual(manifest.read_bytes(), canonical)
                entry["layers"][0]["digest"] = "sha256:" + "c" * 64
                manifest.write_text(json.dumps(entry), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "digest esperado"):
                    remote.cache_files(model)

    def test_index_rejects_unexpected_paths_and_orders_manifest_last(self):
        manifest = "manifests/registry.ollama.ai/library/qwen3-coder/30b-a3b-q4_K_M"
        checksum = hashlib.sha256(b"weights").hexdigest()
        blob = "blobs/sha256-" + checksum
        index = {manifest: [100, MANIFEST_HASHES[MODEL]], blob: [7, checksum]}
        self.assertEqual(list(entries(MODEL, index)), [blob, manifest])
        with self.assertRaises(Failure):
            entries(MODEL, {**index, "../escape": [1, checksum]})

    def test_corrupt_download_does_not_publish_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "blob"
            backend = Mock()
            backend.download.return_value.__enter__ = Mock()
            backend.download.return_value.__exit__ = Mock()
            backend.download.return_value.__enter__.return_value.iter_content.return_value = [b"bad"]
            with self.assertRaises(Failure):
                DriveCache.write_object(backend, "weights", dest, 3,
                                        hashlib.sha256(b"yes").hexdigest(), lambda: None)
            self.assertEqual(list(dest.parent.iterdir()), [])

    def test_notebook_is_self_contained_and_wont_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "colab.ipynb"
            write_notebook(path, "A100")
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), "notebook", "exec")
            with self.assertRaises(Failure):
                write_notebook(path, "L4")

    def test_notebook_releases_an_unexpected_gpu_before_touching_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "colab.ipynb"
            write_notebook(path, "A100")
            notebook = json.loads(path.read_text(encoding="utf-8"))
            setup = compile("".join(notebook["cells"][1]["source"]), "notebook", "exec")
            colab = ModuleType("google.colab")
            colab.drive = Mock()
            colab.runtime = Mock()
            google = ModuleType("google")
            google.colab = colab
            with patch.dict(sys.modules, {"google": google, "google.colab": colab}), \
                    patch("subprocess.check_output", return_value="0, Tesla T4, 15360, 15360"), \
                    patch("builtins.input", side_effect=AssertionError("Budget must not be requested")):
                with self.assertRaisesRegex(RuntimeError, "GPU solicitada"):
                    exec(setup, {})
            colab.drive.mount.assert_not_called()
            colab.runtime.unassign.assert_called_once_with()


@contextmanager
def gateway(controller):
    with Gateway(controller, "test-key") as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def response(content):
    return {"id": "chat-test", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}}


def request(port, path, body=None, token="test-key"):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(f"http://127.0.0.1:{port}{path}", data=data,
                  headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    with urlopen(req, timeout=10) as res:
        return res.read()


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.controller = Controller(Mock(), 500, "orca-test")
        self.controller.set("ready", {"model": MODEL, "context": 16384})

    def test_auth_models_stop(self):
        with gateway(self.controller) as port:
            with self.assertRaises(HTTPError) as error:
                request(port, "/v1/models", token="wrong")
            self.assertEqual(error.exception.code, 401)
            self.assertEqual(json.loads(request(port, "/v1/models"))["data"][0]["id"], MODEL)
            self.assertEqual(json.loads(request(port, "/control/stop", {})), {"status": "encerrando"})
            self.assertTrue(self.controller.stop.wait(timeout=2))

    def test_concurrent_request_is_rejected_and_sse_decodes(self):
        entered, release = Event(), Event()

        def complete(body):
            self.assertFalse(body["stream"])
            entered.set()
            if not release.wait(5):
                raise Failure("Timeout in fake model")
            return response("local-test")

        self.controller.complete = complete
        body = {"model": MODEL, "messages": [{"role": "user", "content": "test"}], "stream": True}
        with gateway(self.controller) as port, ThreadPoolExecutor() as executor:
            first = executor.submit(request, port, "/v1/chat/completions", body)
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(HTTPError) as error:
                    request(port, "/v1/chat/completions", body)
                self.assertEqual(error.exception.code, 429)
            finally:
                release.set()
            self.assertIn(b"local-test", first.result(5))
            self.assertIn(b"data: [DONE]", first.result(5))

    def test_dry_run_is_offline(self):
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["start", "--dry-run"]), 0)
        self.assertFalse(json.loads(output.getvalue())["provisioned"])

    def test_t4_model_override_is_offline_and_requires_the_t4_profile(self):
        from contextlib import redirect_stderr, redirect_stdout
        with patch("orca_gpu.cli.Colab") as colab, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["start", "--gpu", "T4", "--model", remote.QWEN_9B, "--dry-run"]), 0)
        colab.assert_not_called()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["model_subject_to_vram"], remote.QWEN_9B)
        self.assertEqual(plan["context"], 8192)
        self.assertEqual(nvidia_profile("T4", "0, Tesla T4, 15360, 14913", remote.QWEN_9B)["model"],
                         remote.QWEN_9B)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as incompatible:
            main(["start", "--gpu", "L4", "--model", remote.QWEN_9B, "--dry-run"])
        self.assertEqual(incompatible.exception.code, 1)
