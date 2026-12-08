"""Opcional. ORCA_TEST_JUPYTER=1 usa Jupyter e ipykernel instalados localmente."""

from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("ORCA_TEST_JUPYTER"), "Jupyter local explícito")
class JupyterLive(unittest.TestCase):
    def test_execute_and_transfer_over_real_jupyter(self):
        import requests
        from orca_gpu import remote as bootstrap
        from orca_gpu.colab import Jupyter, HttpFailure, RESULT

        with TemporaryDirectory() as tmp, socket.socket() as reserve:
            root = Path(tmp)
            (root / "content/orca-gpu/models").mkdir(parents=True)
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
            reserve.close()
            base = f"http://127.0.0.1:{port}"
            real_client = requests.Session()
            real_client.trust_env = False

            class LocalJupyter:
                def runtime(self, _):
                    expires = datetime.now(timezone.utc) + timedelta(hours=1)
                    return {"connectionInfo": {"url": "https" + base[4:],
                                               "expireTime": expires.isoformat(), "token": "test-only"}}

                def request(self, method, url, headers, **kwargs):
                    forwarded = dict(headers)
                    self_test.assertEqual(forwarded.pop("X-Colab-Runtime-Proxy-Token"), "test-only")
                    kwargs.setdefault("timeout", 5)
                    result = real_client.request(method, "http" + url[5:], headers=forwarded, **kwargs)
                    if not result.ok:
                        raise HttpFailure(result.status_code, "synthetic Colab")
                    return result

            self_test = self
            with (root / "jupyter.log").open("w+b") as log:
                env = dict(os.environ, JUPYTER_CONFIG_DIR=str(root / "cfg"),
                           JUPYTER_RUNTIME_DIR=str(root / "runtime"))
                command = [sys.executable, "-m", "jupyter_server", "--no-browser",
                           "--ServerApp.ip=127.0.0.1", f"--ServerApp.port={port}",
                           "--ServerApp.port_retries=0", f"--ServerApp.root_dir={root}",
                           "--IdentityProvider.token=", "--ServerApp.disable_check_xsrf=True"]
                process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
                client = None
                try:
                    self.wait_for_server(real_client, base, process, log)
                    # Jupyter is disposable and loopback-only. The hosted adapter requires TLS.
                    import websocket
                    websocket_connect = websocket.create_connection

                    def connect_local(url, **kwargs):
                        return websocket_connect("ws" + url[3:], **kwargs)

                    with patch("orca_gpu.colab.runtime_url", side_effect=lambda url: url), \
                            patch("websocket.create_connection", side_effect=connect_local) as connection, \
                            patch("orca_gpu.colab.UPLOAD_CHUNK_SIZE", 4), \
                            patch("orca_gpu.colab.UPLOAD_WORKERS", 5):
                        client = Jupyter(LocalJupyter(), "test")
                        self.assertTrue(client.execute("import json; print('ORCA_GPU_RESULT=true')"))
                        self.assertEqual(client.evaluate("6 * 7"), 42)
                        connection.assert_called_once()
                        payload = root / "payload"
                        payload.write_bytes(b"chunk-one-and-two")
                        client.upload("blobs/blob", payload, lambda: None)
                        with client.download("blobs/blob.orca-part") as remote:
                            self.assertEqual(remote.content, payload.read_bytes())
                        with client.download("blobs/blob.orca-part", byte_range=(2, 9)) as remote:
                            self.assertEqual(remote.status_code, 206)
                            self.assertEqual(remote.headers["Content-Range"], "bytes 2-9/17")
                            self.assertEqual(remote.content, payload.read_bytes()[2:10])
                        data = b"Several files are uploaded in parallel."
                        payload.write_bytes(data)
                        client.upload("blobs/sharded", payload, lambda: None)
                        cache = {"blobs/sharded": [len(data), hashlib.sha256(data).hexdigest()]}
                        model_dir = str(root / "content/orca-gpu/models")
                        source = Path(bootstrap.__file__).read_text("utf-8")
                        self.assertTrue(client.execute(source + f"\nMODELS = Path({model_dir!r})\n"
                                                       f"print({RESULT!r} + json.dumps(verify_restore({cache!r})))"))
                        with client.download("blobs/sharded") as remote:
                            self.assertEqual(remote.content, data)
                finally:
                    try:
                        if client and client.kernel:
                            client.close_channel()
                            real_client.delete(base + "/api/kernels/" + client.kernel, timeout=5)
                        real_client.post(base + "/api/shutdown", timeout=5)
                        process.wait(timeout=8)
                    except (requests.RequestException, subprocess.TimeoutExpired):
                        process.terminate()
                        process.wait(timeout=10)
                    finally:
                        real_client.close()

    def wait_for_server(self, client, base, process, log):
        import requests

        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and process.poll() is None:
            try:
                if client.get(base + "/api/kernels", timeout=1).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        log.seek(0)
        self.fail(log.read().decode(errors="replace"))
