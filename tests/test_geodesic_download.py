import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "lab"))
import geodesic_generate  # noqa: E402

FILES = {"/big": os.urandom(5 * 1000 + 17), "/small": b"{}", "/empty": b""}


class RangeHandler(BaseHTTPRequestHandler):
    """Serves FILES to ranged GETs only, like a presigned link: 416 past the end, no HEAD."""

    def do_GET(self):
        body = FILES[self.path]
        start, end = (int(x) for x in self.headers["Range"].removeprefix("bytes=").split("-"))
        if start >= len(body):
            self.send_response(416)
            self.end_headers()
            return
        end = min(end, len(body) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self.wfile.write(body[start : end + 1])

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_download_reassembles_every_file_from_ranges(server, tmp_path, monkeypatch):
    monkeypatch.setattr(geodesic_generate, "MODELS", tmp_path)
    monkeypatch.setattr(geodesic_generate, "CHUNK", 1000)
    geodesic_generate.download([(f"run/model{name}", server + name) for name in FILES])
    for name, body in FILES.items():
        assert (tmp_path / f"run/model{name}").read_bytes() == body
