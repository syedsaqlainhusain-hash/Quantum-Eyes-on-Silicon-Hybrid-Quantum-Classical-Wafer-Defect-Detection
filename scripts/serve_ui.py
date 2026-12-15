"""Serve the 3D interface at http://127.0.0.1:8000 (or the port given as the first argument).

Each file is sent in a single write. On some Windows machines the standard
`python -m http.server` stalls on larger files, which leaves the page stuck on loading.
"""
import mimetypes
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI = (Path(__file__).resolve().parents[1] / "ui").resolve()
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".css": "text/css"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = (UI / self.path.split("?")[0].lstrip("/")).resolve()
        if path.is_dir():
            path = path / "index.html"
        if not path.is_relative_to(UI) or not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", TYPES.get(path.suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for start in range(0, len(body), 32768):
            self.wfile.write(body[start : start + 32768])

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(args[0]) if args else 8000
    url = f"http://127.0.0.1:{port}/"
    print(f"Serving the interface at {url} (press Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
