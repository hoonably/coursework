"""Serve the stored demo on loopback."""

import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
files = {
    f"/hoon/{name}": HERE / name
    for name in [
        "index.html",
        "app.js",
        "paper-data.js",
        "views.js",
        "style.css",
    ]
}
files.update(
    {
        "/static/" + str(f.relative_to(HERE.parent / "static")): f
        for f in [
            *(HERE.parent / "static/fonts").glob("*.woff2"),
        ]
    }
)
files.update({"/hoon/results/" + p.name: p for p in (HERE / "results").glob("*.png")})
files["/hoon/"] = HERE / "index.html"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/hoon/")
            self.end_headers()
            return
        if path not in files:
            return self.send_error(404)
        f = files[path]
        body = f.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(f.name)[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.send_error(410 if urlsplit(self.path).path == "/run/3" else 404)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8769
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
