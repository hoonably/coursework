"""Serve the local demo or export a self-contained, offline HTML copy."""

import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from study_data import cohort
from evidence import cases
from model_data import traces
from model_runs import ModelRuns
from presentation import cli37_presentation

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"


def page(live, providers=None, api_model=None):
    def uri(mime, content):
        return f"data:{mime};base64,{base64.b64encode(content).decode()}"

    css = (STATIC / "style.css").read_text()
    for font in ("bricolage", "instrument-sans", "plex-mono", "noto-sans-kr"):
        path = f"fonts/{font}.woff2"
        css = css.replace(path, uri("font/woff2", (STATIC / path).read_bytes()))
    licenses = [(p.name, p.read_text()) for p in sorted((STATIC / "fonts").glob("*-OFL.txt"))]
    study_cases = cases()
    cli37 = next(case for case in study_cases if case["id"] == "commons-cli-37")
    payload = {"cases": study_cases, "presentation": cli37_presentation(cli37), "cohort": cohort(), "traces": traces(), "live": live, "providers": providers or {}, "apiModel": api_model, "font_licenses": licenses}
    data = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    app = (STATIC / "app.js").read_text()
    for module in ("study.js", "model.js", "presentation.js", "pipeline.js"):
        app = app.replace(f'"./{module}"', json.dumps(uri("text/javascript", (STATIC / module).read_bytes())))
    return ((STATIC / "index.html").read_text()
            .replace("<!--STYLE-->", css)
            .replace("<!--DATA-->", data)
            .replace("<!--APP-->", app)).encode()


def localized_pages(english):
    korean = english.replace(b'__DEMO_LANGUAGE__', b'ko')
    english = english.replace(b'__DEMO_LANGUAGE__', b'en')
    korean = korean.replace(b'<html lang="en">', b'<html lang="ko">', 1)
    korean = korean.replace(b'data-entry-lang="en"', b'data-entry-lang="ko"', 1)
    korean = korean.replace(b'aria-label="English" aria-pressed="true"', b'aria-label="English" aria-pressed="false"')
    korean = korean.replace('aria-label="한국어" aria-pressed="false"'.encode(), 'aria-label="한국어" aria-pressed="true"'.encode())
    return {"en": english, "ko": korean}


def handler(live, pages, downloads, default_language, runs):
    running = Lock()

    class DemoHandler(BaseHTTPRequestHandler):
        def send_content(self, status, content, mime, filename=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(content)

        def model_json(self, status, value):
            self.send_content(status, json.dumps(value).encode(), "application/json")

        def local_host(self):
            try:
                return urlsplit("http://" + self.headers.get("Host", "")).hostname in ("127.0.0.1", "localhost")
            except ValueError:
                return False

        def stream_run(self, run):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Run-Id", run.id)
            self.send_header("X-Elapsed-Seconds", str(run.elapsed()))
            self.end_headers()
            try:
                for line in run.stream():
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # Other open viewers can keep watching the same run.

        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            if path.startswith("/api/live/"):
                if not live or self.command != "GET":
                    self.send_error(404)
                elif not self.local_host():
                    self.send_error(403)
                elif path == "/api/live/current":
                    run = runs.get()
                    self.model_json(200, {"run": run.info() if run else None})
                elif path.startswith("/api/live/run/") and (run := runs.get(path.rsplit("/", 1)[-1])):
                    self.stream_run(run)
                else:
                    self.send_error(404)
            elif path == "/download":
                language = parse_qs(url.query).get("lang", [default_language])[0]
                if language not in downloads:
                    self.send_error(400, "Unsupported language")
                    return
                filename = "mutation-replay-ko.html" if language == "ko" else "mutation-replay.html"
                self.send_content(200, downloads[language], "text/html; charset=utf-8", filename)
            elif path in ("/", "/index.html", "/en", "/ko"):
                language = path[1:] if path in ("/en", "/ko") else default_language
                self.send_content(200, pages[language], "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                self.send_content(204, b"", "image/x-icon")
            else:
                self.send_error(404)

        def log_request(self, code="-", size="-"):
            if self.path != "/api/live/current":
                super().log_request(code, size)

        do_HEAD = do_GET

        def do_POST(self):
            if not live or not self.path.startswith("/api/live/"):
                self.send_error(404)
                return
            host = self.headers.get("Host")
            token = self.headers.get("X-Mutation-Replay")
            if not self.local_host() or self.headers.get("Origin") != f"http://{host}":
                self.send_error(403)
                return
            path = self.path.removeprefix("/api/live/")
            if path != "cli-37":
                if token != "model":
                    self.send_error(403)
                    return
                action, _, value = path.partition("/")
                if action == "cancel" and (run := runs.get(value)):
                    run.stop.set()
                    self.model_json(200, {"id": run.id})
                elif action in ("model", "trigger") and value in ("sol", "qwen"):
                    try:
                        run = runs.start(value, "chat" if action == "trigger" else "browser")
                    except BlockingIOError as exc:
                        self.model_json(409, {"message": str(exc)})
                        return
                    except ValueError as exc:
                        self.model_json(503, {"message": str(exc)})
                        return
                    if action == "trigger":
                        self.model_json(202, run.info())
                    else:
                        self.stream_run(run)
                else:
                    self.send_error(404)
                return
            if token != "cli-37":
                self.send_error(403)
                return
            if not running.acquire(blocking=False):
                self.send_error(HTTPStatus.CONFLICT)
                return
            try:
                proc = subprocess.run(
                    [sys.executable, "-B", str(HERE / "live.py"), "--json"],
                    cwd=HERE.parent, capture_output=True, timeout=90,
                    env={k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"},
                )
                if not proc.stdout:
                    raise RuntimeError(proc.stderr.decode(errors="replace")[-900:] or "Native run failed.")
                result = json.loads(proc.stdout)
                self.send_content(200, json.dumps(result).encode(), "application/json")
            except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError) as exc:
                self.send_content(503, json.dumps({"error": str(exc)}).encode(), "application/json")
            finally:
                running.release()

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lang", choices=("en", "ko"), help="server defaults to Korean, exports follow the -ko filename suffix")
    parser.add_argument("--live", action="store_true", help="enable local model inference, chat triggers and the native Cli-37 rerun")
    parser.add_argument("--export", type=Path, metavar="FILE", help="write a portable offline demo and exit")
    parser.add_argument("--qwen-python", type=Path, default=os.environ.get("MUTATION_QWEN_PYTHON"),
                        help="interpreter containing the study's vLLM environment")
    parser.add_argument("--qwen-gpu", type=int, choices=(0, 1), default=0, help="physical Qwen GPU (default 0)")
    parser.add_argument("--sol-provider", choices=("api",), help="enable the OpenAI Responses API for Sol")
    parser.add_argument("--api-model", help="API model ID for the same ranking task (API provider only)")
    parser.add_argument("--api-service-tier", choices=("default", "fast"),
                        help="Override the project's API service tier")
    args = parser.parse_args()
    if args.sol_provider == "api" and not (args.api_model and os.environ.get("OPENAI_API_KEY")):
        parser.error("--sol-provider api requires --api-model MODEL and server-side OPENAI_API_KEY")
    if (args.api_model or args.api_service_tier) and args.sol_provider != "api":
        parser.error("--api-model and --api-service-tier apply to --sol-provider api")
    default_python = HERE.parent / ".local/datasets/mutation-selection/model-env/bin/python"
    qwen_python = args.qwen_python or (default_python if default_python.exists() else Path(sys.executable))
    providers = {}
    if args.live and args.sol_provider == "api":
        providers["sol"] = "api"
    if args.live and shutil.which("nvidia-smi") and qwen_python.is_file():
        providers["qwen"] = "gpu"
    runs = ModelRuns(providers, qwen_python, args.qwen_gpu, args.api_model, args.api_service_tier)
    downloads = localized_pages(page(False))
    if args.export:
        language = args.lang or ("ko" if args.export.stem.endswith("-ko") else "en")
        offline = downloads[language]
        args.export.write_bytes(offline)
        print(f"Saved {args.export} ({len(offline):,} bytes)")
        return
    pages = localized_pages(page(True, providers, args.api_model)) if args.live else downloads
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.live, pages, downloads, args.lang or "ko", runs))
    except OSError as exc:
        parser.exit(1, f"Cannot start the demo: {exc}. Use --port to choose another port.\n")
    def stop_server(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_server)
    print(f"Mutation replay: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        with server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runs.close()


if __name__ == "__main__":
    main()
