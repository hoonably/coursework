"""Serve Qwen3 weights on the local GPU with a private llama.cpp process."""

import json
import math
import os
from pathlib import Path, PurePosixPath
import socket
import subprocess
import time
from secrets import token_hex
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


QWEN_MODEL = "qwen3-8b"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class QwenLocal:
    request_timeout = 40

    def __init__(self, binary, weights, log_dir, wsl_distro=None, library_path=None):
        self.wsl_distro = wsl_distro
        self.binary = str(binary) if wsl_distro else str(Path(binary).resolve())
        self.linux_weights = wsl_distro is not None and str(weights).startswith("/")
        self.weights = str(weights) if self.linux_weights else Path(weights).resolve()
        self.library_path = library_path
        self.log_path = log_dir / "llama-server.log"
        self.pid_path = log_dir / "llama-server.pid"
        self.process = None
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.url = None
        self.token = token_hex(24)
        paths = [] if self.linux_weights else [self.weights]
        if not wsl_distro:
            paths.append(Path(self.binary))
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Qwen local runtime file is missing: {path}")

    def wsl(self, *args):
        return ["wsl.exe", "-d", self.wsl_distro, "--exec", *args]

    def wsl_path(self, path):
        return subprocess.check_output(self.wsl("wslpath", "-a", path.as_posix()),
                                       text=True, encoding="utf-8", timeout=15).strip()

    def start(self, deadline):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        weights = self.wsl_path(self.weights) if self.wsl_distro and not self.linux_weights else str(self.weights)
        command = [self.binary, "--model", weights, "--alias", QWEN_MODEL,
                   "--host", "127.0.0.1", "--port", str(port), "--n-gpu-layers", "99",
                   "--ctx-size", "24576", "--parallel", "4", "--jinja", "--api-key", self.token]
        cwd = PurePosixPath(self.binary).parent if self.wsl_distro else Path(self.binary).parent
        if self.wsl_distro:
            # Pass arguments separately so paths with spaces remain literal.
            script = 'echo $$ > "$1"; shift; exec env "LD_LIBRARY_PATH=/usr/lib/wsl/lib:$1:$1/lib:$2" "${@:3}"'
            command = self.wsl("bash", "-c", script, "airemt", self.wsl_path(self.pid_path), str(cwd),
                               self.library_path or str(cwd), *command)
            cwd = None
        with self.log_path.open("wb") as log:
            self.process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=log,
                                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        wait_until = time.monotonic() + deadline.timeout(75)
        while time.monotonic() < wait_until:
            if self.process.poll() is not None:
                raise ValueError(f"llama-server exited during startup. See {self.log_path}")
            try:
                request = Request(self.url + "/health", headers={"Authorization": f"Bearer {self.token}"})
                with self.opener.open(request, timeout=1) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError):
                time.sleep(0.3)
        raise TimeoutError(f"Qwen3 local startup timed out. See {self.log_path}")

    def payload(self, settings):
        return {"model": QWEN_MODEL, "messages": [{"role": "system", "content": settings["instructions"]},
                                                {"role": "user", "content": settings["input"]}],
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
                "temperature": 0, "max_tokens": settings["max_output_tokens"]}

    @staticmethod
    def classification_payload(instruction, prompts):
        prefix = ("<|im_start|>system\n" + instruction +
                  "<|im_end|>\n<|im_start|>user\n")
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return {"prompt": [prefix + prompt + suffix for prompt in prompts.values()],
                "n_predict": 1, "n_probs": 12, "post_sampling_probs": True,
                "grammar": "root ::= [A-F]", "temperature": 1.0,
                "samplers": ["temperature"], "cache_prompt": True}

    def request(self, body, timeout):
        request = Request(self.url + "/v1/chat/completions", data=body,
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
        with self.opener.open(request, timeout=timeout) as response:
            data = json.load(response)
        usage = data.get("usage") or {}
        output = data["choices"][0]["message"].get("content") or ""
        return {"output": [{"content": [{"type": "output_text", "text": output}]}],
                "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                          "output_tokens": usage.get("completion_tokens", 0)}}

    def classify(self, body, keys, timeout):
        request = Request(self.url + "/completion", data=body,
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
        with self.opener.open(request, timeout=timeout) as response:
            rows = json.load(response)
        if isinstance(rows, dict) and len(keys) == 1:
            rows = [rows]
        if not isinstance(rows, list) or len(rows) != len(keys):
            raise ValueError("llama.cpp returned the wrong number of classifications")
        scores = {}
        for key, row in zip(keys, rows, strict=True):
            probabilities = row.get("completion_probabilities") or row.get("probs") or []
            options = probabilities[0].get("top_probs", []) if probabilities else []
            scores[key] = {item["token"]: item["prob"] for item in options
                           if item.get("token") in tuple("ABCDEF") and type(item.get("prob")) in (float, int)
                           and math.isfinite(item["prob"]) and 0 <= item["prob"] <= 1}
        result = json.dumps(scores)
        return {"output": [{"content": [{"type": "output_text", "text": result}]}],
                "usage": {"input_tokens": sum(row.get("tokens_evaluated", 0) for row in rows),
                          "output_tokens": sum(row.get("tokens_predicted", 0) for row in rows)}}

    def close(self):
        if self.wsl_distro and self.pid_path.is_file():
            pid = self.pid_path.read_text(encoding="ascii").strip()
            if pid.isdecimal():
                subprocess.run(self.wsl("kill", "--", pid), capture_output=True, timeout=10, check=False,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
