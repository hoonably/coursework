"""Coordinate browser and chat requests for one live model run at a time."""

import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent


class ModelRun:
    def __init__(self, model, provider, source, model_name):
        self.id = uuid.uuid4().hex
        self.model = model
        self.provider = provider
        self.source = source
        self.started = time.monotonic()
        self.events = [{"type": "start", "model": model, "provider": provider, "model_name": model_name,
                        "id": self.id, "seconds": 0.0}]
        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.active = True

    def elapsed(self):
        return round(time.monotonic() - self.started, 6)

    def info(self):
        with self.changed:
            return {"id": self.id, "model": self.model, "source": self.source, "active": self.active}

    def publish(self, event):
        with self.changed:
            self.events.append(event)
            if event["type"] in ("done", "error"):
                self.active = False
            self.changed.notify_all()

    def stream(self):
        cursor = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: cursor < len(self.events) or not self.active, timeout=2)
                batch = self.events[cursor:]
                cursor += len(batch)
                finished = not self.active
            for event in batch:
                yield json.dumps(event, separators=(",", ":")).encode() + b"\n"
            if finished:
                return
            if not batch:
                # A blank NDJSON line keeps stalled clients detectable during model loading.
                yield b"\n"


def stop_process_group(proc):
    # The CUDA engine can own additional workers.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    proc.wait()


class ModelRuns:
    def __init__(self, providers, qwen_python, gpu, api_model, api_service_tier=None):
        self.providers = providers
        self.qwen_python = qwen_python
        self.gpu = gpu
        self.api_model = api_model
        self.api_service_tier = api_service_tier
        self.lock = threading.Lock()
        self.history = deque(maxlen=4)
        self.worker = None

    def start(self, model, source):
        with self.lock:
            if model not in self.providers:
                raise ValueError("This model is unavailable on this server.")
            if self.worker and self.worker.is_alive():
                raise BlockingIOError("Another model run is active or releasing its resources.")
            provider = self.providers[model]
            label = "Qwen3-8B" if provider == "gpu" else self.api_model
            run = ModelRun(model, provider, source, label)
            self.history.append(run)
            self.worker = threading.Thread(target=self.execute, args=(run,), daemon=True)
            self.worker.start()
            return run

    def get(self, run_id=None):
        with self.lock:
            if run_id is None:
                return self.history[-1] if self.history else None
            return next((r for r in self.history if r.id == run_id), None)

    def close(self):
        with self.lock:
            if self.history:
                self.history[-1].stop.set()
            worker = self.worker
        if worker:
            worker.join(timeout=8)

    def execute(self, run):
        gpu = run.provider == "gpu"
        interpreter = self.qwen_python if gpu else sys.executable
        env = os.environ.copy()
        if run.provider != "api":
            env.pop("OPENAI_API_KEY", None)
        if gpu:
            # A venv backed by Conda may need its own libstdc++ for vLLM's native extensions.
            prefix = Path(interpreter).resolve().parents[1]
            runtime = prefix / "lib/libstdc++.so.6"
            preload = env.get("MUTATION_QWEN_PRELOAD")
            if not preload and (prefix / "conda-meta").is_dir() and runtime.exists():
                preload = str(runtime)
            if preload:
                env["LD_PRELOAD"] = " ".join(filter(None, [preload, env.get("LD_PRELOAD")]))
            env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(self.gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       VLLM_NO_USAGE_STATS="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        proc = None
        first = tokens = None
        final_event = None
        try:
            if gpu:
                device = subprocess.check_output(["nvidia-smi", "-i", str(self.gpu), "--query-gpu=uuid",
                                                  "--format=csv,noheader"], timeout=6, text=True).strip()
                if not device.startswith("GPU-") or "\n" in device:
                    raise RuntimeError("Cannot identify the selected physical GPU.")
                env["CUDA_VISIBLE_DEVICES"] = device
            read_fd, write_fd = os.pipe()
            with os.fdopen(read_fd, "rb", buffering=0) as reader:
                try:
                    cmd = [str(interpreter), "-B", str(HERE / "inference.py"), run.provider, "--events-fd", str(write_fd)]
                    if run.provider == "api":
                        cmd.extend(["--api-model", self.api_model])
                        if self.api_service_tier:
                            cmd.extend(["--api-service-tier", self.api_service_tier])
                    proc = subprocess.Popen(cmd, env=env, pass_fds=(write_fd,), stdin=subprocess.DEVNULL,
                                            start_new_session=True)
                finally:
                    os.close(write_fd)
                pending = b""
                while not final_event:
                    if run.stop.is_set():
                        raise RuntimeError("Run cancelled.")
                    now = time.monotonic()
                    if now - run.started > 600:
                        raise RuntimeError("The live run exceeded the ten-minute limit.")
                    if not select.select([reader], [], [], 0.2)[0]:
                        if proc.poll() is not None:
                            raise RuntimeError(f"The model worker exited early (status {proc.returncode}). See the server terminal.")
                        continue
                    part = reader.read(65536)
                    if not part:
                        raise RuntimeError("The model worker closed without a valid final result. See the server terminal.")
                    complete = (pending + part).split(b"\n")
                    pending = complete.pop()
                    for line in complete:
                        event = json.loads(line)
                        elapsed = run.elapsed()
                        kind = event["type"]
                        if kind == "error":
                            raise RuntimeError(event["message"])
                        if kind == "finished":
                            if first is None:
                                raise RuntimeError("The model produced no visible response.")
                            final_event = {"type": "done", "summary": event["summary"], "seconds": elapsed,
                                           "first_seconds": first, "output_tokens": tokens}
                            break
                        if kind == "delta" and first is None:
                            first = elapsed
                        if kind == "usage":
                            tokens = event.get("output_tokens")
                        run.publish({**event, "seconds": elapsed})
        except Exception as exc:
            final_event = {"type": "error", "message": str(exc)[:600], "seconds": run.elapsed()}
        finally:
            if run.stop.is_set() and final_event and final_event["type"] == "error":
                final_event["code"] = "cancelled"
            if proc:
                stop_process_group(proc)
            run.publish(final_event or {"type": "error", "message": "Model run interrupted."})
