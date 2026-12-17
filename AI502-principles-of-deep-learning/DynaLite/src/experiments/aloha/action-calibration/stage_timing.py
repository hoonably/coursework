"""Measure the official ALOHA GPU worker and vary only sampler depths."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import traceback
from time import perf_counter
from unittest.mock import patch


from uai_cache import register_configs_offline
from schedules import MODES, OFFICIAL, REDRAWS, STAGES, explicit_grid, stage_calls, steps


@contextmanager
def on_grid(model, locations):
    """Run the vendor's deterministic 2AB solver on explicit rho-grid locations."""
    from cosmos_policy.modules import cosmos_sampler

    def solve(denoise, noisy, cfg, callback_fns=None, num_steps=35):
        del num_steps
        if not cfg.solver.is_multi or cfg.solver.multistep != "2ab" or cfg.solver.s_churn:
            raise ValueError("This grid requires the pinned deterministic 2AB sampler")
        ts = cfg.timestamps
        grid = cosmos_sampler.get_rev_ts(ts.t_min, ts.t_max, 9, ts.order).to(noisy.device)
        sigmas = grid[list(locations)]
        state = cosmos_sampler.differential_equation_solver(
            denoise, sigmas, cfg.solver, callback_fns=callback_fns
        )(noisy)
        return denoise(state, sigmas[-1].expand(noisy.shape[0]))

    with patch.object(model.sampler, "_forward_impl", solve):
        yield


class WorkerProfile:
    def __init__(self, torch, gpu, mode_index):
        self.torch, self.gpu, self.mode_index = torch, gpu, mode_index
        self.calls = 0

    def start(self, seed):
        self.mode = MODES[self.mode_index.value]
        self.seed = seed
        self.draws = {}
        self.events = {}

    def count(self, *_):
        self.calls += 1

    def measure(self, key, fn, *args, **kwargs):
        marker = None
        if self.gpu is not None:
            marker = [self.torch.cuda.Event(enable_timing=True) for _ in range(2)]
            marker[0].record()
        begin, before = perf_counter(), self.calls
        result = fn(*args, **kwargs)
        elapsed = perf_counter() - begin
        if marker is not None:
            marker[1].record()
        self.events.setdefault(key, []).append((elapsed, self.calls - before, marker))
        return result

    def sample(self, stage, fn, tracked_model, *args, **kwargs):
        nominal = OFFICIAL[stage]
        shortened = steps(self.mode, stage)
        draws = self.draws[stage] = []
        generate = tracked_model.generate_samples_from_batch
        offset = REDRAWS.get(self.mode, 0) if stage == "action" else 0

        @wraps(generate)
        def tracked_generate(*inputs, **options):
            i = len(draws)
            expected_seed = self.seed + (i % 5 if stage == "value" else i)
            if (
                i >= len(nominal)
                or options["num_steps"] != nominal[i]
                or options["seed"] != expected_seed
            ):
                raise RuntimeError(f"Unexpected upstream {stage} schedule or seed at draw {i}")
            grid = explicit_grid(self.mode, stage, i)
            options["seed"] += offset
            draws.append(
                dict(seed=options["seed"], steps=shortened[i], official_steps=nominal[i], grid=grid)
            )
            options["num_steps"] = shortened[i]
            with on_grid(tracked_model, grid) if grid else nullcontext():
                return self.measure(f"{stage}_sample", generate, *inputs, **options)

        with patch.object(tracked_model, "generate_samples_from_batch", tracked_generate):
            result = self.measure(stage, fn, *args, **kwargs)
        if len(draws) != len(nominal):
            raise RuntimeError(f"Incomplete {stage} ensemble: {len(draws)} draws")
        return result

    def wrap(self, fn, key):
        @wraps(fn)
        def call(*args, **kwargs):
            if key == "action":
                self.start(kwargs["seed"])
            if key in STAGES:
                model = kwargs["model"] if "model" in kwargs else args[1]
                return self.sample(key, fn, model, *args, **kwargs)
            return self.measure(key, fn, *args, **kwargs)

        return call

    def model_loader(self, fn, is_action=False):
        @wraps(fn)
        def load(*args, **kwargs):
            model, config = fn(*args, **kwargs)
            model.net.register_forward_pre_hook(self.count)
            if is_action:
                self.action_model = model
            return model, config

        return load

    def publish(self, only=False):
        if self.gpu is not None:
            self.events["action" if only else "value"][-1][2][1].synchronize()

        def fields(event):
            seconds, calls, marker = event
            result = dict(wall_seconds=seconds, denoiser_calls=calls)
            if marker is not None:
                result["cuda_seconds"] = marker[0].elapsed_time(marker[1]) / 1000
            return result

        summary = {}
        for key, events in self.events.items():
            points = [fields(e) for e in events]
            summary[key] = {name: sum(p[name] for p in points) for name in points[0]}
        stages = ("action",) if only else STAGES
        actual = {name: summary[name]["denoiser_calls"] for name in stages}
        if actual != {s: stage_calls(self.mode)[s] for s in stages}:
            raise RuntimeError(f"Unexpected {self.mode} denoiser calls on GPU {self.gpu}: {actual}")
        for stage in stages:
            for draw, span in zip(self.draws[stage], self.events[f"{stage}_sample"]):
                draw.update(fields(span))
        return dict(gpu=self.gpu, mode=self.mode, seed=self.seed, stages=summary, draws=self.draws)


class ProfileQueue:
    def __init__(self, queue, profile):
        self.queue, self.profile = queue, profile

    def put(self, packet):
        if packet["type"] == "result":
            packet["return_dict"]["stage_timing"] = self.profile.publish()
        self.queue.put(packet)


class CalibrationQueue:
    """Serve action-only requests through the loaded, real upstream generator."""

    def __init__(self, base, result, error, profile, cfg, stats, official):
        self.base, self.result, self.error = base, result, error
        self.profile, self.cfg, self.stats, self.official = profile, cfg, stats, official

    def get(self, *args, **kwargs):
        while True:
            task = self.base.get(*args, **kwargs)
            if task is None or not self.cfg.generator_only.value:
                return task
            try:
                p = self.profile
                result = self.official.get_action(
                    self.cfg,
                    p.action_model,
                    self.stats,
                    task["observation_dict"],
                    task["task_description"],
                    seed=self.cfg.seed + p.gpu,
                    randomize_seed=False,
                    num_denoising_steps_action=10,
                    generate_future_state_and_value_in_parallel=False,
                    worker_id=p.gpu,
                )
                self.result.put(
                    dict(
                        gpu_id=p.gpu,
                        task_id=task["task_id"],
                        type="result",
                        return_dict=dict(actions=result["actions"], stage_timing=p.publish(only=True)),
                    )
                )
            except Exception as exc:
                self.error.put(
                    dict(
                        gpu_id=self.profile.gpu,
                        task_id=task["task_id"],
                        type="task_error",
                        error=str(exc),
                        traceback=traceback.format_exc(),
                    )
                )
                raise


def profiled_worker(gpu_id, cfg, dataset_stats, task_queue, result_queue, error_queue, shutdown_event):
    from cosmos_policy.experiments.robot import cosmos_utils as official

    profile = WorkerProfile(official.torch, gpu_id, cfg.replay_mode_index)
    functions = {
        "get_action": "action",
        "get_future_state_prediction": "future",
        "get_value_prediction": "value",
        "get_future_images_from_generated_samples": "future_decode",
        "aggregate_value_predictions": "value_aggregate",
    }
    with register_configs_offline(), ExitStack() as stack:
        for name, stage in functions.items():
            stack.enter_context(
                patch.object(official, name, profile.wrap(getattr(official, name), stage))
            )
        for name in ("get_model", "get_planning_model"):
            stack.enter_context(
                patch.object(
                    official,
                    name,
                    profile.model_loader(getattr(official, name), is_action=name == "get_model"),
                )
            )
        official.persistent_parallel_worker(
            gpu_id,
            cfg,
            dataset_stats,
            CalibrationQueue(
                task_queue, result_queue, error_queue, profile, cfg, dataset_stats, official
            ),
            ProfileQueue(result_queue, profile),
            error_queue,
            shutdown_event,
        )
