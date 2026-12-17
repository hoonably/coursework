"""Intercept real Cosmos draws for branch reuse and raw EDM trace export."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch
import json

from design import DEPTHS, NATIVE, STAGES, charge, choices, positions, validate


@contextmanager
def sampler_override(model, native_depth, mask, trace=None):
    """Select a subsequence of the original draw's physical noise grid."""
    from cosmos_policy.modules import cosmos_sampler

    sampler = model.sampler
    original = sampler._forward_impl
    full = (1 << (1 if native_depth == 2 else native_depth)) - 1

    def solve(denoise, noisy, cfg, callback_fns=None, num_steps=35):
        def observed(x_sigma, sigma):
            x0_pred = denoise(x_sigma, sigma)
            if trace is not None:
                trace.capture(x_sigma, x0_pred, sigma)
            return x0_pred

        field = denoise if trace is None else observed
        if mask == full:
            return original(field, noisy, cfg, callback_fns=callback_fns, num_steps=num_steps)
        solver = cfg.solver
        if not solver.is_multi or solver.multistep != "2ab" or solver.s_churn:
            raise ValueError("Expected deterministic Cosmos 2AB")
        timestamps = cfg.timestamps
        grid = cosmos_sampler.get_rev_ts(
            timestamps.t_min, timestamps.t_max, native_depth - 1, timestamps.order
        ).to(noisy.device)
        sigmas = grid[positions(mask)]
        if len(sigmas) == 1:
            return field(noisy, sigmas[0].expand(noisy.shape[0]))
        state = cosmos_sampler.differential_equation_solver(
            field, sigmas, solver, callback_fns=callback_fns
        )(noisy)
        return field(state, sigmas[-1].expand(noisy.shape[0]))

    with patch.object(sampler, "_forward_impl", solve):
        yield


class Trace:
    """Buffer full solver tensors on the GPU until the worker returns the result."""

    def __init__(self):
        self.records = []

    def capture(self, x_sigma, x0_pred, sigma):
        self.records.append((x_sigma.detach().clone(), x0_pred.detach().clone(), sigma.detach().clone()))

    def save(self, filename, draws):
        import numpy as np
        import torch

        destination = Path(filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.with_suffix(".tmp")
        n = len(self.records)
        if n != len(draws):
            raise ValueError(f"Captured {n} states and expected {len(draws)}")
        x, x0, sigma = zip(*self.records)
        # At _forward_impl the solver works in float64. Preserve its dtype exactly.
        with staging.open("wb") as fh:
            np.savez(
                fh,
                x_sigma=torch.stack(x).cpu().numpy(),
                x0_pred=torch.stack(x0).cpu().numpy(),
                sigma=torch.stack(sigma).cpu().numpy(),
                stage=np.asarray([row[0] for row in draws]),
                draw=np.asarray([row[1] for row in draws]),
                call=np.asarray([row[2] for row in draws]),
            )
        staging.replace(destination)
        return dict(path=str(destination), bytes=destination.stat().st_size, count=n)


class Profile:
    def __init__(self, official, gpu, cfg):
        from stage_timing import WorkerProfile

        self.clock = WorkerProfile(official.torch, gpu, None)
        self.official, self.cfg, self.gpu = official, cfg, gpu

    def score_tensor(self, sample):
        torch = self.official.torch
        idx = torch.full((sample.shape[0],), -1, dtype=torch.int64, device=sample.device)
        score = ((self.official.extract_value_from_latent_sequence(sample, idx) + 1) / 2).clamp(0, 1)
        if score.dtype != torch.float32:
            raise ValueError(f"Unexpected Cosmos value score dtype: {score.dtype}")
        return score

    def stage(self, stage, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if stage == "action":
                self.request = json.loads(Path(self.cfg.single_request).read_text())
                validate(self.request["plan"])
                self.clock.seed = kwargs["seed"]
                self.clock.events, self.clock.draws = {}, {}
                self.futures, self.values, self.future_values = {}, {}, {}
                self.trace = Trace() if self.request.get("trace") else None
                self.trace_labels = []
                self.slots = {}
            model = kwargs.get("model", args[1] if len(args) > 1 else None)
            generate = model.generate_samples_from_batch
            draw = 0
            slots_by_stage = {
                "action": ("action",),
                "future": (
                    "future_proprio",
                    "future_wrist_image",
                    "future_wrist_image2",
                    "future_image",
                    "future_image2",
                ),
                "value": ("value",),
            }

            def tracked(batch, *pos, **opts):
                nonlocal draw
                i = draw
                draw += 1
                native_depth = DEPTHS[stage][i]
                full = NATIVE[stage][i]
                mask = self.request["plan"][stage][i]
                seed = self.clock.seed + (i % 5 if stage == "value" else i)
                if opts["num_steps"] != native_depth or opts["seed"] != seed:
                    raise ValueError(f"Unexpected upstream {stage} draw {i}")
                if i == 0 and self.trace is not None:
                    self.slots[stage] = [
                        int(batch[k + "_latent_idx"].item())
                        for k in slots_by_stage[stage]
                        if k + "_latent_idx" in batch
                    ]
                    self.slots[stage] = [idx for idx in self.slots[stage] if idx >= 0]
                settings = dict(opts)
                if stage != "action":
                    settings["seed"] += self.request.get("rescore_seed_offset", 0)
                before = self.clock.calls

                def run(spec, variant, trace=None):
                    with sampler_override(model, native_depth, variant, trace):
                        return generate(batch, *pos, **spec)

                native = self.clock.measure(stage + "_sample", run, settings, mask, self.trace)
                observed = self.clock.calls - before
                if observed != charge(mask):
                    raise ValueError(f"{stage} draw {i}: {observed} actual calls for mask {mask}")
                self.clock.draws.setdefault(stage, []).append(
                    dict(
                        draw=i,
                        seed=settings["seed"],
                        native_steps=native_depth,
                        grid=positions(mask),
                        denoiser_calls=observed,
                    )
                )
                if self.trace is not None:
                    self.trace_labels.extend((stage, i, c) for c in range(observed))
                if self.request.get("cache") and stage == "future":
                    self.futures[i] = {
                        m: native if m == full else run(settings, m) for m in choices(full)
                    }
                if self.request.get("cache") and stage == "value":
                    branch = i // 5
                    scores = {
                        m: self.score_tensor(native if m == full else run(settings, m)).item()
                        for m in choices(full)
                    }
                    self.values[i] = scores
                    base = NATIVE["future"][branch]
                    self.future_values[i] = {
                        m: scores[full]
                        if m == base
                        else self.score_tensor(
                            run(dict(settings, previous_generated_latent=parent), full)
                        ).item()
                        for m, parent in self.futures[branch].items()
                    }
                return native

            with patch.object(model, "generate_samples_from_batch", tracked):
                result = self.clock.measure(stage, fn, *args, **kwargs)
            if draw != len(DEPTHS[stage]):
                raise ValueError(f"Expected {len(DEPTHS[stage])} draws in {stage}, observed {draw}")
            return result

        return wrapped

    def publish(self):
        self.official.torch.cuda.synchronize()

        def fields(events):
            return dict(
                wall_seconds=sum(t for t, _, _ in events),
                cuda_seconds=sum(pair[0].elapsed_time(pair[1]) / 1000 for _, _, pair in events),
                denoiser_calls=sum(n for _, n, _ in events),
            )

        timing = {name: fields(ev) for name, ev in self.clock.events.items()}
        for stage, draws in self.clock.draws.items():
            for draw, event in zip(draws, self.clock.events[stage + "_sample"], strict=True):
                draw.update(fields([event]))
        result = dict(
            gpu=self.gpu,
            seed=self.clock.seed,
            mode=self.request["mode"],
            stages=timing,
            draws=self.clock.draws,
            slots=self.slots,
            actual_network_forwards=sum(timing[s]["denoiser_calls"] for s in STAGES),
        )
        if self.request.get("cache"):
            result.update(value_scores=self.values, future_scores=self.future_values)
        if self.trace is not None:
            path = f"{self.request['trace']}/gpu-{self.gpu}.npz"
            result["trace"] = self.trace.save(path, self.trace_labels)
        self.futures = {}
        return result


class ResultQueue:
    def __init__(self, queue, profile):
        self.queue, self.profile = queue, profile

    def put(self, packet):
        if packet["type"] == "result":
            packet["return_dict"]["stage_timing"] = self.profile.publish()
        self.queue.put(packet)


def run_worker(gpu, cfg, stats, task_queue, result_queue, error_queue, shutdown):
    from cosmos_policy.experiments.robot import cosmos_utils as official
    from uai_cache import register_configs_offline

    profile = Profile(official, gpu, cfg)
    with register_configs_offline(), ExitStack() as stack:
        for stage, name in (
            ("action", "get_action"),
            ("future", "get_future_state_prediction"),
            ("value", "get_value_prediction"),
        ):
            stack.enter_context(
                patch.object(official, name, profile.stage(stage, getattr(official, name)))
            )
        for name, key in (
            ("get_future_images_from_generated_samples", "future_decode"),
            ("aggregate_value_predictions", "value_aggregate"),
        ):
            stack.enter_context(
                patch.object(official, name, profile.clock.wrap(getattr(official, name), key))
            )
        for name in ("get_model", "get_planning_model"):
            stack.enter_context(
                patch.object(official, name, profile.clock.model_loader(getattr(official, name)))
            )
        official.persistent_parallel_worker(
            gpu, cfg, stats, task_queue, ResultQueue(result_queue, profile), error_queue, shutdown
        )
