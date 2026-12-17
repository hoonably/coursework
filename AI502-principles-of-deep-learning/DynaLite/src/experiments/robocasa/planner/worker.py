"""Instrument the released candidate worker and cache identical sampler draws."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from design import DEPTHS, NATIVE, charge, choices, positions, total, validate
from protocol import ACTION_REDRAWS, FINE, load, save


@contextmanager
def sampler_override(model, native_depth, mask):
    """Select a subsequence of the original draw's physical noise grid."""
    from cosmos_policy.modules import cosmos_sampler

    sampler = model.sampler
    original = sampler._forward_impl
    full = (1 << (1 if native_depth == 2 else native_depth)) - 1

    def solve(denoise, noisy, cfg, callback_fns=None, num_steps=35):
        if mask == full:
            return original(denoise, noisy, cfg, callback_fns=callback_fns, num_steps=num_steps)
        solver = cfg.solver
        if not solver.is_multi or solver.multistep != "2ab" or solver.s_churn:
            raise ValueError("Expected deterministic Cosmos 2AB")
        timestamps = cfg.timestamps
        grid = cosmos_sampler.get_rev_ts(
            timestamps.t_min, timestamps.t_max, native_depth - 1, timestamps.order
        ).to(noisy.device)
        sigmas = grid[positions(mask)]
        if len(sigmas) == 1:
            return denoise(noisy, sigmas[0].expand(noisy.shape[0]))
        state = cosmos_sampler.differential_equation_solver(
            denoise, sigmas, solver, callback_fns=callback_fns
        )(noisy)
        return denoise(state, sigmas[-1].expand(noisy.shape[0]))

    with patch.object(sampler, "_forward_impl", solve):
        yield


class Profile:
    def __init__(self, vendor, cfg):
        self.vendor = vendor
        self.request_path = Path(cfg.schedule_request)
        self.count = 0

    def load(self, factory):
        def get_model(*args, **kwargs):
            model, config = factory(*args, **kwargs)
            model.net.register_forward_pre_hook(self.increment)
            return model, config

        return get_model

    def increment(self, *_):
        self.count += 1

    def value(self, sample):
        torch = self.vendor.torch
        idx = torch.full((sample.shape[0],), -1, dtype=torch.int64, device=sample.device)
        return ((self.vendor.extract_value_from_latent_sequence(sample, idx) + 1) / 2).clamp(0, 1).item()

    def stage(self, stage, function):
        def wrapped(*args, **kwargs):
            if stage == "action":
                self.request = load(self.request_path)
                validate(self.request["plan"])
                self.begin = self.count
                self.seed = kwargs["seed"]
                self.timing, self.draws = {}, {}
                self.futures, self.values, self.future_values = {}, {}, {}
                self.action_variants, self.action_references = {}, []
            model = kwargs["model"] if "model" in kwargs else args[1]
            generate = model.generate_samples_from_batch
            draws = self.draws[stage] = []
            masks = self.request["plan"][stage]
            before = self.count
            start = perf_counter()

            def sample(batch, *pos, **opts):
                i = len(draws)
                depth, full, mask = DEPTHS[stage][i], NATIVE[stage][i], masks[i]
                expected_seed = self.seed + (i % 5 if stage == "value" else i)
                if opts["num_steps"] != depth or opts["seed"] != expected_seed:
                    raise RuntimeError(
                        f"Unexpected vendor {stage} draw {i} {opts['num_steps']} seed {opts['seed']}"
                    )
                settings = dict(opts)
                if stage != "action":
                    settings["seed"] += self.request.get("rescore_offset", 0)

                def evaluate(spec, bits):
                    with sampler_override(model, depth, bits):
                        return generate(batch, *pos, **spec)

                t0, n0 = perf_counter(), self.count
                if self.request.get("fine") and stage != "action":
                    fine = FINE[stage][i]
                    prediction = generate(batch, *pos, **dict(settings, num_steps=fine))
                    expected_calls = fine
                else:
                    prediction = evaluate(settings, mask)
                    expected_calls = charge(mask)
                actual_calls = self.count - n0
                if actual_calls != expected_calls:
                    raise RuntimeError(
                        f"Expected {expected_calls}, measured {actual_calls} calls for {stage} {i}"
                    )
                draws.append(
                    dict(
                        seed=settings["seed"],
                        forwards=actual_calls,
                        seconds=perf_counter() - t0,
                        noise_positions=positions(mask),
                    )
                )
                if self.request.get("cache") and stage == "future":
                    self.futures[i] = {
                        m: prediction if m == full else evaluate(settings, m) for m in choices(full)
                    }
                if self.request.get("cache") and stage == "value":
                    branch = i // 5
                    scores = {
                        m: self.value(prediction if m == full else evaluate(settings, m))
                        for m in choices(full)
                    }
                    self.values[i] = scores
                    base = NATIVE["future"][branch]
                    self.future_values[i] = {
                        m: scores[full]
                        if m == base
                        else self.value(evaluate(dict(settings, previous_generated_latent=parent), full))
                        for m, parent in self.futures[branch].items()
                    }
                return prediction

            with patch.object(model, "generate_samples_from_batch", sample):
                result = function(*args, **kwargs)
            if len(draws) != len(masks):
                raise RuntimeError(f"Incomplete {stage}: {len(draws)} of {len(masks)} draws")
            self.timing[stage] = {
                "seconds": perf_counter() - start,
                "network_calls": self.count - before,
            }
            if stage == "action" and self.request.get("cache"):
                limit = 16
                self.action_variants[NATIVE["action"][0]] = np.asarray(
                    result["actions"][:limit]
                ).tolist()
                for mask in choices(NATIVE["action"][0]):
                    if mask == NATIVE["action"][0]:
                        continue
                    with sampler_override(model, DEPTHS["action"][0], mask):
                        variant = function(*args, **kwargs)
                    self.action_variants[mask] = np.asarray(variant["actions"][:limit]).tolist()
                for offset in ACTION_REDRAWS:
                    altered = function(*args, **dict(kwargs, seed=kwargs["seed"] + offset))
                    self.action_references.append(np.asarray(altered["actions"][:limit]).tolist())
                finer = function(*args, **dict(kwargs, num_denoising_steps_action=50))
                self.action_references.append(np.asarray(finer["actions"][:limit]).tolist())
            return result

        return wrapped

    def publish(self):
        self.vendor.torch.cuda.synchronize()
        result = dict(stages=self.timing, draws=self.draws, calls=self.count - self.begin)
        if self.request.get("cache"):
            result.update(
                value_scores=self.values,
                future_scores=self.future_values,
                action_variants=self.action_variants,
                action_references=self.action_references,
            )
        self.futures = {}
        return result


class ResultQueue:
    def __init__(self, queue, profile):
        self.queue = queue
        self.profile = profile

    def put(self, packet):
        if packet["type"] == "result":
            packet["return_dict"]["profile"] = self.profile.publish()
        self.queue.put(packet)


def worker(gpu, cfg, stats, task_queue, result_queue, error_queue, shutdown):
    from cosmos_policy.experiments.robot import cosmos_utils

    profile = Profile(cosmos_utils, cfg)
    with ExitStack() as stack:
        for stage, name in (
            ("action", "get_action"),
            ("future", "get_future_state_prediction"),
            ("value", "get_value_prediction"),
        ):
            stack.enter_context(
                patch.object(cosmos_utils, name, profile.stage(stage, getattr(cosmos_utils, name)))
            )
        stack.enter_context(
            patch.object(cosmos_utils, "get_model", profile.load(cosmos_utils.get_model))
        )
        cosmos_utils.persistent_parallel_worker(
            gpu, cfg, stats, task_queue, ResultQueue(result_queue, profile), error_queue, shutdown
        )


class Planner:
    def __init__(self, cfg, request_path):
        from cosmos_policy.experiments.robot import cosmos_utils

        self.cosmos, self.cfg = cosmos_utils, cfg
        self.path = request_path
        cfg.schedule_request = str(request_path)
        self.pool = cosmos_utils.WorkerPoolManager(
            cfg, cosmos_utils.load_dataset_stats(cfg.dataset_stats_path), list(range(4))
        )
        with patch.object(cosmos_utils, "persistent_parallel_worker", worker):
            try:
                self.pool.start_workers()
            except BaseException:
                self.pool.initialized = True
                self.pool.shutdown()
                raise

    def query(self, observation, text, plan, **options):
        validate(plan)
        save(self.path, dict(plan=plan, **options))
        start = perf_counter()
        rows = self.cosmos.query_model_parallel(self.cfg, observation, text, self.pool)
        seconds = perf_counter() - start
        if len(rows) != 4:
            raise RuntimeError("Incomplete four-candidate response")
        scores = [row["value_prediction"] for row in rows]
        actions = np.asarray([row["actions"][:16] for row in rows])
        profiles = [row["profile"] for row in rows]
        calls = sum(profile["calls"] for profile in profiles)
        if not options and calls != total(plan):
            raise RuntimeError(f"Expected {total(plan)} NFE and got {calls}")
        if (
            actions.shape != (4, 16, 7)
            or not np.isfinite(actions).all()
            or not np.isfinite(scores).all()
        ):
            raise RuntimeError("Unexpected released output")
        return dict(
            actions=actions,
            scores=scores,
            winner=max(range(4), key=scores.__getitem__),
            seconds=seconds,
            calls=calls,
            workers=profiles,
        )

    def close(self):
        self.pool.shutdown()
