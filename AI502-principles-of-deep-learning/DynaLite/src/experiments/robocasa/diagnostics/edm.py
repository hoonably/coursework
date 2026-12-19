"""Per-draw RoboCasa numerical diagnostic, using the archived calibration inputs."""

import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from protocol import load, save
from study import configure
from worker import sampler_override

ROOT = Path(__file__).resolve().parent
COARSE = (1, 2, 3, 5, 10, 20)
SLOTS = {"Action": [5], "Future": [6, 7, 8, 9], "Value": [10]}


class VelocityRecorder:
    def __init__(self, slots):
        import torch

        self.torch = torch
        self.slots = slots
        self.points = []
        self.first = self.previous = self.previous_sigma = None
        self.first_norm = 0.0

    def part(self, t):
        return t[:, :, self.slots, :, :].reshape(-1).to(self.torch.float64)

    def capture(self, x, x0, sigma):
        s = sigma.item()
        torch = self.torch
        v = (self.part(x) - self.part(x0)) / s
        norm = torch.linalg.vector_norm(v).item()
        if not math.isfinite(norm) or norm <= 0 or s <= 0:
            raise ValueError("Invalid velocity or sigma")
        if self.first is None:
            self.first, self.first_norm = v.clone(), norm
        cos = torch.dot(self.first, v).item() / (self.first_norm * norm)
        point = dict(sigma=s, cos=max(-1.0, min(1.0, cos)), ratio=norm / self.first_norm)
        if self.previous is not None:
            if self.previous_sigma <= s:
                raise ValueError("Nondecreasing noise trace")
            rate = torch.linalg.vector_norm(v - self.previous).item() / (self.previous_sigma - s)
            point.update(
                variation=rate,
                variation_rms=rate / math.sqrt(v.numel()),
                interval_sigma=math.sqrt(s * self.previous_sigma),
            )
        self.points.append(point)
        self.previous, self.previous_sigma = v, s


@contextmanager
def diagnostic(model, stage, target, store):
    """Always return the untouched reference sample to downstream stages."""
    import torch

    gen = model.generate_samples_from_batch
    draw = -1

    def generate(batch, *a, **opts):
        nonlocal draw
        draw += 1
        if draw != target:
            return gen(batch, *a, **opts)
        native = model.sampler.forward

        def forward(field, noise, **kw):
            ref = native(field, noise, **kw)
            tracer = VelocityRecorder(SLOTS[stage])

            def capture(x, sigma):
                x0 = field(x, sigma)
                tracer.capture(x, x0, sigma)
                return x0

            native(capture, noise, **dict(kw, num_steps=100, sigma_min=0.02))
            if not (
                len(tracer.points) == 100
                and math.isclose(tracer.points[-1]["sigma"], 0.02, rel_tol=1e-5)
            ):
                raise RuntimeError("Unexpected dense noise grid")

            def output(n):
                count = 0

                def inc(*args):
                    nonlocal count
                    count += 1

                with model.net.register_forward_pre_hook(inc):
                    if n == 2:
                        # Calling the native solver with num_steps=2 triggers one forward.
                        with sampler_override(model, 5, 17):
                            pred = native(field, noise, **dict(kw, num_steps=5))
                    else:
                        pred = native(field, noise, **dict(kw, num_steps=n))
                if count != n:
                    raise ValueError((n, count))
                return tracer.part(pred)

            fine = output(50)
            errors = [
                (
                    torch.linalg.vector_norm(output(n) - fine) / (torch.linalg.vector_norm(fine) + 1e-12)
                ).item()
                for n in COARSE
            ]
            store[stage] = dict(
                slots=SLOTS[stage],
                seed=opts["seed"],
                draw_index=target,
                coarse_nfe=COARSE,
                fine_nfe=50,
                trace=tracer.points,
                error=errors,
                sigma_min=float(kw["sigma_min"]),
                sigma_max=float(kw["sigma_max"]),
            )
            return ref

        with patch.object(model.sampler, "forward", forward):
            return gen(batch, *a, **opts)

    with patch.object(model, "generate_samples_from_batch", generate):
        yield
    assert stage in store


def main(lane):
    import torch

    rc, cfg = configure(Path(os.environ["RC_PINNED_EVAL_CHECKPOINT"]).parent)
    from cosmos_policy.experiments.robot import cosmos_utils as vendor

    assert not cfg.randomize_seed and not cfg.planning_model_ckpt_path
    torch.cuda.set_device(lane)
    stats = vendor.load_dataset_stats(cfg.dataset_stats_path)
    model, _ = vendor.get_model(cfg)
    model = model.to(torch.device("cuda", lane))
    vendor.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path, worker_id=lane)
    assert vendor.get_latent_indices_from_model_config(model) == (1, 4, 6, 9)
    seed = cfg.seed + lane
    for i in range(lane, 20, 4):
        out = ROOT / "draws" / f"{i:02d}.json"
        if out.exists():
            continue
        t0 = perf_counter()
        base = ROOT.parent / "robocasa" / "calibration" / f"{i:02d}.json"
        row = load(base)
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
            obs = {k: data[k] for k in ("primary_image", "secondary_image", "wrist_image", "proprio")}
            ref = data["actions"][lane]
        measured = {}
        branch = i % 3
        val = (i // 3 + i % 3) % 5
        with diagnostic(model, "Action", 0, measured):
            a = vendor.get_action(
                cfg,
                model,
                stats,
                obs,
                row["text"],
                seed=seed,
                randomize_seed=False,
                num_denoising_steps_action=cfg.num_denoising_steps_action,
                generate_future_state_and_value_in_parallel=False,
                worker_id=lane,
            )
        np.testing.assert_allclose(a["actions"][:16], ref, rtol=0, atol=1e-6)
        ix = a["latent_indices"]
        assert ix["action_latent_idx"] == 5 and ix["value_latent_idx"] == 10
        assert sorted(v for k, v in ix.items() if k.startswith("future_") and v >= 0) == SLOTS["Future"]
        with diagnostic(model, "Future", branch, measured):
            f = vendor.get_future_state_prediction(
                cfg,
                model=model,
                data_batch=a["data_batch"],
                generated_latent_with_action=a["generated_latent"],
                orig_clean_latent_frames=a["orig_clean_latent_frames"],
                **{k: v for k, v in ix.items() if k.startswith("future_")},
                seed=seed,
                randomize_seed=False,
                num_denoising_steps_future_state=cfg.num_denoising_steps_future_state,
                use_ensemble_future_state_predictions=True,
                num_future_state_predictions_in_ensemble=3,
                future_state_ensemble_aggregation_scheme=cfg.future_state_ensemble_aggregation_scheme,
            )
        with diagnostic(model, "Value", branch * 5 + val, measured):
            v = vendor.get_value_prediction(
                cfg,
                model=model,
                data_batch=a["data_batch"],
                future_state_samples_list=f["future_state_samples_list"],
                seed=seed,
                randomize_seed=False,
                num_denoising_steps_value=cfg.num_denoising_steps_value,
                use_ensemble_value_predictions=True,
                num_value_predictions_in_ensemble=5,
            )
        score = float(v["value_prediction"])
        np.testing.assert_allclose(score, row["official_scores"][lane], atol=1e-6, rtol=0)
        save(
            out,
            dict(
                index=i,
                task=row["task"],
                lane=lane,
                score=score,
                stages=measured,
                seconds=perf_counter() - t0,
            ),
        )
        print("verified", i, score, perf_counter() - t0, flush=True)


if __name__ == "__main__":
    import subprocess
    from contextlib import ExitStack

    from gpu import reserve

    if len(sys.argv) > 1:
        main(int(sys.argv[1]))
    else:
        with ExitStack() as ctx:
            reserve(ctx, "edm")
            jobs = [subprocess.Popen([sys.executable, __file__, str(i)]) for i in range(4)]
            if any([p.wait() for p in jobs]):
                raise RuntimeError("Check EDM worker errors")
