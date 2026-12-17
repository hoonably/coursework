"""Extend the pinned worker only during conditional calibration queries."""

from unittest.mock import patch


def joint_worker(*worker_args):
    from design import DEPTHS, NATIVE, choices
    from worker import Profile, sampler_override
    from worker import worker as launch

    def score(profile, x):
        return profile.value(x)

    original_stage, original_publish = Profile.stage, Profile.publish

    def stage(profile, name, fn):
        if name == "action":
            return original_stage(profile, name, fn)

        def outer(*args, **kwargs):
            model = kwargs["model"] if "model" in kwargs else args[1]
            raw_generate = model.generate_samples_from_batch

            def inner(*args, **kwargs):
                if not profile.request.get("joint_cache"):
                    return fn(*args, **kwargs)
                if name == "future":
                    profile.joint_parents, profile.joint_values = {}, {}
                native_generate = model.generate_samples_from_batch
                draw = 0

                def capture(batch, *pos, **opts):
                    nonlocal draw
                    i = draw
                    draw += 1
                    full = NATIVE[name][i]
                    assert profile.request["plan"][name][i] == full
                    native = native_generate(batch, *pos, **opts)

                    def generate(mask, settings):
                        with sampler_override(model, DEPTHS[name][i], mask):
                            return raw_generate(batch, *pos, **settings)

                    if name == "future":
                        profile.joint_parents[i] = {
                            m: native if m == full else generate(m, opts) for m in choices(full)
                        }
                    else:
                        branch = i // 5
                        vals = {}
                        for fm, parent in profile.joint_parents[branch].items():
                            settings = dict(opts, previous_generated_latent=parent)
                            vals[fm] = {
                                vm: score(
                                    profile,
                                    native
                                    if fm == NATIVE["future"][branch] and vm == full
                                    else generate(vm, settings),
                                )
                                for vm in choices(full)
                            }
                        profile.joint_values[i] = vals
                    return native

                with patch.object(model, "generate_samples_from_batch", capture):
                    return fn(*args, **kwargs)

            return original_stage(profile, name, inner)(*args, **kwargs)

        return outer

    def publish(profile):
        result = original_publish(profile)
        if profile.request.get("joint_cache"):
            result["joint_scores"] = profile.joint_values
            profile.joint_parents = {}
        return result

    with patch.object(Profile, "stage", stage), patch.object(Profile, "publish", publish):
        return launch(*worker_args)
