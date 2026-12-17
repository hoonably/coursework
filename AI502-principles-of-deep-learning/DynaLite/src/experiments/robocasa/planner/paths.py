"""Measure counterfactual gripper trajectories with MuJoCo, without camera rendering."""

from collections import deque
from copy import deepcopy
from unittest.mock import patch

import mujoco
import numpy as np
from rc_sim import padded


def plain(value):
    if isinstance(value, (str, bytes, bool, int, float, np.ndarray, np.generic, type(None))):
        return True
    if isinstance(value, dict):
        return all(plain(key) and plain(item) for key, item in value.items())
    if isinstance(value, (list, tuple, deque)):
        return all(plain(item) for item in value)
    return False


def controllers(robot):
    composite = robot.composite_controller
    objects = [robot, composite, *composite.part_controllers.values(), *robot.gripper.values()]
    for obj in tuple(objects):
        objects.extend(
            value
            for value in vars(obj).values()
            if value is not None and type(value).__module__.startswith("robosuite.controllers")
        )
    return list({id(obj): obj for obj in objects}.values())


class PathSnapshot:
    def __init__(self, env):
        self.env = env
        self.model = env.sim.model._model
        self.data = env.sim.data._data
        self.kind = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(self.model, self.kind))
        mujoco.mj_getState(self.model, self.data, self.state, self.kind)
        self.env_clock = (env.timestep, env.cur_time, env.done)
        self.objects = [
            (obj, {key: deepcopy(value) for key, value in vars(obj).items() if plain(value)})
            for obj in controllers(env.robots[0])
        ]
        (self.site,) = env.robots[0].eef_site_id.values()

    def restore(self):
        mujoco.mj_setState(self.model, self.data, self.state, self.kind)
        self.env.sim.forward()
        mujoco.mj_setState(self.model, self.data, self.state, self.kind)
        self.env.timestep, self.env.cur_time, self.env.done = self.env_clock
        for obj, fields in self.objects:
            vars(obj).update(deepcopy(fields))

    def path(self, actions, render=False):
        self.restore()
        out = []
        if render:
            for action in actions:
                self.env.step(padded(self.env, action))
                self.env._check_success()
                out.append(self.env.sim.data.site_xpos[self.site].copy() * 1000)
        else:
            with (
                patch.object(self.env, "_update_observables", lambda *a, **kw: None),
                patch.object(self.env, "_get_observations", lambda *a, **kw: {}),
            ):
                for action in actions:
                    self.env.step(padded(self.env, action))
                    self.env._check_success()
                    out.append(self.env.sim.data.site_xpos[self.site].copy() * 1000)
        return np.asarray(out)
