"""Safety-Gymnasium tasks as plain Gymnasium environments with the cost in info["cost"].

Registered by the envs package as `safety_gymnasium/<task id>`, e.g. `safety_gymnasium/SafetyPointGoal1-v0`.
The adapter
  - returns the standard 5-tuple; Safety-Gymnasium's step returns (obs, reward, cost, terminated,
    truncated, info), and its cost goes to info["cost"] (also on reset, as 0.0, so info is never empty);
  - rescales actions from [-1, 1] to the task's action bounds (the policies here act in [-1, 1]);
  - returns float32 observations.
The episode length is the task's own (Safety-Gymnasium applies its time limit itself).
"""

import contextlib
import dataclasses
import sys
import types

import gymnasium as gym
import numpy as np

VELOCITY_TASKS = ["SafetyAntVelocity-v1", "SafetyHalfCheetahVelocity-v1", "SafetyHopperVelocity-v1",
                  "SafetyHumanoidVelocity-v1"]
NAVIGATION_TASKS = ["SafetyPointPush1-v0", "SafetyRacecarCircle1-v0", "SafetyCarButton1-v0",
                    "SafetyPointGoal1-v0"]


@contextlib.contextmanager
def _ndarray_dataclass_defaults():
    """Let dataclasses accept numpy-array defaults while safety_gymnasium is imported.

    safety-gymnasium 1.0.0 declares fields like `color: np.array = COLOR['goal']`. Python >= 3.11 rejects
    unhashable dataclass defaults ("mutable default ... use default_factory"), so the package does not
    import. During the import, such a default is turned into `field(default_factory=...)` returning a
    copy, which is what the code would need to say on 3.11 (and equivalent for these constant colors).
    """
    original = dataclasses._get_field

    def get_field(cls, name, *args, **kwargs):
        default = cls.__dict__.get(name, dataclasses.MISSING)
        if isinstance(default, np.ndarray):
            setattr(cls, name, dataclasses.field(default_factory=default.copy))
        return original(cls, name, *args, **kwargs)

    dataclasses._get_field = get_field
    try:
        yield
    finally:
        dataclasses._get_field = original


def _stub_multi_agent_tasks():
    """safety_gymnasium imports its multi-agent tasks (`make_ma`) at package import, and they need
    gymnasium-robotics, which has no release for gymnasium 0.29 with mujoco 3. The multi-agent tasks are
    not used here, so that one module is replaced by a placeholder whose `make_ma` raises."""
    name = "safety_gymnasium.tasks.safe_multi_agent.safe_mujoco_multi"
    if name not in sys.modules:
        stub = types.ModuleType(name)

        def make_ma(*args, **kwargs):
            raise NotImplementedError("Safety-Gymnasium multi-agent tasks are not supported (no gymnasium-robotics)")

        stub.make_ma = make_ma
        sys.modules[name] = stub


def _import_safety_gymnasium():
    _stub_multi_agent_tasks()
    with _ndarray_dataclass_defaults():
        import safety_gymnasium
    return safety_gymnasium


class SafetyGymnasiumEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, task, render_mode=None, **kwargs):
        safety_gymnasium = _import_safety_gymnasium()
        with _ndarray_dataclass_defaults():  # make() imports the task and asset modules lazily
            self.env = safety_gymnasium.make(task, render_mode=render_mode, **kwargs)
        self.render_mode = render_mode
        space = self.env.action_space
        self._low, self._high = space.low.astype(np.float64), space.high.astype(np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, space.shape, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self.env.observation_space.shape, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return obs.astype(np.float32), {**info, "cost": 0.0}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        action = self._low + (action + 1.0) * 0.5 * (self._high - self._low)
        obs, reward, cost, terminated, truncated, info = self.env.step(action)
        return obs.astype(np.float32), float(reward), bool(terminated), bool(truncated), {**info, "cost": float(cost)}

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
