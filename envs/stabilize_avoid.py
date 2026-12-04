"""Stabilize-avoid control tasks from the EF-PPO paper (O. So and C. Fan, "Solving Stabilize-Avoid Optimal
Control via Epigraph Form and Deep Reinforcement Learning", RSS 2023, arXiv:2305.14154) as Gymnasium
environments with info["cost"]. Stabilize-avoid: reach the goal set and stay there, never violating the
constraints.

The task definitions come from the mit-realm/efppo package and the F16 dynamics from jax-f16 (installed
with `--extra stabilize-avoid`). Gymnasium port of sdh-crl's EFPPOEnv
(rl/deprl/src/deprl/env_wrappers/efppo_wrapper.py). A task is defined functionally (`step`, running cost
`l`, constraints `h_components` with negative = safe, `get_obs`, `sample_x0_train`, `should_reset`); this
adapter runs it as a stateful environment:
  - action: [-1, 1]^nu, rescaled to the box spanned by the task's discrete action set and fed to the
    dynamics directly (the paper's discrete-to-continuous lookup is bypassed, as in sdh-crl);
  - reward: -l(state, control); cost (info["cost"]): constraint violation depth max(max_i h_i, 0) of the
    next state, 0 when safe;
  - termination: `should_reset` (F16: the aircraft state froze); truncation: the registered time limit;
  - info["in_goal"]: the next state is in the goal set (the running cost l is 0 exactly there);
  - info["stage_cost"]: the paper's stage cost l(state, control) (= -reward), summed over an episode it is
    the cost the paper reports; info["constraint_value"]: max_i h_i of the next state, the largest of the paper's constraint
    functions (<= 0: all constraints hold; > 0: by how much the worst one is violated);
  - start states: `start="train"` samples the task's training distribution (`sample_x0_train`, uniform
    over a box; many of these starts cannot be kept safe), `start="eval"` cycles through the paper's
    evaluation start states (`get_x0_eval`: double integrator 13 states in the control-invariant set,
    F16 128 safe states on a pitch x altitude grid).
Registered by the envs package as `StabilizeAvoid-DoubleIntegrator-v0` (200 steps, as in sdh-crl) and
`StabilizeAvoid-F16-v0` (F16 ground-collision avoidance with floor and ceiling, 256 steps, the paper's
training horizon), plus `...-Eval-v0` variants with `start="eval"`.
"""

import importlib
import sys

import gymnasium as gym
import numpy as np

TASKS = {
    "double_integrator": ("efppo.task.dbint", "DbInt"),
    "f16": ("efppo.task.f16", "F16GCASFloorCeil"),
}


class StabilizeAvoidEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task="double_integrator", reward_scale=1.0, start="train"):
        import jax
        import jax.numpy as jnp
        import jax.random as jr

        # efppo's jax_utils (used by the F16 task) does `import jax.config`; current jax only has the
        # `jax.config` attribute, not the submodule, so alias it for that import
        sys.modules.setdefault("jax.config", jax.config)
        module, cls = TASKS[task]
        self.task = getattr(importlib.import_module(module), cls)()
        self.task.discr_to_cts = lambda control: jnp.asarray(control, dtype=jnp.float32)
        self._jnp, self._jr = jnp, jr
        self.reward_scale = float(reward_scale)

        corners = np.asarray(self.task.discrete_actions, dtype=np.float64)
        self._low, self._high = corners.min(axis=0), corners.max(axis=0)
        self.action_space = gym.spaces.Box(-1.0, 1.0, self._low.shape, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (int(self.task.nobs),), dtype=np.float32)
        self._key = jr.PRNGKey(0)
        self._state = None
        assert start in ("train", "eval"), start
        self.start = start
        self._eval_x0 = np.asarray(self.task.get_x0_eval()) if start == "eval" else None
        self._eval_index = 0

        def transition(state, control):
            next_state = self.task.step(state, control)
            cost = jnp.maximum(jnp.max(self.task.h_components(next_state)), 0.0)  # violation depth
            in_goal = jnp.all(self.task.l_components(next_state, control) == 0.0)
            h = jnp.max(self.task.h_components(next_state))
            return (next_state, self.task.get_obs(next_state), self.task.l(state, control), cost, h,
                    self.task.should_reset(next_state), in_goal)

        self._transition = jax.jit(transition)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._key = self._jr.PRNGKey(int(seed))
        if self.start == "eval":  # the paper's evaluation states, in a fixed cycle
            self._state = self._jnp.asarray(self._eval_x0[self._eval_index % len(self._eval_x0)])
            self._eval_index += 1
        else:
            self._key, key = self._jr.split(self._key)
            self._state = self.task.sample_x0_train(key, 1)[0]
        h = float(np.max(np.asarray(self.task.h_components(self._state))))
        return (np.asarray(self.task.get_obs(self._state), dtype=np.float32),
                {"cost": 0.0, "in_goal": False, "stage_cost": 0.0, "constraint_value": h})

    @property
    def num_eval_states(self):
        return None if self._eval_x0 is None else len(self._eval_x0)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        control = self._jnp.asarray(self._low + (action + 1.0) * 0.5 * (self._high - self._low), dtype=self._jnp.float32)
        self._state, obs, stage_cost, cost, h, reset, in_goal = self._transition(self._state, control)
        return (np.asarray(obs, dtype=np.float32), -float(stage_cost) * self.reward_scale, bool(reset), False,
                {"cost": float(cost), "in_goal": bool(in_goal), "stage_cost": float(stage_cost), "constraint_value": float(h)})
