"""Benchmark environments. Importing this package registers them with Gymnasium.

Every environment reports its per-step constraint cost in info["cost"] (0 when the constraints hold),
which is the only cost the algorithms read.

  safety_gymnasium/<task>             Safety-Gymnasium tasks (envs/safety.py; needs `--extra safety`):
                                      velocity: SafetyAntVelocity-v1, SafetyHalfCheetahVelocity-v1,
                                      SafetyHopperVelocity-v1, SafetyHumanoidVelocity-v1;
                                      navigation: SafetyPointPush1-v0, SafetyRacecarCircle1-v0,
                                      SafetyCarButton1-v0, SafetyPointGoal1-v0
  StabilizeAvoid-DoubleIntegrator-v0,     stabilize-avoid tasks of the EF-PPO paper (envs/stabilize_avoid.py;
  StabilizeAvoid-F16-v0                   needs `--extra stabilize-avoid`); `-Eval-v0` variants start from the
                                      paper's evaluation states

Entry points are strings, so the optional dependencies are imported only when an environment is made.
"""

import gymnasium as gym

from envs.safety import NAVIGATION_TASKS, VELOCITY_TASKS

for _task in VELOCITY_TASKS + NAVIGATION_TASKS:
    gym.register(id=f"safety_gymnasium/{_task}", entry_point="envs.safety:SafetyGymnasiumEnv",
                 kwargs={"task": _task})

for _name, _task, _steps in [("DoubleIntegrator", "double_integrator", 200), ("F16", "f16", 256)]:
    gym.register(id=f"StabilizeAvoid-{_name}-v0", entry_point="envs.stabilize_avoid:StabilizeAvoidEnv",
                 kwargs={"task": _task}, max_episode_steps=_steps)
    # evaluation variant: cycles through the paper's evaluation start states
    gym.register(id=f"StabilizeAvoid-{_name}-Eval-v0", entry_point="envs.stabilize_avoid:StabilizeAvoidEnv",
                 kwargs={"task": _task, "start": "eval"}, max_episode_steps=_steps)
