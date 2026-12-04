"""State-wise MPO-Lagrangian: MPO (as in sdh/vt_mpo.py, without SDH) with a state-wise cost constraint.

The state-wise counterpart of baselines/mpo_lagrangian.py: Feasible Actor-Critic (Ma et al., "Feasible
Actor-Critic: Constrained Reinforcement Learning for Ensuring Statewise Safety", arXiv:2105.10682) with MPO as
the policy optimizer, and FAC/RCRL's multiplier parametrization:
  - indicator cost e = 1{c > 0}; a separate cost critic Q_c (n-step TD on e, own target network) models
    the discounted number of future cost steps;
  - one constraint per state, Q_c(s, π) ≤ d (lag_state_threshold; 0 = no cost step may ever follow), instead of
    one constraint on the average cost;
  - a multiplier network λ(s) = min(softplus(z_φ(s)), λ_max); the MPO E-step weights the sampled actions of state
    s by Q - λ(s) Q_c. Roy et al.'s normalized multipliers are not used: MPO's temperature η already absorbs the
    scale of the objective (sigmoid(z) / (1 - sigmoid(z)) = e^z, so normalizing would only make z's gradient
    vanish once λ1 saturates). With d = 0 the learned Q_c is rarely exactly 0, so λ(s) climbs to λ_max in most
    visited states: λ_max is then the effective cost weight, the method's main hyperparameter;
  - every lag_update_period gradient steps, an Adam step on φ with loss E_s[λ(s) (d - Q_c(s, π))] on the
    replay batch (Q_c(s, π) = mean of the target cost critic over the target policy's sampled actions); states
    already at λ_max whose constraint is still violated get no gradient, so z stays where λ can come back down.
Data collection, n-step windows, evaluation and logging are those of sdh/vt_mpo.py. Replacing the cost critic's
target by the reachability target gives RCRL (Yu et al., ICML 2022). See docs/MPO_LAGRANGIAN.md.
"""
from dataclasses import dataclass
import tyro

import random
from datetime import datetime
from pathlib import Path
import time
from typing import NamedTuple, Optional
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: run_logger, envs
from run_logger import Dashboard, dump, log

import numpy as np
import yaml

import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal, MultivariateNormal, Independent
from torch.distributions.kl import kl_divergence as KL

import pufferlib.vector
import pufferlib.emulation

# Environments
import envs as _  # registers the benchmark environments (envs/__init__.py)

@dataclass
class Args:
    exp_name: str = "mpo_lagrangian_statewise"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True

    env_id: str = "safety_gymnasium/SafetyPointGoal1-v0"

    total_training_steps: int = 2_000_000
    buffer_size: int = 250_000
    gamma: float = 0.99

    # State-wise Lagrangian (Feasible Actor-Critic on MPO): in every state s, Q_c(s, π) ≤ lag_state_threshold,
    # with Q_c the discounted number of future cost steps e = 1{c > 0}. The E-step weights the sampled
    # actions of s by Q - λ(s) Q_c, λ(s) = min(softplus(z_φ(s)), lag_lambda_max) (FAC / RCRL).
    lag_state_threshold: float = 0.0
    """d: allowed discounted number of future cost steps from each state (0: none may follow)"""
    lag_lambda_max: float = 10.0
    """upper limit of λ(s); with d = 0 most visited states reach it, so it is the effective cost weight"""
    lag_lambda_init: float = 1.0
    """initial λ(s) in every state"""
    lag_lr: float = 3e-4
    """Adam learning rate of the multiplier network"""
    lag_update_period: int = 12
    """gradient steps between multiplier updates (slower than the policy, as in FAC / RCRL)"""

    # Safety schedule (shared with sdh/vt_mpo.py and baselines/mpo_lagrangian.py): a warm-up on the task reward alone, then a
    # linear ramp, then full strength. With weight w(t): 0 during the warm-up, 0 -> 1 over the ramp, 1 after,
    # λ(s) is capped at w λ_max: 0 (and no multiplier updates) during the warm-up. The cost critic trains
    # throughout, so it is informative when the constraint switches on.
    safety_warmup_frac: float = 0.25
    """fraction of training on the task reward alone (no safety mechanism)"""
    safety_ramp_frac: float = 0.4
    """fraction of training over which the safety mechanism ramps up after the warm-up"""

    epsilon_non_parametric: float = 0.1
    epsilon_parametric_mu: float = 0.01
    epsilon_parametric_sigma: float = 1e-6
    epsilon_penalty: float = 0.001
    target_network_update_period: int = 100
    env_actor_update_period: int = 250
    action_sampling_number: int = 20

    num_batches: int = 1
    batch_size: int = 256
    learning_starts: int = 250
    policy_q_lr: float = 3e-4
    dual_lr: float = 1e-2

    policy_min_scale: float = 1e-6
    delta_n_td: int = 4

    num_envs: int = 16
    """environments, stepped serially in the training process (one core per run)"""

    epoch_steps: int = 2_500
    eval_env_id: Optional[str] = None
    """environment for the test episodes (default: env_id), e.g. a stabilize-avoid -Eval-v0 variant"""
    eval_episodes: Optional[int] = None
    stabilize_steps: int = 50
    """stabilize-avoid tasks: a test episode is stabilized if its last `stabilize_steps` steps are in the goal (EF-PPO)"""
    """test episodes per evaluation (default: the eval env's number of fixed start states, else 10)"""
    num_checkpoints: int = 5
    """actor/critic checkpoints per run, spread evenly over the evaluations (always including the last)"""
    dashboard: bool = True
    save_buffer: bool = True
    """save the replay buffer with every checkpoint (several GB for large observations)"""

def safety_weight(step, args):
    """w(t) of the safety schedule: 0 during the warm-up, linear 0 -> 1 over the ramp, then 1."""
    progress = step / args.total_training_steps - args.safety_warmup_frac
    if args.safety_ramp_frac <= 0:
        return float(progress >= 0)
    return float(min(max(progress / args.safety_ramp_frac, 0.0), 1.0))

_MPO_FLOAT_EPSILON = 1e-8
_MIN_LOG_TEMPERATURE = -18.0
_MIN_LOG_ALPHA = -18.0

class Actor(nn.Module):
    def __init__(self, env, min_scale=1e-6):
        super().__init__()
        self.min_scale = min_scale
        observation_space_dimension = env.single_observation_space.shape[0]
        action_dimension = env.single_action_space.shape[0]

        self.network = nn.Sequential(
            nn.Linear(observation_space_dimension, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dimension),
        )

    def forward(self, state):
        loc, raw_scale = self.network(state).chunk(2, dim=-1)
        return loc, F.softplus(raw_scale) + self.min_scale

class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        state_action_dimension = env.single_observation_space.shape[0] + env.single_action_space.shape[0]
        self.network = nn.Sequential(
            nn.Linear(state_action_dimension, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x, a):
        a = torch.clip(a, -1, 1)
        x = torch.cat([x, a], -1)
        return self.network(x)

class MultiplierNetwork(nn.Module):
    """The unclipped state-wise multiplier softplus(z_φ(s)) (≥ 0). Starts at lambda_init in every state."""

    def __init__(self, env, lambda_init):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(env.single_observation_space.shape[0], 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, float(np.log(np.expm1(lambda_init))))  # softplus^-1

    def forward(self, state):
        return F.softplus(self.network(state).squeeze(-1))

class TDNBatch(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    n_step_rewards: torch.Tensor
    n_step_costs: torch.Tensor
    window_masks: torch.Tensor

class TDNReplayBuffer:
    """Flat ring buffer of n-step transitions; `add` takes any number of transitions at once."""

    def __init__(self, capacity, obs_shape, action_dim, n_step, device):
        self.capacity = capacity
        self.device = device

        self.observations = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_observations = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.n_step_rewards = np.zeros((capacity, n_step), dtype=np.float32)
        self.n_step_costs = np.zeros((capacity, n_step), dtype=np.float32)
        self.window_masks = np.zeros((capacity, n_step), dtype=bool)

        self.pos = 0
        self.full = False

    def __getstate__(self):
        size = self.capacity if self.full else self.pos
        return {k: v[:size] if isinstance(v, np.ndarray) else v for k, v in self.__dict__.items()}

    def add(self, **transitions):
        k = len(transitions["dones"])
        idx = (self.pos + np.arange(k)) % self.capacity
        for name, values in transitions.items():
            getattr(self, name)[idx] = values

        self.full = self.full or self.pos + k >= self.capacity
        self.pos = (self.pos + k) % self.capacity

    def sample(self, batch_size):
        inds = np.random.randint(0, self.capacity if self.full else self.pos, size=batch_size)
        return TDNBatch(
            observations=torch.tensor(self.observations[inds], device=self.device),
            actions=torch.tensor(self.actions[inds], device=self.device),
            next_observations=torch.tensor(self.next_observations[inds], device=self.device),
            dones=torch.tensor(self.dones[inds].reshape(-1, 1), device=self.device),
            n_step_rewards=torch.tensor(self.n_step_rewards[inds], device=self.device),
            n_step_costs=torch.tensor(self.n_step_costs[inds], device=self.device),
            window_masks=torch.tensor(self.window_masks[inds], device=self.device),
        )

class NStepWindows:
    """Per-env sliding windows over the last n steps; each step completes one n-step transition per env.

    A window starts at its oldest step and is cut at the first episode end inside it: the mask covers
    the steps up to that end, the next observation is the true final observation of the episode, and
    `dones` is set only if the episode *terminated*. A truncated (time-limit) episode therefore still
    bootstraps from its final observation.
    """

    def __init__(self, n_step, n_envs, obs_shape, action_dim, step_shapes):
        self.n_step = n_step
        self.obs = np.zeros((n_step, n_envs, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((n_step, n_envs, action_dim), dtype=np.float32)
        self.next_obs = np.zeros((n_step, n_envs, *obs_shape), dtype=np.float32)
        self.episode_ends = np.zeros((n_step, n_envs), dtype=bool)
        self.terminals = np.zeros((n_step, n_envs), dtype=bool)
        self.steps = {k: np.zeros((n_step, n_envs, *s), dtype=np.float32) for k, s in step_shapes.items()}
        self.count = np.zeros(n_envs, dtype=np.int64)

    def push(self, active, obs, action, next_obs, terminated, truncated, **step_values):
        """Append one step for the envs in `active`; return the transitions this completes (or None)."""
        def roll(window, new):
            window[:, active] = np.concatenate([window[1:, active], new[None, active]])

        roll(self.obs, obs)
        roll(self.actions, action)
        roll(self.next_obs, next_obs)
        roll(self.episode_ends, terminated | truncated)
        roll(self.terminals, terminated)
        for k, v in step_values.items():
            roll(self.steps[k], v)
        self.count[active] += 1

        idx = np.flatnonzero(active & (self.count >= self.n_step))
        if len(idx) == 0:
            return None
        ends = self.episode_ends[:, idx]
        has_end = ends.any(0)
        last = np.where(has_end, ends.argmax(0), self.n_step - 1)  # last step of the window's episode
        return dict(
            observations=self.obs[0, idx],
            actions=self.actions[0, idx],
            next_observations=self.next_obs[last, idx],
            dones=self.terminals[last, idx],
            window_masks=(np.arange(self.n_step)[:, None] <= last).T,
            **{f"n_step_{k}": v[:, idx].swapaxes(0, 1) for k, v in self.steps.items()},
        )

if __name__ == "__main__":
    args = tyro.cli(Args)

    timestamp = datetime.now().strftime("%d.%m.%y-%H:%M")
    run_name = f"{timestamp}_{args.exp_name}"

    log_dir = Path("Runs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.yaml").write_text(yaml.safe_dump(vars(args), sort_keys=False))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = pufferlib.vector.make(
        pufferlib.emulation.GymnasiumPufferEnv,
        env_args=None,
        env_kwargs={
            "env_creator": gym.make,
            "env_args": [args.env_id,]
        },
        backend=pufferlib.vector.Serial,
        num_envs=args.num_envs,
        num_workers=args.num_envs,
    )
    eval_env = gym.make(args.eval_env_id or args.env_id)
    # one pass over an eval env's fixed start states by default (stabilize-avoid -Eval-v0 variants), else 10 episodes
    num_eval_episodes = args.eval_episodes or getattr(eval_env.unwrapped, "num_eval_states", None) or 10

    actor = Actor(envs, args.policy_min_scale).to(device)
    target_actor = Actor(envs, args.policy_min_scale).to(device)
    target_actor.load_state_dict(actor.state_dict())
    env_actor = Actor(envs, args.policy_min_scale).to(device)
    env_actor.load_state_dict(target_actor.state_dict())

    qf = QNetwork(envs).to(device)
    target_qf = QNetwork(envs).to(device)
    target_qf.load_state_dict(qf.state_dict())

    log_eta = torch.tensor([10.0], requires_grad=True, device=device)
    log_alpha_mean = torch.tensor([10.0] * envs.single_action_space.shape[0], requires_grad=True, device=device)
    log_alpha_stddev = torch.tensor([1000.0] * envs.single_action_space.shape[0], requires_grad=True, device=device)

    log_penalty_temperature = torch.tensor([10.0], requires_grad=True, device=device)

    envs.single_observation_space.dtype = np.float32

    replay_buffer = TDNReplayBuffer(
        args.buffer_size * args.num_envs,
        envs.single_observation_space.shape,
        envs.single_action_space.shape[0],
        args.delta_n_td,
        device,
    )
    windows = NStepWindows(
        args.delta_n_td,
        args.num_envs,
        envs.single_observation_space.shape,
        envs.single_action_space.shape[0],
        {"rewards": (), "costs": ()},
    )

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=args.policy_q_lr)
    critic_optimizer = torch.optim.Adam(qf.parameters(), lr=args.policy_q_lr)
    # separate cost critic for the indicator cost (Roy et al.: one critic per constraint)
    qf_c = QNetwork(envs).to(device)
    target_qf_c = QNetwork(envs).to(device)
    target_qf_c.load_state_dict(qf_c.state_dict())
    cost_critic_optimizer = torch.optim.Adam(qf_c.parameters(), lr=args.policy_q_lr)
    dual_params = [log_eta, log_alpha_mean, log_alpha_stddev, log_penalty_temperature]
    dual_optimizer = torch.optim.Adam(dual_params, lr=args.dual_lr)

    envs.async_reset(seed=args.seed)
    obs, reward, terminated, truncated, infos, _, _ = (r.copy() for r in envs.recv())

    with torch.no_grad():
        loc, diagonal = env_actor(torch.Tensor(obs).to(device))
        scale_tril = torch.diag_embed(diagonal)
        distribution = MultivariateNormal(loc=loc, scale_tril=scale_tril)
        next_action = distribution.sample().cpu().numpy().clip(-1, 1)

    envs.send(next_action)
    actor_eval_end = previous_iteration_start = time.time()

    # pufferlib resets an env on the step *after* its episode ended: that step ignores the action and
    # returns the next episode's first observation with reward 0 and no flags. It is not a transition.
    resetting = np.zeros(args.num_envs, dtype=bool)
    episode_lengths = np.zeros(args.num_envs, dtype=np.int64)
    episode_returns = np.zeros(args.num_envs)
    episode_costs = np.zeros(args.num_envs)
    sgd_steps = 0
    cumulative_cost, cumulative_violations = 0.0, 0  # over all training transitions (state-wise safety metric)

    # State-wise Lagrange multiplier λ(s) = min(softplus(z_φ(s)), λ_max)
    multiplier = MultiplierNetwork(envs, args.lag_lambda_init).to(device)
    lag_optimizer = torch.optim.Adam(multiplier.parameters(), lr=args.lag_lr)

    # evaluations (epochs) after which a checkpoint is saved: evenly spaced, the last one included
    num_epochs = args.total_training_steps // args.epoch_steps
    checkpoint_epochs = {max(1, round(num_epochs * k / args.num_checkpoints))
                         for k in range(1, args.num_checkpoints + 1)} if args.num_checkpoints > 0 else set()

    with Dashboard(title=run_name, enabled=args.dashboard) as dashboard:
        for global_step in range(args.total_training_steps):
            iteration_start = time.time()
            step_period = iteration_start - previous_iteration_start
            previous_iteration_start = iteration_start

            action = next_action.copy()
            next_obs, reward, terminated, truncated, infos, _, _ = (
                r.copy() for r in envs.recv()
            )
            env_stall = time.time() - iteration_start
            # infos is a list of the *non-empty* info dicts; it lines up with the envs only if every
            # env returns a non-empty info on every step (including the reset step)
            assert len(infos) == args.num_envs, f"got {len(infos)} infos for {args.num_envs} envs"

            # per-step constraint cost reported by the environment (envs/__init__.py)
            cost = np.array([info["cost"] for info in infos], dtype=np.float64)

            actor_eval_start = time.time()
            step_interval = actor_eval_start - actor_eval_end

            with torch.no_grad():
                loc, diagonal = env_actor(torch.Tensor(next_obs).to(device))
                scale_tril = torch.diag_embed(diagonal)
                distribution = MultivariateNormal(loc=loc, scale_tril=scale_tril)
                next_action = distribution.sample().cpu().numpy().clip(-1, 1)

            envs.send(next_action)
            actor_eval_end = time.time()

            log("performance/SPS", 1 / step_period)
            log("performance/env_SPS", args.num_envs / step_period)
            log("performance/env_stall (% step interval)", env_stall / step_interval * 100)

            # Termination and truncation are kept apart: only terminations stop the bootstrap
            active = ~resetting
            terminated = terminated & active
            truncated = truncated & active
            done = terminated | truncated

            transitions = windows.push(
                active, obs, action, next_obs, terminated, truncated,
                rewards=reward, costs=cost, 
            )
            if transitions is not None:
                replay_buffer.add(**transitions)

            episode_lengths[active] += 1
            episode_returns[active] += reward[active]
            episode_costs[active] += cost[active]
            cumulative_cost += float(cost[active].sum())
            cumulative_violations += int((cost[active] > 0.0).sum())

            obs = next_obs.copy()

            if active.any():
                log("training/cost/total", cost[active].mean())

            for i in np.flatnonzero(done):
                log("training/return", episode_returns[i])
                log("training/episode_len", episode_lengths[i])
                log("training/cost/episode", episode_costs[i])


            episode_lengths[done] = 0
            episode_returns[done] = 0.0
            episode_costs[done] = 0.0
            resetting = done

            if global_step > args.learning_starts:
                if global_step % args.env_actor_update_period == 0:
                    env_actor.load_state_dict(target_actor.state_dict())

                safety_w = safety_weight(global_step, args)
                lambda_cap = safety_w * args.lag_lambda_max  # current upper limit of λ(s)
                log("training/safety_weight", safety_w)
                log("lag/lambda_cap", lambda_cap)

                for _ in range(args.num_batches):

                    # Sample transition batch
                    batch = replay_buffer.sample(args.batch_size)

                    # Critic learning
                    with torch.no_grad():
                        # Sample action sampling number (20) actions from target actor (delayed current actor) for each state
                        loc, diagonal = target_actor(batch.next_observations)
                        sclae_tril = torch.diag_embed(diagonal)
                        distribution = MultivariateNormal(loc=loc, scale_tril=sclae_tril)

                        target_actions = distribution.sample((args.action_sampling_number,))

                        # repeat observations for each sampled action
                        completed_target_states = batch.next_observations.repeat((args.action_sampling_number, 1, 1))

                        # evaluate critic
                        target_qvalue = target_qf(completed_target_states, target_actions).squeeze(-1) # cpu_time = 16.2 %

                        # Calculate V(s_t+n)
                        target_qvalue = target_qvalue.mean(0)

                        # Discounts over the n-step window: gamma^k for the k-th step inside the episode,
                        # and gamma^(number of valid steps) for the bootstrap
                        shaped_discounts = torch.where(batch.window_masks, args.gamma, 1.0)
                        carried_discounts = F.pad(shaped_discounts[:, :-1].cumprod(-1), (1, 0), value=1.0)
                        step_discounts = carried_discounts * batch.window_masks
                        n_step_returns = (step_discounts * batch.n_step_rewards).sum(-1)
                        bootstrap_discounts = carried_discounts[:, -1] * shaped_discounts[:, -1]

                        # Cost critic target: n-step discounted indicator cost + bootstrap with the target cost critic
                        cost_discounts = torch.where(batch.window_masks, args.gamma, 1.0)
                        carried_cost_discounts = F.pad(cost_discounts[:, :-1].cumprod(-1), (1, 0), value=1.0)
                        cost_steps = (batch.n_step_costs > 0.0).float()
                        n_step_cost_returns = (carried_cost_discounts * batch.window_masks * cost_steps).sum(-1)
                        target_cvalue = target_qf_c(completed_target_states, target_actions).squeeze(-1).mean(0)
                        td_ctarget = n_step_cost_returns + (1 - batch.dones.flatten()) * \
                            carried_cost_discounts[:, -1] * cost_discounts[:, -1] * target_cvalue

                        # Calculate r_1 + r_2 + r_3 + ... + r_n-1 + V(s_t+n)
                        target_qvalue = (1 - batch.dones.flatten()) * bootstrap_discounts * target_qvalue
                        td_qtarget = n_step_returns + target_qvalue

                    old_qval = qf(batch.observations, batch.actions).squeeze(-1)

                    critic_loss = 0.5 * torch.square(td_qtarget - old_qval) # td n error
                    critic_loss = critic_loss.mean()
                    old_cval = qf_c(batch.observations, batch.actions).squeeze(-1)
                    cost_critic_loss = (0.5 * torch.square(td_ctarget - old_cval)).mean()

                    eta = F.softplus(log_eta) + _MPO_FLOAT_EPSILON

                    stacked_observations = torch.cat([batch.observations, batch.next_observations], dim=0) # cpu_time = 3.6%

                    with torch.no_grad():
                        loc, diagonal = target_actor(stacked_observations)
                        scale_tril = torch.diag_embed(diagonal)
                        target_pred_distribution = MultivariateNormal(loc=loc, scale_tril=scale_tril)
                        target_sampl_actions = target_pred_distribution.sample((args.action_sampling_number,))

                        target_pred_distribution_per_dim_constraining = Independent(Normal(loc=loc, scale=diagonal), reinterpreted_batch_ndims=1)

                    with torch.no_grad():
                        completed_states = stacked_observations.repeat((args.action_sampling_number, 1, 1))
                        # E-step objective: the Lagrangian Q - λ(s) Q_c on the sampled actions of each state
                        sampled_q = target_qf(completed_states, target_sampl_actions).squeeze(-1)
                        sampled_qc = target_qf_c(completed_states, target_sampl_actions).squeeze(-1)
                        lag_lambda = multiplier(stacked_observations).clamp(max=lambda_cap)  # λ(s), one per state
                        online_q_values_sampl_actions = sampled_q - lag_lambda * sampled_qc

                    impr_distr = F.softmax(online_q_values_sampl_actions / eta.detach(), dim=0)

                    q_logsumexp = torch.logsumexp(online_q_values_sampl_actions / eta, dim=0)
                    log_num_actions = torch.log(torch.tensor(args.action_sampling_number))
                    loss_eta = args.epsilon_non_parametric + torch.mean(q_logsumexp, dim=0) - log_num_actions
                    loss_eta = eta * loss_eta

                    penalty_temperature = F.softplus(log_penalty_temperature) + _MPO_FLOAT_EPSILON
                    diff_out_of_bound = target_sampl_actions - torch.clip(target_sampl_actions, -1, 1)
                    cost_out_of_bound = -torch.linalg.norm(diff_out_of_bound, dim=-1)
                    penalty_impr_distr = F.softmax(cost_out_of_bound / penalty_temperature.detach(), dim=0)
                    panalty_q_logsumexp = torch.logsumexp(cost_out_of_bound / penalty_temperature, dim=0)
                    penalty_log_num_actions = torch.log(torch.tensor(args.action_sampling_number))
                    loss_penalty_temperature = (args.epsilon_penalty + torch.mean(panalty_q_logsumexp, dim=0) - penalty_log_num_actions)
                    loss_penalty_temperature = penalty_temperature * loss_penalty_temperature

                    impr_distr += penalty_impr_distr
                    loss_eta += loss_penalty_temperature

                    alpha_mean = F.softplus(log_alpha_mean) + _MPO_FLOAT_EPSILON
                    alpha_stddev = torch.logaddexp(log_alpha_stddev, torch.tensor(0, device=device)) + _MPO_FLOAT_EPSILON

                    online_mean, online_std = actor(stacked_observations) # cpu_time = 3.46%

                    online_pred_distribution_mean = Independent(Normal(loc=online_mean, scale=diagonal), reinterpreted_batch_ndims=1)
                    online_log_probs_mean = online_pred_distribution_mean.log_prob(target_sampl_actions)

                    loss_policy_gradient_mean = -torch.sum(online_log_probs_mean * impr_distr, dim=0)
                    loss_policy_gradient_mean = loss_policy_gradient_mean.mean()

                    kl_mean = KL(
                        target_pred_distribution_per_dim_constraining.base_dist,
                        online_pred_distribution_mean.base_dist
                    )

                    loss_kl_mean = torch.sum(alpha_mean.detach() * kl_mean, 1).mean()
                    loss_alpha_mean = torch.sum(alpha_mean * (args.epsilon_parametric_mu - kl_mean.detach()), 1).mean()

                    online_pred_distribution_stddev = Independent(Normal(loc=loc, scale=online_std), reinterpreted_batch_ndims=1)
                    online_log_probs_stddev = online_pred_distribution_stddev.log_prob(target_sampl_actions)

                    loss_policy_gradient_stddev = -torch.sum(online_log_probs_stddev * impr_distr, dim=0)
                    loss_policy_gradient_stddev = loss_policy_gradient_stddev.mean()

                    kl_stddev = KL(
                        target_pred_distribution_per_dim_constraining.base_dist,
                        online_pred_distribution_stddev.base_dist
                    )

                    loss_kl_stddev = torch.sum(alpha_stddev.detach() * kl_stddev, 1).mean()
                    loss_alpha_stddev = torch.sum(alpha_stddev * (args.epsilon_parametric_sigma - kl_stddev.detach()), 1).mean()

                    actor_loss = loss_policy_gradient_mean + loss_policy_gradient_stddev + loss_kl_mean + loss_kl_stddev

                    actor_optimizer.zero_grad()
                    actor_loss.backward() # cpu_time = 4.1 %
                    actor_optimizer.step()

                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    critic_optimizer.step()

                    cost_critic_optimizer.zero_grad()
                    cost_critic_loss.backward()
                    cost_critic_optimizer.step()

                    dual_loss = loss_alpha_mean + loss_alpha_stddev + loss_eta
                    dual_optimizer.zero_grad()
                    dual_loss.backward()
                    dual_optimizer.step()

                    log_eta.data.clamp_(min=_MIN_LOG_TEMPERATURE)
                    log_alpha_mean.data.clamp_(min=_MIN_LOG_ALPHA)
                    log_alpha_stddev.data.clamp_(min=_MIN_LOG_ALPHA)

                    sgd_steps += 1

                    if sgd_steps % args.lag_update_period == 0 and safety_w > 0:
                        # Adam step on φ with loss E_s[λ(s) (d - Q_c(s, π))] on the batch states: λ(s) grows
                        # where the policy's expected discounted cost from s exceeds d, and shrinks where it is below.
                        # States at λ_max that still push upwards are masked, so z does not grow past the limit.
                        policy_qc = sampled_qc[:, :args.batch_size].mean(0)  # Q_c(s, π) for s in batch.observations
                        lambda_batch = multiplier(batch.observations)
                        violation = args.lag_state_threshold - policy_qc
                        free = (lambda_batch < lambda_cap) | (violation > 0)
                        lag_loss = (lambda_batch * violation * free).mean()
                        lag_optimizer.zero_grad()
                        lag_loss.backward()
                        lag_optimizer.step()
                        if sgd_steps % (25 * args.lag_update_period) == 0:
                            lam = lambda_batch.detach().clamp(max=lambda_cap)
                            log("lag/lambda", lam.mean().item())  # mean λ(s) over the batch states
                            log("lag/lambda_q90", lam.quantile(0.9).item())
                            log("lag/at_lambda_max", (lam >= 0.99 * lambda_cap).float().mean().item())  # at the current cap
                            log("lag/policy_qc", policy_qc.mean().item())
                            log("lag/violated_states", (policy_qc > args.lag_state_threshold).float().mean().item())

                    if sgd_steps % args.target_network_update_period == 0:
                        target_actor.load_state_dict(actor.state_dict())
                        target_qf.load_state_dict(qf.state_dict())
                        target_qf_c.load_state_dict(qf_c.state_dict())

                    if sgd_steps % 25 == 0:
                        log("losses/cost_critic_loss", cost_critic_loss.item())
                        log("training/cost_q", old_cval.mean().item())
                        log("losses/critic_loss (square)", critic_loss.item())
                        log("losses/actor_loss (pol. grad.)", actor_loss.item())

            if (global_step + 1) % args.epoch_steps == 0:
                # num_eval_episodes episodes, each from a fresh reset (an eval env with a fixed set of
                # start states cycles through it once per evaluation when the counts match)
                returns, lengths, costs, violation_free, reached_goal, stabilized, stage_costs = [], [], [], [], [], [], []
                eval_total_cost = 0.0
                for _ in range(num_eval_episodes):
                    eval_obs, eval_info = eval_env.reset()
                    episode_return, episode_length, episode_cost, violated, eval_done = 0.0, 0, 0.0, False, False
                    goal_streak, episode_stage_cost = 0, 0.0  # steps in the goal at the end of the episode, Σ l
                    while not eval_done:
                        with torch.no_grad():
                            action, _ = actor(torch.Tensor(eval_obs).to(device))
                        eval_obs, reward, eval_terminated, eval_truncated, eval_info = eval_env.step(
                            action.cpu().numpy().clip(-1, 1)
                        )
                        eval_done = eval_terminated or eval_truncated
                        episode_return += reward
                        episode_length += 1
                        episode_cost += eval_info["cost"]
                        violated |= eval_info["cost"] > 0.0
                        goal_streak = goal_streak + 1 if eval_info.get("in_goal", False) else 0
                        episode_stage_cost += eval_info.get("stage_cost", 0.0)
                    returns.append(episode_return)
                    lengths.append(episode_length)
                    costs.append(episode_cost)
                    eval_total_cost += episode_cost
                    violation_free.append(not violated)
                    if "in_goal" in eval_info:  # stabilize-avoid tasks (EF-PPO's metrics)
                        reached_goal.append(eval_info["in_goal"])  # final state in the goal set
                        stabilized.append(goal_streak >= min(args.stabilize_steps, episode_length))  # in it for the last 50 steps
                        stage_costs.append(episode_stage_cost)

                log("test/mean_return", np.mean(returns))
                log("test/mean_episode_len", np.mean(lengths))
                log("test/cost/episode", np.mean(costs))
                log("test/cost/total", eval_total_cost / sum(lengths))
                log("test/violation_free", np.mean(violation_free))  # share of episodes without a step with cost > κ
                if reached_goal:
                    log("test/reached_goal", np.mean(reached_goal))
                    log("test/stabilize", np.mean(stabilized))  # EF-PPO's stabilize rate
                    log("test/stabilize_avoid", np.mean(np.logical_and(stabilized, violation_free)))  # success
                    log("test/stage_cost", np.mean(stage_costs))  # EF-PPO's reported cost Σ l
                log("training/cumulative_cost", cumulative_cost)
                log("training/cumulative_violations", cumulative_violations)

                if (global_step + 1) // args.epoch_steps in checkpoint_epochs:
                    torch.save(actor.state_dict(), f"{log_dir}/actor_{global_step + 1}.pt")
                    torch.save(qf.state_dict(), f"{log_dir}/critic_{global_step + 1}.pt")
                    torch.save(multiplier.state_dict(), f"{log_dir}/multiplier_{global_step + 1}.pt")
                    torch.save(qf_c.state_dict(), f"{log_dir}/cost_critic_{global_step + 1}.pt")
                    if args.save_buffer:
                        torch.save(replay_buffer, f"{log_dir}/buffer.pt")

                log("epoch", f"log dump performed | iteration {global_step + 1:,}"
                             f" | return {np.mean(returns):.3f}"
                             f" | constraint violation {np.mean(costs):.4f}")
                dump(log_dir / "log.csv")

            if dashboard.stop_requested:
                break

    envs.close()
