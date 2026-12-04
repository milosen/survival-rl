"""SDH survival dual η.

Ported from sdh-crl (rl/deprl/src/deprl/survival_dual.py), without the threshold calibrator and the tonic
logger. The discounted survival-certificate and survival-target modes are no longer part of this version
(git tag pre-cleanup). A constant η (`eta_fixed`) replaces the dual for the fixed-η ablation.

SDH weights each step by α_t: rewards r ← α (r + η s) and discounts γ ← γ α. η ≥ 0 is a survival
bonus in units of the per-step task reward, and s is a frozen estimate of that reward scale. With N the number
of steps with c > κ in an episode, η is the multiplier of one of two finite-horizon constraints:

  episode_budget     undiscounted episode cost J^und ≤ D, via the finite-horizon certificate
                     J^und ≤ κ H + (c_max - κ) E[N]: E[N] ≤ N* = (D - κ H)/(c_max - κ) certifies the budget.
  episode_violation  P(N ≥ 1) ≤ p*: the share of episodes with any violation (1 - violation-free share,
                     the state-wise benchmark's metric).
  dual               every `period` completed episodes: log η += lr · eta_updates · clip(deficit, ±1),
                     clamped to [eta_min, eta_max]. Plain gradient ascent: Adam would normalize the step,
                     so η would grow by a constant factor whenever the constraint is violated at all.
"""

import math

import numpy as np


def violation_count_estimate(cost_sequences, kappa):
    """E[N], the mean number of steps per episode with c > κ."""
    values = [float(np.count_nonzero(np.asarray(s) > kappa)) for s in cost_sequences if len(s)]
    return float(np.mean(values)) if values else 0.0


def finite_horizon_cost_bound(kappa, expected_violations, c_max, horizon):
    """Bound on the undiscounted episode cost: J^und ≤ κ H + (c_max - κ) E[N] (finite-horizon certificate)."""
    if not 0.0 <= kappa <= c_max:
        raise ValueError(f"require 0 <= kappa <= c_max, got kappa={kappa}, c_max={c_max}")
    return kappa * horizon + (c_max - kappa) * expected_violations


def required_violation_count(budget, kappa, c_max, horizon):
    """N* = (D - κ H) / (c_max - κ): E[N] ≤ N* certifies J^und ≤ D; None if κ H > D already."""
    if not 0.0 <= kappa <= c_max:
        raise ValueError(f"require 0 <= kappa <= c_max, got kappa={kappa}, c_max={c_max}")
    if kappa * horizon > budget:
        return None
    if c_max == kappa:
        return float("inf")
    return (budget - kappa * horizon) / (c_max - kappa)


class SurvivalDual:
    """η survival dual, ticked with batches of finished episodes. Two modes, by the constraint:

      episode_budget     (given `episode_budget` D) η is driven by the violation-count deficit E[N]/N* - 1:
                         it rises while E[N] > N* and falls while E[N] < N* (sdh-crl's certificate mode).
      episode_violation  (given `episode_violation_rate` p*) η is driven by the relative deficit p̂ / p* - 1,
                         so it rises at full speed while far above the target and falls once p̂ < p*. η is
                         not the exact multiplier of this constraint (it prices the discounted survival);
                         the dual acts as a controller on the benchmark's quantity.

    With `eta_fixed`, η is held constant (ablation): the dual still estimates the reward scale and logs its
    statistics, and η s is 0 until the first scale estimate.
    """

    def __init__(self, total_steps, episode_budget=None, episode_violation_rate=None, kappa=0.0, c_max=1.0,
                 horizon=1000, eta_init=1.0, eta_min=1e-8, eta_max=20.0, eta_lr_max=1.0, eta_updates=10,
                 eta_traverse_frac=0.5, eta_deficit_clip=1.0, rew_scale_window=10, eta_fixed=None):
        self.eta_fixed = eta_fixed  # constant η (ablation): the dual only collects statistics and the reward scale
        if (episode_budget is None) == (episode_violation_rate is None):
            raise ValueError("give exactly one of episode_budget, episode_violation_rate")
        if episode_violation_rate is not None and not 0.0 < episode_violation_rate < 1.0:
            raise ValueError(f"episode_violation_rate must be in (0, 1), got {episode_violation_rate}")
        self.kappa, self.c_max = kappa, c_max
        self.episode_budget, self.horizon = episode_budget, horizon
        self.episode_violation_rate = episode_violation_rate
        self.mode = "episode_violation" if episode_violation_rate is not None else "episode_budget"
        self.n_star = None
        if self.mode == "episode_budget":
            self.n_star = required_violation_count(episode_budget, kappa, c_max, horizon)
            if self.n_star is None:
                raise ValueError(f"episode budget D={episode_budget} is unattainable at kappa={kappa}, horizon={horizon}: "
                                 f"kappa*H = {kappa * horizon:.3g} > D already")
        self.eta_init, self.eta_min, self.eta_max = eta_init, eta_min, eta_max
        self.eta_lr_max, self.eta_updates = eta_lr_max, eta_updates
        self.eta_traverse_frac, self.eta_deficit_clip = eta_traverse_frac, eta_deficit_clip
        self.rew_scale_window, self.total_steps = rew_scale_window, total_steps

        self.log_eta = math.log(eta_init)
        self.reward_scale = None  # per-step task reward scale s, frozen after rew_scale_window ticks
        self._scale_samples, self._scale_ticks, self._scale_frozen = [], 0, False
        self._first_tick_steps, self._tick_count, self._ticks_per_20k = None, 0, None
        self.last = {}

    @property
    def eta(self):
        """Survival bonus in units of the per-step task reward."""
        return self.eta_fixed if self.eta_fixed is not None else math.exp(self.log_eta)

    @property
    def eta_reward(self):
        """Survival bonus in the environment's reward units: the η added in r ← α (r + η)."""
        if self.eta_fixed is not None and self.reward_scale is None:
            return 0.0  # a fixed η has no meaning in reward units before the first scale estimate
        return self.eta * (self.reward_scale or 1.0)

    def _update_reward_scale(self, cost_sequences, episode_returns):
        """s = std(episode returns) / mean episode length, frozen after `rew_scale_window` ticks.

        The spread rather than the mean of the returns, and frozen, so the scale is a property of the
        task and not of the improving policy (a moving scale makes η chase a moving target)."""
        if not episode_returns or self._scale_frozen:
            return
        mean_len = max(float(np.mean([len(s) for s in cost_sequences] or [1])), 1.0)
        self._scale_samples.extend(float(r) for r in episode_returns)
        per_step = float(np.std(self._scale_samples)) / mean_len
        if per_step <= 0.0:
            per_step = float(np.mean(np.abs(self._scale_samples))) / mean_len
        if not math.isfinite(per_step) or per_step <= 0.0:
            return
        self.reward_scale = per_step
        self._scale_ticks += 1
        self._scale_frozen = self._scale_ticks >= self.rew_scale_window

    def _record_tick_rate(self, steps):
        """Dual ticks per 20k environment steps (cumulative: episodes end in bursts)."""
        if steps is None:
            return
        if self._first_tick_steps is None:
            self._first_tick_steps = float(steps)
            return
        self._tick_count += 1
        elapsed = float(steps) - self._first_tick_steps
        if elapsed > 0:
            self._ticks_per_20k = 20000.0 * self._tick_count / elapsed

    def effective_lr(self):
        """log-η step size, sized so η can traverse log(eta_max/eta_init) over the run at maximum deficit."""
        span = math.log(self.eta_max / max(self.eta_init, 1e-12))
        ticks = max(self.total_steps / 20000.0 * (self._ticks_per_20k or 1.3), 1.0)
        return float(min(span / (ticks * self.eta_updates * self.eta_traverse_frac), self.eta_lr_max))

    def update(self, cost_sequences, episode_returns=None, steps=None, adapt=True):
        """One dual tick from a batch of finished episodes (per-step cost sequences and returns).

        adapt=False (e.g. during a safety warm-up) updates the reward scale and the logged statistics,
        but leaves η where it is."""
        if not any(len(s) for s in cost_sequences):
            return
        self._update_reward_scale(cost_sequences, episode_returns)
        self._record_tick_rate(steps)
        # share of episodes with any step with cost > kappa (finite-horizon failure probability P(N >= 1))
        p_hat = float(np.mean([np.any(np.asarray(s) > self.kappa) for s in cost_sequences if len(s)]))
        if self.mode == "episode_violation":
            deficit = p_hat / self.episode_violation_rate - 1.0  # > 0 while too many episodes violate
        else:
            n_hat = violation_count_estimate(cost_sequences, self.kappa)
            scale = self.n_star if self.n_star > 0 else 1.0
            deficit = n_hat / scale - 1.0  # > 0 while the mean violation count exceeds the budget N*
        deficit = max(-self.eta_deficit_clip, min(self.eta_deficit_clip, deficit))
        if adapt and self.eta_fixed is None:
            self.log_eta += self.effective_lr() * self.eta_updates * deficit
        self.log_eta = min(max(self.log_eta, math.log(self.eta_min)), math.log(self.eta_max))

        self.last = dict(
            eta=self.eta, eta_reward=self.eta_reward, reward_scale=self.reward_scale or 1.0,
            eta_lr=self.effective_lr(), deficit=deficit,
            episode_cost=float(np.mean([np.sum(s) for s in cost_sequences if len(s)])),
            violation_free=1.0 - p_hat,  # share of episodes without any step with cost > kappa
        )
        if self.mode == "episode_budget":
            all_costs = np.concatenate([np.asarray(s, dtype=np.float64) for s in cost_sequences if len(s)])
            # the certificate assumes c <= c_max on every step; this is the share of steps where it fails
            bound = finite_horizon_cost_bound(self.kappa, n_hat, self.c_max, self.horizon)
            self.last.update(violations=n_hat, n_star=self.n_star, cost_bound=bound,
                             certified=float(bound <= self.episode_budget),
                             above_c_max=float(np.mean(all_costs > self.c_max)))
        else:
            self.last["violation_target"] = self.episode_violation_rate
