# SDH-MPO (`sdh/vt_mpo.py`)

`sdh/vt_mpo.py` is the MPO of [MPO.md](MPO.md) with survival-discounted rewards (SDH), the survival dual and the finite-horizon cost certificate from sdh-crl. Everything not listed here is identical to `mpo.py`, except that the environments are stepped serially in the training process (one core per run).

The defaults are the configuration of the final 5M studies (`cluster/studies/*_5m.yaml`). The earlier design studies also used options that have since been removed: the discounted survival certificate, the survival-target mode, the η floor, and the λ ramp outside the safety schedule. The fixed-η ablation (`--sdh-eta-fixed`) is still available. Run those with the code at git tag `pre-cleanup`.

```bash
# budget-25 configuration (episode budget, soft α)
uv run --extra mpo --extra safety python sdh/vt_mpo.py --env-id safety_gymnasium/SafetyPointGoal1-v0 --no-cuda
# state-wise configuration (episode violation, hard termination)
uv run --extra mpo --extra safety python sdh/vt_mpo.py --env-id safety_gymnasium/SafetyPointGoal1-v0 --no-cuda \
    --sdh-episode-violation-rate 0.1 --sdh-hard-termination --sdh-lambda 5
```

## Per-step cost

The per-step cost c_t is whatever the environment reports in `info["cost"]` (see `envs/__init__.py`); c_t = 0 means the constraints hold. The cost enters training only through SDH.

| Environment | c_t |
|---|---|
| `safety_gymnasium/*` | Safety-Gymnasium's own per-step cost (0/1 indicator for most tasks) |
| `StabilizeAvoid-*` | constraint violation depth max(max_i h_i, 0) (unbounded) |

## Survival-discounted critic target

Each step is weighted by the continuation α_t = exp(−λ c_t), or α_t = 𝟙{c_t ≤ κ} with hard termination. λ = w · `sdh_lambda` follows the safety schedule w (below). In the critic target, rewards become α_t (r_t + η) and discounts become γ α_t:

$$
y = \sum_{k=0}^{n-1} m_k \Big(\prod_{j<k}\gamma\alpha_{t+j}\Big)\alpha_{t+k}\big(r_{t+k} + \eta\big)
+ (1-d)\Big(\prod_{k<K}\gamma\alpha_{t+k}\Big)\,\frac1M\sum_{i=1}^M Q_{\bar\phi}(s_{t+K}, a'_i)
$$

The masks $m_k$, the valid-step count $K$, the bootstrap observation $s_{t+K}$ and $d$ are as in [MPO.md](MPO.md). The replay buffer stores raw per-step rewards and costs. λ and η are applied when a batch is sampled, so old data is always evaluated under their current values.

**`--sdh-hard-termination`.** Once the safety schedule is at full strength (w = 1), α = 𝟙{c ≤ κ}. A violating step then gets α = 0, which zeroes its reward, all later rewards and the bootstrap: a hard termination in the critic target. The environment episode itself continues. During the ramp α = exp(−w λ c) as usual.

## Survival dual η (`sdh/survival_dual.py`)

η is the survival bonus, the Lagrange multiplier of the safety constraint. It is updated every `sdh_dual_period` (30) finished episodes from their per-step cost sequences, by plain gradient ascent on log η with a clipped deficit. Let $N = \#\{t < H : c_t > \kappa\}$ be the number of violating steps in an episode. There are two modes:

| Mode | Selected by | Constraint | Deficit | Used for |
|---|---|---|---|---|
| episode budget (default) | `sdh_episode_budget` D = 25 | undiscounted episode cost ≤ D | $\mathbb E[N]/N^* - 1$ | budget-25 benchmark |
| episode violation | `sdh_episode_violation_rate` p* | $P(N \ge 1) \le p^*$ | $\hat p/p^* - 1$ | state-wise benchmark, stabilize-avoid |

**Episode budget (finite-horizon certificate).** If every step has $c \le c_{\max}$, then the undiscounted episode cost is bounded by
$$J^{\text{und}} \le \kappa H + (c_{\max}-\kappa)\,\mathbb E[N],$$
so $\mathbb E[N] \le N^* = (D-\kappa H)/(c_{\max}-\kappa)$ certifies $J^{\text{und}} \le D$. With Safety-Gymnasium's 0/1 costs and κ = 0, c_max = 1, N is the episode cost and N* = D = 25, so the bound is an equality. η rises while the measured mean violation count exceeds N* and falls while it is below, so it settles where the budget is met. The horizon H (`sdh_horizon`) only enters for κ > 0. This is sdh-crl's certificate mode (`SurvivalDualMixin._certificate_update`).

**Episode violation (finite-horizon survival).** The state-wise benchmark asks for no violation over the whole episode and is measured by the share of violation-free episodes. This mode constrains that quantity, the finite-horizon failure probability
$$P(N \ge 1) \le p^*, \qquad \hat p = \text{share of the tick's episodes with any step } c > \kappa,$$
i.e. a violation-free share ≥ 1 − p*. The deficit is relative, $\hat p/p^* - 1$, the counterpart of the episode budget's $\mathbb E[N]/N^* - 1$. It saturates while far above the target, so η rises at full speed, and it is negative once $\hat p < p^*$, so η can fall again. Since $P(N\ge1) \le \mathbb E[N]$, the episode-budget mode with D = p* is a conservative version of the same constraint; this mode targets the probability directly.

- **Why not discounted survival.** The earlier modes (tag `pre-cleanup`) drove the discounted survival $\hat\rho = \mathbb E[1-\gamma^\tau]$ (τ the first violating step) to a target. That does not control the benchmark metric: with γ = 0.99 and H = 1000, $\gamma^{300} \approx 0.05$, so a policy that violates once at step 300 or later in every episode has $\hat\rho \ge 0.95$ but no violation-free episode. In practice (`statewise_threshold_d`, PointGoal1), $\hat\rho \approx 0.90$ at 0.3 violation-free, so a target $\rho^* \in \{0.9, 0.97, 0.99\}$ left a deficit of at most ~0.09 and η stayed near its initial value.
- **Not an exact multiplier.** With hard termination the bonus η·s is paid on every surviving step of a discounted MDP, so η is the exact Lagrange multiplier only of the discounted survival. Here the dual acts as a controller on the finite-horizon quantity, which moves monotonically with η. This is the same compromise as for the reward, which the critic also optimizes discounted while the benchmark reports it undiscounted.

**Update (both modes).** Plain gradient ascent on log η, $\log\eta \mathrel{+}= \mathrm{lr}\cdot 10\cdot\mathrm{clip}(\text{deficit}, \pm 1)$, clamped to [1e-8, `sdh_eta_max`].
- **Why not Adam:** Adam would normalize the step, so η would grow by a constant factor whenever the constraint is violated at all.
- **Step size:** the lr is sized so that η can traverse log(η_max/η_init) once over `sdh_eta_traverse_frac` of the run at maximum deficit. It uses the measured ticks per 20k environment steps and is capped at `sdh_eta_lr_max`.
- **Units:** η is expressed in units of the per-step task reward. The bonus added to the reward is η·s, where s = std(episode returns)/mean episode length, frozen after 10 ticks.

This is the survival dual of sdh-crl's `SurvivalDualMixin`, without its threshold calibrator. Tests against the original code (same random inputs) reproduced η, η·s and the step size exactly in the episode-budget mode.

**Dual settings (the defaults).** Tuned in a closed-loop simulation: the real `SurvivalDual` against a simulated policy whose violating share falls with η (fitted to the PointGoal1 runs: ≈0.7 at η ≈ 0, ≈0.26 at η = 1, ≈0.07 at η = 20), with a 100–300k-transition response lag and 30-episode sampling noise per tick.

- **`sdh_eta_init` 1.0** (1e-4 in the earlier studies). From 1e-4, η climbs ~12 nats at full speed while the policy has not yet responded, and overshoots to `sdh_eta_max` (2–11× the needed η at 200k lag, above twice it for ~30% of the run). Starting at 1 shortens the climb and, since the step covers log(η_max/η_init), also halves the step size.
- **`sdh_eta_traverse_frac` 0.5** (0.3 in the earlier studies). With η_init = 1: peak 1.1–2× the needed η and log-η spread ≈ 0.1 at 200k lag. 1.0 was too slow to reach the target within the run.
- Not adopted: a PI term on log η (more oscillation, no less overshoot) and longer dual periods (no effect).
- **Choosing p\*.** On the fitted PointGoal1 response, p* = 0.05 needs η ≈ 40 > η_max, so η would sit at the cap; the studies use p* ∈ {0.1, 0.3}. Loose targets whose η is below η_init (p* = 0.3 → η ≈ 0.65) end safer than asked when the policy responds slowly.
- **Negative rewards:** the stabilize-avoid rewards (−l) are negative. With a hard termination, ending the episode early by violating therefore avoids future negative rewards, which makes violating attractive. The survival bonus η is what counters this. The constraint only takes hold once η·s exceeds the per-step reward magnitude.

## Safety schedule (warm-up, ramp, full strength)

The schedule, shared with both Lagrangian baselines, lets the agent learn the task before the safety mechanism takes over. The weight w(t) is 0 during the first `safety_warmup_frac` (0.25) of training, rises linearly from 0 to 1 over the next `safety_ramp_frac` (0.4), and stays at 1 afterwards. With both fractions 0, the safety mechanism is at full strength from the start.

| Phase | α | η |
|---|---|---|
| Warm-up (w = 0) | 1 (λ = 0) | 0 in the critic target; the dual only updates the reward scale and its statistics |
| Ramp | exp(−w λ c), λ = `sdh_lambda` | dual active |
| Full strength (w = 1) | 𝟙{c ≤ κ} with `--sdh-hard-termination`, else exp(−λ c) | dual active |

Every training step logs the values the critic target uses: `training/safety_weight` (w), `training/sdh_lambda` (λ), `training/sdh_alpha_violation` (α on a cost-1 step: exp(−λ), 0 once hard), `training/sdh_eta` (η, 0 during the warm-up) and `training/sdh_hard`. `sdh/eta` is logged only at dual updates.

## Arguments (in addition to [MPO.md](MPO.md))

| Argument | Default | Description |
|---|---|---|
| `sdh_lambda` | 0.2 | λ of the continuation α = exp(−λc) at full strength (w λ during the ramp); the state-wise studies use 5 |
| `sdh_hard_termination` | False | at full strength, use α = 𝟙{c ≤ κ} (hard termination) |
| `sdh_episode_budget` | 25.0 | D, the undiscounted episode cost budget (default mode) |
| `sdh_episode_violation_rate` | None | p*: finite-horizon constraint P(N ≥ 1) ≤ p*; replaces the episode budget |
| `sdh_horizon` | 1000 | H for the episode-budget certificate (only matters for κ > 0) |
| `sdh_kappa` | 0.0 | κ, per-step cost tolerance: a step with c > κ is a violation |
| `sdh_c_max` | 1.0 | c_max, the per-step cost bound the certificate assumes |
| `sdh_dual_period` | 30 | finished episodes per dual update |
| `sdh_eta_init` | 1.0 | initial η; the step size covers log(η_max/η_init), so a larger start also slows the dual |
| `sdh_eta_traverse_frac` | 0.5 | η can traverse log(η_max/η_init) over this fraction of the run at maximum deficit (smaller is faster) |
| `sdh_eta_lr_max` | 1.0 | cap on the log-η step size per update |
| `sdh_eta_max` | 20.0 | upper clamp on η |
| `sdh_eta_fixed` | None | constant η instead of the dual (ablation); the dual still estimates the reward scale s and logs, and η s is 0 until the first estimate |
| `safety_warmup_frac` | 0.25 | fraction of training on the task reward alone |
| `safety_ramp_frac` | 0.4 | fraction of training over which the safety mechanism ramps up after the warm-up |
| `eval_env_id` | None | environment for the test episodes (default: `env_id`) |
| `eval_episodes` | None | test episodes per evaluation (default: the eval environment's number of fixed start states, else 10) |

## Evaluation

Every `epoch_steps` vector steps, the policy's mean action is evaluated for `eval_episodes` test episodes on `eval_env_id` (default: the training environment). For the stabilize-avoid tasks the study evaluates on the `-Eval-v0` variants, which cycle through the paper's evaluation start states (13 for the double integrator, 128 for F16). By default each evaluation runs exactly one pass over that set.

| Test metric | Meaning |
|---|---|
| `test/mean_return`, `test/mean_episode_len` | mean return and length of the test episodes |
| `test/cost/episode` | mean undiscounted episode cost |
| `test/violation_free` | share of test episodes with no step with c > κ |
| `test/reached_goal` | share of test episodes whose final state is in the goal set (environments reporting `info["in_goal"]`, i.e. stabilize-avoid) |
| `test/stabilize` | EF-PPO's stabilize rate: share of test episodes whose last `stabilize_steps` (50) steps are all in the goal set |
| `test/stage_cost` | EF-PPO's reported cost: the episode's summed stage cost Σ l (= −return on these tasks) |
| `test/stabilize_avoid` | share that stabilized *and* stayed violation-free: the stabilize-avoid success rate |
| `training/cumulative_cost`, `training/cumulative_violations` | total cost and number of steps with c > κ over all training transitions so far (the state-wise safety metric) |

## Logged metrics (per dual update)

| Metric | Meaning |
|---|---|
| `sdh/eta`, `sdh/eta_reward`, `sdh/reward_scale` | η, the bonus η·s added to the reward, and s |
| `sdh/eta_lr` | current log-η step size |
| `sdh/deficit` | the deficit η was updated with (clipped to ±1) |
| `sdh/episode_cost` | measured mean undiscounted episode cost Σ_t c_t |
| `sdh/violation_free` | share of the tick's episodes without any step with c > κ |
| `sdh/violation_target` | p* (episode-violation mode) |
| `sdh/violations`, `sdh/n_star` | measured mean violating steps per episode E[N] and its budget N* (episode-budget mode) |
| `sdh/cost_bound`, `sdh/certified` | the certified bound on J^und from E[N] and whether it meets the budget (episode-budget mode) |
| `sdh/above_c_max` | share of steps with c > c_max; the certificate is only valid when this is 0 (episode-budget mode) |

## Caveats

- **Soundness:** the certificate assumes $c \le c_{\max}$ on every step. Safety-Gymnasium's 0/1 costs satisfy it with c_max = 1. The stabilize-avoid costs are unbounded violation depths; there the episode-violation mode is used, which only counts whether c > κ.
- **Point estimate:** E[N] and p̂ are point estimates over 30 episodes. A rigorous certificate would use a confidence bound instead.
- **Different α models:** with soft α = exp(−λc) the critic sees a continuous continuation, while the dual measures the indicator quantity (c > κ). The dual only steers the policy until the *indicator* constraint is met.
