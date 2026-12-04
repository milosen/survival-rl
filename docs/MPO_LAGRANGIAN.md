# MPO-Lagrangian (`baselines/mpo_lagrangian.py`)

The Lagrangian baseline for the budgeted benchmark. It follows Algorithm 1 of Roy et al., ["Direct Behavior Specification via Constrained Reinforcement Learning"](https://proceedings.mlr.press/v162/roy22a/roy22a.pdf) (ICML 2022): SAC-Lagrangian with indicator costs and normalized multipliers. MPO replaces SAC as the policy optimizer.

Everything apart from the safety mechanism is the code of `sdh/vt_mpo.py` without SDH: data collection, n-step windows, critics, the E-/M-step, evaluation and logging. See [MPO.md](MPO.md) and [SDH_MPO.md](SDH_MPO.md#evaluation). The two methods therefore differ only in how they handle the constraint.

```bash
uv run --extra mpo --extra safety python baselines/mpo_lagrangian.py --env-id safety_gymnasium/SafetyCarButton1-v0 \
    --num-envs 16 --lag-episode-budget 25 --lag-horizon 1000 --no-cuda
```

## Method

**Constraint.** The indicator cost is $e_t = \mathbb 1\{c_t > 0\}$. As in Roy et al. (Eqs. 9–14), the budget becomes a constraint on the per-step rate of cost steps,
$$\mathbb E[e] \le \tilde d = D / H,$$
with D = `lag_episode_budget` and H = `lag_horizon`. A budget of 25 cost steps per 1000-step episode is a rate of 0.025; RacecarCircle1's 500-step episodes give 0.05. The rate is measured per transition. On tasks whose episodes end early (Hopper, Humanoid), this is somewhat stricter than "≤ D per episode".

**Cost critic.** A separate critic $Q_c$, with its own target network, is trained on $e$. It uses the same n-step TD target as the reward critic: the n-step discounted indicator cost, plus a bootstrap of the target cost critic averaged over 20 target-policy samples. Its discount is γ.

**Policy improvement.** The multipliers are normalized (Roy et al. Eq. 15, with one constraint): λ₁ = sigmoid(z) and λ₀ = 1 − λ₁. The MPO E-step weights the sampled actions by the Lagrangian
$$\lambda_0\, Q(s,a) - \lambda_1\, Q_c(s,a)$$
instead of by Q alone. Both critics are the target networks, and λ is held fixed (stop-gradient) within the update. The temperature dual, the M-step and its KL constraints are unchanged. Normalization keeps the scale of the objective bounded however long the constraint stays violated. Roy et al. show that unnormalized multipliers diverge in that case.

**Multiplier update.** Every `lag_update_period` transitions (M_λ), an Adam step is taken on z with loss
$$\mathcal L(z) = \lambda_1(z)\,(\tilde d - \tilde J), \qquad \tilde J = \text{mean of } e \text{ over the last `lag\_window` transitions } (N_\lambda).$$
z, and with it λ₁, grows while the measured rate exceeds d̃ and shrinks while it is below. The estimate deliberately uses only the most recent transitions, which are close to on-policy. Roy et al. report that frequent multiplier updates over larger, older batches overshoot.

**Not used:** Roy et al.'s bootstrap (success) constraint. It needs a task-success indicator and is meant for many simultaneous constraints; here there is one cost constraint.

## State-wise variant (`baselines/mpo_lagrangian_statewise.py`)

The baseline for the state-wise benchmark (cost limit 0). It is Feasible Actor-Critic (Ma et al., ["Feasible Actor-Critic: Constrained Reinforcement Learning for Ensuring Statewise Safety"](https://arxiv.org/abs/2105.10682), 2021) on MPO, with FAC/RCRL's multiplier parametrization. The cost critic is the same as above. The single average-cost constraint becomes one constraint per state:
$$Q_c(s, \pi) \le d \quad \text{for every state } s,$$
with d = `lag_state_threshold`. Since Q_c is the discounted number of future cost steps, d = 0 means no cost step may ever follow.

- **Multiplier network.** λ(s) = min(softplus(z_φ(s)), λ_max), where z_φ is an MLP (256-256) that starts at λ(s) = `lag_lambda_init` in every state (zero last-layer weights).
- **E-step.** The sampled actions of state s are weighted by Q − λ(s) Q_c.
- **Multiplier update.** Every `lag_update_period` gradient steps, an Adam step on φ with loss E_s[λ(s) (d − Q_c(s, π))] over the replay batch. Here Q_c(s, π) is the target cost critic averaged over the target policy's 20 sampled actions. States already at λ_max whose constraint is still violated are masked out, so z doesn't grow past the limit and λ can come back down once the state becomes safe. The multiplier runs slower than the policy, as in FAC and RCRL.

**Why not normalized multipliers.** In MPO the objective only enters through softmax(·/η), and the temperature η is tuned to the KL budget, so it absorbs any overall scale. Roy et al.'s λ₀Q − λ₁Q_c with λ₁ = sigmoid(z) is therefore equivalent to Q − e^z Q_c: it doesn't bound the cost weight. It does make z's gradient λ₁(1 − λ₁) vanish once λ₁ saturates, so λ can't come back down. In a short PointGoal1 test, λ₁ reached 0.9997 in all batch states within about 12k transitions.

**d = 0 and λ_max.** A learned Q_c is rarely exactly 0, so with d = 0 the constraint looks violated in most visited states and λ(s) climbs to λ_max (86–91% of batch states in the same short test). λ_max is then the effective cost weight and the method's main hyperparameter; the study `mpo_lagrangian_safety_statewise` sweeps it over {1, 10, 100}.

**RCRL.** Replacing the cost critic's target with the reachability target gives RCRL (Yu et al., ICML 2022). Everything else stays the same.

| Argument | Default | Description |
|---|---|---|
| `lag_state_threshold` | 0.0 | d, the allowed discounted number of future cost steps from each state |
| `lag_lambda_max` | 10.0 | upper limit of λ(s); with d = 0, the effective cost weight |
| `lag_lambda_init` | 1.0 | initial λ(s) in every state |
| `lag_lr` | 3e-4 | Adam learning rate of the multiplier network |
| `lag_update_period` | 12 | gradient steps between multiplier updates |
| `safety_warmup_frac` | 0.25 | fraction of training on the task reward alone |
| `safety_ramp_frac` | 0.4 | fraction of training over which the cap on λ(s) ramps up after the warm-up |

**Safety schedule.** This uses the same warm-up/ramp schedule as SDH-MPO (see [SDH_MPO.md](SDH_MPO.md#safety-schedule-warm-up-ramp-full-strength)); both fractions 0 switch it off. With weight w(t), λ(s) is capped at w · λ_max: it is 0, and the multiplier isn't updated, during the warm-up. The cap then rises linearly over the ramp. The cost critic trains throughout, so it is already informative when the constraint switches on. Without the schedule, λ(s) rises within a few thousand transitions and the policy never learns the task: in the λ_max sweep, test returns stayed at about 0 on PointGoal1, PointPush1 and CarButton1 from the first evaluation.

It logs `training/safety_weight` (w), `lag/lambda_cap` (the current cap w · λ_max), `lag/lambda` (mean λ(s) over the batch), `lag/lambda_q90`, `lag/at_lambda_max` (the share of batch states at the limit), `lag/policy_qc` (mean Q_c(s, π)) and `lag/violated_states` (the share with Q_c(s, π) > d). Checkpoints also save the multiplier network.

## Arguments (in addition to [MPO.md](MPO.md))

| Argument | Default | Description |
|---|---|---|
| `lag_episode_budget` | 25.0 | D, the allowed number of cost steps per episode |
| `lag_horizon` | 1000 | H, the episode length that turns D into the rate threshold d̃ = D/H |
| `lag_lr` | 0.03 | Adam learning rate of z (Roy et al., Table 1) |
| `lag_z_init` | 0.02 | initial z, i.e. λ₁ ≈ 0.5 (Roy et al., Table 1) |
| `lag_update_period` | 2000 | transitions between multiplier updates, M_λ (Roy et al., Table 1) |
| `lag_window` | 2000 | transitions in the cost-rate estimate, N_λ (Roy et al., Table 1) |
| `safety_warmup_frac` | 0.25 | fraction of training on the task reward alone |
| `safety_ramp_frac` | 0.4 | fraction of training over which λ₁ ramps up after the warm-up |

**Safety schedule.** This is the same schedule as in the state-wise variant. The E-step uses (1 − w λ₁) Q − w λ₁ Q_c, so during the warm-up it weights by Q alone and z isn't updated. Both Lagrangians and SDH-MPO then share the schedule in the state-wise comparison `statewise_5m`.

The defaults are Roy et al.'s settings for their Arena tasks. For a much larger environment they used a multiplier learning rate of 5e-5, an update every step, and N_λ = 5000.

## Logged metrics

These are logged in addition to the shared training and test metrics: `test/*`, `training/cumulative_violations`, and so on.

| Metric | Meaning |
|---|---|
| `lag/cost_rate`, `lag/threshold` | measured rate J̃ of cost steps over the last N_λ transitions, and the threshold d̃ |
| `lag/lambda`, `lag/z` | λ₁ = sigmoid(z), the weight on the cost critic (λ₀ = 1 − λ₁ on the reward), and z |
| `losses/cost_critic_loss`, `training/cost_q` | the cost critic's TD loss and its mean Q_c on the batch |
