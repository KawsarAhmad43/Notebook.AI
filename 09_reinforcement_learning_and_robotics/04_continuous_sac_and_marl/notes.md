# 09.04 — Continuous Control (SAC) & Multi-Agent RL (MARL)

## 1. What You Will Learn & Real ML Problem

Two major failures show up as soon as you move RL into physical robotics or multi-agent worlds:
1. **Physical actuators need sample-efficient continuous control**: A robot arm outputs continuous joint torques in `[-2.0, +2.0]`, and every real-world rollout wears down hardware. On-policy PPO throws away old data after every update, whereas **Soft Actor-Critic (SAC)** combines off-policy replay buffers with maximum-entropy exploration to learn smooth continuous control in far fewer steps.
2. **Multi-agent worlds are non-stationary**: When two warehouse robots or autonomous cars learn simultaneously, Robot A's environment transitions depend on Robot B's changing policy. A replay buffer from 10 minutes ago is now stale because Robot B behaves differently today.

---

## 2. Watch It Break (Minimal Example)

Here is a subtle SAC bug: squashing a Gaussian sample through `tanh` to bound actions in `[-1, 1]` *without* applying the Jacobian change-of-variables correction to `log_prob`:

```python
import torch
from torch.distributions import Normal

mu, std = torch.tensor([0.0]), torch.tensor([1.0])
dist = Normal(mu, std)
u = torch.tensor([3.0])       # far in the tail -> tanh(3.0) ~= 0.9951
raw_logp = dist.log_prob(u)   # -5.419 (thinks density at 0.9951 is small!)
# BUG: forgetting -log(1 - tanh(u)^2) = +4.619!
# Because tanh compresses [2, inf) into [0.96, 1.0], the true density near +1.0
# is ~100x higher than raw_logp reports.
corrected_logp = raw_logp - torch.log(1.0 - torch.tanh(u).pow(2) + 1e-6)
print(f"raw={raw_logp.item():.2f}, corrected={corrected_logp.item():.2f}")
```

**Why it breaks:** Without the `-log(1 - tanh^2(u))` term, the entropy term `-alpha * log_prob` thinks saturated actions near `+-1.0` have huge entropy, pushing the actor to slam actuators against hard limits.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### Soft Actor-Critic (SAC)
Standard RL maximizes expected reward. **Maximum-Entropy RL** maximizes reward *plus* policy entropy scaled by temperature `alpha`:
```text
J(pi) = sum_t E[ r(s_t, a_t) + alpha * H( pi(. | s_t) ) ]
```
where `H(pi(.|s)) = -E[ log pi(a|s) ]`. High entropy keeps the policy stochastic so it explores multiple valid paths (e.g., reaching around an obstacle from left or right) and recovers gracefully from perturbations.

**Three core components of SAC:**
1. **Squashed Gaussian Actor (`rsample`)**:
   - Predicts `mu` and `log_std` of shape `(B, act_dim)`.
   - Samples `u = mu + std * eps` (`dist.rsample()` so gradients flow back through `mu` and `std`).
   - Squashes `a = action_scale * tanh(u)` and adjusts `log_prob`:
     `log pi(a|s) = log N(u; mu, std) - sum_i log(action_scale * (1 - tanh^2(u_i)) + eps)`.
2. **Twin Clipped Q-Critics (`Q1, Q2`)**:
   - Two independent critics predict `Q1(s, a)` and `Q2(s, a)`.
   - Target uses the **minimum** to eliminate overestimation bias:
     `y = r + gamma * (1 - done) * ( min(Q1_tgt(s', a'), Q2_tgt(s', a')) - alpha * log pi(a'|s') )`
     where `a' ~ pi(.|s')`.
3. **Automatic `alpha` Tuning**:
   - Picks a target entropy `H_0 = -act_dim` (e.g., `-1.0` for Pendulum) and optimizes `log_alpha` so `E[-log pi(a|s)]` matches `H_0`:
     `L(alpha) = -log_alpha * (log_prob + H_0).detach()`.

```text
  s --[Actor]--> (a_pi, logp_pi) --[min(Q1, Q2) - alpha*logp_pi]--> Actor Loss
  (s, a, r, s', d) --[Replay]--> Q1(s,a), Q2(s,a) <--MSE-- r + g*(1-d)*(min(Q1_t, Q2_t) - a*logp')
```

### Multi-Agent RL (MARL): Non-Stationarity & CTDE
If `N` agents run Independent Q-Learning (IQL), each agent treats the other `N-1` agents as part of the environment. As they update their policies, `P(s' | s, a_i)` shifts constantly, breaking Markov stationarity.

**CTDE (Centralized Training, Decentralized Execution)** solves this in simulation:
- **During training**: Agents share a centralized critic or mixing network that sees the **global state `s`** and all agents' actions.
- **At deployment**: Each agent runs only its own lightweight actor/Q-net using its local observation `o_i` (no communication bottleneck).

Two dominant CTDE algorithms:
1. **QMIX (Value Factorization)**: Each agent outputs `Q_i(o_i, a_i)`. A hypernetwork conditioned on global state `s` produces strictly **non-negative weights** (`torch.abs(W)`) to combine `[Q_1, ..., Q_N]` into `Q_tot(s, a_1..a_N)`. Because `d(Q_tot)/d(Q_i) >= 0`, maximizing `Q_tot` jointly is guaranteed to match each agent picking `argmax_{a_i} Q_i(o_i, a_i)` independently!
2. **MAPPO (Multi-Agent PPO)**: Each agent has a decentralized actor `pi_i(a_i | o_i)` and shares a centralized critic `V(s_global)` for GAE advantage estimation.

---

## 4. Code Walkthrough

1. **`implementations/sac_continuous.py`**:
   - **`PendulumEnv`**: 3D observation `[cos(th), sin(th), thdot]`, continuous torque in `[-2.0, +2.0]`, 200-step episodes. Note that when `steps == 200`, it is a time-limit truncation rather than a failure state, so `done=False` is stored in the replay buffer to allow bootstrapping.
   - **`SquashedGaussianActor.sample`**: Uses `dist.rsample()` and subtracts `torch.log(self.action_scale * (1.0 - tanh_u.pow(2)) + 1e-6)` summed over `dim=-1`.
   - **`train_sac`**: Updates `critic` (MSE against twin-Q soft target), `actor` (minimizing `alpha * logp_pi - min(q1_pi, q2_pi)`), `log_alpha`, and Polyak-averages `critic_target`.

2. **`implementations/marl_ctde_qmix.py`**:
   - **`TwoAgentCoordinationGame`**: Payoff `[[+10, -12], [-12, +5]]`. Independent learners often get stuck on `(1, 1) -> +5` due to coordination risk.
   - **`QMixNet.forward`**: Takes `agent_qs` `(B, 2)` and `state` `(B, 2)`. Uses `torch.abs(self.hyper_w1(state))` and `torch.abs(self.hyper_w2(state))` so mixing weights are non-negative, ensuring monotonicity.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **SAC vs. PPO**: Use **SAC** when rollouts are expensive (real robots, slow physics) because replay buffers give 10x–50x better sample efficiency. Use **PPO** when simulation is massively parallel (10,000+ envs on GPU in Isaac Gym) because PPO scales cleanly to huge batch sizes without replay memory overhead.
- **QMIX vs. MAPPO**: QMIX excels in discrete cooperative multi-agent tasks (StarCraft micromanagement), while MAPPO handles continuous actions and large teams more flexibly.

### Common Interview Traps
1. **Using `dist.sample()` instead of `dist.rsample()` in SAC**: `sample()` blocks gradients from flowing through the actor's `mu` and `std`, so the actor never learns.
2. **Ignoring non-stationarity in IQL**: When asked why Independent Q-Learning fails in multi-agent games, state clearly that other agents' changing policies make `P(s'|s, a_i)` non-stationary and invalidate old replay transitions.
3. **Why QMIX uses `abs()` on hypernetwork weights**: It enforces `d(Q_tot)/d(Q_i) >= 0` (monotonicity), guaranteeing decentralized greedy `argmax` matches the centralized joint `argmax`.

### Practice Plan
1. Run SAC on Pendulum and QMIX on the coordination game:
   ```bash
   python 09_reinforcement_learning_and_robotics/04_continuous_sac_and_marl/implementations/sac_continuous.py
   python 09_reinforcement_learning_and_robotics/04_continuous_sac_and_marl/implementations/marl_ctde_qmix.py
   ```
2. Complete the TODOs in `exercises/ex_01_sac_and_qmix.py` and verify:
   ```bash
   python 09_reinforcement_learning_and_robotics/04_continuous_sac_and_marl/exercises/verify_ex_01.py
   ```
