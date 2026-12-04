# 09.03 — Policy Gradients (REINFORCE), GAE, Actor-Critic & PPO

## 1. What You Will Learn & Real ML Problem

DQN requires computing `argmax_a Q(s, a)` over all actions. That works for 2 actions in CartPole, but it completely breaks when:
- Actions are **continuous** (a robot arm torque in `[-1.0, +1.0]` has infinitely many values).
- Actions are **huge discrete vocabularies** (an LLM choosing among `128,000` tokens in RLHF).

Instead of learning `Q(s, a)` and taking `argmax`, **Policy Gradient** methods directly parameterize the policy `pi_theta(a | s)` and push up the probabilities of actions that beat expectations. You will learn:
- **REINFORCE** and why subtracting a **baseline** slashes gradient variance.
- **Generalized Advantage Estimation (GAE)** to balance TD bias against Monte Carlo variance.
- **Proximal Policy Optimization (PPO)** — the clipped surrogate objective that powers robotics locomotion, game AI, and LLM RLHF.

---

## 2. Watch It Break (Minimal Example)

Watch what happens to vanilla REINFORCE when all rewards are positive (no baseline or advantage normalization):

```python
import torch
from torch.distributions import Categorical

logits = torch.tensor([0.0, 0.0], requires_grad=True)  # 50/50 policy
opt = torch.optim.SGD([logits], lr=0.5)

# Action 0 got reward +100, Action 1 got reward +101 (almost identical!)
for a, G in [(0, 100.0), (1, 101.0)]:
    logp = Categorical(logits=logits).log_prob(torch.tensor(a))
    loss = -logp * G  # BUG: raw return G instead of Advantage (G - baseline)!
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"After action {a} (G={G}): probs={torch.softmax(logits, 0).detach().numpy()}")
```

**Why it breaks:** Even though action `0` was *worse* than average (`100 < 100.5`), its return `G = +100` is positive, so REINFORCE still pushes its probability up massively! Whichever action happens to be sampled first gets an enormous gradient kick, causing wild variance and premature policy collapse. Subtracting a baseline (`100 - 100.5 = -0.5` vs `101 - 100.5 = +0.5`) fixes the sign immediately.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### REINFORCE & The Log-Derivative Trick
We want to maximize expected return `J(theta) = E_{tau ~ pi_theta}[R(tau)]`. Because sampling `a ~ pi_theta` is discrete and non-differentiable, we use the identity `grad P(x) = P(x) * grad log P(x)` to move the gradient inside the expectation:
```text
grad_theta J(theta) = E[ sum_t grad_theta log pi_theta(a_t | s_t) * (G_t - b(s_t)) ]
```
Any baseline `b(s_t)` that does not depend on `a_t` has zero expected gradient (`E[grad log pi * b(s)] = 0`), so subtracting `V(s_t)` keeps the gradient **unbiased** while drastically reducing variance.

### Generalized Advantage Estimation (GAE)
An **Advantage** `A(s_t, a_t) = Q(s_t, a_t) - V(s_t)` measures how much better action `a_t` was than the critic's expectation `V(s_t)`.

Define the 1-step TD residual at step `t`:
```text
delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
```
GAE computes an exponentially weighted sum of future TD residuals using `lambda in [0, 1]`:
```text
A_t^GAE = delta_t + (gamma * lambda) * (1 - done_t) * A_{t+1}^GAE
```
- `lambda = 0`: `A_t = delta_t` (pure 1-step TD: low variance, higher bias if `V` is wrong).
- `lambda = 1`: `A_t = G_t - V(s_t)` (Monte Carlo: zero bias, high variance).
- `lambda = 0.95`: Standard sweet spot used across robotics and RLHF.

### PPO Clipped Surrogate Objective
Reusing a rollout for multiple gradient epochs is great for sample efficiency, but if `pi_theta` changes too far from the `pi_old` that collected the data, the importance-weighted policy gradient explodes.

PPO defines the probability ratio:
```text
r_t(theta) = exp( log pi_theta(a_t | s_t) - log pi_old(a_t | s_t) )
```
and clips `r_t(theta)` inside `[1 - eps, 1 + eps]` (typically `eps = 0.2`):
```text
L_CLIP(theta) = E[ min( r_t(theta) * A_t,  clip(r_t(theta), 1 - eps, 1 + eps) * A_t ) ]
```
- When `A_t > 0` (good action): `r_t` is capped at `1 + eps` (`1.2`), stopping the optimizer from over-boosting that action in one update.
- When `A_t < 0` (bad action): `r_t` is floored at `1 - eps` (`0.8`), stopping the optimizer from over-penalizing it.

### Full PPO Rollout-to-Update Flow
```text
  1. Collect T=512 steps with pi_old:
     obs (512, 4), acts (512,), old_logp (512,), rews (512,), dones (512,), vals (512,)
                                    |
  2. Backward GAE pass:             v
     advs (512,), rets = advs + vals (512,)
                                    |
  3. Repeat 4 epochs x minibatches (B=64):
     - Normalize mb_adv: (adv - mean) / (std + 1e-8)
     - Policy loss: -min(r * A, clip(r, 0.8, 1.2) * A).mean()
     - Value loss:  0.5 * MSE(V_new, mb_rets)
     - Entropy:     +0.01 * entropy.mean()  (prevents premature deterministic collapse)
```

---

## 4. Code Walkthrough

Inspect `implementations/ppo_gae.py`:
1. **`ActorCritic`**: Uses two separate MLPs (`Tanh` activations, matching CleanRL/PPO best practices). `get_action_and_value(obs, action=None)` builds a `Categorical(logits=logits)` distribution; during rollout it samples `action`, and during PPO epochs it passes the stored `action` to compute `new_logp` and `entropy`.
2. **`compute_gae`**: Loops backwards `t = T - 1` down to `0`. Notice `non_terminal = 1.0 - dones[t]` multiplies *both* `next_v` in `delta` and `last_gae` in the recursion, cleanly cutting off advantage propagation across episode boundaries inside a single rollout buffer.
3. **`train_ppo`**:
   - Collects `rollout_steps = 512` transitions under `torch.no_grad()`.
   - Computes `next_val = model.critic(obs_T)` to bootstrap the final step if the episode didn't end.
   - Runs `ppo_epochs = 4` passes over shuffled minibatches of size `64`, normalizing `mb_adv` per minibatch, clipping gradients at `0.5`, and stepping Adam (`eps=1e-5`).

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **On-Policy Cost**: PPO throws away the rollout buffer after each update (`4` epochs). It needs more environment steps than SAC/DQN, which is fine in fast simulators (Isaac Gym, Mujoco, LLM generation) but expensive on real hardware.
- **PPO in RLHF**: In LLM alignment, each token is an action (`act_dim = 128k`), the reward arrives only at `<EOS>` from a Reward Model + KL penalty `beta * (log pi - log pi_ref)`, and `compute_gae` runs over the generated token sequence.

### Common Interview Traps
1. **Forgetting per-minibatch advantage normalization**: Unnormalized advantages can vary by 100x across tasks, breaking fixed learning rates (`3e-4`) and clipping thresholds.
2. **Using `dones` incorrectly in GAE**: If `dones[t] == 1.0`, you must zero out *both* `gamma * next_v` AND `gamma * gae_lambda * last_gae` so rewards from the next episode don't leak backward into the previous episode.
3. **Why PPO takes `min(...)` instead of just clipping `r_t` directly**: If you just clipped `r_t`, then when `A_t > 0` and `r_t > 1 + eps`, the gradient would be zero even if `pi_theta` wanted to *undo* an overshoot; `min` ensures the pessimistic lower bound is always active.

### Practice Plan
1. Run the CartPole PPO + GAE agent:
   ```bash
   python 09_reinforcement_learning_and_robotics/03_policy_gradients_and_ppo/implementations/ppo_gae.py
   ```
2. Complete the TODOs in `exercises/ex_01_ppo_gae.py` and verify:
   ```bash
   python 09_reinforcement_learning_and_robotics/03_policy_gradients_and_ppo/exercises/verify_ex_01.py
   ```
