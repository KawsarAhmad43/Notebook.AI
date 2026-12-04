# 09.05 — World Models (MCTS/Dreamer) & Embodied Robotics (VLA/Sim-to-Real)

## 1. What You Will Learn & Real ML Problem

Model-free RL (DQN, PPO, SAC) reacts directly from pixels or proprioception to actions. That breaks in two real-world regimes:
1. **Strategic lookahead**: In chess, Go, or multi-step manipulation planning, reactive policies miss 5-move traps. You need a **world model** (known rules or a learned latent simulator) to think ahead before acting.
2. **Physical robot deployment**: You cannot run 50 million trial-and-error episodes on a $50,000 robot arm. Teams instead train with **Imitation Learning**, **Vision-Language-Action (VLA)** models, and **Sim-to-Real** domain randomization — where the central failure mode is **covariate shift** (compounding errors when the robot drifts slightly off the expert's demonstration path).

---

## 2. Watch It Break (Minimal Example)

Watch how **Behavior Cloning (BC)** fails on a 1D lane-keeping task (`x_{t+1} = 1.15 * x_t + action`). Even a small `0.15` slope error near the center compounds exponentially over `T = 20` steps:

```python
# Expert steers a* = -0.6 * x (net dynamics: 1.15 - 0.6 = 0.55x -> shrinks to 0)
# BC under-steers slightly: a_bc = -0.1 * x (net dynamics: 1.15 - 0.1 = 1.05x!)
x_expert, x_bc = 0.2, 0.2
for t in range(25):
    x_expert = 1.15 * x_expert + (-0.6 * x_expert)
    x_bc     = 1.15 * x_bc     + (-0.1 * x_bc)
print(f"After 25 steps: Expert |x|={abs(x_expert):.5f}, BC |x|={abs(x_bc):.3f}")
# Expert |x|=0.00000, BC |x|=0.677 (drifted >3x off-road!)
```

**Why it breaks:** During expert demos, `x` stayed near `0.0`, so the BC policy never saw recovery examples at `x = 0.5`. Once a tiny noise nudge pushes the robot to `x = 0.3`, it enters an out-of-distribution state where its predictions degrade further — creating `O(T^2 * eps)` compounding error.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### Model-Based RL: AlphaZero MCTS (PUCT) & Dreamer RSSM
**Monte Carlo Tree Search (MCTS)** plans by building a search tree of future states in 4 repeating phases:
1. **Select**: Start at root and pick the child maximizing **PUCT**:
   ```text
   PUCT(s, a) = Q(s, a) + c * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))
   ```
   - `Q(s, a)`: Mean backed-up value of taking `a` from `s` (exploitation).
   - `P(s, a)`: Policy prior probability (from a neural net or uniform `1 / |A|`).
   - `N(s, a)`: Visit count of `(s, a)` (exploration shrinks as `N(s, a)` grows).
2. **Expand**: When reaching an unexpanded leaf, create child nodes for legal moves.
3. **Evaluate**: Score the leaf with a value network `V(s)` or a fast rollout in `[-1, +1]`.
4. **Backpropagate**: Walk up to the root, incrementing `visits += 1` and **flipping the sign of the value at every ply** in 2-player zero-sum games (my win is the parent's opponent's loss).

**Dreamer (Latent World Models)**: When environment rules are unknown (e.g., Atari pixels or robot cameras), Dreamer learns a **Recurrent State-Space Model (RSSM)** with deterministic recurrent state `h_t` and stochastic latent `z_t`. The actor and critic then imagine thousands of 15-step rollouts *purely inside latent space* `(h_t, z_t)` without touching the real environment.

```text
  Real Env (slow) ---> Replay ---> RSSM World Model (h_t, z_t)
                                         |
                               Imagine 15-step trajectories
                                         v
                               Actor & Critic updates (fast!)
```

### Imitation Learning: DAgger, Action Chunking (ACT), Diffusion Policy
- **DAgger (Dataset Aggregation)**: Fixes BC covariate shift by rolling out the *learner's* policy, recording the states `s_t` it actually drifts into, asking the expert for the corrective label `a*_t = pi_expert(s_t)`, and retraining on the aggregated dataset. Error drops from `O(T^2 * eps)` to `O(T * eps)`.
- **Action Chunking (ACT)**: Instead of predicting 1 action `a_t` per step, predict a chunk of `k` future actions `[a_t, a_{t+1}, ..., a_{t+k-1}]` at once. This cuts the effective decision horizon by `k` and eliminates high-frequency jitter.
- **Diffusion Policy**: Represents the action chunk as a conditional denoising diffusion process `p(A_t | O_t)`, naturally handling **multimodal** demonstrations (e.g., going around a mug from the left *or* the right without averaging into a collision!).

### Vision-Language-Action (VLA) Models & Sim-to-Real
- **VLAs (RT-2, OpenVLA)**: Take a pretrained Vision-Language Model (VLM) and discretize each of the 7 robot end-effector dimensions `(dx, dy, dz, droll, dpitch, dyaw, gripper)` into **256 bins**, mapping them to the least-used tokens in the LLM vocabulary. Robot control becomes next-token prediction conditioned on camera images + text instruction (`"pick up the red bowl"`).
- **Sim-to-Real Domain Randomization**: Randomize physics friction, link masses, lighting, textures, and camera pose during simulation training so the real world looks like just another randomized sample to the policy.

---

## 4. Code Walkthrough

1. **`implementations/mcts_planner.py`**:
   - **`TicTacToe`**: Immutable board tuple `(0..8)` with `legal_actions()`, `step(action)`, and `winner()` returning `+1`, `-1`, `0` (draw), or `None`.
   - **`puct_score`**: Implements `child.q_value + c_puct * child.prior * sqrt(max(1, parent_visits)) / (1 + child.visits)`.
   - **`mcts_search`**: Runs `num_simulations` iterations. Notice `val_for_parent = -value` at the start of backpropagation: `node.q_value` is stored from the perspective of `node.parent` (the player who chose the move leading to `node`).

2. **`implementations/bc_vs_dagger.py`**:
   - Simulates an unstable 1D car (`x_{t+1} = 1.15 * x_t + a + noise`).
   - Behavior Cloning trained only near `x = 0` learns an under-corrected slope and drifts off-road (`Mean |x| drift` grows large).
   - Over 4 DAgger iterations, querying `expert_policy(x)` on the learner's drifted states pulls the learned slope right back toward `-0.600` and slashes drift.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **BC vs. RL**: Start with **Behavior Cloning + Action Chunking / Diffusion Policy** when you have 50–500 teleoperated demos; layer **offline/online RL** on top only if you need superhuman speed or recovery beyond demos.
- **Discrete VLA tokens vs. Continuous Diffusion heads**: Tokenized VLAs (RT-2/OpenVLA) inherit strong semantic generalization from web-scale VLMs, while continuous diffusion/flow-matching action heads (Pi0) give smoother high-frequency 50Hz dexterity.

### Common Interview Traps
1. **Expecting pure Behavior Cloning to recover from unseen drift**: BC assumes i.i.d. state distributions, which breaks in closed-loop control (`O(T^2 * eps)` compounding error).
2. **Forgetting to flip the value sign during MCTS backpropagation**: In 2-player zero-sum games, forgetting `val = -val` at each parent step makes the opponent pick moves that *help* you win.
3. **Averaging multimodal expert demos with MSE**: If an expert goes left 50% of the time and right 50% of the time around an obstacle, an MSE BC policy predicts the mean (straight into the obstacle!). Diffusion Policy or GMM heads solve this.

### Practice Plan
1. Run both implementations:
   ```bash
   python 09_reinforcement_learning_and_robotics/05_world_models_and_embodied_vla/implementations/mcts_planner.py
   python 09_reinforcement_learning_and_robotics/05_world_models_and_embodied_vla/implementations/bc_vs_dagger.py
   ```
2. Complete the TODOs in `exercises/ex_01_mcts_puct.py` and verify:
   ```bash
   python 09_reinforcement_learning_and_robotics/05_world_models_and_embodied_vla/exercises/verify_ex_01.py
   ```
