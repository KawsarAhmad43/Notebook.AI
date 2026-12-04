# 09.01 — MDPs, Bellman Equations & SARSA vs Q-Learning

## 1. What You Will Learn & Real ML Problem

In supervised learning, every training example comes with a static ground-truth label `(x, y)`, and your prediction does not alter the next input. In sequential control — routing a warehouse robot, bidding in ad auctions, playing chess, or post-training an LLM — every action changes the state you land in next, and rewards often arrive many steps later.

Consider a warehouse robot navigating near a loading dock drop-off (the classic **CliffWalking** problem). Taking the shortest path right along the edge saves two steps, but if the robot's exploration policy occasionally takes a random exploratory step (say, 10% of the time), hugging the cliff means falling off and incurring a massive `-100` penalty.

By the end of this lesson, you will understand:
- How **Markov Decision Processes (MDPs)** formalize states, actions, transitions, and delayed rewards.
- Why **Bellman equations** turn long-horizon credit assignment into a local 1-step recursion.
- The exact behavioral difference between **on-policy SARSA** (which learns a safe route accounting for exploration noise) and **off-policy Q-Learning** (which learns the shortest theoretical route regardless of exploration noise).

---

## 2. Watch It Break (Minimal Example)

A common tabular RL bug is forgetting to mask out the future Q-value when `done=True` (reaching a terminal state). Look at what happens in this 10-line Q-Learning loop:

```python
# BROKEN: Missing `done` mask on terminal transition
q = {0: [0.0, 0.0], 1: [5.0, 5.0]}  # state 1 is terminal
alpha, gamma = 0.5, 0.9

for _ in range(20):
    s, a, r, s_next, done = 0, 1, 1.0, 1, True
    # BUG: bootstraps from q[s_next] even though the episode ended!
    target = r + gamma * max(q[s_next])
    q[s][a] += alpha * (target - q[s][a])

print(round(q[0][1], 2))  # Prints 5.5 instead of the true return 1.0!
```

**Why it breaks:** Once `done=True`, the episode is over and zero future reward can ever be collected from `s_next`. Bootstrapping `gamma * max(q[s_next])` injects phantom future value (`0.9 * 5.0 = 4.5`) into `q[0][1]`. In cyclic environments or deep Q-networks, unmasked terminal states cause Q-values to drift far above true returns. The fix is always:
`target = r if done else r + gamma * max(q[s_next])`.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### The MDP Tuple `(S, A, P, R, gamma)`
An MDP models an agent interacting with an environment over discrete time steps `t = 0, 1, 2, ...`:
- **States (`S`)**: What the agent observes. In 4x12 CliffWalking, there are `4 * 12 = 48` integer states (`0..47`).
- **Actions (`A`)**: Choices available at each state (`0: Up, 1: Right, 2: Down, 3: Left`).
- **Transition Dynamics (`P(s' | s, a)`)**: Probability of landing in `s'` after taking `a` in `s`. The **Markov property** means `s'` depends only on `(s, a)`, not on earlier history.
- **Reward (`R(s, a, s')`)**: Scalar feedback (`-1.0` per step, `-100.0` for stepping into the cliff).
- **Discount Factor (`gamma` in `[0, 1]`)**: Controls how much future rewards matter relative to immediate rewards. If `gamma < 1`, infinite loops still have finite sums.

### Returns and Value Functions
The **Return `G_t`** is the total discounted reward from time `t` onward:
```text
G_t = r_{t+1} + gamma * r_{t+2} + gamma^2 * r_{t+3} + ...
```
For example, if an agent takes 3 steps with rewards `[-1, -1, -1]` and `gamma = 0.9`, then:
`G_0 = -1 + 0.9*(-1) + 0.81*(-1) = -2.71`.

Because transitions and policies can be stochastic, we track expected returns:
- **State Value `V^pi(s)`**: Expected return starting from state `s` and following policy `pi`.
- **Action Value `Q^pi(s, a)`**: Expected return starting from state `s`, taking action `a` first, and then following `pi`.

### Bellman Expectation & Optimality Equations
Instead of summing an entire trajectory, Bellman equations express a state's value recursively in terms of its immediate reward plus the value of the next state:
- **Bellman Expectation (for policy `pi`)**:
  `Q^pi(s, a) = E[ r + gamma * Q^pi(s', a') ]`, where `a' ~ pi(. | s')`.
- **Bellman Optimality (for the best possible policy `pi*`)**:
  `Q*(s, a) = E[ r + gamma * max_{a'} Q*(s', a') ]`.

### Monte Carlo vs. TD(0) Bootstrapping
- **Monte Carlo (MC)**: Wait until the episode finishes, compute the actual return `G_t`, and nudge `Q(s, a)` toward `G_t`. Zero bias, but high variance and unusable if episodes never terminate.
- **TD(0) Bootstrapping**: Update after a single step using your current estimate of the next state (`r + gamma * Q(s', ...)`). Low variance, works online every step, with slight initial bias that vanishes as `Q` converges.

### SARSA (On-Policy) vs. Q-Learning (Off-Policy)
Both use **epsilon-greedy** exploration during training (random action with probability `epsilon = 0.1`, greedy best action with probability `0.9`), but they differ in how they compute the TD target:

```text
SARSA (On-Policy):
  Q(s, a) <- Q(s, a) + alpha * [ r + gamma * Q(s', a') - Q(s, a) ]
  Uses the ACTUAL next action `a'` picked by the epsilon-greedy policy.

Q-Learning (Off-Policy):
  Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_{a'} Q(s', a') - Q(s, a) ]
  Uses the GREEDY `max` over `s'`, ignoring the fact that `epsilon`-exploration might pick a bad move!
```

On the 4x12 CliffWalking grid, this single difference produces completely different paths:
```text
Row 0:  *  *  *  *  *  *  *  *  *  *  *  *    <- SARSA safe path (17 steps, avoids cliff)
Row 1:  *  .  .  .  .  .  .  .  .  .  .  *
Row 2:  *  +  +  +  +  +  +  +  +  +  +  +    <- Q-Learning optimal path (13 steps, hugs cliff)
Row 3:  S  C  C  C  C  C  C  C  C  C  C  G
```
During training with `epsilon = 0.1`, Q-Learning keeps falling into `C` (`-100`) because its greedy `max` assumes it will walk along Row 2 without slipping, yet its behavior policy slips 10% of the time. SARSA sees those `-100` penalties in `Q(s', a')` and learns to route safely along Row 0.

---

## 4. Code Walkthrough

Inspect `implementations/cliff_walking_rl.py`:
1. **`CliffWalkingEnv`**: Encodes the 4x12 grid (`num_states = 48`, `num_actions = 4`). Stepping into `(3, 1..10)` returns reward `-100.0`, resets `self.state` to `(3, 0)`, and sets `done = False` (matching Sutton & Barto Example 6.6). Reaching `(3, 11)` returns `-1.0` and `done = True`.
2. **`epsilon_greedy(q_table, state, epsilon, rng)`**: Draws a uniform random action with probability `epsilon`, and breaks ties randomly among actions sharing `max(q_vals)` so initial all-zero Q-tables explore evenly.
3. **`train_sarsa`**: Picks `a` before the loop, takes a step `(s_next, r, done)`, picks `a_next` using `epsilon_greedy`, and updates `q[s][a]` toward `r` (if `done`) or `r + gamma * q[s_next][a_next]`. Then shifts `(s, a) = (s_next, a_next)`.
4. **`train_q_learning`**: Picks `a` inside the loop, takes `(s_next, r, done)`, and updates `q[s][a]` toward `r` (if `done`) or `r + gamma * max(q[s_next])`.
5. **`greedy_rollout` & `render_path`**: Evaluates the learned Q-tables with `epsilon = 0` and prints the ASCII grid showing SARSA's safe upper route vs. Q-Learning's 13-step cliff-edge route.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Industry Trade-offs
- **Tabular RL** only works when `|S| * |A|` fits comfortably in memory (up to ~10^5 state-action pairs). Beyond that (continuous physics, images, text), you need function approximation (DQN, PPO, SAC).
- **On-policy vs. Off-policy**: On-policy algorithms (SARSA, PPO) are safer during live training because they optimize the actual behavior policy, but they cannot reuse old data from a replay buffer. Off-policy algorithms (Q-Learning, DQN, SAC) can reuse past experience, making them far more sample-efficient.

### Common Interview Traps
1. **Confusing SARSA and Q-Learning on CliffWalking**: Interviewers love asking which algorithm gets higher *online training* reward (SARSA, fewer cliff falls) vs. shorter *greedy evaluation* path (Q-Learning, 13 steps).
2. **Forgetting `(1 - done)` in the Bellman target**: Bootstrapping past a terminal state corrupts Q-values.
3. **Why `gamma = 1.0` works in CliffWalking**: Because every step costs `-1` and the goal is absorbing (`done=True`), episodes are finite; in continuing tasks without termination, `gamma < 1` is mandatory for convergence.

### Practice Plan
1. Run the reference comparison:
   ```bash
   python 09_reinforcement_learning_and_robotics/01_mdps_bellman_tabular_rl/implementations/cliff_walking_rl.py
   ```
2. Complete the TODOs in `exercises/ex_01_sarsa_vs_qlearning.py` and verify:
   ```bash
   python 09_reinforcement_learning_and_robotics/01_mdps_bellman_tabular_rl/exercises/verify_ex_01.py
   ```
