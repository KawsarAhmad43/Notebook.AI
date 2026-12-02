# Phase 09: Reinforcement Learning, Multi-Agent RL & Embodied AI

> Master MDPs, Bellman equations, SARSA/Q-Learning, DQN, REINFORCE/GAE/PPO, SAC, MARL, World Models, and Embodied Robotics (VLA/Imitation).

## Topics / Chapters

### [09.01 — MDPs, Bellman Equations & SARSA vs Q-Learning](./01_mdps_bellman_tabular_rl/index.html)
- **Intuition:** RL learns sequential control from delayed scalar rewards rather than static i.i.d. labels.
- **Industry:** Foundation for robotics, bidding, routing, games, and LLM post-training.
- **Exercises:** 1 tasks in `./01_mdps_bellman_tabular_rl/exercises/`

### [09.02 — Deep Q-Networks (DQN), Replay Buffer & Target Networks](./02_value_based_deep_rl/index.html)
- **Intuition:** Function approximation + bootstrapping + off-policy learning forms the Deadly Triad that diverges without stabilization.
- **Industry:** Classic Deep RL engineering interview coding exercise.
- **Exercises:** 1 tasks in `./02_value_based_deep_rl/exercises/`

### [09.03 — Policy Gradients (REINFORCE), GAE, Actor-Critic & PPO](./03_policy_gradients_and_ppo/index.html)
- **Intuition:** Continuous actions and 128k-token LLM vocabularies require directly optimizing parameterized policies pi(a|s).
- **Industry:** Workhorse behind robotics locomotion, game AI, and RLHF.
- **Exercises:** 1 tasks in `./03_policy_gradients_and_ppo/exercises/`

### [09.04 — Continuous Control (SAC) & Multi-Agent RL (MARL)](./04_continuous_sac_and_marl/index.html)
- **Intuition:** Physical actuators need smooth continuous off-policy control; multi-agent worlds introduce non-stationarity.
- **Industry:** Standard choice for real-world robot manipulation and multi-agent simulation.
- **Exercises:** 1 tasks in `./04_continuous_sac_and_marl/exercises/`

### [09.05 — World Models (MCTS/Dreamer) & Embodied Robotics (VLA/Sim-to-Real)](./05_world_models_and_embodied_vla/index.html)
- **Intuition:** Planning inside a learned latent world model and grounding VLMs into robot actions (VLAs) bridges digital AI to the physical world.
- **Industry:** Core research at Google DeepMind Robotics, Physical Intelligence, Tesla Optimus, and Figure.
- **Exercises:** 1 tasks in `./05_world_models_and_embodied_vla/exercises/`
