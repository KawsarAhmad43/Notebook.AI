# 10.03 — RLHF (PPO), DPO/ORPO & Verifiable Reasoning RL (GRPO)

## 1. What You Will Learn & Real ML Problem

You finish SFT on a coding assistant. It follows instructions and formats JSON cleanly—but two huge problems remain:
1. **It gives plausible-looking wrong answers confidently** instead of refusing or checking edge cases, because SFT only teaches *imitation* of positive examples ("say this"), never *contrast* ("do NOT say that").
2. **On hard math or multi-step reasoning, SFT hits a ceiling.** You can't write 10 million human chain-of-thought traces by hand, and copying static traces doesn't teach the model to self-correct when it makes a mistake.

In this lesson you will master the modern post-training stack:
- **RLHF (PPO):** Bradley-Terry reward modeling + PPO + frozen reference KL penalty.
- **DPO, SimPO & ORPO:** Eliminating the separate Reward Model altogether using closed-form policy/reference log-ratios.
- **GRPO (DeepSeek-R1):** Verifiable outcome RL (RLVR) with $G$ sampled rollouts per prompt, group-normalized advantages, and **zero Critic network**.

---

## 2. Watch It Break (Minimal Example)

What happens if you run DPO or PPO with `beta = 0` (no KL anchor to the frozen SFT reference model)?

```python
# BROKEN PREFERENCE / RL UPDATE: beta = 0 (NO KL CONSTRAINT)
# Suppose the reward model or preference pairs slightly favor polite filler:
for step in range(500):
    chosen_logp = policy.log_prob(prompt, chosen)
    rejected_logp = policy.log_prob(prompt, rejected)
    # Without reference anchor (beta=0) or KL penalty, maximizing reward/margin
    # pushes policy probabilities toward extreme, out-of-distribution tokens:
    loss = -(chosen_logp - rejected_logp)
    loss.backward()
    optimizer.step()

# Result after 200 steps:
# Reward score hits 99.9%, but actual output becomes:
# "Certainly! Absolutely! Here is the answer: certainly certainly certainly..."
```

**Exact failure:** Without a KL penalty keeping $\pi_\theta$ close to the SFT reference $\pi_{\text{ref}}$, the policy exploits flaws in the reward signal (**reward hacking**) and collapses into repetitive or degenerate gibberish.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Classical RLHF (Bradley-Terry RM + PPO)

Classical RLHF (InstructGPT) uses **4 models in memory at once**:
1. **Policy $\pi_\theta$** (trainable LLM)
2. **Reference $\pi_{\text{ref}}$** (frozen copy of SFT LLM)
3. **Reward Model $r_\phi(x, y)$** (frozen, trained with Bradley-Terry loss: $-\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$)
4. **Critic / Value $V_\psi(x, y_{\le t})$** (trainable LLM estimating expected future reward)

For every prompt $x$, $\pi_\theta$ generates $y$, and PPO maximizes:

$$R_{\text{total}}(x, y) = r_\phi(x, y) - \beta \cdot \text{KL}\big(\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big)$$

Holding 4 copies of a 70B model in VRAM is brutal—which motivated DPO and GRPO.

### B. DPO, SimPO & ORPO (Killing the Reward Model)

DPO proves mathematically that the optimal policy under the KL-constrained RLHF objective has a closed-form relationship to the reward:

$$r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

When you plug this into the Bradley-Terry preference loss $r(x, y_w) - r(x, y_l)$, the intractable partition function $\log Z(x)$ **cancels out completely**:

$$L_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\left( \beta \left( \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right) \right]$$

Look at the gradient of $L_{\text{DPO}}$ with respect to the policy log-probabilities:
- $\frac{\partial L}{\partial \log \pi_\theta(y_w \mid x)} = -\beta (1 - \sigma(\hat{r}_w - \hat{r}_l)) < 0$ -> **pushes chosen probability UP**.
- $\frac{\partial L}{\partial \log \pi_\theta(y_l \mid x)} = +\beta (1 - \sigma(\hat{r}_w - \hat{r}_l)) > 0$ -> **pushes rejected probability DOWN**.
- Both are weighted by $(1 - \sigma(\dots))$, meaning the model updates **hardest** on pairs where it currently ranks the rejected answer higher than the chosen answer!

**Reference-free variants:**
- **SimPO:** Replaces $\log \frac{\pi_\theta}{\pi_{\text{ref}}}$ with length-normalized average log-prob $\frac{1}{|y|}\log \pi_\theta(y \mid x)$ plus a target margin $\gamma$. Zero reference model in VRAM!
- **ORPO:** Combines SFT cross-entropy on $y_w$ with a log-odds ratio penalty between $y_w$ and $y_l$ in a **single training stage**.

### C. GRPO (DeepSeek-R1): Verifiable Reasoning RL Without a Critic

For math, code, and logic, you don't need a noisy neural Reward Model—you have a **deterministic verifier** (unit tests, math equivalence checker) returning $R_i \in \{0, 1\}$.

PPO still needed a giant **Critic network** $V_\psi$ to compute advantages $A_t = R_t - V(s_t)$. **GRPO** eliminates the Critic completely by sampling a **group of $G$ rollouts** $\{y_1, \dots, y_G\}$ for the *same* prompt $x$:

```
Prompt x: "Solve 3x + 7 = 22"
   |
   +--> Rollout y1: "... x = 5"   --> Verifier R1 = 1.0  --> A1 = +1.0
   +--> Rollout y2: "... x = 4"   --> Verifier R2 = 0.0  --> A2 = -1.0
   +--> Rollout y3: "... x = 5"   --> Verifier R3 = 1.0  --> A3 = +1.0
   +--> Rollout y4: "... x = 6"   --> Verifier R4 = 0.0  --> A4 = -1.0
```

Each rollout's advantage is simply its z-score inside the group:

$$A_i = \frac{R_i - \text{mean}(R_1, \dots, R_G)}{\text{std}(R_1, \dots, R_G) + \epsilon}$$

- Correct rollouts ($A_i > 0$) get reinforced.
- Wrong rollouts ($A_i < 0$) get suppressed.
- GRPO adds PPO-style ratio clipping $\text{clip}(\pi_\theta / \pi_{\text{old}}, 1-\epsilon, 1+\epsilon)$ and the non-negative **Schulman k3 KL estimator** $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$.

---

## 4. Code Walkthrough

1. **`implementations/dpo_grpo_from_scratch.py`** (pure Python, zero dependencies):
   - `dpo_loss_and_grads`: computes DPO loss and analytical gradients wrt `pi_logp_chosen` and `pi_logp_rejected`, asserting negative grad on chosen and positive grad on rejected.
   - `grpo_advantages`: computes zero-mean group-normalized advantages across $G$ rollouts.
   - `schulman_k3_kl` & `grpo_loss_for_group`: combines clipped policy ratio surrogate with the k3 KL penalty.

2. **`implementations/dpo_grpo_pytorch.py`** (pure PyTorch):
   - `dpo_loss`, `orpo_loss`, and `grpo_loss` operating on batched tensors (`[B]` for DPO/ORPO, `[B, G]` for GRPO) with `loss.backward()` gradient direction assertions.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Common Interview Traps
- **Trap 1: Running DPO or PPO with `beta = 0` or no KL penalty.** Leads directly to reward hacking and degenerate gibberish.
- **Trap 2: Using DPO without SFT first.** DPO assumes $\pi_{\text{ref}}$ is already in-distribution for the task. Always run SFT before DPO (or use ORPO if combining into one stage).
- **Trap 3: Length bias in DPO.** Because sequence log-prob sums over tokens, unnormalized DPO can reward overly verbose responses if chosen answers happen to be longer. Mitigate with length-normalized log-probs (SimPO) or length-balanced preference pairs.
- **Trap 4: GRPO zero-variance batch.** If all $G$ rollouts for a prompt are correct (`[1, 1, 1, 1]`) or all wrong (`[0, 0, 0, 0]`), `R_i - mean(R) == 0` so `A_i = 0` and that prompt produces zero policy gradient. Filter or curriculum-schedule prompts by pass@k difficulty!

### Practice Plan
1. Run the pure-Python DPO & GRPO math verification:
   ```bash
   python 10_llm_finetuning_and_alignment/03_rlhf_dpo_and_grpo/implementations/dpo_grpo_from_scratch.py
   ```
2. Complete the 3 TODOs in `exercises/ex_01_dpo_grpo.py` (`dpo_loss_and_grads`, `grpo_advantages`, `grpo_loss_for_group`).
3. Run the automated verification suite (includes finite-difference gradient checks):
   ```bash
   python 10_llm_finetuning_and_alignment/03_rlhf_dpo_and_grpo/exercises/verify_ex_01.py
   ```
