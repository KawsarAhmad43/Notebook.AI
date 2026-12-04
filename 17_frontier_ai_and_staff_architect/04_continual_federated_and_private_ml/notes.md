# 17.04 — Continual Learning (EWC), Federated Learning (FedAvg) & Differential Privacy

## 1. What You Will Learn & Real ML Problem
In production, models don't sit frozen in a lab:
1. **Catastrophic Forgetting:** You fine-tune a deployed model on new Task B data, and overnight its accuracy on old Task A drops from 95% to 40%.
2. **Data Silos:** Five hospitals or 10 million phones want a shared model, but privacy laws (HIPAA/GDPR) forbid uploading raw patient or keyboard data to one server.
3. **Memorization Leaks:** Even if raw data never leaves, gradients or model weights can memorize a single user's SSN or rare sentence unless mathematically protected.

---

## 2. Watch It Break (Three Classic Failures)
1. **Naive Sequential Fine-Tuning:** Updating weights freely on Task B overwrites the exact weights Task A relied on.
2. **Batch-Level Clipping in DP-SGD:**
   ```python
   # BROKEN DP-SGD: clipping the batch average instead of EACH sample!
   avg_grad = mean([grad(x_i) for x_i in batch])
   clipped = clip(avg_grad, C)  # One outlier sample can dominate before averaging!
   ```
   **Why it broke:** Differential privacy requires bounding how much **any single individual** can shift the update — you MUST clip **each sample's gradient `g_i` individually** before averaging and adding Gaussian noise!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Elastic Weight Consolidation (EWC)
Not all weights are equally important for Task A. The diagonal **Fisher Information** `F_i ≈ E[(d log P / d theta_i)^2]` measures how sensitive Task A's loss is to weight `i`:
`L_EWC(theta) = L_B(theta) + (lambda / 2) * sum_i F_i * (theta_i - theta_A,i)^2`
- Large `F_i`: Weight `i` is critical to Task A -> stiff spring pulls it near `theta_A,i`.
- Small `F_i`: Weight `i` is free to adapt for Task B!

### B. Federated Averaging (`FedAvg`)
```text
Server broadcasts w_global ──► Client 1 (local SGD on private D_1) ──► w_1
                           ──► Client 2 (local SGD on private D_2) ──► w_2
                                 │
                                 ▼
              w_global_next = sum_k (n_k / N_total) * w_k
```
- **Non-IID Client Drift:** If Client 1 only has cats and Client 2 only has dogs, running too many local epochs (`E=20`) pulls `w_1` and `w_2` in opposing directions so their average degrades.

### C. Per-Sample DP-SGD
For each micro-sample `i` in batch `B`:
1. Compute per-sample gradient `g_i`.
2. Clip norm: `g_hat_i = g_i * min(1, C / ||g_i||_2)`.
3. Average and add noise: `g_priv = (1/|B|) * (sum_i g_hat_i + N(0, (sigma * C)^2 I))`.

---

## 4. Code Walkthrough (`implementations/`)
- `continual_federated_dp_scratch.py`: Pure-Python runnable demonstrations of (1) Naive fine-tuning forgetting vs EWC retention, (2) FedAvg across Non-IID clients, and (3) Per-sample clipped DP-SGD.

---

## 5. Industry Trade-offs & Interview Traps
- **Trap:** Confusing Federated Learning with Differential Privacy — `FedAvg` keeps raw data on-device, **not** private against gradient inversion attacks; combine `FedAvg + DP-SGD` for formal `(epsilon, delta)` guarantees.
- **Practice:** Run `implementations/continual_federated_dp_scratch.py`, then complete `exercises/ex_01_ewc_fedavg_dpsgd.py` and run `exercises/verify_ex_01.py`.
