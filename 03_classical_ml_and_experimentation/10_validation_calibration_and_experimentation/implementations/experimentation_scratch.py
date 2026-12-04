"""
03.10 - Validation, Calibration, A/B Testing (CUPED) & Bandits (From Scratch)
=============================================================================
Zero-dependency pure Python implementation of:
1. CV Splitters: StratifiedKFold, GroupKFold, PurgedTimeSeriesSplit.
2. Ranking Metrics: roc_auc_score and pr_auc_score (Average Precision).
3. Calibration: expected_calibration_error (ECE) and PlattScaler (logistic fit).
4. Online A/B Testing: cuped_ab_test (variance reduction via pre-experiment covariate).
5. Multi-Armed Bandits: UCB1Bandit and ThompsonSamplingBandit (10,000-round sim).

Run:
    python implementations/experimentation_scratch.py
"""

import math
import random


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


# ---------------------------------------------------------------------------
# 1. Cross-Validation Splitters
# ---------------------------------------------------------------------------

def stratified_kfold(y, n_splits=5, seed=42):
    rng = random.Random(seed)
    by_class = {}
    for idx, lbl in enumerate(y):
        by_class.setdefault(lbl, []).append(idx)
    folds = [[] for _ in range(n_splits)]
    for idxs in by_class.values():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        for pos, idx in enumerate(shuffled):
            folds[pos % n_splits].append(idx)
    splits = []
    all_set = set(range(len(y)))
    for f in range(n_splits):
        val_idx = sorted(folds[f])
        train_idx = sorted(all_set - set(val_idx))
        splits.append((train_idx, val_idx))
    return splits


def group_kfold(groups, n_splits=5):
    """Ensures all rows sharing the same group_id stay in the same fold (no leakage)."""
    group_to_indices = {}
    for idx, g in enumerate(groups):
        group_to_indices.setdefault(g, []).append(idx)
    # Greedy load-balancing by group size
    sorted_groups = sorted(group_to_indices.values(), key=len, reverse=True)
    folds = [[] for _ in range(n_splits)]
    for g_idxs in sorted_groups:
        smallest_fold = min(range(n_splits), key=lambda f: len(folds[f]))
        folds[smallest_fold].extend(g_idxs)
    splits = []
    all_set = set(range(len(groups)))
    for f in range(n_splits):
        val_idx = sorted(folds[f])
        train_idx = sorted(all_set - set(val_idx))
        splits.append((train_idx, val_idx))
    return splits


def purged_timeseries_split(n_samples, n_splits=4, embargo=2):
    """Expanding window split with an embargo gap between train end and val start."""
    fold_size = n_samples // (n_splits + 1)
    splits = []
    for k in range(1, n_splits + 1):
        val_start = k * fold_size
        val_end = val_start + fold_size if k < n_splits else n_samples
        train_end = max(0, val_start - embargo)
        splits.append((list(range(0, train_end)), list(range(val_start, val_end))))
    return splits


# ---------------------------------------------------------------------------
# 2. ROC-AUC vs PR-AUC
# ---------------------------------------------------------------------------

def roc_auc_score(y_true, y_scores):
    pos = [s for y, s in zip(y_true, y_scores) if y == 1]
    neg = [s for y, s in zip(y_true, y_scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def pr_auc_score(y_true, y_scores):
    """Step-wise Average Precision (area under Precision-Recall curve)."""
    total_pos = sum(y_true)
    if total_pos == 0:
        return 0.0
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    ap = 0.0
    for rank, (_, y) in enumerate(paired, start=1):
        if y == 1:
            tp += 1
            ap += tp / rank
    return ap / total_pos


# ---------------------------------------------------------------------------
# 3. Probability Calibration: ECE & Platt Scaling
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true, y_probs, n_bins=10):
    """ECE = sum_m (|B_m| / N) * |acc(B_m) - conf(B_m)|."""
    n = len(y_true)
    bins = [[] for _ in range(n_bins)]
    for yt, p in zip(y_true, y_probs):
        b = min(int(p * n_bins), n_bins - 1)
        bins[b].append((yt, p))
    ece = 0.0
    for b_items in bins:
        if not b_items:
            continue
        acc = sum(yt for yt, _ in b_items) / len(b_items)
        conf = sum(p for _, p in b_items) / len(b_items)
        ece += (len(b_items) / n) * abs(acc - conf)
    return ece


class PlattScaler:
    """Fits P(y=1 | z) = sigmoid(a * z + b) via gradient descent on log-loss."""

    def __init__(self, lr=0.1, epochs=400):
        self.lr = lr
        self.epochs = epochs
        self.a = 1.0
        self.b = 0.0

    def fit(self, logits, y_true):
        n = len(y_true)
        self.a = 1.0
        self.b = 0.0
        for _ in range(self.epochs):
            ga, gb = 0.0, 0.0
            for z, yt in zip(logits, y_true):
                p = sigmoid(self.a * z + self.b)
                err = p - yt
                ga += err * z
                gb += err
            self.a -= self.lr * (ga / n)
            self.b -= self.lr * (gb / n)
        return self

    def predict_proba(self, logits):
        return [sigmoid(self.a * z + self.b) for z in logits]


# ---------------------------------------------------------------------------
# 4. Online A/B Testing with CUPED Variance Reduction
# ---------------------------------------------------------------------------

def cuped_ab_test(y_ctrl, x_ctrl, y_trt, x_trt):
    """
    CUPED: Y_cuped = Y - theta * (X - mean(X_all))
    where theta = Cov(Y, X) / Var(X) computed on pooled data.
    Returns dict with raw vs CUPED standard error and z-statistic.
    """
    y_all = y_ctrl + y_trt
    x_all = x_ctrl + x_trt
    mean_y = sum(y_all) / len(y_all)
    mean_x = sum(x_all) / len(x_all)

    cov_xy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x_all, y_all)) / len(x_all)
    var_x = sum((xi - mean_x) ** 2 for xi in x_all) / len(x_all)
    theta = cov_xy / var_x if var_x > 1e-12 else 0.0

    yc_cuped = [y - theta * (x - mean_x) for y, x in zip(y_ctrl, x_ctrl)]
    yt_cuped = [y - theta * (x - mean_x) for y, x in zip(y_trt, x_trt)]

    def stats(a, b):
        ma = sum(a) / len(a)
        mb = sum(b) / len(b)
        va = sum((v - ma) ** 2 for v in a) / (len(a) - 1)
        vb = sum((v - mb) ** 2 for v in b) / (len(b) - 1)
        se = math.sqrt(va / len(a) + vb / len(b))
        z = (mb - ma) / se if se > 0 else 0.0
        return mb - ma, se, z

    raw_diff, raw_se, raw_z = stats(y_ctrl, y_trt)
    cup_diff, cup_se, cup_z = stats(yc_cuped, yt_cuped)
    var_reduction = 1.0 - (cup_se ** 2) / (raw_se ** 2) if raw_se > 0 else 0.0
    return {
        "theta": theta,
        "raw_diff": raw_diff,
        "raw_se": raw_se,
        "raw_z": raw_z,
        "cuped_diff": cup_diff,
        "cuped_se": cup_se,
        "cuped_z": cup_z,
        "variance_reduction": var_reduction,
    }


# ---------------------------------------------------------------------------
# 5. Multi-Armed Bandits: UCB1 vs Thompson Sampling
# ---------------------------------------------------------------------------

class UCB1Bandit:
    """Upper Confidence Bound: argmax_a (mu_hat_a + c * sqrt(ln(t) / N_a))."""

    def __init__(self, n_arms, c=1.414):
        self.n_arms = n_arms
        self.c = c
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms
        self.t = 0

    def select_arm(self):
        self.t += 1
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a
        return max(
            range(self.n_arms),
            key=lambda a: self.values[a] + self.c * math.sqrt(math.log(self.t) / self.counts[a]),
        )

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class ThompsonSamplingBandit:
    """Beta-Bernoulli Thompson Sampling: samples theta_a ~ Beta(alpha_a, beta_a)."""

    def __init__(self, n_arms, seed=42):
        self.n_arms = n_arms
        self.alpha = [1.0] * n_arms
        self.beta = [1.0] * n_arms
        self.rng = random.Random(seed)

    def select_arm(self):
        samples = [self.rng.betavariate(self.alpha[a], self.beta[a]) for a in range(self.n_arms)]
        return max(range(self.n_arms), key=lambda a: samples[a])

    def update(self, arm, reward):
        if reward > 0:
            self.alpha[arm] += 1.0
        else:
            self.beta[arm] += 1.0


def simulate_bandit(bandit, true_probs, n_rounds=10000, seed=42):
    rng = random.Random(seed)
    best_p = max(true_probs)
    total_regret = 0.0
    for _ in range(n_rounds):
        arm = bandit.select_arm()
        reward = 1.0 if rng.random() < true_probs[arm] else 0.0
        bandit.update(arm, reward)
        total_regret += best_p - true_probs[arm]
    return total_regret


if __name__ == "__main__":
    # 1. Imbalanced Fraud Metrics: ROC-AUC vs PR-AUC
    rng = random.Random(42)
    y_imbal = [1] * 10 + [0] * 990
    scores_imbal = [rng.uniform(0.6, 1.0) for _ in range(10)] + [rng.uniform(0.0, 0.7) for _ in range(990)]
    print(f"[Imbalanced 1%] ROC-AUC: {roc_auc_score(y_imbal, scores_imbal):.4f} | "
          f"PR-AUC: {pr_auc_score(y_imbal, scores_imbal):.4f}")

    # 2. Calibration: Overconfident logits -> Platt Scaling
    logits = [rng.gauss(0.0, 2.0) for _ in range(400)]
    y_cal = [1 if rng.random() < sigmoid(0.5 * z - 0.3) else 0 for z in logits]
    raw_probs = [sigmoid(z) for z in logits]
    platt = PlattScaler(lr=0.2, epochs=400).fit(logits[:250], y_cal[:250])
    cal_probs = platt.predict_proba(logits[250:])
    print(f"[Calibration] Uncalibrated ECE: {expected_calibration_error(y_cal[250:], raw_probs[250:]):.4f} -> "
          f"Platt ECE: {expected_calibration_error(y_cal[250:], cal_probs):.4f}")

    # 3. CUPED A/B Test Simulation
    x_c = [rng.gauss(50, 10) for _ in range(500)]
    y_c = [x + rng.gauss(0, 3) for x in x_c]
    x_t = [rng.gauss(50, 10) for _ in range(500)]
    y_t = [x + 1.2 + rng.gauss(0, 3) for x in x_t]  # true lift = +1.2
    res = cuped_ab_test(y_c, x_c, y_t, x_t)
    print(f"[CUPED A/B] Raw SE: {res['raw_se']:.3f} (z={res['raw_z']:.2f}) -> "
          f"CUPED SE: {res['cuped_se']:.3f} (z={res['cuped_z']:.2f}) | "
          f"Var Reduction: {res['variance_reduction']:.1%}")

    # 4. Bandits (10,000 rounds)
    true_probs = [0.05, 0.12, 0.18, 0.08]
    r_ucb = simulate_bandit(UCB1Bandit(4), true_probs, n_rounds=10000, seed=1)
    r_ts = simulate_bandit(ThompsonSamplingBandit(4, seed=42), true_probs, n_rounds=10000, seed=1)
    print(f"[Bandits 10k rounds] UCB1 Regret: {r_ucb:.1f} | Thompson Sampling Regret: {r_ts:.1f}")
