# 00.01 — Reproducible Environments, Configs & Experiment Science

## What You Are Learning Today (In Plain English)
Imagine you train a model today and get **89% accuracy**. You change nothing, run the exact same script tomorrow, and get **76% accuracy** — or worse, your bug disappears when you try to debug it.

In normal software, `f(x)` gives the same answer every time. In Machine Learning, hidden randomness and unrecorded settings silently change your results. Today you will learn **how real AI/ML teams lock down every experiment** so any run can be repeated bit-for-bit and traced back to the exact code and hyperparameters that produced it.

---

## 1. Watch It Break First
Look at three tiny mistakes beginners make every day:

```python
# Mistake 1: Unsorted set -> class IDs can scramble between Python runs!
labels = {"fraud", "legit", "review"}
vocab = {name: i for i, name in enumerate(labels)}
# Run 1 might give: {"fraud": 0, "legit": 1, "review": 2}
# Run 2 in a new terminal might give: {"review": 0, "fraud": 1, "legit": 2}

# Mistake 2: Seeding only one library
import random, numpy as np
random.seed(42)
# np.random.randn(3) is STILL random every time you run!

# Mistake 3: Hardcoded hyperparameters inside code
lr = 0.0003  # Someone edits this to 0.001, forgets, and loses the 0.0003 run
```

When you run a real ML pipeline, **all of these break silently** — no error message, just wrong or unrepeatable numbers.

---

## 2. The 4 Pillars of Reproducible ML Engineering

### Pillar A: Separate Config from Code + Fingerprint It
Instead of scattering `lr = 3e-4` or `batch_size = 16` across your script, put all settings in one frozen Python `@dataclass`:

```text
ExperimentConfig (frozen dataclass)
   ├── sort_keys=True JSON  ──►  SHA-256[:12]  = "1ac9318787b6"  (unique run ID)
   ├── git commit + dirty?  ──►  "a9f3c12 (clean)"              (exact code version)
   └── seed = 42            ──►  locks all random generators
```

Why `sort_keys=True` when hashing?
Because `{"lr": 0.001, "seed": 42}` and `{"seed": 42, "lr": 0.001}` are the **exact same experiment**. Sorting the dictionary keys before hashing guarantees they produce the **exact same ID**.

### Pillar B: Seed Every Random Stream (Not Just One)
In Python ML projects, **four separate random number generators** exist at the same time:
1. Python's built-in `random`
2. `numpy.random`
3. `torch` (CPU and GPU CUDA)
4. Parallel data-loading workers (`DataLoader(num_workers=4)`)

If you only seed #1 or #3, the others still generate different numbers!
And for parallel workers (#4): if 4 workers copy the parent process's random state, all 4 workers will generate the **exact same random data augmentations**. You fix that by giving each worker a unique deterministic seed derived from `(base_seed, worker_id)`.

### Pillar C: Why GPUs Can Still Vary Slightly (Speed vs. Exactness)
Even after seeding everything, GPUs run thousands of math threads in parallel. Floating-point addition on computers is not strictly associative (`(a + b) + c` can differ in the 7th decimal place from `a + (b + c)`).
- **Strict Deterministic Mode** (`torch.use_deterministic_algorithms(True)`): Forces the GPU to execute in a fixed order. **~10%–25% slower**, used for debugging NaNs, CI tests, and final paper verification.
- **Seeded Fast Mode**: Seeds all RNGs but allows fastest GPU parallel kernels. Used during multi-day pretraining runs where tiny trailing-bit differences don't matter.

### Pillar D: Pin Your Environment & Log a Manifest
- Always isolate each project in a virtual environment (`.venv` via `uv` or `python -m venv .venv`) so upgrading a package for Project B doesn't silently break Project A.
- Before training starts, save a `manifest.json` containing: `config_hash`, full `config`, `git_sha`, `dirty` flag (whether uncommitted edits exist), and `seed`.

---

## 3. Walkthrough of `implementations/repro_runner.py`
Open the **Implementations** tab above to read the full file. Here is what each part does:
1. `ExperimentConfig`: A `frozen=True` dataclass (cannot be accidentally mutated mid-run) with `.config_hash()` that turns the config into a 12-character SHA-256 fingerprint.
2. `get_git_state()`: Runs `git rev-parse HEAD` and `git status --porcelain` so you know both the commit ID and whether you had unsaved changes.
3. `seed_everything(seed, deterministic)`: Seeds `random`, plus `numpy` and `torch` automatically if they are installed in your environment.
4. `derive_worker_seed(base_seed, worker_id)`: Uses `hashlib.blake2b` to turn `(42, 0)`, `(42, 1)`, `(42, 2)` into completely distinct, repeatable 32-bit integers.
5. `run_stub(cfg)`: Sorts `set(raw_labels)` before assigning class IDs (`0, 1, 2`), generates deterministic random weights and inputs, multiplies them (`x @ weights`), and prints the full run manifest. Running it twice asserts `out1 == out2` (bit-identical!).

---

## 4. How to Run & Practice Right Now

1. **Run the reference implementation** in your terminal (inside `d:\Learning\AIML`):
   ```powershell
   python 00_engineering_gpu_foundation/01_reproducible_setup/implementations/repro_runner.py
   ```
   You should see the JSON manifest and `PASS: Bit-identical reproducible execution verified.`

2. **Solve Exercise `00.1.1`:**
   Open `00_engineering_gpu_foundation/01_reproducible_setup/exercises/ex_01_deterministic_runner.py` (you can preview both files in the **Exercises** tab). Fill in the three functions using the step-by-step hints inside the file, then test your solution with:
   ```powershell
   python 00_engineering_gpu_foundation/01_reproducible_setup/exercises/verify_ex_01.py
   ```
   When it prints `ALL CHECKS PASSED for Exercise 00.1.1!`, check the exercise box and click **Mark Topic Completed** above!
