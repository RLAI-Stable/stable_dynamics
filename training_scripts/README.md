# Training Scripts

Training orchestration scripts for the stable dynamics project.

## Mountain Car

### Key finding

The true mechanical energy is **not** a valid Lyapunov function for controlled Mountain Car.
The stability correction enforces V-decrease, but the car must *increase* energy to climb the hill and reach the goal.
Using the true energy as V forces the model to predict energy-decreasing dynamics — the car gets stuck in the valley.

A learned V (ICNN) avoids this: it finds a function whose shape is compatible with both the stability projection and the actual control task. Its gradients are also ~100-1000x larger than true energy gradients, keeping the `1/||∇V||²` correction well-conditioned.

### Running the comparison

```bash
./train_mountaincar_compare_all <experiment_id> [epochs] [learning_rate]

# Example: 100 epochs, default LR
./train_mountaincar_compare_all myexp 100 0.001
```

This trains all four variants, evaluates them with a pre-trained SAC policy, and generates an HTML report in `mountaincar-cache/results/`.

### Scripts

| Script | What it trains |
|--------|---------------|
| `train_mountaincar_baseline` | Unconstrained NN (no stability) |
| `train_mountaincar_stable` | Stable dynamics with learned V (ICNN) |
| `train_mountaincar_stable_perfectV` | Stable dynamics with true energy as V |
| `train_mountaincar_stable_perfectV_scaled` | Same, with energy scaled 280x |
| `train_mountaincar_compare_all` | Runs all four + generates comparison report |

### Evaluation

Each script auto-runs `mountaincar_error.py` after training if a SAC policy exists at `mountaincar-cache/sac/`. Evaluation produces:
- Open-loop rollout (replay ground-truth actions through the model)
- Closed-loop rollout (SAC policy queries model states)
- Goal-reached detection (position >= 0.45)
- Phase-space and trajectory plots

### Prerequisites

A pre-trained SAC policy at `mountaincar-cache/sac/MountainCarContinuous-v0_1/MountainCarContinuous-v0.zip`. Train one with `stable-baselines3` / `rl-zoo3` on `MountainCarContinuous-v0`.

---

## Pendulum

### Scripts

| Script | What it trains |
|--------|---------------|
| `train_many` | Hyperparameter sweeps (PSD-REHU) |
| `train_many_known` | With known energy function |
| `train_many_noisyV` | With noisy energy function |
| `train_pendulum_stable` | Core stable pendulum training |
| `train_pendulum_stable_knownV` | With known V |
| `train_pendulum_stable_twophase` | Two-phase (freeze V, then joint) |
| `train_pendulum_simple` | Unconstrained baseline |
| `train_one_stable` | Single stable run |
| `train_one_stable_known` | Single run with known energy |
| `train_one_stable_noisy` | Single run with noisy V |
| `train_one_stable_fullRandom` | Single run with random V |
| `train_one_stable_twophase` | Single two-phase run |

---

## Conventions

All scripts are run from this directory. They reference `../train.py` and `../.colorize` via relative paths. Outputs go to `experiments/<name>/` and logs to `runs/`.
