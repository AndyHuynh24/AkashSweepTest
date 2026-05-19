# Akash Sweep Test

Tiny MNIST training script for testing AkashTrainer hyperparameter sweeps.

## Hyperparameters

| Flag | Type | Default |
|---|---|---|
| `--lr` | float | 0.01 |
| `--batch-size` | int | 64 |
| `--hidden-dim` | int | 128 |
| `--dropout` | float | 0.2 |
| `--optimizer` | choice (adam/sgd) | adam |
| `--epochs` | int | 2 |

## Recommended sweep config

In AkashTrainer → New Hyperparameter Sweep:

- Base command: `python3 train.py`
- Search space:
  - `--lr` choice: `0.001, 0.01, 0.1`
  - `--batch-size` choice: `32, 128`
  - `--optimizer` choice: `adam, sgd`
- Strategy: Grid (12 runs)
- Parallelism: 3
- Primary metric: `accuracy`

Each run takes ~1 minute on an RTX 4000 Ada.

## Output

Writes `/output/results.json` with:
- `accuracy`, `loss`, `duration_s` (final scalars)
- `loss_curve`, `acc_curve` (per-epoch arrays → render as training curves)
- `hyperparams` (echo of args)

The AkashTrainer container collects everything in `/output` into a new GitHub branch.
