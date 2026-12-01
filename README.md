# Interpretable ECG representation with a dynamical generative model

Master's thesis code (University of Basel): *Learning an Interpretable Representation
of ECG Signals Using a Dynamical Generative Model*. Stage 1: recovery of known generator
parameters from synthetic ECG beats.

The generator is the dynamical ECG model of McSharry et al. (2003):

```
dx/dt = α x − ω y
dy/dt = α y + ω x
dz/dt = −Σ_{i∈{P,Q,R,S,T}} a_i Δθ_i exp(−Δθ_i² / (2 b_i²)) − (z − z0)
```

with α = 1 − √(x² + y²), θ = atan2(y, x) and Δθ_i = (θ − θ_i) wrapped to [−π, π).
A variational autoencoder maps a beat to the 15 parameters (θ_i, a_i, b_i); its decoder is
the fixed generator.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash; PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Run

```bash
pytest                                  # tests
python scripts/generate_dataset.py      # the synthetic dataset, generated once
python scripts/dataset_figures.py       # dataset figures and sampling ranges
python scripts/verify_generator.py      # generator figures and verification table
python scripts/train.py --seed 0        # train the VAE (repeat for seeds 1 and 2)
python scripts/evaluate.py              # parameter recovery on the test split
python scripts/one_at_a_time.py         # recovery with one parameter varied at a time
python scripts/refine.py                # decoder refinement of the first test beats
```

Add `--model ae` to `train.py`, `evaluate.py`, `one_at_a_time.py` and `refine.py` for the plain autoencoder. The default is the VAE.

| Step | Output |
|---|---|
| `generate_dataset.py` | `data/synthetic/dataset.npz`: 30,000 beats, true parameters, RR, train/validation/test split (70 / 15 / 15 %) |
| `dataset_figures.py` | `results/dataset/`: random beats per split, parameter histograms, sampling ranges |
| `verify_generator.py` | `results/generator/`: reference beat, parameter sweeps, effect of RR, Table I timing, verification table |
| `train.py` | `results/<model>/runs/seed_<n>/`: checkpoint, run configuration, training history |
| `evaluate.py` | `results/<model>/tables/` and `figures/`: per-parameter metrics per seed and averaged, reconstruction RMSE, recovery and reconstruction figures |
| `one_at_a_time.py` | `data/synthetic/one_at_a_time_test.npz` (shared by both models), `results/<model>/tables/recovery_table.csv`, `figures/one_at_a_time_scatter.png` |
| `refine.py` | `results/<model>/tables/` and `figures/refinement.png`: parameter error of the encoder output and after refining it through the decoder |

The dataset is generated once. Training, evaluation and refinement only read it and never sample parameters or generate beats.

Settings are in `configs/default.yaml`:

| Setting | Value |
|---|---|
| Reference parameters | Table I of McSharry et al. (2003), `configs/mcsharry_reference.yaml` |
| Sampling | all 15 parameters independent and uniform: θ_i ± 0.1 rad, a_i and b_i ± 20 %; positive widths, wave order and signs of a_i guaranteed |
| Heart rate | RR of every beat uniform in 0.6–1.3 s (ω = 2π / RR), z0 = 0 |
| Beats | 512 samples on θ ∈ [−π, π), model units |
| Generator | periodic steady state of the three equations, computed with an FFT; it is used for the dataset and as the decoder |
| Dataset | 30,000 beats, split 70 / 15 / 15 % |
| VAE | CNN encoder with RR as side input; prior standard logistic per parameter (equivalent to the uniform sampling); Gaussian likelihood σ = 0.0001 |

The decoder is checked in the tests against an RK4 solution of the z equation with the analytic limit-cycle phase (r = 1, θ = ωt). That test does not integrate x and y; an earlier comparison that integrated all three equations is in `results/generator/full_xyz_check.csv`.

## Layout

```
configs/
  default.yaml               settings
  mcsharry_reference.yaml    reference parameters (Table I)
src/ecg_representation/
  config.py                  YAML loading, repo-relative paths
  parameters.py              parameter layout, reference values, constraints
  generator.py               dynamical model: steady-state decoder
  sampling.py                sampling ranges, joint and RR sampling
  dataset.py                 synthetic dataset
  model.py                   VAE and plain autoencoder (encoder, latent mapping, generator decoder)
  training.py                training loop
  evaluation.py              parameter-recovery metrics, decoder refinement
  plots.py                   figures
scripts/                     generate_dataset, dataset_figures, verify_generator, train, evaluate, one_at_a_time, refine
tests/                       pytest tests
data/, results/              generated output (not tracked by git)
```

## Reference

McSharry, P. E., Clifford, G. D., Tarassenko, L., and Smith, L. A. (2003).
A dynamical model for generating synthetic electrocardiogram signals.
*IEEE Transactions on Biomedical Engineering*, 50(3), 289–294.
doi:10.1109/TBME.2003.808805
