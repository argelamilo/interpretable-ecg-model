# Interpretable ECG representation with a dynamical generative model

Master's thesis code (University of Basel): *Learning an Interpretable Representation
of ECG Signals Using a Dynamical Generative Model*.

The generator is the dynamical ECG model of McSharry et al. (2003):

```
dx/dt = α x − ω(t) y
dy/dt = α y + ω(t) x
dz/dt = −Σ_{i∈{P,Q,R,S,T}} a_i Δθ_i exp(−Δθ_i² / (2 b_i²)) − (z − z0(t)) / τ
```

with α = 1 − √(x² + y²), θ = atan2(y, x), Δθ_i = (θ − θ_i) wrapped to [−π, π),
ω(t) = 2π / RR(t) and z0(t) = A sin(2π f2 t). τ = 1 s in the paper.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash; PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Run

```bash
pytest                                  # tests
python scripts/inspect_generator.py     # generator figures in results/generator/
```

## Generator

| Setting | Value |
|---|---|
| Integration | fourth-order Runge–Kutta, fixed step Δt = 1/fs, fs = 500 Hz |
| Heart rate | RR process with a two-Gaussian spectrum: f1 = 0.1 Hz, f2 = 0.25 Hz, c1 = c2 = 0.01 Hz, LF/HF = 0.5, 60 ± 5 bpm; or a given RR series |
| Baseline | z0(t) = 0.15 mV · sin(2π · 0.25 Hz · t) |
| Noise | Gaussian, 0.025 mV |
| Amplitude | z multiplied by a fixed factor so that the reference beat spans −0.4 to 1.2 mV |
| Time constant | τ = 1 s, adjustable |

Settings are in `configs/default.yaml`; the reference parameters (Table I) in `configs/mcsharry_reference.yaml`.

## Layout

```
configs/                     settings and Table I parameters
src/ecg_representation/
  config.py                  YAML loading, repo-relative paths
  parameters.py              parameter layout, reference values, constraints
  generator.py               dynamical ECG model
  plots.py                   figures
scripts/inspect_generator.py generator figures
tests/                       pytest tests
stage1/                      synthetic parameter-recovery experiment (Stage 1)
data/, results/              generated output (not tracked by git)
```

## Stage 1

The synthetic experiment (single-beat steady-state generator, 30,000 synthetic beats, VAE) is kept in `stage1/`
with its own configuration `stage1/default.yaml`; its results are in `results/stage1/`. Run its scripts as modules
from the repository root, e.g. `python -m stage1.scripts.evaluate`, and its tests with `pytest stage1/tests`.

## Reference

McSharry, P. E., Clifford, G. D., Tarassenko, L., and Smith, L. A. (2003).
A dynamical model for generating synthetic electrocardiogram signals.
*IEEE Transactions on Biomedical Engineering*, 50(3), 289–294.
doi:10.1109/TBME.2003.808805
