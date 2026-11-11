# Interpretable ECG representation with a dynamical generative model

Master's thesis code (University of Basel): *Learning an Interpretable Representation
of ECG Signals Using a Dynamical Generative Model*.

An encoder maps an ECG beat to a distribution over the parameters of the
McSharry et al. (2003) dynamical ECG model; the model itself, implemented in
its phase-domain form, is the **fixed, differentiable decoder**. Only the
encoder is trained.

## Status

| Milestone | Content | State |
|---|---|---|
| 1 | Phase-domain generator, reference parameters, tests, verification figures | done |
| 2 | Parameter sampler (one-at-a-time / joint), synthetic datasets | not started |
| 3 | Probabilistic CNN encoder, ELBO training, parameter-recovery evaluation | not started |

Scope is Stage 1 (synthetic parameter recovery) only.

## Setup (Windows PowerShell)

```powershell
cd C:\path\to\interpretable-ecg-model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

(macOS/Linux: `source .venv/bin/activate`.)

**Windows note:** torch 2.15 failed to import on the development machine
(`WinError 126 ... shm.dll`) with the installed MSVC runtime 14.38; torch 2.7.1
works. Either `pip install "torch==2.7.1"` or update the
[Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

The default `pip install torch`
on Windows is the CPU build; for GPU training later, install the CUDA build
from <https://pytorch.org/get-started/locally/> first.

## Usage

```powershell
pytest                                   # run all unit tests
python scripts/verify_generator.py       # reference beat + one-at-a-time sweeps
python scripts/verify_generator.py --a-rel 0.3 --b-rel 0.3 --theta-abs 0.15 --steps 7 --show
```

Figures (PDF for LaTeX, PNG for viewing) and a JSON summary are written to
`results/generator_verification/`.

## The generator (report Sec. 4.2, Eq. 6)

```
z(θ) = z0 + Σ_{i∈{P,Q,R,S,T}} (a_i b_i² / ω) · exp(−Δθ_i² / (2 b_i²)),
Δθ_i = (θ − θ_i) wrapped to [−π, π)
```

obtained from the McSharry ODE by dropping the relaxation term −(z − z0) and
taking ω constant (dz/dθ = ż/ω, integrated in closed form).

* **Parameter vector** (length 15, grouped by type):
  `[θ_P..θ_T, a_P..a_T, b_P..b_T]`. ω and z0 are separate inputs.
* **Admissible set:** b_i > 0; −π ≤ θ_i < π; θ_P < θ_Q < θ_R < θ_S < θ_T.
  Keeping the reference signs of a_i is an experiment-level constraint
  (`check_reference_signs`).
* **Phase grid:** N equispaced points on [−π, π), R at θ = 0; time t = θ/ω.
* **Units:** model units, no rescaling to mV (unlike ECGSYN's output scaling).
* Reference values: `configs/mcsharry_reference.yaml`, verbatim from Table I of
  McSharry et al. (2003).

## Layout

```
configs/                 YAML configs (reference parameters, defaults)
src/ecg_representation/
  config.py              YAML loading, repo-relative paths
  generator/             parameters.py (layout, reference, constraints), dynamical_ecg.py (Eq. 6)
  visualization/         thesis figures
  data/ models/ training/ evaluation/   (Milestones 2-3)
scripts/                 command-line entry points
tests/                   pytest unit tests
data/generated/          synthetic datasets (not tracked; regenerable)
results/                 figures and metrics (not tracked)
```

## Reference

McSharry, P. E., Clifford, G. D., Tarassenko, L., and Smith, L. A. (2003).
A dynamical model for generating synthetic electrocardiogram signals.
*IEEE Transactions on Biomedical Engineering*, 50(3), 289–294.
doi:10.1109/TBME.2003.808805
