"""Milestone 1: verify the phase-domain generator before any training.

What this script does
---------------------
1. Generates the beat for the reference parameters (McSharry et al. 2003, Table I).
2. Checks numerically that it has a plausible PQRST shape:
   P, R, T are local maxima and Q, S local minima near their event angles,
   R is the global maximum, and the extrema appear in the order P < Q < R < S < T.
3. Varies each of the 15 parameters one at a time (all others at reference)
   and reports how the waveform extremum near that wave moves.
4. Saves thesis-ready figures (PDF + PNG) and a JSON summary.

The sweep ranges here are for *inspection only*; the sampling ranges used to
build datasets are configured separately in Milestone 2.

Usage
-----
    python scripts/verify_generator.py
    python scripts/verify_generator.py --a-rel 0.3 --b-rel 0.3 --theta-abs 0.15 --steps 7
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from ecg_representation.config import load_yaml, resolve_path
from ecg_representation.generator import (
    PARAMETER_NAMES,
    WAVES,
    check_reference_signs,
    component_waveforms,
    generate_beat,
    load_reference_parameters,
    parameter_index,
    peak_amplitude,
    phase_grid,
    unpack_parameters,
    validate_parameters,
    wrap_phase,
)
from ecg_representation.visualization import (
    apply_style,
    plot_group_overview,
    plot_parameter_sweeps,
    plot_reference_beat,
    save_figure,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="results/generator_verification")
    p.add_argument("--a-rel", type=float, default=0.20, help="relative sweep range for a_i (0.2 = ±20%%)")
    p.add_argument("--b-rel", type=float, default=0.20, help="relative sweep range for b_i (0.2 = ±20%%)")
    p.add_argument("--theta-abs", type=float, default=0.10, help="additive sweep range for theta_i in rad")
    p.add_argument("--steps", type=int, default=5, help="number of sweep values per parameter (odd includes reference)")
    p.add_argument("--show", action="store_true", help="also open the figures interactively")
    return p.parse_args()


def local_extremum(phase: np.ndarray, beat: np.ndarray, theta_i: float, b_i: float, sign: float) -> tuple[float, float]:
    """Location and value of the max (sign>0) or min (sign<0) of ``beat`` within theta_i ± 1.5 b_i."""
    window = np.abs(wrap_phase(torch.from_numpy(phase - theta_i)).numpy()) <= 1.5 * b_i
    idx = np.flatnonzero(window)
    k = idx[np.argmax(beat[idx])] if sign > 0 else idx[np.argmin(beat[idx])]
    return float(phase[k]), float(beat[k])


def is_strict_local_extremum(beat: np.ndarray, k: int, sign: float) -> bool:
    n = len(beat)
    left, right = beat[(k - 1) % n], beat[(k + 1) % n]
    return bool(beat[k] > left and beat[k] > right) if sign > 0 else bool(beat[k] < left and beat[k] < right)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)["generator"]
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = load_reference_parameters(cfg["reference_parameters"])
    omega = 2.0 * math.pi / float(cfg["rr_interval_s"])
    z0 = float(cfg["z0"])
    n = int(cfg["n_samples"])
    dtype = torch.float64  # verification in double precision

    phase = phase_grid(n, dtype=dtype)
    z_ref = ref.as_vector(dtype)
    validate_parameters(z_ref)
    check_reference_signs(z_ref, ref)

    beat = generate_beat(z_ref, phase, omega, z0)
    comps = component_waveforms(z_ref, phase, omega)
    ph, bt = phase.numpy(), beat.numpy()
    theta, a, b = (t.numpy() for t in unpack_parameters(z_ref))
    peaks = peak_amplitude(*(torch.from_numpy(x) for x in (a, b)), omega).numpy()

    # ------------------------------------------------------------------ reference checks
    print(f"Reference parameters: {ref.source}")
    print(f"omega = 2*pi/{cfg['rr_interval_s']} s = {omega:.4f} rad/s, z0 = {z0}, N = {n} samples\n")
    header = f"{'wave':<5}{'theta_i':>9}{'a_i':>8}{'b_i':>7}{'a b^2/w':>11}{'extremum @':>12}{'(s)':>8}{'value':>11}{'strict?':>9}"
    print(header)
    print("-" * len(header))
    checks: dict[str, bool] = {}
    extrema = {}
    for i, w in enumerate(WAVES):
        sign = math.copysign(1.0, a[i])
        loc, val = local_extremum(ph, bt, theta[i], b[i], sign)
        k = int(np.argmin(np.abs(ph - loc)))
        strict = is_strict_local_extremum(bt, k, sign)
        extrema[w] = {"phase_rad": loc, "time_s": loc / omega, "value": val, "analytic_peak": float(peaks[i])}
        checks[f"{w}_is_local_{'max' if sign > 0 else 'min'}"] = strict
        print(f"{w:<5}{theta[i]:>9.4f}{a[i]:>8.2f}{b[i]:>7.3f}{peaks[i]:>11.5f}{loc:>12.4f}{loc / omega:>8.4f}{val:>11.5f}{str(strict):>9}")

    checks["R_is_global_max"] = bool(np.argmax(bt) == np.argmin(np.abs(ph - extrema["R"]["phase_rad"])))
    checks["Q_S_below_baseline"] = extrema["Q"]["value"] < z0 and extrema["S"]["value"] < z0
    checks["P_T_above_baseline"] = extrema["P"]["value"] > z0 and extrema["T"]["value"] > z0
    locs = [extrema[w]["phase_rad"] for w in WAVES]
    checks["extrema_ordered_PQRST"] = bool(np.all(np.diff(locs) > 0))
    checks["beat_is_periodic"] = bool(abs(bt[0] - generate_beat(z_ref, phase.new_tensor([math.pi]), omega, z0).item()) < 1e-9)
    print("\nPlausibility checks:")
    for k_, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k_}")

    # ------------------------------------------------------------------ one-at-a-time sweeps
    offsets = np.linspace(-1.0, 1.0, args.steps)
    ranges = {"theta": args.theta_abs, "a": args.a_rel, "b": args.b_rel}
    sweeps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sweep_report = {}
    print("\nOne-at-a-time variation (extremum near the varied wave, at the two extreme settings):")
    print(f"{'param':<9}{'value range':>22}{'extremum loc (rad)':>24}{'extremum value':>26}{'valid':>7}")
    for name in PARAMETER_NAMES:
        group, w = name.split("_")
        i, j = WAVES.index(w), parameter_index(name)
        zs = z_ref.repeat(len(offsets), 1)
        if group == "theta":
            zs[:, j] = z_ref[j] + ranges[group] * torch.from_numpy(offsets)
        else:
            zs[:, j] = z_ref[j] * (1.0 + ranges[group] * torch.from_numpy(offsets))
        try:
            validate_parameters(zs)
            valid = True
        except ValueError as err:
            valid = False
            print(f"  {name}: sweep leaves admissible set ({err}); not plotted.")
        if not valid:
            continue
        beats = generate_beat(zs, phase, omega, z0).numpy()
        sweeps[name] = (offsets, beats)
        sign = math.copysign(1.0, a[i])
        lo = local_extremum(ph, beats[0], float(zs[0, i]), float(zs[0, 10 + i]), sign)
        hi = local_extremum(ph, beats[-1], float(zs[-1, i]), float(zs[-1, 10 + i]), sign)
        sweep_report[name] = {
            "values": zs[:, j].tolist(),
            "extremum_low": {"phase_rad": lo[0], "value": lo[1]},
            "extremum_high": {"phase_rad": hi[0], "value": hi[1]},
        }
        print(f"{name:<9}{zs[0, j].item():>10.4f} ..{zs[-1, j].item():>9.4f}"
              f"{lo[0]:>12.4f} ->{hi[0]:>8.4f}{lo[1]:>13.5f} ->{hi[1]:>9.5f}{'yes':>7}")

    # ------------------------------------------------------------------ figures
    apply_style()
    written = []
    fig = plot_reference_beat(ph, bt, comps.numpy(), omega, theta, title="Reference beat, McSharry et al. (2003) Table I")
    written += save_figure(fig, out_dir / "reference_beat")
    if len(sweeps) == len(PARAMETER_NAMES):
        labels = {"theta": f"±{args.theta_abs:g} rad", "a": f"±{100 * args.a_rel:g} %", "b": f"±{100 * args.b_rel:g} %"}
        fig = plot_parameter_sweeps(ph, omega, bt, sweeps, labels, theta, b)
        written += save_figure(fig, out_dir / "parameter_sweeps")
        for group in ("theta", "a", "b"):
            fig = plot_group_overview(ph, omega, bt, sweeps, group, labels[group])
            written += save_figure(fig, out_dir / f"sweep_overview_{group}")
    else:
        print("\nSome sweeps left the admissible set; sweep figures skipped. Reduce the ranges.")

    summary = {
        "config": args.config,
        "reference_source": ref.source,
        "omega_rad_per_s": omega,
        "z0": z0,
        "n_samples": n,
        "sweep_ranges": ranges,
        "sweep_steps": args.steps,
        "reference_extrema": extrema,
        "checks": checks,
        "sweeps": sweep_report,
    }
    with open(out_dir / "verification_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    written.append(out_dir / "verification_summary.json")
    print("\nWritten:")
    for p in written:
        print(f"  {p}")
    if args.show:
        plt.show()
    if not all(checks.values()):
        raise SystemExit("Some plausibility checks FAILED - see above.")


if __name__ == "__main__":
    main()
