"""Generator checks: reference beat, parameter sweeps, Table I timing, effect of RR and the verification table."""

from __future__ import annotations

import argparse
import csv
import math
import sys

import torch

from ecg_representation.config import REPO_ROOT, load_yaml, resolve_path, save_csv
from ecg_representation.generator import generate_beat, phase_grid, wave_extrema
from ecg_representation.parameters import PARAMETER_NAMES, WAVES, load_reference_parameters, unpack_parameters
from ecg_representation.plots import (
    apply_style,
    plot_parameter_sweeps,
    plot_reference_beat,
    plot_rr_effect,
    save_figure,
)
from ecg_representation.sampling import box_from_config, sample_joint

sys.path.insert(0, str(REPO_ROOT / "tests"))
from test_generator import N, OMEGA, _rk4_z_beat  # noqa: E402

RR_EFFECT = (0.6, 0.8, 1.0, 1.2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="results/generator")
    p.add_argument("--steps", type=int, default=5, help="values per parameter in the sweeps")
    return p.parse_args()


def to_ms(phase: torch.Tensor | float, rr: float) -> torch.Tensor | float:
    return 1000 * phase * rr / (2 * math.pi)


def verification_rows(timing_rows, box, z_ref: torch.Tensor, out) -> list[dict[str, str]]:
    phase = phase_grid(N, dtype=torch.float64)
    sampled = sample_joint(box, 1, torch.Generator().manual_seed(1))[0]
    rows = []

    offsets = {row["wave"]: row["offset_ms"] for row in timing_rows}
    rows.append(
        {
            "check": "timing_vs_table_I",
            "condition": "RR = 1.2 s, 512 samples per beat",
            "measured": f"{max(abs(v) for v in offsets.values()):.2f}",
            "unit": "ms (max |peak offset|)",
            "detail": "; ".join(f"{wave} {value:+.2f}" for wave, value in offsets.items()),
        }
    )

    per_rr = {}
    for rr in (0.6, 1.0, 1.3):
        omega = 2 * math.pi / rr
        worst = 0.0
        for z in (z_ref, sampled):
            integrated = _rk4_z_beat(z, omega, N, 0.1)
            decoded = generate_beat(z, phase, omega, 0.1)
            worst = max(worst, float((decoded - integrated).abs().max() / (decoded - 0.1).abs().max()))
        per_rr[rr] = worst
    rows.append(
        {
            "check": "fft_vs_rk4_z_equation",
            "condition": "RR 0.6, 1.0, 1.3 s; reference and one sampled beat; z0 = 0.1",
            "measured": f"{max(per_rr.values()):.3e}",
            "unit": "fraction of the beat peak (max difference)",
            "detail": "; ".join(f"RR {rr}: {value:.3e}" for rr, value in per_rr.items()),
        }
    )

    narrowest = z_ref.clone()
    narrowest[10:15] *= 0.8
    omega = 2 * math.pi / 0.6
    integrated = _rk4_z_beat(narrowest, omega, N, 0.1)
    decoded = generate_beat(narrowest, phase, omega, 0.1)
    difference = float((decoded - integrated).abs().max())
    rows.append(
        {
            "check": "fft_vs_rk4_narrowest_widths",
            "condition": "all b_i = 0.8 x reference, other parameters at reference; RR = 0.6 s; z0 = 0.1",
            "measured": f"{difference / float((decoded - 0.1).abs().max()):.3e}",
            "unit": "fraction of the beat peak (max difference)",
            "detail": f"max absolute difference {difference:.3e} model units",
        }
    )

    with open(out / "full_xyz_check.csv", encoding="utf8") as f:
        archived = list(csv.DictReader(f))
    rows.append(
        {
            "check": "fft_vs_rk4_full_xyz",
            "condition": "RR 0.5, 0.6, 0.8, 1.0, 1.2, 1.3, 1.5 s; reference and 4 sampled beats; x, y and z integrated",
            "measured": f"{max(float(r['relative_error']) for r in archived):.3e}",
            "unit": "fraction of the beat peak (max difference)",
            "detail": f"max absolute difference {max(float(r['max_abs_error']) for r in archived):.3e} model units",
        }
    )

    single = z_ref.repeat(5, 1)
    for i in range(5):
        single[i, 5:10] = 0.0
        single[i, 5 + i] = z_ref[5 + i]
    summed = generate_beat(single, phase, OMEGA).sum(dim=0)
    full = generate_beat(z_ref, phase, OMEGA)
    rows.append(
        {
            "check": "superposition",
            "condition": "float64, RR = 1 s, reference parameters; five one-wave beats summed against the full beat",
            "measured": f"{float((summed - full).abs().max()):.3e}",
            "unit": "model units (max absolute difference)",
            "detail": f"beat peak {float(full.abs().max()):.5f}",
        }
    )

    p = phase_grid(64, dtype=torch.float64)
    z = z_ref.clone().unsqueeze(0).repeat(2, 1).requires_grad_(True)
    passed = torch.autograd.gradcheck(lambda zz: generate_beat(zz, p, OMEGA, validate=False), (z,), eps=1e-6, atol=1e-6)
    rows.append(
        {
            "check": "gradient_check",
            "condition": "float64, RR = 1 s, 64 samples, 2 beats, eps 1e-6, atol 1e-6",
            "measured": "pass" if passed else "fail",
            "unit": "torch.autograd.gradcheck",
            "detail": "",
        }
    )
    return rows


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    gen, sampling = cfg["generator"], cfg["sampling"]
    reference = load_reference_parameters(gen["reference_parameters"])
    box = box_from_config(sampling, reference)
    rr_ref = float(gen["reference_rr_s"])
    omega = 2 * math.pi / rr_ref
    z0 = float(gen["z0"])
    n = int(gen["n_samples"])
    phase = phase_grid(n, dtype=torch.float64)
    z_ref = reference.as_vector(torch.float64)
    theta, _, b = unpack_parameters(z_ref)
    out = resolve_path(args.out)

    beat = generate_beat(z_ref, phase, omega, z0)

    extrema = wave_extrema(beat, phase, z_ref)
    timing_rows = [
        {
            "wave": wave,
            "table_time_ms": 1000 * reference.time_s[i],
            "centre_time_ms": float(to_ms(theta[i], rr_ref)),
            "extremum_time_ms": float(to_ms(extrema[i], rr_ref)),
            "offset_ms": float(to_ms(extrema[i] - theta[i], rr_ref)),
            "width_ms": float(to_ms(b[i], rr_ref)),
        }
        for i, wave in enumerate(WAVES)
    ]
    print(f"Table I timing at RR = {rr_ref:g} s (extremum - Table I time, ms):")
    for row in timing_rows:
        print(f"  {row['wave']}: {row['extremum_time_ms'] - row['table_time_ms']:+.1f} (width {row['width_ms']:.1f})")

    rr_effect = torch.tensor(RR_EFFECT, dtype=torch.float64)
    effect_beats = generate_beat(z_ref.repeat(len(RR_EFFECT), 1), phase, 2 * math.pi / rr_effect, z0)
    effect_rows = []
    for k, r in enumerate(RR_EFFECT):
        e = wave_extrema(effect_beats[k], phase, z_ref)
        peak_to_peak = float(effect_beats[k].max() - effect_beats[k].min())
        effect_rows.append(
            {
                "rr_s": r,
                "peak_to_peak": peak_to_peak,
                "peak_to_peak_times_omega": peak_to_peak * 2 * math.pi / r,
                "qt_ms": float(to_ms(e[4] - e[1], r)),
            }
        )
    print("Effect of RR on the reference beat:")
    for row in effect_rows:
        print(f"  RR {row['rr_s']:g} s: peak-to-peak x omega {row['peak_to_peak_times_omega']:.4f}, QT {row['qt_ms']:.0f} ms")

    sweeps = {}
    for j, name in enumerate(PARAMETER_NAMES):
        zs = z_ref.repeat(args.steps, 1)
        zs[:, j] = torch.linspace(float(box.low[j]), float(box.high[j]), args.steps, dtype=torch.float64)
        sweeps[name] = generate_beat(zs, phase, omega, z0).numpy()

    apply_style()
    ph, ref_beat = phase.numpy(), beat.numpy()
    labels = {
        "theta": f"±{float(sampling['theta_abs']):g} rad",
        "a": f"±{100 * float(sampling['a_rel']):g} %",
        "b": f"±{100 * float(sampling['b_rel']):g} %",
    }
    written = [
        save_figure(
            plot_reference_beat(ph, ref_beat, omega, theta.numpy(), f"Reference beat, Table I, RR = {rr_ref:g} s"),
            out / "reference_beat",
        ),
        save_figure(
            plot_parameter_sweeps(ph, omega, ref_beat, sweeps, labels, theta.numpy(), b.numpy()), out / "parameter_sweeps"
        ),
        save_figure(plot_rr_effect(ph, RR_EFFECT, effect_beats.numpy()), out / "rr_effect"),
        save_csv(timing_rows, out / "table_i_timing"),
        save_csv(effect_rows, out / "rr_effect"),
    ]
    table = verification_rows(timing_rows, box, z_ref, out)
    written.append(save_csv(table, out / "verification_table"))
    print("Written:")
    for path in written:
        print(f"  {path}")
    for row in table:
        print(f"{row['check']:30s} {row['measured']:>10s}  {row['unit']}  {row['detail']}")


if __name__ == "__main__":
    main()
