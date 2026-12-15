from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ecg_representation.config import resolve_path
from ecg_representation.fitting import model_leads, parameter_tensors, target_leads
from ecg_representation.generator import GeneratorSettings, reference_mv_per_unit
from ecg_representation.leads import INDEPENDENT
from ecg_representation.parameters import load_reference_parameters
from ecg_representation.plots import apply_style, clinical_figure, save_figure
from ecg_representation.ptbxl import FIT_MARGIN_S, SUPERCLASSES, fit_window, load_metadata, load_recording, screen_recording

RECORDINGS = (18042, 5268, 12324, 18276, 17078)
FS = 500.0
RR_S = 1.0
DURATION_S = 10.0
WARMUP_S = 2.0
TAIL_S = 1.0
PAPER = "25 mm/s, 10 mm/mV"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--fits", default="results/fits/tau_1")
    p.add_argument("--medians", default="results/fits/classes/class_medians.csv")
    p.add_argument("--out", default="results/generated")
    p.add_argument("--ids", type=int, nargs="+", default=list(RECORDINGS))
    p.add_argument("--tau", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root, fits, out = resolve_path(args.root), resolve_path(args.fits), resolve_path(args.out)
    mv_per_unit = reference_mv_per_unit(load_reference_parameters().as_vector(torch.float64))
    parameters = pd.read_csv(fits / "parameters.csv")
    labels = pd.read_csv(fits / "fits.csv").set_index("ecg_id")
    by_id = load_metadata(root).set_index("ecg_id")
    apply_style()

    for ecg_id in args.ids:
        signal, fs = load_recording(root, by_id.loc[ecg_id, "filename"])
        peaks, _ = screen_recording(signal, fs)
        target = target_leads(signal, fs)
        n = target.shape[-1]
        start, stop = fit_window(peaks, n, fs, FIT_MARGIN_S)
        theta, a, b, z_start = parameter_tensors(parameters[parameters["ecg_id"] == ecg_id])
        settings = GeneratorSettings(fs=fs, tau=args.tau, mv_per_unit=mv_per_unit)
        with torch.no_grad():
            generated = model_leads(theta, a, b, z_start, peaks, n, settings).numpy()
        info = labels.loc[ecg_id]
        name = info["class"]
        hr = 60.0 * fs / np.median(np.diff(peaks))
        panels = [
            (f"Recording: ecg_id {ecg_id} | {name} | {info['statements']} | {hr:.0f} bpm | 0.5 Hz high-pass | {PAPER}", target.numpy(), ()),
            (
                f"Generated: model with the parameters fitted to this recording, on its R peaks | RMSE {info['rmse_uv']:.0f} µV"
                f" | grey: outside the fit window | {PAPER}",
                generated,
                ((0.0, start / fs), (stop / fs, n / fs)),
            ),
        ]
        print(f"Written {save_figure(clinical_figure(panels, fs), out / 'from_recordings' / f'{name}_{ecg_id}')}")

    medians = pd.read_csv(resolve_path(args.medians))
    n = round((WARMUP_S + DURATION_S + TAIL_S) * FS)
    rr = round(RR_S * FS)
    peaks = np.arange(rr // 2, n, rr)
    s, e = round(WARMUP_S * FS), round((WARMUP_S + DURATION_S) * FS)
    settings = GeneratorSettings(fs=FS, tau=args.tau, mv_per_unit=mv_per_unit)
    for name in SUPERCLASSES:
        rows = medians[medians["class"] == name]
        theta, a, b, _ = parameter_tensors(rows)
        with torch.no_grad():
            generated = model_leads(theta, a, b, torch.zeros(len(INDEPENDENT), dtype=torch.float64), peaks, n, settings)[:, s:e].numpy()
        title = (
            f"Generated, no recording: {name}, median parameters of {int(rows['recordings'].iloc[0])} fitted recordings"
            f" | {60 / RR_S:.0f} bpm | 0.5 Hz high-pass | {PAPER}"
        )
        print(f"Written {save_figure(clinical_figure([(title, generated, ())], FS), out / 'from_class_medians' / name)}")


if __name__ == "__main__":
    main()
