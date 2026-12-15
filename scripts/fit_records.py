from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ecg_representation.config import resolve_path
from ecg_representation.fitting import Fit, fit_recording, target_leads
from ecg_representation.generator import GeneratorSettings, reference_mv_per_unit
from ecg_representation.leads import INDEPENDENT, LEADS
from ecg_representation.parameters import load_reference_parameters
from ecg_representation.plots import REFERENCE_COLOR, SWEEP_CMAP, WAVE_COLORS, apply_style, save_figure
from ecg_representation.ptbxl import SUPERCLASSES, load_metadata, load_recording, screen_recording

WAVES = ("P", "Q", "R", "S", "T")
ROLE_PREFIX = "evaluation: "


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--roles", default="results/ptbxl/inspection/records.csv")
    p.add_argument("--screening", default="results/ptbxl/screening.csv")
    p.add_argument("--per-class", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--per-lead-theta", action="store_true")
    p.add_argument("--segment-loss", action="store_true")
    p.add_argument("--ids", type=int, nargs="+", default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default=None)
    return p.parse_args()


def rmse_uv(fit: Fit, target: torch.Tensor) -> np.ndarray:
    start, stop = fit.window
    return 1000.0 * (fit.leads - target)[..., start:stop].pow(2).mean(-1).sqrt().numpy()


def record_figure(ecg_id: int, label: str, statements: str, target: torch.Tensor, fit: Fit, errors: np.ndarray, fs: float):
    fig, axes = plt.subplots(6, 2, figsize=(16.0, 13.0), sharex=True)
    t = np.arange(target.shape[-1]) / fs
    start, stop = fit.window
    for j, name in enumerate(LEADS):
        ax = axes[j % 6, j // 6]
        ax.axvspan(t[0], t[start], color=REFERENCE_COLOR, alpha=0.06, lw=0)
        ax.axvspan(t[stop - 1], t[-1], color=REFERENCE_COLOR, alpha=0.06, lw=0)
        ax.plot(t, target[j].numpy(), color=REFERENCE_COLOR, lw=0.7, label="recording (0.5 Hz high-pass)")
        ax.plot(t, fit.leads[j].numpy(), color=WAVE_COLORS["Q"], lw=0.8, label="fit")
        ax.set_title(f"{name}  RMSE {errors[j]:.0f} µV", loc="left", fontsize=9)
        ax.set_ylabel("mV")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(f"ecg_id {ecg_id} ({label}): {statements}. Shaded: outside the fit window", fontsize=10)
    return fig


def loss_figure(histories: dict[str, list[float]]):
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for k, (name, history) in enumerate(histories.items()):
        ax.semilogy(np.sqrt(history) * 1000.0, color=SWEEP_CMAP(k / max(len(histories) - 1, 1)), lw=0.8, label=name)
    ax.set_xlabel("iteration")
    ax.set_ylabel("RMSE over 12 leads in the window (µV)")
    if len(histories) <= 20:
        ax.legend(frameon=False, fontsize=6, ncol=2)
    return fig


def parameter_rows(ecg_id: int, fit: Fit) -> list[dict]:
    rows = []
    if fit.theta.ndim == 1:
        rows += [{"ecg_id": ecg_id, "lead": "shared", "parameter": f"theta_{w}", "value": float(v)} for w, v in zip(WAVES, fit.theta)]
    for i, lead in enumerate(INDEPENDENT):
        if fit.theta.ndim == 2:
            rows += [{"ecg_id": ecg_id, "lead": lead, "parameter": f"theta_{w}", "value": float(v)} for w, v in zip(WAVES, fit.theta[i])]
        rows += [{"ecg_id": ecg_id, "lead": lead, "parameter": f"a_{w}", "value": float(v)} for w, v in zip(WAVES, fit.a[i])]
        rows += [{"ecg_id": ecg_id, "lead": lead, "parameter": f"b_{w}", "value": float(v)} for w, v in zip(WAVES, fit.b[i])]
        rows.append({"ecg_id": ecg_id, "lead": lead, "parameter": "z_start_mv", "value": float(fit.z_start[i])})
    return rows


def select_records(roles: pd.DataFrame, screening: pd.DataFrame, per_class: int | None, seed: int) -> dict[int, str]:
    roles = roles[roles["role"].str.startswith(ROLE_PREFIX)]
    chosen = {int(e): role.removeprefix(ROLE_PREFIX) for e, role in zip(roles["ecg_id"], roles["role"])}
    if per_class is None:
        return chosen
    rng = np.random.default_rng(seed)
    pool = screening[screening["included"] & screening["fold"].between(1, 8)]
    for name in SUPERCLASSES:
        missing = max(per_class - sum(label == name for label in chosen.values()), 0)
        candidates = pool.loc[pool[name] & ~pool["ecg_id"].isin(list(chosen)), "ecg_id"].to_numpy()
        chosen |= {int(e): name for e in rng.choice(candidates, size=missing, replace=False)}
    return chosen


def start_worker(threads: int) -> None:
    torch.set_num_threads(threads)
    apply_style()


def fit_task(task: dict) -> dict:
    ecg_id, label, statements = task["ecg_id"], task["label"], task["statements"]
    signal, fs = load_recording(task["root"], task["filename"])
    peaks, screening = screen_recording(signal, fs)
    if screening["reason"] is not None:
        return {"ecg_id": ecg_id, "skipped": screening["reason"]}
    reference = load_reference_parameters().as_vector(torch.float64)
    target = target_leads(signal, fs)
    settings = GeneratorSettings(fs=fs, tau=task["tau"], mv_per_unit=reference_mv_per_unit(reference))
    started = time.perf_counter()
    try:
        fit = fit_recording(
            target, peaks, settings, reference, iterations=task["iterations"], lr=task["lr"],
            per_lead_theta=task["per_lead_theta"], segment_loss=task["segment_loss"],
        )
    except ValueError as error:
        return {"ecg_id": ecg_id, "skipped": str(error)}
    errors = rmse_uv(fit, target)
    row = (
        {"ecg_id": ecg_id, "class": label, "statements": statements, "rmse_uv": float(np.sqrt(np.mean(errors**2)))}
        | {f"rmse_{name}_uv": float(e) for name, e in zip(LEADS, errors)}
        | {"iterations": task["iterations"]}
    )
    figure = save_figure(record_figure(ecg_id, label, statements, target, fit, errors, fs), task["out"] / "records" / f"{label}_{ecg_id}")
    return {
        "ecg_id": ecg_id,
        "row": row,
        "parameters": parameter_rows(ecg_id, fit),
        "history": fit.history,
        "seconds": time.perf_counter() - started,
        "figure": figure,
    }


def main() -> None:
    args = parse_args()
    root = resolve_path(args.root)
    suffix = ("_per_lead_theta" if args.per_lead_theta else "") + ("_segment_loss" if args.segment_loss else "")
    out = resolve_path(args.out or f"results/fits/tau_{args.tau:g}{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    chosen = select_records(pd.read_csv(resolve_path(args.roles)), pd.read_csv(resolve_path(args.screening)), args.per_class, args.seed)
    if args.ids:
        chosen = {e: label for e, label in chosen.items() if e in args.ids}
    by_id = load_metadata(root).set_index("ecg_id")

    fits_path, parameters_path = out / "fits.csv", out / "parameters.csv"
    error_rows = pd.read_csv(fits_path).to_dict("records") if fits_path.exists() else []
    parameters = pd.read_csv(parameters_path).to_dict("records") if parameters_path.exists() else []
    done = {int(r["ecg_id"]) for r in error_rows}
    tasks = [
        {
            "ecg_id": e, "label": label, "filename": by_id.loc[e, "filename"], "statements": by_id.loc[e, "statements"],
            "root": root, "out": out, "tau": args.tau, "iterations": args.iterations, "lr": args.lr,
            "per_lead_theta": args.per_lead_theta, "segment_loss": args.segment_loss,
        }
        for e, label in chosen.items()
        if e not in done
    ]
    print(f"{len(chosen)} records selected, {len(chosen) - len(tasks)} already fitted, {len(tasks)} to fit with {args.workers} workers")

    apply_style()
    histories = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(args.threads,)) as executor:
        futures = [executor.submit(fit_task, task) for task in tasks]
        for k, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if "skipped" in result:
                print(f"[{k}/{len(tasks)}] ecg_id {result['ecg_id']} skipped: {result['skipped']}")
                continue
            row = result["row"]
            error_rows.append(row)
            parameters += result["parameters"]
            histories[f"{row['ecg_id']} {row['class']}"] = result["history"]
            pd.DataFrame(error_rows).to_csv(fits_path, index=False)
            pd.DataFrame(parameters).to_csv(parameters_path, index=False)
            print(f"[{k}/{len(tasks)}] ecg_id {row['ecg_id']} ({row['class']}): RMSE {row['rmse_uv']:.1f} µV "
                  f"in {result['seconds']:.0f} s, written {result['figure']}")

    if histories:
        print(f"Written {save_figure(loss_figure(histories), out / ('loss_added' if done else 'loss'))}")
    errors = pd.DataFrame(error_rows)
    print(f"Written {fits_path} and {parameters_path}")
    print("Records per class:")
    print(errors["class"].value_counts().to_string())
    print("RMSE per class (µV), median over recordings:")
    print(errors.groupby("class")[["rmse_uv"] + [f"rmse_{name}_uv" for name in LEADS]].median().round(1).to_string())


if __name__ == "__main__":
    main()
