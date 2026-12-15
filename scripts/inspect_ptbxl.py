from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import welch

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.leads import DEPENDENT, LEADS, dependent_lead_residuals
from ecg_representation.plots import GRID_COLOR, REFERENCE_COLOR, SWEEP_CMAP, WAVE_COLORS, apply_style, save_figure
from ecg_representation.ptbxl import (
    LEAD_II,
    PLAUSIBLE_RR_S,
    QUALITY_FLAGS,
    SUPERCLASSES,
    exclusion_reason,
    flat_tail_start,
    highpass,
    load_metadata,
    load_recording,
    qrs_magnitude,
    r_peak_candidates,
    select_records,
)

CUTOFFS_HZ = (0.05, 0.25, 0.5, 0.67)
N_DRIFT_EXAMPLES = 4
N_FAILED_EXAMPLES = 6
N_REJECTED_EXAMPLES = 10
PR_WINDOW_S = (-0.08, -0.06)
ST_WINDOW_S = (0.10, 0.12)
BEAT_WINDOW_S = (-0.25, 0.5)
EDGE_S = 1.0
ST_CHANGE_UV = 100.0
ST_LEADS = ("II", "V2", "V3", "V5")
RHYTHM_COLUMNS = ["n_peaks", "hr_mean", "rr_cv", "rr_min", "rr_max", "flat_tail_ms", "lead_ii_sign", "rejected_peaks", "plausible"]
CHECK_IDS = [16940, 4538, 15157, 499, 4340, 8641, 8672, 11019, 13058, 13684, 16151, 16345, 20496, 21336]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--out", default="results/ptbxl/inspection")
    p.add_argument("--per-class", type=int, default=4)
    p.add_argument("--pool", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    return p.parse_args()


def offsets(window: tuple[float, float], fs: float) -> np.ndarray:
    return np.arange(int(round(window[0] * fs)), int(round(window[1] * fs)) + 1)


def window_mean(x: np.ndarray, peaks: np.ndarray, window: tuple[float, float], fs: float) -> np.ndarray:
    return x[:, peaks[:, None] + offsets(window, fs)].mean(axis=-1)


def st_level(x: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    return window_mean(x, peaks, ST_WINDOW_S, fs) - window_mean(x, peaks, PR_WINDOW_S, fs)


def usable_peaks(peaks: np.ndarray, end: int, fs: float) -> np.ndarray:
    window = offsets(BEAT_WINDOW_S, fs)
    return peaks[(peaks + window[0] >= 0) & (peaks + window[-1] < end)]


def st_beats(peaks: np.ndarray, end: int, fs: float) -> np.ndarray:
    inner = np.arange(1, len(peaks) - 1)
    return inner[(peaks[inner] >= EDGE_S * fs) & (peaks[inner] <= end - EDGE_S * fs)]


def spline_corrected(raw: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    knots = peaks + int(round(np.mean(PR_WINDOW_S) * fs))
    spline = CubicSpline(knots, window_mean(raw, peaks, PR_WINDOW_S, fs), axis=1)
    t = np.arange(knots[0], knots[-1] + 1)
    corrected = np.full_like(raw, np.nan)
    corrected[:, t] = raw[:, t] - spline(t)
    return corrected


def rhythm(signal: np.ndarray, fs: float) -> tuple[np.ndarray, int, dict]:
    candidates, keep = r_peak_candidates(signal, fs)
    peaks = candidates[keep]
    end = flat_tail_start(signal)
    rr = np.diff(peaks) / fs
    lead_ii = highpass(signal[LEAD_II, :end], fs)
    row = {
        "n_peaks": len(peaks),
        "hr_mean": 60.0 / rr.mean() if len(rr) else np.nan,
        "rr_cv": rr.std() / rr.mean() if len(rr) > 1 else np.nan,
        "rr_min": rr.min() if len(rr) else np.nan,
        "rr_max": rr.max() if len(rr) else np.nan,
        "flat_tail_ms": 1000.0 * (signal.shape[1] - end) / fs,
        "lead_ii_sign": int(np.sign(np.median(lead_ii[peaks]))) if len(peaks) else 0,
        "rejected_peaks": int((~keep).sum()),
    }
    row["plausible"] = exclusion_reason(rr) is None
    return peaks, end, row


def st_rows(signal: np.ndarray, fs: float, peaks: np.ndarray, end: int) -> list[dict]:
    peaks = usable_peaks(peaks, end, fs)
    beats = st_beats(peaks, end, fs)
    if len(peaks) < 3 or len(beats) == 0:
        return []
    raw = signal[:, :end]
    reference = st_level(spline_corrected(raw, peaks, fs), peaks[beats], fs)
    rows = []
    for cutoff in CUTOFFS_HZ:
        difference = 1000.0 * np.abs(st_level(highpass(raw, fs, cutoff), peaks[beats], fs) - reference)
        for j, name in enumerate(LEADS):
            rows.append(
                {
                    "lead": name,
                    "cutoff_hz": cutoff,
                    "beats": len(beats),
                    "reference_st_uv": float(1000.0 * np.median(reference[j])),
                    "median_abs_diff_uv": float(np.median(difference[j])),
                    "max_abs_diff_uv": float(difference[j].max()),
                }
            )
    return rows


def summarize(filename: str, root: str) -> dict | None:
    signal, fs = load_recording(root, filename)
    if not np.isfinite(signal).all():
        return None
    peaks, end, row = rhythm(signal, fs)
    residuals = dependent_lead_residuals(signal)
    for name in DEPENDENT:
        microvolt = 1000.0 * np.abs(residuals[name])
        row[f"{name}_median_uv"] = float(np.median(microvolt))
        row[f"{name}_max_uv"] = float(microvolt.max())
    f, power = welch(signal, fs=fs, nperseg=signal.shape[1], axis=-1)
    return {"row": row, "st": st_rows(signal, fs, peaks, end), "f": f, "power": power}


def check_failed(filename: str, root: str) -> dict:
    signal, fs = load_recording(root, filename)
    return rhythm(signal, fs)[2]


def trial_group(table: pd.DataFrame) -> dict[int, str]:
    valid = table[table["plausible"]]
    picks = {
        int(valid.loc[valid["hr_mean"].idxmin(), "ecg_id"]): "trial: slowest heart rate",
        int(valid.loc[valid["hr_mean"].idxmax(), "ecg_id"]): "trial: fastest heart rate",
        int(valid.loc[(valid["hr_mean"] - valid["hr_mean"].median()).abs().idxmin(), "ecg_id"]): "trial: median heart rate",
        int(valid.loc[valid["rr_cv"].idxmax(), "ecg_id"]): "trial: most irregular rhythm",
    }
    cd = valid[valid["CD"] & ~valid["ecg_id"].isin(list(picks))]
    if len(cd):
        picks[int(cd.iloc[0]["ecg_id"])] = "trial: conduction disturbance"
    return picks


def difficult_cases(table: pd.DataFrame, failed: pd.DataFrame) -> dict[int, str]:
    cases = {}
    for e in table.loc[table["lead_ii_sign"] < 0, "ecg_id"].head(2):
        cases[int(e)] = "difficult: negative QRS in lead II"
    noisy = table[(table["static_noise"] | table["burst_noise"]) & ~table["ecg_id"].isin(list(cases))]
    for e in noisy["ecg_id"].head(2):
        cases[int(e)] = "difficult: noise flag"
    for e in failed["ecg_id"].head(N_FAILED_EXAMPLES):
        cases[int(e)] = "difficult: earlier lead II detection failure"
    implausible = pd.concat([table[["ecg_id", "plausible"]], failed[["ecg_id", "plausible"]]])
    implausible = implausible[~implausible["plausible"].astype(bool) & ~implausible["ecg_id"].isin(list(cases))]
    for e in implausible["ecg_id"]:
        cases[int(e)] = "difficult: implausible RR after multi-lead detection"
    rejected = pd.concat([table[["ecg_id", "rejected_peaks"]], failed[["ecg_id", "rejected_peaks"]]])
    for e in rejected.loc[(rejected["rejected_peaks"] > 0) & ~rejected["ecg_id"].isin(list(cases)), "ecg_id"].head(N_REJECTED_EXAMPLES):
        cases[int(e)] = "difficult: low-amplitude peak rejected"
    return cases


def record_figure(signal: np.ndarray, fs: float, peaks: np.ndarray, rejected: np.ndarray, end: int, title: str):
    t = np.arange(signal.shape[1]) / fs
    fig, axes = plt.subplots(len(LEADS) + 1, 1, figsize=(14.0, 17.0), sharex=True, gridspec_kw={"hspace": 0.15})
    for j, (ax, name) in enumerate(zip(axes, LEADS)):
        ax.plot(t, signal[j], color=REFERENCE_COLOR, lw=0.7)
        ax.set_ylabel(f"{name}\n(mV)", rotation=0, ha="right", va="center")
    magnitude = qrs_magnitude(signal[:, :end], fs)
    axes[-1].plot(t[:end], magnitude, color=REFERENCE_COLOR, lw=0.7)
    axes[-1].plot(t[peaks], magnitude[peaks], "o", ms=3, color=WAVE_COLORS["Q"])
    axes[-1].plot(t[rejected], magnitude[rejected], "x", ms=6, color=WAVE_COLORS["P"])
    axes[-1].set_ylabel("QRS\nmagnitude\n(normalised)", rotation=0, ha="right", va="center")
    for ax in axes:
        for p in peaks:
            ax.axvline(t[p], color=WAVE_COLORS["R"], lw=0.6, alpha=0.6)
        if end < signal.shape[1]:
            ax.axvspan(t[end], t[-1], color=GRID_COLOR, alpha=0.8)
    axes[0].set_title(title, loc="left")
    axes[-1].set_xlabel("time (s)")
    return fig


def spectra_figure(f: np.ndarray, power: np.ndarray):
    fig, (full, low) = plt.subplots(1, 2, figsize=(13.0, 4.5))
    for j, name in enumerate(LEADS):
        color = SWEEP_CMAP(j / (len(LEADS) - 1))
        full.semilogy(f[1:], power[j, 1:], color=color, lw=0.8, label=name)
        zoom = (f > 0) & (f <= 3.0)
        low.semilogy(f[zoom], power[j, zoom], color=color, lw=0.8)
    full.set_xlabel("frequency (Hz)")
    full.set_ylabel("mean power (mV²/Hz)")
    full.legend(frameon=False, ncol=2, fontsize=7)
    low.set_xlabel("frequency (Hz)")
    return fig


def drift_figure(examples: list[tuple[int, np.ndarray, float]]):
    fig, axes = plt.subplots(len(examples), 1, figsize=(13.0, 2.8 * len(examples)), squeeze=False)
    for ax, (ecg_id, lead, fs) in zip(axes[:, 0], examples):
        t = np.arange(len(lead)) / fs
        ax.plot(t, lead, color=REFERENCE_COLOR, lw=0.8, label="raw")
        for k, cutoff in enumerate(CUTOFFS_HZ):
            ax.plot(t, highpass(lead, fs, cutoff), color=SWEEP_CMAP(k / (len(CUTOFFS_HZ) - 1)), lw=0.8, label=f"high-pass {cutoff:g} Hz")
        ax.set_title(f"ecg_id {ecg_id}, lead II", loc="left")
        ax.set_ylabel("mV")
    axes[0, 0].legend(frameon=False, ncol=5, fontsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    return fig


def st_summary_figure(st: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True)
    st = st.dropna(subset=["max_abs_diff_uv"])
    changed = st["reference_st_uv"].abs() >= ST_CHANGE_UV
    for ax, subset, title in ((axes[0], st, "all leads"), (axes[1], st[changed], f"leads with |ST| ≥ {ST_CHANGE_UV:g} µV")):
        values = [subset.loc[subset["cutoff_hz"] == c, "max_abs_diff_uv"].to_numpy() for c in CUTOFFS_HZ]
        ax.boxplot(values, flierprops={"markersize": 2})
        ax.set_xticks(range(1, len(CUTOFFS_HZ) + 1), [f"{c:g} Hz" for c in CUTOFFS_HZ])
        ax.set_yscale("log")
        ax.set_title(f"{title} (n = {len(values[0])} record-leads)", loc="left")
        ax.set_xlabel("high-pass cutoff")
    axes[0].set_ylabel("largest |ST change| per record and lead (µV)")
    return fig


def st_example_figure(examples: list[tuple[int, str, np.ndarray, float]]):
    fig, axes = plt.subplots(len(examples), len(ST_LEADS), figsize=(4.4 * len(ST_LEADS), 2.9 * len(examples)), squeeze=False)
    for row, (ecg_id, label, signal, fs) in zip(axes, examples):
        peaks, end, _ = rhythm(signal, fs)
        peaks = usable_peaks(peaks, end, fs)
        beats = st_beats(peaks, end, fs)
        r = peaks[beats[len(beats) // 2]]
        window = offsets(BEAT_WINDOW_S, fs)
        pr = np.isin(window, offsets(PR_WINDOW_S, fs))
        t = 1000.0 * window / fs
        raw = signal[:, :end]
        traces = {"raw, spline baseline": (spline_corrected(raw, peaks, fs), REFERENCE_COLOR, 1.6)}
        for k, cutoff in enumerate(CUTOFFS_HZ):
            traces[f"high-pass {cutoff:g} Hz"] = (highpass(raw, fs, cutoff), SWEEP_CMAP(k / (len(CUTOFFS_HZ) - 1)), 0.9)
        for ax, name in zip(row, ST_LEADS):
            j = LEADS.index(name)
            ax.axvspan(1000 * PR_WINDOW_S[0], 1000 * PR_WINDOW_S[1], color=GRID_COLOR)
            ax.axvspan(1000 * ST_WINDOW_S[0], 1000 * ST_WINDOW_S[1], color=GRID_COLOR)
            for trace_label, (x, color, lw) in traces.items():
                beat = x[j, r + window]
                ax.plot(t, beat - beat[pr].mean(), color=color, lw=lw, label=trace_label)
            ax.set_title(f"ecg_id {ecg_id} ({label}), {name}", loc="left", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("time from R (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mV (PR level = 0)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    return fig


def labels_of(row) -> tuple[str, str]:
    present = [name for name in SUPERCLASSES if row[name]]
    flags = [flag for flag in QUALITY_FLAGS if row[flag]]
    return "/".join(present) or "no superclass", ", ".join(flags)


def main() -> None:
    args = parse_args()
    root = resolve_path(args.root)
    out = resolve_path(args.out)
    metadata = load_metadata(root)
    evaluation = select_records(metadata, args.per_class, seed=args.seed)
    candidates = metadata[metadata["fold"].between(1, 8) & ~metadata["pacemaker"] & ~metadata["ecg_id"].isin(evaluation["ecg_id"])]
    pool = candidates.sample(n=args.pool, random_state=args.seed)
    inspected = pd.concat([evaluation.drop(columns="selected_for"), pool], ignore_index=True)

    dropped = resolve_path("results/ptbxl/dropped.csv")
    failed_ids = []
    if dropped.exists():
        dropped_table = pd.read_csv(dropped)
        failed_ids = dropped_table.loc[dropped_table["reason"] == "fewer than 2 R peaks", "ecg_id"].tolist()
    failed = metadata[metadata["ecg_id"].isin(failed_ids)].reset_index(drop=True)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(partial(summarize, root=str(root)), inspected["filename"], chunksize=8))
        failed_rows = list(executor.map(partial(check_failed, root=str(root)), failed["filename"], chunksize=8))
    keep = [r is not None for r in results]
    table = pd.concat([inspected[keep].reset_index(drop=True), pd.DataFrame([r["row"] for r in results if r is not None])], axis=1)
    failed = pd.concat([failed, pd.DataFrame(failed_rows, index=failed.index, columns=RHYTHM_COLUMNS)], axis=1)
    st = pd.DataFrame([{"ecg_id": e, **row} for e, r in zip(inspected["ecg_id"], results) if r is not None for row in r["st"]])
    power = np.mean([r["power"] for r in results if r is not None], axis=0)
    f = next(r["f"] for r in results if r is not None)

    roles = {int(e): f"evaluation: {c}" for e, c in zip(evaluation["ecg_id"], evaluation["selected_for"])}
    roles |= trial_group(table[table["ecg_id"].isin(pool["ecg_id"])])
    roles |= difficult_cases(table[table["ecg_id"].isin(pool["ecg_id"])], failed)
    for e in CHECK_IDS:
        roles.setdefault(e, "check: problem in the previous inspection")

    columns = ["ecg_id", "fold", "heart_axis", *SUPERCLASSES, *QUALITY_FLAGS, *RHYTHM_COLUMNS]
    print(f"Written {save_csv(table[columns].to_dict('records'), out / 'peaks')}")
    limb_columns = ["ecg_id", *(f"{name}_{stat}_uv" for name in DEPENDENT for stat in ("median", "max"))]
    print(f"Written {save_csv(table[limb_columns].to_dict('records'), out / 'limb_leads')}")
    print(f"Limb-lead relations over {len(table)} records (µV; resolution 1 µV):")
    for name in DEPENDENT:
        print(
            f"  {name:4s} median of per-record median {table[f'{name}_median_uv'].median():8.2f}   "
            f"median of per-record max {table[f'{name}_max_uv'].median():8.2f}   overall max {table[f'{name}_max_uv'].max():8.2f}"
        )

    print(f"Multi-lead R peaks over {len(table)} inspected records:")
    print(f"  implausible rhythm (fewer than 3 peaks or RR outside {PLAUSIBLE_RR_S} s): {(~table['plausible']).sum()}")
    print(f"  negative QRS in lead II: {(table['lead_ii_sign'] < 0).sum()}")
    print(f"  records with rejected low-amplitude peaks: {(table['rejected_peaks'] > 0).sum()} ({table['rejected_peaks'].sum()} peaks)")
    tail = table["flat_tail_ms"]
    print(f"  flat tail: {(tail > 0).sum()} records, median {tail[tail > 0].median():.0f} ms, max {tail.max():.0f} ms")
    if len(failed):
        print(f"Earlier lead II detection failures: {len(failed)}")
        print(f"  plausible rhythm with multi-lead detection: {failed['plausible'].astype(bool).sum()}")
        print(f"  still implausible: {failed.loc[~failed['plausible'].astype(bool), 'ecg_id'].tolist()}")
        print(f"  records with rejected low-amplitude peaks: {(failed['rejected_peaks'] > 0).sum()} ({failed['rejected_peaks'].sum()} peaks)")
        failed_columns = ["ecg_id", "heart_axis", *SUPERCLASSES, *RHYTHM_COLUMNS]
        print(f"Written {save_csv(failed[failed_columns].to_dict('records'), out / 'failed_peaks')}")

    print(f"Written {save_csv(st.to_dict('records'), out / 'st_filter')}")
    without_st = sorted(set(table["ecg_id"]) - set(st["ecg_id"]))
    print(f"ST comparison: {st['ecg_id'].nunique()} records, missing values {st['max_abs_diff_uv'].isna().sum()}, records without usable beats {without_st}")
    worst = st[(st["cutoff_hz"] == 0.5) & st["ecg_id"].isin(table.loc[table["plausible"], "ecg_id"])].sort_values("max_abs_diff_uv")
    print("Largest ST level changes at 0.5 Hz (plausible rhythm only):")
    print(worst.tail(8)[["ecg_id", "lead", "beats", "reference_st_uv", "median_abs_diff_uv", "max_abs_diff_uv"]].to_string(index=False))
    print("ST level change caused by the high-pass, against a spline baseline through the PR segments (µV):")
    changed = st["reference_st_uv"].abs() >= ST_CHANGE_UV
    for cutoff in CUTOFFS_HZ:
        at = st["cutoff_hz"] == cutoff
        print(
            f"  {cutoff:4g} Hz  all leads: median {st.loc[at, 'median_abs_diff_uv'].median():6.1f}, "
            f"95th pct of max {st.loc[at, 'max_abs_diff_uv'].quantile(0.95):6.1f}   "
            f"|ST| >= {ST_CHANGE_UV:g} µV: median {st.loc[at & changed, 'median_abs_diff_uv'].median():6.1f}, "
            f"95th pct of max {st.loc[at & changed, 'max_abs_diff_uv'].quantile(0.95):6.1f}"
        )
    selected = [{"ecg_id": e, "role": role} for e, role in roles.items()]
    print(f"Written {save_csv(selected, out / 'records')}")

    apply_style()
    print(f"Written {save_figure(spectra_figure(f, power), out / 'spectra')}")
    print(f"Written {save_figure(st_summary_figure(st), out / 'st_filter')}")
    by_id = metadata.set_index("ecg_id")
    st_examples = []
    for name in ("STTC", "MI"):
        for e in evaluation.loc[evaluation["selected_for"] == name, "ecg_id"].head(2):
            signal, fs = load_recording(root, by_id.loc[e, "filename"])
            st_examples.append((int(e), name, signal, fs))
    for e in dict.fromkeys([15157, int(worst["ecg_id"].iloc[-1])]):
        signal, fs = load_recording(root, by_id.loc[e, "filename"])
        st_examples.append((e, "large ST change", signal, fs))
    print(f"Written {save_figure(st_example_figure(st_examples), out / 'st_examples')}")
    drifting = pool[pool["baseline_drift"]].head(N_DRIFT_EXAMPLES)
    examples = []
    for e, filename in zip(drifting["ecg_id"], drifting["filename"]):
        signal, fs = load_recording(root, filename)
        examples.append((int(e), signal[LEAD_II], fs))
    if examples:
        print(f"Written {save_figure(drift_figure(examples), out / 'drift_cutoffs')}")
    for e, role in roles.items():
        row = by_id.loc[e]
        signal, fs = load_recording(root, row["filename"])
        candidates, keep = r_peak_candidates(signal, fs)
        end = flat_tail_start(signal)
        classes, flags = labels_of(row)
        title = (
            f"ecg_id {e} | {role} | labels {classes} | axis {row['heart_axis'] or '-'} | {keep.sum()} peaks, {(~keep).sum()} rejected"
            f" | flat tail {1000 * (signal.shape[1] - end) / fs:.0f} ms" + (f" | flags: {flags}" if flags else "")
        )
        save_figure(record_figure(signal, fs, candidates[keep], candidates[~keep], end, title), out / "records" / f"{e}")
    print(f"Written {len(roles)} record figures to {out / 'records'}")


if __name__ == "__main__":
    main()
