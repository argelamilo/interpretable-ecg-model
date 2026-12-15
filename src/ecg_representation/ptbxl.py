from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import butter, filtfilt, find_peaks, lfilter, lfilter_zi

from ecg_representation.leads import INDEPENDENT, LEADS

SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
QUALITY_FLAGS: tuple[str, ...] = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "pacemaker")
LEAD_II = LEADS.index("II")
INDEPENDENT_INDEX = [LEADS.index(name) for name in INDEPENDENT]
MIN_PEAKS = 3
PLAUSIBLE_RR_S = (0.25, 2.5)
PEAK_SEARCH_S = 0.05
HIGHPASS_HZ = 0.5
MIN_FLAT_SAMPLES = 5
DETECTION_PAD_S = 1.0
SCALE_WINDOW_S = 2.5
LEAD_CLIP = 3.0
DROPPED_LEADS = 2
MIN_PEAK_FRACTION = 0.3
CANDIDATE_FRACTION = 0.1
QRS_BAND_HZ = (5.0, 15.0)
INTEGRATION_S = 0.08
REFRACTORY_S = 0.25
T_WAVE_WINDOW_S = 0.36
T_WAVE_FRACTION = 0.5
EDGE_MARGIN_S = 0.1
FIT_MARGIN_S = 1.0


def load_metadata(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    database = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diagnostic = statements.loc[statements["diagnostic"] == 1, "diagnostic_class"]
    labels = np.zeros((len(database), len(SUPERCLASSES)), dtype=bool)
    statements = []
    for row, codes in enumerate(database["scp_codes"]):
        codes = ast.literal_eval(codes)
        statements.append(", ".join(codes))
        for code in codes:
            if code in diagnostic.index:
                labels[row, SUPERCLASSES.index(diagnostic[code])] = True
    metadata = pd.DataFrame(
        {
            "ecg_id": database.index.to_numpy(),
            "fold": database["strat_fold"].to_numpy(),
            "filename": database["filename_hr"].to_numpy(),
            "statements": statements,
            "heart_axis": database["heart_axis"].fillna("").to_numpy(),
        }
    )
    for j, name in enumerate(SUPERCLASSES):
        metadata[name] = labels[:, j]
    metadata["single_class"] = labels.sum(axis=1) == 1
    for flag in QUALITY_FLAGS:
        metadata[flag] = database[flag].notna().to_numpy()
    return metadata


def select_records(metadata: pd.DataFrame, per_class: int, folds=range(1, 9), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = metadata[metadata["fold"].isin(list(folds)) & ~metadata["pacemaker"]]
    chosen, roles = [], []
    for name in SUPERCLASSES:
        candidates = pool.loc[pool[name] & ~pool["ecg_id"].isin(chosen), "ecg_id"].to_numpy()
        chosen += [int(e) for e in rng.choice(candidates, size=per_class, replace=False)]
        roles += [name] * per_class
    selected = metadata.set_index("ecg_id").loc[chosen].reset_index()
    selected.insert(1, "selected_for", roles)
    return selected


def load_recording(root: str | Path, filename: str) -> tuple[np.ndarray, float]:
    signal, fields = wfdb.rdsamp(str(Path(root) / filename))
    return signal.T.astype(np.float64), float(fields["fs"])


def highpass(signal: np.ndarray, fs: float, cutoff_hz: float = HIGHPASS_HZ) -> np.ndarray:
    b, a = butter(2, cutoff_hz, "highpass", fs=fs)
    return filtfilt(b, a, signal, axis=-1)


def _causal(x: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(x, n=2 * n) * torch.fft.rfft(response, n=2 * n), n=2 * n)[..., :n]


def highpass_tensor(signal: torch.Tensor, fs: float, cutoff_hz: float = HIGHPASS_HZ) -> torch.Tensor:
    b, a = butter(2, cutoff_hz, "highpass", fs=fs)
    pad = 3 * max(len(a), len(b))
    n = signal.shape[-1] + 2 * pad
    impulse = torch.from_numpy(lfilter(b, a, np.eye(1, n)[0]))
    initial = torch.from_numpy(lfilter(b, a, np.zeros(n), zi=lfilter_zi(b, a))[0])
    first, last = signal[..., :1], signal[..., -1:]
    extended = torch.cat([2 * first - signal[..., 1 : pad + 1].flip(-1), signal, 2 * last - signal[..., -pad - 1 : -1].flip(-1)], dim=-1)
    forward = _causal(extended, impulse) + extended[..., :1] * initial
    backward = forward.flip(-1)
    backward = _causal(backward, impulse) + backward[..., :1] * initial
    return backward.flip(-1)[..., pad:-pad]


def fit_window(peaks: np.ndarray, end: int, fs: float = 500.0, margin_s: float = 0.0) -> tuple[int, int]:
    margin = round(margin_s * fs)
    return int(peaks[0]) + margin, min(int(peaks[-1]), end - 1) + 1 - margin


def flat_tail_start(signal: np.ndarray) -> int:
    n = signal.shape[-1]
    changing = np.flatnonzero(np.any(signal != signal[:, -1:], axis=0))
    start = int(changing[-1]) + 1 if len(changing) else 0
    return start if n - start >= MIN_FLAT_SAMPLES else n


def _window_level(x: np.ndarray, fs: float) -> np.ndarray:
    n = x.shape[-1]
    width = min(int(SCALE_WINDOW_S * fs), n)
    windows = n // width
    return np.median(np.abs(x[..., : windows * width]).reshape(*x.shape[:-1], windows, width).max(axis=-1), axis=-1)


def _combined(signal: np.ndarray, fs: float, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    n = signal.shape[-1]
    pad = min(int(DETECTION_PAD_S * fs), n - 1)
    padded = np.pad(signal[INDEPENDENT_INDEX], ((0, 0), (pad, pad)), mode="reflect")
    x = filtfilt(b, a, padded, axis=-1)[:, pad : pad + n]
    normalized = np.clip(x / np.maximum(_window_level(x, fs), 1e-3)[:, None], -LEAD_CLIP, LEAD_CLIP)
    kept = np.sort(normalized**2, axis=0)[: len(x) - DROPPED_LEADS]
    return np.sqrt(kept.mean(axis=0))


def qrs_magnitude(signal: np.ndarray, fs: float) -> np.ndarray:
    return _combined(signal, fs, *butter(2, HIGHPASS_HZ, "highpass", fs=fs))


def qrs_energy(signal: np.ndarray, fs: float) -> np.ndarray:
    combined = _combined(signal, fs, *butter(2, QRS_BAND_HZ, "bandpass", fs=fs))
    width = max(int(round(INTEGRATION_S * fs)), 1)
    return np.convolve(combined, np.ones(width) / width, mode="same")


def r_peak_candidates(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    valid = signal[:, : flat_tail_start(signal)]
    energy = qrs_energy(valid, fs)
    magnitude = qrs_magnitude(valid, fs)
    level = _window_level(energy, fs)
    found, _ = find_peaks(energy, height=CANDIDATE_FRACTION * level, distance=max(int(REFRACTORY_S * fs), 1))
    margin = int(round(EDGE_MARGIN_S * fs))
    keep = (energy[found] >= MIN_PEAK_FRACTION * level) & (found >= margin) & (found < len(energy) - margin)
    previous = None
    for i, d in enumerate(found):
        if not keep[i]:
            continue
        if previous is not None and d - previous < T_WAVE_WINDOW_S * fs and energy[d] < T_WAVE_FRACTION * energy[previous]:
            keep[i] = False
            continue
        previous = d
    search = int(round(PEAK_SEARCH_S * fs))
    refined = np.array([max(d - search, 0) + int(np.argmax(magnitude[max(d - search, 0) : d + search + 1])) for d in found], dtype=int)
    peaks, first = np.unique(refined, return_index=True)
    return peaks, keep[first]


def r_peaks(signal: np.ndarray, fs: float) -> np.ndarray:
    peaks, keep = r_peak_candidates(signal, fs)
    return peaks[keep]


def exclusion_reason(rr: np.ndarray) -> str | None:
    if len(rr) < MIN_PEAKS - 1:
        return f"fewer than {MIN_PEAKS} R peaks"
    if rr.min() < PLAUSIBLE_RR_S[0]:
        return f"RR below {PLAUSIBLE_RR_S[0]:g} s"
    if rr.max() > PLAUSIBLE_RR_S[1]:
        return f"RR above {PLAUSIBLE_RR_S[1]:g} s"
    return None


def screen_recording(signal: np.ndarray, fs: float) -> tuple[np.ndarray, dict]:
    if not np.isfinite(signal).all():
        return np.zeros(0, dtype=int), {"reason": "non-finite samples"}
    peaks = r_peaks(signal, fs)
    rr = np.diff(peaks) / fs
    row = {
        "n_peaks": len(peaks),
        "hr_mean": 60.0 / rr.mean() if len(rr) else np.nan,
        "rr_min": rr.min() if len(rr) else np.nan,
        "rr_max": rr.max() if len(rr) else np.nan,
        "flat_tail_ms": 1000.0 * (signal.shape[1] - flat_tail_start(signal)) / fs,
        "reason": exclusion_reason(rr),
    }
    return peaks, row
