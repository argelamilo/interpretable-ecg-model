from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from ecg_representation.config import resolve_path, save_csv
from ecg_representation.ptbxl import SUPERCLASSES, load_metadata, load_recording, screen_recording

COLUMNS = ["n_peaks", "hr_mean", "rr_min", "rr_max", "flat_tail_ms"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ptbxl")
    p.add_argument("--results", default="results/ptbxl")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    return p.parse_args()


def screen(filename: str, root: str) -> dict:
    signal, fs = load_recording(root, filename)
    return screen_recording(signal, fs)[1]


def main() -> None:
    args = parse_args()
    root = resolve_path(args.root)
    results = resolve_path(args.results)
    metadata = load_metadata(root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(screen, root=str(root)), metadata["filename"], chunksize=32))

    screening = pd.concat([metadata.reset_index(drop=True), pd.DataFrame(rows, columns=[*COLUMNS, "reason"])], axis=1)
    reasons = [
        "; ".join(r for r in ("pacemaker" if pacemaker else None, reason) if isinstance(r, str))
        for pacemaker, reason in zip(screening["pacemaker"], screening["reason"])
    ]
    screening["reason"] = reasons
    screening["included"] = screening["reason"] == ""
    columns = ["ecg_id", "fold", *SUPERCLASSES, "single_class", "pacemaker", *COLUMNS, "included", "reason"]
    print(f"Written {save_csv(screening[columns].to_dict('records'), results / 'screening')}")

    excluded = screening[~screening["included"]]
    print(f"{len(screening)} recordings: {screening['included'].sum()} included, {len(excluded)} excluded")
    for reason, count in excluded["reason"].value_counts().items():
        print(f"  {reason}: {count}")
    summary = []
    for name in SUPERCLASSES:
        present = screening[screening[name]]
        row = {"class": name, "total": len(present), "included": int(present["included"].sum())}
        row |= present.loc[~present["included"], "reason"].value_counts().to_dict()
        summary.append(row)
    summary = pd.DataFrame(summary).set_index("class").fillna(0).astype(int).reset_index()
    print(summary.to_string(index=False))
    print(f"Written {save_csv(summary.to_dict('records'), results / 'screening_summary')}")


if __name__ == "__main__":
    main()
