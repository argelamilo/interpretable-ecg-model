"""Training loop of the VAE."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from ecg_representation.model import ParameterVAE, build_model

CHECKPOINT_FILE = "checkpoint.pt"
RUN_CONFIG_FILE = "run_config.json"
HISTORY_FILE = "history.json"
LOSS_TERMS = ("loss", "nll", "kl", "rmse")


@torch.no_grad()
def evaluate_loss(
    model: ParameterVAE, x: torch.Tensor, rr: torch.Tensor, *, batch_size: int, device: str
) -> dict[str, float]:
    model.eval()
    sums = dict.fromkeys(LOSS_TERMS, 0.0)
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size].to(device)
        terms = model.loss(batch, rr[start : start + batch_size].to(device))
        for key in LOSS_TERMS:
            sums[key] += float(terms[key]) * len(batch)
    return {key: value / len(x) for key, value in sums.items()}


def train_model(
    model: ParameterVAE,
    x_train: torch.Tensor,
    rr_train: torch.Tensor,
    x_val: torch.Tensor,
    rr_val: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    out_dir: str | Path,
    run_config: Mapping[str, Any],
    log: Callable[[str], None] = print,
) -> list[dict[str, float]]:
    """Adam training; saves the checkpoint with the lowest validation loss."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RUN_CONFIG_FILE).write_text(json.dumps(run_config, indent=2))
    torch.manual_seed(seed)
    model.to(device)
    loader = DataLoader(
        TensorDataset(x_train.float(), rr_train.float()),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    x_val, rr_val = x_val.float(), rr_val.float()
    history: list[dict[str, float]] = []
    best = math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.time()
        sums = dict.fromkeys(LOSS_TERMS, 0.0)
        for batch, rr in loader:
            batch = batch.to(device)
            terms = model.loss(batch, rr.to(device))
            if not torch.isfinite(terms["loss"]):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}.")
            optimiser.zero_grad(set_to_none=True)
            terms["loss"].backward()
            optimiser.step()
            for key in LOSS_TERMS:
                sums[key] += float(terms[key].detach()) * len(batch)
        train_stats = {key: value / len(x_train) for key, value in sums.items()}
        val_stats = evaluate_loss(model, x_val, rr_val, batch_size=batch_size, device=device)
        record = {
            "epoch": epoch,
            "seconds": time.time() - start,
            **{f"train_{key}": value for key, value in train_stats.items()},
            **{f"val_{key}": value for key, value in val_stats.items()},
        }
        history.append(record)
        log(
            f"epoch {epoch:3d}/{epochs}  train loss {train_stats['loss']:.1f}  val loss {val_stats['loss']:.1f}  "
            f"val rmse {val_stats['rmse']:.2e}  val kl {val_stats['kl']:.2f}  ({record['seconds']:.0f} s)"
        )
        if val_stats["loss"] < best:
            best = val_stats["loss"]
            torch.save(
                {"state_dict": model.state_dict(), "run_config": dict(run_config), "epoch": epoch},
                out_dir / CHECKPOINT_FILE,
            )
        (out_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2))
    return history


def load_run(run_dir: str | Path, device: str = "cpu") -> tuple[ParameterVAE, dict[str, Any]]:
    checkpoint = torch.load(Path(run_dir) / CHECKPOINT_FILE, map_location=device)
    model = build_model(checkpoint["run_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint["run_config"]
