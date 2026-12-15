from __future__ import annotations

import numpy as np
import torch

LEADS: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
INDEPENDENT: tuple[str, ...] = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
DEPENDENT: tuple[str, ...] = ("III", "aVR", "aVL", "aVF")


def dependent_from_limb(lead_i, lead_ii) -> dict:
    return {
        "III": lead_ii - lead_i,
        "aVR": -(lead_i + lead_ii) / 2,
        "aVL": lead_i - lead_ii / 2,
        "aVF": lead_ii - lead_i / 2,
    }


def complete_leads(independent):
    by_name = {name: independent[..., j, :] for j, name in enumerate(INDEPENDENT)}
    by_name |= dependent_from_limb(by_name["I"], by_name["II"])
    stack = torch.stack if isinstance(independent, torch.Tensor) else np.stack
    return stack([by_name[name] for name in LEADS], -2)


def dependent_lead_residuals(signal: np.ndarray) -> dict[str, np.ndarray]:
    derived = dependent_from_limb(signal[..., LEADS.index("I"), :], signal[..., LEADS.index("II"), :])
    return {name: signal[..., LEADS.index(name), :] - derived[name] for name in DEPENDENT}
