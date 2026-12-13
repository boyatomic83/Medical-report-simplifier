"""The triage funnel: turn tens of thousands of designs into a few dozen orders.

A design campaign produces far more candidates than any lab can test. The job
of this module is the ruthless, *ordered* filtering that models real practice:

    confidence  ->  interface  ->  self-consistency  ->  developability

Each stage is applied only to the survivors of the previous one, so the result
is a waterfall ("of 10,000 designs, 3,100 fold confidently, 420 of those dock,
...") -- the attrition plot every design review opens with. Survivors are then
ranked by a composite score and the top-N are taken forward to DNA ordering.

Default thresholds follow the de novo binder literature:
pLDDT > 85, interface PAE < 10 A, ipTM > 0.5, backbone Ca-RMSD < 1.5 A.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import metrics

REQUIRED_COLUMNS = ("id", "sequence", "plddt", "ipae", "iptm", "rmsd")


@dataclass
class Thresholds:
    # structure-prediction confidence
    min_plddt: float = 85.0
    max_ipae: float = 10.0
    min_iptm: float = 0.5
    max_rmsd: float = 1.5
    # developability (sequence-only)
    max_gravy: float = 0.30
    max_hydrophobic_run: int = 6
    max_free_cysteines: int = 2  # also rejects an odd (unpaired) count

    def as_dict(self) -> dict:
        return asdict(self)


def annotate_developability(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-sequence developability columns (GRAVY, runs, cysteines, ...)."""
    df = df.copy()
    dev = df["sequence"].map(lambda s: metrics.developability(str(s)).as_dict())
    for key in ("gravy", "net_charge", "aromatic_fraction", "free_cysteines",
                "longest_hydrophobic_run", "n_glyc_sequons"):
        df[key] = [d[key] for d in dev]
    return df


def _stage_masks(df: pd.DataFrame, thr: Thresholds) -> dict[str, pd.Series]:
    odd_or_many_cys = (df["free_cysteines"] > thr.max_free_cysteines) | \
                      (df["free_cysteines"] % 2 == 1)
    return {
        "confidence": df["plddt"] >= thr.min_plddt,
        "interface": (df["ipae"] <= thr.max_ipae) & (df["iptm"] >= thr.min_iptm),
        "self_consistency": df["rmsd"] <= thr.max_rmsd,
        "developability": (df["gravy"] <= thr.max_gravy)
                          & (df["longest_hydrophobic_run"] <= thr.max_hydrophobic_run)
                          & (~odd_or_many_cys),
    }


def run_funnel(df: pd.DataFrame, thr: Thresholds | None = None):
    """Apply the ordered funnel.

    Returns ``(annotated, funnel)`` where ``annotated`` gains per-stage boolean
    columns plus ``passed``, and ``funnel`` is a per-stage attrition table.
    """
    thr = thr or Thresholds()
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    if "gravy" not in df.columns:
        df = annotate_developability(df)

    masks = _stage_masks(df, thr)
    annotated = df.copy()

    surviving = pd.Series(True, index=df.index)
    rows = [{"stage": "input", "n_in": len(df), "n_pass": len(df),
             "n_fail": 0, "pass_rate": 1.0}]
    for stage, mask in masks.items():
        n_in = int(surviving.sum())
        passed_here = surviving & mask
        annotated[f"pass_{stage}"] = mask
        n_pass = int(passed_here.sum())
        rows.append({
            "stage": stage, "n_in": n_in, "n_pass": n_pass,
            "n_fail": n_in - n_pass,
            "pass_rate": round(n_pass / n_in, 4) if n_in else 0.0,
        })
        surviving = passed_here

    annotated["passed"] = surviving
    funnel = pd.DataFrame(rows)
    return annotated, funnel


# --- ranking --------------------------------------------------------------
DEFAULT_WEIGHTS = {"plddt": 1.0, "ipae": 1.2, "iptm": 1.0, "rmsd": 1.0,
                   "developability": 0.5}


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def composite_score(df: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    """Blend metrics into a single 0-1 'goodness' score for ranking."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    g_plddt = _clip01((df["plddt"] - 50.0) / 50.0)
    g_ipae = _clip01((15.0 - df["ipae"]) / 15.0)
    g_iptm = _clip01(df["iptm"])
    g_rmsd = _clip01((3.0 - df["rmsd"]) / 3.0)
    dev_penalty = _clip01(df.get("longest_hydrophobic_run", 0) / 12.0) \
        + _clip01(df.get("gravy", 0).clip(lower=0) / 1.0)
    g_dev = _clip01(1.0 - dev_penalty)
    total = (w["plddt"] * g_plddt + w["ipae"] * g_ipae + w["iptm"] * g_iptm
             + w["rmsd"] * g_rmsd + w["developability"] * g_dev)
    return total / sum(w.values())


def rank(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    out = df.copy()
    out["score"] = composite_score(out, weights).round(4)
    return out.sort_values("score", ascending=False).reset_index(drop=True)
