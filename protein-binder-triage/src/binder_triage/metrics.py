"""Structure-quality and developability metrics used to triage designs.

These are the numbers a design campaign is filtered on. Two families:

**Structure-prediction confidence** (from AlphaFold2 / ESMFold re-prediction of
the designed sequence):

* ``mean_plddt`` -- per-residue confidence; a well-folded binder sits > ~85.
* ``interface_pae`` -- the mean Predicted Aligned Error across the binder/target
  interface ("ipAE"/"pae_interaction"); the single best in-silico predictor of a
  real binder (Bennett et al., *Nat. Commun.* 2023). Lower is better (< ~10 Å).
* ``ca_rmsd`` -- Ca RMSD between the designed backbone and the re-predicted
  structure ("self-consistency"); low RMSD means ProteinMPNN + AlphaFold agree
  the sequence folds to the shape RFdiffusion drew.

**Developability** (sequence-only red flags that pass AlphaFold but fail in the
wet lab -- the classic "high score, still aggregates" failure mode):

* GRAVY hydrophobicity, net charge, aromatic fraction, free cysteines,
  the longest hydrophobic run, and N-linked glycosylation sequons.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from . import pdb

# Kyte & Doolittle hydropathy
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
HYDROPHOBIC = set("AILMFWV")
AROMATIC = set("FWY")


# --- structure superposition ---------------------------------------------
def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Minimal Ca RMSD between two (N,3) point sets after optimal superposition.

    Classic Kabsch algorithm: centre both sets, take the SVD of the covariance
    matrix, and correct for reflection so the result is a proper rotation.
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if P.shape != Q.shape:
        raise ValueError(f"shape mismatch {P.shape} vs {Q.shape}")
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt((diff * diff).sum() / len(P)))


def ca_rmsd(design: pdb.Structure, refold: pdb.Structure,
            chain: str | None = None) -> float:
    """Ca RMSD between a designed backbone and its re-predicted structure."""
    P = design.ca_coords(chain)
    Q = refold.ca_coords(chain)
    n = min(len(P), len(Q))
    return kabsch_rmsd(P[:n], Q[:n])


def mean_plddt(structure: pdb.Structure, chain: str | None = None) -> float:
    return float(structure.plddt(chain).mean())


def interface_pae(pae: np.ndarray, binder_idx, target_idx) -> float:
    """Mean PAE across the binder<->target interface (symmetrised)."""
    pae = np.asarray(pae, float)
    bi = np.asarray(binder_idx, int)
    ti = np.asarray(target_idx, int)
    cross = np.concatenate([
        pae[np.ix_(bi, ti)].ravel(),
        pae[np.ix_(ti, bi)].ravel(),
    ])
    return float(cross.mean())


# --- sequence developability ---------------------------------------------
def gravy(seq: str) -> float:
    seq = seq.upper()
    vals = [KD_HYDRO[a] for a in seq if a in KD_HYDRO]
    return sum(vals) / len(vals) if vals else 0.0


def net_charge(seq: str) -> float:
    """Approximate net charge near pH 7 (termini + side chains)."""
    seq = seq.upper()
    pos = seq.count("K") + seq.count("R") + 0.1 * seq.count("H")
    neg = seq.count("D") + seq.count("E")
    return round(pos - neg, 2)  # + ~0 from balanced termini


def longest_hydrophobic_run(seq: str) -> int:
    best = run = 0
    for a in seq.upper():
        run = run + 1 if a in HYDROPHOBIC else 0
        best = max(best, run)
    return best


def n_glyc_sequons(seq: str) -> int:
    """Count N-X-[S/T], X != P (potential N-linked glycosylation sites)."""
    import re
    return len(re.findall(r"(?=N[^P][ST])", seq.upper()))


@dataclass
class Developability:
    length: int
    gravy: float
    net_charge: float
    aromatic_fraction: float
    free_cysteines: int
    longest_hydrophobic_run: int
    n_glyc_sequons: int

    def as_dict(self) -> dict:
        return asdict(self)


def developability(seq: str) -> Developability:
    seq = seq.upper()
    n = len(seq) or 1
    return Developability(
        length=len(seq),
        gravy=round(gravy(seq), 3),
        net_charge=net_charge(seq),
        aromatic_fraction=round(sum(seq.count(a) for a in AROMATIC) / n, 3),
        free_cysteines=seq.count("C"),
        longest_hydrophobic_run=longest_hydrophobic_run(seq),
        n_glyc_sequons=n_glyc_sequons(seq),
    )
