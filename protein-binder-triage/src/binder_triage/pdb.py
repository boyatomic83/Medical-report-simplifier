"""Minimal, dependency-light PDB parser.

Reads only what the triage pipeline needs out of a PDB file:

* C-alpha (CA) coordinates, ordered by residue, per chain;
* per-residue B-factors -- AlphaFold2 / ESMFold write per-residue **pLDDT**
  into the B-factor column, which is how we recover confidence from a model;
* chain IDs;
* the one-letter amino-acid sequence.

Keeping this in ~120 lines (instead of pulling in BioPython) means the core
pipeline runs with nothing but numpy, which matters when you are deploying a
filtering step onto a cheap CPU box next to a GPU design cluster.

PDB ATOM record columns (1-indexed, per the wwPDB spec)::

    record    1-6     atom name   13-16   x   31-38
    serial    7-11    altLoc      17      y   39-46
    (blank)   12      resName     18-20   z   47-54
    atom      13-16   chainID     22      occ 55-60
    ...       resSeq  23-26       iCode   27  tempFactor 61-66
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # common modified residues mapped to their parent
    "MSE": "M", "SEC": "C", "PYL": "K",
}


@dataclass
class Residue:
    chain: str
    resseq: int
    icode: str
    resname: str
    ca: Optional[tuple]      # (x, y, z) of the CA atom, or None
    bfactor: Optional[float] # B-factor of the CA atom (== pLDDT for AF/ESM)

    @property
    def one_letter(self) -> str:
        return THREE_TO_ONE.get(self.resname, "X")


class Structure:
    """An ordered collection of residues parsed from one PDB file."""

    def __init__(self, residues: list[Residue]):
        self.residues = residues

    # -- chain access -----------------------------------------------------
    def chains(self) -> list[str]:
        seen: list[str] = []
        for r in self.residues:
            if r.chain not in seen:
                seen.append(r.chain)
        return seen

    def by_chain(self, chain: Optional[str] = None) -> list[Residue]:
        if chain is None:
            return list(self.residues)
        return [r for r in self.residues if r.chain == chain]

    # -- derived arrays ---------------------------------------------------
    def ca_coords(self, chain: Optional[str] = None) -> np.ndarray:
        coords = [r.ca for r in self.by_chain(chain) if r.ca is not None]
        if not coords:
            raise ValueError(f"no CA atoms found for chain={chain!r}")
        return np.asarray(coords, dtype=float)

    def plddt(self, chain: Optional[str] = None) -> np.ndarray:
        """Per-residue CA B-factors == pLDDT for AlphaFold/ESMFold models."""
        vals = [r.bfactor for r in self.by_chain(chain)
                if r.ca is not None and r.bfactor is not None]
        if not vals:
            raise ValueError(f"no CA B-factors found for chain={chain!r}")
        return np.asarray(vals, dtype=float)

    def sequence(self, chain: Optional[str] = None) -> str:
        return "".join(r.one_letter for r in self.by_chain(chain))

    def __len__(self) -> int:
        return len(self.residues)


def parse_pdb(src) -> Structure:
    """Parse a PDB file path, ``Path``, or raw text into a :class:`Structure`.

    Only the first model is read (lines up to the first ``ENDMDL``), altLoc
    ``A``/blank is preferred, and ``HETATM`` records are ignored so ligands
    and waters do not pollute the chain sequence.
    """
    if isinstance(src, (str, Path)) and "\n" not in str(src) and Path(src).exists():
        text = Path(src).read_text()
    else:
        text = str(src)

    residues: list[Residue] = []
    index: dict[tuple, Residue] = {}

    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        resname = line[17:20].strip()
        chain = line[21].strip() or "A"
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        icode = line[26]
        key = (chain, resseq, icode)
        if key not in index:
            res = Residue(chain, resseq, icode, resname, None, None)
            index[key] = res
            residues.append(res)
        res = index[key]
        if line[12:16].strip() == "CA":
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                res.ca = (x, y, z)
                res.bfactor = float(line[60:66])
            except ValueError:
                pass

    return Structure(residues)
