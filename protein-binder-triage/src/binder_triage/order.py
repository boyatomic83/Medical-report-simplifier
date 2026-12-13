"""Emit synthesis-ready DNA orders (FASTA + a vendor-style order sheet).

The end of the "Build" translation: take the ranked survivors, wrap each in an
expression construct, and write out exactly what you would paste into a Twist
Bioscience / IDT bulk gene order -- one row per construct, with the QC columns
(length, GC, CAI, flagged issues) a vendor and your future self will want.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import codon, vectors


def make_order_record(design_id: str, binder_seq: str, vector: vectors.Vector,
                      strategy: str = "max", seed: int = 0,
                      score: float | None = None) -> dict:
    construct, opt = vectors.build_construct(binder_seq, vector, strategy, seed)
    return {
        "name": f"{design_id}_{vector.name}",
        "design_id": design_id,
        "score": score,
        "protein_len_aa": len(construct.protein_orf),
        "insert_len_bp": construct.length_bp,
        "gc_percent": round(codon.gc_content(construct.insert_dna) * 100, 1),
        "cai": opt.cai,
        "longest_homopolymer": opt.longest_homopolymer,
        "sites_removed": len(construct.sites_removed),
        "n_warnings": len(construct.warnings),
        "warnings": "; ".join(construct.warnings),
        "vector": vector.name,
        "cloning": vector.cloning,
        "insert_dna": construct.insert_dna,
        "protein_orf": construct.protein_orf,
        "binder_sequence": binder_seq,
    }


def build_order_table(ranked: pd.DataFrame, vector: vectors.Vector,
                      top_n: int = 48, strategy: str = "max",
                      seed: int = 0) -> pd.DataFrame:
    chosen = ranked.head(top_n)
    records = [
        make_order_record(
            str(row["id"]), str(row["sequence"]), vector,
            strategy=strategy, seed=seed,
            score=float(row["score"]) if "score" in row else None,
        )
        for _, row in chosen.iterrows()
    ]
    return pd.DataFrame.from_records(records)


def write_fasta(orders: pd.DataFrame, path: str | Path,
                seq_col: str = "insert_dna", name_col: str = "name") -> None:
    lines = []
    for _, r in orders.iterrows():
        seq = r[seq_col]
        lines.append(f">{r[name_col]} len={len(seq)}bp cai={r.get('cai','')}")
        for i in range(0, len(seq), 60):
            lines.append(seq[i:i + 60])
    Path(path).write_text("\n".join(lines) + "\n")


ORDER_SHEET_COLUMNS = [
    "name", "insert_dna", "insert_len_bp", "gc_percent", "cai",
    "longest_homopolymer", "sites_removed", "vector", "cloning",
    "protein_len_aa", "score", "warnings",
]


def write_order_sheet(orders: pd.DataFrame, path: str | Path) -> None:
    cols = [c for c in ORDER_SHEET_COLUMNS if c in orders.columns]
    orders[cols].to_csv(path, index=False)
