"""End-to-end orchestration: predictions/manifest -> triage -> DNA orders.

``ingest_predictions`` parses a directory of AlphaFold/ESMFold outputs into a
metrics manifest (this is the step that actually reads PDB B-factors and PAE
matrices). ``run`` takes a manifest the rest of the way: developability
annotation, the funnel, ranking, and DNA-order generation, writing every
intermediate so the whole campaign is auditable.

Expected per-design prediction files in a directory (id = ``design_0001`` ...):

    {id}.pdb            predicted complex; chain A = binder, chain B = target
    {id}_scores.json    {"ptm":.., "iptm":.., "binder_chain":"A", ...}
    {id}_pae.json       {"pae": [[..]], optional "binder_index"/"target_index"}
    {id}_design.pdb     the RFdiffusion backbone (binder), for Ca-RMSD
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import filters, metrics, order, pdb, vectors


# --- ingest predictions ---------------------------------------------------
def _load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def ingest_predictions(pred_dir: str | Path) -> pd.DataFrame:
    pred_dir = Path(pred_dir)
    pdbs = sorted(p for p in pred_dir.glob("*.pdb") if not p.stem.endswith("_design"))
    rows = []
    for pdb_path in pdbs:
        design_id = pdb_path.stem
        pred = pdb.parse_pdb(pdb_path)
        scores = _load_json(pred_dir / f"{design_id}_scores.json")
        bchain = scores.get("binder_chain", "A")
        tchain = scores.get("target_chain", "B")

        binder_seq = pred.sequence(bchain)
        plddt = metrics.mean_plddt(pred, bchain)
        iptm = scores.get("iptm", np.nan)

        ipae = np.nan
        pae_data = _load_json(pred_dir / f"{design_id}_pae.json")
        if pae_data:
            pae = np.asarray(pae_data["pae"], float)
            if "binder_index" in pae_data and "target_index" in pae_data:
                bi, ti = pae_data["binder_index"], pae_data["target_index"]
            else:
                lb = len(pred.by_chain(bchain))
                lt = len(pred.by_chain(tchain))
                bi, ti = list(range(lb)), list(range(lb, lb + lt))
            ipae = metrics.interface_pae(pae, bi, ti)

        rmsd = np.nan
        design_path = pred_dir / f"{design_id}_design.pdb"
        if design_path.exists():
            rmsd = metrics.ca_rmsd(pdb.parse_pdb(design_path), pred, bchain)

        rows.append({
            "id": design_id, "sequence": binder_seq,
            "plddt": round(float(plddt), 2),
            "ipae": round(float(ipae), 2),
            "iptm": round(float(iptm), 3),
            "rmsd": round(float(rmsd), 3),
        })
    return pd.DataFrame(rows)


# --- manifest IO ----------------------------------------------------------
def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".json":
        df = pd.DataFrame(json.loads(path.read_text()))
    else:
        df = pd.read_csv(path)
    for col in ("plddt", "ipae", "iptm", "rmsd"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# --- markdown helpers -----------------------------------------------------
def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([head, sep, *body])


def write_report(outdir: Path, thr: filters.Thresholds, funnel: pd.DataFrame,
                 ranked: pd.DataFrame, orders: pd.DataFrame,
                 top_n: int, vector: vectors.Vector) -> None:
    n_pass = int(ranked["passed"].sum()) if "passed" in ranked else len(ranked)
    top_cols = ["id", "passed", "score", "plddt", "ipae", "iptm", "rmsd",
                "gravy", "free_cysteines", "longest_hydrophobic_run"]
    top = ranked.head(min(10, len(ranked)))[top_cols].copy()
    for c in ("score", "plddt", "ipae", "iptm", "rmsd", "gravy"):
        top[c] = top[c].round(3)
    lines = [
        "# Binder triage report",
        "",
        f"- Designs in: **{int(funnel.iloc[0]['n_in'])}**",
        f"- Passed full funnel: **{n_pass}**",
        f"- Ordered (top-N): **{len(orders)}** into `{vector.name}` ({vector.cloning})",
        "",
        "## Thresholds",
        "",
        _df_to_md(pd.DataFrame([thr.as_dict()])),
        "",
        "## Attrition funnel",
        "",
        _df_to_md(funnel),
        "",
        "## Top-ranked designs",
        "",
        "_Ranked by composite score; `passed` = survived the full funnel. "
        "A high score with `passed=False` is usually a confident fold vetoed "
        "on developability (the 'great score, won't express' case)._",
        "",
        _df_to_md(top),
        "",
        "## DNA order summary",
        "",
        _df_to_md(orders[["name", "insert_len_bp", "gc_percent", "cai",
                          "sites_removed", "n_warnings"]].head(10).round(3)),
        "",
        "_Full orders in `orders.csv` / `orders.fasta`._",
        "",
    ]
    (outdir / "report.md").write_text("\n".join(lines))


# --- top-level run --------------------------------------------------------
def run(outdir: str | Path, manifest: str | Path | None = None,
        pred_dir: str | Path | None = None,
        thresholds: filters.Thresholds | None = None,
        top_n: int = 48, vector_name: str = "pET28a_cHis",
        strategy: str = "max", seed: int = 0, plots: bool = True) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    thr = thresholds or filters.Thresholds()
    vec = vectors.get(vector_name)

    if manifest is not None:
        df = load_manifest(manifest)
    elif pred_dir is not None:
        df = ingest_predictions(pred_dir)
    else:
        raise ValueError("provide either manifest or pred_dir")
    df.to_csv(outdir / "manifest.csv", index=False)

    annotated, funnel = filters.run_funnel(df, thr)
    annotated.to_csv(outdir / "designs_annotated.csv", index=False)
    funnel.to_csv(outdir / "funnel.csv", index=False)

    survivors = annotated[annotated["passed"]].copy()
    ranked_all = filters.rank(annotated)
    ranked_survivors = filters.rank(survivors) if len(survivors) else survivors
    ranked_all.to_csv(outdir / "ranked.csv", index=False)

    pool = ranked_survivors if len(ranked_survivors) else ranked_all
    orders = order.build_order_table(pool, vec, top_n=top_n,
                                     strategy=strategy, seed=seed)
    order.write_order_sheet(orders, outdir / "orders.csv")
    order.write_fasta(orders, outdir / "orders.fasta")

    write_report(outdir, thr, funnel, ranked_all, orders, top_n, vec)

    if plots:
        try:
            from . import viz
            viz.make_plots(annotated, funnel, thr, outdir)
        except Exception as exc:  # pragma: no cover - plotting is optional
            (outdir / "PLOTS_SKIPPED.txt").write_text(f"plots skipped: {exc}\n")

    return {
        "n_input": len(df),
        "n_passed": int(annotated["passed"].sum()),
        "n_ordered": len(orders),
        "outdir": str(outdir),
    }
