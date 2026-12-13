"""Generate a realistic (but SYNTHETIC) design campaign to exercise the pipeline.

No GPU is needed to *demonstrate* triage + ordering, only to *produce* real
RFdiffusion/ProteinMPNN/AlphaFold outputs. So this module fabricates a campaign
with a believable mixture of good designs and junk, and -- importantly -- writes
a handful of designs out as real-format prediction files (PDB with pLDDT in the
B-factor column, a PAE matrix, a scores JSON) so the ingester parses genuine
files, not a shortcut.

>>> EVERYTHING THIS MODULE WRITES IS SYNTHETIC DEMO DATA, NOT REAL PREDICTIONS. <<<

With ``with_rcsb=True`` one example is seeded from a real PDB structure
downloaded from the RCSB (default 1CRN, crambin) so the Ca-RMSD self-consistency
step runs on real coordinates.
"""
from __future__ import annotations

import json
import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import pdb, pipeline

ONE_TO_THREE = {o: t for t, o in pdb.THREE_TO_ONE.items() if t not in ("MSE", "SEC", "PYL")}

# amino-acid backgrounds: "good" favours soluble, well-behaved residues;
# "junk" is hydrophobic/cysteine-heavy so developability flags actually fire.
_GOOD = "EEKKAALLSSTTDDRRQQNNGGVVII"      # weighted by repetition
_JUNK = "FFIILLVVWWYYMMCCAAGGSSLLVV"


def _sample_seq(rng, length, good):
    alphabet = _GOOD if good else _JUNK
    seq = "".join(rng.choice(list(alphabet)) for _ in range(length))
    if not good:
        if rng.random() < 0.5:  # bury a long hydrophobic stretch
            i = rng.integers(0, max(1, length - 10))
            seq = seq[:i] + "".join(rng.choice(list("ILVFW")) for _ in range(9)) + seq[i + 9:]
        if rng.random() < 0.35:  # add an unpaired cysteine
            i = rng.integers(0, length)
            seq = seq[:i] + "C" + seq[i + 1:]
    return seq[:length]


def _metrics(rng, good):
    if good:
        return dict(plddt=np.clip(rng.normal(90, 3), 50, 99),
                    ipae=max(1.0, rng.normal(6, 1.8)),
                    iptm=float(np.clip(rng.normal(0.72, 0.07), 0.05, 0.98)),
                    rmsd=max(0.3, rng.normal(1.0, 0.3)))
    return dict(plddt=np.clip(rng.normal(68, 13), 30, 99),
                ipae=max(1.0, rng.normal(17, 6)),
                iptm=float(np.clip(rng.normal(0.38, 0.13), 0.02, 0.95)),
                rmsd=max(0.4, rng.normal(2.6, 1.1)))


# --- tiny PDB writer ------------------------------------------------------
def _helix(n, offset=(0.0, 0.0, 0.0)):
    t = np.arange(n)
    turn = np.deg2rad(100.0)
    x = 2.3 * np.cos(turn * t) + offset[0]
    y = 2.3 * np.sin(turn * t) + offset[1]
    z = 1.5 * t + offset[2]
    return np.stack([x, y, z], axis=1)


def _write_ca_pdb(path, chains):
    """chains: list of (chain_id, seq, coords[N,3], bfactors[N])."""
    lines, serial = [], 1
    for chain_id, seq, coords, bf in chains:
        for i, (aa, xyz, b) in enumerate(zip(seq, coords, bf), start=1):
            resn = ONE_TO_THREE.get(aa, "GLY")
            x, y, z = xyz
            lines.append(
                "ATOM  " + f"{serial:>5}" + " " + f"{'CA':<4}" + " " +
                f"{resn:>3}" + " " + chain_id + f"{i:>4}" + "    " +
                f"{x:8.3f}{y:8.3f}{z:8.3f}" + f"{1.00:6.2f}{b:6.2f}" +
                "           C"
            )
            serial += 1
        lines.append("TER")
    Path(path).write_text("\n".join(lines) + "\n")


def _write_pae(path, lb, lt, ipae, rng):
    n = lb + lt
    pae = np.abs(rng.normal(4.0, 1.0, size=(n, n)))      # confident intra-chain
    inter = np.abs(rng.normal(ipae, 1.0, size=(lb, lt)))  # interface block
    pae[:lb, lb:] = inter
    pae[lb:, :lb] = inter.T
    np.fill_diagonal(pae, 0.0)
    Path(path).write_text(json.dumps({
        "pae": np.round(pae, 2).tolist(),
        "binder_index": list(range(lb)),
        "target_index": list(range(lb, n)),
        "_note": "SYNTHETIC demo PAE matrix, not a real prediction",
    }))


def _fetch_rcsb(pdb_id, dest):
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    ctx = ssl.create_default_context()
    ca = "/root/.ccr/ca-bundle.crt"
    if Path(ca).exists():
        ctx.load_verify_locations(ca)
    with urllib.request.urlopen(url, context=ctx, timeout=60) as resp:
        Path(dest).write_bytes(resp.read())


# --- main entry point -----------------------------------------------------
def make_demo(outdir, n=500, seed=7, n_examples=8, p_good=0.14,
              with_rcsb=False, rcsb_id="1CRN", target_len=100):
    outdir = Path(outdir)
    pred_dir = outdir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    target_seq = _sample_seq(rng, target_len, good=True)
    target_coords = _helix(target_len, offset=(25.0, 0.0, 0.0))
    target_bf = np.clip(rng.normal(90, 2, target_len), 50, 99)

    labels = ["good" if rng.random() < p_good else "junk" for _ in range(n)]
    labels[0] = "good"  # guarantee at least one strong hit

    # real structure (optional) seeds example #1
    real_seq = real_coords = None
    if with_rcsb:
        ref_dir = outdir / "reference"
        ref_dir.mkdir(exist_ok=True)
        ref_path = ref_dir / f"{rcsb_id.lower()}.pdb"
        _fetch_rcsb(rcsb_id, ref_path)
        real = pdb.parse_pdb(ref_path)
        chain0 = real.chains()[0]
        real_coords = real.ca_coords(chain0)
        real_seq = real.sequence(chain0)

    # 1) write example prediction files for the first n_examples designs
    example_ids = []
    for idx in range(min(n_examples, n)):
        did = f"demo_{idx + 1:04d}"
        example_ids.append(did)
        good = labels[idx] == "good"
        m = _metrics(rng, good)

        if idx == 0 and real_seq is not None:
            seq, design = real_seq, real_coords
        else:
            L = int(rng.integers(55, 76))
            seq, design = _sample_seq(rng, L, good), _helix(L)
        L = len(seq)

        # refold = design backbone + noise that shrinks with confidence
        noise = max(0.1, (100.0 - m["plddt"]) / 45.0)
        refold = design + rng.normal(0, noise, size=design.shape)
        binder_bf = np.clip(rng.normal(m["plddt"], 3, L), 20, 99)

        _write_ca_pdb(pred_dir / f"{did}.pdb",
                      [("A", seq, refold, binder_bf),
                       ("B", target_seq, target_coords, target_bf)])
        _write_ca_pdb(pred_dir / f"{did}_design.pdb",
                      [("A", seq, design, binder_bf)])
        _write_pae(pred_dir / f"{did}_pae.json", L, target_len, m["ipae"], rng)
        (pred_dir / f"{did}_scores.json").write_text(json.dumps({
            "ptm": round(float(np.clip(rng.normal(0.75, 0.08), 0, 0.98)), 3),
            "iptm": round(m["iptm"], 3),
            "binder_chain": "A", "target_chain": "B",
            "ground_truth": labels[idx],
            "_note": "SYNTHETIC demo scores, not a real prediction",
        }))

    # 2) ingest the example files -> authoritative rows from the real parsers
    example_df = pipeline.ingest_predictions(pred_dir)
    gt = {did: labels[i] for i, did in enumerate(example_ids)}
    example_df["ground_truth"] = example_df["id"].map(gt)
    example_df["is_example"] = True

    # 3) fabricate the remaining rows directly as a metrics table
    rows = []
    for idx in range(len(example_ids), n):
        did = f"demo_{idx + 1:04d}"
        good = labels[idx] == "good"
        L = int(rng.integers(55, 76))
        seq = _sample_seq(rng, L, good)
        m = _metrics(rng, good)
        rows.append({
            "id": did, "sequence": seq,
            "plddt": round(m["plddt"], 2), "ipae": round(m["ipae"], 2),
            "iptm": round(m["iptm"], 3), "rmsd": round(m["rmsd"], 3),
            "ground_truth": labels[idx], "is_example": False,
        })
    synth_df = pd.DataFrame(rows)

    manifest = pd.concat([example_df, synth_df], ignore_index=True)
    manifest["length"] = manifest["sequence"].str.len()
    manifest_path = outdir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    (outdir / "README_DEMO.txt").write_text(
        "SYNTHETIC demonstration data generated by binder_triage.demo.\n"
        f"- {n} designs ({sum(l == 'good' for l in labels)} labelled 'good')\n"
        f"- {len(example_ids)} written as real-format prediction files in predictions/\n"
        f"- real RCSB seed: {rcsb_id if with_rcsb else 'none'}\n"
        "These are NOT real structure predictions. Replace with real\n"
        "RFdiffusion + ProteinMPNN + AlphaFold outputs for real work.\n"
    )
    return {"manifest": str(manifest_path), "n": n,
            "n_good": int(sum(l == "good" for l in labels)),
            "examples": len(example_ids), "pred_dir": str(pred_dir)}
