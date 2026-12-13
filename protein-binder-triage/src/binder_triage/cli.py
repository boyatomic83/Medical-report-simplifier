"""Command-line interface: ``triage <command>``.

    triage make-demo  --out demo [--n 500] [--with-rcsb]
    triage ingest     --pred demo/predictions --out manifest.csv
    triage run        --manifest demo/manifest.csv --out results [--top 48]
    triage optimize   --seq MKT... [--vector pET28a_cHis]
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, codon, filters, pipeline, vectors


def _add_threshold_args(p):
    p.add_argument("--plddt", type=float, default=85.0, help="min mean pLDDT")
    p.add_argument("--ipae", type=float, default=10.0, help="max interface PAE (A)")
    p.add_argument("--iptm", type=float, default=0.5, help="min ipTM")
    p.add_argument("--rmsd", type=float, default=1.5, help="max backbone Ca-RMSD (A)")


def _thresholds(args) -> filters.Thresholds:
    return filters.Thresholds(min_plddt=args.plddt, max_ipae=args.ipae,
                              min_iptm=args.iptm, max_rmsd=args.rmsd)


def cmd_make_demo(args):
    from . import demo
    info = demo.make_demo(args.out, n=args.n, seed=args.seed,
                          with_rcsb=args.with_rcsb)
    print(json.dumps(info, indent=2))


def cmd_ingest(args):
    df = pipeline.ingest_predictions(args.pred)
    df.to_csv(args.out, index=False)
    print(f"ingested {len(df)} designs -> {args.out}")
    print(df.head().to_string(index=False))


def cmd_run(args):
    info = pipeline.run(
        outdir=args.out, manifest=args.manifest, pred_dir=args.pred,
        thresholds=_thresholds(args), top_n=args.top,
        vector_name=args.vector, strategy=args.strategy,
        seed=args.seed, plots=not args.no_plots,
    )
    print(json.dumps(info, indent=2))
    print(f"\nWrote manifest.csv, funnel.csv, ranked.csv, orders.csv, "
          f"orders.fasta, report.md to {args.out}/")


def cmd_optimize(args):
    vec = vectors.get(args.vector)
    construct, opt = vectors.build_construct(args.seq, vec,
                                             strategy=args.strategy, seed=args.seed)
    print(f"vector           : {vec.name} ({vec.cloning})")
    print(f"ORF protein      : {construct.protein_orf}")
    print(f"insert ({construct.length_bp} bp) : {construct.insert_dna}")
    print(f"CAI              : {opt.cai}")
    print(f"GC               : {opt.gc:.1%}  (window {opt.gc_window_min:.0%}-{opt.gc_window_max:.0%})")
    print(f"sites removed    : {construct.sites_removed}")
    print(f"warnings         : {construct.warnings or 'none'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="triage",
                                description="De novo binder triage + DNA ordering (DBTL).")
    p.add_argument("--version", action="version", version=f"binder_triage {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("make-demo", help="generate a synthetic design campaign")
    d.add_argument("--out", default="demo")
    d.add_argument("--n", type=int, default=500)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--with-rcsb", action="store_true",
                   help="seed one example from a real RCSB structure (1CRN)")
    d.set_defaults(func=cmd_make_demo)

    g = sub.add_parser("ingest", help="parse AlphaFold/ESMFold outputs -> manifest")
    g.add_argument("--pred", required=True, help="directory of prediction files")
    g.add_argument("--out", default="manifest.csv")
    g.set_defaults(func=cmd_ingest)

    r = sub.add_parser("run", help="triage a manifest and emit DNA orders")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="CSV/JSON metrics manifest")
    src.add_argument("--pred", help="directory of prediction files (ingested first)")
    r.add_argument("--out", default="results")
    r.add_argument("--top", type=int, default=48, help="number of designs to order")
    r.add_argument("--vector", default="pET28a_cHis", choices=sorted(vectors.REGISTRY))
    r.add_argument("--strategy", default="max", choices=("max", "balanced"))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no-plots", action="store_true")
    _add_threshold_args(r)
    r.set_defaults(func=cmd_run)

    o = sub.add_parser("optimize", help="codon-optimise one sequence into a construct")
    o.add_argument("--seq", required=True, help="binder amino-acid sequence")
    o.add_argument("--vector", default="pET28a_cHis", choices=sorted(vectors.REGISTRY))
    o.add_argument("--strategy", default="max", choices=("max", "balanced"))
    o.add_argument("--seed", type=int, default=0)
    o.set_defaults(func=cmd_optimize)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
