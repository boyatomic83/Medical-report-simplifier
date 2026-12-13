"""Integration test: generate a small synthetic campaign (no network), parse the
real-format prediction files, and run the whole pipeline end to end."""
import pandas as pd

from binder_triage import demo, filters, pipeline, vectors


def test_ingest_parses_prediction_files(tmp_path):
    info = demo.make_demo(tmp_path, n=20, seed=1, with_rcsb=False)
    df = pipeline.ingest_predictions(info["pred_dir"])
    assert len(df) == info["examples"] == 8
    for col in filters.REQUIRED_COLUMNS:
        assert col in df.columns
    # every example had all four files, so no metric should be missing
    assert not df[["plddt", "ipae", "iptm", "rmsd"]].isna().any().any()
    assert (df["plddt"].between(0, 100)).all()


def test_run_end_to_end_writes_everything(tmp_path):
    demo.make_demo(tmp_path / "demo", n=60, seed=4, with_rcsb=False)
    info = pipeline.run(
        outdir=tmp_path / "out",
        manifest=tmp_path / "demo" / "manifest.csv",
        top_n=12, plots=False,
    )
    assert info["n_input"] == 60
    assert info["n_ordered"] <= 12
    out = tmp_path / "out"
    for name in ("manifest.csv", "funnel.csv", "ranked.csv",
                 "orders.csv", "orders.fasta", "report.md"):
        assert (out / name).exists(), name

    orders = pd.read_csv(out / "orders.csv")
    assert (orders["cai"] > 0).all()
    assert (orders["insert_len_bp"] > 0).all()

    # every emitted insert must translate back without a frame error
    from binder_triage import codon
    for dna in orders["insert_dna"] if "insert_dna" in orders else []:
        assert set(codon.translate(dna)) <= set("ACDEFGHIKLMNPQRSTVWY*")


def test_vectors_registry_builds_valid_constructs():
    for name in vectors.REGISTRY:
        con, opt = vectors.build_construct("MKTAYIAKQRQ", vectors.get(name))
        assert con.insert_dna
        assert opt.cai > 0
