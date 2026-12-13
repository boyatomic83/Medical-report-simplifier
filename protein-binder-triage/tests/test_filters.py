import pandas as pd
import pytest

from binder_triage import filters

SOLUBLE = "EKEKEKDKEKSKEKTKEKDKEK"      # hydrophilic, no Cys
STICKY = "LLLLLLLLVVVVVVIIIIFFWW"       # hydrophobic, long runs


def _df():
    return pd.DataFrame([
        # a clean winner
        dict(id="good", sequence=SOLUBLE, plddt=92, ipae=5, iptm=0.7, rmsd=1.0),
        # fails at the first stage
        dict(id="low_conf", sequence=SOLUBLE, plddt=70, ipae=5, iptm=0.7, rmsd=1.0),
        # folds, but no interface
        dict(id="no_iface", sequence=SOLUBLE, plddt=90, ipae=20, iptm=0.3, rmsd=1.0),
        # folds and docks, but not self-consistent
        dict(id="hi_rmsd", sequence=SOLUBLE, plddt=90, ipae=5, iptm=0.7, rmsd=3.0),
        # passes structure, fails developability
        dict(id="sticky", sequence=STICKY, plddt=90, ipae=5, iptm=0.7, rmsd=1.0),
    ])


def test_funnel_is_a_waterfall():
    annotated, funnel = filters.run_funnel(_df())
    # each stage's intake equals the previous stage's survivors
    for prev, cur in zip(funnel.itertuples(), funnel.iloc[1:].itertuples()):
        assert cur.n_in == prev.n_pass
    # only the clean winner survives the whole thing
    passed = annotated[annotated["passed"]]["id"].tolist()
    assert passed == ["good"]


def test_each_row_dies_at_the_expected_stage():
    annotated, _ = filters.run_funnel(_df())
    a = annotated.set_index("id")
    assert not a.loc["low_conf", "pass_confidence"]
    assert not a.loc["no_iface", "pass_interface"]
    assert not a.loc["hi_rmsd", "pass_self_consistency"]
    assert not a.loc["sticky", "pass_developability"]
    assert a.loc["good", "passed"]


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        filters.run_funnel(pd.DataFrame({"id": ["x"], "sequence": ["M"]}))


def test_ranking_prefers_better_metrics():
    annotated, _ = filters.run_funnel(_df())
    ranked = filters.rank(annotated)
    assert ranked.iloc[0]["id"] == "good"
    assert ranked["score"].is_monotonic_decreasing


def test_composite_score_monotonic():
    df = pd.DataFrame([
        dict(plddt=95, ipae=3, iptm=0.9, rmsd=0.5, gravy=-1, longest_hydrophobic_run=2),
        dict(plddt=86, ipae=9, iptm=0.55, rmsd=1.4, gravy=0.2, longest_hydrophobic_run=5),
    ])
    s = filters.composite_score(df)
    assert s.iloc[0] > s.iloc[1]
