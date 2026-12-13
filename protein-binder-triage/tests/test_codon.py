import pytest

from binder_triage import codon

SEQS = [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG",
    "GSGSEVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLE",
    "ACDEFGHIKLMNPQRSTVWY",
]


@pytest.mark.parametrize("seq", SEQS)
@pytest.mark.parametrize("strategy", ["max", "balanced"])
def test_backtranslation_roundtrips(seq, strategy):
    r = codon.optimize(seq, strategy=strategy, seed=1)
    assert codon.translate(r.dna) == seq
    assert len(r.dna) == 3 * len(seq)


def test_max_strategy_is_cai_optimal():
    r = codon.optimize("ACDEFGHIKLMNPQRSTVWY", strategy="max")
    assert r.cai == pytest.approx(1.0, abs=1e-6)


def test_balanced_cai_is_below_one():
    r = codon.optimize(SEQS[0], strategy="balanced", seed=2)
    assert 0.0 < r.cai < 1.0


def test_restriction_site_is_removed():
    # His+Met optimises to CAT|ATG == NdeI; the optimiser must recode it away.
    naive = codon.AA_TO_BEST["H"] + codon.AA_TO_BEST["M"]
    assert naive == "CATATG"
    assert codon.find_restriction_sites(naive, ["NdeI"])
    r = codon.optimize("HM", avoid=["NdeI"])
    assert codon.translate(r.dna) == "HM"
    assert not codon.find_restriction_sites(r.dna, ["NdeI"])
    assert r.sites_removed


def test_find_sites_scans_both_strands():
    # BsaI = GGTCTC; its reverse complement GAGACC must also be detected.
    assert codon.revcomp("GGTCTC") == "GAGACC"
    plus = codon.find_restriction_sites("AAAGGTCTCAAA", ["BsaI"])
    minus = codon.find_restriction_sites("AAAGAGACCAAA", ["BsaI"])
    assert plus and plus[0]["strand"] == "+"
    assert minus and minus[0]["strand"] == "-"


def test_optimized_sequence_is_free_of_avoided_sites():
    r = codon.optimize(SEQS[1], avoid=codon.DEFAULT_AVOID, seed=3)
    assert not codon.find_restriction_sites(r.dna, codon.DEFAULT_AVOID)


def test_gc_and_homopolymer_helpers():
    assert codon.gc_content("GCGC") == 1.0
    assert codon.gc_content("ATAT") == 0.0
    assert codon.longest_homopolymer("AAATTGGGG") == 4


def test_non_standard_residue_rejected():
    with pytest.raises(ValueError):
        codon.optimize("MKTZ")
