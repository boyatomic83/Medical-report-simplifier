"""Reverse translation + codon optimisation for *E. coli* expression.

This is the "Design -> Build" bridge: a protein design tool hands you an
**amino-acid** sequence, but Twist / IDT need a **DNA** sequence, and a naive
back-translation often fails to express. This module turns residues into a
synthesis-ready coding sequence while enforcing the constraints that actually
sink gene synthesis and expression:

* codon usage matched to a high-expression *E. coli* K-12 table (CAI);
* GC content held inside a synthesisable window (globally and per 50-bp window);
* no internal copies of the cloning / Golden-Gate restriction sites;
* no long single-base homopolymer runs that synthesis vendors reject.

Codon-usage fractions follow the standard *E. coli* K-12 table (Kazusa /
Sharp & Li, *Nucleic Acids Res.* 1987). CAI is Sharp & Li's Codon Adaptation
Index: the geometric mean of the relative adaptiveness ``w`` of each codon.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

# --- standard genetic code (sense + stops) -------------------------------
GENETIC_CODE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# --- E. coli K-12 codon usage (fraction of each codon within its AA) ------
ECOLI_USAGE = {
    "TTT": 0.57, "TTC": 0.43,
    "TTA": 0.13, "TTG": 0.13, "CTT": 0.10, "CTC": 0.10, "CTA": 0.04, "CTG": 0.50,
    "ATT": 0.51, "ATC": 0.42, "ATA": 0.07,
    "ATG": 1.00,
    "GTT": 0.26, "GTC": 0.22, "GTA": 0.15, "GTG": 0.37,
    "TCT": 0.15, "TCC": 0.15, "TCA": 0.12, "TCG": 0.15, "AGT": 0.15, "AGC": 0.28,
    "CCT": 0.16, "CCC": 0.12, "CCA": 0.19, "CCG": 0.53,
    "ACT": 0.17, "ACC": 0.44, "ACA": 0.13, "ACG": 0.26,
    "GCT": 0.16, "GCC": 0.27, "GCA": 0.21, "GCG": 0.36,
    "TAT": 0.57, "TAC": 0.43,
    "CAT": 0.57, "CAC": 0.43, "CAA": 0.34, "CAG": 0.66,
    "AAT": 0.49, "AAC": 0.51, "AAA": 0.74, "AAG": 0.26,
    "GAT": 0.63, "GAC": 0.37, "GAA": 0.68, "GAG": 0.32,
    "TGT": 0.46, "TGC": 0.54, "TGG": 1.00,
    "CGT": 0.36, "CGC": 0.36, "CGA": 0.07, "CGG": 0.10, "AGA": 0.07, "AGG": 0.04,
    "GGT": 0.35, "GGC": 0.37, "GGA": 0.13, "GGG": 0.15,
    "TAA": 0.61, "TGA": 0.30, "TAG": 0.09,
}

# --- restriction / Golden-Gate recognition sites -------------------------
# Non-palindromic enzymes (BsaI, BsmBI, SapI) are screened on both strands.
RESTRICTION_SITES = {
    "NdeI": "CATATG", "XhoI": "CTCGAG", "EcoRI": "GAATTC", "BamHI": "GGATCC",
    "HindIII": "AAGCTT", "NcoI": "CCATGG", "NotI": "GCGGCCGC",
    "BsaI": "GGTCTC", "BsmBI": "CGTCTC", "SapI": "GCTCTTC",
}

_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def revcomp(dna: str) -> str:
    return dna.translate(_COMPLEMENT)[::-1]


# --- derived lookups ------------------------------------------------------
def _build_choices() -> dict[str, list[str]]:
    """AA -> synonymous codons, ordered best (most frequent) first."""
    by_aa: dict[str, list[str]] = {}
    for codon, aa in GENETIC_CODE.items():
        by_aa.setdefault(aa, []).append(codon)
    for aa, codons in by_aa.items():
        codons.sort(key=lambda c: ECOLI_USAGE[c], reverse=True)
    return by_aa


CODON_CHOICES = _build_choices()

# relative adaptiveness w_i = usage_i / max_usage_in_family  (for CAI)
RELATIVE_ADAPTIVENESS = {
    c: ECOLI_USAGE[c] / max(ECOLI_USAGE[s] for s in CODON_CHOICES[aa])
    for c, aa in GENETIC_CODE.items()
}

AA_TO_BEST = {aa: codons[0] for aa, codons in CODON_CHOICES.items()}


# --- basic sequence tools -------------------------------------------------
def translate(dna: str) -> str:
    dna = dna.upper()
    return "".join(GENETIC_CODE.get(dna[i:i + 3], "X") for i in range(0, len(dna) - 2, 3))


def gc_content(dna: str) -> float:
    if not dna:
        return 0.0
    return (dna.count("G") + dna.count("C")) / len(dna)


def gc_window_extremes(dna: str, window: int = 50) -> tuple[float, float]:
    """Return (min, max) GC fraction over sliding windows of ``window`` bp."""
    if len(dna) <= window:
        gc = gc_content(dna)
        return gc, gc
    gcs = [gc_content(dna[i:i + window]) for i in range(0, len(dna) - window + 1)]
    return min(gcs), max(gcs)


def longest_homopolymer(dna: str) -> int:
    best = run = 1
    for a, b in zip(dna, dna[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best if dna else 0


def find_restriction_sites(dna: str, enzymes=None) -> list[dict]:
    """Locate recognition sites (both strands) for the named enzymes."""
    enzymes = enzymes or list(RESTRICTION_SITES)
    hits: list[dict] = []
    for name in enzymes:
        site = RESTRICTION_SITES[name]
        for motif, strand in {site: "+", revcomp(site): "-"}.items():
            start = dna.find(motif)
            while start != -1:
                hits.append({"enzyme": name, "strand": strand,
                             "start": start, "end": start + len(motif)})
                start = dna.find(motif, start + 1)
    return sorted(hits, key=lambda h: h["start"])


def codon_adaptation_index(dna: str) -> float:
    """Sharp & Li CAI: geometric mean of relative adaptiveness.

    Met/Trp (single-codon) and stop codons are excluded, as is conventional.
    """
    import math
    logs = []
    for i in range(0, len(dna) - 2, 3):
        codon = dna[i:i + 3].upper()
        aa = GENETIC_CODE.get(codon)
        if aa in (None, "*", "M", "W"):
            continue
        logs.append(math.log(RELATIVE_ADAPTIVENESS[codon]))
    return math.exp(sum(logs) / len(logs)) if logs else 0.0


# --- the optimiser --------------------------------------------------------
@dataclass
class OptimisationResult:
    protein: str
    dna: str
    strategy: str
    cai: float
    gc: float
    gc_window_min: float
    gc_window_max: float
    longest_homopolymer: int
    sites_removed: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


DEFAULT_AVOID = ("NdeI", "XhoI", "BsaI", "BsmBI")


def _scan_issues(dna, avoid, gc_range, max_homopolymer):
    issues = []
    for hit in find_restriction_sites(dna, avoid):
        issues.append(("site", hit["start"], hit["end"], hit["enzyme"]))
    run = 1
    for i in range(1, len(dna)):
        if dna[i] == dna[i - 1]:
            run += 1
        else:
            if run > max_homopolymer:
                issues.append(("homopolymer", i - run, i, dna[i - 1]))
            run = 1
    if run > max_homopolymer:
        issues.append(("homopolymer", len(dna) - run, len(dna), dna[-1]))
    return issues


def optimize(
    protein: str,
    strategy: str = "max",
    avoid=DEFAULT_AVOID,
    gc_range=(0.30, 0.70),
    max_homopolymer: int = 8,
    seed: int = 0,
) -> OptimisationResult:
    """Back-translate ``protein`` into a synthesis-ready *E. coli* CDS.

    strategy:
        ``"max"``       -- always the most-frequent codon (CAI -> 1.0).
        ``"balanced"``  -- sample codons proportionally to usage (natural-looking).

    Constraints (restriction sites, homopolymer runs) are repaired by local
    synonymous recoding; GC content is nudged toward ``gc_range``. Anything
    that cannot be fixed is reported in ``warnings`` rather than raised.
    """
    protein = protein.upper().rstrip("*")
    unknown = set(protein) - set(CODON_CHOICES)
    if unknown:
        raise ValueError(f"non-standard residues in sequence: {sorted(unknown)}")

    rng = random.Random(seed)

    def pick(aa):
        if strategy == "max":
            return CODON_CHOICES[aa][0]
        if strategy == "balanced":
            codons = CODON_CHOICES[aa]
            weights = [ECOLI_USAGE[c] for c in codons]
            return rng.choices(codons, weights=weights)[0]
        raise ValueError(f"unknown strategy {strategy!r}")

    codons = [pick(aa) for aa in protein]
    sites_removed: list = []
    warnings: list = []

    def rebuild():
        return "".join(codons)

    # 1) repair restriction sites + homopolymers by synonymous recoding
    for _ in range(400):
        dna = rebuild()
        issues = _scan_issues(dna, avoid, gc_range, max_homopolymer)
        if not issues:
            break
        kind, start, end, detail = issues[0]
        residues = range(start // 3, (end - 1) // 3 + 1)
        fixed = False
        for ri in residues:
            if ri >= len(protein):
                continue
            current = codons[ri]
            for alt in CODON_CHOICES[protein[ri]]:
                if alt == current:
                    continue
                codons[ri] = alt
                if not _scan_issues(rebuild(), avoid, gc_range, max_homopolymer) \
                        or len(_scan_issues(rebuild(), avoid, gc_range, max_homopolymer)) < len(issues):
                    if kind == "site":
                        sites_removed.append({"enzyme": detail, "position": start})
                    fixed = True
                    break
                codons[ri] = current
            if fixed:
                break
        if not fixed:
            warnings.append(f"could not resolve {kind} ({detail}) at nt {start}")
            break

    # 2) nudge GC content toward the target window
    lo, hi = gc_range
    for _ in range(len(protein) * 2):
        dna = rebuild()
        gc = gc_content(dna)
        if lo <= gc <= hi:
            break
        want_lower = gc > hi
        order = list(range(len(protein)))
        rng.shuffle(order)
        changed = False
        for ri in order:
            aa = protein[ri]
            cur = codons[ri]
            cur_gc = cur.count("G") + cur.count("C")
            for alt in CODON_CHOICES[aa]:
                if alt == cur:
                    continue
                alt_gc = alt.count("G") + alt.count("C")
                better = alt_gc < cur_gc if want_lower else alt_gc > cur_gc
                if not better:
                    continue
                codons[ri] = alt
                if _scan_issues(rebuild(), avoid, gc_range, max_homopolymer):
                    codons[ri] = cur  # don't trade a GC fix for a new site
                    continue
                changed = True
                break
            if changed:
                break
        if not changed:
            break

    dna = rebuild()
    gc = gc_content(dna)
    if not (lo <= gc <= hi):
        warnings.append(f"GC {gc:.0%} outside target {lo:.0%}-{hi:.0%}")
    wmin, wmax = gc_window_extremes(dna)
    if wmax > 0.75 or wmin < 0.25:
        warnings.append(f"local GC window {wmin:.0%}-{wmax:.0%} is extreme")

    assert translate(dna) == protein, "back-translation changed the protein!"

    return OptimisationResult(
        protein=protein, dna=dna, strategy=strategy,
        cai=round(codon_adaptation_index(dna), 4),
        gc=round(gc, 4), gc_window_min=round(wmin, 4), gc_window_max=round(wmax, 4),
        longest_homopolymer=longest_homopolymer(dna),
        sites_removed=sites_removed, warnings=warnings,
    )
