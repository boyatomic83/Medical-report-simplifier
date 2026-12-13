"""Expression-vector presets: wrap a binder ORF for ordering and cloning.

Turning a bare binder sequence into something you can actually clone and
express means adding, in frame: a start Met, an affinity tag (His6) for IMAC
purification, a short linker, a stop codon, and the restriction sites the host
vector uses. These presets encode a couple of standard *E. coli* T7 setups so
the pipeline emits a construct, not just a coding sequence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import codon


@dataclass
class Vector:
    name: str
    description: str
    tag: str                 # 'his6_cterm' | 'his6_nterm' | 'none'
    linker_aa: str           # flexible linker between tag and binder
    five_flank: str          # DNA added 5' of the ORF start (supplies cloning site)
    three_flank: str         # DNA added 3' of the stop codon
    stop_codon: str          # TAA is the strongest E. coli stop
    cloning: str             # human-readable cloning scheme
    avoid: tuple = ()        # enzymes that must NOT appear inside the ORF
    expected_sites: tuple = ()  # enzymes expected exactly once at the flanks


# pET-28a(+) :: clone NdeI/XhoI. The ATG of the NdeI site (CA|TATG) is the
# start codon, so the ORF begins at that ATG. We encode our own C-terminal
# His6 + stop before the XhoI site (the vector's own His tag is unused).
PET28A_CHIS = Vector(
    name="pET28a_cHis",
    description="pET-28a(+), T7/lacI, C-terminal His6, NdeI/XhoI cloning",
    tag="his6_cterm",
    linker_aa="GSG",
    five_flank="GGTGGTCAT",   # buffer + CAT; ORF's ATG completes the NdeI site
    three_flank="CTCGAGGGTGGT",  # XhoI (after stop) + buffer
    stop_codon="TAA",
    cloning="NdeI / XhoI",
    avoid=("NdeI", "XhoI", "BsaI", "BsmBI"),
    expected_sites=("NdeI", "XhoI"),
)

PET28A_NHIS = Vector(
    name="pET28a_nHis",
    description="pET-28a(+), T7/lacI, N-terminal His6, NdeI/XhoI cloning",
    tag="his6_nterm",
    linker_aa="GSG",
    five_flank="GGTGGTCAT",
    three_flank="CTCGAGGGTGGT",
    stop_codon="TAA",
    cloning="NdeI / XhoI",
    avoid=("NdeI", "XhoI", "BsaI", "BsmBI"),
    expected_sites=("NdeI", "XhoI"),
)

# Bare ORF: start Met + C-terminal His6 + stop, no vector flanks.
RAW_CHIS = Vector(
    name="raw_cHis",
    description="Bare ORF: Met + binder + GSG + His6 + stop, no cloning flanks",
    tag="his6_cterm",
    linker_aa="GSG",
    five_flank="",
    three_flank="",
    stop_codon="TAA",
    cloning="none (design your own flanks)",
    avoid=("BsaI", "BsmBI"),
    expected_sites=(),
)

REGISTRY = {v.name: v for v in (PET28A_CHIS, PET28A_NHIS, RAW_CHIS)}


def get(name: str) -> Vector:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown vector {name!r}; choose from {sorted(REGISTRY)}")


def build_orf_protein(binder: str, vector: Vector) -> str:
    """Assemble the full ORF *protein* (start Met, tag, linker) for a binder."""
    binder = binder.upper().strip().rstrip("*")
    his = "HHHHHH"
    link = vector.linker_aa
    if vector.tag == "his6_cterm":
        core = binder + link + his
        return core if core.startswith("M") else "M" + core
    if vector.tag == "his6_nterm":
        return "M" + his + link + binder
    return binder if binder.startswith("M") else "M" + binder


@dataclass
class Construct:
    vector: str
    protein_orf: str
    insert_dna: str
    orf_dna: str
    length_bp: int
    sites_removed: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def build_construct(binder: str, vector: Vector, strategy: str = "max",
                    seed: int = 0) -> tuple[Construct, codon.OptimisationResult]:
    """Codon-optimise a binder for ``vector`` and assemble the ordering insert."""
    orf_aa = build_orf_protein(binder, vector)
    opt = codon.optimize(orf_aa, strategy=strategy, avoid=vector.avoid, seed=seed)
    insert = vector.five_flank + opt.dna + vector.stop_codon + vector.three_flank

    warnings = list(opt.warnings)
    # The cloning sites should appear exactly once each, at the flanks only.
    for enz in vector.expected_sites:
        n = len(codon.find_restriction_sites(insert, [enz]))
        if n != 1:
            warnings.append(f"{enz} appears {n}x in insert (expected 1 at flank)")
    if len(insert) > 1800:
        warnings.append(f"insert {len(insert)} bp > 1800 bp; may need a gBlock/fragment split")

    construct = Construct(
        vector=vector.name, protein_orf=orf_aa, insert_dna=insert,
        orf_dna=opt.dna, length_bp=len(insert),
        sites_removed=opt.sites_removed, warnings=warnings,
    )
    return construct, opt
