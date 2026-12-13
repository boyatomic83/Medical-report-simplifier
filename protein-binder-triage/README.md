# binder-triage

**The glue between a de novo binder-design campaign and the wet lab.** It takes
the raw output of a generative design run — thousands of candidate binder
sequences and their structure predictions — and does the two unglamorous jobs
that actually decide whether a campaign works:

1. **Triage** — filter tens of thousands of designs down to the few dozen worth
   testing, with an auditable attrition funnel.
2. **Translate** — turn the survivors into synthesis-ready, codon-optimized DNA
   constructs you can paste straight into a Twist / IDT order.

```
 RFdiffusion        ProteinMPNN          AlphaFold2 / ESMFold        ┌──────────────┐        Twist / IDT
 backbones    ──►   sequences     ──►    re-prediction + metrics ──► │ binder-triage│  ──►   gene order
 (Design)           (Design)            (Test, in silico)            └──────────────┘        (Build)
                                                                      filter + rank
                                                                      + DNA ordering
```

> **Why this repo and not "I ran RFdiffusion"?** Startups generate designs by
> the thousand; the scarce skill is the engineering that turns noisy model
> output into a short, defensible order list — and knowing *why* designs die.
> This is that layer, and it runs on a laptop (no GPU), so the whole
> Design → Build → Test → Learn loop is reproducible end to end.

---

## What it does

| DBTL stage | Industry tools | What this repo contributes |
|---|---|---|
| **Design** | RFdiffusion, ProteinMPNN, BindCraft | — (consumes their output) |
| **Test (in silico)** | AlphaFold2, ESMFold | Parses pLDDT / PAE / backbone coords; computes interface PAE and self-consistency RMSD |
| **Triage** | in-house scripts | Ordered filter funnel + composite ranking + developability veto |
| **Build** | Twist, IDT, pET vectors | Codon optimization (CAI), restriction-site & GC cleanup, His-tag + cloning flanks, order sheet |
| **Learn** | — | Attrition funnel + metric plots + recall against ground truth |

## Quickstart

```bash
pip install -e ".[viz,dev]"      # numpy + pandas core; matplotlib for plots

# 1. Generate a synthetic 500-design campaign (one example seeded from a real
#    RCSB structure so RMSD runs on real coordinates). No GPU, no real models.
triage make-demo --out demo --with-rcsb

# 2. Triage the campaign and emit DNA orders for the top 48
triage run --manifest demo/manifest.csv --out results --top 48

# one-off: codon-optimize a single binder into a pET-28a construct
triage optimize --seq GSHMKEELVKAMEELAKRLEELAKKLEELG
```

Outputs land in `results/`: `funnel.csv`, `ranked.csv`, `orders.csv`,
`orders.fasta`, `report.md`, and three plots.

## The triage funnel

Each stage runs only on the survivors of the previous one, so the result reads
as a waterfall (numbers from the bundled example run, `examples/report/`):

![funnel](examples/report/funnel.png)

| stage | criterion (default) | designs left |
|---|---|---|
| input | — | 500 |
| **confidence** | mean binder pLDDT ≥ 85 | 110 |
| **interface** | interface PAE ≤ 10 Å **and** ipTM ≥ 0.5 | 67 |
| **self-consistency** | backbone Cα-RMSD ≤ 1.5 Å | 63 |
| **developability** | GRAVY, hydrophobic runs, free cysteines | 60 |
| → order | top-N by composite score | 48 |

### The metrics, and why

- **pLDDT** (0–100) — AlphaFold/ESMFold per-residue confidence, read from the
  PDB B-factor column. A binder that doesn't fold confidently in isolation is
  dead on arrival. Threshold ~85.
- **Interface PAE / "ipAE"** (Å) — mean Predicted Aligned Error for residue
  pairs *across* the binder–target interface. The single best in-silico
  predictor of a real binder (Bennett et al. 2023); lower is better (≤ ~10 Å).
- **ipTM** (0–1) — interface predicted TM-score; global confidence in the
  relative placement of the two chains. ≥ 0.5–0.6 is typical.
- **Backbone Cα-RMSD** (Å) — "self-consistency": re-predict the designed
  *sequence* and compare to the *backbone* RFdiffusion drew. Low RMSD means
  ProteinMPNN + AlphaFold agree the sequence folds to the intended shape.
  Computed here via the Kabsch algorithm (pure numpy).

![distributions](examples/report/distributions.png)

The plot every design review opens with — confidence vs interface error, pass in
green:

![interface scatter](examples/report/interface_scatter.png)

## The DNA translation (Build)

Survivors are wrapped into an expression construct and codon-optimized for
*E. coli*. The optimizer doesn't just back-translate — it repairs the things
that sink gene synthesis and expression:

- **Codon usage** matched to a high-expression *E. coli* K-12 table; reports the
  **Codon Adaptation Index** (Sharp & Li 1987).
- **Restriction / Golden-Gate sites** (NdeI, XhoI, BsaI, BsmBI, …) screened on
  **both strands** and recoded out of the ORF, so your cloning sites stay unique.
- **GC content** nudged into a synthesizable window (global + 50-bp sliding).
- **Homopolymer runs** broken up.
- **Construct assembly** — start Met, a GSG linker, a C- or N-terminal His6 tag,
  a strong stop (TAA), and the vector's cloning flanks (pET-28a presets included).

`orders.csv` is one row per construct with `insert_dna`, length, GC%, CAI,
sites removed, and QC warnings — ready for a bulk gene order.

## Model failure modes (the part interviews ask about)

The example run includes a deliberate teaching case. **Real crambin** (PDB
`1CRN`) folds beautifully — pLDDT 92, RMSD 0.26 Å — yet it is **vetoed at the
developability stage** (6 free cysteines + positive GRAVY). That is the canonical
*"great AlphaFold score, won't express"* failure: high confidence says nothing
about solubility, aggregation, or whether disulfides can form in the reducing
*E. coli* cytoplasm. A few more worth knowing:

- **RFdiffusion** struggles with long flexible loops and large
  conformational change; it draws rigid, idealized backbones.
- **High pLDDT ≠ binding.** pLDDT is a *monomer* confidence; interface PAE / ipTM
  are what correlate with actual binding, and even those over-predict.
- **ProteinMPNN** can over-use a few high-frequency residues, hurting solubility
  — which is exactly why a sequence-level developability veto sits *after* the
  structural filters here.

## Plugging in real models

This repo is the CPU-side glue; the GPU steps slot in cleanly:

1. **Backbones** — run RFdiffusion / BindCraft against your target hotspots.
2. **Sequences** — run ProteinMPNN/LigandMPNN on each backbone.
3. **Re-prediction** — fold each sequence with AlphaFold2 (initial-guess) or
   ESMFold, keeping the PDB, the PAE JSON, and the scores JSON.
4. Drop those files in a directory and run `triage ingest --pred <dir>` →
   `triage run`. The expected filenames are documented in `pipeline.py`.

## Project layout

```
src/binder_triage/
  pdb.py        minimal PDB parser (CA coords, pLDDT from B-factors)
  metrics.py    Kabsch RMSD, interface PAE, developability
  filters.py    the ordered funnel + composite ranking
  codon.py      E. coli codon table, optimizer, CAI, restriction screen
  vectors.py    pET-28a expression-vector presets
  order.py      FASTA + vendor order-sheet writers
  pipeline.py   ingest predictions → triage → orders → report
  demo.py       synthetic campaign generator (+ real RCSB seed)
  viz.py        funnel / distribution / scatter plots
  cli.py        `triage` command-line interface
tests/          28 tests (pytest)
```

## Testing

```bash
pytest -q        # 28 tests: codon round-trips, CAI, Kabsch, the funnel, e2e
```

## Honesty note on the demo data

`triage make-demo` fabricates a believable campaign so the pipeline is
runnable without a GPU. **It is clearly labeled synthetic and is not real
structure prediction.** The one real element is the RCSB-downloaded structure
used to exercise RMSD on genuine coordinates. Swap in real
RFdiffusion + ProteinMPNN + AlphaFold outputs for real work.

## References

- Watson et al. *De novo design of protein structure and function with RFdiffusion.* Nature (2023).
- Dauparas et al. *Robust deep learning–based protein sequence design using ProteinMPNN.* Science (2022).
- Bennett et al. *Improving de novo protein binder design with deep learning.* Nat. Commun. (2023).
- Jumper et al. *Highly accurate protein structure prediction with AlphaFold.* Nature (2021).
- Sharp & Li. *The codon adaptation index.* Nucleic Acids Res. (1987).
- Kabsch. *A solution for the best rotation to relate two sets of vectors.* Acta Cryst. (1976).
- Kyte & Doolittle. *A simple method for displaying the hydropathic character of a protein.* J. Mol. Biol. (1982).

## License

MIT — see [LICENSE](LICENSE).
