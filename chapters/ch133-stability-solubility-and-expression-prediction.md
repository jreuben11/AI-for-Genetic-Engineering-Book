# Chapter 133 - Stability, Solubility, and Expression Prediction

- [Folding stability and ΔΔ*G*](#folding-stability-and-deltadelta-g)
- [Models](#models)
- [Solubility and aggregation](#solubility-and-aggregation)
- [Expression](#expression)
- [Developability](#developability)

A design that folds correctly in silico fails in the laboratory if it does not express, does not stay soluble, or unfolds at the assay temperature. These are separate properties with separate measurements and separate models, and they are the properties that determine attrition between a design and a testable protein (Ch. 145).

## Folding stability and $\Delta\Delta G$

Thermodynamic folding stability is $\Delta G$ of unfolding; the effect of a mutation is $\Delta\Delta G = \Delta G_{\mathrm{mut}} - \Delta G_{\mathrm{wt}}$, negative by the convention where destabilising mutations reduce $\Delta G$. Historically the field trained on ProTherm and its successors — a few thousand measurements aggregated from decades of individual papers with inconsistent conditions, heavily biased toward destabilising mutations and toward a handful of well-studied proteins, and containing the notorious asymmetry problem: forward mutations were measured and reverse mutations inferred, so models trained on it violate $\Delta\Delta G(A \to B) = -\Delta\Delta G(B \to A)$.

**cDNA display proteolysis** (Tsuboyama et al., *Nature* 2023) changed the data regime. Protease challenge against a cell-free-expressed, cDNA-linked library, read out by deep sequencing, measures folding stability for up to 900,000 protein domains in a one-week experiment. The published dataset comprises ~1.8 million measurements, of which ~776,000 curated high-quality folding stabilities, with $K_{50}$ values reported for 2.52 million sequences. Coverage is 331 natural domains and 148 de novo designed domains of 40-72 residues, with mutational scans across 983 wild-type sequences including 121 deliberately destabilised backgrounds, plus comprehensive double mutants at 559 site pairs across 190 domains totalling 210,118 variants. Dynamic range is about 5 kcal/mol; trypsin and chymotrypsin $\Delta G$ estimates correlate at $R = 0.94$, replicate $K_{50}$ values at $R = 0.97$ and 0.99, and against published purified-protein data for 1,188 variants of 10 proteins all Pearson correlations exceed 0.75. Library reagent cost is ~US$2,000 excluding synthesis and sequencing, roughly 100-fold cheaper per measurement than mass-spectrometry stability assays.

Five findings from that dataset constrain how stability models should be built and used.

**Site environment determines amino-acid preference.** PCA over 325,132 $\Delta G$ values at 17,093 sites gives five dominant factors: hydrophobicity (31% of variance), helix propensity (15%), aliphatic versus aromatic (12%), charge (7%), volume (6%). A model without structural context cannot know which environment a site is in, which is the mechanistic explanation for the documented structural deficiency of pLM-based $\Delta\Delta G$ prediction (arXiv:2612.16089; Ch. 127).

**Thermodynamic coupling is common.** Pairwise coupling is typically 0.5-1.0 kcal/mol and sometimes exceeds 2. Additive $\Delta\Delta G$ prediction for multi-mutants is therefore wrong by an amount comparable to the effect being predicted, which bounds any design strategy that stacks individually-favourable mutations (Ch. 135).

**Evolution does not maximise stability.** Natural amino-acid frequencies deviate systematically from stability-optimal ones: Glu, Asp and Lys are overrepresented; Trp, Phe, Tyr and Met underrepresented — attributable to solubility, synthesis cost and codon usage. This is the direct refutation of using evolutionary likelihood as a stability oracle. A pLM reports what evolution selected; evolution selected for a weighted combination of stability, function, solubility and expression, and the weights are unknown.

**Functional sites are visible as conserved-but-not-stabilising.** About 9% of sites are conserved while contributing nothing to stability, including buried sites such as L55 in FKBP3 — a useful discriminator for annotating function without any functional assay, and one the sequence- and structure-based annotators of Ch. 134 do not use.

**Stabilising mutations are rare.** Roughly 2,600 mutations raised stability by $\geq$1 kcal/mol, at 0.2-0.6% of mutants depending on domain type. A stabilisation campaign screening at random needs $\sim$10$^2$-10$^3$ variants per hit, which is the baseline any predictor must beat. PROSS redesigns of 172 domains gained 0.6 $\pm$ 1.0 kcal/mol on average, with ~40% gaining more than 1 kcal/mol.

## Models

Current $\Delta\Delta G$ predictors are structure-based and trained on the mega-scale data. ThermoMPNN (Dieckhaus et al., *PNAS* 2024, bioRxiv 2023.07.27.550881) adapts the ProteinMPNN graph encoder (Ch. 132) with a regression head, exploiting a representation already known to encode the local environment that the PCA above identifies as determinative. Stability Oracle (Diaz et al., *Nat. Commun.* 2024, s41467-024-49780-2) uses a graph-transformer over the local environment with explicit data augmentation to enforce the forward/reverse antisymmetry that ProTherm-trained models violate.

Two constraints on their use. Training domains are 40-72 residues, so extrapolation to large multi-domain proteins and to membrane proteins is unvalidated. And the assay measures resistance to proteolysis as a proxy for $\Delta G$, which fails when folding is non-cooperative, when the protein aggregates, or when cleavage occurs from the folded state — the authors' own caveats, and all three apply disproportionately to designed proteins.

```python
# Antisymmetry is the cheapest correctness check on any ddG predictor and is
# violated by most models trained on ProTherm-derived data.
import numpy as np

def antisymmetry_error(predict_ddg, structure, mutations):
    """predict_ddg(structure, pos, wt, mut) -> float (kcal/mol).
    For a true thermodynamic quantity, ddG(A->B) == -ddG(B->A) exactly."""
    errs = []
    for pos, wt, mut in mutations:
        fwd = predict_ddg(structure, pos, wt, mut)
        rev = predict_ddg(structure, pos, mut, wt)      # requires the mutant structure
        errs.append(fwd + rev)
    e = np.array(errs)
    return {"mean_abs": float(np.abs(e).mean()), "bias": float(e.mean()),
            "max_abs": float(np.abs(e).max())}
```

A non-zero `bias` term means the model has learned the destabilising-mutation prior of its training set rather than a physical quantity, and will systematically under-predict stabilisation — exactly the regime a stabilisation campaign operates in.

## Solubility and aggregation

Aggregation is driven by exposed hydrophobic patches, $\beta$-aggregation-prone segments, and net charge near zero at the working pH. Sequence-based predictors — TANGO and WALTZ for amyloidogenic segments, AGGRESCAN for aggregation propensity, CamSol for intrinsic solubility and for solubility-preserving redesign — remain in wide use because they are fast, interpretable and physically grounded. Structure-based methods compute the spatial aggregation propensity: hydrophobicity weighted by solvent-accessible area over a surface patch, which identifies contiguous exposed hydrophobic surface that a per-residue sequence score cannot.

For designed proteins the practical mitigation is built into sequence design rather than applied afterwards. Restricting surface positions to a polar/charged alphabet during inverse folding — the "SolubleMPNN" pattern — costs little predicted stability and substantially improves soluble expression, and is cheaper than redesigning after a failed expression trial.

```python
# Spatial aggregation propensity: the structure-aware surface hydrophobicity score.
import numpy as np
from Bio.PDB import PDBParser, ShrakeRupley

KD = {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,
      "H":-3.2,"I":4.5,"L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,
      "T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2}
THREE_TO_ONE = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
                "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
                "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}

def sap(pdb_path, radius=5.0):
    """SAP_i = sum over residues j within `radius` of (SASA_j / SASA_j,ref) * KD_j.
    High contiguous SAP marks an aggregation-prone surface patch."""
    s = PDBParser(QUIET=True).get_structure("x", pdb_path)[0]
    ShrakeRupley().compute(s, level="R")
    res = [r for r in s.get_residues() if r.get_resname() in THREE_TO_ONE]
    aa = [THREE_TO_ONE[r.get_resname()] for r in res]
    sasa = np.array([r.sasa for r in res])
    ref = np.array([max(sasa.max(), 1.0)] * len(res))      # per-type refs are better
    ca = np.array([r["CA"].coord for r in res])
    d = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
    w = (sasa / ref) * np.array([KD[a] for a in aa])
    return (d <= radius) @ w
```

## Expression

Expression failure has causes at every layer. At the nucleotide level: codon usage mismatched to the host tRNA pool, mRNA secondary structure near the ribosome binding site or start codon, cryptic splice sites in eukaryotic hosts, GC extremes and repeats that defeat synthesis (Ch. 123, Ch. 145). At the protein level: toxicity to the host, requirement for chaperones, disulfide bonds that *E. coli* cytoplasm cannot form, required post-translational modifications, and misfolding into inclusion bodies.

Codon optimisation is the one layer with mature tooling, and LinearDesign's exact joint optimisation of codon adaptation and mRNA structure is the method of choice where those are the objectives (Ch. 123). Host choice is a design decision rather than a prediction: *E. coli* for small soluble domains, insect or mammalian cells for disulfide-rich and glycosylated proteins, cell-free systems for toxic products and for the proteolysis assay above.

Learned expression predictors exist but are weaker than the stability models, for a data reason: expression outcome is binary or ordinal, host- and construct-specific, and rarely published as a negative result, so the training data are both small and biased toward successes.

## Developability

For therapeutic proteins the property set widens to what the manufacturing and clinical pipeline requires: thermal stability, aggregation under concentration and freeze-thaw, viscosity at high concentration, chemical liabilities (unpaired cysteines, N-glycosylation sequons, deamidation at NG motifs, oxidation at exposed methionines), isoelectric point, polyreactivity, and immunogenicity from MHC-II presented epitopes (Ch. 403). The Therapeutic Antibody Profiler defines threshold ranges from approved antibodies for five such metrics, and the modern practice is to compute the full panel at design time and filter rather than discover the liability after a lead is selected.

The liabilities worth screening for in any designed protein, regardless of application, are cheap to detect by pattern:

```python
import re

LIABILITIES = {
    "n_glycosylation":  r"N[^P][ST]",        # sequon; matters in eukaryotic hosts
    "deamidation_NG":   r"NG",               # fast deamidation, especially in loops
    "isomerisation_DG": r"DG",
    "oxidation_met":    r"M",                # score only if solvent-exposed
    "free_cysteine":    r"C",                # count: an odd number implies an unpaired thiol
    "rk_protease":      r"[RK]{3,}",         # protease-susceptible basic runs
}

def liability_report(seq: str, exposed: set[int] | None = None):
    out = {}
    for name, pat in LIABILITIES.items():
        hits = [m.start() for m in re.finditer(pat, seq)]
        if exposed is not None and name in ("oxidation_met", "deamidation_NG"):
            hits = [h for h in hits if h in exposed]
        out[name] = hits
    out["unpaired_cys"] = len(out["free_cysteine"]) % 2 == 1
    return out
```

Solvent exposure gates most of these: a buried methionine does not oxidise and a buried NG does not deamidate at any appreciable rate, so a sequence-only screen over-reports. Running the screen against predicted per-residue SASA is the difference between a usable filter and a list of every methionine in the protein.
