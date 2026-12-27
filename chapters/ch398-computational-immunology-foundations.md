# Chapter 398 - Computational Immunology Foundations

- [The antigen presentation pathway as a prediction cascade](#the-antigen-presentation-pathway-as-a-prediction-cascade)
- [Binding and presentation prediction](#binding-and-presentation-prediction)
- [HLA typing and population coverage](#hla-typing-and-population-coverage)
- [TCR and BCR repertoire analysis](#tcr-and-bcr-repertoire-analysis)
- [The data biases every epitope predictor carries](#the-data-biases-every-epitope-predictor-carries)

## The antigen presentation pathway as a prediction cascade

A peptide becomes a T-cell epitope only by surviving a sequence of filters, and every prediction tool addresses one of them. Conflating them is the commonest error in this literature.

**MHC class I pathway** (presenting to CD8⁺ T cells):

1. **Proteasomal cleavage.** The constitutive or immunoproteasome cuts the source protein. Determines the C-terminus of the peptide.
2. **TAP transport.** Peptides enter the ER through TAP1/2, which has sequence preferences at the C-terminus and position 3.
3. **ERAP1/2 trimming.** N-terminal trimming to the final length, with ERAP1 and ERAP2 having distinct specificities and common polymorphisms.
4. **MHC-I binding.** The allele-specific step, and the one that discriminates most.
5. **Surface stability.** The complex must survive long enough to be seen.
6. **TCR recognition.** A T cell with a receptor for this pMHC must exist in the repertoire and not be tolerized.

Peptides are 8–11 residues, canonically 9, with both termini anchored in a closed groove.

**MHC class II pathway** (presenting to CD4⁺ T cells): source protein is endocytosed, degraded in the endosome by cathepsins, loaded onto MHC-II in the MIIC compartment with HLA-DM catalysing exchange against the CLIP placeholder. Peptides are 13–25 residues with an open groove, so the binding core is a 9-mer window within a longer peptide and the flanking residues (PFRs) modulate affinity.

The prediction problem is correspondingly harder for class II: the core register must be inferred, the length is variable, the data is sparser, and measured performance is substantially worse. Benchmarks consistently show class I prediction near the ceiling set by assay noise and class II well short of it.

## Binding and presentation prediction

**NetMHCpan** is the reference implementation for class I. Its central design choice is the *pan*-specific architecture: the MHC allele is represented by a pseudo-sequence of 34 polymorphic positions lining the binding groove, so the model learns a function of (peptide, allele pseudo-sequence) and generalizes to alleles with no training data. NetMHCpan-4.1 and NetMHCIIpan-4.0 (Reynisson et al., *Nucleic Acids Res* 2020) train jointly on binding-affinity data and on eluted-ligand mass spectrometry data in a multi-task NNAlign_MA framework, which matters because the two data types measure different things.

The distinction is load-bearing:

- **Binding affinity (BA)** data comes from in vitro competition assays. It measures step 4 only.
- **Eluted ligand (EL)** data comes from immunopeptidomics: MHC immunoprecipitation followed by LC-MS/MS of the eluted peptides. It measures steps 1–5 together, because only peptides that were processed, transported, trimmed, bound and stable appear in the eluate.

EL-trained predictors therefore outperform BA-trained predictors at identifying real epitopes, and this is why the field moved to them. The cost is that EL data is mono-allelic only for engineered cell lines; most of it is multi-allelic and requires deconvolution, which NNAlign_MA performs as part of training.

Other current tools: MHCflurry 2.0 (adds a separate antigen-processing predictor on top of a binding predictor, trained to recognize the N-terminal and C-terminal cleavage context), MixMHCpred and MixMHC2pred (motif deconvolution from multi-allelic immunopeptidomics), and transformer-based models (TransPHLA, HLAB). The transformer models report improvements on held-out benchmarks that shrink substantially under allele-aware and peptide-similarity-aware splits.

```python
import subprocess
import pandas as pd
from io import StringIO

def netmhcpan(peptides, alleles, length=9, netmhcpan="netMHCpan",
              strong_rank=0.5, weak_rank=2.0):
    """Run NetMHCpan-4.1 and return the EL percentile rank per peptide-allele.

    The percentile rank, not the predicted affinity, is the quantity to
    threshold: it is normalized against a background of random peptides per
    allele and so is comparable across alleles with very different
    affinity distributions.
    """
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".pep", delete=False) as fh:
        fh.write("\n".join(p for p in peptides if len(p) == length))
        path = fh.name
    try:
        out = subprocess.run(
            [netmhcpan, "-p", path, "-a", ",".join(alleles),
             "-l", str(length), "-BA", "-xls", "-xlsfile", "/dev/stdout"],
            capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(path)

    df = pd.read_csv(StringIO(out), sep="\t", skiprows=1)
    long = df.melt(id_vars=["Peptide"], var_name="field", value_name="value")
    el_rank = long[long.field.str.startswith("EL_Rank")]
    el_rank = el_rank.assign(
        binder=lambda d: pd.cut(d.value, [0, strong_rank, weak_rank, 100],
                                labels=["strong", "weak", "non-binder"]))
    return el_rank
```

Three practical points on thresholds. The percentile rank is the right quantity because predicted IC₅₀ distributions differ by orders of magnitude between alleles, so a fixed 500 nM cut-off selects very different fractions per allele. The conventional 0.5%/2% strong/weak thresholds are arbitrary and were chosen for a false-positive rate on random peptides, not for immunogenicity. And a strong-binder call is a statement about step 4 or steps 1–5, never about step 6.

## HLA typing and population coverage

HLA is the most polymorphic locus in the human genome: IPD-IMGT/HLA catalogues tens of thousands of alleles, and HLA-B alone has over 10,000. Any epitope-based design must specify which alleles it covers.

**Typing from sequence data.** OptiType (class I, integer linear programming on RNA-seq or WES read assignments), HLA-HD, arcasHLA (from RNA-seq), xHLA, and HLA*LA (graph-based, from long reads). Accuracy at two-field (protein-level) resolution exceeds 97% for class I from exome data and is lower for class II, particularly DRB3/4/5 and DPB1.

**Population coverage.** The IEDB population coverage tool computes, for a set of epitope–allele pairs, the fraction of a population expected to present at least one. The calculation uses allele frequencies from the Allele Frequency Net Database, assuming independence across loci (approximately true across loci, false within a locus because of linkage disequilibrium and haplotype structure).

```python
import numpy as np
from itertools import product

def population_coverage(epitope_alleles, allele_frequencies,
                        loci=("A", "B", "C")):
    """Fraction of a population presenting >=1 epitope, and the expected
    number presented. allele_frequencies: {allele: f} as allele (not
    genotype) frequencies per locus.

    Assumes Hardy-Weinberg within a locus and independence across loci.
    Within-locus linkage disequilibrium is ignored, which is the main
    source of error in published coverage figures.
    """
    covered = set(epitope_alleles)
    per_locus_uncovered = {}
    for locus in loci:
        alleles = {a: f for a, f in allele_frequencies.items()
                   if a.split("*")[0].endswith(locus)}
        total = sum(alleles.values())
        f_cov = sum(f for a, f in alleles.items() if a in covered) / total
        # probability that NEITHER chromosome at this locus is covered
        per_locus_uncovered[locus] = (1 - f_cov) ** 2

    p_none = float(np.prod(list(per_locus_uncovered.values())))
    return {"coverage": 1 - p_none,
            "per_locus_hit_probability": {k: 1 - v for k, v
                                          in per_locus_uncovered.items()}}
```

Reported "95% population coverage" figures in the multi-epitope vaccine literature are usually computed this way and should be read as an upper bound: they assume that every predicted binder is presented and immunogenic, which the data biases below, and Ch. 399, show it is not.

A coverage figure is meaningless without the reference population, because allele frequencies differ substantially across ancestries: an epitope presented only by an allele at 0.5% frequency carries a different risk, and a different clinical relevance, from one presented by a common allele. Reporting coverage against a convenient population rather than the intended one is one of the concrete routes by which representation in reference datasets becomes unequal performance (Ch. 505).

## TCR and BCR repertoire analysis

**Sequencing.** Bulk TCR-seq (multiplex PCR on genomic DNA or 5′-RACE on RNA) gives clonotype frequencies at depth without α/β pairing; single-cell gives pairing at lower depth. The same unpaired/paired asymmetry as for antibodies (Ch. 384), with the same consequence: models of pairing are trained on a much smaller corpus.

**Repertoire descriptors.** Clonality (1 minus normalized Shannon entropy), richness estimators, V/J usage, CDR3 length distribution, and public-clonotype fraction. Clonality is the one most used clinically, as a correlate of antigen-driven expansion, and it is strongly confounded by sampling depth: entropy estimators are biased downward at low depth, so clonality must be computed at a rarefied common depth across samples before comparison.

**TCR specificity prediction.** The task: given a TCR CDR3 and a pMHC, predict binding. Resources are VDJdb, McPAS-TCR and IEDB; methods include distance-based clustering (TCRdist, GLIPH2) and learned models (NetTCR, ERGO, TITAN, and more recent transformer variants).

The uncomfortable, consistent finding: these models perform well on epitopes seen in training and poorly on unseen epitopes. Benchmarks that split by epitope rather than by TCR show performance collapsing toward chance. The reason is dataset composition — VDJdb is dominated by a handful of immunodominant viral epitopes (the influenza M1 GILGFVFTL, EBV and CMV epitopes), so a model can learn "is this TCR one of the known GILGFVFTL binders" without learning anything about recognition. **Any TCR specificity result must report epitope-held-out performance**, and most do not.

```python
import numpy as np
from sklearn.model_selection import GroupKFold

def epitope_held_out_eval(model_factory, tcrs, epitopes, labels, n_splits=5):
    """The only honest split for TCR specificity: group by epitope, so test
    epitopes are unseen. Performance here is typically far below the
    TCR-level random-split figures reported in the literature."""
    from sklearn.metrics import roc_auc_score
    gkf = GroupKFold(n_splits=n_splits)
    scores = []
    for train, test in gkf.split(tcrs, labels, groups=epitopes):
        m = model_factory().fit(tcrs[train], labels[train])
        p = m.predict_proba(tcrs[test])[:, 1]
        if len(np.unique(labels[test])) == 2:
            scores.append(roc_auc_score(labels[test], p))
    return {"mean_auc": float(np.mean(scores)), "std": float(np.std(scores)),
            "n_test_epitopes": int(len(set(epitopes)))}
```

## The data biases every epitope predictor carries

Each has a predictable direction of effect, and together they explain most of the gap between predicted and observed immunogenicity.

**Allele bias.** Training data concentrates on HLA-A*02:01 and a handful of common European-ancestry alleles. The pan-specific architecture mitigates this by learning from the pseudo-sequence, and the mitigation is partial: performance degrades for alleles whose groove chemistry is unlike anything in training.

**Length bias.** 9-mers dominate class I training data. 8-, 10- and 11-mer predictions are weaker, and some genuine epitopes are longer.

**Source-protein bias.** Immunopeptidomics data comes from cell lines, which express a particular proteome. Peptides from proteins not expressed in those lines are under-represented.

**Pathogen bias.** T-cell epitope data in IEDB is dominated by a few well-studied pathogens and by HLA-A*02:01-restricted epitopes from them.

**Negative-data bias.** "Non-binders" in training sets are frequently random peptides, not experimentally confirmed non-binders. A model trained to separate real ligands from random peptides learns the amino-acid composition of the proteome as much as it learns binding.

**Distribution bias.** Every training peptide comes from a natural proteome. A designed or engineered sequence is outside that distribution, so predictions on one are extrapolation and their calibration is unverified (Ch. 476) — which matters wherever epitope scores are used as a design objective rather than as a filter over natural peptides.

**Immunogenicity bias.** The largest one. There is far more binding data than immunogenicity data, so models predict binding and are used to predict immunogenicity. Most predicted binders are not immunogenic, for reasons — central and peripheral tolerance, repertoire availability, competition for presentation, co-stimulation context — that are absent from the model's inputs. Ch. 404 quantifies the gap: in the TESLA consortium's prospective test, 37 of 608 tested predicted neoepitopes were immunogenic, a 6% validation rate.
