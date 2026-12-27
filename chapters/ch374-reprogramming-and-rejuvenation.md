# Chapter 374 - Reprogramming and Rejuvenation

- [The two axes](#the-two-axes)
- [Trajectory modelling](#trajectory-modelling)
- [Delivery and control regimes](#delivery-and-control-regimes)
- [Safety modelling](#safety-modelling)
- [In-silico screening of reprogramming regimes](#in-silico-screening-of-reprogramming-regimes)
- [Status](#status)

Full reprogramming of a somatic cell to pluripotency by OSKM (Oct4, Sox2, Klf4, c-Myc) resets methylation clocks to an embryonic value and erases cell identity. Partial reprogramming is the attempt to capture the first effect without the second. The computational problem is to separate the two trajectories, which are entangled by construction.

## The two axes

Reprogramming moves a cell along two coupled coordinates:

- **Identity.** Distance from the somatic transcriptional programme toward pluripotency, passing through an intermediate state with partial loss of lineage markers and partial gain of pluripotency markers.
- **Age.** Methylation clock value, transcriptional aging signatures, nuclear morphology, mitochondrial function.

If age reversal were strictly downstream of identity loss, partial reprogramming would be impossible — any rejuvenation would require proportional dedifferentiation, and the therapeutic window would be empty. The empirical claim motivating the field is that the two axes are at least partially separable: Ocampo et al. (*Cell* 2016) showed that cyclic, short-duration OSKM induction in a progeroid (LAKI) mouse extended lifespan and ameliorated tissue phenotypes without teratoma formation, and Lu et al. (*Nature* 2020) showed that OSK (omitting c-Myc) delivered by AAV to retinal ganglion cells restored youthful methylation patterns and axon regeneration capacity in aged mice and after optic nerve crush, with the effect dependent on TET-mediated demethylation.

Both results are mouse, and in the first case progeroid mouse. Neither establishes separability as a general property; they establish that a regime exists in which rejuvenation markers improve before transformation occurs.

## Trajectory modelling

The analytic task: from time-course single-cell data during reprogramming, estimate separate identity and age coordinates and determine whether a window exists in which $\mathrm{d}(\text{age})/\mathrm{d}t$ is substantially negative while $\mathrm{d}(\text{identity loss})/\mathrm{d}t$ is near zero.

The standard approach projects cells onto two independently defined axes rather than inferring one pseudotime:

```python
import numpy as np
import scanpy as sc
from sklearn.linear_model import Ridge

def identity_axis(adata, somatic_markers, pluripotency_markers):
    """Signed identity score: + somatic, - pluripotent. Independent of the
    aging axis by construction, since it uses disjoint gene sets."""
    sc.tl.score_genes(adata, [g for g in somatic_markers if g in adata.var_names],
                      score_name="_som")
    sc.tl.score_genes(adata, [g for g in pluripotency_markers if g in adata.var_names],
                      score_name="_plu")
    adata.obs["identity"] = adata.obs["_som"] - adata.obs["_plu"]
    return adata

def fit_aging_axis(reference_adata, age_key="age"):
    """Transcriptomic age predictor fitted on untreated cells across ages,
    then applied to reprogramming time-course cells. Fitting on reference
    cells only keeps the axis from absorbing reprogramming-specific genes."""
    X = reference_adata.X.toarray() if hasattr(reference_adata.X, "toarray") \
        else np.asarray(reference_adata.X)
    y = reference_adata.obs[age_key].to_numpy(dtype=float)
    model = Ridge(alpha=10.0).fit(X, y)
    return model

def separability(adata, model, time_key="reprogramming_day"):
    """Per-timepoint change in predicted age against change in identity.
    A usable window has large negative d(age) and small d(identity)."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    adata.obs["pred_age"] = model.predict(X)
    g = adata.obs.groupby(time_key)[["pred_age", "identity"]].mean().sort_index()
    d = g.diff()
    d["ratio"] = d["pred_age"] / d["identity"].replace(0, np.nan)
    return g.join(d, rsuffix="_delta")
```

The design choice that makes this valid is fitting the aging axis on *reference* cells of different ages, never on the reprogramming time course. An aging axis fitted on reprogramming data will select genes that change during reprogramming, which guarantees the conclusion.

Two additional requirements for a credible separability claim:

1. **Single-cell resolution.** Reprogramming is asynchronous and inefficient; a bulk measurement at day 6 is a mixture of unreprogrammed cells, partially reprogrammed cells and a few fully reprogrammed ones. A bulk clock shift can be produced entirely by a small fully reprogrammed subpopulation, with no change in the majority. Several early partial-reprogramming claims have this structure.
2. **Functional readout.** Clock reversal is a change in the biomarker (Ch. 370). The claim of rejuvenation requires a functional measure — regenerative capacity, metabolic function, injury response — that improves alongside it.

## Delivery and control regimes

The regimes in use, in order of clinical plausibility:

- **Cyclic transgene induction.** Doxycycline-inducible OSKM, pulsed. Requires a transgenic animal; not a therapeutic route.
- **mRNA or AAV delivery of OSK.** c-Myc is omitted to reduce oncogenicity. AAV gives sustained expression, which is the wrong pharmacology for a regime that depends on transient exposure; mRNA/LNP gives transient expression and limited tissue reach (Ch. 393 for the delivery constraint).
- **Chemical reprogramming.** Small-molecule cocktails that induce pluripotency without transgenes, and partial-reprogramming cocktails reported to reverse transcriptomic and methylation age markers in cultured human cells. Attractive because dosing is controllable and reversible; the reported effects are in vitro and the cocktails are poorly characterized mechanistically.
- **Targeted epigenetic editing.** dCas9 fused to TET1 or DNMT3A at specific loci, rather than global reprogramming. Much narrower, and correspondingly more controllable.

The dosing problem is the programme's central design question: expression level × duration × cycle frequency × fraction of cells transduced, against a response surface with teratoma formation at one end and no effect at the other. This is a four-dimensional optimization with an expensive, slow, animal-based readout, which is exactly the regime where surrogate models and active learning earn their place — provided the surrogate is validated against the oncogenic endpoint and not only against the clock.

## Safety modelling

The oncogenic risk is not incidental; OSKM are oncogenes. c-Myc is a canonical oncogene, Klf4 and Sox2 are amplified in multiple tumour types, and Ocampo et al. observed teratomas under continuous induction. The risk model needs three components:

**Dedifferentiation burden.** The fraction of cells crossing the identity threshold beyond which reversion to the somatic state does not occur. Estimable from the single-cell identity distribution, and the quantity to bound is the tail, not the mean. A regime with a mean identity score safely in the somatic range and a 0.1% tail past the point of no return has produced 10⁵ problematic cells in a 10⁸-cell tissue.

**Proliferative advantage.** Whether partially reprogrammed cells outcompete neighbours. Requires lineage tracing (barcoding or endogenous somatic-variant tracing), not snapshot abundance.

**Mutational and clonal state.** Reprogramming in a tissue that already carries clonal expansions with driver mutations — which aged human tissue universally does, as the oesophageal, skin and haematopoietic clonal-mosaicism literature shows — adds a proliferative stimulus to pre-transformed clones. The relevant computational input is the clonal architecture of the target tissue at the target age, from deep bulk or single-cell somatic variant calling.

The third point is the one most often omitted and the most consequential for translation. Every mouse reprogramming study is performed in animals with a far lower somatic mutational burden and far fewer expanded driver-mutant clones than a 70-year-old human.

## In-silico screening of reprogramming regimes

Two framings are in use:

**Perturbation-response prediction.** Models trained on Perturb-seq and compound-perturbation atlases to predict the transcriptional response to a factor combination, then searched over combinations for ones that move the aging axis without the identity axis. The limitation is distributional: these models interpolate within the perturbation space they were trained on, and reprogramming factor combinations are far outside the space of single-gene knockdowns that dominates available perturbation data.

**Transcription-factor network inference.** Infer the gene regulatory network of the target cell type, identify factor sets that redirect the network toward a youthful state as a dynamical-systems problem (attractor reachability), and rank them. CellOracle, Dictys and related in-silico perturbation frameworks operationalize this. The outputs are hypotheses whose validation rate in this application is not established.

Both are fundamentally limited by the same gap as the rest of the field: there is no computational model of the oncogenic endpoint. A screen that optimizes a clock will return regimes that maximally reset the clock, and maximal clock reset is full reprogramming.

## Status

What is established: short, cyclic OSKM or OSK exposure improves aging markers and some functional measures in mice, including in wild-type aged mice for specific tissues (retina, muscle, liver), without immediate tumour formation under the regimes tested.

What is not: that identity and age are separable in a regime with a therapeutically useful margin in humans; that clock reversal corresponds to functional rejuvenation in a tissue where function is the endpoint; that the oncogenic risk over human timescales is acceptable; and that any delivery modality can reach the tissues where the effect would matter. Each of these is an open empirical question, and none is addressed by better computation on existing data.
