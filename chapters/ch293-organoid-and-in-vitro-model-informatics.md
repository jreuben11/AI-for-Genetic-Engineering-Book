# Chapter 293 - Organoid and In-Vitro Model Informatics

- [Image-based phenotyping](#image-based-phenotyping)
- [Variability, and what explains it](#variability-and-what-explains-it)
- [Differentiation quality control](#differentiation-quality-control)
- [Comparison against primary atlases](#comparison-against-primary-atlases)
- [What the data constrain](#what-the-data-constrain)

Organoids are the experimental counterpart to everything in this part: a self-organizing three-dimensional culture that produces tissue-like architecture without being programmed to. That makes them the natural validation substrate for multicellular models and the natural substrate for perturbation screens. It also makes them a measurement problem of their own, because an organoid differs from the next one in the same plate, and the field's central informatics questions are how much of that difference is biology, how much is technique, and how far any of it is from the tissue being modelled.

## Image-based phenotyping

Brightfield imaging is the non-invasive readout, and the analysis stack has three layers.

*Segmentation* delineates organoids in 2D projections or 3D stacks. Automated organoid segmentation now approaches human parity in quality, which moves the bottleneck from pixels to interpretation. Open tools handle segmentation, morphological characterization and longitudinal tracking of the same organoid over days, which matters because organoid-to-organoid variability is large enough that paired longitudinal measurement is worth much more than larger cross-sectional samples.

*Features* were historically handcrafted — area, perimeter, circularity, eccentricity, texture, lumen fraction — and learned representations now outperform them for classifying morphologies that indicate drug response, viability or successful differentiation. That gain costs interpretability, which is why work on interpretable deep concepts of organoid morphology matters: a classifier that separates responders from non-responders is useful only if what it keys on can be named, since otherwise it may be keying on plate position or focus.

*Throughput and dimensionality* is where the field is moving: high-throughput phenospace learning for 3D multilineage systems, shape-appearance-motion phenotyping from live imaging to couple phenotype to genotype and function, and automated quantitative morphological characterization in microfluidics-engineered organoids showing conserved longitudinal developmental kinetics. Foundation-model multi-agent systems for autonomous organoid analysis push the feature-extraction step toward automation.

Spatial transcriptomics at whole-transcriptome resolution across organoid systems provides the benchmarking dataset that links image phenotype to molecular state, which is what makes an imaging readout interpretable as more than a shape.

## Variability, and what explains it

High variability in stem-cell work is well known, and the uncomfortable version of the finding is that technical variation across experiments and laboratories often exceeds the genotypic effect of the iPSC lines being compared. For kidney organoids in particular, third-party testing of published protocols — especially high-throughput ones — has been scarce, and negative results scarcer.

Uusi-Rauva and colleagues ran that test. Seven stem-cell lines (six iPSC, one hESC), not preselected for kidney differentiation capacity, were taken through the air-medium-interface protocol. Two lines produced no kidney organoids at all: a healthy-donor line and one of two clonal lines from the same patient, while the other clone from that patient succeeded. Clone-level failure within one donor is the observation that should discipline any claim about a line's differentiation capacity.

The protocol was then adapted to four microplate high-throughput approaches, and nephrin-positive glomerular and ECAD-positive tubular area quantified by high-content confocal screening — 40× water immersion, nine fields per well at 5% overlap, 15 Z planes with laser autofocus, 0.66 µm effective xy resolution, maximum projection. Across 149 organoids in one subgroup and 143 in the other, the mean nephrin-positive proportion was 0.146 and 0.125 with ranges from 0 to 0.686 and 0 to 0.531, and ECAD 0.127 and 0.171 with ranges 0 to 0.466 and 0 to 0.672. **The range spans the full interval in every condition**, which is the fact a mean conceals.

Multiple linear models on logit-transformed proportions, with culture approach, cell line, experimental replicate and initial cell number as predictors, explained 35–77% of the variability ($R^2$ = 0.371 and 0.489 for nephrin and ECAD in one subgroup; 0.771 and 0.451 in the other). Which predictor mattered depended on the approach. For spheroids started from 2 000–50 000 cells, cell line had no significant effect while experiment and initial cell number did. For spheroids started from 100 000–200 000 cells, cell line and experiment were significant and initial cell number was not — with a cell-line coefficient of 2.486 on logit nephrin, the largest term in the model. The experiment term was significant in all four models and negative in one subgroup, positive in the other.

Two conclusions follow. The experiment-to-experiment term is never absent, so a comparison of two lines run in different batches is confounded by construction. And whether a line effect is detectable at all depends on culture conditions that have nothing to do with the line, which means a published negative result on genotype could be a result about seeding density.

```python
# Variance components for organoid readouts. The question is not "is the line
# effect significant" but "how much of the spread does each nuisance factor
# own", because that decides how an experiment must be blocked. Fitted by REML
# on a logit-transformed proportion with crossed random effects for batch and
# line and a nested plate term.
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def logit(p, pseudo=1e-3):
    """Logit with a pseudo-count so zero-positive organoids are not dropped.
    Dropping them conditions on success and biases every downstream estimate."""
    q = np.clip(p, pseudo, 1.0 - pseudo)
    return np.log(q / (1.0 - q))


def variance_components(df, response="nephrin_frac", pseudo=1e-3):
    """df columns: response in [0,1], 'line', 'batch', 'plate', 'approach',
    'seed_cells'. Returns each grouping factor's share of total variance."""
    d = df.copy()
    d["y"] = logit(d[response].to_numpy(), pseudo)
    d["log_seed"] = np.log10(d["seed_cells"])

    # batch is the nuisance factor of interest; plate nested within batch
    md = smf.mixedlm("y ~ C(approach) + log_seed", d, groups=d["batch"],
                     re_formula="1", vc_formula={"plate": "0 + C(plate)",
                                                 "line": "0 + C(line)"})
    fit = md.fit(reml=True, method="lbfgs")

    comps = {"batch": float(fit.cov_re.iloc[0, 0])}
    comps.update({k: float(v) for k, v in fit.vcomp_names_to_values().items()}
                 if hasattr(fit, "vcomp_names_to_values")
                 else dict(zip(md.exog_vc.names, np.atleast_1d(fit.vcomp))))
    comps["residual"] = float(fit.scale)
    total = sum(comps.values())
    return {k: v / total for k, v in comps.items()}, fit


def min_detectable_effect(comps_frac, total_var, n_per_group, n_batches):
    """Smallest logit difference detectable at 80% power, alpha 0.05, when the
    batch component cannot be averaged away because groups are confounded with
    batches. With n_batches = 1 the batch variance enters in full."""
    between = total_var * comps_frac["batch"] / max(n_batches, 1)
    within = total_var * comps_frac["residual"] / n_per_group
    return 2.80 * np.sqrt(2.0 * (between + within))   # (1.96 + 0.84) * sd
```

The `pseudo` argument is not a numerical convenience. Zero-positive organoids are real outcomes — two of seven lines produced none at all — and excluding them to allow a log transform conditions the analysis on success.

The field's broader framing is that organoids are not organs, and that sources of variation and misinformation in organoid biology are systematic rather than incidental. Guidelines for addressing variability in iPSC-derived disease models exist; multi-site omics studies of long-term differentiation to iPSC-derived neurons have measured reproducibility directly; and common genetic variation is known to drive molecular heterogeneity in iPSCs, with genetic variability overriding parental cell type in determining differentiation potential. Those results together mean a line is a sample from a population, not a fixed experimental unit.

## Differentiation quality control

Differentiation QC asks whether a culture became what it was meant to become, and the honest version of the question includes what else it became. Classifying indeterminate and off-target cell types within kidney organoid differentiation is the explicit form: in a multicellular model of a developing tissue, cells that match no reference population are a result, not noise to be assigned to the nearest cluster.

How large that fraction is depends on the system and the timepoint. In the integrated cardioid atlas below, populations outside the major cardiovascular lineages accounted for 67% and 51% of cells in two of thirteen datasets, largely because those studies included early differentiation timepoints — so a stated off-target fraction is uninterpretable without the sampling schedule. Across the whole cardioid atlas, cardiomyocytes ranged from 2.5% to 93% of cells by study.

For motor neurons, longitudinal comparison against embryonic and fetal neurogenesis reveals uneven transcriptomic fidelity: some programs track development and others do not, and differentiation protocol and maturation shape axial identity and synaptic state. "Successfully differentiated" is therefore a claim about particular programs, and which programs is the part usually left out.

## Comparison against primary atlases

The strongest available framework for this is Li, Kostina, Yang, Aguirre, Wang and Ma's reference-anchored benchmarking of human cardiac organoids, and both its method and its findings are worth taking in full because the method fixes two biases the field had been living with.

*Joint integration* — embedding organoid and primary data together — risks batch correction removing the genuine biological difference being measured. *Reference projection* onto an independently built atlas risks self-reference bias, because the reference cells contribute to the expression profiles against which they are themselves evaluated. The fix is a **donor-held-out reference**: build the reference space from half the primary donors, and use the other half as an independent calibration set. Inter-donor variation among held-out fetal cells then defines the threshold for what counts as developmentally similar, and the relative abundance of each cell state in held-out samples normalizes coverage.

The reference is an integrated human fetal heart atlas: 243 109 cells from 67 samples and 35 donors across four published datasets, post-conception weeks 5–17, with 5.3% of 256 755 barcodes removed at quality control. Five integration methods in seven configurations were compared with scIB against an unintegrated baseline, with source annotations withheld during integration and used only for validation; scVI won on aggregate score (0.583) and was the only method top-ranked for both batch correction and biological conservation. Ten major populations were annotated from markers, with cardiomyocytes resolved into six subpopulations — ventricular, mature ventricular, atrial, mature atrial, and two chamber-uncommitted at different maturation levels — and diffusion-map pseudotime showing coordinated increases in *TTN*, *MYBPC3*, *CASQ2*, *RYR2* and *MYH7*, with mature ventricular cells emerging substantially later than mature atrial.

The test set is an integrated cardioid atlas: 455 173 cells from 58 samples across 13 published datasets spanning differentiation days 0–100, including micropatterned cardioids, epicardioids and assembloids.

Chamber identity needed its own method, because *MYL7*, *MYH6* and *NPPA* are expressed in immature ventricular cardiomyocytes as well as atrial ones. Evaluating canonical markers per donor in the two fetal datasets with anatomical chamber information gave six genes with the largest donor-averaged discrimination — *NR2F2*, *NR2F1*, *KCNA5* atrial; *FHL2*, *LBH*, *IRX3* ventricular — scored per cell rather than per subcluster. Across 192 328 cardioid cardiomyocytes: 35.8% ventricular-like, 18.2% atrial-like, 21.9% intermediate, 24.1% uncommitted, with composition varying from 64.8% ventricular-like in one model to 63.1% atrial-like in another. Fetal cardiomyocytes show a bimodal chamber-score distribution; cardioid cardiomyocytes a broader unimodal one, meaning atrial and ventricular transcriptional programs overlap more in vitro than in vivo.

```python
# Donor-held-out reference coverage. Two numbers per model, and they answer
# different questions: BREADTH (how many reference states does the model reach)
# and SIMILARITY (how close are its cells to the nearest reference cell).
# The held-out donors supply the threshold for both, so neither depends on a
# cutoff chosen by the analyst.
import numpy as np
from sklearn.neighbors import NearestNeighbors


def reference_thresholds(held_out_emb, held_out_donor, quantile=0.95):
    """Distance threshold from INTER-DONOR variation among held-out reference
    cells: how far a genuine reference cell of an unseen donor sits from the
    reference manifold. Anything beyond this is not 'developmentally similar'."""
    nn = NearestNeighbors(n_neighbors=1).fit(held_out_emb)
    d = np.empty(len(held_out_emb))
    for donor in np.unique(held_out_donor):
        m = held_out_donor == donor
        other = NearestNeighbors(n_neighbors=1).fit(held_out_emb[~m])
        d[m] = other.kneighbors(held_out_emb[m])[0][:, 0]
    return float(np.quantile(d, quantile))


def state_coverage(model_emb, ref_emb, ref_state, threshold,
                   held_out_abundance, min_cells=10):
    """Returns (covered_states, presence) for one organoid model.

    covered: reference states with at least `min_cells` model cells assigned
        within `threshold` of a reference cell of that state.
    presence: per-state model abundance divided by held-out reference
        abundance, so 1.0 means the model represents a state at the same
        relative frequency the reference does.
    """
    nn = NearestNeighbors(n_neighbors=1).fit(ref_emb)
    dist, idx = nn.kneighbors(model_emb)
    assigned = ref_state[idx[:, 0]]
    close = dist[:, 0] <= threshold

    states, counts = np.unique(assigned[close], return_counts=True)
    covered = {s: int(c) for s, c in zip(states, counts) if c >= min_cells}
    n_close = max(int(close.sum()), 1)
    presence = {s: (c / n_close) / held_out_abundance.get(s, np.nan)
                for s, c in covered.items()}
    unmatched = float((~close).mean())      # report this; it is not zero
    return covered, presence, unmatched
```

The results from that framework, with 193 stage-stratified reference states:

| Measure | Result |
|---|---|
| Reference states covered by all 13 models together | 132 / 193 |
| Coverage at PCW 5–7 | 46 / 51 |
| Coverage at PCW 14–17 | 31 / 52 |
| Epicardial states covered | 7 / 7 |
| Endothelial states covered | 12 / 31 |
| Cardiomyocyte states covered | 47 / 60 |
| Mature ventricular states at PCW 15 | 0 by any model |

Coverage falls with developmental stage, which is the maturation deficit stated as a measurement. Transcriptomic similarity to the fetal reference was greatest for cardiomyocytes, then endothelial and fibroblastic cells; endodermal and early embryonic cells diverge substantially, having no counterpart in a fetal heart reference at all. Cardioid cardiomyocytes mapped predominantly to PCW 9–13 states, and both atrial-like and ventricular-like populations sat at substantial transcriptomic distance from their nearest fetal counterparts.

Breadth and depth are distinct and trade off. The model with the broadest coverage was not the one closest to late states: one protocol had the lowest overall coverage but the highest presence values for PCW 14–17 states, preferentially enriching late populations rather than representing development broadly. The framework also confirmed several models' own claims — neural cell coverage in cardiac-neural-crest assembloids, blood and immune coverage in blood-generating heart-forming organoids, higher endothelial representation in vascularized cardioids — which is the right use of a benchmark: checking specific claims, not ranking.

An orthogonal maturation measure, the troponin I isoform switch $\text{TNNI3}/(\text{TNNI1}+\text{TNNI3})$ normalized to adult human ventricle, put eleven of the thirteen models *below the earliest fetal reference at PCW 5*, with ventricular-like cells lower than atrial-like in most models. The one model with a fetal-comparable ratio is also the only one analysed by single-nucleus RNA-seq, which confounds transcript detection and isoform ratios — a confound the authors name rather than set aside.

Differential expression localized the deficit. Against fetal cardiomyocytes, 230 genes were downregulated in both chambers, with 160 additionally specific to ventricular-like cells against only 23 for atrial-like. The ventricular genes concentrate in cell-cycle regulation, fatty-acid metabolism and ventricular identity — and within fatty-acid metabolism, 26 of 28 β-oxidation enzyme genes were comparable to fetal levels while *CD36*, *LPL*, *CPT1A*, *CPT1B* and *PDK4* were substantially reduced. The deficit is in fatty-acid uptake, mitochondrial transport and substrate-utilization regulation, not in oxidative capacity downstream. That is a far more actionable finding than "cardioids are immature", and it came from stratifying a pathway rather than scoring it. Consistently, one model's fatty-acid supplementation raised uptake genes (*CD36*, *LPL*) while *reducing* mitochondrial transport (*CPT1A*) and substrate regulation (*PDK4*), so raising uptake does not coordinate the rest.

The same reference-anchored pattern is being applied across systems: single-cell atlases of heart organoids across differentiation protocols, multidimensional fidelity assessments across cardiac organoid models, comparative transcriptomic frameworks across kidney organoid, assembloid and transplantation models, and organism-scale annotation against a pan-human reference. Consistent annotation is the precondition for all of it, and inconsistent annotation across studies is what previously made cross-model comparison impossible.

## What the data constrain

*Morphology* is well measured and increasingly automated, and it correlates with drug response and differentiation success. What it does not identify is mechanism; a learned representation that separates conditions is a detector until its concepts are named.

*Variance attribution* is partially identified and depends on design. Experiment-to-experiment variance is present in every reported model and is confounded with any factor varied between batches. Reporting a line effect without a blocked design, or without the variance components, is reporting an unknown mixture.

*Off-target fraction* is identified only relative to a reference and a sampling schedule. Cells matching no reference state are a measurement, and the fraction with no close match should be reported alongside coverage, not absorbed into the nearest cluster.

*Developmental fidelity* is now identified about as well as single-cell data permit, with two caveats the donor-held-out framework makes explicit. Joint integration can erase the difference being measured and reference projection can flatter itself; using held-out donors to set the threshold removes both, and it is the design any future organoid-versus-primary comparison should adopt. The remaining limits are that the reference is itself an integration of four datasets with its own batch structure, that assigning an artificial post-conception week to an in vitro cell presumes the in vitro trajectory passes through the same states, and that single-nucleus and single-cell protocols are not directly comparable on isoform-level measures.

*Maturation* is the consistent negative result across systems, and it is specific: not uniformly immature, but arrested at a stage — cardiomyocytes at PCW 9–13, no mature ventricular states at PCW 15 in any of thirteen models — with the molecular deficit concentrated in substrate regulation rather than in the enzymes. A model used to study late-fetal or adult physiology is being used outside the range where it has been shown to match anything. Searching protocol space against that deficit is the subject of Ch. 580, and the use of these systems as measurable, perturbable objects in their own right of Ch. 578.
