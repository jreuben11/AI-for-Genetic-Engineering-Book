# Chapter 172 - Selectivity and Polypharmacology

- [What selectivity means, quantitatively](#what-selectivity-means-quantitatively)
- [Measurement](#measurement)
  - [Kinase panels](#kinase-panels)
  - [Proteome-wide profiling](#proteome-wide-profiling)
  - [Safety panels](#safety-panels)
- [Prediction](#prediction)
  - [Proteochemometrics](#proteochemometrics)
  - [Matrix factorization and completion](#matrix-factorization-and-completion)
  - [Chemical similarity and target inference](#chemical-similarity-and-target-inference)
  - [Structure-based selectivity](#structure-based-selectivity)
- [Designing for selectivity](#designing-for-selectivity)
- [Intentional polypharmacology](#intentional-polypharmacology)
- [Protocol](#protocol)

Potency against one target is the easy half. Most clinical failures that are not efficacy failures are selectivity failures, and most approved drugs hit more than one target. Those two facts set two opposite design problems — engineering selectivity out of a promiscuous chemotype, and engineering a specific combination of activities on purpose — and both depend on measuring and predicting off-target activity first.

## What selectivity means, quantitatively

Selectivity is a ratio, and the denominator must be stated. Against a defined panel of $N$ targets with potencies $p_i = \mathrm{p}K_d^{(i)}$ and primary target $t$:

- **Fold selectivity**: $10^{p_t - p_i}$ against each off-target $i$. The only honest per-pair statement.
- **Selectivity score** $S(x)$: the fraction of panel members inhibited above threshold $x$ (conventionally $S(3\ \mu\mathrm{M})$ or $S(10\ \mu\mathrm{M})$, or $S_{\text{score}}(35)$ for percent-inhibition panels). Depends entirely on panel composition.
- **Gini coefficient** over the panel's activity distribution: panel-composition dependent and hard to interpret, but comparable across compounds on *the same* panel.
- **Selectivity entropy**: $-\sum_i f_i \ln f_i$ with $f_i$ the fractional occupancy of target $i$ at a given free concentration — the best-behaved summary statistic, because it is derived from a thermodynamic partition over targets rather than from an arbitrary threshold.

```python
import numpy as np

def selectivity_entropy(pkd: np.ndarray) -> float:
    """Selectivity entropy (Uitdehaag & Zaman). pkd: array of pKd across a panel.
    Low entropy = selective. Scale-free: independent of the primary target's potency."""
    kd = 10.0 ** (-pkd)
    ka = 1.0 / kd
    f = ka / ka.sum()                 # fractional association at equal free conc.
    f = f[f > 0]
    return float(-(f * np.log(f)).sum())

def fold_selectivity(pkd_primary: float, pkd_offtargets: np.ndarray) -> np.ndarray:
    return 10.0 ** (pkd_primary - pkd_offtargets)

def gini(pkd: np.ndarray) -> float:
    ka = np.sort(1.0 / 10.0 ** (-pkd))
    n = len(ka)
    cum = np.cumsum(ka) / ka.sum()
    return float(1.0 - 2.0 * np.trapezoid(cum, dx=1.0 / n) + 1.0 / n)
```

Two things these metrics do not capture and that decide clinical outcome: **free concentration at the site of action**, since a 100-fold selective compound dosed to 1000-fold above its primary IC₅₀ is not selective *in vivo*; and **the consequence of hitting each off-target**, which is biology, not chemistry. A 30-fold margin against a benign off-target is fine and a 1000-fold margin against hERG may not be.

## Measurement

### Kinase panels

The kinome is the best-mapped target family and sets the methodology. Commercial panels (DiscoverX KINOMEscan, Eurofins KinaseProfiler, Reaction Biology) cover 300–480 of ~518 human kinases, as single-concentration percent-inhibition or as $K_d$. The reference datasets that underpin kinase selectivity modelling:

- **Davis et al. (2011)**: 72 inhibitors × 442 kinases, $K_d$, complete matrix — the standard benchmark for drug–target affinity models, and the reason most DTI methods are evaluated on kinases.
- **Metz et al.**, **KIBA** (integrating $K_i$, $K_d$ and IC₅₀), and the **Published Kinase Inhibitor Set** (PKIS/PKIS2) from GSK, with broad profiling data released openly.
- **Kinase Chemogenomic Set (KCGS)**: annotated, selectivity-characterized tool compounds from the Structural Genomics Consortium.

A complete inhibitor × kinase matrix is the ideal and is rare; most panel data is sparse, and matrix-completion formulations exploit this, as the prediction section below describes.

### Proteome-wide profiling

- **Chemoproteomics** (Ch. 171): for covalent compounds, competition against a broadly reactive probe measures engagement across thousands of cysteines in one experiment. The only method that gives genuinely proteome-scale, unbiased selectivity.
- **Kinobeads / affinity-matrix pulldowns**: immobilized broad-spectrum inhibitors capture the expressed kinome from lysate; competition with a test compound quantifies engagement with native proteins at native abundance, which a recombinant panel does not.
- **Thermal proteome profiling (CETSA/TPP)**: ligand binding shifts protein melting temperature, measured proteome-wide by mass spectrometry. Works in cells, catches targets outside any panel, and has substantial false-negative rates for proteins whose stability does not shift.

### Safety panels

A standard *in vitro* safety panel (the "Eurofins SafetyScreen44"-class, or CEREP) covers 40–80 receptors, ion channels, transporters and enzymes selected because activity at them is associated with known adverse outcomes: hERG, other cardiac channels (Na$_v$1.5, Ca$_v$1.2), 5-HT$_{2B}$ (valvulopathy), 5-HT$_{2A}$, dopamine and adrenergic receptors, muscarinic receptors, opioid receptors, monoamine transporters, COX, PDEs, and the nuclear receptors. The panel is a risk filter, not a selectivity measurement, and its composition encodes historical attrition.

## Prediction

### Proteochemometrics

The natural formulation: a single model over (compound, target) pairs, with target descriptors alongside compound descriptors, so that data from every target informs every other.

$$\hat{y}_{ij} = f\!\left(\phi_{\text{compound}}(i),\ \psi_{\text{target}}(j),\ \text{interaction terms}\right)$$

Target descriptors have evolved from amino-acid property vectors over aligned binding-site residues (the original PCM formulation, which remains strong for a single family with a reliable alignment) to protein language model embeddings (ESM-2), which generalize across families and lose the per-residue interpretability.

```python
import numpy as np
from lightgbm import LGBMRegressor

def pcm_features(compound_fp, target_emb, cross_rank=16, rng=None):
    """Compound fingerprint + target embedding + a low-rank cross term.
    The explicit cross term matters: trees cannot easily form products of features."""
    rng = rng or np.random.default_rng(0)
    # Random projection of each block to `cross_rank`, then elementwise product.
    if not hasattr(pcm_features, "_P"):
        pcm_features._P = rng.normal(size=(compound_fp.shape[1], cross_rank))
        pcm_features._Q = rng.normal(size=(target_emb.shape[1], cross_rank))
    cross = (compound_fp @ pcm_features._P) * (target_emb @ pcm_features._Q)
    return np.hstack([compound_fp, target_emb, cross])
```

The evaluation requirement, which is where most published DTI work fails: **cold splits**. Holding out random (compound, target) pairs when both the compound and the target appear elsewhere in training tests interpolation only. A stress test of relational generalization in drug–target interaction prediction (arXiv:2612.28193) frames this precisely — warm-start evaluation establishes that a model can fill in a matrix, not that it has learned a mechanism — and reports large degradation under cold-drug, cold-target and cold-both splits. Report all four regimes.

### Matrix factorization and completion

Panel data is a sparse matrix of compounds × targets, which invites collaborative filtering. Low-rank factorization with side information (compound fingerprints, target embeddings) is well-suited, well-calibrated and cheap, and competitive with deep models on sparse panel completion. Its assumption — that the matrix is approximately low-rank — is a strong claim about selectivity being driven by a small number of latent binding-site features, which is approximately true within a family (the kinome's ATP site) and false across families.

### Chemical similarity and target inference

The simplest and still one of the most useful approaches: predict a compound's targets from its similarity to annotated ligands of each target. The Similarity Ensemble Approach (SEA) formalizes this with a statistical significance model over the similarity distribution of ligand sets, which corrects for the fact that large and diverse ligand sets produce high similarity scores by chance. SEA and its descendants (SwissTargetPrediction, the ChEMBL-based target-prediction models, PIDGIN) are the standard tools for "what else might this hit?" and have a prospective track record of correctly flagging off-targets later confirmed experimentally.

### Structure-based selectivity

Dock or co-fold against the primary target and each anti-target, and compare. The problem: Ch. 167 establishes that the methods cannot resolve 1 kcal mol⁻¹ differences, and selectivity is a difference of differences, so the errors compound. Relative FEP across targets — same ligand pair, two proteins — does better because systematic errors partially cancel, and it is the only structure-based method with a credible claim on selectivity prediction.

What structure-based analysis *is* reliably good for is identifying the *structural basis* of selectivity once it is observed: which residue differs, whether a gatekeeper is small or large, whether a selectivity pocket exists. That is a design hypothesis rather than a prediction, and it is actionable; the procedure for extracting it from aligned target and anti-target structures is in Ch. 380.

## Designing for selectivity

Within a family the orthosteric site is the conserved part, so structural selectivity has to work off something that is not conserved — a residue, a conformational preference, a pocket that only some members open. The kinome is the worked case: the ATP site is common to the whole family, so a structural strategy there either avoids that site or binds it while reaching something that varies. Two strategies below are of a different kind — kinetic selectivity trades on the off-rate rather than on any structural difference, and physicochemical tuning lowers promiscuity generally rather than discriminating between two named proteins.

Strategies, in rough order of reliability:

1. **Exploit a non-conserved residue.** The kinase gatekeeper is the canonical example: a small gatekeeper (Thr, Ala) leaves the hydrophobic back pocket open, a large one (Met, Phe) closes it, so a back-pocket-occupying inhibitor is selective against the large-gatekeeper fraction of the kinome by construction rather than by optimization. Covalent targeting of a non-conserved cysteine (Ch. 171) is the strongest version, since a residue that only one protein has gives selectivity for free — ibrutinib at BTK C481 and osimertinib at EGFR C797 are the worked cases, and K-Ras G12C is the limiting one, where the targeted residue exists only in the mutant.
2. **Target an allosteric site.** Allosteric pockets are under weaker evolutionary constraint than orthosteric ones, so they diverge more across a family. Type II and type III kinase inhibitors (binding the DFG-out pocket or a purely allosteric site) are routinely more selective than ATP-competitive type I inhibitors. The MEK allosteric site and the ABL myristoyl pocket exploited by asciminib are the clearest examples: both are non-conserved by construction, which is why selectivity there does not have to be engineered against a near-identical neighbour.
3. **Exploit conformational state.** Bind a conformation only the target adopts (DFG-out, αC-helix-out, an inactive state). Selectivity then comes from the energetics of the receptor's conformational equilibrium rather than from the pocket's shape.
4. **Kinetic selectivity** (Ch. 171): equal affinity, much longer residence time on target.
5. **Tune physicochemistry.** Basic amines drive hERG and phospholipidosis; reducing basicity with fluorine or a bioisostere improves the safety margin without touching the primary pharmacophore. This is the most-used selectivity intervention in practice and it is not target-specific — it works by reducing promiscuity generally.
6. **Reduce lipophilicity.** Promiscuity correlates with cLogP; LLE (Ch. 379) is the metric that tracks it.

## Intentional polypharmacology

Single-target thinking is a modelling convenience, not a pharmacological truth. Several drug classes work because they hit multiple targets:

- **Multi-kinase inhibitors in oncology** (sunitinib, sorafenib, dasatinib, lenvatinib): efficacy depends on a combination of kinase inhibition that a selective agent does not reproduce, and the therapeutic index comes from the combination rather than from selectivity.
- **Atypical antipsychotics**: the D2/5-HT$_{2A}$ ratio is the mechanism.
- **Dual and triple incretin agonists** (GLP-1/GIP, GLP-1/GIP/glucagon): deliberate receptor combinations with superadditive metabolic effects.
- **Antibiotics and antifungals**, where multi-target engagement raises the barrier to resistance.

Designing for polypharmacology inverts the objective: specify the desired activity profile across a target set and optimize toward it, rather than maximizing one activity and minimizing the rest. Computationally this is multi-objective optimization with an activity *vector* as the objective (Ch. 180), and the practical difficulties are that the desired ratio is usually unknown and that the chemistry required to hit two unrelated sites with one molecule constrains the design severely.

**Network-pharmacology** approaches place the targets in a biological network and reason about which combination of perturbations produces the phenotype. The literature here outruns its validation: a predicted multi-target mechanism is a hypothesis until each target engagement is measured at a free concentration achievable *in vivo*, and a surprising fraction of published polypharmacology claims rest on activities at concentrations the drug never reaches.

## Protocol

For a lead series:

1. **Profile early and broadly.** A kinase panel on the hit, not on the optimized lead — the series' promiscuity is set by its core, and discovering it late wastes the whole optimization campaign.
2. **Compute selectivity entropy and per-pair fold margins**, and state the panel.
3. **Predict the targets you cannot measure.** SEA-class similarity-based target inference across ChEMBL, plus a proteochemometric model with cold-target evaluation. Treat the output as a prioritized list of assays to run.
4. **Convert margins to free-concentration margins.** Unbound fraction in plasma and the expected $C_{\max,u}$ turn fold-selectivity into a risk assessment; without that conversion, selectivity numbers are not interpretable.
5. **Establish the structural basis** of whatever selectivity exists, so that optimization does not destroy it.
6. **Run a safety panel before committing to a candidate**, and decide for each hit whether the margin is adequate for *that* off-target's consequence, rather than applying a uniform fold threshold.
7. **For covalent compounds, profile by chemoproteomics.** A panel of recombinant anti-targets does not detect the reactivity-driven off-target burden.
