# Chapter 200 - Targeted Protein Degradation

- [Mechanism and what it implies](#mechanism-and-what-it-implies)
- [Predicting the ternary complex](#predicting-the-ternary-complex)
- [Degradability and activity prediction](#degradability-and-activity-prediction)
- [Generative degrader design](#generative-degrader-design)
- [Degrader ADMET](#degrader-admet)
- [What to require of a reported result](#what-to-require-of-a-reported-result)

An inhibitor must occupy its target continuously; a degrader destroys it. A PROTAC or molecular glue brings a target protein into proximity with an E3 ubiquitin ligase, the target is polyubiquitinated and degraded by the proteasome, and the degrader is released to act again. This is catalytic rather than stoichiometric, it removes scaffolding functions that occupancy cannot touch, and it does not require a functional active site — which is why it reaches targets that defeated conventional medicinal chemistry.

It also breaks almost every assumption behind the methods of Parts XIX and XX. The relevant affinity is not binary but ternary, potency is not monotonic in affinity, the molecules sit far outside rule-of-five space, and the measured endpoint is a cellular event rather than a binding constant.

## Mechanism and what it implies

A PROTAC is a warhead binding the protein of interest, an E3 ligand, and a linker. A molecular glue is a single small molecule that remodels an E3 surface so it recognizes a protein it otherwise ignores — thalidomide and its analogues acting on cereblon are the archetype, and most known glues were found by accident.

Four mechanistic facts determine everything downstream:

**Ternary complex, not binary affinity.** The species that matters is POI·degrader·E3. Its stability is set by the two binary affinities *and* by the protein–protein interface the degrader induces. Cooperativity

$$\alpha = \frac{K_d^{\text{binary}}}{K_d^{\text{ternary}}}$$

measures whether the induced interface helps ($\alpha > 1$, positive cooperativity) or fights ($\alpha < 1$). Highly cooperative degraders tolerate weak warheads; non-cooperative ones do not. It is measured by comparing the binary and ternary affinities — ITC, SPR, or a TR-FRET ternary assay — and reported values span $\alpha < 0.1$ to $\alpha > 10$.

**The hook effect.** At high degrader concentration, binary complexes with POI and with E3 outcompete the ternary complex, and degradation *falls*. A dose–response curve that turns over at high dose is mechanism, not assay failure, and a single-concentration screen can therefore miss an active degrader entirely. The deterministic three-body equilibrium is textbook; what matters in cells is its stochastic version, where low copy numbers make ternary formation unreliable rather than merely reduced (arXiv:2611.33753).

```python
import numpy as np

def ternary_complex(L_tot, P_tot, E_tot, Kd_P, Kd_E, alpha=1.0,
                    tol=1e-18, max_iter=20_000, damping=0.5):
    """Equilibrium [POI . degrader . E3] for the three-body system.

    Species: free P, E, L; binary PL and LE; ternary PLE. With cooperativity
    alpha, the E3 affinity inside the POI-bound complex is Kd_E / alpha, and
    detailed balance fixes the other path: Kd_P * Kd_PE == Kd_E * Kd_EP.
    Solved as a damped fixed point on the three mass balances.
    """
    denom = Kd_P * (Kd_E / alpha)          # == Kd_E * (Kd_P / alpha)
    p, e, l = P_tot, E_tot, L_tot
    for _ in range(max_iter):
        p_n = P_tot / (1.0 + l / Kd_P + l * e / denom)
        e_n = E_tot / (1.0 + l / Kd_E + l * p_n / denom)
        l_n = L_tot / (1.0 + p_n / Kd_P + e_n / Kd_E + p_n * e_n / denom)
        p_n = p + damping * (p_n - p)
        e_n = e + damping * (e_n - e)
        l_n = l + damping * (l_n - l)
        if max(abs(p_n - p), abs(e_n - e), abs(l_n - l)) < tol:
            p, e, l = p_n, e_n, l_n
            break
        p, e, l = p_n, e_n, l_n
    return p * e * l / denom

doses = np.logspace(-11, -4, 60)
for alpha in (0.3, 1.0, 10.0):
    tc = np.array([ternary_complex(d, 1e-7, 1e-7, 1e-8, 1e-8, alpha=alpha)
                   for d in doses])
    # The maximum of this curve, not its high-dose plateau, is the useful
    # dose: beyond it, binary complexes dominate and degradation falls.
    window = doses[tc > 0.5 * tc.max()]
    print(f"alpha={alpha:>5}: peak at {doses[tc.argmax()]:.2e} M, "
          f"max [PLE] {tc.max():.2e} M, "
          f"half-maximal window {window.max() / window.min():.0f}x")
```

```text
alpha=  0.3: peak at 1.08e-07 M, max [PLE] 3.33e-08 M, half-maximal window 7x
alpha=  1.0: peak at 1.08e-07 M, max [PLE] 5.37e-08 M, half-maximal window 9x
alpha= 10.0: peak at 1.08e-07 M, max [PLE] 8.19e-08 M, half-maximal window 20x
```

Cooperativity does not move the peak in this parameterization, where both binary affinities are equal and both proteins are at the same concentration; it raises the peak and widens the dose range around it. That widening is the practical reason to engineer cooperativity rather than merely measure it, since the usable window is bounded above as well as below.

**Lysine presentation.** Ubiquitin transfer needs a surface lysine on the target positioned within reach of the E2 active site in the assembled complex. A stable ternary complex with no accessible lysine in the right place degrades nothing, which is why ternary-complex prediction alone does not predict degradation.

**Kinetics over thermodynamics.** Degradation depends on the ternary complex's *residence time* relative to the ubiquitin-transfer rate, on resynthesis of the target, and on deubiquitinase activity. Reported potency is DC₅₀ (concentration for half-maximal degradation) and D_max (maximal fraction degraded) at a stated timepoint, and both are cell-line- and time-dependent.

## Predicting the ternary complex

The structural precedent that makes the prediction worth attempting: the BRD4^BD2^–MZ1–VHL complex (Gadd et al., *Nat Chem Biol* 2017) showed that MZ1's selectivity for BRD4 over BRD2/3, despite a non-selective warhead, comes from protein–protein contacts formed only in the ternary complex. Degrader selectivity can therefore exceed warhead selectivity, which is why a promiscuous warhead is an acceptable starting point and why the interface, not the warhead, is the object to predict.

Docking a PROTAC is the Ch. 164 problem with every difficulty amplified: two proteins whose relative orientation is unknown, a highly flexible linker, and a quality criterion that is a protein–protein interface rather than a pocket fit. Protein–protein docking with linker-conformer filtering is the classical pipeline — PRosettaC and the Ciulli-group protocols implement it, and the linker-span filter is its discriminating step because it is geometrically exact where the scoring function is not:

```python
import numpy as np

def linker_feasible(target_exit_vector, ligase_exit_vector, linker_atoms,
                    max_extension_per_atom=1.25, min_fraction=0.4):
    """Can a linker of N heavy atoms span the two attachment points in this
    docked pose? Upper bound is near-fully-extended; lower bound reflects
    that a collapsed linker is entropically and sterically penalized."""
    d = np.linalg.norm(np.asarray(target_exit_vector) -
                       np.asarray(ligase_exit_vector))
    max_span = linker_atoms * max_extension_per_atom
    return {
        "attachment_distance_A": float(d),
        "max_span_A": max_span,
        "feasible": min_fraction * max_span <= d <= max_span,
        "extension_fraction": float(d / max_span) if max_span else None,
    }

def screen_poses(poses, linker_atoms):
    """Filter docked target-ligase poses by linker geometry before scoring,
    which is far cheaper than scoring them."""
    return [p for p in poses
            if linker_feasible(p["target_exit"], p["ligase_exit"],
                               linker_atoms)["feasible"]]
```

The `extension_fraction` is the design handle: poses requiring near-full extension (>0.9) are strained and usually disappear on resampling, while poses at 0.5–0.8 survive. A further structural point constrains how any of these outputs should be read — degrader ternary complexes are ensembles, a crystal structure resolves one member, and a single predicted pose misrepresents the system, so the useful output of a sampling protocol is a scored ensemble.

Learned approaches now include SE(3)-equivariant ternary complex prediction (arXiv:2502.18875) and diffusion docking for glue-induced complexes (DiffTernary, bioRxiv 10.64898/2026.11.09.765352). Generative sampling with physics-based scoring has been used to reconstruct non-canonical glue interfaces — those lacking a recognizable degron motif — and to predict degrader resistance mutations (arXiv:2612.09095), which is the most functionally meaningful validation available for a predicted interface.

Co-folding models (Ch. 166) are now routinely applied to these systems, on a training set containing few degrader ternary complexes and with no established performance figure on them. The caution from Ch. 167 applies with extra force: **a predicted glue-induced structure establishes neither cooperativity nor selectivity nor degradation.** It is a geometric hypothesis. Cooperativity is a thermodynamic quantity requiring the binary and ternary affinities; selectivity requires the same calculation against every other protein the remodelled E3 surface might recognize; degradation requires lysine geometry, kinetics, and a cell. Reporting a predicted ternary structure as evidence of a degrader is the field's characteristic overclaim.

Experimental ground truth is correspondingly valuable and scarce. Native mass spectrometry resolves ternary stoichiometry and shows that linker length and warhead identity affect the complex differently (bioRxiv 10.64898/2026.09.29.755516), and curated MD atlases of cereblon neosurface organization across glue complexes (bioRxiv 10.64898/2026.12.14.774073) give the structural reference that model evaluation needs.

## Degradability and activity prediction

Two different questions are routinely conflated:

- **Is this target degradable at all?** A property of the protein — its lysine distribution, surface accessibility, turnover rate, subcellular localization, and whether any E3 can be positioned productively against it. Structure-aware GNN approaches address this directly (arXiv:2606.04021).
- **Will this molecule degrade this target in this cell line?** A property of the triple. DeepPROTACs (Li et al. 2023, *Nature Communications*) was the first widely used predictor of this kind, taking warhead, linker, E3 ligand, and pocket representations; DegradeQuery adds counterfactual tuple pretraining to make the prediction context-aware (arXiv:2608.10595), and ProMeta addresses the few-shot problem of transferring across E3 ligases (arXiv:2609.09891), which matters because the public data is dominated by cereblon and VHL. For glues, MG2Act follows the mechanism — engage the E3 first, then condition the neosurface — with sequential attention (bioRxiv 10.64898/2026.08.08.739980).

The data is the binding constraint. PROTAC-DB, PROTAC-Pedia, and TPDdb aggregate literature-reported DC₅₀ and D_max values measured in different cell lines, at different timepoints, by different assays (western blot, HiBiT, targeted proteomics), with publication bias toward actives. TACK (arXiv:2605.19579) is a recent attempt at a statistically evaluated dataset, and its existence is an admission that the earlier ones do not support reliable model comparison.

The generalization failure is severe and now quantified. Random splits over such a dataset inflate performance because near-duplicate molecules against the same target land on both sides; leave-one-target-out is the honest protocol and scores far worse. Decomposing that gap (arXiv:2605.11764) attributes the variance and identifies an **inter-laboratory ceiling**: because the same compound–target pair measured in different laboratories does not agree, there is an upper bound on achievable predictive accuracy that no model can exceed. Any paper reporting accuracy near that bound on a random split is measuring the split (Ch. 14).

## Generative degrader design

Most generative work treats the problem as **linker generation**: fix the warhead and E3 ligand, generate the linker. This is the inpainting problem of Ch. 177 with a specific constraint — the linker must span the two anchor points in the ternary geometry while permitting the induced interface. FlexiTAC generates linkers controllably across structural settings using a Bayesian flow network with posterior guidance (bioRxiv 10.64898/2026.08.26.747172), which addresses the characteristic failure of linker generators: producing chemistry that is valid but does not reach, or reaches but is conformationally strained.

Fixing the warhead is a real restriction, since it excludes discovering novel POI binders. **TACFormer** (Gharbi and Mercado, arXiv:2610.39891) conditions a GPT-style molecular decoder on ESM-2 representations of the POI sequence and generates the complete molecule, so the target enters as protein-level information rather than implicitly through a chosen warhead. On a dataset merging PROTAC-DB, TPDdb, and PROTAC-Pedia, the pretrained prior gave 98.18% validity, 91.99% uniqueness, and 66.67% novelty from 10,000 samples; target-conditioned generation gave 99.05% validity and 89.54% novelty with a macro-average 86.62% novel warheads. Two numbers are worth dwelling on. Uniqueness fell from 91.99% to 47.13% under conditioning — conditioning narrows the distribution, which is the point, and also the mode-collapse risk. And target-neighbourhood purity, the fraction of a generated molecule's nearest held-out neighbours sharing its conditioning target, reached 84.73% at $k=5$ against a leave-one-out reference of 92.27%, with enormous spread across targets: 27.37% for SMARCA4 against 99.57% for METTL14. The conditioning works, unevenly, and the variation across targets tracks how much data each has.

**SynGlue** (bioRxiv 10.1101/2025.08.28.672835) is the clearest example of a generative pipeline carried to experiment. It couples a data-driven module over a curated interaction database with a structure-guided module, with learned predictors of DC₅₀ and D_max as the objective. Data-driven design for BRD4 produced compounds whose warheads were less than 50% similar to known PROTACs, with cmp1 at DC₅₀ 0.193 nM in MV-4-11 cells and cmp2 at 0.228 nM; structure-guided de novo design for GSPT1 gave cmp1 at about 1.1 nM with a Hill slope of 1.4 in 22Rv1 cells. Both were followed into xenograft models with reported tumour growth inhibition. The filtering funnel is as informative as the hits: about 74% of designs were rejected by constraint-based filtering, and a warhead funnel of 1,498 candidates narrowed to 22. Several further targets in the same work — androgen receptor, EGFR/CDK1, PRKX/DRD1 — remain computational only.

Related lines: multi-conditional diffusion for PROTAC design (DesignMaster, bioRxiv 10.64898/2026.06.15.732318), synthesis-constrained generation with reinforcement learning (SynPROTAC, bioRxiv 10.64898/2025.12.10.693572) applying Ch. 179's logic to a molecule whose synthesis is genuinely hard, and coupled objective-guided discrete flows that design the components jointly rather than sequentially (CupOFMoCA, arXiv:2611.16099). De novo macrocyclic molecular glues (bioRxiv 10.64898/2026.08.21.746227) and data-driven glue discovery frameworks (GlueFinder, bioRxiv 10.1101/2025.10.17.683126) attack the harder glue problem, where there is no linker to optimize and the entire molecule must create the interface.

## Degrader ADMET

PROTACs typically have molecular weights of 800–1,100 Da, high heavy-atom counts, and many rotatable bonds, placing them beyond rule-of-five space. The ADMET predictors of Ch. 161 are trained on small molecules and do not transfer.

**Permeability** is the dominant liability. Passive permeation of a molecule this size depends on *chameleonicity* — the ability to adopt compact, intramolecularly hydrogen-bonded conformations in membrane-like environments and extended polar conformations in water. Conformational persistence across an ensemble, rather than compactness at one minimum, is what correlates with passive permeability across PROTAC ensembles (bioRxiv 10.64898/2026.10.05.756765), which makes this a conformer-ensemble problem (Ch. 160) rather than a descriptor problem. The modelling difficulty is compounded by data: public PAMPA measurements are scarce and inconsistent, and assembling a usable set has required LLM-assisted extraction from literature with expert review (arXiv:2610.07998).

**Synthetic accessibility** is a first-order constraint rather than an afterthought, because a PROTAC is assembled from three pieces with orthogonal chemistry. Route-derived accessibility scoring trained on actual retrosynthetic routes (RetroTAC, arXiv:2610.13639) is the appropriate measure, and connects directly to Part XXI.

**Safety** has produced a specific clinical signal: among the 40-plus PROTACs and 20-plus molecular glues in clinical trials, a subset has shown severe dose-limiting QTc prolongation leading to clinical holds or terminations, and cooperativity tuning has been proposed as a mitigation strategy (bioRxiv 10.64898/2026.11.28.769922). The connection is mechanistic — higher cooperativity allows lower exposure for the same degradation — and it is the clearest case where a degrader-specific design parameter maps onto a degrader-specific toxicity.

**Selectivity** is not the warhead's selectivity. A promiscuous warhead can yield a selective degrader if only one of its targets forms a productive ternary complex, and a selective warhead can yield a promiscuous degrader if the E3 surface recognizes additional proteins. The measurement is global proteomics, not a kinase panel, and the prediction problem is the proteome-wide version of Ch. 172.

## What to require of a reported result

- DC₅₀ and D_max **with cell line, timepoint, and assay**. A DC₅₀ without these is uninterpretable.
- A **full dose–response** through the hook region, not a single concentration.
- **Cooperativity** measured, not inferred from a structure.
- **Proteome-wide selectivity**, since off-target degradation is the modality's characteristic risk.
- For a predictor, **leave-one-target-out** performance and a statement of where it sits relative to the inter-laboratory ceiling.
- For a generative model, **what was synthesized and measured**, distinguished from what was scored. A validity-and-novelty table is a property of the sampler (Ch. 173).
