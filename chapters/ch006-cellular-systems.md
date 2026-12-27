# Chapter 6 - Cellular Systems

- [Signalling](#signalling)
- [Metabolism](#metabolism)
- [The cell cycle](#the-cell-cycle)
- [Differentiation and development](#differentiation-and-development)
- [Cell types as attractor states](#cell-types-as-attractor-states)
- [What a cell-level model needs](#what-a-cell-level-model-needs)

## Signalling

A signalling pathway converts an extracellular condition into a change in gene expression or enzyme activity. The recurring architecture is: receptor → transducer → amplifier cascade → effector → transcriptional response, with feedback at several points.

**Receptor classes.** Receptor tyrosine kinases (EGFR, insulin receptor, FGFR) dimerize on ligand binding and trans-autophosphorylate, creating phosphotyrosine docking sites for SH2-domain adaptors. G-protein-coupled receptors — ~800 in human, the largest drug-target family — undergo a conformational change that activates a heterotrimeric G protein, which then modulates adenylate cyclase or phospholipase C; the same receptor also signals through β-arrestin, and ligands that favour one branch (biased agonism) are a deliberate design objective in drug discovery. Cytokine receptors recruit JAK kinases that phosphorylate STATs, which dimerize and translocate. Nuclear receptors are themselves ligand-activated transcription factors, which collapses the entire cascade into one protein. Notch is cleaved on ligand contact and its intracellular domain goes directly to the nucleus, giving a pathway with no amplification and therefore no signal gain — appropriate for a short-range, contact-dependent lateral-inhibition mechanism.

**Canonical cascades.** MAPK (RAS→RAF→MEK→ERK), PI3K→AKT→mTOR, JAK-STAT, Wnt/β-catenin, Hedgehog, Notch, TGF-β/SMAD, NF-κB. These are not independent: they share components, cross-inhibit, and converge on overlapping transcription-factor sets, so "pathway" is a useful bookkeeping abstraction and a poor mechanistic one. The MAPK cascade is the best-studied example of signal processing in a biological circuit — the triple-kinase arrangement with multisite phosphorylation produces ultrasensitivity, which converts a graded input into a switch-like output, and the measured Hill coefficients for ERK activation can exceed 4.

**Design principles that recur.** Amplification (one receptor activates many kinase molecules); ultrasensitivity from zero-order kinetics and multisite phosphorylation; negative feedback producing adaptation, so the output tracks the *change* in input rather than its level; positive feedback producing bistability and hysteresis; incoherent feedforward loops producing fold-change detection and pulse generation; scaffolds enforcing specificity among shared components; and spatial compartmentalization, including condensate formation, as a specificity mechanism. These are the same motifs synthetic biology reuses when building circuits (Track F), and the reason the circuit literature and the signalling literature read alike.

Signalling is the most frequently mutated layer in cancer: RTK-RAS-MAPK and PI3K-AKT alterations dominate driver catalogues, whose construction is Ch. 51, because mutations that make a node constitutively active convert a conditional growth signal into an unconditional one.

## Metabolism

Metabolism is a stoichiometric network of several thousand reactions converting nutrients into energy and biomass. The organizing structure: **catabolism** (glycolysis, the TCA cycle, oxidative phosphorylation, β-oxidation) degrades substrates to produce ATP and reducing equivalents (NADH, FADH₂, NADPH); **anabolism** builds amino acids, nucleotides, lipids and cofactors. One-carbon and folate metabolism supplies methyl groups for both nucleotide synthesis and the methylation of DNA and histones, which couples metabolic state directly to epigenetic state (Ch. 3).

Regulation operates on three timescales: allosteric control of enzyme activity in seconds (Ch. 5), covalent modification in minutes, transcriptional control of enzyme abundance in hours. Flux is usually controlled distributively rather than by a single rate-limiting step, which metabolic control analysis formalizes through flux control coefficients that sum to one across a pathway.

**Constraint-based modelling** is the workhorse computational method. A genome-scale metabolic model encodes a stoichiometric matrix S (metabolites × reactions) plus flux bounds and gene-protein-reaction associations. Assuming a steady state, Sv = 0 defines a flux space; flux balance analysis selects a point by maximizing an objective, usually a biomass-composition pseudo-reaction.

```python
import cobra
from cobra.io import load_model

model = load_model("iML1515")              # E. coli K-12 MG1655, 1515 genes
model.objective = "BIOMASS_Ec_iML1515_core_75p37M"
model.reactions.EX_glc__D_e.lower_bound = -10   # mmol gDW^-1 h^-1 uptake

solution = model.optimize()
print(solution.objective_value)            # predicted growth rate, h^-1

# Which single gene deletions are lethal under this medium?
from cobra.flux_analysis import single_gene_deletion
ko = single_gene_deletion(model)
lethal = ko[ko.growth < 1e-6]

# Flux variability: the range each reaction can take at 90% of optimal growth
from cobra.flux_analysis import flux_variability_analysis
fva = flux_variability_analysis(model, fraction_of_optimum=0.9)
```

FBA predicts growth rates and gene essentiality in microbes well enough to guide strain engineering, and this is the main success of mechanistic whole-cell modelling. Its limits are structural: the steady-state assumption excludes dynamics, the biomass objective is an assumption rather than a measurement and is wrong for non-growing and for human cells, and the model contains no enzyme kinetics, so it cannot predict concentrations. Extensions address these partially — resource-allocation models (ME-models) add proteome cost, dynamic FBA adds time, thermodynamic constraints exclude infeasible loops, and ¹³C flux analysis measures flux directly rather than predicting it (Ch. 80).

## The cell cycle

G1 → S (DNA replication) → G2 → M (mitosis), with G0 as a reversible exit. Progression is driven by cyclin-dependent kinases whose activity is gated by cyclin abundance, inhibitory phosphorylation, and CDK inhibitors (p21, p27, p16). The architecture is a relaxation oscillator built from cyclin synthesis, CDK activation by positive feedback, and ubiquitin-mediated cyclin destruction by the APC/C — bistable transitions with hysteresis rather than a smooth cycle, which is what makes the transitions irreversible.

Checkpoints verify completion before the next step: the G1/S restriction point integrates growth and DNA-damage signals through p53 and RB; the intra-S and G2/M checkpoints respond to damage and incomplete replication via ATM/ATR→CHK1/CHK2; the spindle assembly checkpoint delays anaphase until every kinetochore is attached. Checkpoint loss is near-universal in cancer, and the resulting chromosomal instability generates the aneuploidy and complex structural events of Ch. 54. Therapeutically the checkpoints are exploitable: CDK4/6 inhibitors, PARP inhibitors in homologous-recombination-deficient tumours (synthetic lethality), WEE1 and ATR inhibitors.

For data analysis, cell-cycle phase is a dominant and usually unwanted source of variance in single-cell expression data. It is estimated from the expression of S-phase and G2/M marker gene sets and either regressed out or modelled explicitly; doing neither leaves clusters that are phase, not cell type.

## Differentiation and development

Development converts one genome into hundreds of stably distinct cell types without changing the sequence. The mechanism is a sequence of transcription-factor states, each stabilized by autoregulation and cross-repression, laid down over space by morphogen gradients and over time by signalling.

**Morphogens** (Shh, BMP, Wnt, retinoic acid, Nodal) form concentration gradients that cells read as positional information, converting a continuous gradient into discrete domains through threshold responses built from cross-repressive transcription-factor pairs. The classic quantitative case is the neural tube, where a Shh gradient and a BMP gradient from opposite poles specify progenitor domains whose boundaries are sharpened by mutual repression, and where the readout depends on gradient duration as well as amplitude.

**Lineage specification** proceeds through progressively restricted progenitors. Master regulators are TFs sufficient to impose a fate (MyoD for muscle, PU.1 and GATA1 in the haematopoietic bifurcation). Their sufficiency is the experimental basis of reprogramming: four factors (OCT4, SOX2, KLF4, MYC) revert somatic cells to pluripotency, and direct transdifferentiation between somatic types works with the right factor set. Reprogramming works because these are pioneer factors (Ch. 3) that can engage closed chromatin.

**Epigenetic stabilization** makes states heritable through division. Polycomb (H3K27me3) and Trithorax maintain repressed and active states respectively; DNA methylation locks in silencing; the net effect is that a differentiated state persists without the inducing signal.

## Cell types as attractor states

Waddington's epigenetic landscape, read literally as dynamical systems theory, says: the gene-regulatory network defines a vector field on expression space, differentiated cell types are stable fixed points, differentiation is a trajectory between basins, and reprogramming is a forced transition out of one. This is the conceptual basis for interpreting single-cell expression manifolds (Ch. 65) and for the claim that a cell type is a discrete thing rather than an arbitrary clustering threshold.

The minimal model is the mutually repressing pair with autoactivation — the Huang model of the GATA1/PU.1 bifurcation, and the same topology as the synthetic toggle switch.

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

def toggle(t, x, a=5.0, b=1.0, n=4):
    """Mutual repression with autoactivation. Two stable states plus an
    unstable mixed state for a > 1 and n > 1."""
    x1, x2 = x
    dx1 = a * x1**n / (1 + x1**n + x2**n) - b * x1
    dx2 = a * x2**n / (1 + x1**n + x2**n) - b * x2
    return [dx1, dx2]

def fixed_points(guesses, **kw):
    out = []
    for g in guesses:
        root, _, ok, _ = fsolve(lambda y: toggle(0.0, y, **kw), g, full_output=True)
        if ok == 1 and not any(np.allclose(root, r, atol=1e-4) for r in out):
            out.append(root)
    return out

def jacobian(x, eps=1e-6, **kw):
    f0 = np.array(toggle(0.0, x, **kw))
    J = np.empty((2, 2))
    for j in range(2):
        xp = np.array(x, dtype=float)
        xp[j] += eps
        J[:, j] = (np.array(toggle(0.0, xp, **kw)) - f0) / eps
    return J

pts = fixed_points([(0.1, 4.0), (4.0, 0.1), (2.0, 2.0), (0.0, 0.0)])
for p in pts:
    eig = np.linalg.eigvals(jacobian(p))
    kind = "stable" if np.all(eig.real < 0) else "unstable/saddle"
    print(np.round(p, 3), kind)

traj = solve_ivp(toggle, (0, 50), [1.05, 1.0], dense_output=True, rtol=1e-8)
```

The two stable fixed points are the committed states; the symmetric point is unstable, so a small bias decides the fate, which is the dynamical reading of stochastic lineage choice. Adding noise converts the deterministic picture into a stationary distribution whose modes are the cell types, and makes transition rates between basins — not just basin identity — the quantity of interest.

The caveats are important because the metaphor is frequently over-read. Observed single-cell manifolds are not the landscape: they are a sample of states, embedded by a nonlinear dimensionality reduction with no guaranteed relation to the dynamics (Ch. 61). Pseudotime orders cells by transcriptional similarity, not by time, and is only a trajectory if the process is asynchronous and well sampled. Inferring the vector field from snapshots is under-determined without additional assumptions — which is what RNA velocity supplies, and why its assumptions have drawn substantive criticism (Ch. 65). Lineage tracing with heritable barcodes provides the actual ancestry and is the appropriate ground truth. And many cell states are not attractors at all but steady states maintained by continuous signalling from a niche, which collapse when the niche is removed — the standard difficulty in differentiating cells in vitro and in keeping primary cells in culture.

## What a cell-level model needs

Sequence-to-phenotype prediction fails at the cell boundary: the same genome gives different phenotypes in different cell states, so a model needs a representation of state. The options in current use are a cell-type label, a learned embedding from expression (Ch. 12), a measured accessibility profile, or an explicit mechanistic network. Perturbation data — Perturb-seq and its variants, which pair a CRISPR perturbation with a single-cell readout (Ch. 8) — is the training signal that makes state-conditional prediction tractable, and the Tahoe-100M-scale resources (Ch. 13) exist because the quantity of such data is the binding constraint. Whether current models extrapolate to unseen perturbations, as opposed to interpolating among seen ones, is the open question of Track E.
