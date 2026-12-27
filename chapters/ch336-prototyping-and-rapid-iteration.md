# Chapter 336 - Prototyping and Rapid Iteration

- [The economic case](#the-economic-case)
- [What transfers and what does not](#what-transfers-and-what-does-not)
- [Circuit prototyping](#circuit-prototyping)
- [Pathway prototyping](#pathway-prototyping)
- [Bulk versus liposome](#bulk-versus-liposome)
- [A prototyping workflow that respects the limits](#a-prototyping-workflow-that-respects-the-limits)

## The economic case

The design–build–test–learn cycle in a cell is bounded below by transformation, outgrowth, colony picking and overnight culture: two to four days per iteration, and per-variant cost dominated by cloning labour. In cell-free expression the template can be a linear PCR product or a plasmid added directly to the reaction, so build time collapses to the PCR and test time to hours. Reactions are a few microlitres, so acoustic dispensing puts hundreds of variants on a plate.

The quantitative consequence is a change in what kind of search is affordable. Testing a combinatorial set of promoter × RBS × terminator variants for one transcription unit is 100–1000 reactions, which is one plate in cell-free and a month in cells. Since Ch. 334 establishes that composite behaviour is not reliably predictable, the ability to enumerate rather than predict is the practical substitute for a model.

## What transfers and what does not

The useful framing is as a classifier with asymmetric error rates. A cell-free screen predicts cellular behaviour with:

- **High specificity for failure.** A construct that produces no protein in TXTL will not produce protein in a cell; a circuit with no logic separation cell-free will not have it in a cell. Negative results transfer reliably, because the failures are usually at the level of sequence, folding or part function, which are shared.
- **Low precision for quantitative rank.** The rank order of variants by expression level transfers only partially. Reported correlations between cell-free and in vivo expression for part libraries are positive and moderate, not tight, and the rank inversions concentrate in specific classes: parts whose function depends on growth-rate-dependent machinery, parts whose output is degraded differently, and parts affected by plasmid copy number.

The mechanistic reasons for rank inversion, in order of how often they are the explanation:

| Cause | Why it inverts rank | Mitigation |
|---|---|---|
| T7 versus host polymerase | cell-free often uses T7; promoter strength ordering under σ70 differs entirely | use an all-*E. coli* σ70 extract so promoters are the same parts |
| Template form and concentration | linear template is degraded by RecBCD-derived exonuclease in lysate; concentration is set by hand, not by copy number | use plasmid template, or a *recBCD*-deficient extract / GamS protein |
| Protein degradation | lysate proteolysis differs from regulated cellular degradation | match degradation tags; include protease inhibitors or use PURE |
| mRNA stability | lysate RNase complement is depleted and variable | measure mRNA directly, not only protein |
| No growth dilution | long-lived species accumulate cell-free but are diluted in a cell | compare at matched effective decay, not matched time |
| Resource competition without growth feedback | burden effects are present but their growth consequence is absent | screen cell-free, then verify the top variants in cells under load |

```python
import numpy as np
from scipy.stats import spearmanr, pearsonr

def transfer_fidelity(cf_values, cell_values, labels=None, top_k=10):
    """Quantify how well a cell-free screen predicts cellular behaviour.

    Reports rank correlation overall and, separately, the recall of the
    cell-best variants within the cell-free top-k, which is what a screen
    is actually used for.
    """
    cf, iv = np.asarray(cf_values, float), np.asarray(cell_values, float)
    ok = np.isfinite(cf) & np.isfinite(iv) & (cf > 0) & (iv > 0)
    cf, iv = cf[ok], iv[ok]
    rho, p_rho = spearmanr(cf, iv)
    r, p_r = pearsonr(np.log(cf), np.log(iv))

    cf_top = set(np.argsort(-cf)[:top_k])
    iv_top = set(np.argsort(-iv)[:top_k])
    recall = len(cf_top & iv_top) / top_k

    # Negative predictive value: of variants cell-free calls dead, how many are?
    dead_threshold = np.percentile(cf, 10)
    called_dead = cf <= dead_threshold
    actually_low = iv <= np.percentile(iv, 25)
    npv = (called_dead & actually_low).sum() / max(called_dead.sum(), 1)

    return dict(spearman=float(rho), spearman_p=float(p_rho),
                log_pearson=float(r),
                top_k_recall=float(recall),
                negative_predictive_value=float(npv),
                n=int(ok.sum()))

def screening_plan(n_variants, cf_cost=3.0, cell_cost=60.0,
                   cf_top_k_recall=0.6, top_k=10):
    """Cost of screening all variants in cells vs cell-free then confirming."""
    all_in_cells = n_variants * cell_cost
    two_stage = n_variants * cf_cost + top_k * cell_cost
    # expected number of true top-k recovered by the two-stage plan
    expected_recovered = top_k * cf_top_k_recall
    return dict(all_in_cells_cost=all_in_cells, two_stage_cost=two_stage,
                saving=all_in_cells - two_stage,
                expected_true_top_recovered=expected_recovered,
                recommended="two-stage" if two_stage < all_in_cells
                            and cf_top_k_recall > 0.4 else "cells directly")
```

The `negative_predictive_value` is the metric that justifies the approach: a cell-free screen earns its place by cheaply eliminating the majority of variants that cannot work, not by identifying the single best one. Designing the workflow around that — screen broadly cell-free, confirm a shortlist in cells — matches the method's actual error structure.

## Circuit prototyping

Cell-free prototyping of circuits, as distinct from parts, works where the circuit's function is a steady-state input–output map and fails where it depends on a cellular property.

**Works:** combinational logic truth tables; repressor transfer function measurement; threshold matching between layers; sensor dose–response; RNA device function (toehold switches, riboswitches, STARs); CRISPRi gate characterization. In all of these the template concentration can be set to mimic a copy number, and the output is a protein level at a fixed time.

**Does not transfer:** anything requiring growth coupling or dilution (toggle-switch retention, growth-feedback-dependent bistability, burden effects on circuit state); long-timescale dynamics beyond the reaction's lifetime; circuits whose function depends on the cell's own regulation (stress responses, quorum signalling at native concentrations); and evolutionary stability, which is a property of a replicating population and has no cell-free counterpart (Ch. 356).

Oscillators are an instructive intermediate. A negative-feedback oscillator can be prototyped in cell-free only in a format that supplies continuous resource and removes products — a microfluidic chemostat or CECF — because in batch the reaction's own decay dominates the dynamics and the measured period reflects substrate exhaustion rather than circuit topology. A cell-free oscillation observed in batch is therefore not evidence that the circuit oscillates.

## Pathway prototyping

For metabolic pathways the cell-free advantage is different: enzymes can be supplied individually, at controlled ratios, by expressing each from its own template in the same reaction. This turns pathway balancing — normally a combinatorial cloning problem — into a pipetting problem, and it allows the flux response surface to be mapped over enzyme ratios directly.

The approach has two forms. *Cell-free protein synthesis driven pathway construction* expresses the enzymes in situ from DNA templates, so the experimental variable is template concentration. *Purified-enzyme reconstitution* adds the enzymes themselves, so the variable is enzyme concentration directly, at the cost of purifying each one.

What does not transfer: cofactor and redox balance, because the lysate's own metabolism supplies and consumes NAD(P)H and acetyl-CoA at rates that differ from a cell's; and product toxicity, which has no growth phenotype to express. A pathway balanced cell-free will usually need re-balancing in a cell, and the cell-free result's value is in narrowing the ratio search space rather than in determining it.

## Bulk versus liposome

A circuit characterized in bulk TXTL and the same circuit encapsulated in liposomes differ in ways that matter for anyone moving toward synthetic cells (Ch. 338):

- **Stochasticity.** A liposome of 1 µm diameter holds ~0.5 fL, so a 1 nM species is ~300 molecules and a single DNA template is 3 nM. Expression is stochastic and the population of liposomes shows wide distributions, with a substantial fraction expressing nothing. Quantitative description in liposomes therefore requires single-vesicle measurement and a stochastic model, not a bulk mean.
- **Encapsulation heterogeneity.** The number of DNA templates per vesicle is Poisson-distributed at best, and vesicle size distributions are broad, so the concentration per vesicle varies with both.
- **Membrane effects.** Surface-to-volume ratio at micron scale is high, so adsorption of proteins and of DNA to the membrane depletes the lumen; lipid composition changes this.
- **No exchange.** A sealed vesicle cannot be fed, so the reaction is batch regardless of the external format, unless pores or transporters are inserted (Ch. 338).

Gene expression noise in communicating synthetic-cell populations has been shown to be reduced relative to isolated vesicles (bioRxiv 10.64898/2026.09.24.754039), which is the liposome-scale analogue of the quorum-coupling result in cells (Ch. 330): coupling populations averages away compartment-to-compartment variation that no amount of per-compartment optimization removes.

## A prototyping workflow that respects the limits

1. Design the variant set combinatorially rather than selecting one design.
2. Build templates by PCR; verify by sequencing only the shortlist.
3. Screen cell-free in a format matched to what is being measured: batch for endpoint logic, CECF or chemostat for anything dynamic.
4. Use the screen to eliminate, not to rank: carry forward a shortlist of 5–20, not the single best.
5. Confirm the shortlist in cells, in the intended host, backbone and growth condition, with calibrated units (Ch. 309).
6. When cell-free and cellular ranks disagree, diagnose which row of the table above applies rather than discarding the method.

Step 4 is the one that distinguishes a workflow that works from one that produces a disappointing confirmation step. A cell-free screen's top variant becoming the fourth-best in cells is the expected outcome, not a failure of the screen.
