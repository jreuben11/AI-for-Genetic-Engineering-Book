# Chapter 397 - Combination and Polypharmacology Strategies

- [Why combinations](#why-combinations)
- [Synergy: definitions and their disagreements](#synergy-definitions-and-their-disagreements)
- [Reproducibility](#reproducibility)
- [Dose–response surfaces](#doseresponse-surfaces)
- [Resistance modelling](#resistance-modelling)
- [Designing combinations rather than finding them](#designing-combinations-rather-than-finding-them)
- [Polypharmacology as a single-molecule alternative](#polypharmacology-as-a-single-molecule-alternative)

## Why combinations

Three distinct rationales, often conflated:

**Resistance suppression.** Two agents with independent resistance mechanisms require simultaneous escape. If single-agent resistance arises at frequency $p_1$ and $p_2$ through independent mechanisms, combination resistance arises at $p_1 p_2$. This is the HIV and tuberculosis argument, and it is the strongest and best-validated reason for combination therapy — it requires no synergy whatsoever, only independence.

**Pathway coverage.** Blocking two nodes of a pathway with feedback, or two parallel pathways, where blocking one upregulates the other. BRAF plus MEK in melanoma is the archetype: BRAF inhibition alone causes paradoxical MAPK reactivation, and adding a MEK inhibitor both improves efficacy and *reduces* the cutaneous squamous-cell carcinomas that BRAF inhibition causes.

**Dose reduction.** Two agents at sub-maximal doses to stay below each one's toxicity threshold while achieving combined efficacy. Requires that the toxicities be non-overlapping, which is the condition that usually fails.

Only the second requires synergy in any technical sense. The first and third require additivity and non-overlapping resistance or toxicity. Much of the synergy-prediction literature is answering a question that most combination programmes do not ask.

## Synergy: definitions and their disagreements

"Synergy" means more than additive, and "additive" has at least four non-equivalent definitions.

**Loewe additivity.** Based on dose equivalence: a drug combined with itself must be additive. For effect level $E$, with $d_1, d_2$ the doses in combination and $D_1, D_2$ the doses of each alone producing $E$, the combination index is

$$\mathrm{CI} = \frac{d_1}{D_1} + \frac{d_2}{D_2}$$

with CI < 1 synergistic. Undefined where either drug cannot reach $E$ alone, which excludes any combination with a partial agonist or a drug with low efficacy.

**Bliss independence.** Based on probabilistic independence of effect: $E_{AB} = E_A + E_B - E_A E_B$ for fractional effects. Self-inconsistent — a drug combined with itself appears synergistic — but defined everywhere and insensitive to the dose–response shape.

**Highest Single Agent (HSA).** $E_{AB} > \max(E_A, E_B)$. A low bar; most combinations pass. Clinically relevant nonetheless, because it is the comparison a trial actually makes.

**Zero Interaction Potency (ZIP).** Interpolates between Loewe and Bliss by comparing the observed response surface to one assuming neither drug changes the other's potency. The current default in the computational literature, implemented in SynergyFinder.

The practical consequence: **a combination's synergy classification depends on which model is used, and the models disagree frequently.** Published screens report different top hits depending on the metric. Any synergy claim must name the model, and a claim that holds under only one of the four should be reported as such.

```python
import numpy as np
from scipy.optimize import curve_fit

def hill(d, emax, ec50, h):
    return emax * d**h / (ec50**h + d**h)

def fit_single_agent(doses, effects):
    p0 = [max(effects), np.median(doses), 1.0]
    popt, _ = curve_fit(hill, doses, effects, p0=p0, maxfev=50_000,
                        bounds=([0, 1e-12, 0.1], [1.5, 1e6, 10]))
    return dict(zip(("emax", "ec50", "h"), popt))

def synergy_scores(d1, d2, observed, p1, p2):
    """Observed combination effect against four reference models.
    d1, d2: dose grids (meshgrid-flattened); observed: fractional effect.
    p1, p2: single-agent Hill parameters."""
    e1 = hill(d1, **p1)
    e2 = hill(d2, **p2)

    bliss = e1 + e2 - e1 * e2
    hsa = np.maximum(e1, e2)

    # Loewe: dose of each alone producing the observed combination effect
    def inverse_hill(e, emax, ec50, h):
        e = np.clip(e, 1e-9, emax - 1e-9)
        return ec50 * (e / (emax - e)) ** (1.0 / h)

    with np.errstate(invalid="ignore", divide="ignore"):
        D1 = inverse_hill(observed, **p1)
        D2 = inverse_hill(observed, **p2)
        ci = d1 / D1 + d2 / D2

    return {
        "bliss_excess": observed - bliss,
        "hsa_excess": observed - hsa,
        "loewe_ci": ci,                      # <1 synergy, nan where undefined
        "agreement": np.sign(observed - bliss) == np.sign(1.0 - ci),
    }
```

The `agreement` field is the one to report. A combination where Bliss and Loewe disagree in sign is a combination whose synergy is a modelling artefact.

## Reproducibility

Synergy prediction has a reproducibility problem at the data level, which bounds what any model trained on it can achieve. The key finding is from the comparison of the two large published oncology combination screens: the NCI-ALMANAC and the Merck/O'Neil datasets overlap in drug pairs and cell lines, and the correlation between their synergy scores on the overlapping subset is modest. The AstraZeneca-DREAM drug combination prediction challenge (Menden et al., *Nat Commun* 2019) found that the best-performing methods achieved Spearman correlations in the region of 0.4 on held-out combinations, and that performance collapsed for combinations involving drugs absent from training — the realistic deployment case.

Sources of the irreproducibility, each addressable:

- **Cell line identity and drift.** The same nominal line differs between laboratories; STR authentication is necessary and insufficient, because passage-dependent drift is real.
- **Viability assay.** ATP-based (CellTiter-Glo), dye-reduction and imaging-based readouts give different dose–response curves for the same compound, particularly for cytostatic agents.
- **Endpoint timing.** 72 h versus 120 h changes the apparent effect substantially for slow-acting agents, and changes the relative weighting of cytostatic and cytotoxic contributions.
- **Growth-rate confounding.** The dominant systematic artefact. Cell lines divide at different rates, so a fixed-duration assay gives fast-dividing lines more population doublings and larger apparent drug effects. The GR (growth-rate normalized) metrics of Hafner et al. (*Nat Methods* 2016) correct this, and uncorrected viability-based screens conflate drug sensitivity with proliferation rate.
- **Dose grid.** Synergy metrics are computed from a surface, and a coarse or badly centred grid produces unstable estimates.

Any model trained on these datasets inherits all of it, which is why reported prediction correlations of 0.5–0.7 on held-out *wells* fall to 0.2–0.4 on held-out *combinations* and lower still on held-out drugs.

## Dose–response surfaces

The complete description of a two-drug combination is a response surface $E(d_1, d_2)$, and the useful information is in its shape rather than in a single scalar.

Two surfaces with identical maximum synergy scores can behave entirely differently in vivo: one synergistic only at high doses of both agents (unreachable clinically), another synergistic across a broad ratio range (robust to PK variation). The clinically relevant question is whether the synergistic region is reachable at tolerated exposures of both agents simultaneously, which requires mapping the surface onto the achievable plasma concentration ranges.

$$\text{Useful synergy} = \text{synergy} \cap \{(d_1, d_2) : d_1 \le C_{\max,1}^{\text{tol}},\ d_2 \le C_{\max,2}^{\text{tol}}\}$$

This intersection is computable and almost never reported. A screen that identifies synergy at 10 μM of each agent, where one has a tolerated free C_max of 100 nM, has identified nothing actionable.

The second practical consideration is scheduling. A combination's effect depends on sequence and timing when the mechanisms interact dynamically: sequential administration can outperform concurrent administration when the first agent sensitizes to the second, and concurrent administration can be antagonistic when one agent arrests the cycle that the other requires. A static dose–response surface cannot represent this, and the experiments that would — full schedule matrices — are rarely run.

## Resistance modelling

The mathematics of resistance is the strongest argument for combinations and is often stated loosely. The Goldie–Coldman framing: for a tumour of $N$ cells with per-division mutation rate $\mu$ to resistance against a given agent, the probability that no resistant cell pre-exists is approximately $e^{-\mu N}$.

```python
import numpy as np

def resistance_probability(N, mu_per_agent, n_agents, independent=True):
    """Probability that at least one fully resistant cell pre-exists.

    N: tumour cell count. mu_per_agent: per-cell probability of carrying a
    resistance mutation to one agent. independent: whether the resistance
    mechanisms are genuinely independent (no shared efflux, no shared
    upstream node, no multidrug phenotype).
    """
    if independent:
        p_cell = mu_per_agent ** n_agents
    else:
        p_cell = mu_per_agent              # one mechanism covers all agents
    return 1.0 - np.exp(-N * p_cell)

N = 1e9
for mu in (1e-6, 1e-7):
    for k in (1, 2, 3):
        p_ind = resistance_probability(N, mu, k, independent=True)
        p_dep = resistance_probability(N, mu, k, independent=False)
        print(f"mu={mu:.0e} agents={k}: independent {p_ind:.3e}, "
              f"shared mechanism {p_dep:.3e}")
```

```
mu=1e-06 agents=1: independent 1.000e+00, shared mechanism 1.000e+00
mu=1e-06 agents=2: independent 9.995e-04, shared mechanism 1.000e+00
mu=1e-06 agents=3: independent 1.000e-09, shared mechanism 1.000e+00
mu=1e-07 agents=2: independent 1.000e-05, shared mechanism 1.000e+00
```

With $\mu = 10^{-6}$ and $N = 10^9$, single-agent resistance pre-exists with near-certainty, two independent agents reduce it to about 0.1%, and three make it negligible — **and if the resistance mechanism is shared, adding agents changes nothing, at any count.** Efflux-pump upregulation, loss of an apoptotic effector, and epithelial–mesenchymal transition are all shared mechanisms across structurally unrelated drugs, and a combination built on two agents that both depend on an intact apoptotic pathway is not two independent agents.

The design requirement is therefore to establish mechanistic independence of resistance, not merely structural dissimilarity of the agents. The experiment is a resistance-selection campaign against each agent alone, followed by cross-resistance testing of each resistant line against the other agent. This is the same experiment as in Ch. 366, run for a different purpose, and it is the evidence a combination rationale needs.

## Designing combinations rather than finding them

Combination screens are large: $n$ drugs give $\binom{n}{2}$ pairs, each needing a dose matrix, each in multiple cell lines. A 100-drug screen is 4,950 pairs and, at a 6×6 matrix in 50 lines, about 9 million wells. Prioritization is unavoidable.

Rational prioritization, in order of evidential strength:

1. **Known feedback.** Pathway topology predicts which inhibitions relieve which brakes. MAPK, PI3K/AKT/mTOR and the receptor tyrosine kinase layer are well enough mapped that the feedback predictions are reliable, and BRAF+MEK, and the vertical-inhibition combinations generally, came from this.
2. **Synthetic lethality.** A genetic interaction mapped by CRISPR screening (Ch. 366) translated into a pharmacological pair. PARP inhibitors in *BRCA*-mutant tumours is the validated instance, and the translation rate from genetic synthetic lethality to pharmacological synergy is lower than the enthusiasm for it implies — the usual reasons are partial inhibition versus knockout and the need for both agents' exposures to coincide in the same cell.
3. **Resistance mechanism anticipation.** Identify the escape route to agent A and pair it with an agent blocking that route. The EGFR/MET combinations in lung cancer follow this logic.
4. **Transcriptional complementarity.** Pair agents whose single-agent signatures reverse different parts of the disease signature. Weak, and the basis of most computational combination predictions.
5. **Model-based search over the screen.** Active learning over the pair × cell-line matrix, measuring a fraction and predicting the rest. Appropriate where the screen is the only option, and subject to the reproducibility bounds of Section 3.

The honest ordering is that 1 and 3 have produced approved combinations, 2 has produced one major class, and 4 and 5 have produced publications. The asymmetry is informative: combinations that work are usually explicable mechanistically before they are tested, and the screening approaches have mostly rediscovered what pathway reasoning already indicated.

## Polypharmacology as a single-molecule alternative

A single molecule hitting several targets avoids combination pharmacokinetics entirely: one exposure profile, one dose, no risk of the two agents reaching the same cell at different times, and a much simpler regulatory path than a fixed-dose combination of two new molecular entities.

The precedent is substantial and mostly accidental. Multi-kinase inhibitors (sunitinib, sorafenib, lenvatinib, cabozantinib) are approved and their efficacy is attributed to the aggregate of their targets; clozapine's efficacy in treatment-resistant schizophrenia is attributed to its receptor profile rather than to any single target.

Designing it deliberately is harder than designing selectivity. The requirements: the targets' binding sites must be similar enough to be engaged by one chemotype, the required potencies at each target must be achievable simultaneously within one exposure window, and the off-targets that come with the required promiscuity must be tolerable. The third condition is the binding one — a molecule designed to hit three related kinases will hit twenty, and the twenty are not chosen.

The computational framing is a multi-objective optimization with both positive and negative potency targets:

$$\min_{\text{molecule}} \sum_{t \in T_{\text{on}}} \max(0, \mathrm{pIC}_{50}^{\text{req}}(t) - \mathrm{pIC}_{50}(t))
+ \lambda \sum_{t \in T_{\text{off}}} \max(0, \mathrm{pIC}_{50}(t) - \mathrm{pIC}_{50}^{\text{max}}(t))$$

which is well posed and requires a reliable multi-target activity model (Ch. 367) to evaluate. The applicability-domain problem bites hard here: the optimization will exploit any target where the model is poorly constrained, producing molecules predicted to hit three targets and selectively avoid twenty, which is exactly the regime where the predictions are least reliable.
