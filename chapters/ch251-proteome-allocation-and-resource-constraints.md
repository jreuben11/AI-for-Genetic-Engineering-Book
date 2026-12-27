# Chapter 251 - Proteome Allocation and Resource Constraints

- [The growth laws](#the-growth-laws)
- [Enzyme-constrained genome-scale models](#enzyme-constrained-genome-scale-models)
- [ME-models and resource balance analysis](#me-models-and-resource-balance-analysis)
- [Turnover numbers as the dominant uncertainty](#turnover-numbers-as-the-dominant-uncertainty)
- [Quantifying burden](#quantifying-burden)
- [Allocation as a design variable](#allocation-as-a-design-variable)

A cell has a finite protein budget. Every enzyme expressed to run an engineered pathway is protein not spent on growth, and every pathway's maximum flux is bounded by the mass of catalyst the cell can afford to make. Proteome-allocation models turn this accounting into a constraint on metabolic models, and they are the formalism that connects heterologous expression to measured growth defects.

## The growth laws

The empirical foundation is bacterial growth physiology. Across nutrient conditions, the ribosomal protein mass fraction of the proteome is linear in growth rate:

$$\phi_R = \phi_{R,0} + \frac{\lambda}{\kappa_t},$$

with $\phi_{R,0}$ an offset of inactive or reserve ribosomes and $\kappa_t$ a translational capacity (Scott et al., *Science* 2010). The complementary law holds under translation inhibition: as chloramphenicol reduces elongation rate, $\phi_R$ rises and $\lambda$ falls along a line whose slope reports the nutrient quality of the medium. The two lines intersect at the growth rate achievable for that medium.

The structural reading is a partitioned proteome with mass fractions summing to one:

$$\phi_R + \phi_P + \phi_Q = 1,$$

where $R$ is ribosome-affiliated protein, $P$ is the metabolic (catabolic plus anabolic) sector, and $Q$ is a growth-rate-independent housekeeping sector that in *E. coli* accounts for roughly half of total protein. Growth is then set by the flux balance between the $P$ sector producing precursors and the $R$ sector converting them to protein. Two predictions follow immediately and are both measured:

- Expressing a protein with no metabolic function at mass fraction $\phi_U$ reduces growth rate approximately linearly, $\lambda \approx \lambda_0 (1 - \phi_U / (1 - \phi_{R,0} - \phi_Q))$, because the useless protein is taken out of the $P$ and $R$ sectors proportionally.
- Overexpression beyond the point where the burden exceeds the pathway's benefit reduces product titre, which is why maximum titre occurs at intermediate expression and why a sweep over a promoter-strength library (Ch. 311) finds its best titre in the interior rather than at the strongest member.

Eukaryotic equivalents are less clean — yeast shows an analogous ribosomal law with a different offset, and mammalian cells have large non-allocatable sectors — but the accounting logic is identical.

## Enzyme-constrained genome-scale models

An FBA model (Ch. 264) has the constraint $S v = 0$ with flux bounds. Enzyme-constrained formulations add that each flux consumes enzyme at rate $v_j / k_{\mathrm{cat},j}$ and that total enzyme mass is bounded.

**GECKO** (Sánchez et al., *Molecular Systems Biology* 2017) implements this by splitting reversible reactions, introducing an explicit enzyme-usage variable $e_k$ (mmol gDW$^{-1}$) for each enzyme, and adding for each reaction

$$v_j - k_{\mathrm{cat},jk}\, e_{k} \leq 0$$

plus the pool constraint

$$\sum_k \mathrm{MW}_k\, e_k \leq P_{\mathrm{tot}} \cdot f \cdot \sigma,$$

where $P_{\mathrm{tot}}$ is total protein content (gP gDW$^{-1}$), $f$ the fraction of protein that is enzyme in the model, and $\sigma$ an average saturation factor. The model remains an LP. Where proteomics is available, individual $e_k$ are bounded above by measured abundance, which converts the model from a capacity bound into a condition-specific prediction.

The headline consequence is that enzyme-constrained models predict overflow metabolism without a hand-tuned uptake bound: acetate excretion in *E. coli* and the Crabtree effect in yeast emerge because respiration has higher enzyme cost per ATP than fermentation, so at high growth rate the protein-efficient route wins. Plain FBA requires an arbitrary oxygen or ATP-maintenance bound to reproduce the same phenotype.

Related formulations differ in bookkeeping, not in principle. MOMENT and its linearized form sMOMENT (with the AutoPACMEN toolchain) fold the enzyme constraint into fewer variables; ECMpy provides a COBRApy-native construction; GECKO 3.0 restructures the toolbox around a reusable `ecModel` object and improved $k_{\mathrm{cat}}$ sourcing.

```python
import cobra
from cobra.io import load_model

model = load_model("iML1515")

def add_protein_pool(model, kcats, mws, p_total=0.26, f=0.5, sigma=0.5):
    """Minimal GECKO-style enzyme constraint on an irreversible model.
    kcats: {reaction_id: 1/s}.  mws: {reaction_id: kDa of the catalysing complex}."""
    pool = cobra.Metabolite("prot_pool", compartment="c")
    draw = cobra.Reaction("prot_pool_exchange")
    draw.lower_bound, draw.upper_bound = 0.0, p_total * f * sigma   # g gDW^-1
    draw.add_metabolites({pool: 1.0})
    model.add_reactions([draw])
    for rid, kcat in kcats.items():
        rxn = model.reactions.get_by_id(rid)
        if rxn.lower_bound < 0:
            raise ValueError(f"{rid} must be split into irreversible halves first")
        # enzyme demand in g per mmol of flux: MW[kDa] / (kcat[1/s] * 3600 s/h)
        coeff = mws[rid] / (kcat * 3600.0)
        rxn.add_metabolites({pool: -coeff})
    return model

# Flux variability under the pool constraint reveals which reactions the budget binds.
# fva = cobra.flux_analysis.flux_variability_analysis(model, fraction_of_optimum=0.95)
```

The unit arithmetic above is where these models are usually broken: $k_{\mathrm{cat}}$ in s$^{-1}$, flux in mmol gDW$^{-1}$ h$^{-1}$, molecular weight in kDa = g mmol$^{-1}$, so enzyme demand per unit flux is $\mathrm{MW}/(3600\,k_{\mathrm{cat}})$ grams per mmol h$^{-1}$. A factor of 3600 error is invisible in the solution's shape and fatal to its magnitude.

## ME-models and resource balance analysis

Enzyme-constrained models charge for enzyme but do not model its synthesis. Models of metabolism *and* gene expression (ME-models) do: transcription, translation, complex formation, tRNA charging, rRNA synthesis and macromolecule degradation become explicit reactions with their own stoichiometry and enzyme requirements (O'Brien et al., *Molecular Systems Biology* 2013; COBRAme as the reusable framework).

The cost is that ME-models are not LPs. Dilution of every macromolecule by growth introduces terms proportional to $\mu$ multiplying the enzyme variables, so the constraint matrix depends on the objective. The standard solution is to fix $\mu$, solve the resulting LP for feasibility, and bisect on $\mu$ — which requires an LP solver at extended precision, because the coefficient magnitudes span the range from ribosome dilution to metabolic flux and double precision produces spurious infeasibility. Quad-precision solvers (`qMINOS`, `SoPlex` in iterative-refinement mode) are a hard requirement, not an optimization.

Resource balance analysis (Goelzer and Fromion) is the same idea organized around explicit cellular processes with capacity constraints, solved by the same bisection, and is the formalism behind the RBApy toolchain. The two converge in content and differ in the granularity at which machinery is lumped.

What ME-models buy over enzyme-constrained FBA: they predict gene expression levels, not just enzyme capacity; they capture the cost of the expression machinery itself, which is what makes burden quantitative; and they predict proteome reallocation under stress and nutrient shift without a separate regulatory model. What they cost: hundreds of additional parameters, principally the effective rates of the expression machinery, and a solve that takes minutes rather than milliseconds.

## Turnover numbers as the dominant uncertainty

Every formalism in this chapter takes $k_{\mathrm{cat}}$ as input, and Ch. 247 established how unreliable $k_{\mathrm{cat}}$ is: curated corpora aggregate incompatible assay conditions, and *in vitro* values systematically overestimate the apparent in vivo rate. The consequences are specific.

- **Coverage.** Direct measurements exist for a minority of reactions in a genome-scale model. The remainder are filled by homology transfer, by organism-level medians, or by learned predictors (DLKcat, TurNuP and successors). Each fill strategy introduces a different error structure; median-filling in particular biases the model toward treating all unmeasured reactions as equally cheap.
- **Direction of error.** *In vitro* $k_{\mathrm{cat}}$ exceeds the *in vivo* apparent maximum $k_{\mathrm{app}}^{\max}$ for most enzymes, so an enzyme-constrained model built from *in vitro* values underestimates enzyme demand and overestimates achievable flux.
- **Flexibilization and its circularity.** GECKO's standard workflow identifies the enzymes whose $k_{\mathrm{cat}}$ most limit predicted growth and raises them until predicted growth matches measurement. This fixes the prediction and destroys its independence: the model now reproduces growth rate by construction, and growth rate can no longer be used as validation. Report which $k_{\mathrm{cat}}$ were flexibilized, by how much, and validate on a phenotype that was not used in flexibilization — gene essentiality, overflow threshold, or proteome composition.
- **Propagation.** The honest treatment is an ensemble: sample $k_{\mathrm{cat}}$ from the distribution implied by its source (measured with assay variance, predicted with the predictor's held-out error, median-filled with corpus spread), solve the LP per sample, and report the distribution of the quantity of interest. A prediction that survives this is worth something; a point prediction from a single $k_{\mathrm{cat}}$ vector is not.

Saturation is the second-order version of the same problem. The pool constraint's $\sigma$ lumps all enzymes' fractional saturation into one number, typically 0.5. Saturation actually varies by orders of magnitude across the network, is set by metabolite concentrations relative to $K_M$, and is in principle computable from the thermodynamic and kinetic layers of Ch. 248–249. Models that compute it per reaction (enzyme-cost minimization, and kinetic-hybrid formulations) are more defensible and need more parameters.

## Quantifying burden

For an engineered strain, the question is how much the construct costs and where the cost falls. Four components, separable experimentally.

**Expression burden** is the protein mass diverted, and it is the term the growth laws predict. Measured by expressing an inert protein (GFP, mCherry) at a titrated level and fitting the linear growth decline; the slope gives the allocation cost per unit mass fraction. Typical *E. coli* results place a single highly expressed heterologous protein at a few per cent of proteome and a correspondingly few per cent growth cost, with the relation remaining linear until the construct approaches 20–30% of proteome.

**Metabolic burden** is precursor and cofactor drain: amino acids, ATP for peptide-bond formation (4 ATP equivalents per residue), NAD(P)H for the pathway's own chemistry. Enzyme-constrained or ME-models compute this directly once the construct's reactions are added.

**Machinery sequestration.** Ribosomes bound to heterologous mRNA, tRNAs depleted by rare codons, chaperones occupied by a folding-challenged protein. This is not captured by mass accounting and shows up as a growth defect larger than the mass fraction predicts. Codon-usage mismatch is the most tractable component (Ch. 133).

**Toxicity** — membrane insertion stress, protein aggregation, a product that inhibits a native enzyme, a pathway intermediate that is reactive. This is specific, not generic, and no allocation model predicts it.

The diagnostic that separates them: burden that scales with expression level and is reproduced by an inert protein of the same size is allocation; burden that exceeds the inert-protein control at matched mass fraction is one of the latter three. That control is cheap and is omitted from most published strain characterizations.

```python
import numpy as np

def allocation_burden(phi_u, lam0=0.9, phi_R0=0.07, phi_Q=0.45):
    """Predicted growth rate under useless-protein fraction phi_u, from the
    two-sector growth law. Returns lambda (1/h)."""
    allocatable = 1.0 - phi_R0 - phi_Q
    return lam0 * np.clip(1.0 - phi_u / allocatable, 0.0, None)

phi = np.linspace(0, 0.3, 7)
print(np.round(allocation_burden(phi), 3))
# Deviation of a measured curve below this line is sequestration or toxicity,
# not allocation; above it is an artefact of the mass-fraction measurement.
```

## Allocation as a design variable

Once burden is quantified, expression level becomes an optimization variable rather than a thing to maximize. Three standing design patterns follow.

**Dynamic regulation.** Express the pathway only after biomass has accumulated, using a quorum-sensing, nutrient-responsive or inducible switch, so that allocation cost is paid in a phase where growth is no longer the objective. This converts a growth–production trade-off into a two-phase schedule and is the single most effective burden mitigation in practice; closing the loop from a burden sensor onto the construct's promoter is the related mechanism (Ch. 313), and the stability argument for both is Ch. 356.

**Growth coupling.** Design the network so that product formation is required for growth, making the allocation cost self-limiting; the strain-design algorithms of Part LVI search for knockout sets that enforce this.

**Burden-aware part selection.** Promoter and RBS strength libraries sweep allocation; selecting the member at the interior titre optimum rather than the strongest member is the standard outcome. Burden-responsive reporters — a growth-rate or ribosome-availability reporter in the same cell — turn this into a measurable readout during library screening.

The quantitative claim this chapter supports, and the limit of it: allocation models predict the *shape* of the growth–expression trade-off reliably, because that shape follows from the growth laws and needs no $k_{\mathrm{cat}}$. They predict the *position* of the optimum only as well as their $k_{\mathrm{cat}}$ values allow, which is to say within a factor of a few. Use them to decide whether to titrate and roughly where to look; use measurement to find the optimum.
