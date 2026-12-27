# Chapter 491 - Industrial Biotechnology

- [The cost equation](#the-cost-equation)
- [TEA as the objective function](#tea-as-the-objective-function)
- [Process optimization and transfer across scale](#process-optimization-and-transfer-across-scale)
- [Products and their ceilings](#products-and-their-ceilings)
- [Cultivated meat as a worked TEA](#cultivated-meat-as-a-worked-tea)
- [Where these models mislead](#where-these-models-mislead)

A therapeutic programme (Ch. 485) is valued on efficacy; an industrial programme is valued on cost per kilogram against an incumbent petrochemical or agricultural route. The incumbent is usually cheap, and the margin for a biological route is set by three fermentation numbers — titer, rate and yield — plus scale. Those numbers are the design objective, not a downstream consequence of it.

## The cost equation

**Yield** ($Y_{P/S}$, g product per g substrate) sets feedstock cost, which dominates variable cost for commodity products. It is bounded above by the stoichiometric maximum derivable from the metabolic network (Ch. 264); a design at 60% of theoretical yield pays 1.67× the feedstock bill of a design at theoretical yield, and no process engineering recovers it.

**Titer** (g/L at harvest) sets downstream processing cost, because separation cost scales roughly with the volume of water the product must be pulled out of. For a product recovered by distillation or extraction, low titer is paid twice: in energy and in equipment size.

**Rate** (g/L/h, usually the volumetric productivity averaged over the batch including turnaround) sets how much annual output a given installed reactor volume delivers, and therefore the capital charge per kilogram.

**Scale** enters through the 0.6–0.7 power law on equipment cost and through the physical ceilings that appear only at scale: oxygen transfer, heat removal, mixing time, and CO₂ stripping. A design validated in a 1 L bench reactor at high specific productivity can fail at 200 m³ because $k_La$ cannot keep up.

Baral et al. (*Trends Biotechnol.* 2026, DOI 10.1016/j.tibtech.2026.03.023) map cost and life-cycle emissions against titer, rate and yield for C13–C15 methyl ketones, bisabolene and ethanol from lignocellulosic hydrolysate, and find both surfaces non-linear with distinct thresholds: an economically viable, low-emission biofuel requires near-theoretical yield together with titer above 130 g/L and rate above 2 g/L/h. Thresholds of this kind are the useful output of a techno-economic analysis (TEA), because they convert an open-ended optimization into a pass/fail target a strain-design campaign (Ch. 446) can be scored against.

## TEA as the objective function

Conventional practice runs TEA after strain and process development, to report a cost. Coupling it to design means running it inside the loop: the model proposes a design, the TEA converts predicted TRY into a minimum selling price, and the optimizer searches the design space against that price. The coupling matters because the three numbers trade off against each other biologically — a knockout that raises yield lowers growth rate, which lowers volumetric productivity — and because the trade-off curve, not any single number, determines cost.

```python
import numpy as np

def minimum_selling_price(titer_g_L, rate_g_L_h, yield_g_g, *,
                          plant_kta=50.0, substrate_usd_kg=0.30,
                          sep_usd_per_kg_water=0.004, downtime_frac=0.15,
                          reactor_usd_per_m3=75_000.0, lang_factor=4.0,
                          capital_charge_rate=0.147, opex_frac_of_tci=0.04,
                          other_variable_usd_kg=0.25):
    """Minimum selling price in USD/kg from fermentation performance.

    capital_charge_rate 0.147 is the annualization used in NREL-style
    biorefinery TEA (10% IRR, 30-year life, no salvage); substitute the
    discount rate actually faced. reactor_usd_per_m3 and lang_factor set
    installed cost; both are the main sensitivity.
    """
    annual_kg = plant_kta * 1e6
    hours = 8760.0 * (1.0 - downtime_frac)

    # Reactor volume needed to deliver annual output at this productivity.
    volume_m3 = annual_kg / (rate_g_L_h * 1e-3 * 1e3 * hours)  # g/L/h -> kg/m3/h
    tci = volume_m3 * reactor_usd_per_m3 * lang_factor

    feedstock = substrate_usd_kg / yield_g_g
    # Water carried per kg product is (1/titer) m3 = (1000/titer) kg.
    separation = sep_usd_per_kg_water * (1e3 / titer_g_L) * 1e3
    capital = (tci * capital_charge_rate) / annual_kg
    fixed = (tci * opex_frac_of_tci) / annual_kg

    return {"usd_per_kg": feedstock + separation + capital + fixed + other_variable_usd_kg,
            "feedstock": feedstock, "separation": separation,
            "capital": capital, "fixed_opex": fixed,
            "reactor_volume_m3": volume_m3, "tci_musd": tci / 1e6}

def try_frontier(candidates, target_usd_kg):
    """Score predicted designs against a price target. `candidates` are
    (name, titer, rate, yield) tuples from a strain-design model."""
    out = []
    for name, t, r, y in candidates:
        m = minimum_selling_price(t, r, y)
        out.append((name, m["usd_per_kg"], m["usd_per_kg"] <= target_usd_kg,
                    max(m, key=lambda k: m[k] if k in
                        {"feedstock", "separation", "capital"} else -1)))
    return sorted(out, key=lambda row: row[1])
```

The dominant-term field in the output is the actionable part. If feedstock dominates, the campaign should buy yield; if separation dominates, titer; if capital dominates, rate. Design effort spent on the non-dominant term does not move the price.

Joint strain-and-reactor optimization formalizes the coupling. Formulating microbe and fermentation design as one problem rather than two sequential ones changes the optimum, because the best strain under bench conditions is not the best strain under the oxygen- and mixing-limited conditions of a production vessel (arXiv:2401.16188; arXiv:2507.10128). The practical obstacle is that the joint problem is a bilevel program with a genome-scale inner model, so it is solved by surrogate or by decomposition rather than directly.

## Process optimization and transfer across scale

Bioprocess development is data-poor at the scale that matters and data-rich at the scale that does not. Multi-fidelity Bayesian optimization exploits this directly: cheap small-scale runs inform a prior over the expensive large-scale response surface, and the acquisition function chooses both the condition and the scale to run next (arXiv:2508.10970, Imperial College London and DataHow). The gain comes from the correlation structure between fidelities, so the method degrades when a scale-dependent phenomenon breaks that correlation — which is precisely the case that scale-up is worried about.

Hybrid models — mechanistic ODEs for the mass balances with a neural network for the unknown kinetics — are the standard surrogate for the process control and soft sensing of Ch. 452. `Hybrax` provides a JAX implementation with the boilerplate removed (bioRxiv 10.64898/2026.11.05.764695). The mechanistic skeleton is what makes extrapolation to an unseen feed profile defensible; a pure black-box fit to batch data does not extrapolate.

Continuous and cascade configurations raise volumetric productivity but couple dilution rate, reactor volume and stage count in a way that resists manual design; `ContiDesigner` solves the system-level configuration problem for continuous fermentation cascades (bioRxiv 10.64898/2026.08.08.743657). Continuous operation also trades productivity against genetic stability, because a chemostat selects for non-producers over hundreds of generations, and the escape rate is the metric that decides campaign length.

## Products and their ceilings

**Commodity chemicals.** Ethanol, lactic acid, 1,3-propanediol and succinate are produced biologically at scale because their pathways are short, redox-balanced and growth-coupled. Longer isoprenoid and fatty-acid routes carry more ATP and NADPH demand per product carbon, which caps theoretical yield below what the price supports; those products therefore live at higher price points — fragrance, flavour, pharmaceutical intermediates — rather than as fuels. Growth-coupled designs (Ch. 446) are preferred industrially because coupling product formation to growth makes the production phenotype evolutionarily stable, and ML-guided search over growth-coupled designs is now tractable at genome scale (`ML4SD`, bioRxiv 10.64898/2026.09.11.750664).

**Proteins and enzymes.** Industrial enzymes are sold at $5–50/kg of protein, which permits secretion-based processes in *Bacillus*, *Aspergillus* and *Trichoderma* at titers of grams per litre. The computational contribution is thermostability and expression-level engineering (Ch. 450), where the relevant objective is activity retained after hours at process temperature and pH, not $\Delta\Delta G$ (Ch. 218).

**Materials.** Spider-silk-class structural proteins, PHA bioplastics and engineered-protein fibres are capital-intensive and competing against polymers priced near $2/kg. Their viable positions are the ones where the biological route delivers a property no polymer route does, not a cost advantage.

## Cultivated meat as a worked TEA

The cultivated-meat case is instructive because the cost analysis is unusually explicit and the conclusion is unusually negative. Humbird's analysis (*Biotechnol. Bioeng.* 2021, 118:3239–3250) builds conceptual 6.8–6.9 kTA facilities and prices wet cell mass at $37/kg for fed-batch (24 × 20 m³ production reactors; sensitivity suggests ~50 m³ as the optimum vessel) and $51/kg for perfusion (96 × 2 m³). Total capital investment is $328M fed-batch, giving a $48M/y capital charge, about $12/kg; perfusion costs $663M and $97M/y, about $23/kg. A single installed 20 m³ bioreactor system is about $1.5M, of which the bare vessel and agitator are $330k — the gap is the contamination-control and utility scope, and it is why microbial-fermentation capital intuitions understate animal-cell capital by a large factor.

The binding biological limits are cell density and media. Fed-batch density caps near 110 g/L on ammonia inhibition; perfusion with dual alternating tangential filters reaches about 195 g/L against a wet-mass viscosity limit near 258 g/L. On the cost side, macronutrients contribute about $19/kg in the fed-batch case against $0.24/kg for glucose and about $3/kg for growth factors, so the amino acid supply is the target. Substituting mixed amino acids from plant protein hydrolysate at about $2/kg brings the fed-batch figure to roughly $22/kg against an affordability threshold of about $25/kg — which is the whole result: the process clears only under the combination of the cheapest credible media and the best credible density, with no margin.

That framing sets the research agenda, and the subsequent work tracks it. Genome-scale metabolic models of agriculturally relevant species are being built specifically to rationalize media composition rather than screen it (`iSsus3744` for cultivated pork, bioRxiv 10.64898/2026.05.28.728221), multi-objective media design couples GEMs to Bayesian optimization over cost and growth jointly (bioRxiv 10.64898/2025.12.12.693982), and biological routes to media components are being engineered — a *Vibrio natriegens* lysate that replaces multiple defined media components (bioRxiv 10.64898/2026.04.09.717582), and recovery of lactate from spent media as a co-product (bioRxiv 10.1101/2025.04.30.651479). Each attacks the macronutrient term the TEA identified.

## Where these models mislead

TEA outputs are frequently reported as point estimates of a minimum selling price when the input uncertainty spans a factor of two. Three failure modes recur. Nth-plant assumptions — no learning curve, no first-of-a-kind contingency, financing at mature-industry rates — understate the cost of the plant that would actually be built first. Yield reported as the best observed flask value rather than the sustained value across a fed-batch with its ramp and decline overstates productivity by the batch-turnaround fraction. And TRY values predicted by a strain-design model carry the model's own out-of-distribution error, which for kinetic parameters is large (Ch. 228) and is almost never propagated into the price. A TEA that reports a price without a sensitivity analysis over feedstock price, capital factor and achieved yield is reporting one sample from a wide distribution.
