# Chapter 335 - Cell-Free Expression

- [Two system classes](#two-system-classes)
- [Energy regeneration](#energy-regeneration)
- [Reaction formats](#reaction-formats)
- [What differs from a cell](#what-differs-from-a-cell)
- [Yields and cost](#yields-and-cost)
- [Mechanistic modelling](#mechanistic-modelling)

## Two system classes

**Lysate (extract) systems.** Cells are grown, harvested, lysed (bead beating, French press, sonication, or high-pressure homogenization), and the lysate clarified by centrifugation. What remains contains ribosomes, translation factors, tRNAs, aminoacyl-tRNA synthetases, RNA polymerase, chaperones, and most of central metabolism, along with nucleases, proteases, and whatever else the cell carried. Supplemented with an energy source, nucleotides, amino acids and a DNA template, it transcribes and translates.

*E. coli* extract is the standard; wheat germ, rabbit reticulocyte, insect, CHO, HeLa and *Vibrio natriegens* extracts are used where eukaryotic processing, specific post-translational modifications, or faster preparation is required.

**PURE (Protein synthesis Using Recombinant Elements).** Every component is purified and added at a known concentration: T7 RNA polymerase, ribosomes, the ~30 translation factors, 20 aminoacyl-tRNA synthetases, methionyl-tRNA formyltransferase, and the energy-regeneration enzymes. Nothing else is present.

| Property | Lysate | PURE |
|---|---|---|
| Protein yield | high (mg/mL achievable with optimized extracts) | lower, typically by an order of magnitude |
| Composition known | no | yes, by construction |
| Nucleases and proteases | present; template and product degrade | absent |
| Background metabolism | present (can be an asset or a confound) | absent |
| Cost per reaction | low | high |
| Suitability for quantitative modelling | poor (unknown concentrations) | good |
| Suitability for synthetic cells | limited (undefined, and includes degradative activity) | the standard choice (Ch. 338) |

The choice is not primarily about yield. PURE is chosen when the experiment requires knowing what is in the tube — for parameter identification, for building a synthetic cell with a defined component list, or for excluding a competing activity. Lysate is chosen when the goal is protein or a prototype, and the recent "all-*E. coli*" TXTL formulations aim specifically at reducing lysate's dependence on heterologous polymerase and on proprietary supplements by using the host's own σ70 machinery, so that circuits prototyped in the extract use the same parts as circuits in the cell.

## Energy regeneration

Translation consumes 4 ATP equivalents per peptide bond plus 2 GTP, so a reaction producing 1 mg/mL of a 30 kDa protein needs on the order of millimolar ATP turnover — far more than can be supplied as a bolus. Energy systems:

| System | Substrate | Byproduct | Notes |
|---|---|---|---|
| Phosphoenolpyruvate (PEP) + pyruvate kinase | PEP | pyruvate, Pᵢ | fast; inorganic phosphate accumulates and inhibits |
| Creatine phosphate + creatine kinase | CrP | creatine, Pᵢ | standard in PURE; same phosphate problem |
| 3-phosphoglycerate (3-PGA) | 3-PGA | via glycolysis | uses lysate's glycolytic enzymes; longer-lived |
| Maltose / maltodextrin | maltodextrin | — | phosphate-neutral: phosphorolysis releases glucose-1-P, recycling Pᵢ |
| Glucose + oxidative phosphorylation | glucose | — | requires inverted membrane vesicles in the extract |

Inorganic phosphate accumulation is the characteristic failure of the standard systems: it chelates Mg²⁺, and Mg²⁺ concentration is the single most sensitive parameter in cell-free expression. This is why maltodextrin-based energy systems extend reaction lifetime substantially — they recycle phosphate rather than releasing it.

## Reaction formats

**Batch.** Everything in one tube. Simple; expression ceases after 1–3 hours in standard formulations as energy is exhausted and byproducts accumulate.

**Semi-continuous (CECF, continuous-exchange).** The reaction sits in a chamber separated by a dialysis membrane from a large feeding solution. Small molecules exchange; macromolecules do not. Substrates are replenished and inhibitory small-molecule byproducts diluted, extending expression to 10–24 hours and raising total yield severalfold at the cost of reagent volume.

**Microfluidic chemostat.** Continuous flow through a reactor with retention of macromolecules, giving steady-state operation for days. This is the format in which cell-free circuits can be run at a genuine steady state rather than during a transient, which matters for anything whose specification is a steady state or a sustained oscillation.

**Droplet and vesicle encapsulation.** Water-in-oil droplets or lipid vesicles, each a femtolitre-to-picolitre reactor. The route to synthetic cells (Ch. 338) and to high-throughput screening.

```python
import numpy as np
from scipy.integrate import solve_ivp

def txtl_batch(t_end=14400.0, dna_nM=5.0, ribo_uM=2.0, atp_mM=1.5,
               k_tx=0.03, k_tl=0.05, k_deg_mrna=1/600, k_mat=1/300,
               atp_per_aa=4.0, protein_len=240, pi_inhibit_mM=25.0):
    """Batch TXTL with energy depletion and phosphate inhibition.

    State: mRNA (nM), nascent protein (uM), mature protein (uM),
    ATP (mM), inorganic phosphate (mM).
    """
    def rhs(t, y):
        m, p_nascent, p_mature, atp, pi = y
        energy = max(atp, 0.0) / (0.1 + max(atp, 0.0))
        mg_available = 1.0 / (1.0 + pi / pi_inhibit_mM)
        tx = k_tx * dna_nM * energy * mg_available
        tl = k_tl * (m * 1e-3) * (ribo_uM / (ribo_uM + 1.0)) * energy * mg_available
        dm = tx - k_deg_mrna * m
        dnas = tl - k_mat * p_nascent
        dmat = k_mat * p_nascent
        datp = -(atp_per_aa * protein_len * tl) * 1e-3
        dpi = -datp
        return [dm, dnas, dmat, datp, dpi]

    sol = solve_ivp(rhs, (0, t_end), [0.0, 0.0, 0.0, atp_mM, 0.0],
                    method="LSODA", dense_output=True,
                    rtol=1e-8, atol=1e-12)
    ts = np.linspace(0, t_end, 400)
    ys = sol.sol(ts)
    prod = ys[2]
    rate = np.gradient(prod, ts)
    t_half_rate = ts[np.argmax(rate < 0.5 * rate.max())] if rate.max() > 0 else None
    return dict(final_uM=float(prod[-1]),
                time_to_half_rate_s=float(t_half_rate) if t_half_rate else None,
                atp_final_mM=float(ys[3, -1]), pi_final_mM=float(ys[4, -1]))

def cecf(t_end=86400.0, exchange_rate=1/3600, feed_atp_mM=1.5, **kw):
    """Continuous-exchange format: small molecules equilibrate with a feed."""
    base = dict(k_tx=0.03, k_tl=0.05, k_deg_mrna=1/600, k_mat=1/300,
                atp_per_aa=4.0, protein_len=240, pi_inhibit_mM=25.0,
                dna_nM=5.0, ribo_uM=2.0)
    base.update(kw)

    def rhs(t, y):
        m, p_nascent, p_mature, atp, pi = y
        energy = max(atp, 0.0) / (0.1 + max(atp, 0.0))
        mg_available = 1.0 / (1.0 + pi / base["pi_inhibit_mM"])
        tx = base["k_tx"] * base["dna_nM"] * energy * mg_available
        tl = (base["k_tl"] * (m * 1e-3)
              * (base["ribo_uM"] / (base["ribo_uM"] + 1.0)) * energy * mg_available)
        dm = tx - base["k_deg_mrna"] * m
        dnas = tl - base["k_mat"] * p_nascent
        dmat = base["k_mat"] * p_nascent
        consumption = (base["atp_per_aa"] * base["protein_len"] * tl) * 1e-3
        datp = -consumption + exchange_rate * (feed_atp_mM - atp)
        dpi = consumption - exchange_rate * pi          # Pi diffuses out
        return [dm, dnas, dmat, datp, dpi]

    sol = solve_ivp(rhs, (0, t_end), [0.0, 0.0, 0.0, feed_atp_mM, 0.0],
                    method="LSODA", rtol=1e-8, atol=1e-12)
    return dict(final_uM=float(sol.y[2, -1]), atp_final_mM=float(sol.y[3, -1]),
                pi_final_mM=float(sol.y[4, -1]))

print("batch:", txtl_batch())
print("CECF :", cecf())
```

The structural result the two functions expose: batch expression stops with ATP still partly available, because phosphate inhibition has already reduced the effective Mg²⁺. That is why removing phosphate — by dialysis in CECF, or by a phosphate-recycling energy source — extends the reaction further than adding more ATP does.

## What differs from a cell

A circuit prototyped in TXTL and transferred to a cell changes behaviour for reasons that are enumerable:

| Difference | Cell-free | Cell | Consequence |
|---|---|---|---|
| Dilution by growth | none | sets every species' effective decay | cell-free has no automatic reset; degradation tags matter more |
| DNA copy number | set by the experimenter, 1–20 nM | set by the plasmid origin and growth rate | absolute expression levels do not transfer |
| Transcription machinery | often T7 polymerase | host σ factors | promoter strengths do not transfer unless the extract uses host machinery |
| Degradation | lysate proteases/nucleases, variable | regulated, tagged | half-lives differ by an order of magnitude |
| Crowding | lower than cytoplasm | ~300 mg/mL macromolecule | binding constants and folding differ |
| Resource competition | present (finite ribosomes) but no growth feedback | present with growth feedback | the Ch. 313 coupling is partly absent |
| Compartment | well-mixed bulk | membrane-bounded, with gradients | spatial effects absent unless encapsulated |

The absence of growth feedback is the most consequential for circuit prototyping: a cell-free reaction cannot exhibit the qualitative failures growth coupling produces, so a circuit that works in TXTL may still fail in a cell for a reason TXTL cannot show. The transfer is therefore informative in one direction — a circuit that fails in TXTL will fail in a cell — and only suggestive in the other (Ch. 336).

## Yields and cost

Reported yields span a wide range depending on extract preparation, energy system and format, and are not comparable across publications without the format and template being stated. The figures that are reproducible within a laboratory and that matter for planning: optimized *E. coli* lysate in CECF reaches milligram-per-millilitre protein; batch lysate is lower by several-fold; PURE is lower again by roughly an order of magnitude. Costs track the inverse, with PURE's purified components dominating. Lyophilization of either system for ambient-temperature storage and field use is established and costs some activity on rehydration (Ch. 337).

Reaction cost is what determines which experiments are possible. At a few dollars per reaction, a 384-well screen of circuit variants is routine, and this is the principal reason cell-free prototyping is used at all: the design-build-test cycle is hours rather than days, and the per-test cost is low enough to screen rather than to select (Ch. 336).

## Mechanistic modelling

Cell-free systems are the only context in which a quantitative model of gene expression can be identified against data with known component concentrations, which is why they carry a disproportionate share of the field's parameter estimates. Recent work using tailored coarse-grained models to uncover mechanisms of cell-free protein synthesis (bioRxiv 10.64898/2026.11.24.768839) targets exactly the parameters that bulk kinetic models lump — ribosome occupancy, elongation, and the effect of crowding — and this is the route by which cell-free data become parameters a cellular model can use.
