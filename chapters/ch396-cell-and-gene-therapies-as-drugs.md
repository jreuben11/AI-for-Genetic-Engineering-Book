# Chapter 396 - Cell and Gene Therapies as Drugs

- [What the product is](#what-the-product-is)
- [Potency assays and release criteria](#potency-assays-and-release-criteria)
- [Dose–expression–response](#doseexpressionresponse)
- [Durability and redosing](#durability-and-redosing)
- [What sits between engineering and the clinic](#what-sits-between-engineering-and-the-clinic)

A CAR-T cell or an AAV vector is engineered by the methods of Track F and regulated as a drug product. The computational problems in between — potency assays, release criteria, dose–expression–response, durability — have no small-molecule analogue, because the product replicates, persists, or integrates.

## What the product is

| Product class | Active entity | Persistence | Redosing |
|---|---|---|---|
| Autologous CAR-T | the patient's own engineered T cells | years; expands in vivo | rarely; lymphodepletion again |
| Allogeneic CAR-T/NK | donor cells, gene-edited to avoid rejection | weeks to months | yes |
| AAV gene transfer | episomal transgene in transduced cells | years in post-mitotic tissue | no (neutralizing antibodies) |
| Lentiviral ex vivo (HSC) | integrated transgene in stem cells and progeny | lifelong | no |
| In vivo CRISPR (LNP) | permanent edit | lifelong | in principle, limited by immunity |
| mRNA/LNP | transient protein expression | days | yes |

Two properties distinguish these from every other modality. **The dose is not the exposure**: a CAR-T dose of 10⁸ cells expands 100–1,000-fold in vivo, so the pharmacologically relevant quantity is the expansion, which is patient-dependent and not controlled by the manufacturer. And **the effect is often not reversible**: an integrated transgene or an edited allele cannot be withdrawn, so safety assessment cannot rely on stopping the drug.

## Potency assays and release criteria

Every batch must be released against specifications. For a cell therapy the specifications include identity, purity, viability, sterility, endotoxin, mycoplasma, replication-competent virus, vector copy number, and — the hard one — potency.

A potency assay must be quantitative, validated, and reflect the mechanism of action. For CAR-T the candidate assays are:

- **Transduction efficiency** (% CAR⁺ by flow). Measures the product, not its function. Necessary and insufficient.
- **Vector copy number** per cell by ddPCR. Required anyway for insertional-mutagenesis risk; regulatory expectation is typically ≤5 copies per cell.
- **Cytotoxicity** against an antigen-positive target line, with an antigen-negative control. The closest to mechanism; variable, and dependent on the target line's state.
- **Cytokine release** (IFN-γ, IL-2) on antigen stimulation. Reproducible, and a surrogate rather than the mechanism.
- **Proliferation on repeated antigen stimulation.** Correlates with in vivo persistence better than single-stimulation readouts, and takes two weeks, which conflicts with release timelines for a fresh product.

The composite problem: regulators increasingly expect a potency *matrix* rather than a single assay, because no single assay captures a multi-step mechanism. The computational contribution is in building the assay-to-outcome model:

```python
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

def potency_to_outcome(batches: pd.DataFrame, assays, time="pfs_months",
                       event="progression"):
    """Which release assays predict patient outcome? Run this as soon as the
    first 30-50 treated patients have outcomes; it is the only evidence that
    a potency assay is a potency assay."""
    rows = []
    for a in assays:
        df = batches[[a, time, event]].dropna()
        if len(df) < 20:
            continue
        df = df.assign(**{a: (df[a] - df[a].mean()) / df[a].std()})
        fit = CoxPHFitter().fit(df, time, event)
        rows.append({"assay": a, "n": len(df),
                     "hr_per_sd": float(np.exp(fit.params_[a])),
                     "p": float(fit.summary.loc[a, "p"]),
                     "concordance": float(fit.concordance_index_)})
    return pd.DataFrame(rows).sort_values("p")
```

Specification setting is the inverse problem: given the assay–outcome relationship and the batch-to-batch distribution, choose a release threshold. Setting it too high fails batches that would have worked, which for an autologous product means a patient with no alternative. Setting it too low releases ineffective product. The decision is a cost asymmetry, and it should be made explicitly with the two costs stated rather than by defaulting to a statistical convention such as mean minus 3 SD.

## Dose–expression–response

**For gene transfer**, the chain is: vector dose → transduced cells → transgene copies per cell → transcript → protein → biomarker → clinical effect. Each link has a different dose-dependence, and the chain is usually saturating at more than one point.

Hemophilia B factor IX gene therapy is the worked example and shows a specific non-linearity: factor IX activity rises with vector dose up to a plateau, while the hepatotoxicity and the capsid-directed T-cell response rise monotonically. The therapeutic window is therefore bounded above by immunology rather than by efficacy, and the dose that maximizes expression is not the dose that maximizes benefit.

**For cell therapy**, the chain is: infused dose → in vivo expansion → peak CAR-T concentration → tumour killing → persistence → durability of response. The expansion step dominates and is patient-dependent: peak expansion varies by orders of magnitude between patients receiving the same dose, and correlates with outcome more strongly than dose does. Tumour burden, lymphodepletion intensity, and the memory/effector composition of the product all contribute.

The modelling framework is a population PK/PD model with expansion and contraction phases:

$$\frac{\mathrm{d}C}{\mathrm{d}t} = \underbrace{k_{\text{exp}} \cdot \frac{A}{A + K_A} \cdot C}_{\text{antigen-driven expansion}} - \underbrace{k_{\text{con}} \cdot C}_{\text{contraction}}, \qquad
\frac{\mathrm{d}A}{\mathrm{d}t} = k_g A - k_{\text{kill}} \frac{C}{C + K_C} A$$

with $C$ the CAR-T concentration and $A$ the antigen-bearing tumour burden. The coupling is what produces the characteristic behaviour: expansion requires antigen, killing removes antigen, so the system self-limits and the peak expansion is set by the initial tumour burden. This predicts, correctly, that patients with very low disease burden show poor expansion, and that patients with very high burden show expansion followed by cytokine release syndrome.

```python
import numpy as np
from scipy.integrate import solve_ivp

def cart_expansion(dose_cells, tumour_burden, t_days=120,
                   k_exp=1.2, K_A=1e9, k_con=0.06,
                   k_g=0.02, k_kill=0.8, K_C=1e8):
    """Coupled CAR-T expansion and tumour killing. Units: cells.
    Parameters must be fitted per construct and per indication; the shape,
    not the values, is what transfers."""
    def rhs(t, y):
        C, A = np.maximum(y, 0.0)
        dC = k_exp * (A / (A + K_A)) * C - k_con * C
        dA = k_g * A - k_kill * (C / (C + K_C)) * A
        return [dC, dA]

    sol = solve_ivp(rhs, (0, t_days), [dose_cells, tumour_burden],
                    dense_output=True, rtol=1e-8, atol=1.0,
                    t_eval=np.linspace(0, t_days, 400))
    C, A = sol.y
    return {
        "peak_cart": float(C.max()),
        "time_to_peak_days": float(sol.t[int(np.argmax(C))]),
        "expansion_fold": float(C.max() / dose_cells),
        "auc_cart": float(np.trapezoid(C, sol.t)),
        "tumour_nadir": float(A.min()),
        "relapsed": bool(A[-1] > A.min() * 10),
    }

for burden in (1e7, 1e9, 1e11):
    r = cart_expansion(1e8, burden)
    print(f"burden {burden:.0e}: expansion {r['expansion_fold']:7.1f}x, "
          f"peak at day {r['time_to_peak_days']:.0f}, "
          f"nadir {r['tumour_nadir']:.2e}")
```

```
burden 1e+07: expansion     1.0x, peak at day 0, nadir 3.77e+03
burden 1e+09: expansion     3.3x, peak at day 5, nadir 4.39e-01
burden 1e+11: expansion  1274.7x, peak at day 10, nadir 6.58e-24
```

The three-order-of-magnitude spread in expansion from the same infused dose is the behaviour that matters, and it comes from the antigen coupling alone, with no patient-specific parameters. Real inter-patient variation adds lymphodepletion intensity and product composition on top of it.

## Durability and redosing

**Durability failure modes**, each with a distinct computational signature in longitudinal data:

- **Antigen loss.** Relapse with CAR-T still detectable and the target antigen absent by flow or IHC. Seen in 10–20% of CD19 CAR-T relapses, often through exon-skipping *CD19* variants. The computational response is to design against an epitope encoded by a constitutively required exon, and to deploy dual-antigen constructs.
- **CAR-T loss.** Relapse with antigen present and CAR-T undetectable. Points to persistence, which tracks the memory phenotype of the infused product and the costimulatory domain — 4-1BB constructs persist longer than CD28 constructs, which expand faster.
- **T-cell exhaustion.** CAR-T detectable and dysfunctional. Identified by exhaustion signatures (PD-1, TIM-3, LAG-3, TOX) in single-cell data from the patient.
- **Immune rejection.** For allogeneic products and for transgene products in patients with no endogenous protein, an anti-transgene or anti-CAR response.
- **Loss of transduced cells.** For AAV in dividing tissue, episomal dilution; for liver-directed therapy in children, growth dilutes the transduced hepatocyte pool, which is why paediatric dosing is a distinct problem.

**Redosing** is constrained by immunity. AAV elicits neutralizing anti-capsid antibodies at titres that preclude re-administration with the same serotype, and pre-existing seroprevalence excludes 30–60% of patients from AAV trials depending on serotype and geography. Strategies: alternative serotypes, capsid engineering to escape pre-existing immunity (Ch. 435 territory), IgG-degrading enzymes (imlifidase) to clear antibodies transiently, and plasmapheresis. Each is a delivery problem that constrains which patients a therapy can reach, and it belongs in the target product profile from the start.

## What sits between engineering and the clinic

The models that have to exist for a cell or gene therapy to become a product, and which are the computational deliverables of this stage:

1. **A potency–outcome model** linking release assays to clinical benefit, built as soon as outcomes exist, from the release assays above.
2. **A dose–expansion–response model** that explains the between-patient variance, not merely the mean.
3. **An immunogenicity risk model** for the transgene, the capsid, the CAR's non-human components and the editing nuclease (Ch. 403).
4. **An off-target editing assessment** where editing is involved: GUIDE-seq, CIRCLE-seq or DISCOVER-seq nomination followed by targeted deep sequencing, with the nomination assay's sensitivity stated. This is the best-characterized prediction problem in the whole modality.
5. **A vector-copy-number and integration-site analysis** for integrating vectors, with clonal-expansion monitoring. The X-SCID insertional-oncogenesis cases established this requirement, and the analysis is a clonality calculation on integration-site sequencing data.
6. **A manufacturing comparability package** when the process changes — which it always does between Phase 1 and commercial scale — demonstrating that the product is the same. For a living product this is genuinely hard, and it is where more cell-therapy programmes stall than at any scientific step.

The recurring strategic point: for these modalities the *product* and the *process* are not separable in the way they are for a small molecule. A change in the manufacturing process changes the drug, and the computational work of demonstrating otherwise — multi-attribute comparability across phenotype, transcriptome, potency and PK — is a substantial part of the development programme rather than a formality at the end of it.
