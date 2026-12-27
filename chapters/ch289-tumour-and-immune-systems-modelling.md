# Chapter 289 - Tumour and Immune Systems Modelling

- [Spheroid growth and nutrient gradients](#spheroid-growth-and-nutrient-gradients)
- [Immune infiltration](#immune-infiltration)
- [What a static image can identify](#what-a-static-image-can-identify)
- [Four errors that recur](#four-errors-that-recur)
- [Building models from images](#building-models-from-images)
- [What the data constrain](#what-the-data-constrain)

Tumour modelling is the largest application of the machinery in this part, and the one where the gap between a model that fits and a model that identifies a mechanism is widest. The reason is structural: the data are overwhelmingly static. A tissue section records where every cell was at one moment, and almost every mechanistic question — how T cells got there, whether hypoxia excluded them, which barrier limits a therapy — is a question about dynamics. This chapter treats the modelling and the inference problem together, because treating them separately is how the field's recurring errors happen.

## Spheroid growth and nutrient gradients

The minimal 3D tumour model is a proliferating cell population consuming oxygen and glucose supplied by diffusion from a boundary or from vessels, with cycle arrest below a nutrient threshold and necrosis below a lower one. That produces the familiar three-layer spheroid — proliferating rim, quiescent shell, necrotic core — without any explicit programme, and it is the standard sanity check for a center-based framework (Ch. 285).

Which nutrient limits depends on distance, and the arithmetic matters because models routinely couple to the wrong one. In a Krogh tissue cylinder with Michaelis-Menten consumption, oxygen falls to about 0.13 of its vascular value at a cord radius of 105 µm. Cord-averaged glucose over the same geometry remains at 0.93–0.98 of its vascular value across the interquartile range of supply ratios estimated from paired measurements in tumour xenografts, falling to 0.64–0.87 only if glucose diffusivity is set to the lower bound measured in packed tumour cells. T cells and tumour cells far from a vessel meet hypoxia long before they meet glucose deprivation.

```python
# Krogh tissue cylinder: steady-state radial oxygen profile with
# Michaelis-Menten consumption. Vessel of radius Rc at the axis supplies a
# tissue annulus out to Rt with no flux at the outer boundary. Solved as a
# two-point BVP, because the nonlinear sink has no closed form.
#
#   (1/r) d/dr ( r D dC/dr ) = Vmax * C / (Km + C)
#   C(Rc) = C_vessel,   dC/dr|_{Rt} = 0
import jax
import jax.numpy as jnp
import diffrax as dfx


def krogh_profile(Rc, Rt, D, Vmax, Km, C_vessel, n=400):
    """Shoot on the axial-end gradient until the no-flux condition holds at Rt.

    D in um^2/s, Vmax in uM/s, Km in uM, C_vessel in uM, radii in um.
    Returns (r, C) with C in uM.
    """
    def rhs(r, y, _):
        C, q = y                       # q = r * dC/dr  (flux-like variable)
        dC = q / jnp.maximum(r, 1e-9)
        dq = r * Vmax * C / (Km + C) / D
        return jnp.array([dC, dq])

    def shoot(q0):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(rhs), dfx.Tsit5(), t0=Rc, t1=Rt, dt0=(Rt - Rc) / n,
            y0=jnp.array([C_vessel, q0]),
            saveat=dfx.SaveAt(ts=jnp.linspace(Rc, Rt, n)),
            stepsize_controller=dfx.PIDController(rtol=1e-9, atol=1e-11),
            max_steps=10**6)
        return sol.ys, sol.ys[-1, 1]   # residual: r*dC/dr at Rt must be 0

    # secant iteration on the initial gradient; the profile is monotone in q0
    q_lo, q_hi = -Rc * C_vessel / (Rt - Rc), 0.0
    for _ in range(60):
        q_mid = 0.5 * (q_lo + q_hi)
        _, resid = shoot(q_mid)
        q_lo, q_hi = jax.lax.cond(
            resid > 0, lambda: (q_lo, q_mid), lambda: (q_mid, q_hi))
    ys, _ = shoot(0.5 * (q_lo + q_hi))
    return jnp.linspace(Rc, Rt, n), ys[:, 0]
```

Mechanics and metabolism interact, which is why data-enhanced spheroid models integrate both: compression from the surrounding matrix suppresses proliferation independently of nutrient, and the two together set the growth curve. Hypoxia is also not memoryless. Cells exposed to chronic hypoxia retain a phenotype after reoxygenation, which a phenotype-structured PDE framework represents by carrying a hypoxic-memory variable as a structuring coordinate rather than a state label, and that memory changes invasion under cyclic hypoxia in a way an instantaneous-oxygen model cannot produce.

## Immune infiltration

Adding immune agents turns the model into an ecology, and the question becomes which barrier limits therapy. Nikmaneshi and Munn's hybrid multiscale model of a vascularized tumour is the most complete published decomposition of those barriers. It couples agent-based cancer, endothelial and T cells to continuous fields for oxygen, glucose, CO₂, VEGF, collagen and fibronectin, MMPs, angiopoietins, suppressive factors and chemokines, with hemodynamics, interstitial flow, solid stress and dynamic angiogenesis, and it tracks intravascular T cells through circulating, rolling, firmly adhered, suppressed and extravasated states before they enter the interstitium.

The summary observable is a *hotness factor*: the average spatial density of activated free CAR-T cells around cancer cells across the tumour domain, with $\text{HF} \approx 1$ meaning every cancer cell has a T cell nearby. The findings, from varying six parameters by factors of 0.01, 0.1, 10 and 100 around a baseline tumour grown to about 200 mm³:

| Perturbation | Effect on HF peak | Delay in HF peak |
|---|---|---|
| Rolling adhesion ÷100 | −40% | 0.6 d |
| Firm adhesion ÷100 | −58% | 2.8 d |
| Suppressive factor ×10 | −33% | 3.3 d |
| Suppressive factor ×100 | −83% | 8.6 d |
| Cancer metabolism ×10 | −10% | — |
| Cancer metabolism ×100 | −86% | — |
| Collagen ÷10 to ÷100 | +50% to +200% peak, +49% to +179% sustained | — |
| Collagen ×100 | −13% | — |

Reading across: *reducing* the intravascular barriers helps much less than *increasing* them hurts, and the maximum HF achievable by optimizing adhesion and suppression alone is about 0.4, well short of 1. The binding constraints are extravascular — collagen density and metabolic competition. Tumour-derived chemotaxis is close to irrelevant in a well-vascularized tumour, because migration distances from vessels are short. Baseline collagen is already high enough that raising it further changes little, which is why collagen-degrading strategies appear as a large asymmetric lever.

The most interesting result is a paradox the model produces without being asked. Killing metabolically active tumour cells in dense regions near functional vessels creates space and relieves resource competition, letting highly proliferative cells expand faster and subsequently starve the T cells. Local tumour regrowth after an initial reduction follows directly, and it is a mechanism that only a model with explicit space and explicit metabolic coupling can exhibit.

A smaller agent-based study isolates the therapy-side parameters. Yu, Zhang and Munn simulate 25 T cells against a 520-cell spheroid on a 30 µm lattice at 10 min per step, calibrated to 1.36 µm/min T-cell speed in the tumour core against 15 µm/min in circulation, with IL-2 and CCL2 fields and 100 trials per condition. Raising the killing rate is the most effective single lever — the abstract and discussion report a 17% increase as sufficient to control and shrink the tumour, while the results text gives 10% for control — against 15% for proliferation to control without regression and 30% to shrink; raising motility alone controls but never regresses. The finding worth keeping is non-monotone: AUC has local minima at intermediate minimum speeds, where T cells penetrate the spheroid but cannot move outward fast enough to contain the expanding shell. Faster T cells are not monotonically better. The calibration here is thin — killing and proliferation rates were read off time-lapse footage — so the percentages should be read as the model's internal sensitivity ordering rather than as clinical thresholds.

## What a static image can identify

The inference problem is where this literature has been weakest, and Ju's analysis of four imaging mass cytometry cohorts — three breast carcinoma, one NF2-related vestibular schwannoma — is the clearest available statement of what these data do and do not support. The method matters: gradients estimated *within* images rather than pooled, models scored by held-out log-likelihood of cell positions in held-out patients, and every analysis choice tested on synthetic data with a known answer.

T-cell density declines with distance from endothelium-supported vessels at about 5 per mm within images, reproducibly across cohorts. That number is a population average and nothing more. Between-image standard deviation is roughly twice the mean, 69% of per-image estimates are positive but only 31% significantly declining and 6% significantly *increasing*, and a parametric bootstrap rejects a common rate ($p < 0.002$). Even the two contiguous halves of a single image differ by more than sampling error, correlating only weakly (Spearman 0.19 [0.06, 0.32] over 242 images).

In METABRIC (598 patients, 29 076 CD8⁺ T cells), held-out likelihood decomposes the best static model's 6 423-nat gain over uniform density into three terms:

| Term | Held-out gain (nats) | Share |
|---|---|---|
| Nest-versus-stroma membership | 6 198 | 96.5% |
| Shape within nests | 135 | 2.1% |
| Shape within stroma (vessel distance) | 91 [−21, 202] | 1.4% |

Whether a T cell is in stroma or in an epithelial nest carries almost all the positional information. Vessel distance within stroma adds a share whose confidence interval includes zero. CD8⁺ density inside nests is 6.1% [4.6, 8.0] of stromal density in the same image, and 92% of the T cells that are inside nests lie within 8 µm of the boundary — a fitted attenuation length of about 5 µm, comparable to a lymphocyte radius. They are at the boundary, not in the nest. Since vessels lie in stroma, any vessel-distance gradient partly reports where stroma is.

```python
# Held-out point-process model comparison with a compartment decomposition.
# Cell positions in an image are treated as draws from a density normalized
# over the tissue domain, so only the SHAPE of the density is fitted. The
# decomposition splits a log-likelihood difference between two models into the
# part explained by compartment membership and the part explained by the
# density's shape inside each compartment.
import numpy as np


def loglik_shape(density, cells_idx, domain_mask):
    """log P(positions | model), up to a constant, for one image.

    density: (H, W) non-negative, unnormalized. cells_idx: flat indices of
    cell pixels. domain_mask: (H, W) bool, the tissue over which to normalize.
    """
    d = np.where(domain_mask, density, 0.0)
    Z = d.sum()
    return np.log(d.ravel()[cells_idx] / Z).sum()


def decompose(ll_a, ll_b, density_a, density_b, cells_idx, compartments,
              domain_mask):
    """Split (ll_b - ll_a) into membership + per-compartment shape terms.

    compartments: (H, W) int labels, e.g. 0 = stroma, 1 = nest.
    Membership = the part attributable to the probability mass each model
    assigns to each compartment; shape = the part attributable to how that
    mass is distributed inside it.
    """
    out = {}
    labels = np.unique(compartments[domain_mask])
    mass = {}
    for m, dens in (("a", density_a), ("b", density_b)):
        d = np.where(domain_mask, dens, 0.0)
        Z = d.sum()
        mass[m] = {int(c): d[(compartments == c) & domain_mask].sum() / Z
                   for c in labels}

    cell_comp = compartments.ravel()[cells_idx]
    n_tot = len(cells_idx)
    membership = 0.0
    for c in labels:
        n_c = int((cell_comp == c).sum())
        membership += n_c * (np.log(mass["b"][int(c)]) -
                             np.log(mass["a"][int(c)]))
    out["membership"] = membership

    for c in labels:
        sel = cells_idx[cell_comp == c]
        sub = (compartments == c) & domain_mask
        # shape term: likelihood under each density renormalized within c
        sa = loglik_shape(density_a, sel, sub)
        sb = loglik_shape(density_b, sel, sub)
        out[f"shape_{int(c)}"] = sb - sa

    assert abs(sum(out.values()) - (ll_b - ll_a)) < 1e-6 * max(1, n_tot)
    return out
```

That decomposition is what turns a model comparison into a diagnosis. In the same study, a transport model (screened diffusion from every vessel boundary through tissue, so T cells reach a point along paths around obstacles) scored 202.9 nats below the static model, of which two-thirds — 137.8 nats [−185, −91] — lay in the *shape within nests*, because the transport model's nest attenuation is tied to its stromal parameters and never falls below 11 µm against the static model's 5 µm. Judged on total likelihood alone, the stromal kernel would have been blamed for a deficit that arose entirely at the nest boundary.

With the nest factor held common, the two stromal kernels are indistinguishable: transport scored 38.0 nats lower [−83, +7] over 29 076 cells, about 0.001 nats per cell, and in the median held-out image they place only 1.5% of the stromal probability mass differently (10th–90th percentile 1.0–2.1%). The fitted static decay length is 547 µm and the transport penetration length 376 µm, and both densities vary only weakly across an image once nests are modelled. **A single section cannot distinguish transport from a static dependence on distance**, because at steady state transport with region-specific motility and chemotaxis along a diffusing, decaying vessel-derived cue produces the same profile. A position likelihood compares kernels, not mechanisms.

## Four errors that recur

The same study documents four analysis choices that produce misleading results, each demonstrated on synthetic data with a known answer. They generalize to any analysis relating cell positions to vessels or to marker-defined states.

**Vessel masks without endothelium.** A median of 68% of published vessel objects per image contained no endothelial cell. Since such objects lie in stroma, where T cells are, including them changed the headline decay rate from 5.15 to 7.50 per mm — 46%.

**Composition covariates containing the counted cells.** Adjusting a T-cell gradient for the local epithelial share computed over *all* cells, T cells included, drove a true 2-per-mm synthetic gradient below zero, and did the same in the real data. A pixel-based mask covariate adjusted only partly. Rates computed within a single compartment are the safe form: within breast stroma the rate is 2.97 per mm [1.95, 3.98], against 2.99 [0.55, 5.43] in the Basel cohort, and 2.68 [1.68, 3.68] when nests are defined with a 5 µm margin around every epithelial cell.

**Zones inheriting the composition of the cells that define them.** The standard hypoxia test — tissue within 15 µm of CAIX⁺ seed cells, compared with tissue outside at matched vessel distance — fails twice over. Allowing CAIX⁺ T cells to seed zones puts every such T cell inside a zone by construction, inflating the rate ratio by an estimated 1.19, 1.18 and 1.08 across cohorts. Restricting seeds to non-immune, non-vascular CAIX⁺ cells removes that bias and introduces a worse one: those cells are predominantly tumour or Schwann cells, so the zones sit in tissue where T cells are sparse whatever the oxygen. On synthetic cohorts where CAIX had no effect on T cells but T cells were four times sparser in nests, that design returned rate ratios of 0.53 and 0.51 and indicated exclusion in every data set. Comparison zones built by permuting CAIX labels within strata of cell class × 10 µm vessel-distance bin returned 0.99 and 0.97 on the same synthetic data and flagged exclusion in 0 and 1 of 20.

Applied to the real cohorts, the permutation design erases the apparent effect entirely:

| Cohort | Observed RR | Adjusted RR [95% CI] |
|---|---|---|
| Basel (236 patients) | 0.75 | 1.05 [0.80, 1.39] |
| Schwannoma (13 patients) | 0.55 | 0.95 [0.54, 1.66] |
| Zurich (71 patients) | 0.78 | 1.00 [0.81, 1.23] |
| Pooled (random effects) | — | 1.01 [0.71, 1.43] |

No cohort shows T-cell exclusion from CAIX-marked regions beyond what tissue composition predicts. The random-effects interval still permits up to 29% exclusion; the fixed-effect interval (0.86–1.18) would exclude 14% or more. The negative result is bounded, not absolute, and it is about chronic hypoxia: CAIX persists after reoxygenation, agrees only partially with pimonidazole, and is expressed about 80–90 µm from vessels, so the test addresses static exclusion by chronically hypoxic tissue and says nothing about oxygen's effect on T-cell motility.

**Model comparison on total likelihood.** Already covered above, and the fix is to score on held-out patients, decompose by compartment, and report per-cell magnitudes.

Two further limits apply to any such analysis. All distances are measured in-plane: in one breast carcinoma imaged in three dimensions by imaging mass cytometry, in-plane T-cell-to-vessel distances were about twice the three-dimensional ones. And vessel masks carry no information about perfusion, so an oxygen field computed from them is a poor proxy for hypoxia even before the geometry problem.

## Building models from images

Spatial data can inform these models rather than only test them. PhysiSpatial is an automated workflow converting spatial-transcriptomics-derived annotations into simulation-ready PhysiCell configurations, with controlled geometric references so that architecture-driven effects can be separated from the effect of architecture *per se*; convolutional autoencoders have been used to inform agent-based models from imaging directly, compressing spatial pattern into a latent representation that the model is fitted against rather than fitting to hand-chosen summary statistics. Multiplex tissue imaging cohorts are temporally undersampled, which is the problem trajectory-landscape methods attack by inferring plausible paths through a model's state space consistent with scattered snapshots. MISSTE integrates intracellular decision-making, cell-cell interaction and spatial microenvironmental signal in one simulator.

All of these inherit the identifiability limit above. A model configured from a spatial-transcriptomics section reproduces that section by construction; what it predicts is the response to a perturbation, and that prediction is only as good as the mechanical and metabolic parameters it has, which the section does not contain. Uncertainty quantification for PhysiCell (UQ-PhysiCell) makes the resulting posterior width visible, and reporting it is the minimum standard for a clinically oriented tumour model.

## What the data constrain

*Nutrient fields* are the best-constrained part of any tumour model: diffusivities and consumption rates are measurable, the Krogh geometry is checkable, and oxygen's dominance over glucose at 100 µm follows from arithmetic rather than fitting.

*Barrier ordering* — collagen and metabolic competition over adhesion and suppression, suppression over firm adhesion over rolling — is a relative ranking from a model calibrated in three stages against *in vitro* killing curves at matched effector-to-target ratios, with six free parameters and the rest fixed. It is a strong result about that model's structure and a weak result about any particular tumour.

*T-cell infiltration mechanism* is not identified by static multiplexed imaging at all, and this is now demonstrated rather than suspected. What such images identify is where T cells reside, and the dominant determinant of that is tissue compartment. Settling how they arrived needs data that resolve time or entry sites: serial or intravital imaging, or markers of the venous vessels through which T cells actually enter. Methods that infer dynamics from a single snapshot rest on a quasi-steady-state assumption that these cohorts give no way to check.

*Hypoxic exclusion of T cells* currently has no evidence beyond what composition predicts, with an upper bound of 29%.

The heterogeneity is the open problem. Some images show steep declines from vessels, some none, some the reverse, and none of the measured variables explains the spread. Relating within- and between-image gradients to immune phenotype, tumour subtype and outcome, in a design specified before the data are examined, is the study that has not been done.
