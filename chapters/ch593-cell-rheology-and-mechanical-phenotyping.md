# Chapter 593 - Cell Rheology and Mechanical Phenotyping

- [Power-law rheology](#power-law-rheology)
  - [Soft glassy rheology](#soft-glassy-rheology)
  - [Which part of the cell the exponent describes](#which-part-of-the-cell-the-exponent-describes)
- [Measuring single cells](#measuring-single-cells)
  - [Indentation by atomic force microscopy](#indentation-by-atomic-force-microscopy)
  - [Micropipette aspiration](#micropipette-aspiration)
  - [Bead, light and scattering methods](#bead-light-and-scattering-methods)
- [Disagreement between methods](#disagreement-between-methods)
- [Deformability cytometry](#deformability-cytometry)
- [Stiffness as a phenotype in genetic screens](#stiffness-as-a-phenotype-in-genetic-screens)
  - [Analysis that separates mechanics from its confounders](#analysis-that-separates-mechanics-from-its-confounders)
- [What a mechanical phenotype supports](#what-a-mechanical-phenotype-supports)

A cell has no single stiffness. It has a frequency-dependent, strain-dependent and location-dependent response, and every instrument samples a different part of it. Mechanical phenotyping is useful for genetics because that response integrates cytoskeleton, nucleus, membrane, volume and cell cycle into a readout obtainable without a label. It is easy to misread for the same reason: the readout also changes with instrument, substrate, cell size and loading rate.

## Power-law rheology

Under a small oscillatory strain the complex modulus $G^*(\omega)=G'(\omega)+iG''(\omega)$ separates stored from dissipated energy. A material with one relaxation time shows a peak in $G''$ at the inverse of that time. Cells do not. Over several decades of frequency both moduli rise as a weak power of frequency, and creep and stress relaxation follow the matching power laws in time:

$$E(t)=E_0\left(\frac{t}{t_0}\right)^{-\beta},\qquad G^*(\omega)=\frac{E_0}{2(1+\nu)}\,\Gamma(1-\beta)\,(i\omega t_0)^{\beta}.$$

The exponent $\beta$ is called fluidity: 0 is an elastic solid, 1 a Newtonian liquid. The loss tangent $G''/G'=\tan(\pi\beta/2)$ is independent of frequency, so one well-measured frequency gives $\beta$ if the power law is assumed. The modulus $E_0$ has meaning only together with its reference time $t_0$. Two laboratories reporting "the" modulus at 1 s and at 1 ms differ by a factor $1000^{\beta}$, which is 4 at $\beta=0.2$, before any biological difference.

A comparison of uniaxial stretching, optical tweezers and magnetic twisting found the average exponent in the narrow range 0.15 to 0.25 while prefactors ranged widely with cell type, probe and ligand (Balland et al., *Phys. Rev. E* 2006, arXiv:physics/0603211). Across cells within one population the modulus is approximately log-normal, fluidity approximately normal, and the two are inversely related (Gerum et al., 2022, bioRxiv 2022.01.11.475843). Averages of modulus should therefore be taken in logarithm, and a perturbation that moves a cell along the common modulus-fluidity line is a weaker finding than one that moves it off.

### Soft glassy rheology

The soft glassy rheology model explains a weak power law from structural disorder. Mesoscopic elements sit in energy wells with an exponential distribution of depths, are strained elastically, and hop out at a rate set by an effective noise temperature $x$ that is not the thermodynamic temperature. For $1<x<2$ it gives $G'\sim G''\sim\omega^{x-1}$, with a glass transition at $x=1$ (Sollich et al., *Phys. Rev. Lett.* 1997, arXiv:cond-mat/9611228). Magnetic twisting data across cell types and drugs collapsed onto this form, which led to the proposal that cytoskeletal proteins act mainly by tuning $x$ (Fabry et al., *Phys. Rev. Lett.* 2001).

The fit is good and its mechanistic content is thin. Any system with a broad distribution of relaxation times produces a weak power law, including hierarchical filament networks and poroelastic redistribution over a range of scales. An exponent does not identify which. The model also has no motors: it represents ATP-driven remodelling as noise, whereas active stress enters explicitly in active-gel descriptions (Ch. 592).

### Which part of the cell the exponent describes

The weak exponent belongs largely to the actin cortex, because beads bound to integrins, indenters and plates load the surface. Inside the cell, laser-tweezer microrheology with polymer-passivated probes at sub-milliwatt power gave $G\propto(i\omega)^{0.5}$ from 0.1 Hz to 100 kHz in HeLa, MDCK and embryonic stem cells, little changed by disrupting actin, microtubules or vimentin; only ATP depletion added a low-frequency elastic plateau. The authors attribute earlier scatter to phototoxic hardening at higher laser power and to probes that adhered to the cytoskeleton (Ebata et al., 2025, arXiv:2504.18922). Cortex and crowded cytoplasm are therefore different materials, and a perturbation can alter one without the other.

## Measuring single cells

### Indentation by atomic force microscopy

A cantilever of known spring constant presses a tip of known shape into an adherent cell. For a sphere of radius $R$ on an incompressible elastic half-space, the Hertz model gives

$$F=\frac{16}{9}\,E\sqrt{R}\,\delta^{3/2}.$$

Four assumptions fail routinely. Indentation $\delta$ must be small compared with $R$ and with cell height, or the glass underneath is measured; finite-thickness corrections exist and should be applied over thin lamellae. The contact point, where $\delta=0$, is not observed and must be fitted, and an error in it biases $E$ strongly at shallow depth. The cell is layered, so $E$ falls or rises with depth according to whether cortex or nucleus dominates. The response is viscoelastic, so $E$ depends on approach speed.

The last of these is usable. While contact area grows, the Lee-Radok solution replaces $E\delta^{3/2}$ by a hereditary integral. With a power-law $E(t)$ and constant approach speed $v$ the integral closes:

$$F(t)=\frac{16}{9}\sqrt R\,E_0t_0^{\beta}\,v^{3/2}\,\tfrac32\,B\!\left(\tfrac32,1-\beta\right)t^{3/2-\beta},$$

where $B$ is the beta function. The force curve is itself a power law with exponent $3/2-\beta$, so an ordinary approach curve carries both modulus and fluidity. A recent preprint exploits this class of information on standard curves without a hold segment and reports agreement with hold-based fluidity at a Spearman correlation above 0.9 (bioRxiv 2026.11.30.770348; the figure is from the abstract and was not checked against the full text).

```python
import numpy as np
from scipy.optimize import least_squares
from scipy.special import beta as beta_fn

T0 = 1.0  # reference time in seconds; E0 is meaningless without it


def approach_force(t, e0, b, speed, radius):
    """Force (N) for a sphere pressed at constant speed into a power-law solid.

    Valid only while contact area grows, i.e. on approach and not on retraction.
    """
    t = np.clip(t, 0.0, None)
    coeff = 16 / 9 * np.sqrt(radius) * e0 * T0**b * speed**1.5
    return coeff * 1.5 * beta_fn(1.5, 1.0 - b) * t ** (1.5 - b)


def fit_approach(t, force, speed, radius, fixed_contact=None):
    """Fit log-modulus, fluidity, contact time and baseline to one force curve."""
    scale = np.ptp(force)

    def unpack(p):
        contact = fixed_contact if fixed_contact is not None else p[3]
        return np.exp(p[0]), p[1], p[2] * scale, contact

    def residual(p):
        e0, b, base, contact = unpack(p)
        return (base + approach_force(t - contact, e0, b, speed, radius) - force) / scale

    start = [np.log(500.0), 0.2, 0.0]
    lower, upper = [np.log(1.0), 0.0, -1.0], [np.log(1e6), 0.9, 1.0]
    if fixed_contact is None:
        start.append(t[np.argmax(force > force[: len(t) // 10].mean() + 0.05 * scale)])
        lower.append(t[0])
        upper.append(t[-1])
    fit = least_squares(residual, start, bounds=(lower, upper), x_scale=[1, 0.1, 0.01, 0.05][: len(start)])
    e0, b, _, contact = unpack(fit.x)
    return {"E0_Pa": e0, "beta": b, "contact_s": contact, "rmse": float(np.std(fit.fun) * scale)}


rng = np.random.default_rng(0)
speed, radius = 5e-6, 2.5e-6                      # 5 um/s approach, 5 um diameter bead
t = np.linspace(0.0, 0.3, 3000)
true = dict(e0=600.0, b=0.2)
clean = approach_force(t - 0.1, true["e0"], true["b"], speed, radius)
force = clean + rng.normal(0, 10e-12, t.size)     # 10 pN thermal and detector noise

free = fit_approach(t, force, speed, radius)
late = fit_approach(t, force, speed, radius, fixed_contact=0.12)   # contact placed 100 nm too deep
early = fit_approach(t, force, speed, radius, fixed_contact=0.08)  # and 100 nm too shallow
for name, r in [("fitted", free), ("late", late), ("early", early)]:
    print(f"{name:7s} E0={r['E0_Pa']:7.0f} Pa  beta={r['beta']:.2f}  rmse={r['rmse']*1e12:.0f} pN")
```

```text
fitted  E0=    603 Pa  beta=0.20  rmse=10 pN
late    E0=    310 Pa  beta=0.42  rmse=42 pN
early   E0=    970 Pa  beta=0.00  rmse=31 pN
```

A contact point misplaced by 100 nm in an indentation of 1 µm is enough to change the fluidity qualitatively, and the modulus with it. The joint fit recovers the simulated values here because the model is exact. On real cells the residual against depth is the diagnostic: a systematic trend means that layering, thickness or tip geometry is being absorbed into $\beta$.

### Micropipette aspiration

Suction $\Delta P$ draws a projection of length $L_p$ into a pipette of radius $R_p$. Two models cover two regimes. A cell that behaves as a liquid drop with cortical tension $T_c$ obeys the Laplace law at the point where the projection is a hemisphere,

$$\Delta P=2T_c\left(\frac1{R_p}-\frac1{R_c}\right),$$

and an adherent or solid-like cell treated as an incompressible half-space obeys

$$\Delta P=\frac{2\pi}{3\,\phi_p}\,E\,\frac{L_p}{R_p},\qquad \phi_p\approx2.1.$$

Finite cell size, contact nonlinearity and adhesion to the glass bias the second formula, and a difference in cell size can be read wrongly as a difference in rigidity (González-Bermúdez et al., *Biophys. J.* 2019). Aspiration remains the direct route to cortical tension, a quantity that indentation returns only by inference.

### Bead, light and scattering methods

**Magnetic twisting cytometry** applies a torque to ligand-coated ferromagnetic beads and reports bead rotation or displacement. The conversion to modulus needs the embedding depth of the bead, and the ligand selects the structure being loaded: integrin-bound beads pull on stress fibres and others do not.

**Particle-tracking microrheology** converts the mean squared displacement of an embedded particle into $G^*$ through the generalized Stokes-Einstein relation. This assumes thermal equilibrium. Motor activity adds motion, which the method reads as softness, so passive microrheology in a living cell gives an apparent modulus unless an active measurement or ATP depletion bounds the non-thermal part.

**Optical stretching** traps a suspended cell between two divergent laser beams and stretches it through momentum transfer at its surface. It is contact-free and measures cells in their rounded state. Stress depends on refractive index, and absorbed laser power heats the cell.

**Brillouin microscopy** maps the frequency shift of light scattered by spontaneous acoustic waves. The shift gives the longitudinal modulus $M'=\rho\,(\lambda\nu_B/2n)^2$ at gigahertz frequency, for normal incidence and backscattering. $M'$ describes compression with no lateral strain. In a hydrated material it is dominated by the compressibility of water and lies orders of magnitude above the Young's modulus, to which no general relation connects it. In hydrogels Wu et al. (*Nat. Methods* 2018) found that water content and not stiffness set the signal. Later work on covalently crosslinked gels finds a contribution from the network beyond hydration, while cautioning against treating the two moduli as equivalent (Wang et al., 2026, arXiv:2602.08150). A Brillouin map supports a statement about local compressibility and solid fraction. Relabelling it "stiffness" is unsupported.

## Disagreement between methods

A multi-laboratory comparison measured one cell line, MCF-7, by each technique (Wu et al., *Nat. Methods* 2018).

| Method | Cell state | Condition | Reported modulus |
|---|---|---|---|
| Monolayer rheology | adherent, confluent | 0.5 Hz, relative deformation 0.1 | $E=12\pm5.7$ kPa |
| AFM, sharp tip, over nucleus | adherent | 2 µm/s, about 1 µm deep | $E=5.5\pm0.8$ kPa |
| Magnetic twisting, RGD beads | adherent | assumes $\nu=0.3$ | $E'=1.62\pm0.11$ kPa |
| Parallel plates | single cell between plates | 1 Hz | $E'=950\pm150$ Pa |
| AFM, 0.75 µm tip | adherent | 2 µm/s | $E=0.58\pm0.23$ kPa |
| AFM, 5 µm bead | adherent | 10 µm/s, about 300 nm deep | $E=0.53\pm0.52$ kPa |
| Optical stretcher | suspended | 8 s stretch | $E=18\pm24$ Pa |
| Particle tracking, 100 nm beads | adherent, cytoplasm | 1 Hz | $G'=4.5\pm0.4$ Pa |

The abstract puts the spread at 1,000-fold for elastic and 100-fold for viscous moduli. The authors estimate instrument error at below 20% in general and assign the spread to stress level, deformation rate, probe geometry, location and adhesion state. Every entry is a correct measurement of a different quantity. Two consequences follow. A modulus must be reported with probe, rate, depth, substrate, temperature and contact model, or it cannot be reused. And a literature value cannot parameterize a simulation unless the simulated load resembles the measuring load in scale and rate (Ch. 596).

## Deformability cytometry

Microfluidic methods trade modulus for throughput. They fall into three classes: passage through a constriction, deformation by shear in a channel, and extension at a cross-slot. All three, applied to HL60 cells in one study, detected osmotic stiffening. Constriction and shear flow detected actin disassembly by latrunculin B in a dose-dependent way and with similar half-maximal doses, 11.9 and 14.9 ng/ml. Extensional flow detected none, with $p=0.89$. Strain rates were about 0.04, 0.2 and 20 kHz respectively, and the authors conclude that at the highest rate components other than actin dominate (Urbanska et al., *Nat. Methods* 2020). A negative result in a deformability assay is a statement about one timescale.

Real-time deformability cytometry images cells at up to thousands per second in a channel slightly wider than the cell, and reports projected area and deformation, defined as one minus circularity. Deformation at fixed modulus increases with cell size, because a larger cell feels a larger stress. Raw deformation is therefore not comparable between populations of different size. Conversion to an apparent modulus uses isoelastic lines from simulation of an elastic sphere, which assume a homogeneous sphere at steady state, a calibrated medium viscosity including shear thinning, and a known channel cross-section.

That last assumption fails between chips. Reference microgel beads address it, and are themselves sensitive to manufacture: three batches from conventional PDMS chips with identical composition had mean moduli from 1.1 to 1.9 kPa, against 1.7 to 1.8 kPa from a stiffer fluoropolymer chip (Goswami et al., 2026, bioRxiv 2026.11.29.769996). Shear-flow variants that track tank-treading extract modulus and fluidity together. In one validation the shear modulus of THP-1 cells was 87 Pa with fluidity 0.19, against 120 Pa and 0.21 by AFM at a similar rate (Gerum et al., 2022, bioRxiv 2022.01.11.475843), which shows that agreement is attainable once rate and state are matched.

Images from these instruments also feed classifiers that sort cells without labels. A network trained on brightfield images uses texture, size and brightness as well as shape. Its accuracy is no evidence that mechanics carries the signal until an ablation removes the other channels, and donor-level splits are needed for the reasons given in Ch. 14.

## Stiffness as a phenotype in genetic screens

A screen needs an effect that is larger than the variation introduced by handling, at a cost per perturbation that allows a library. Three designs exist.

**Arrayed.** Real-time deformability cytometry of 214 kinase and phosphatase knockdowns in *Drosophila* Kc167 cells returned 80 mechanical hits, 57 stiffening, 21 softening and 2 with opposite effects in interphase and mitosis. Resolving cell-cycle phase recovered softening and mitosis-specific effects that population averages missed (von Selzam et al., *Biophys. J.* 2026, bioRxiv 2025.03.16.643502).

**Pooled with mechanical sorting.** A microfluidic device with diagonal ridges sorted about 150 million Cas9-expressing HEY A8 ovarian cancer cells carrying 76,000 guides into five stiffness bins. Seven knockouts were depleted from the softer bins and over 700 enriched in the stiffer ones; three (*PIK3R4*, *CCDC88A*, *GSK3B*) were validated as stiffening. The authors call the method a hypothesis generator and note that it cannot separate cortical, nuclear and cytoskeletal contributions (Young et al., 2026, bioRxiv 2026.02.12.705447). Only about 3% of cells reached the two stiffest outlets, so guide representation there is the limiting quantity, and coverage should be computed for the smallest bin and not for the input.

**Bulk filtration.** Pressure-driven passage through 10 µm pores in a 96-well format screened 1,280 compounds and found 92 that raised retention at $Z>2$. Microtubule drugs led the list, and connectivity mapping of the top hits nominated *NUDT5* (Flores et al., 2026, bioRxiv 2026.07.15.734864). At $Z>2$ roughly 29 of 1,280 null compounds are expected by chance if the null is normal, and the screen was run once. The readout is a population average confounded by cell size, number and clumping.

A fourth route avoids screening. Correlating transcriptomes with stiffness across five systems yielded a five-gene module, *CAV1*, *FHL2*, *IGFBP7*, *TAGLN* and *THBS1*. Lowering *CAV1* softened cells and raising it stiffened them, which the authors read as causal for that gene. The other four were not perturbed, and expression was not always monotonic in stiffness (Urbanska et al., *eLife* 2025, 87930).

### Analysis that separates mechanics from its confounders

Size, cell-cycle phase and day dominate the variance in any of these assays. A per-cell test with thousands of cells calls everything significant, because cells within a well are not replicates. The unit of inference is the biological replicate, the outcome is log modulus, and size enters as a covariate.

```python
import numpy as np
from scipy import stats


def replicate_effects(log_e, area, phase, is_ko, replicate):
    """Size- and phase-adjusted log-modulus difference (KO minus control) per replicate."""
    effects = []
    for r in np.unique(replicate):
        m = replicate == r
        design = np.column_stack([
            np.ones(m.sum()), is_ko[m],
            np.log(area[m]) - np.log(area[m]).mean(), phase[m]])
        coef, *_ = np.linalg.lstsq(design, log_e[m], rcond=None)
        effects.append(coef[1])
    return np.array(effects)


def simulate(true_effect, size_effect, rng, n_rep=4, n_cell=2000):
    """Four replicate days; the knockout may change size, stiffness, or both."""
    log_e, area, phase, ko, rep = [], [], [], [], []
    for r in range(n_rep):
        day_by_ko = rng.normal(0, 0.05)            # handling difference between the two wells
        for g in (0, 1):
            a = np.exp(rng.normal(np.log(120) + g * size_effect, 0.2, n_cell))
            s = rng.binomial(1, 0.35, n_cell)      # 1 = S/G2/M, taken from a DNA dye
            mu = 7.0 + g * (true_effect + day_by_ko) - 0.8 * np.log(a / 120) - 0.1 * s
            log_e.append(mu + rng.normal(0, 0.4, n_cell))
            area.append(a), phase.append(s)
            ko.append(np.full(n_cell, g)), rep.append(np.full(n_cell, r))
    return [np.concatenate(v) for v in (log_e, area, phase, ko, rep)]


rng = np.random.default_rng(1)
naive, adjusted = [], []
for _ in range(300):                               # null for stiffness, knockout cells 10% larger
    y, a, s, g, r = simulate(true_effect=0.0, size_effect=0.10, rng=rng)
    naive.append(stats.ttest_ind(y[g == 1], y[g == 0]).pvalue < 0.05)
    adjusted.append(stats.ttest_1samp(replicate_effects(y, a, s, g, r), 0).pvalue < 0.05)
print(f"false positive rate  per-cell t-test {np.mean(naive):.2f}   replicate-level, adjusted {np.mean(adjusted):.2f}")
```

```text
false positive rate  per-cell t-test 0.99   replicate-level, adjusted 0.06
```

Adjustment answers a specific question: does the perturbation change stiffness beyond what its effect on size and cycle predicts? If size is on the causal path of interest, adjusting removes part of the effect, and both estimates should be reported.

## What a mechanical phenotype supports

A reproducible shift in a controlled assay supports the claim that a perturbation changes the response of that cell state to that load. It does not locate the change. Attribution to cortex, nucleus or cytoplasm needs a second method with a different probe size or rate, and attribution to a protein needs a rescue. Differences between disease and healthy cells carry the additional confounders of passage number, culture substrate and confluence, each of which alters cell mechanics without any genetic difference. Transfer to tissue is a further step: suspended cells lack the stress fibres and junctions that dominate mechanics in an epithelium, so a suspended-cell modulus is not an input for a tissue model (Ch. 573, Ch. 596).
