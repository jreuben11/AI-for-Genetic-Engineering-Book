# Chapter 238 - Condensates and Phase Separation

- [Polymer thermodynamics](#polymer-thermodynamics)
- [Direct-coexistence simulation](#direct-coexistence-simulation)
- [Multicomponent phase behaviour without free-energy training](#multicomponent-phase-behaviour-without-free-energy-training)
- [Sequence-based predictors](#sequence-based-predictors)
- [The thermodynamics-dynamics trade-off](#the-thermodynamics-dynamics-trade-off)
- [Designing synthetic condensates](#designing-synthetic-condensates)

A biomolecular condensate is a dense liquid phase coexisting with a dilute one, formed by multivalent macromolecules above a saturation concentration. The physics is polymer solution thermodynamics; the biology is that cells use demixing to concentrate reactions, sequester components and build compartments without membranes. This chapter covers what can be computed and, in more detail than most topics in this Part, what the computations have been measured against.

## Polymer thermodynamics

Flory-Huggins theory gives the free energy of mixing per lattice site for a polymer of length $N$ at volume fraction $\phi$:

$$\frac{f}{k_B T} = \frac{\phi}{N}\ln\phi + (1-\phi)\ln(1-\phi) + \chi\phi(1-\phi)$$

The first term is polymer translational entropy, suppressed by $1/N$ because a chain of $N$ monomers has one centre of mass rather than $N$. The second is solvent entropy. The third is the interaction, with $\chi$ the Flory parameter.

The critical point sits at

$$\phi_c = \frac{1}{1 + \sqrt{N}}, \qquad \chi_c = \frac{1}{2}\left(1 + \frac{1}{\sqrt{N}}\right)^2$$

The $\sqrt{N}$ asymmetry is why polymer binodals are skewed rather than symmetric, and why the dilute arm sits at very low concentration for a long chain — the saturation concentration of a 300-residue IDR can be micromolar while the dense phase is hundreds of milligrams per millilitre.

**Stickers and spacers** adds a second axis. Multivalent chains have discrete interaction sites (stickers) separated by flexible segments (spacers), and the system can both phase separate and percolate — form a system-spanning network. Phase separation coupled to percolation (PSCP) treats these as distinct transitions, with sticker valence and spacer solvation setting the saturation concentration and the gel line independently. The practical consequence is that a condensate can be liquid, gel or glass at the same composition depending on where the percolation line falls, which is the structural origin of the material-state variation in the last section.

## Direct-coexistence simulation

The standard computational measurement puts a slab of dense phase in an elongated box with vacuum or dilute phase on either side, equilibrates, and reads the two coexisting concentrations from the density profile. The transfer free energy follows:

$$\Delta G = k_B T \ln \frac{c_{\text{dilute}}}{c_{\text{dense}}}$$

The published proteome-scale application is the clearest worked example (von Bülow, Tesei and Lindorff-Larsen, *PNAS* 2025, doi 10.1073/pnas.2417920122; PMC12002312). Protocol: CALVADOS 2 slab simulations, one condensate in an elongated box of 25 × 25 × 300 nm for sequences above 350 residues and 20 × 20 × 200 nm otherwise, at 293 K and 150 mM ionic strength, discarding the first 600 ns. The $\Delta G$ dynamic range is about −10 to 0 $k_BT$.

**Active learning** selected about 400 sequences from 90% of the human IDRome; 389 were used for neural-network training and 110 analysed for apparent $\nu$ in dilute and dense phases. On the held-out 10% (26 sequences), the predictor reaches $r > 0.9$ with RMSD about 1 $k_BT$ for $\Delta G$ and about 0.8 for $\ln c_{\text{sat}}$.

Experimental benchmarks, as reported: six new wild-type IDRs at RMSD 1.12 in $\ln c_{\text{sat}}$; hnRNPA1 low-complexity-domain variants at RMSD 1.37, falling to 0.55 after excluding four tryptophan-rich outliers; LAF1 LCD variants at 0.56.

The failure modes are stated explicitly and are the useful part. CALVADOS 2's relative error in $c_{\text{sat}}$ against experiment is **90%** — RMSD 0.73 in $\ln c_{\text{sat}}$ excluding the tryptophan-rich outliers. Those four outliers gave RMSD 3.12, attributed to an uncertain $\lambda$ parameter for tryptophan; a $\lambda$(Trp) scan cut RMSD from 1.28 at $\lambda = 0.99$ to 0.71 at $\lambda \approx 1.48$, described as preliminary. The models are trained at a single temperature and ionic strength, so there is no temperature dependence of stickiness; Debye-Hückel fails at high and low ionic strength; there are no ion-specific effects; and the treatment covers **homotypic phase separation only**. No single sequence feature predicted $\Delta G$ — including all features was needed.

A 90% relative error in $c_{\text{sat}}$ with $r > 0.9$ is the characteristic shape of this field's accuracy: rank order is good, absolute concentration is a factor of two.

```python
"""Direct-coexistence analysis: coexisting densities, transfer free energy, and
the critical temperature by the standard fit.
"""
import numpy as np
from scipy.optimize import curve_fit

KT_KCAL_293 = 0.001987204259 * 293.0


def density_profile(positions_z, box_length_z, masses, n_bins=200, n_frames=1):
    """Mass density along the long axis, in g/L given masses in Da and lengths in nm."""
    hist, edges = np.histogram(np.asarray(positions_z), bins=n_bins,
                               range=(0.0, box_length_z), weights=np.asarray(masses))
    bin_volume_nm3 = (box_length_z / n_bins) * 25.0 * 25.0
    to_g_per_l = 1.66053907 / bin_volume_nm3  # Da/nm^3 -> g/L
    return 0.5 * (edges[:-1] + edges[1:]), hist * to_g_per_l / n_frames


def coexisting_densities(z, rho, dense_fraction=0.3, dilute_fraction=0.2):
    """Dense and dilute densities from the centred profile.

    The slab must be recentred on its own centre of mass each frame, or
    diffusion of the slab smears the interface and both densities are wrong.
    """
    rho = np.asarray(rho, float)
    order = np.argsort(rho)
    n = len(rho)
    dilute = float(rho[order[: max(1, int(dilute_fraction * n))]].mean())
    dense = float(rho[order[-max(1, int(dense_fraction * n)):]].mean())
    return {"dense_g_per_l": dense, "dilute_g_per_l": dilute,
            "partition_coefficient": float(dense / dilute) if dilute > 0 else float("inf")}


def transfer_free_energy(dense, dilute, kT=KT_KCAL_293):
    """Delta G of transfer from dilute to dense, in kcal/mol (negative = favourable)."""
    return float(kT * np.log(dilute / dense))


def critical_temperature(temperatures, dense_densities, dilute_densities, beta=0.325):
    """Fit Tc from the coexistence curve using the Ising critical exponent and the
    law of rectilinear diameters:
        rho_dense - rho_dilute = A (1 - T/Tc)^beta
        (rho_dense + rho_dilute)/2 = rho_c + B (1 - T/Tc)
    """
    t = np.asarray(temperatures, float)
    d = np.asarray(dense_densities, float)
    v = np.asarray(dilute_densities, float)

    def difference(temp, amplitude, tc):
        return amplitude * np.clip(1.0 - temp / tc, 0.0, None) ** beta

    popt, pcov = curve_fit(difference, t, d - v, p0=(np.ptp(d - v), t.max() * 1.1))
    tc = float(popt[1])

    diameters = 0.5 * (d + v)
    slope, intercept = np.polyfit(1.0 - t / tc, diameters, 1)
    return {"critical_temperature_K": tc, "tc_sd": float(np.sqrt(np.diag(pcov))[1]),
            "critical_density_g_per_l": float(intercept), "beta_used": beta}
```

The critical-temperature fit uses $\beta = 0.325$, the three-dimensional Ising exponent. That choice is standard practice and was not verified against the source for the proteome-scale work above, whose methods were truncated in the available text.

## Multicomponent phase behaviour without free-energy training

Real condensates are multicomponent, and the number of possible mixtures makes direct simulation of each infeasible. A 2026 result addresses this with a representation that composes linearly (Liu, Yuan, Rao, Reddy and Jacobs, arXiv:2603.08300, dated 2 December 2026).

A multilayer perceptron learns low-dimensional per-IDR feature vectors that **combine linearly** to represent mixtures, and free energies are predicted from those representations. Training used Mpipi coarse-grained simulations of IDR-fragment mixtures and **no free-energy or phase-coexistence data**, yet the model predicts multicomponent phase diagrams in quantitative agreement with direct-coexistence simulation.

Reported figures: metric-space dimension $d = 10$, with convergence shown against $d$; a test set of 10,440 random binary mixtures; errors including RMSE 0.38 and 0.036 $k_BT$/nm on equation-of-state fits and 0.90, 0.20, 0.12 and 0.068 $k_BT$ at various tasks; prediction errors saturating at about 1 $k_BT$; mutational effects spanning ±3 $k_BT$ with $\sigma \approx 0.3$ $k_BT$.

Two transferability results, one encouraging and one sharply negative. Mpipi and CALVADOS sequence-patterning effects are strongly correlated, and the Mpipi-trained model explains roughly half the variation in CALVADOS simulation data without modification. But **FINCHES predictions are minimally correlated with the simulated equation-of-state differences**, despite FINCHES using CALVADOS internally.

That second finding is the citable limitation of mean-field pairwise-additive approaches to this problem. A method that sums pairwise residue interactions to score phase behaviour, using the same underlying energy function as the simulation, fails to reproduce what the simulation produces — which means the quantity being predicted is not a sum of pairwise terms. It is the condensate analogue of the additivity failure in Ch. 220.

## Sequence-based predictors

FuzDrop scores droplet-promoting propensity from disorder and binding entropy; PSPredictor, catGRANULE and catGRANULE 2.0, and PICNIC (bioRxiv 2023.06.01.543229, which works regardless of structural disorder across organisms) are the other established entries.

A systematic evaluation across diverse protein landscapes exists (10.64898/2026.01.20.700394). The standard finding in this literature is that these predictors are largely composition and disorder detectors that generalize poorly off their curated positives and are sensitive to how the negative set was constructed — which is the expected outcome when positives come from a curated database of proteins people chose to study.

An interpretable protein-language-model approach addresses a distinction the others collapse (10.64898/2026.07.14.736885). It combines pLM embeddings of sequence and predicted structure in an ensemble with **two-step classification**: first phase-separation propensity, then self-separating against partner-dependent. It claims the largest gains on partner-dependent proteins, identifies phase-separating regions, scores mutations, and reports pathogenic mutations enriched in predicted phase-separating regions. No AUC or correlation figures were verifiable from the available abstract.

The scaffold-versus-client distinction is the biologically important one: a scaffold drives demixing on its own and a client partitions into a condensate someone else formed. A predictor trained on a mixed positive set learns neither cleanly. Related work includes Seq2Phase for client prediction (PMC10777356), MambaPhase (PMC12107247), LLPSight (10.64898/2026.03.01.708814) and SSPSPredictor (10.64898/2026.03.30.715224). Data sources are DrLLPS, LLPSDB, PhaSepDB and CD-CODE; entry counts change between releases and should be checked rather than quoted.

## The thermodynamics-dynamics trade-off

Stronger interactions lower $c_{\text{sat}}$ and also slow internal dynamics, so a condensate optimized for stability is viscous, and one optimized for rapid exchange is marginal. Valency-limited simulations of sticker-spacer polymers report a trade-off between condensation and organization (10.64898/2026.08.02.742325), which is the same statement at the level of network structure.

Ageing is the time-dependent form of the problem. Condensates that begin liquid become gel-like or form fibrils over hours, through network consolidation: rheostatic network consolidation has been proposed as the mechanism of physical ageing (10.64898/2026.06.30.735561), and compositional control of FUS condensate ageing through aggregation-prone interaction networks has been characterized (10.64898/2026.07.31.741205). Nucleation and phase coexistence of ageing condensates has its own treatment (arXiv:2610.21917). The best single review-style anchor for determinants of phase-separation propensity, material states and material properties is arXiv:2605.28651.

Ageing is where the coarse-grained time problem of Ch. 237 becomes decisive. A reported condensate viscosity or exchange rate from a coarse-grained simulation requires a time rescaling factor, and that factor differs between the dilute and condensed phases (10.64898/2026.09.01.748708) — so a single factor applied to a slab simulation is wrong in one phase or the other. Any quoted dynamic property from coarse-grained condensate simulation should state its rescaling and which phase it was calibrated in.

## Designing synthetic condensates

Design follows from the physics above: valence sets whether demixing occurs, sticker strength sets $c_{\text{sat}}$, spacer solvation sets the material state, and charge patterning sets whether a partner co-condenses or is excluded. Heterotypic condensates have been engineered with synthetic peptides (10.64898/2026.08.09.743201).

The available accuracy sets what design can target. Rank-ordering candidate sequences by propensity is supported; predicting a specific $c_{\text{sat}}$ is accurate to about a factor of two; predicting a multicomponent phase diagram is now possible against simulation and has not been tested against a measured multicomponent diagram; and predicting a material state or an ageing timescale is not currently supported by any method in this chapter.

A design campaign should therefore specify its objective as a comparison — more or less prone to demix than a reference sequence, partitioning or excluding a named client — rather than as an absolute concentration, and should treat the material state as something to measure rather than to predict.
