# Chapter 221 - Membranes and Transport

- [Simulating a bilayer](#simulating-a-bilayer)
- [Permeation free energies](#permeation-free-energies)
- [Ion channels and selectivity](#ion-channels-and-selectivity)
- [Insertion and orientation](#insertion-and-orientation)
- [What to use for which question](#what-to-use-for-which-question)

A lipid bilayer is a two-dimensional fluid about 4 nm thick with a dielectric profile running from about 80 in bulk water to 2 in the hydrocarbon core over roughly 1 nm. That profile governs everything in this chapter: what crosses, how a protein inserts, and why electrostatic approximations that work in water fail at an interface.

## Simulating a bilayer

**All-atom** lipid force fields — CHARMM36 and its CHARMM36m protein pairing, Lipid21 in AMBER, Slipids — are parameterized against area per lipid, deuterium order parameters and bilayer thickness. The validation targets are structural, which is why they reproduce structure well and transport properties less well.

The practical constraints are system size and equilibration. A protein in a bilayer with explicit water is 100,000 atoms and up. Lipid lateral diffusion is slow enough that lipid mixing around a protein equilibrates on hundreds of nanoseconds, so short simulations report the initial lipid placement rather than the equilibrated annulus.

**Coarse-grained** models, principally Martini 3, map roughly four heavy atoms to a bead and gain two to three orders of magnitude in effective sampling. Martini 3 rebalanced bead sizes and interaction levels relative to Martini 2, fixing over-aggregation of proteins in solution.

The accuracy limits are specific and measured. Phospholipid flip-flop free-energy barriers in Martini 3 are systematically low: for POPC, all-atom CHARMM36m gives 92 kJ/mol against Martini 3's 63; DPPA 89 against 56 (−38%); DPTAP 84 against **25** kJ/mol (−70%) (*J. Chem. Theory Comput.* 2025, PMC12529914). Neither Martini 2.2 nor Martini 3 reproduces the experimental rise in barrier with chain length from DLPC to DSPC, and all-atom itself sits 10-30 kJ/mol below experiment there. The proposed cause is that the choline-head to C1-tail Lennard-Jones $\sigma$ dropped from 0.620 to 0.485 nm between versions; restoring the Martini 2.2 value raises DPTAP to 39.5 kJ/mol — partial, and the authors present it as a hypothesis.

A separate benchmark finds Martini 3 limitations for long intrinsically disordered proteins (bioRxiv 10.64898/2026.07.17.739185), which matters because membrane-associated disordered regions are common.

The general rule: coarse-grained models are parameterized on partitioning and structural data and should be trusted for those, and barriers to processes that require a headgroup to traverse the hydrophobic core are outside what the parameterization constrains.

## Permeation free energies

The inhomogeneous solubility-diffusion model gives the permeability coefficient as a resistance integral across the membrane normal:

$$\frac{1}{P_m} = \int_{z_1}^{z_2} \frac{e^{\beta W(z)}}{D(z)} \, dz$$

where $W(z)$ is the potential of mean force and $D(z)$ the position-dependent diffusivity. The exponential makes $P_m$ dominated by the barrier maximum, and the error propagation is severe: an error of $k_BT$ in $W$ changes permeability by a factor of 2.72.

A converged calculation illustrates both the achievable accuracy and the cost. For trimethoprim in POPC, using transition-tempered metadynamics with CHARMM36/CGenFF/TIP3P, a two-dimensional PMF over the $z$-positions of two moieties, a string-method minimum free energy path, and diffusivity from 41 umbrella windows of 100 ns each with the Hummer relation: the converged two-dimensional MFEP result after 10.5 µs gives $P_m$ = 587.5 nm/s, against 374 nm/s measured in MDCK cells and 72-170 nm/s by PAMPA — roughly 2-5× experiment (PMC6910588). Using a one-dimensional centre-of-mass coordinate with 11 µs gives 1732 nm/s, and an under-converged two-dimensional run gives 1885 nm/s.

Three lessons sit in that comparison. The reaction coordinate matters more than the sampling: the one-dimensional coordinate with more aggregate time is three times worse than the two-dimensional one. $z$-only diffusivity is about 40% too fast in the tail region, so the resistance integral's denominator is systematically wrong. And the experimental reference is itself platform-dependent by a factor of 2-5, so "agreement with experiment" needs the assay named. Cited comparators in the same work range from about 1.5 log units off (Lee et al.) to about 5 log units (Bennion et al.).

```python
"""Permeability from a PMF and a position-dependent diffusivity.

The resistance integral is dominated by the barrier maximum. Reporting P_m
without the PMF's convergence and the diffusivity's provenance is reporting
an exponential of an unconverged number.
"""
import numpy as np

KT_KCAL = 0.001987204259 * 310.0  # 310 K, physiological


def permeability(z_nm, pmf_kcal, diffusivity_nm2_per_ns, kT=KT_KCAL):
    """P_m in nm/s from W(z) in kcal/mol and D(z) in nm^2/ns."""
    z = np.asarray(z_nm, float)
    w = np.asarray(pmf_kcal, float)
    d = np.asarray(diffusivity_nm2_per_ns, float)
    resistance = np.trapezoid(np.exp(w / kT) / d, z)  # ns/nm
    return float(1.0 / resistance * 1e9)  # nm/s


def permeability_sensitivity(z_nm, pmf_kcal, diffusivity_nm2_per_ns, dw_kcal=0.593, kT=KT_KCAL):
    """Factor by which P_m changes if the barrier maximum shifts by dw."""
    base = permeability(z_nm, pmf_kcal, diffusivity_nm2_per_ns, kT)
    shifted = np.array(pmf_kcal, float)
    shifted[np.argmax(shifted)] += dw_kcal
    return base / permeability(z_nm, shifted, diffusivity_nm2_per_ns, kT)


def hummer_diffusivity(position_series, dt_ns, well_force_constant=None):
    """Position-dependent D from the variance and autocorrelation time of a
    restrained umbrella window: D = var(z) / tau_int."""
    z = np.asarray(position_series, float)
    z = z - z.mean()
    acf = np.correlate(z, z, mode="full")[len(z) - 1:]
    acf /= acf[0]
    crossing = np.flatnonzero(acf <= 0)
    cut = crossing[0] if len(crossing) else len(acf)
    tau_int = float(np.trapezoid(acf[:cut]) * dt_ns)
    return float(np.var(z) / tau_int) if tau_int > 0 else float("nan")
```

## Ion channels and selectivity

A potassium channel conducts $10^7$-$10^8$ ions per second while discriminating K$^+$ from Na$^+$ by more than 10:1, using a selectivity filter of backbone carbonyls that mimics the hydration shell of the larger ion. Reproducing this computationally fails in a specific way.

Unmodified fixed-charge force fields give conductance roughly an order of magnitude below experiment across NaK2K, TRAAK and MthK, for both CHARMM36m and Amber14sb (Hui et al., *PNAS* 2025, 122(21):e2423866122). Electronic continuum correction — scaling ionic charges by 0.75 to represent electronic screening in a mean-field way, at no added cost — raises NaK2K at +150 mV from 9.2 ± 1.7 pS to 122.4 ± 10.1 pS against roughly 120 pS measured, a 13-fold increase. Amber14sb stays near 20 pS at any scaling, reaching 88.0 ± 3.2 pS only with a modified S3 carbonyl charge.

The result is diagnostic rather than a solution. Selectivity remains wrong — computed K$^+$/Na$^+$ conductance ratios of 2.5-16.1 against measured above 10:1 — and no single scaling factor fits all three channels. The physical reading: fixed-charge electrostatics under-screens ion-carbonyl interactions, which slows permeation, and correcting the screening fixes the rate without fixing the discrimination, which depends on the filter's detailed geometry and its deformability.

For transporters the problem is different in kind. An alternating-access cycle moves through outward-open, occluded and inward-open states, and the rate-limiting step is a conformational transition rather than an ion hop, so the relevant computation is the one in Part XXIV — populations and barriers between large conformational states. GlyT1's appearance in the ensemble-predictor audits of Ch. 210 is exactly this problem.

## Insertion and orientation

A membrane protein's topology is set co-translationally by the translocon, and the sequence determinants are quantified by insertion scales.

The deep-sequencing TOXCAT-$\beta$-lactamase (dsT$\beta$L) method measures apparent insertion free energies as $\Delta\Delta G = RT \ln s$ at 310 K from deep sequencing of a library (Elazar et al., *eLife* 2016, 5:e12125). Across 27 positions of the human L-selectin transmembrane segment, 472 of 540 substitutions passed read thresholds. Mid-plane penalties are about 2 kcal/mol for glycine and proline and 0.1-0.8 kcal/mol for small polar residues, with the largest single value about 3.7 kcal/mol (Met303Glu).

The positive-inside rule is quantified there too: lysine and arginine are favoured by about 2 kcal/mol near the cytoplasmic end and histidine by about 1 kcal/mol, against roughly 0.5 kcal/mol from earlier leader-peptidase scales — a four-fold larger effect than previously estimated. The caveats are honest: mid-plane position was inferred by profile alignment rather than measured, only 6 of 10 clones matched expected Western-blot trends, and aromatic (tyrosine, tryptophan) results conflict with structure-based interface statistics.

For design, the practical content is that charge placement determines orientation, and a designed transmembrane segment with the wrong charge asymmetry inserts backwards regardless of its hydrophobicity.

## What to use for which question

| Question | Method | Principal limitation |
|---|---|---|
| Lipid-protein structural annulus | All-atom, hundreds of ns | Lipid mixing equilibration |
| Large-scale bilayer remodelling, curvature (Ch. 589) | Martini 3 | Barriers to headgroup traversal are too low |
| Small-molecule permeability | 2D PMF plus position-dependent $D$ | Exponential sensitivity to $W$; experimental reference varies 2-5× |
| Ion conductance | Fixed-charge MD with charge scaling | Rate correctable, selectivity not |
| Transporter cycle populations | Ensemble methods of Part XXIV | Side-chain-gated steps missed by backbone-only models |
| Topology and orientation | Insertion scales (dsT$\beta$L) | Position within the segment inferred, not measured |
