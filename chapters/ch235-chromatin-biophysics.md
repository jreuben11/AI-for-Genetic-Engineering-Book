# Chapter 235 - Chromatin Biophysics

- [The nucleosome](#the-nucleosome)
- [Polymer models](#polymer-models)
- [Open questions with 2026 evidence](#open-questions-with-2026-evidence)
- [Physical models against accessibility predictors](#physical-models-against-accessibility-predictors)

Two metres of DNA fits in a 10 µm nucleus and remains accessible to transcription. The organizing physics operates at two scales: the nucleosome, where DNA mechanics meets a protein octamer, and the polymer, where loop extrusion and compartmentalization produce the contact patterns Hi-C measures. Both connect to the accessibility predictors of Part XIV, and the connection is the subject of the last section.

## The nucleosome

147 bp of DNA wraps 1.65 left-handed superhelical turns around a histone octamer, contacting it at about 14 points where the minor groove faces inward, at superhelical locations $\pm0.5$ through $\pm6.5$. The contacts are made to the phosphate backbone through arginines inserted into the minor groove, which is why nucleosome positioning depends on sequence-dependent minor groove width (Ch. 220) and on bendability rather than on base identity.

Wrapping is mechanically costly. Bending 147 bp around a 4.2 nm radius requires far more than the thermal energy available, and the cost is paid by octamer-DNA adhesion. Reported figures: total wrapping free energy about 20 kcal/mol with about 10 kcal/mol recovered against adhesion; outer-turn unwrapping in optical tweezers at about 3 pN, quasi-equilibrium and reversible; inner-turn release at about 8-20 pN and irreversible under typical loading (Ch. 591). Breathing — spontaneous transient unwrapping from the ends — has site-exposure equilibrium constants from about $10^{-1}$ to $10^{-5}$ depending on depth, measured by FRET and restriction-enzyme accessibility. These are standard literature values and were not verified against primary sources here.

The breathing equilibrium is the quantitative link to transcription-factor binding. A site buried at superhelical location $\pm 2$ has an exposure constant of perhaps $10^{-3}$, which costs about 4 kcal/mol — comparable to the specific binding free energy of a typical transcription factor. This is why a strong motif in a nucleosome is unoccupied and why pioneer factors, which bind partially wrapped DNA, are a distinct functional class.

Several 2026 results refine the sequence dependence. A Goldilocks zone of DNA flexibility defines stable yet plastic nucleosomes (bioRxiv 10.64898/2026.02.16.706184) — too stiff and the nucleosome does not form, too flexible and it does not position. DNA sequence and the H2A.Z variant jointly govern unwrapping pathways (10.64898/2026.06.15.732425). CpG methylation has multiscale effects on DNA mechanics, nucleosome wrapping and chromatin condensates (10.64898/2026.04.13.715649), which is a mechanical route from an epigenetic mark to an accessibility change. And gene-scale DNA and chromatin ensembles are now generated at atomic resolution (10.64898/2026.11.16.766978). Practical GPU coarse-grained chromatin simulation is available through OpenCafeMol with the 3SPN.2 DNA model (10.64898/2026.03.18.712524).

```python
"""Nucleosome occupancy and site exposure.

The quantity that bears on transcription-factor binding is not whether a site is
in a nucleosome but the free-energy cost of exposing it, which depends on how
deep into the wrap it sits.
"""
import numpy as np

KT_KCAL = 0.001987204259 * 310.0


def site_exposure_cost(superhelical_location, total_wrap_kcal=20.0, n_contacts=14):
    """Free energy to unwrap from the nearest end to a given superhelical location.

    Unwrapping is sequential from the ends, so exposing an interior site requires
    releasing every contact between it and the nearer end.
    """
    shl = abs(float(superhelical_location))
    contacts_released = max(0.0, np.ceil((6.5 - shl) / 13.0 * n_contacts))
    per_contact = total_wrap_kcal / n_contacts
    return float(contacts_released * per_contact)


def effective_binding_affinity(intrinsic_kd_molar, superhelical_location, kT=KT_KCAL):
    """Apparent Kd of a transcription factor for a site inside a nucleosome."""
    penalty = site_exposure_cost(superhelical_location)
    return {
        "exposure_cost_kcal_per_mol": penalty,
        "exposure_probability": float(np.exp(-penalty / kT)),
        "apparent_kd_molar": float(intrinsic_kd_molar * np.exp(penalty / kT)),
        "fold_weakened": float(np.exp(penalty / kT)),
    }
```

## Polymer models

At scales above the nucleosome, chromatin is a polymer (Ch. 588) and the measured observable is the contact probability $P(s)$ as a function of genomic separation.

The **fractal or crumpled globule** predicts $P(s) \sim s^{-1}$ and an absence of knots, matching Hi-C over roughly 0.5 to 7 Mb. The **equilibrium globule** predicts $s^{-3/2}$ and fails against the data — which is itself informative, because it says chromatin is not at equilibrium on these scales. **Strings-and-binders-switch** produces TADs and compartments from bridging factors that crosslink specific loci.

**Loop extrusion** is the model that earned its standing by prediction rather than fitting (Fudenberg, Imakaev, Mirny et al., *Cell Reports* 2016). A motor complex binds chromatin and extrudes a progressively larger loop until it falls off or meets a barrier. Three parameters suffice: processivity, about 100-200 kb; separation between extruders, about 100-200 kb; and CTCF barrier permeability. The model reproduces TADs, corner dots and CTCF-orientation dependence, and it **predicted the convergent-CTCF requirement and the effects of cohesin and CTCF depletion before the degron experiments confirmed them**.

The comparison to Hi-C is made through $P(s)$ scaling, insulation profiles and corner-peak intensity — not per-pixel contact maps. A model that reproduces the scaling and the insulation has captured the physics; a model fitted to reproduce a specific contact map has not been tested.

```python
"""Loop extrusion as a stochastic simulation, and the P(s) curve it produces.

The comparison to Hi-C is through the scaling exponent and insulation, not
per-pixel agreement.
"""
import numpy as np


def simulate_extrusion(n_sites, n_extruders, processivity_sites, barriers,
                       barrier_permeability=0.05, n_steps=20000, rng=None):
    """barriers: {site_index: orientation} with orientation +1 or -1.

    An extruder is blocked at a barrier whose orientation faces the incoming leg,
    which is what produces the convergent-CTCF requirement.
    """
    rng = np.random.default_rng() if rng is None else rng
    off_rate = 1.0 / processivity_sites
    legs = []
    contacts = np.zeros((n_sites, n_sites))

    for _ in range(n_steps):
        while len(legs) < n_extruders:
            start = int(rng.integers(1, n_sites - 1))
            legs.append([start, start + 1])

        survivors = []
        for left, right in legs:
            if rng.random() < off_rate:
                continue
            if left > 0:
                if left in barriers and barriers[left] == 1 and rng.random() > barrier_permeability:
                    pass
                else:
                    left -= 1
            if right < n_sites - 1:
                if right in barriers and barriers[right] == -1 and rng.random() > barrier_permeability:
                    pass
                else:
                    right += 1
            survivors.append([left, right])
            contacts[left, right] += 1
            contacts[right, left] += 1
        legs = survivors

    return contacts


def contact_probability_curve(contacts, min_sep=1, max_sep=None):
    """P(s) by averaging the contact matrix over diagonals."""
    n = contacts.shape[0]
    max_sep = max_sep or n // 2
    seps = np.arange(min_sep, max_sep)
    p = np.array([np.mean(np.diagonal(contacts, offset=int(s))) for s in seps])
    return seps, p


def scaling_exponent(seps, p_of_s, fit_range=(1e4, 7e6), bp_per_site=1000):
    """Slope of log P(s) against log s. Fractal globule predicts -1,
    equilibrium globule -1.5."""
    s_bp = np.asarray(seps, float) * bp_per_site
    mask = (s_bp >= fit_range[0]) & (s_bp <= fit_range[1]) & (np.asarray(p_of_s) > 0)
    if mask.sum() < 3:
        return float("nan")
    slope, _ = np.polyfit(np.log10(s_bp[mask]), np.log10(np.asarray(p_of_s)[mask]), 1)
    return float(slope)


def insulation_score(contacts, window=10):
    """Mean contact frequency across each position within a sliding window.
    Minima are domain boundaries; this is the standard Hi-C comparison statistic."""
    n = contacts.shape[0]
    out = np.full(n, np.nan)
    for i in range(window, n - window):
        out[i] = contacts[i - window:i, i:i + window].mean()
    finite = out[np.isfinite(out)]
    return np.log2(out / finite.mean()) if len(finite) else out
```

## Open questions with 2026 evidence

**Monomeric or dimeric extrusion.** Whether a cohesin complex extrudes one loop with two motor legs or two complexes act together has been contested. A universal polymer signature in Hi-C has been used to resolve cohesin loop density and is reported to support monomeric extrusion (bioRxiv 2025.09.04.674214).

**The force scale.** SMC motor proteins are reported to operate at near-minimal forces for DNA loop extrusion (10.64898/2026.03.05.709531), which constrains the mechanochemical models of Ch. 236 — a motor working near the minimum force is operating close to thermodynamic reversibility (Ch. 590) and is correspondingly sensitive to load.

**Active versus diffusive motion.** The interplay of diffusive and active motion governing cohesin extrusion and CTCF barrier function (10.64898/2026.11.10.765814) addresses whether extrusion is a directed motor process throughout or includes diffusive excursions.

**Barrier stabilization.** Cooperative CTCF-nucleosome oligomerization stabilizes loop anchors (10.64898/2026.02.06.704447), which connects the two scales of this chapter: the barrier's strength is a nucleosome-scale property.

**Accessibility and compaction feedback.** Chromatin accessibility and compaction affect extrusion dynamics (10.64898/2026.10.12.758711), so the substrate's state feeds back on the process that organizes it.

A methodological caution worth reading before interpreting any $P(s)$ comparison: extruder dynamics and noise distort simulated contact probability curves (bioRxiv 2025.06.09.658566). Modelling choices about how extruders step and unbind change the shape of $P(s)$ independently of the biology, so agreement with a measured curve constrains the model less than it appears to.

## Physical models against accessibility predictors

The sequence-based accessibility predictors of Part XIV learn to map sequence to ATAC-seq or DNase signal. The physical models in this chapter predict nucleosome positioning from DNA mechanics and higher-order organization from polymer physics. They agree in broad terms and the deep models are far more accurate, which raises the question of what the physics adds.

Three things. A physical model generalizes to a condition it was not trained on — a different salt concentration, a nucleosome variant, a methylation state — where a learned model trained on one cell type's ATAC-seq data does not. A physical model supplies the *mechanism* of a variant's effect, which is what distinguishes a variant that changes a binding motif from one that changes local bendability, and the second class is invisible to motif-based interpretation. And a physical model states a free energy, which composes with the binding energetics of Ch. 220 to give an occupancy; a learned accessibility score does not compose with anything.

The direction of travel is combination rather than replacement: DNA conformational-flexibility descriptors improve transcription-factor binding prediction across protein families (bioRxiv 10.1101/2025.07.20.665724), which is the mechanics of this chapter entering the predictors of Part XIV as features.
