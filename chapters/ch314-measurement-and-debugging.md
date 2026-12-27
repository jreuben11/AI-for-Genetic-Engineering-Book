# Chapter 314 - Measurement and Debugging

- [The measurement determines what can be designed](#the-measurement-determines-what-can-be-designed)
- [Calibration in practice](#calibration-in-practice)
- [Reading distributions, not means](#reading-distributions-not-means)
- [The debugging loop](#the-debugging-loop)
- [Spectral and optical confounds](#spectral-and-optical-confounds)
- [What gets reported and what should be](#what-gets-reported-and-what-should-be)

## The measurement determines what can be designed

A design flow can only optimize what it can measure. Three measurement choices set the ceiling on circuit engineering: the units, the resolution (population mean versus single cell), and the time resolution (endpoint versus trajectory). Each choice eliminates a class of failure mode from view.

| Choice | What it sees | What it cannot see |
|---|---|---|
| Arbitrary units | relative comparisons within one run | anything cross-run, cross-lab, or cross-instrument |
| Calibrated units (MEFL/cell) | cross-lab comparison to ~1.5-fold (Ch. 309) | nothing additional — this is the floor, not a limitation |
| Plate reader (population) | mean expression, growth, kinetics, cheaply | bimodality, subpopulations, plasmid loss, silencing |
| Flow cytometry (single cell) | full distribution, subpopulations, noise | per-cell time course; absolute per-cell protein count without calibration |
| Time-lapse microscopy | per-cell trajectories, lineage, dynamics | throughput |
| Sequencing-based recording | $10^5$–$10^6$ variants in one run (Ch. 311) | real-time dynamics; only the recorded integral |

The combination that detects the most failure modes per unit effort is a calibrated plate reader for kinetics and burden plus calibrated flow cytometry at a few time points for distribution shape. Omitting the cytometry is the single most common cause of a published circuit that cannot be reproduced: a population mean of 50% output is indistinguishable between a graded response in every cell and a bimodal mixture of fully ON and fully OFF cells, and these have completely different circuit interpretations.

## Calibration in practice

Converting arbitrary units to MEFL requires a fluorescein dilution series read on the same instrument, same gain, same plate type as the samples. Converting OD to cell count requires a particle calibrant (colloidal silica for the OD reference, microsphere particles for count). The quality control on the calibration itself is the part most often skipped.

```python
import numpy as np
from scipy.stats import linregress

AVOGADRO = 6.02214076e23

def calibrate_fluorescein(conc_uM, au, volume_uL=100.0, min_r2=0.995):
    """MEFL per arbitrary unit, with linearity and saturation checks."""
    molecules = np.asarray(conc_uM) * 1e-6 * volume_uL * 1e-6 * AVOGADRO
    au = np.asarray(au, dtype=float)

    # Drop saturated points: ratio of consecutive AU should track concentration
    ratio = np.diff(au) / np.diff(molecules)
    keep = np.ones(len(au), bool)
    med = np.median(ratio)
    for i, r in enumerate(ratio):
        if r < 0.5 * med:                     # detector compression
            keep[i + 1:] = False
            break

    fit = linregress(molecules[keep], au[keep])
    if fit.rvalue ** 2 < min_r2:
        raise ValueError(f"fluorescein curve non-linear: R^2={fit.rvalue**2:.4f}")
    if np.sum(keep) < 5:
        raise ValueError("too few unsaturated calibration points")
    return 1.0 / fit.slope, dict(r2=fit.rvalue ** 2, n_used=int(keep.sum()),
                                 intercept_au=fit.intercept)

def calibrate_cytometer(bead_peaks_au, bead_mefl_assigned):
    """Per-channel MEFL conversion from rainbow calibration particle peaks.

    bead_peaks_au       : measured median AU of each bead population
    bead_mefl_assigned  : manufacturer-assigned MEFL for the same populations
    """
    x = np.log10(np.asarray(bead_peaks_au))
    y = np.log10(np.asarray(bead_mefl_assigned))
    fit = linregress(x, y)
    if abs(fit.slope - 1.0) > 0.08:
        raise ValueError(f"cytometer response non-log-linear, slope={fit.slope:.3f}")
    return lambda au: 10 ** (fit.intercept + fit.slope * np.log10(au)), fit.rvalue ** 2
```

The slope check on the cytometer calibration is a real diagnostic: a slope departing from 1 in log–log means the detector's response is not proportional over the bead range, usually because the PMT voltage puts part of the range into compression, and every ratio computed from that channel will be biased in a sample-dependent way.

The autofluorescence subtraction matters at the low end. A non-fluorescent control strain measured in the same conditions sets the floor; a gate's measured OFF level that is at or below that floor is not a measurement of the gate, and reporting a dynamic range computed against it overstates performance. The honest report is the OFF level as an upper bound.

## Reading distributions, not means

```python
import numpy as np

def distribution_diagnostics(mefl, autofluor_mefl):
    """Shape statistics that distinguish circuit failure modes."""
    x = np.asarray(mefl, float)
    x = x[np.isfinite(x) & (x > 0)]
    lx = np.log10(x)

    cv = x.std() / x.mean()
    # Bimodality: Gaussian mixture on log scale, BIC comparison
    from sklearn.mixture import GaussianMixture
    g1 = GaussianMixture(1, random_state=0).fit(lx[:, None])
    g2 = GaussianMixture(2, random_state=0).fit(lx[:, None])
    bimodal = g2.bic(lx[:, None]) < g1.bic(lx[:, None]) - 10

    frac_at_floor = float(np.mean(x < 2.0 * autofluor_mefl))
    out = dict(mean_mefl=float(x.mean()), median_mefl=float(np.median(x)),
               cv=float(cv), bimodal=bool(bimodal),
               frac_indistinguishable_from_background=frac_at_floor)
    if bimodal:
        order = np.argsort(g2.means_.ravel())
        out["mode_mefl"] = [float(10 ** g2.means_.ravel()[i]) for i in order]
        out["mode_weight"] = [float(g2.weights_[i]) for i in order]
    return out
```

Mapping from the diagnostic to the cause:

| Observation | Likely cause | Next experiment |
|---|---|---|
| Bimodal with a mode at background, weight rising over time | plasmid loss or construct inactivation | plate on selective vs non-selective; sequence survivors (Ch. 356) |
| Bimodal with both modes above background, weight fixed | genuine bistability, or two integrated copy-number states | vary initial condition; check hysteresis (Ch. 252, Ch. 329) |
| Unimodal, CV rising with induction | burden-driven growth heterogeneity | burden sensor; check $\mu$ distribution (Ch. 313) |
| Unimodal, mean correct, dynamic range compressed | resource competition or threshold mismatch | measure gate alone vs in circuit; isocost curve (Ch. 313) |
| ON level falls over passages, no new mode | epigenetic silencing (mammalian, Ch. 349) or promoter mutation | sequence the locus; bisulfite or ATAC |
| Output independent of input | gate mis-assembled, or input sensor not responding | verify construct by sequencing; test sensor alone |

## The debugging loop

A circuit that does not work has a finite set of candidate causes, testable in a fixed order from cheapest to most expensive. This is the part of circuit engineering that consumes most of the laboratory effort and that most publications compress into a sentence.

1. **Verify the DNA.** Long-read sequence the whole construct, not just the junctions. Repeat-driven deletions, IS insertions and partial assemblies account for a large share of non-functional builds and are invisible to junction PCR (Ch. 310, Ch. 317).
2. **Verify the host.** Confirm strain identity and that the measurement strain carries what the design assumes (landing pad occupancy, marker state, no unintended second integration).
3. **Test each sensor alone.** Input devices fail independently of the circuit: inducer degradation, transporter loss, saturation at the chosen concentration. Characterize the full dose–response, not the two concentrations the truth table needs.
4. **Test each gate alone in the circuit's host and backbone.** Compare to the library's characterization. A gate whose transfer function has shifted was characterized in a different context.
5. **Test layers in isolation, then in composition.** Build the first layer alone with a reporter, then the first two. The layer at which prediction fails localizes the cause: failure at composition with no change in isolated behaviour is load; failure already in isolation is context.
6. **Vary growth condition.** If behaviour changes with medium or growth phase, growth feedback is involved (Ch. 313).
7. **Check the measurement.** Re-derive the calibration; check for spectral bleed-through between reporters, for autofluorescence drift, and for plate position effects.

A useful discipline is to record, for every build, the predicted and measured transfer function in the same units, and to accumulate the ratio across builds. That ratio distribution is the empirical accuracy of the design flow for that library and host, and it is the quantity that tells a designer how much margin to leave. Publishing it is rare, which is why no library's composition accuracy is stated as a number anywhere in the literature.

## Spectral and optical confounds

Multi-reporter circuits need the crosstalk matrix measured and inverted, not assumed small.

```python
def unmix(signal, crosstalk):
    """signal: (n_samples, n_channels) blanked readings.
    crosstalk: (n_reporters, n_channels), row i = single-reporter control
    normalized so its own channel is 1."""
    import numpy as np
    A = np.asarray(crosstalk, float)
    return np.linalg.lstsq(A.T, np.asarray(signal, float).T, rcond=None)[0].T
```

The single-reporter controls that populate `crosstalk` must be measured at the same gains as the samples and at expression levels spanning the samples' range, because bleed-through fractions are constant but detector linearity is not. Reporters with overlapping spectra (GFP/YFP, mCherry/mKate) are the usual offenders; the design-time fix is to choose a spectrally separated set, which constrains the number of simultaneously readable reporters to roughly three or four on standard instrumentation.

Maturation time is the other optical confound. A fluorescent protein's signal lags its synthesis by its maturation half-time — minutes for superfolder GFP variants, tens of minutes to hours for several red reporters — so a kinetic measurement with a slow-maturing reporter reports a low-pass-filtered version of the circuit's dynamics. For oscillators and pulse generators (Ch. 330) this can suppress the feature being measured. Degradation tags (ssrA/LAA variants in bacteria, degrons in eukaryotes) shorten the output's decay time and are required to observe fast dynamics, at the cost of added protease load.

## What gets reported and what should be

A circuit characterization that supports reuse by anyone else contains: the full dose–response in calibrated absolute units for every input, the single-cell distribution at each logic state, the growth rate relative to an empty-vector control, the construct's verified sequence, the strain, backbone and copy number, the medium and growth phase, the calibrant identities and lot, and the number of independent builds and biological replicates. The widespread practice is to report fold change between two inducer concentrations in arbitrary units from a plate reader at a single time point, which is sufficient to claim a circuit works and insufficient for anyone to compose it with anything.
