# Chapter 558 - Sensory Ecology and Perception

- [The animal's own stimulus](#the-animals-own-stimulus)
- [Vision and colour discrimination](#vision-and-colour-discrimination)
  - [Quantum catch and the receptor-noise-limited model](#quantum-catch-and-the-receptor-noise-limited-model)
  - [What the model does not cover](#what-the-model-does-not-cover)
- [Hearing](#hearing)
- [Olfaction](#olfaction)
  - [Mapping structure to percept](#mapping-structure-to-percept)
  - [Receptor spaces and natural odour statistics](#receptor-spaces-and-natural-odour-statistics)
- [Electroreception and mechanoreception](#electroreception-and-mechanoreception)
- [From perceptual models to predicted behaviour](#from-perceptual-models-to-predicted-behaviour)
- [Designing stimuli](#designing-stimuli)
- [Engineering the sensory periphery](#engineering-the-sensory-periphery)

Sensory ecology asks what an animal can detect and discriminate in its own environment, and what it does with that information. Its working assumption is that a stimulus must be described in the animal's coordinates rather than the experimenter's: a flower that a human calls white may carry a strong ultraviolet pattern, and a signal that a human hears as one note may be resolved by a bat into several. For a design programme the consequences are two. A modification to the sensory periphery changes what information reaches the nervous system, and that change can be predicted quantitatively from receptor properties before any behavioural test. And any behavioural assay that scores an animal's response to a stimulus is measuring the stimulus as the animal encodes it, not as it was specified.

## The animal's own stimulus

Three measurement steps precede any perceptual model.

**Measure the physical stimulus where the receptor is.** For vision this means irradiance and radiance spectra at the animal's position and viewing geometry, measured by spectroradiometer or calibrated hyperspectral imaging rather than inferred from a photograph. For audition it means sound pressure at the ear with the animal's own directivity. For olfaction it means the concentration time series at the antenna or nares, which in turbulent flow is intermittent and bears little resemblance to a mean concentration gradient.

**Measure receptor properties.** Photoreceptor spectral sensitivities from microspectrophotometry or electroretinography, auditory tuning from auditory brainstem responses or single-unit recording, olfactory receptor response spectra from heterologous expression or in vivo imaging.

**Reconstruct what the behaving animal actually received.** The stimulus depends on the animal's own movement, which makes this a tracking problem as much as a measurement one. Reconstructing the visual histories of individual desert ants over their natural routes is an example of what this requires and what it reveals: the sequence of views an animal has during navigation is not recoverable from the environment alone (bioRxiv preprint 10.64898/2026.10.22.760929). Tracking methods are covered elsewhere (Ch. 551).

## Vision and colour discrimination

### Quantum catch and the receptor-noise-limited model

Colour vision begins with quantum catch: the integral over wavelength of the stimulus radiance, the receptor's spectral sensitivity, and any filtering by ocular media or oil droplets. Discrimination is then modelled in the space of receptor signals rather than of wavelengths. The receptor-noise-limited model predicts the discriminability of two spectra from receptor quantum catches and the noise in each receptor channel, where noise is set by the Weber fraction of the most abundant receptor divided by the square root of relative abundance (Vorobyev and Osorio, *Proc. R. Soc. B* 1998). Its output is a distance in just-noticeable differences, and the model is testable because the one-JND threshold can be checked against behavioural discrimination experiments.

```python
import numpy as np


def quantum_catch(radiance, sensitivities, wavelengths, illuminant=None,
                  von_kries=True):
    """Receptor quantum catches for a set of spectra.

    radiance: (n_spectra, n_wl) reflectance or radiance.
    sensitivities: (n_receptors, n_wl) normalized spectral sensitivity,
        already including ocular media and oil droplet transmission.
    illuminant: (n_wl,) irradiance spectrum; required for reflectance input.

    von Kries adaptation divides each receptor's catch by its catch from the
    background, which is what makes the model's predictions invariant to overall
    illumination. Omitting it is the most common way to get a wrong answer from
    a correctly specified receptor set.
    """
    spectra = radiance if illuminant is None else radiance * illuminant
    q = np.trapezoid(spectra[:, None, :] * sensitivities[None, :, :],
                     wavelengths, axis=-1)
    if von_kries:
        bg = np.trapezoid((illuminant if illuminant is not None
                           else spectra.mean(axis=0)) * sensitivities,
                          wavelengths, axis=-1)
        q = q / bg
    return q


def receptor_noise(weber: float, rel_abundance: np.ndarray) -> np.ndarray:
    """Per-receptor noise standard deviation in log quantum catch units.

    weber is the Weber fraction measured behaviourally for the most abundant
    receptor class. Noise scales as weber / sqrt(relative abundance), so a rare
    receptor class is noisier and contributes less to discrimination than its
    spectral position suggests.
    """
    rel = np.asarray(rel_abundance, dtype=float)
    return weber / np.sqrt(rel / rel.max())


def delta_s(q1, q2, noise):
    """Chromatic distance in just-noticeable differences.

    For the di- and trichromatic cases the RNL model has closed forms; for
    n receptors the general quadratic form is the Mahalanobis distance of the
    log-catch difference under the diagonal receptor-noise covariance, which is
    what is computed here. A value near 1 means the two spectra sit at the
    behavioural discrimination threshold; values below 1 should be reported as
    indistinguishable rather than as a small difference.
    """
    df = np.log(q1) - np.log(q2)
    # Project out the achromatic direction: the chromatic mechanism is assumed
    # to discard intensity, which is why a bright and a dim version of one
    # spectrum have zero chromatic distance.
    w = 1.0 / noise**2
    achromatic = (df * w).sum(axis=-1, keepdims=True) / w.sum()
    df = df - achromatic
    return np.sqrt((df**2 * w).sum(axis=-1))


def receptor_set(peaks_nm, wavelengths, template="govardovskii"):
    """Visual pigment absorbance templates from peak wavelengths.

    The A1 rhodopsin template is a two-term function of lambda_max alone, which
    is why a single measured peak suffices to reconstruct a sensitivity curve.
    Species using A2 chromophore need the A2 template; using the A1 form for an
    A2 pigment shifts the long-wavelength limb and understates red sensitivity.
    """
    lm = np.asarray(peaks_nm, dtype=float)[:, None]
    x = lm / wavelengths[None, :]
    a, b, c = 0.8795 + 0.0459 * np.exp(-((lm - 300.0) ** 2) / 11940.0), 0.922, 1.104
    alpha = 1.0 / (np.exp(69.7 * (a - x)) + np.exp(28.0 * (b * a - x))
                   + np.exp(-14.9 * (c * a - x)) + 0.674)
    beta_band = 0.26 * np.exp(-(((wavelengths[None, :]
                                  - (189.0 + 0.315 * lm)) /
                                 (-40.5 + 0.195 * lm)) ** 2))
    s = alpha + beta_band
    return s / s.max(axis=1, keepdims=True)
```

### What the model does not cover

The receptor-noise-limited model assumes that discrimination is limited by receptor noise, that the chromatic mechanism discards intensity, and that the comparison is between two large, adjacent, simultaneously viewed patches under one illuminant. Each assumption fails somewhere.

- **Achromatic and spatial vision.** Pattern, motion and texture are carried by achromatic channels with their own acuity limits, and spatial acuity determines whether a pattern is resolved at all at a given viewing distance. A chromatic distance computed for two patches says nothing about whether the animal can see the pattern they form.
- **Colour categories and learning.** Behavioural discrimination is modified by training, generalization and context. Animals categorize, and category boundaries are not predicted by receptor distances.
- **Polarization and ultraviolet-specific channels.** Many invertebrates have dedicated polarization-sensitive regions whose signals are not part of the colour space at all.
- **Receptor number beyond four.** Species with many photoreceptor classes, mantis shrimp being the standard example, do not use them as the axes of a high-dimensional colour space; behavioural discrimination is coarse, which is direct evidence that receptor count does not determine discrimination.

## Hearing

The auditory periphery is modelled as a bank of bandpass filters with centre frequencies spaced on a cochlear frequency scale, followed by half-wave rectification, compression and adaptation. Gammatone filters are the standard linear approximation; nonlinear models add level-dependent gain and two-tone suppression, which matter for masking predictions and not for first-order questions about what frequencies are audible.

```python
import jax
import jax.numpy as jnp


def erb_space(low_hz, high_hz, n):
    """Centre frequencies on the equivalent rectangular bandwidth scale.

    Filter spacing follows the cochlea's own frequency resolution rather than a
    linear or logarithmic grid. The coefficients here are the human-derived
    values; species with different cochlear mechanics need their own, and using
    the human scale for a bat or a mouse misplaces every filter.
    """
    ear_q, min_bw = 9.26449, 24.7
    return -(ear_q * min_bw) + jnp.exp(
        jnp.linspace(0, n - 1, n) * (-jnp.log(high_hz + ear_q * min_bw)
                                     + jnp.log(low_hz + ear_q * min_bw)) / (n - 1)
    ) * (high_hz + ear_q * min_bw)


def gammatone_bank(signal, fs, centre_freqs, order: int = 4):
    """Gammatone filterbank by frequency-domain multiplication.

    The gammatone's transfer function has a closed form, so applying the bank as
    a product in the frequency domain avoids cascading four biquads per channel
    and is exact up to the FFT length. Output is (n_channels, n_samples).
    """
    n = signal.shape[-1]
    freqs = jnp.fft.rfftfreq(n, d=1.0 / fs)
    bw = 1.019 * 24.7 * (4.37 * centre_freqs / 1000.0 + 1.0)
    b = 2.0 * jnp.pi * bw[:, None]
    w = 2.0 * jnp.pi * freqs[None, :]
    wc = 2.0 * jnp.pi * centre_freqs[:, None]
    h = (b ** order) / ((b + 1j * (w - wc)) ** order)
    return jnp.fft.irfft(jnp.fft.rfft(signal) * h, n=n, axis=-1)


def envelope(bank_out, fs, cutoff_hz: float = 500.0):
    """Half-wave rectify, compress and low-pass to an auditory-nerve envelope.

    The cube-root compression stands in for outer-hair-cell nonlinearity, and
    the low-pass sets the upper limit of envelope following, which is what
    determines whether an amplitude modulation is represented at all.
    """
    rect = jnp.clip(bank_out, 0.0) ** (1.0 / 3.0)
    n = rect.shape[-1]
    freqs = jnp.fft.rfftfreq(n, d=1.0 / fs)
    lp = 1.0 / (1.0 + (freqs / cutoff_hz) ** 4)
    return jnp.fft.irfft(jnp.fft.rfft(rect, axis=-1) * lp, n=n, axis=-1)


auditory_front_end = jax.jit(
    lambda x, fs, cf: envelope(gammatone_bank(x, fs, cf), fs),
    static_argnums=(1,))
```

The ecological questions this front end answers are audibility and masking: whether a signal exceeds threshold in the channels where it has energy, given the background in those channels. Active space — the distance over which a signal remains detectable given attenuation, scattering and ambient noise — follows from the same calculation and is the main quantitative tool in acoustic communication. The use of this machinery in comparative work requires species-specific filter bandwidths and thresholds, and the practice of substituting human values where those are unmeasured is common and wrong.

## Olfaction

### Mapping structure to percept

Olfaction has no low-dimensional physical axis corresponding to wavelength or frequency, and structurally similar molecules can smell different while structurally distant ones smell alike. The best-validated mapping to date trains a message-passing graph neural network on about 5,000 molecules carrying 138 odour labels from two flavour-and-fragrance databases, and uses the penultimate layer as a principal odour map (Lee, Mayhew et al., *Science* 2023; preprint bioRxiv 10.1101/2022.09.01.504602). The architecture itself is covered elsewhere (Ch. 158, Ch. 155).

The validation is what makes it usable. Against a prospective set of novel odorants rated by a trained panel of at least fifteen people on a 55-word lexicon, with panel test-retest correlation of 0.80, the model's predicted profile matched the panel mean more closely than the median panelist did for 53% of molecules, against 41% for a fingerprint-based random forest trained on the same data; cross-validated label prediction reached AUROC 0.89. Distances in the map correlated with perceptual distances at R = 0.73, against R = −0.12 for a structural fingerprint map. The model was within the human range for every label except musk, which spans at least five unrelated structural classes, and surpassed the median panelist for 32 of 55 labels.

Three of the authors' own caveats bear directly on experimental use. The map does not include concentration, so it predicts detection thresholds but not suprathreshold intensity. It does not extend to chemical motifs absent from training, which the authors illustrate with macrocyclic musks. And odorous contamination is pervasive: of fifty validation stimuli subjected to gas-chromatography-olfactometry quality control, the nominal compound caused the odour in twelve, nominal compound and contaminants both contributed in sixteen, contaminants caused the odour in eighteen, and four were undetermined. Any olfactory experiment using commodity chemicals without this control is reporting the smell of an unknown mixture.

This is human psychophysics. Transferring it to another species requires that species' receptor repertoire, which is the subject of the next section.

### Receptor spaces and natural odour statistics

The animal-side programme works from receptors rather than descriptors. Each odorant activates a subset of receptors, and the perceptual question is what metric on that activation pattern predicts behaviour. Recent work derives a low-dimensional receptor space in which perceptual relationships become tractable, having been obscured by the high dimensionality of the raw combinatorial code (bioRxiv preprint 10.64898/2026.12.05.771605), and complementary work learns receptor-anchored representations by metric learning against perceptual consistency where receptor affinity measurements are scarce (bioRxiv preprint 10.64898/2026.05.08.723701).

The ecological constraint is that the relevant stimulus distribution is the animal's own. Across drosophilid species, the natural statistics of host odours predict species-specific olfactory behaviour, which is the strongest available evidence that receptor repertoires are tuned to an odour environment rather than to a general chemical space (bioRxiv preprint 10.64898/2026.03.27.714575). For any engineering question about changing a receptor repertoire, this is the operative result: the consequence of adding or removing a receptor depends on the odour distribution the animal will encounter.

## Electroreception and mechanoreception

Weakly electric fish generate an electric organ discharge and sense its distortion by nearby objects, giving an active sense whose forward model is tractable: the electric image on the skin is computable from the discharge geometry and the conductivity of the object and water. This is the clearest case in sensory ecology where the stimulus the animal receives can be simulated from first principles, which is why the jamming avoidance response became the first vertebrate behaviour whose neural computation was specified completely, down to the comparison of amplitude and phase differences across the body surface that determines the direction of frequency shift.

Passive electroreception in sharks, rays and monotremes detects the bioelectric fields of prey, with thresholds low enough that the relevant noise sources are environmental rather than receptor-limited. Mechanoreception spans the lateral line's measurement of flow and pressure gradients, insect filiform hairs responding to air movement at thermal-noise limits, and arachnid slit sensilla measuring cuticular strain. In each the receptor is a mechanical filter, so the response is determined jointly by the mechanics and the transduction, and modelling only the latter misses most of the tuning.

## From perceptual models to predicted behaviour

A perceptual model becomes a behavioural prediction through a decision rule. Signal detection theory supplies the minimal one: the animal compares an internal response to a criterion, and performance is set by the separation of signal and noise distributions in units of their standard deviation, with the criterion shifting under changes in prior probability and payoff. Discriminability and bias are therefore separable, and a change in behaviour that reflects a criterion shift is routinely misreported as a change in sensitivity.

Three extensions carry most of the ecological work. Generalization gradients describe how a response trained to one stimulus falls off with distance in perceptual space, and are the main method for inferring that space from behaviour; psychological scaling of behavioural choices recovers a perceptual geometry without assuming a receptor model, which is how categorization in pigeons has been dissected (psyArXiv preprint `6dyvr`). Multisensory integration combines channels with weights set by their relative reliability, and normative and network models of that combination converge on reliability weighting as the baseline against which animal behaviour is measured (arXiv:2611.32829). And foraging and mate-choice models convert discriminability into a decision about whether discrimination is worth making, which is why animals frequently fail to discriminate stimuli their receptors resolve.

## Designing stimuli

Experimental stimuli must be specified in the animal's perceptual coordinates, and the computations above make that possible.

**Metamers.** Two spectra with identical quantum catches in every receptor class are indistinguishable by the chromatic mechanism, whatever they look like to the experimenter. Constructing them is the strongest control available: a behavioural difference between a pair of metamers implicates a channel outside the modelled receptor set. The same construction exists in olfaction, where measured perceptual distance has been used to build olfactory metamers (Ravia et al., *Nature* 2020).

**Calibrated displays and playback.** A screen designed for human trichromacy cannot in general produce a specified quantum catch in a non-human receptor set, especially where the animal has an ultraviolet receptor. Either the display's primaries must be characterized and the achievable gamut computed in receptor space, or physical stimuli must be used. Audio playback has the analogous problem above the transducer's usable range.

**Equating along the irrelevant dimension.** A discrimination experiment on colour must equate achromatic contrast, and one on intensity must equate chromaticity, or the animal will solve the task on the uncontrolled dimension. This is the most common design failure in the literature.

**Closed-loop stimulation.** Where the stimulus depends on the animal's own movement, open-loop playback is a different stimulus from the natural one, and the difference is not small (Ch. 557).

## Engineering the sensory periphery

Sensory systems are among the more tractable engineering targets, because the periphery is modular and the consequences are computable.

Opsin spectral tuning is determined by a small number of residues in the retinal binding pocket, and substitutions that shift peak sensitivity are known across vertebrate and invertebrate pigments. A shift can be propagated through the quantum-catch and discriminability calculation above to predict which stimulus pairs become discriminable and which become confusable — a rare case where a predicted behavioural consequence follows from a coding change with no free parameters. The same applies, with far more uncertainty, to adding or deleting olfactory or gustatory receptors, where the response spectrum of the new receptor must be measured rather than predicted.

Two limits recur. First, peripheral change does not guarantee central use: a new receptor class provides information only if downstream circuitry forms a comparison involving it, and the evidence from receptor-rich species is that extra channels are frequently not used for fine discrimination. Second, sensory systems are developmentally and ecologically coupled to the rest of the animal — photoreceptor complement to activity pattern and habitat, olfactory repertoire to diet — so a sensory modification changes the match between the animal and its environment, which is a fitness question rather than a coding one (Ch. 563).
