# Chapter 579 - Synthetic Morphogenesis

- [The differential-diffusion constraint](#the-differential-diffusion-constraint)
- [Decoupling transport from logic](#decoupling-transport-from-logic)
- [Juxtacrine activation with paracrine inhibition](#juxtacrine-activation-with-paracrine-inhibition)
- [Interfacing with a developing tissue](#interfacing-with-a-developing-tissue)
- [Self-organization that arrives at the wrong structure](#self-organization-that-arrives-at-the-wrong-structure)
- [The design-build-test loop is a clone screen](#the-design-build-test-loop-is-a-clone-screen)
- [What has and has not been shown](#what-has-and-has-not-been-shown)

Reaction-diffusion as an explanation of natural patterning, and the parameter problem that comes with it, is Ch. 288. Synthetic morphogenesis inverts the question: rather than fitting a circuit to an observed pattern, build a circuit from characterized parts and ask whether it patterns. The payoff is that every parameter is set by the designer rather than inferred, which turns a question about model identifiability into a question about engineering. The cost is that a circuit sufficient for patterning in culture is not evidence that the natural system works the same way.

Synthetic receptors, circuit topologies, orthogonality and model-guided tuning are developed in Track F — Ch. 350 for receptor design, Ch. 351 for receptor circuits and feedback, Ch. 328 through Ch. 334 for circuit construction and characterization, Ch. 353 for multicellular consortia and Ch. 354 for synthetic development. This chapter covers what is specific to patterning: the architectural constraint that has limited mammalian implementations, the two ways it was removed, how the resulting patterns are measured, and why the clone library is the parameter search.

## The differential-diffusion constraint

The classical local-activation, long-range-inhibition circuit requires the inhibitor to diffuse substantially faster than the activator (Turing, *Philos. Trans. R. Soc. Lond.* 1952; Gierer and Meinhardt, *Kybernetik* 1972). In mammalian cells this is the binding constraint: engineered components rarely come in pairs with the required diffusivity ratio, and the earlier routes around it each gave up something. Harnessing stochasticity rather than a deterministic instability produced stochastic Turing patterns in bacteria (Karig et al., *PNAS* 2018). Building three-component circuits worked in prokaryotes but not compactly. And co-opting the naturally differentially diffusing Nodal/Lefty pair in mammalian cells (Sekine, Shibata and Ebisuya, *Nat. Commun.* 2018) ties the circuit to those molecules, because the same diffusible species both carries spatial information and implements the activation-inhibition logic — transport and computation are entangled.

Two 2026 preprints remove the constraint by different means, and the contrast between them is the useful content.

## Decoupling transport from logic

Wang, Du, Linton and Elowitz built mammalian circuits in which extracellular signals carry spatial information while activator or inhibitor roles are assigned by intracellular wiring (2026, bioRxiv 10.64898/2026.11.01.763437). The design grammar needs two communication channels of different effective range plus one intracellular computation module: the shorter-range signal drives production of both signals, giving local positive feedback; the longer-range signal activates an inhibitory module that suppresses the local activation branch.

Three channels were characterized in quasi-one-dimensional sender–receiver assays. SNIPR–EGFRvIII juxtacrine signalling was restricted to cells in direct contact with senders, an operationally near-zero range. Fitting the time-lapse gradient dynamics gave effective signalling-spread coefficients of 1.65 µm²/s for BMP4 and 10.03 µm²/s for Activin. These are reporter-derived: they integrate transport with downstream response kinetics and are not molecular diffusivities, which matters when they are used as the $D$ in a model.

Circuit 1 uses BMP4 as the short-range activator — BMP4 signalling drives a BMP-responsive element that produces both BMP4 and Activin — with Activin closing the inhibitory loop through an Activin-responsive Smad6 module that suppresses BMP signalling. Circuit 2 inverts BMP4's role: SNIPR activation drives both its EGFRvIII ligand and BMP4, and BMP4 then drives a synthetic microRNA that represses EGFRvIII. The same molecule is the activator in one circuit and the inhibitor in the other, so activator and inhibitor identity is a property of circuit topology rather than of the morphogen.

Both circuits self-organized reporter patterns in confluent monolayers from initially suppressed states, with the design prediction on spacing confirmed. By the dominant FFT-peak centroid, Circuit 1 produced a characteristic spacing of 546.8 ± 54.9 µm and Circuit 2 of 319.3 ± 15.3 µm, a 1.7-fold difference consistent with replacing a diffusible activator by a contact-dependent one; three alternative estimators gave the same qualitative conclusion. Three independent checks establish the mechanism rather than the phenotype. Blocking Activin with saturating A83-01 converts Circuit 1 to self-activation only and produces spatially uniform activation. Sorted patterning cells reset their reporter states and re-formed patterns after replating, so the high and low states are not heritable cell-autonomous states. And event-based superposition, aligning sub-images on active-domain centres detected by a Laplacian-of-Gaussian filter, showed narrow activator enrichment with broader inhibitor enrichment, with shuffled coordinates abolishing the structure.

The sender-cell perturbation is the strongest test. In the lattice-ODE model, constitutive BMP4 senders raised the local activation response to a peak around three times the field mean, decaying to baseline within 200–300 µm, while Activin senders depressed it over a similar length scale. Co-culturing patterning cells with sparse constitutive senders reproduced both profiles: BMP4 senders attracted active domains, Activin senders repelled them, and shuffled sender coordinates gave flat radial profiles.

## Juxtacrine activation with paracrine inhibition

Swedlund, Danan and colleagues in the Morsut lab removed the same constraint structurally (2026, bioRxiv 10.64898/2026.05.24.727552). In their JAPI architecture — juxtacrine activation with paracrine inhibition — the activator does not diffuse at all but propagates by contact relay, activating its neighbours. The activator diffusion coefficient in the linear stability operator is replaced by a juxtacrine coupling kernel; the operator keeps its $2 \times 2$ structure, admits Turing-type instabilities, and reaches the same patterning regimes with one fewer free parameter.

The implementation is a single anti-GFP synNotch receptor driving both its own GFP ligand and a secreted anti-GFP nanobody dimer that blocks ligand binding, in L929 mouse fibroblasts — two effectors on one transcriptional channel, the most compact engineered reaction-diffusion circuit reported. Without the inhibitor branch, spontaneous activation propagates as expanding waves until the plate is uniformly active; with it, activation resolves into discrete finite domains. Clonal lines grown from single FACS-isolated cells still patterned, so symmetry breaking requires no pre-existing cellular or genetic heterogeneity. An analogous circuit built from anti-mCherry parts patterned too, which attributes the behaviour to the architecture rather than to a molecular pair.

Two quantitative predictions of the proposed arrest mechanism were tested directly. Sorting cells by an inhibitor-linked fluorescent reporter into low, medium and high producers reduced mean equivalent domain diameter from about 150 µm to about 50 µm as inhibitor production rose. Fusing the Finger 1 domain of Nodal to the nanobody dimer — the same domain that slows Nodal — shortened the inhibitor's reach in a localized secretion assay and reduced mean domain diameter from about 80 µm to about 50 µm. Both dependencies were reproduced by parameterized two-dimensional simulations. In spheroids grown from roughly 500 cells, where the geometry is small relative to the inhibitor diffusion length, a single activated and inhibited region formed reproducibly, as the arrest mechanism predicts: the halo of the first domain reaches every other cell before an independent nucleation event can occur.

The regime matters for anyone comparing these systems to theory. The observed patterns are irregular and non-periodic, and the authors locate them in a region of parameter space that linear stability analysis classifies as stable. Their proposed mechanism is not a diffusion-driven instability but stochastic nucleation of finite-amplitude perturbations that propagate and arrest once boundary inhibitor crosses a critical level, and they note the derivation is architecture-agnostic, so the arrest applies to this class of circuits rather than to JAPI specifically. Domain size responds to the production parameters specifically when activation is more cooperative than inhibition, which their implementation satisfies with Hill coefficients of roughly 10 and 4.

Multiplexing two orthogonal circuits — GFP and mCherry ligands, anti-GFP and anti-mCherry inhibitors, distinct transcriptional effectors — produces four cell states rather than two, and the spatial relationship between the two patterns is tunable from two directions: co-initiation gives positive cross-correlation without genetic change, and engineered cross-inhibition gives negative short-range cross-correlation from a homogeneous start, against the near-zero cross-correlation of independent circuits. Across a lentiviral library, 251 clones were screened and 85 characterized; the paper's Results give 17 unique genotypes from 25 successfully genotyped clones while its Methods give 16 different genotypes from the same 25, so the exact count is unsettled in the source. Cross-inhibition strength correlated negatively with pattern overlap across the library, in both uni- and bi-directional configurations and across overlap metrics.

## Interfacing with a developing tissue

The same circuit was functionalized to secrete Wnt3a from activated clusters, under the promoter already driving the ligand and inhibitor, and placed under embryonic chicken epidermis in a classical recombination assay in which dissociated dermal mesenchyme is replaced by engineered fibroblasts. Feather bud patterning is itself a reaction-diffusion system with Wnt as short-range activator and Bmp and Dkk as long-range inhibitors, making it a natural interface.

The result is worth stating at the strength the data support. Across three conditions — JAPI without Wnt3a, patterned Wnt3a, and constitutive Wnt3a — the epidermis produced regular ridges in all three, with a trend of decreasing ridge area and connectivity as Wnt3a production increased and subtle differences in ridge spatial frequency by Fourier analysis. The authors describe the alteration as qualitative. The unexpected finding ran the other way: GFP distribution in the engineered fibroblast layer reorganized into a more regular pattern aligned with the overlying ridges in all three conditions, including the control with no Wnt3a output. Co-culture with the tissue reorganizes the engineered layer, so the interface is bidirectional and the engineered pattern is not an independent variable once the tissue is present.

## Self-organization that arrives at the wrong structure

Differential adhesion is the other major route to multicellular form, and it has a failure mode that circuit design has to work around. Pelc, McKeithan and colleagues examined the simplest target — a core-shell configuration, one cell type as a central core inside a shell of another — for which first principles give the core-shell arrangement as the minimum-energy structure when one type self-adheres more strongly (2025, bioRxiv 10.1101/2025.10.23.684104).

In a cellular-Potts model with fixed, constitutive adhesion, 89 of 100 realizations converged to a higher-energy structure with multiple cores, median 2 and mean 2.36 ± 0.70. Gradually inducing adhesion instead gave single cores in 60 of 100 realizations against 11 of 100 for the constitutive system. A coarser stochastic cluster model, in which high-adhesion clusters random-walk with speed decaying as a power law in radius, $s \propto r^{-x}$, localizes the cause: for $x < 1$ both systems reach a single core, and as $x$ grows the constitutive system stabilizes at substantially higher core counts, because clusters nucleate in several regions and move too slowly to merge. Sweeping the activation interval $k$ interpolates continuously between the two, reducing to constitutive behaviour at $k = 0$.

The experiment used synNotch to make adhesion inducible: sender cells presenting CD19, receiver cells carrying anti-CD19 synNotch with E-cadherin and GFP under its response element, in L929 fibroblasts that do not self-organize on their own. Over 21 h across cell numbers of 300 and 900 and five cell-type ratios with four replicates, the induced system gave a median of 1 core, mean 1.45 ± 0.97, with 30 of 40 trials single-core, against a median of 3 and mean 5.8 ± 4.85 with 6 of 40 single-core for the constitutive system. The induced system stabilized after 5.8 ± 3.3 h against 1.9 ± 0.8 h, and reached a lower mean distance from the centre of mass, 67.4 ± 31.7 µm against 108.8 ± 38.4 µm. The constitutive system got worse with more cells and better with a higher core fraction, matching the model.

The design lesson is that strong constitutive interaction is exactly what traps the system: it is needed to hold the final structure together and it prevents the structure from being reached. Coupling adhesion to contact signalling transforms the energy landscape gradually from flat to rugged rather than presenting a rugged landscape from the start. The stated limits are narrow — one target structure, two cell types, spherical symmetry, and synthetic circuits isolated from mechanical constraints, external gradients and surrounding tissue.

## The design-build-test loop is a clone screen

In all three systems the parameter search is the cell-line screen, and this is a structural feature rather than an inconvenience. Synthetic patterning occurs only within a restricted range of relative activation and inhibition strengths, and random genomic integration varies transgene copy number and integration site across clones, so a clonal library samples the parameter space that cannot be dialled directly.

The Elowitz circuits were introduced sequentially by piggyBac transposition, yielding roughly 300 full-circuit monoclonal lines after the second integration; a pre-screen on reporter detectability and balance — excluding clones with high mCherry and low mCitrine or the reverse — left 13 clones evaluated under standardized conditions. The pre-screen criterion matters for interpretation: it selects for both branches being functional, not for the presence or quality of spatial patterns, so the clones analysed represent independent implementations within the relevant expression regime rather than cherry-picked strong patterners. In the JAPI system, distinct clonal lines started from the same inactive state produced patterns ranging from small isolated domains to large labyrinthine connected fields, and within about 20 clones the activated fraction correlated inversely with the inhibitor reporter, which is how the production-rate dependence was established before being tested by bulk sorting.

What a screen cannot do is make the circuit precise. In the Elowitz lattice-ODE model, including a representative level of cell-to-cell expression heterogeneity reproduced the irregular features of the experimental patterns, preserving the dominant spatial scale while eroding long-range positional order; noise-free simulations did not. Transcriptional heterogeneity alone is therefore sufficient to explain why synthetic LALI systems produce a characteristic wavelength without the long-range order of deterministic Turing patterns, which implies that the order seen in natural patterning needs error-correcting mechanisms beyond the core circuit. The same heterogeneity also broadened the pattern-forming regime in the model, consistent with the bacterial stochastic Turing result, so noise is not simply a defect to be engineered away.

```python
# Lattice-ODE simulation of a local-activation, long-range-inhibition circuit
# with cell-to-cell expression heterogeneity, plus the two measurements used to
# characterize the resulting patterns: the radially averaged autocorrelation and
# the FFT-centroid spacing estimate. The point of the heterogeneity term is that
# it is what makes simulated patterns resemble experimental ones -- a noise-free
# run of the same circuit overstates long-range order.
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def _laplacian(f):
    """Five-point Laplacian with periodic wrap, in units of lattice spacing."""
    return (
        jnp.roll(f, 1, 0) + jnp.roll(f, -1, 0) + jnp.roll(f, 1, 1) + jnp.roll(f, -1, 1)
        - 4.0 * f
    )


def turing_unstable(beta, k_a, k_i, n_a, n_i, deg, d_a, d_i, a_star):
    """Check the two conditions at the homogeneous steady state a = i = a_star:
    the state must be stable without diffusion, and unstable with it. Both Hill
    functions are evaluated at their own half-point, where h'(k) = n / (4k).

    Running a 40,000-step simulation to discover that the parameters are outside
    the Turing regime is the standard way to waste an afternoon; this is two
    lines of algebra that answers the same question."""
    h_a, h_i = 0.5, 0.5
    dha, dhi = n_a / (4.0 * k_a), n_i / (4.0 * k_i)
    f_a = beta * dha * (1.0 - h_i) - deg  # d(drive)/da minus activator decay
    f_i = -beta * h_a * dhi
    g_a = beta * dha * (1.0 - h_i)
    g_i = f_i - deg
    trace, det = f_a + g_i, f_a * g_i - f_i * g_a
    diff_term = d_i * f_a + d_a * g_i
    return {
        "stable_without_diffusion": bool(trace < 0 and det > 0),
        "unstable_with_diffusion": bool(
            diff_term > 2.0 * jnp.sqrt(jnp.clip(d_a * d_i * det, 0.0))
        ),
        "trace": trace,
        "det": det,
    }


def simulate_lali(key, n=96, steps=40_000, dt=0.004, d_a=1.0, d_i=25.0,
                  k_a=1.5, k_i=1.5, n_a=4.0, n_i=2.0, deg=1.0, beta0=5.8,
                  basal=0.05, cv=0.0, seed_frac=0.1):
    """Activator a drives production of both species; inhibitor i suppresses the
    activation branch. d_i / d_a is the differential-diffusion ratio a classical
    circuit needs; setting d_a to zero and coupling a to its neighbours only
    through the kernel below gives the juxtacrine-activation variant, which
    patterns without that ratio.

    The field starts suppressed with a sparse set of activated cells rather than
    as a near-uniform state, because these circuits are observed to nucleate from
    sparse activation events and the irregular regime is reached that way and not
    from an infinitesimal perturbation of the homogeneous state.

    cv is the coefficient of variation of per-cell maximal production rates,
    held fixed over the run because expression heterogeneity is a property of
    the clone, not a fluctuating input."""
    k_init, k_het = jax.random.split(key)
    nucleated = jax.random.uniform(k_init, (n, n)) < seed_frac
    a = jnp.where(nucleated, 2.0 * k_a, basal)
    i = jnp.zeros((n, n))

    # Per-cell production scale, lognormal with the requested CV and unit mean.
    sigma = jnp.sqrt(jnp.log1p(cv**2))
    beta = beta0 * jnp.exp(sigma * jax.random.normal(k_het, (n, n)) - 0.5 * sigma**2)

    def hill(x, k, h):
        xh = jnp.clip(x, 0.0) ** h
        return xh / (k**h + xh)

    def step(state, _):
        a, i = state
        # Local activation gated by long-range inhibition: the inhibitor acts on
        # the activation branch, not on the activator's decay, which is what makes
        # the two branches separately tunable.
        drive = beta * hill(a, k_a, n_a) * (1.0 - hill(i, k_i, n_i)) + basal
        da = drive - deg * a + d_a * _laplacian(a)
        di = drive - deg * i + d_i * _laplacian(i)
        a2 = jnp.clip(a + dt * da, 0.0)
        i2 = jnp.clip(i + dt * di, 0.0)
        return (a2, i2), None

    (a, i), _ = jax.lax.scan(step, (a, i), None, length=steps)
    return a, i


def _radial_profile(img2d):
    """Average a 2D field over rings of integer radius about its centre."""
    n = img2d.shape[0]
    y, x = jnp.mgrid[0:n, 0:n] - n // 2
    r = jnp.round(jnp.sqrt(x**2 + y**2)).astype(int)
    nbins = n // 2
    sums = jnp.zeros(nbins).at[jnp.clip(r, 0, nbins - 1)].add(img2d)
    counts = jnp.zeros(nbins).at[jnp.clip(r, 0, nbins - 1)].add(1.0)
    return sums / jnp.clip(counts, 1.0)


def pattern_spacing(field, pixel_um=1.0):
    """Radially averaged autocorrelation and the FFT-centroid spacing estimate.

    The centroid of the dominant non-zero-frequency peak is the primary
    estimator because the off-centre autocorrelation peak of a stochastically
    nucleated pattern is weak; both are reported because agreement between them
    is the evidence that a characteristic scale exists at all."""
    f = field - field.mean()
    power = jnp.abs(jnp.fft.fftshift(jnp.fft.fft2(f))) ** 2

    # Autocorrelation by Wiener-Khinchin, normalized to 1 at zero lag.
    acf = jnp.real(jnp.fft.fftshift(jnp.fft.ifft2(jnp.abs(jnp.fft.fft2(f)) ** 2)))
    acf = acf / acf.max()

    radial_power = _radial_profile(power)
    n = field.shape[0]
    freq = jnp.arange(radial_power.shape[0]) / (n * pixel_um)

    # Exclude the DC bin, then take the centroid of the band around the peak.
    p = radial_power.at[0].set(0.0)
    peak = jnp.argmax(p)
    lo, hi = jnp.maximum(peak - 3, 1), peak + 4
    mask = (jnp.arange(p.shape[0]) >= lo) & (jnp.arange(p.shape[0]) < hi)
    w = jnp.where(mask, p, 0.0)
    f_centroid = jnp.sum(w * freq) / jnp.clip(jnp.sum(w), 1e-30)

    return {
        "acf_radial": _radial_profile(acf),
        "spacing_um": jnp.where(f_centroid > 0, 1.0 / f_centroid, jnp.inf),
        "peak_freq": freq[peak],
    }
```

## What has and has not been shown

A compact circuit of characterized mammalian parts is sufficient to produce spatial patterns with a designed characteristic scale from a homogeneous population, and the scale moves as the design predicts when the activator's range, the inhibitor's production rate or the inhibitor's reach is changed. Activator and inhibitor roles are assignable by wiring rather than fixed by molecular identity, and the differential-diffusion requirement can be removed either by decoupling transport from logic or by replacing diffusion with contact relay.

What has not been shown is long-range order, and both groups say so. Patterns have a dominant spacing with limited positional order, and in at least one case the regime is not a diffusion-driven instability at all but stochastic nucleation and arrest in a parameter region that linear stability calls stable. Closed culture is a further limit: secreted factors accumulate, reducing spatial heterogeneity and saturating responses over time, so active clearance by cell engineering or microfluidic perfusion is a prerequisite for anything long-running. And a pattern is only useful if downstream circuitry can read it, which does not require a steady state — only interpretable spatial information within a finite window, locked in afterwards by a multistability circuit of the MultiFate kind (Zhu et al., *Science* 2022). The repertoire of bio-orthogonal diffusible signals remains the limiting resource for building anything with more than two channels.
