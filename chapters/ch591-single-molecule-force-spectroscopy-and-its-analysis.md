# Chapter 591 - Single-Molecule Force Spectroscopy and Its Analysis

- [Instruments](#instruments)
  - [Calibration](#calibration)
- [Force-extension curves](#force-extension-curves)
- [Equilibrium hopping](#equilibrium-hopping)
- [Rupture under a force ramp](#rupture-under-a-force-ramp)
  - [Reading a spectrum with curvature](#reading-a-spectrum-with-curvature)
  - [Checks that need no model](#checks-that-need-no-model)
- [Instrument and linker](#instrument-and-linker)
  - [Simulation-based inference](#simulation-based-inference)
- [Extrapolation to zero force](#extrapolation-to-zero-force)
- [Use in engineering](#use-in-engineering)

Force spectroscopy holds a molecule by two handles, pulls, and records extension, force or time to rupture. It reaches quantities that ensemble methods average away: the order in which domains unfold, the size of a motor's step, the lifetime of a bond under load. What it records is the behaviour of a molecule, its linkers and an instrument in series, at finite bandwidth. The analysis has to remove the last two before the first can be interpreted, and the parameters of most interest, the unloaded rate and the barrier, lie outside the range of force where data are taken. The rate theories and the nonequilibrium work estimators are introduced in Ch. 239 and Appendix A. This chapter concerns their use on data.

## Instruments

| Method | Control variable | Typical use | Characteristic limitation |
|---|---|---|---|
| Optical tweezers | Position of a soft trap; force by feedback | Motors, hairpins, protein folding | Bead response time, heating and photodamage |
| Magnetic tweezers | Force, inherently constant; torque | Supercoiling, slow kinetics, many beads in parallel | Extension resolution at low force |
| Atomic force microscopy (AFM) | Position of a cantilever | Strong bonds, polyprotein unfolding, cell surfaces | Stiff probe, drift, nonspecific adhesion |
| Acoustic and centrifuge force spectroscopy | Force on thousands of beads at once | Bond lifetime distributions, screening | Bead-to-bead force variation |
| Flow stretching | Drag | Long DNA, enzymes on DNA | Force estimated and not measured |

Probe stiffness $k$ sets the force noise. Over the full bandwidth thermal fluctuations give $\sigma_F=\sqrt{k_BT\,k}$, so a trap of 0.1 pN/nm has 0.6 pN and a cantilever of 10 pN/nm has 6 pN before filtering. Stiffness also sets the position noise, $\sigma_x=\sqrt{k_BT/k}$, in the opposite direction. No probe is best for both.

### Calibration

Every force carries the calibration error as a systematic. For a bead in a harmonic trap the one-sided power spectrum of position is Lorentzian,

$$S(\nu)=\frac{k_BT}{\pi^2\zeta(\nu_c^2+\nu^2)},\qquad k=2\pi\zeta\nu_c ,$$

and the corner frequency $\nu_c$ gives stiffness once the drag $\zeta$ is known. Three corrections matter: drag rises near a surface (Faxén's law), acquisition aliases and filters the spectrum, and the least-squares fit of an averaged spectrum is biased because its noise is proportional to its value. Cantilevers are calibrated by the thermal method with a mode-shape correction. Magnetic tweezers need no stiffness: transverse fluctuation of a tether of length $L$ gives $F=k_BTL/\langle\delta y^2\rangle$, provided the camera exposure is short against the bead's relaxation time.

An independent check costs little. The overstretching transition of torsionally unconstrained double-stranded DNA near 65 pN, or a hairpin of known unfolding force, places an absolute mark on the axis.

## Force-extension curves

A tether is a series of springs, so extensions add at common force: handles, the molecule, the probe. The analysis fits an extensible worm-like chain to double-stranded DNA handles and a second worm-like or freely jointed chain to the unfolded polypeptide or single strand (Ch. 232, Ch. 588). For an unfolding event the quantity of interest is the **contour length increment** $\Delta L_c$, which identifies how many residues were released:

$$\Delta L_c=n_{\rm res}\,l_{\rm res}-d_{\rm folded},$$

with $l_{\rm res}$ the contour length per residue and $d_{\rm folded}$ the distance between attachment points in the folded structure.

Persistence length and contour length are correlated in such fits, since both change extension at intermediate force. Handles should be characterized alone, their parameters fixed or given an informative prior, and only $\Delta L_c$ freed at the transition. A persistence length fitted per curve that varies from molecule to molecule is generally absorbing an offset error in extension or multiple tethers.

Good curves are selected before they are fitted, and the selection criteria are part of the result. A fingerprint domain or DNA segment of known signature, inserted in the construct, identifies single specific tethers objectively and replaces selection by eye.

## Equilibrium hopping

Held near the force at which two states are equally occupied, a molecule hops between them. Three analyses follow.

**Occupancy** gives free energy: $\Delta G(F)=-k_BT\ln(p_U/p_F)$, whose slope with force is the extension difference between states. Extrapolation to zero force requires the stretching energy of the unfolded chain and handles, $\int_0^F x(F')\,dF'$, and not merely $F\Delta x$.

**Kinetics** come from a hidden Markov model, with states emitting Gaussian extension around different means and transition rates estimated by maximum likelihood (Appendix A covers the Markov formalism). Thresholding at the midpoint is adequate only when the peaks are well separated and dwell times are long against the filter. Otherwise it counts noise crossings as transitions.

**Dead time.** Visits shorter than the resolution $\tau_d$ go unseen. For exponential dwells of rate $k$ the missed fraction is $1-e^{-k\tau_d}$, and each missed visit joins two dwells of the *other* state, so a fast process on one side biases the apparent rate on both. A cure is to fit the likelihood of the observed, censored process. A diagnostic is to refit after deliberately worsening the time resolution: rates that change have not converged.

The number of states is a model-selection problem on correlated data. Information criteria applied to filtered traces favour extra states, because filtering breaks the independence of samples. Counting states on a simulated two-state trace passed through the same filter calibrates the tendency.

## Rupture under a force ramp

With loading rate $r$ and force-dependent rate $k(F)$, survival obeys $\dot S=-k(F(t))S$, and rupture forces have density

$$p(F)=\frac{k(F)}{r}\exp\!\Big[-\frac1r\int_0^Fk(F')\,dF'\Big].$$

For Bell's rate, $k=k_0e^{Fx^\ddagger/k_BT}$, the most probable force is

$$F^*=\frac{k_BT}{x^\ddagger}\ln\frac{r\,x^\ddagger}{k_0k_BT},$$

the **Bell-Evans** line whose slope against $\ln r$ gives the distance to the transition state $x^\ddagger$ and whose intercept gives $k_0$ (Evans and Ritchie, *Biophys. J.* 1997). Rupture force is therefore a kinetic quantity. "The strength of the bond is 60 pN" is meaningless without a loading rate, and ranking two binders by mean rupture force at one rate can reverse at another.

Bell's assumption is that the transition state does not move. On a smooth landscape the barrier and the well approach each other as force rises, and the Dudko-Hummer-Szabo (DHS) rate accounts for this with the barrier height $\Delta G^\ddagger$ and a shape parameter $\nu$, equal to 1/2 for a harmonic well with a cusp barrier and 2/3 for a linear-cubic potential (Dudko et al., *Phys. Rev. Lett.* 2006). The program generates rupture forces from a DHS landscape and fits them by exact maximum likelihood with three models.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest

KT = 4.11                                        # pN nm

def rate(f, lk0, x, G, nu):
    """Dudko-Hummer-Szabo rate; nu = 1 reduces to Bell. f pN, x nm, G in kT."""
    b = np.clip(1 - nu * f * x / (G * KT), 1e-6, None)
    return np.exp(lk0 + (1 / nu - 1) * np.log(b) + G * (1 - b ** (1 / nu)))

GRID = np.linspace(0, 184, 4001)

def hazard(p, r, nu):
    k = rate(GRID, *p, nu)
    H = np.concatenate([[0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(GRID))]) / r
    return k, H

def nll(p, data, nu):
    """Exact likelihood of rupture forces: p(f) = k(f)/r * exp(-H(f))."""
    if p[1] <= 0 or p[2] <= 0: return 1e9
    total = 0.0
    for r, f in data:
        k, H = hazard(p, r, nu)
        total -= (np.log(np.interp(f, GRID, k) / r) - np.interp(f, GRID, H)).sum()
    return total

def fit(data, nu):
    start = [np.log(0.1), 0.3] + ([] if nu == 1 else [12.0])
    full = (lambda q: np.r_[q, 10.0]) if nu == 1 else (lambda q: q)
    s = minimize(lambda q: nll(full(q), data, nu), start, method="Nelder-Mead",
                 options=dict(maxiter=3000, xatol=1e-4, fatol=1e-3))
    return full(s.x), s.fun

TRUE = (np.log(0.01), 0.5, 15.0)                 # k0 = 0.01 /s, x = 0.5 nm, barrier 15 kT
rng = np.random.default_rng(1)
for window in ((1e1, 1e2, 1e3), (3e2, 3e3, 3e4)):
    data = [(r, np.interp(rng.exponential(size=300), hazard(TRUE, r, 2/3)[1], GRID)) for r in window]
    print("loading rates %g-%g pN/s, mean forces" % (window[0], window[-1]), [int(f.mean()) for _, f in data])
    for nu, name in ((1, "Bell"), (2/3, "DHS nu=2/3"), (1/2, "DHS nu=1/2")):
        p, L = fit(data, nu)
        ks = [kstest(f, lambda y, r=r: 1 - np.exp(-np.interp(y, GRID, hazard(p, r, nu)[1]))).pvalue for r, f in data]
        G = "" if nu == 1 else f"  G {p[2]:4.1f} kT"
        print(f"  {name:11s} k0 {np.exp(p[0]):.4f}/s  x {p[1]:.2f} nm{G}  -logL {L:.1f}  smallest KS p {min(ks):.2f}")
```

At ordinary loading rates the Bell fit returns an unloaded rate twice too high and a transition distance 22% too short, and a Kolmogorov-Smirnov test does not reject it at any of the three rates. Thirty-fold faster loading rejects the Bell model, but its $k_0$ is by then 8 times too high. **The direction of the error is systematic**: as force rises the true curve of $\ln k$ against $F$ flattens, a straight line fitted to its upper part is too shallow, and its intercept is too large.

The two DHS fits are the second lesson. The one with the wrong $\nu$ has the same likelihood to within one unit and returns a barrier 2 to 3 $k_BT$ higher. Data do not choose between the shapes, and the spread between them is an error that no confidence interval on either fit contains.

Both results agree with a systematic study. Fitting Bell's model to 2,000 synthetic events from a landscape with $\ln k_0=-5$ gave $-3.81$ while the histograms looked reasonable. The shape parameters 1/2 and 2/3 could not be distinguished, inferred barrier heights changed by up to about twofold with the assumed shape, and the model error exceeded the statistical one. Three parameters at most were recoverable, and maximum likelihood was the optimal estimator (Getfert et al., arXiv:0805.2849).

### Reading a spectrum with curvature

An upward bend in $F^*$ against $\ln r$ was long read as evidence for a second, inner barrier. It has at least three other origins.

- **A single barrier that moves**, as in the DHS model.
- **Rebinding at slow loading.** Below some rate the bond breaks and re-forms many times, and rupture occurs close to an equilibrium force that no longer depends on $r$. Friddle et al. (*PNAS* 2012) showed that a near-equilibrium regime joined to a kinetic one accounts for nonlinear spectra from ten literature systems without additional barriers, with $x^\ddagger$, $k_{\rm off}$ and the equilibrium force as parameters. That equilibrium force depends on probe stiffness, so the plateau belongs in part to the instrument.
- **Several bonds in parallel**, which share load and rebind.

A linear fit through the slow regime then produces a $k_0$ describing nothing.

### Checks that need no model

Dudko et al. (*PNAS* 2008) showed that a histogram at one loading rate converts directly to lifetime against force,

$$\tau(F)=\frac{\int_F^\infty p(F')\,dF'}{\dot F(F)\,p(F)} .$$

Curves from different loading rates must collapse onto one another and onto lifetimes measured at constant force. Failure to collapse shows that rupture is not governed by a single force-dependent rate, because of rebinding, heterogeneous bonds or a slow internal coordinate, and no parametric fit should proceed.

Constant-force measurement is the better design where the instrument allows it. Lifetime is read at the force of interest, nonexponential distributions are visible as such, and catch bonds (Ch. 239), whose lifetime rises with force over some range, are unmistakable. In ramp data a catch bond may appear only as a deficit of low-force ruptures.

## Instrument and linker

The loading rate at the bond is not trap speed times trap stiffness. It is $r=k_{\rm eff}v$, with $k_{\rm eff}$ the series stiffness of probe and linker, and a polymer linker stiffens as it stretches, so $r$ varies along the pull. The expression for $p(F)$ holds with $\dot F(F)$ measured from the slope before each rupture. Using the nominal rate shifts $k_0$ systematically.

The probe is also part of the dynamics. A bead tied to a molecule through a soft linker moves on a combined landscape, and its own diffusion may be slower than the molecule's. For DNA hairpins in optical tweezers, observed folding rates were about 20 to 30% below the intrinsic ones. Larger beads and *stiffer* linkers increased the error in rates, while stiffer linkers made reconstruction of the energy landscape easier (Neupane and Woodside, *Biophys. J.* 2016). There is thus no configuration optimal for everything, and a comparison of two molecules is safest at identical bead, handle and trap.

Extension is a projection. The measured coordinate need not be a good reaction coordinate, and states that differ in structure but not in length are indistinguishable. Direct tests are whether the distribution of transition-path times and the committor computed along extension behave as one-dimensional diffusion requires.

### Simulation-based inference

When the likelihood of molecule, linker and probe together is intractable, a simulator of all three can train a neural posterior estimator, which returns a joint posterior over molecular landscape, diffusion coefficients and linker stiffness from an observed trace (Dingeldein et al., arXiv:2209.10392). It treats the hidden molecular extension explicitly, and it reports degeneracy as a broad posterior where a point fit would hide it. The authors' review names misspecification of the simulator as the main difficulty (Dingeldein et al., arXiv:2410.15896): a network trained on harmonic linkers will return a confident posterior for data from a linker that is not harmonic. Posterior predictive checks on statistics not used in training, such as transition-path times, are the necessary control.

## Extrapolation to zero force

The unloaded rate is the quantity most often wanted, because it can be compared with solution kinetics and enters cell-scale models. It is also the least secure. The extrapolation is exponential in force, so an error of 0.1 nm in $x^\ddagger$ carried over 50 pN becomes a factor of $e^{1.2}\approx3.4$ in $k_0$. It assumes that the pathway followed at high force is the one followed at zero force, whereas force selects pathways, and unbinding along the pulling axis need not be the thermal route. And it inherits every systematic described above.

A defensible report does the following.

1. States geometry: attachment sites, linker, probe stiffness, loading rates measured at the bond, temperature.
2. Shows raw rupture-force or lifetime distributions at every condition, with the number of molecules as well as of events. Repeated pulls on one molecule are not independent samples of molecules.
3. Fits all conditions jointly by maximum likelihood, with at least two models, and gives the spread between models as an uncertainty.
4. Compares extrapolated $k_0$ with a bulk off-rate where one can be measured (Ch. 217). Disagreement is a finding about pathway or model and not a nuisance.
5. Restricts conclusions to the measured force range where no independent check exists.

## Use in engineering

Force response is a design target when a protein works under load: adhesion domains, cell-engager and receptor binders, extracellular-matrix materials, tension sensors. Three points carry over from the analysis.

*Affinity does not predict mechanical stability.* Equilibrium affinity depends on the depth of the well and lifetime under force on the distance to the transition state along the pulling axis. Two binders of equal $K_D$ can differ greatly in lifetime at 10 pN, and one binder can differ with itself when pulled from another terminus. Attachment geometry must match the application.

*Throughput limits learning.* Pulling assays yield tens to thousands of events per construct, against the libraries of $10^6$ or more that affinity selections handle (Ch. 135). Parallel bead-based methods narrow the gap. A practical scheme screens many variants for survival at one or two constant forces and reserves full spectra for the few that pass, and it avoids comparing variants on extrapolated $k_0$.

*Tension sensors inherit the calibration.* A fluorescence-based force sensor in cells is calibrated by these experiments, and its reading depends on loading rate, orientation and linker in the construct (Ch. 594).
