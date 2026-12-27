# Chapter 330 - Dynamic Circuits

- [Oscillators](#oscillators)
- [Pulse generators and incoherent feedforward loops](#pulse-generators-and-incoherent-feedforward-loops)
- [Band-pass detectors](#band-pass-detectors)
- [Population-level synchronization](#population-level-synchronization)
- [Why dynamics are harder than logic](#why-dynamics-are-harder-than-logic)

Circuit dynamics formalism — rate equations, stability, bifurcation, stochastic description — is Part XXIX (Ch. 247 onward). This chapter is about the genetic implementations, what they achieve, and which of their properties survive contact with a host.

## Oscillators

**The repressilator.** Three repressors in a cycle, each repressing the next. A ring of odd length with sufficient cooperativity and comparable time constants has no stable fixed point and oscillates. The original implementation (Elowitz and Leibler, *Nature* 2000) oscillated with a period of a few cell generations but with poor regularity: amplitude and period varied widely between cells and correlation was lost after a few cycles.

Potvin-Trottier et al. (*Nature* 2016) established what that irregularity was made of, in *E. coli* MC4100 derivatives with the repressilator on a low-copy pSC101 plasmid, imaged in a microfluidic trap at 5–8 minute intervals. Their intervention was almost entirely *subtractive* — removing features of the original implementation rather than adding control:

| Change | Period | Regularity |
|---|---|---|
| Original: high-copy ColE1 reporter plasmid, GFP-ASV | ~2.4 generations | amplitude relative SD 78% |
| Reporter moved onto the low-copy repressilator plasmid (YFP) | — | amplitude relative SD 36% |
| Reporter degradation tag altered to remove protease interference | ~5.5–5.7 generations | ~5.5 periods before accumulating half a period of drift |
| ssrA tags removed from the repressors, or Δ*clpXP* host | ~10 generations | lineage correlation ~0.1 |
| Plus a TetR "sponge" of P<sub>Ltet</sub> binding sites | ~14 generations | correlation ~0.5 after one period; phase drift ~14% CV per period |

The final circuit retained its ~14-generation period at 25, 30 and 37 °C and in conditioned stationary-phase medium, where the version retaining repressor degradation varied with condition. Most intermediate strains drifted 30–35% per period against ~14% for the final one, and the reported time to accumulate half a period of phase error is ~13 periods (≈179 generations) by one estimate and an average first-passage time of ~18 periods (≈240 generations) by another. Cells kept their own phase with no cell–cell coupling; synchronized liquid cultures held in exponential phase oscillated autonomously, and colonies showed ring-like expression patterns. The sponge's mechanism is quantified in the triple-reporter circuit: the TetR-dependent phase accounted for 27% of the period but 44% of its variance, and adding the decoy binding sites cut that variance almost fourfold.

The sources of irregularity this identifies, with the fix each received:

| Noise source | Mechanism | Fix used |
|---|---|---|
| Reporter load | a high-copy reporter plasmid competes for resources and titrates repressors | move the reporter onto the low-copy circuit plasmid |
| Protease queueing | ssrA-tagged repressors and reporter share ClpXP, coupling their decay | remove the repressor tags, or delete *clpXP* |
| Repressor number fluctuation at one node | the TetR phase contributed disproportionate variance | decoy operator array absorbing TetR fluctuations |
| Transcriptional leak | leaky promoters narrow the oscillation region | tighter operators, insulators |

The generalizable lesson: an oscillator's regularity was dominated by extrinsic and implementation noise rather than by intrinsic stochasticity of the designed topology, and the fixes were not in the design diagram at all.

**Relaxation oscillators.** A fast positive feedback plus a slow negative feedback gives a relaxation oscillator with much greater robustness: the positive loop makes transitions sharp, and the period is set mainly by the slow loop, so it is less sensitive to parameter variation than a ring oscillator. The dual-feedback architecture (an activator driving both itself and its repressor) gives tunable period and amplitude over a wide range and is the topology that produces robust oscillation across conditions.

```python
import jax, jax.numpy as jnp
import diffrax

def repressilator_rhs(t, y, args):
    """Three-repressor ring with leak and Hill repression."""
    alpha, alpha0, n, beta = args
    m, p = y[:3], y[3:]
    m_next = alpha / (1.0 + jnp.roll(p, 1) ** n) + alpha0 - m
    p_next = beta * (m - p)
    return jnp.concatenate([m_next, p_next])

def simulate_ring(alpha=216.0, alpha0=0.2, n=2.0, beta=5.0, t_end=200.0):
    y0 = jnp.array([1.0, 0.0, 0.0, 2.0, 1.0, 3.0])
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(repressilator_rhs), diffrax.Tsit5(),
        t0=0.0, t1=t_end, dt0=0.01, y0=y0,
        args=(alpha, alpha0, n, beta),
        stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-10),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, t_end, 4000)))
    return sol

def oscillation_metrics(ts, x, burn_in=0.4):
    """Period, amplitude and regularity from a trajectory."""
    import numpy as np
    i0 = int(len(ts) * burn_in)
    t, y = np.asarray(ts[i0:]), np.asarray(x[i0:])
    mean = y.mean()
    crossings = np.where((y[:-1] < mean) & (y[1:] >= mean))[0]
    if len(crossings) < 3:
        return dict(oscillates=False)
    periods = np.diff(t[crossings])
    peaks = [y[a:b].max() for a, b in zip(crossings, crossings[1:])]
    troughs = [y[a:b].min() for a, b in zip(crossings, crossings[1:])]
    return dict(oscillates=True,
                period_mean=float(periods.mean()),
                period_cv=float(periods.std() / periods.mean()),
                amplitude=float(np.mean(peaks) - np.mean(troughs)),
                amplitude_cv=float(np.std(peaks) / np.mean(peaks)))

def hopf_boundary(n_values=(1.5, 2.0, 2.5, 3.0), beta=5.0, alpha0=0.2):
    """Minimum alpha for oscillation as a function of cooperativity.

    For the symmetric ring, the Hopf condition is
    (alpha * n * p*^(n-1) / (1+p*^n)^2) > (1+beta)^2 / beta * 2/sqrt(3) ... 
    solved numerically here by bisection on simulated behaviour.
    """
    import numpy as np
    out = {}
    for n in n_values:
        lo, hi = 1.0, 2000.0
        for _ in range(28):
            mid = np.sqrt(lo * hi)
            sol = simulate_ring(alpha=mid, alpha0=alpha0, n=n, beta=beta)
            m = oscillation_metrics(sol.ts, sol.ys[:, 3])
            if m["oscillates"] and m.get("amplitude", 0) > 1e-2:
                hi = mid
            else:
                lo = mid
        out[n] = float(hi)
    return out
```

`hopf_boundary` returns the practically important quantity: the promoter strength needed for oscillation at a given cooperativity. It rises steeply as $n$ falls toward 1.5, which is why CRISPRi-based oscillators (with $n \approx 1$, Ch. 328) are difficult and why protein repressors with dimeric or tetrameric binding dominate oscillator designs.

## Pulse generators and incoherent feedforward loops

An incoherent feedforward loop (I1-FFL) has an input activating both the output and a repressor of the output, with the repression arriving later. The output rises, then falls as the repressor accumulates: a pulse.

Two properties make the I1-FFL one of the most useful motifs in circuit design:

**Fold-change detection.** For a suitable I1-FFL, the output trajectory depends on the *fold change* of the input rather than its absolute level. If input $u$ activates output $y$ and repressor $w$, with $y \propto u/w$ and $w \propto u$ at steady state, then a step from $u_0$ to $\lambda u_0$ produces the same response for any $u_0$ — the circuit is invariant to the input's scale. This is exactly the property a sensor needs if it must work across a wide range of absolute concentrations.

**Response acceleration and adaptation.** The pulse's peak arrives earlier than a simple activation's steady state, so the I1-FFL speeds up the response, and the subsequent fall is partial adaptation.

```python
def i1_ffl(t, y, args):
    """Incoherent type-1 feedforward loop: u -> y, u -> w -| y."""
    import jax.numpy as jnp
    beta_y, beta_w, K_w, n_w, alpha, u_fn = args
    yv, w = y
    u = u_fn(t)
    dy = beta_y * u / (1.0 + (w / K_w) ** n_w) - alpha * yv
    dw = beta_w * u - alpha * w
    return jnp.array([dy, dw])

def fold_change_test(fold=3.0, bases=(0.1, 1.0, 10.0)):
    """Check scale invariance: same trajectory for the same fold change."""
    import jax.numpy as jnp, diffrax, numpy as np
    traces = []
    for u0 in bases:
        u_fn = lambda t, u0=u0: jnp.where(t < 10.0, u0, fold * u0)
        args = (1.0, 1.0, 1.0, 2.0, 1.0, u_fn)
        y0 = jnp.array([u0 / (1 + (u0) ** 2), u0])        # pre-step steady state
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(i1_ffl), diffrax.Tsit5(), t0=0.0, t1=60.0,
            dt0=0.01, y0=y0, args=args,
            stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-10),
            saveat=diffrax.SaveAt(ts=jnp.linspace(0, 60, 600)))
        y = np.asarray(sol.ys[:, 0])
        traces.append(y / y[0])                            # normalize to baseline
    spread = np.max([np.abs(a - b).max() for a in traces for b in traces])
    return dict(max_deviation=float(spread),
                scale_invariant=bool(spread < 0.05))
```

The invariance holds only when the repression is effectively in the $n_w$-th power regime and degradation rates match; deviations from those conditions break it, which is why measured fold-change detection in engineered circuits is approximate.

## Band-pass detectors

A band-pass circuit responds only to an intermediate input range: high output for intermediate input, low for both low and high. The standard implementation is a feedforward architecture in which the input drives both an activator (with a low threshold) and a repressor (with a high threshold), so the output is on between the two thresholds. Measured band edges are set by the two Hill thresholds, and the achievable sharpness by the two cooperativities.

The application that motivated it is spatial patterning: cells sensing a morphogen gradient with different band-pass settings express different outputs at different positions, producing bands — the synthetic realization of the French-flag model (Ch. 354).

## Population-level synchronization

Oscillators in different cells drift apart unless coupled. Coupling mechanisms:

**Quorum sensing.** An acyl-homoserine lactone synthase (LuxI, RpaI) driven by the oscillator produces a diffusible signal that feeds back onto the oscillator in all cells. Because the signal equilibrates faster than the oscillation period, all cells see a common input and entrain. This produces synchronized oscillation across a colony and, with a second longer-range coupling mechanism (gas-phase H₂O₂ signalling), across spatially separated colonies in a microfluidic array. Metrics: phase coherence across cells, and the range over which coherence persists.

**Optogenetic entrainment.** An externally applied light signal entrains optogenetic clocks (bioRxiv 10.1101/2023.10.24.563722), removing cell-to-cell dispersion by supplying a common forcing rather than by intercellular coupling. This is a measurement and control tool rather than an autonomous circuit property, and it reveals the oscillator's phase response curve directly.

**Mechanical/environmental coupling.** Shared nutrient or waste in a dense culture couples growth rate and therefore dilution, which couples all circuits in the culture — an unintended synchronizing mechanism and a confound when measuring a designed one.

```python
def kuramoto_order_parameter(phases):
    """Population synchrony: |mean(exp(i*phi))|, 1 = synchronized."""
    import numpy as np
    z = np.mean(np.exp(1j * np.asarray(phases)))
    return float(np.abs(z)), float(np.angle(z))

def estimate_phase(ts, trace):
    """Instantaneous phase from the analytic signal."""
    import numpy as np
    from scipy.signal import hilbert, detrend
    x = detrend(np.asarray(trace))
    return np.unwrap(np.angle(hilbert(x)))
```

## Why dynamics are harder than logic

A combinational circuit's specification is a steady state; a dynamic circuit's specification is a trajectory, and every property of the trajectory depends on parameters that a part datasheet does not contain.

| Required for dynamics | In a standard datasheet? |
|---|---|
| Protein degradation rate (tag-dependent, protease-load-dependent) | no |
| mRNA half-life in this host and growth condition | no |
| Transcription and translation delay | no |
| Reporter maturation time | no |
| Growth rate under circuit load | no |
| Cell-to-cell parameter variance | rarely |

Delay is the parameter most often omitted and most often decisive: a ring oscillator's period is dominated by transcription–translation delay, and adding a delay to a negative feedback loop converts a stable system into an oscillating one. The practical design implication is that dynamic circuits are tuned empirically against a model fitted to the circuit's own time-course data, rather than predicted from part data — which is the subject of Ch. 334, and the reason massively parallel single-cell dynamic measurement across design and environment variations (bioRxiv 10.64898/2026.10.11.758309) is where the field's measurement effort has moved.
