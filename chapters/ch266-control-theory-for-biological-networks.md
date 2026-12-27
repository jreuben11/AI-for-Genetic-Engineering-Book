# Chapter 266 — Control Theory for Biological Networks

Control theory supplies two things to biology: a vocabulary for what a network can be made to do (controllability, observability), and a set of theorems constraining what any controller achieving a specified behaviour must contain. The second is the more useful, because it converts a design requirement — hold an output constant despite disturbances — into a structural requirement on the circuit.

## 1. Controllability and observability

For a linear system $\dot{x} = Ax + Bu$, Kalman's criterion is that the system is controllable iff $\mathrm{rank}[B, AB, \dots, A^{n-1}B] = n$. Observability for $y = Cx$ is the dual condition on $[C^\top, A^\top C^\top, \dots]$.

**Structural controllability** asks the question when only the sparsity pattern of $A$ and $B$ is known, which is the biological situation. Lin's theorem gives a graph-theoretic answer, and Liu, Slotine and Barabási (*Nature* 2011) made it computational: the minimum number of driver nodes needed to control a directed network equals $\max(1, N - |M^\ast|)$ where $|M^\ast|$ is the size of a maximum matching in the network's bipartite representation. The driver nodes are the unmatched nodes, and the fraction needed is determined largely by the degree distribution — sparse, heterogeneous networks need many drivers, and the drivers tend to avoid hubs.

This result is widely cited in network biology and its assumptions are frequently dropped in the citation. It applies to linear time-invariant dynamics with independent, unbounded, continuously applied inputs on the driver nodes. Biological dynamics are nonlinear, inputs are bounded and few, and "control" in the biological sense usually means driving the system to a particular attractor rather than steering it anywhere in state space. For attractor control the relevant computation is the stable-motif / succession-diagram analysis of Ch. 262 §4, which typically identifies far smaller intervention sets than structural controllability's driver count, because reaching one attractor is a far weaker requirement than reaching every state.

**Observability** has the cleaner biological reading: which species must be measured for the rest to be reconstructible. This is the same question as the identifiability analysis of Ch. 253 §2 — the observability–identifiability matrix there *is* the nonlinear observability matrix extended by parameters — and the useful output is the same: which additional observable breaks the degeneracy.

## 2. Feedback structures and what they buy

**Proportional (negative) feedback** reduces sensitivity to parameter variation and disturbance by the loop gain, speeds the response (Ch. 252 §1), and reduces intrinsic noise. It does *not* eliminate steady-state error: with proportional feedback of gain $k$, a disturbance $d$ produces a residual offset $\propto d/(1+k)$, which goes to zero only as $k \to \infty$, and high gain costs expression (Ch. 251) and destabilizes any loop with delay.

**Integral feedback** eliminates steady-state error exactly. This is not a tuning result but a theorem.

## 3. Robust perfect adaptation and the internal model principle

*Perfect adaptation* means the output returns exactly to its pre-disturbance level after a persistent step disturbance. *Robust* perfect adaptation means it does so for all parameter values in a range, not only at a tuned point.

The **internal model principle** states that a controller achieving asymptotic rejection of a class of disturbance signals must contain a model of that signal's generator. For a constant (step) disturbance, the generator is an integrator, so the controller must contain an integrator. Consequences for circuit design, stated as a requirement rather than an option:

- A circuit with only proportional feedback cannot achieve RPA. No amount of tuning the gain produces it.
- A circuit achieving RPA for a step disturbance contains, somewhere, an integral action — a species whose production and degradation are such that its level integrates the output error.
- For sinusoidal disturbance rejection at a frequency, the controller must contain an oscillator at that frequency.

Araujo and Liotta showed that the topological requirement extends to networks of arbitrary size: RPA-capable networks decompose into a small number of module classes — opposer modules, which contain the integral action, and balancer modules, which route it — so the search for RPA topologies is a search over compositions of these, not over arbitrary graphs.

## 4. Antithetic integral feedback

The engineering problem is that integration is hard to implement in chemistry: a species whose concentration is the time integral of an error signal must neither degrade nor dilute, and everything in a growing cell dilutes.

The **antithetic integral feedback** motif (Briat, Gupta and Khammash, *Cell Systems* 2016) solves this with sequestration. Two controller species $z_1$ and $z_2$ annihilate each other:

$$\dot{z}_1 = \mu - \eta z_1 z_2, \qquad \dot{z}_2 = \theta\, y - \eta z_1 z_2,$$

where $\mu$ is a constant reference input, $y$ is the output being controlled, and $z_1$ actuates the process. Subtracting:

$$\frac{d}{dt}(z_1 - z_2) = \mu - \theta y,$$

so $z_1 - z_2$ integrates the error $\mu - \theta y$ exactly, regardless of $\eta$ and of every parameter in the process. At steady state the integrator's state is constant, forcing $y^\ast = \mu/\theta$ — the setpoint depends only on the two controller parameters, not on the plant. That is RPA, structurally.

Biological realizations use sigma factor / anti-sigma factor pairs, sense–antisense RNA, or a protein–protease pair; the sequestration reaction must be fast and near-irreversible relative to the process dynamics. The motif was implemented in *E. coli* and shown to deliver robust perfect adaptation of gene expression *in vivo* (Aoki et al., *Nature* 2019), which is the field's cleanest demonstration that a control-theoretic design principle transfers to a living system.

```python
import jax
import jax.numpy as jnp
import diffrax as dfx

jax.config.update("jax_enable_x64", True)

# Plant: x produced at rate k * z1, degraded at gamma; output y = x.
# A step disturbance at t=50 doubles the degradation rate.
MU, THETA, ETA, K, GAMMA = 1.0, 2.0, 100.0, 1.0, 1.0

def disturbance(t):
    return jnp.where(t > 50.0, 2.0, 1.0)

def antithetic(t, s, args):
    z1, z2, x = s
    seq = ETA * z1 * z2
    return jnp.array([MU - seq,
                      THETA * x - seq,
                      K * z1 - GAMMA * disturbance(t) * x])

def proportional(t, s, args):
    """Matched-gain proportional controller for comparison."""
    z1, _, x = s
    gain = args
    return jnp.array([jnp.clip(MU + gain * (MU / THETA - x), 0.0) - z1,
                      0.0,
                      K * z1 - GAMMA * disturbance(t) * x])

def run(rhs, y0, args=None, t1=120.0):
    sol = dfx.diffeqsolve(
        dfx.ODETerm(rhs), dfx.Kvaerno5(), t0=0.0, t1=t1, dt0=1e-4,
        y0=jnp.array(y0), args=args,
        saveat=dfx.SaveAt(ts=jnp.linspace(0.0, t1, 400)),
        stepsize_controller=dfx.PIDController(rtol=1e-9, atol=1e-11),
        max_steps=10**7)
    return sol.ts, sol.ys

setpoint = MU / THETA
ts, ys = run(antithetic, [0.1, 0.1, 0.1])
print("antithetic: pre-step y =", float(ys[160, 2]), " post-step y =", float(ys[-1, 2]))
ts_p, ys_p = run(proportional, [0.1, 0.0, 0.1], args=5.0)
print("proportional: pre-step y =", float(ys_p[160, 2]),
      " post-step y =", float(ys_p[-1, 2]), " setpoint =", setpoint)
```

The antithetic output returns to $\mu/\theta$ after the step; the proportional output settles at a new, lower level, with a residual error set by the gain. Changing `K` or `GAMMA` moves the proportional controller's setpoint and leaves the antithetic one exactly where it was, which is the robustness the architecture delivers.

## 5. What integral feedback costs

RPA is not free, and the trade-offs are quantitative.

**Stability and the waterbed effect.** Adding an integrator adds a pole at the origin and 90 degrees of phase lag, which reduces the phase margin. In a loop with transcriptional delay, enough integral gain produces oscillation. Bode's sensitivity integral makes the trade-off formal: for a stable loop with relative degree at least two, $\int_0^\infty \ln|S(j\omega)|\, d\omega = \pi \sum \mathrm{Re}(p_k)$ over unstable poles, so sensitivity suppressed at low frequency must be amplified at some other frequency. A controller that rejects slow disturbances perfectly amplifies fast ones. In biological terms: a circuit that holds its output constant against nutrient shifts will show increased response to fast fluctuations, and that amplification is unavoidable, not a tuning defect.

**Noise.** Analyses of antithetic integral feedback's stochastic behaviour show a trade-off between adaptation speed and output variance: increasing the controller gain tightens the mean setpoint and increases fluctuations, because the controller species themselves are present at low copy number and their sequestration is a noisy process. Deterministic RPA does not imply small variance, and a circuit validated on population means may have large single-cell spread.

**Burden.** The controller is protein, with the allocation cost of Ch. 251. Fast sequestration requires both controller species at adequate concentration, and a high-gain antithetic controller is expensive.

**PID extensions.** Filo, Kumar and Khammash (*Nature Communications* 2022) constructed a hierarchy of biomolecular proportional-integral-derivative controllers, adding proportional and derivative actions to the antithetic core to improve transient performance — settling time, overshoot, and stability margin — while retaining RPA. Derivative action in chemistry is implemented by an incoherent feedforward branch (Ch. 252 §1), which is the standard trick for differentiating a signal with molecules.

## 6. Retroactivity and modularity

Control-theoretic design assumes modules compose: connect a controller's output to a plant's input and both behave as characterized in isolation. In biochemistry they do not, because the downstream module sequesters the upstream module's output. A transcription factor driving a high-copy promoter array is partly bound to that array, which changes its free concentration and therefore the upstream module's dynamics — the downstream load acts backwards.

Del Vecchio, Ninfa and Sontag formalized this as **retroactivity** and quantified it: for a transcription factor $X$ with downstream binding sites, the upstream dynamics acquire a factor $(1 + R)^{-1}$ where $R$ depends on the site concentration and affinity, slowing the module by that factor. The effect is large — tens of percent to an order of magnitude — and it is why a circuit characterized with a fluorescent reporter behaves differently when the reporter is replaced by a real downstream target.

The mitigation is an **insulation device**: a fast amplifying stage with high gain and strong internal negative feedback between the modules, typically a phosphorylation cycle, whose timescale separation attenuates retroactivity. These have been built and they work, at the cost of additional parts and additional burden.

Design implication: characterize parts in the load context they will be used in, and treat the modular composition of independently characterized parts as an approximation whose error is retroactivity. This is the main reason that circuits assembled from well-characterized parts routinely fail to behave as the composition predicts, and it is a structural property of the chemistry rather than a parts-quality problem.

## 7. The design sequence

1. State the requirement as a control specification: which output, held against which disturbance class, to what precision, with what settling time and what tolerance for overshoot.
2. Determine the structural requirement from the internal model principle. Step disturbance with zero steady-state error requires an integrator; nothing weaker will do.
3. Choose an implementation with an acceptable burden, and check that the sequestration or equivalent mechanism is fast relative to the plant.
4. Compute the stability margin and the bifurcation distance (Ch. 265 §6) over the expected parameter range, not at the nominal point.
5. Check the stochastic behaviour at the copy numbers the implementation will actually have (Ch. 250 §3), because deterministic RPA says nothing about variance.
6. Characterize with the real downstream load, or insert an insulator.

Steps 2 and 4 are where control theory earns its place: the first says what the circuit must contain, and the second says how much parameter variation it will survive. Neither can be obtained by simulation at a point.
