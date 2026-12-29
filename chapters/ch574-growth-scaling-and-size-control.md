# Chapter 574 - Growth, Scaling, and Size Control

- [Growth as a field](#growth-as-a-field)
- [Growth laws](#growth-laws)
- [Size as a control problem](#size-as-a-control-problem)
- [Morphogens and growth: a cautionary case](#morphogens-and-growth-a-cautionary-case)
- [Pattern scaling](#pattern-scaling)
- [Allometry established in the embryo](#allometry-established-in-the-embryo)
- [Emergent scaling and imposed scaling](#emergent-scaling-and-imposed-scaling)

Flies raised on a poor diet are small and still have wings whose veins sit in the usual proportions, and the left and right wings of one fly are nearly identical in size. Organs reach a reproducible size through divisions that are individually variable, and patterns hold their proportions while the tissue under them expands. These are separate problems with separate mechanisms, growth control and pattern scaling, and models that treat one often assume the other.

## Growth as a field

Growth is described locally by a rate that can vary with position, time and direction. For a tissue with velocity field $v$, the velocity gradient $L_{ij}=\partial_j v_i$ splits into a rotation and a symmetric growth-rate tensor, whose trace is the areal or volumetric growth rate and whose traceless part is the anisotropy. Tracked cells or a registered deformation between time points yield $L$ directly (Ch. 565, Ch. 568).

What is measured is total strain rate. A region can lengthen because its cells divide along one axis, because they rearrange, or because a neighbour stretches it, and the kinematics do not distinguish the three. Labelled clones, tracked cells or tension estimates are needed for that (Ch. 573). Growth that differs between neighbouring regions also leaves residual stress, which strain rate alone does not reveal.

The value of measuring the field before modelling it is shown by the vertebrate limb bud. For decades distal elongation was attributed to faster proliferation at the tip, and simulations with a proliferation gradient produced elongating buds. Boehm et al. (PLoS Biology, 2010, PMC2903592) mapped cell-cycle times in the mouse hindlimb in three dimensions and placed them in a finite-element model of isotropic growth. The measured rates, 0.03 to 0.07 per hour, gave the wrong shape. An optimiser free to choose any spatial pattern of isotropic growth recovered the right shape only with a distal rate of 0.47 per hour. The hypothesis could fit the form and could not do so with growth rates that exist. Oriented cell behaviours were found when they were then looked for.

## Growth laws

| Law | Rate | What stops growth | Prediction that separates it |
|---|---|---|---|
| Timer | $\dot A/A = g(t)$ | a clock, often hormonal | size scales with starting size |
| Sizer | $\dot A/A = g(A)$, zero at $A^*$ | the organ's own size | perturbed organs converge |
| Rate feedback | $\dot g$ falls with $g$ | accumulated fast growth | altered rate is corrected, altered size is not |
| Dilution | $g \propto$ a fixed amount per area | decline of a finite pool | rate falls as $1/A$ |
| Temporal morphogen rule | $g \propto \dot c/c$ | signal stops rising | uniform growth under a scaling gradient |

Growth curves alone rarely decide among these. A decelerating curve fits a logistic, a Gompertz, a declining timer and a diluting activator about equally well over the range normally sampled. The informative experiment changes the size, the rate or the duration of growth and follows the return.

Three recent perturbation studies reach three different conclusions, which is the present state of the question.

- **Zebrafish pectoral fin.** Gunnan et al. (bioRxiv 10.64898/2026.07.31.741988) removed 30% or 50% of the fin at 48 hours, or 30% at 72 hours. All reached the area of uncut controls by 144 hours, with larger cuts followed by faster growth, and the coefficient of variation of area fell two- to threefold. A model in which the growth rate relaxes toward $g_{\text{target}}(A)$, zero at a target area, fitted all four conditions with one parameter set and a relaxation time of 7.3 hours. A timer is excluded because it would preserve relative differences. Volume overshot, by 41.6% at 132 hours, so the controlled variable is area, if it is one variable.
- ***Drosophila* abdomen.** Ferreira et al. (bioRxiv 10.1101/2024.10.02.616326) shrank or enlarged the pool of histoblasts before expansion. Cells did not alter their cycle time. They changed when they stopped, making over 10 divisions in place of about 7 when ablation left one founder and about 3.7 when the pool was enlarged. Compensation was partial and faded with time, which indicates a spatial cue combined with a temporal limit.
- ***Drosophila* wing disc.** Coelho et al. (bioRxiv 10.64898/2026.06.07.730717) enlarged discs before growth began and found the excess size retained in the adult, whereas a pulse of faster growth during early larval life was corrected. They conclude that rate is sensed and size is not. Four ordinary differential equation models fitted their growth curves, and only those with feedback reduced variation in simulation, so the growth curves did not choose the model.

Control may also act once, late, instead of continuously. The left and right wings of a fly become more alike in a narrow window at the end of larval growth, which depends on a pulse of the hormone Dilp8 and its feedback with ecdysone (Blanco-Obregon et al., Nature Communications, 2022, PMC9512784). A model fitted to mean size cannot detect this. Fluctuating asymmetry, the variance of left-right differences, can, because the two sides share genotype, diet and hormones.

## Size as a control problem

Control theory (Ch. 266) supplies the vocabulary: a regulated output, disturbances, a sensor and an actuator. The choice of actuator proves decisive. Consider a progenitor pool $x$ that divides at rate $v$, with a fraction $p$ of daughters remaining progenitors, and differentiated cells $y$:

$$\dot x = (2p-1)\,v\,x, \qquad \dot y = 2(1-p)\,v\,x .$$

Differentiated cells can secrete an inhibitor that acts on $v$, slowing division, or on $p$, promoting differentiation. Lander et al. (PLoS Biology, 2009, 10.1371/journal.pbio.1000015) showed that these are different kinds of controller. The code measures the sensitivity of final organ size to each parameter as a logarithmic derivative, by differentiating through the simulation.

```python
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
NAMES = ["founders", "division rate", "self-renewal", "feedback gain"]
BASE = jnp.array([10.0, 1.0, 0.9, 1e-3])

def final_size(log_params, policy, t_end=60.0, dt=0.02):
    """Differentiated cells once all progenitors have exited; dx, dy from the lineage equations."""
    x0, v0, p0, g = jnp.exp(log_params)

    def rates(t, state):
        x, y = state
        p, v = p0 * jnp.exp(-0.08 * t), v0              # timer: self-renewal falls on a clock
        if policy == "slows division":
            v = v0 / (1 + g * y)
        elif policy == "lowers self-renewal":
            p = p0 / (1 + g * y)
        return jnp.array([(2 * p - 1) * v * x, 2 * (1 - p) * v * x])

    def step(state, t):
        k1 = rates(t, state)
        k2 = rates(t + dt / 2, state + dt / 2 * k1)
        k3 = rates(t + dt / 2, state + dt / 2 * k2)
        k4 = rates(t + dt, state + dt * k3)
        return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    (x, y), _ = jax.lax.scan(step, jnp.array([x0, 0.0]), jnp.arange(0, t_end, dt))
    return jnp.log(y), x

print(f"{'policy':22s}{'size':>8s}{'left':>7s}" + "".join(f"{n:>15s}" for n in NAMES))
for policy in ("clock only", "slows division", "lowers self-renewal"):
    f = jax.jit(jax.value_and_grad(final_size, has_aux=True), static_argnums=1)
    (log_y, left), sensitivity = f(jnp.log(BASE), policy)
    print(f"{policy:22s}{jnp.exp(log_y):8.0f}{left:7.1f}" + "".join(f"{s:15.2f}" for s in sensitivity))
```

| Feedback | Founders | Division rate | Self-renewal | Gain |
|---|---|---|---|---|
| Clock only | 1.00 | 3.15 | 10.02 | 0.00 |
| Slows division | 0.81 | 2.48 | 8.12 | -0.19 |
| Lowers self-renewal | 0.01 | 0.00 | 4.81 | -0.99 |

A sensitivity of 1 means that a 10% error in the parameter becomes a 10% error in size. Slowing division barely improves on a clock. Lowering self-renewal removes the dependence on founders and on division rate. The reason is visible in the equations: when $p$ depends only on $y$, dividing one equation by the other gives $dx/dy = (2p-1)/(2(1-p))$, from which $v$ has cancelled. Growth can speed up, slow down or pause without affecting where it ends. This is integral feedback, since any excess of $p$ over one half accumulates in the size of the pool until it is removed.

Robustness is transferred, not created. Final size is now almost inversely proportional to the feedback gain and still sensitive to the maximum self-renewal probability, so precision has moved from many parameters to two. Lander et al. also found that strong robustness and fast regeneration are largely incompatible in a single loop, and that the olfactory epithelium uses two. A size-control model should report this table, because a fitted growth curve that ends at the right size says nothing about which errors the organ can absorb.

Mechanical feedback is a further candidate, in which compression inside a growing sheet slows division. The proposal explains uniform growth under a graded growth factor (Shraiman, PNAS, 2005, 10.1073/pnas.0404782102) and has support from clones that outgrow their neighbours (Pan et al., PNAS, 2016, 10.1073/pnas.1615012113). In the abdomen cell geometry does not correlate with cell-cycle time and tension does not fall as growth stops (Ferreira et al.), so the mechanism is not general.

## Morphogens and growth: a cautionary case

The *Drosophila* wing disc grows uniformly although its main growth factor, Dpp, is graded. Wartlick et al. (Science, 2011, 10.1126/science.1200037) measured the gradient throughout growth. Its decay length stayed a constant 0.11 of tissue width, and its amplitude rose with area as $C_0 \propto A^{0.59}$. Since cells keep their relative position in a scaling gradient, each sees a rising concentration, and a division accompanies every rise of about 50% in signalling. The proposed rule, that cells divide when signalling has risen by half, explained uniform growth and the behaviour of clones and mutants.

The relation is a correlation between two increasing quantities, and it follows from the amplitude exponent: if $C\propto A^{\beta}$, the relative rise per doubling is about $\beta\ln 2$ whatever the direction of cause. Later experiments removed the rise. With endogenous Dpp eliminated and replaced by uniform, constant, low expression, wings grew though they were not patterned (Bosch et al., eLife, 2017, PMC5560859), and near-normal wings formed when Dpp and its target repressor Brinker were depleted together (Barrio and Milán, eLife, 2017, PMC5560857). Dpp is required for growth, and the evidence favours a permissive threshold over a temporal derivative. The quantitative fit had been excellent under every condition in which concentration and size rose together. It needed a condition in which they did not.

## Pattern scaling

A pattern scales when boundaries stay at fixed $x/L$. An exponential gradient made by diffusion and degradation has decay length $\lambda=\sqrt{D/k}$, a property of molecules and not of tissue, so scaling requires an additional mechanism.

**Expansion-repression.** The morphogen represses production of a second diffusible molecule, the expander, which lengthens the gradient by reducing degradation or raising mobility. While the far edge of the tissue sees little morphogen, expander accumulates and the gradient extends until the edge is reached. It is again an integral controller, with the signal at the edge as its regulated variable. In the wing disc Pentagone fits the role: the Dpp signalling gradient does not adjust to disc size in its absence (Hamaratoglu et al., PLoS Biology, 2011, PMC3201923), and it acts through receptor binding and the recycling of internalised Dpp (Romanova-Michaelides et al., Nature, 2022, 10.1038/s41586-021-04346-w).

The original theory required the expander to be uniform, whereas measured expanders are graded. Mosby and Hadjivasiliou (bioRxiv 10.64898/2026.02.12.705497) showed that a graded expander can also work if it scales itself. In their parameter sweep a uniform expander scaled the gradient well at a single position, and only graded ones did so across the tissue, at the price of precision far from the source. Scaling should therefore be reported as a function of position. A single exponent for the whole tissue hides the pattern.

**Growth and memory.** Proportions can be preserved by a gradient that never changes. If cells commit through a bistable switch and are then carried outward by growth, the boundary travels with them. Bowen and Hadjivasiliou (bioRxiv 10.64898/2026.07.08.737218) developed this mechanism, and a compact version is below.

```python
import numpy as np

def boundary(length_0, growth, hours, amplitude=8.0, decay_length=20.0, dt=0.02):
    """Position where gene 1 gives way to gene 2 when the morphogen gradient itself never scales."""
    r = np.linspace(0, 1, 2001)                     # relative position, constant for each cell
    a, b = np.zeros_like(r), np.zeros_like(r)
    for step in range(int(hours / dt)):
        x = r * length_0 * np.exp(growth * step * dt)
        m = amplitude * np.exp(-x / decay_length)   # fixed gradient in microns
        da = 8 * m / (1 + m) / (1 + b**3) - (1 + growth) * a
        db = 4 / (1 + a**3) - (1 + growth) * b
        a, b = a + dt * da, b + dt * db
    length = length_0 * np.exp(growth * hours)
    return length, length * r[np.argmax(b > a)]

print("static tissues, patterned from scratch")
for length in (100, 200, 400):
    size, edge = boundary(length, 0.0, 60)
    print(f"  L {size:4.0f}  boundary {edge:5.1f}  relative {edge / size:.2f}")
print("one tissue growing from 100 at 0.02 per hour")
for hours in (10, 20, 25, 50, 80):
    size, edge = boundary(100, 0.02, hours)
    print(f"  L {size:4.0f}  boundary {edge:5.1f}  relative {edge / size:.2f}")
```

Static tissues of 100, 200 and 400 µm place the boundary at 41.6 µm each time, which is no scaling at all. The growing tissue keeps it at a relative position of 0.41 to 0.42 up to 165 µm. Beyond that, cells at the boundary leave the bistable zone at about 69 µm, lose their memory and revert, and the boundary stops there. The same network therefore scales or does not according to history. Comparing embryos of different size at one stage and following one embryo as it grows are different experiments, and agreement between them cannot be assumed.

**No scaling, later correction.** The neural tube shows that conserved proportions need no scaling gradient. Domain proportions there change throughout development and do not follow tissue size. They are set early by opposing gradients and then adjusted by domain-specific rates of differentiation, with proliferation uniform, and the sequence is the same in mouse, chick and undersized mutant mice (Kicheva et al., Science, 2014, PMC4228193).

## Allometry established in the embryo

If two organs grow exponentially at rates $g_y$ and $g_x$, elapsed time cancels and $y \propto x^{\,g_y/g_x}$. The ontogenetic exponent is a ratio of growth rates, and it is constant only while that ratio is. The static exponent, across individuals of one stage, has another origin. It depends on what varies between individuals:

- Variation in **duration** moves individuals along the shared growth trajectory, so static and ontogenetic slopes agree.
- Variation in **initial size** that affects both organs equally gives a static slope of 1, whatever the ontogenetic slope.
- Variation in a **shared growth factor**, such as insulin signalling, gives a slope equal to the ratio of the organs' sensitivities to it. An organ that ignores the factor is hypoallometric.

Feedback on organ size flattens all three, since a controlled organ does not follow the body. Statistical estimation of allometry is covered in Ch. 517 and scaling across species in Ch. 555. The developmental point is that an exponent fitted to adults is a composite of growth ratio, sensitivity and source of variation, and cannot be converted to a growth rule without an experiment that fixes two of them.

## Emergent scaling and imposed scaling

A simulation can scale because its mechanism scales or because its author wrote it in relative coordinates. The second happens easily. Rescaling the domain to $[0,1]$ while holding dimensionless parameters fixed imposes scaling, since $D/(kL^2)$ constant means that $D$ or $k$ has been made to depend on size. Making source width a fixed fraction of the tissue, normalising profiles before comparison and fitting $\lambda$ separately at each stage have the same effect.

Four checks separate the cases. Write the model in physical units and vary $L$ alone. State which parameter carries the size information and how a cell could sense it. Report the unnormalised amplitude, because a gradient may scale in shape while its thresholds shift. Test on a size change that growth did not produce, such as a surgically reduced embryo, since a mechanism that relies on dilution or memory predicts failure there. A model that has passed only on normal growth has been tested at one point of the relation it claims to explain.
