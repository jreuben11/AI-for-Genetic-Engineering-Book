# Chapter 590 - Stochastic Thermodynamics and Molecular Machines

- [Energetics of a single trajectory](#energetics-of-a-single-trajectory)
- [Fluctuation theorems](#fluctuation-theorems)
- [Models of motors](#models-of-motors)
- [The thermodynamic uncertainty relation](#the-thermodynamic-uncertainty-relation)
  - [What measured machines do](#what-measured-machines-do)
- [Measuring dissipation](#measuring-dissipation)
- [The cost of accuracy](#the-cost-of-accuracy)
- [Limits for engineered devices](#limits-for-engineered-devices)

A kinesin step releases about 20 $k_BT$ of chemical free energy and does a few $k_BT$ of work while being struck by solvent molecules that exchange $k_BT$ with it continually. Classical thermodynamics describes averages of large systems and has nothing to say about a single step, which sometimes goes backwards. Stochastic thermodynamics defines heat, work and entropy along individual trajectories and derives exact relations and inequalities for them. Its practical yield is a set of bounds: given speed, precision and load, how much free energy a machine must spend, whatever its mechanism. The structures and cycles of motors, helicases and proofreading enzymes are described in Ch. 236, and the equilibrium estimators derived from the same theory in Appendix A.

## Energetics of a single trajectory

Consider a coordinate $x$ in a potential $U(x,\lambda)$ with an external control $\lambda(t)$, such as the position of an optical trap, obeying overdamped Langevin dynamics. Sekimoto's identification of terms splits the change of energy along one trajectory into

$$dU=\underbrace{\frac{\partial U}{\partial\lambda}\,d\lambda}_{\text{work }\delta w}+\underbrace{\frac{\partial U}{\partial x}\circ dx}_{-\,\text{heat dissipated }\delta q},$$

where $\circ$ is the Stratonovich product. Moving the control does work. Motion of the coordinate down its own potential releases heat to the solvent. The first law holds for every trajectory and not only on average.

For discrete states the same structure rests on **local detailed balance**. Each transition $i\to j$ through a channel $\alpha$ obeys

$$\ln\frac{k^{\alpha}_{ij}}{k^{\alpha}_{ji}}=\frac{-\Delta G_{ij}+\Delta\mu^{\alpha}-f\,d^{\alpha}}{k_BT},$$

where $\Delta\mu^\alpha$ is the free energy supplied by the fuel in that channel and $f d^\alpha$ the work done against the load. This is the condition that makes a kinetic scheme thermodynamically meaningful. A set of fitted rates that violates it hides an energy source, and any efficiency computed from it is meaningless. Irreversible arrows violate it at once: their omitted reverse rate implies infinite dissipation.

The entropy of the system along a path is $-k_B\ln p(x_t,t)$, and adding the heat over $T$ gives the total entropy production (Seifert, *Phys. Rev. Lett.* 2005)

$$\Delta s_{\rm tot}=k_B\ln\frac{\mathcal P[\text{path}]}{\tilde{\mathcal P}[\text{reversed path}]} .$$

Entropy production measures how well a movie can be told from its reversal.

## Fluctuation theorems

From that ratio the **integral fluctuation theorem** follows immediately,

$$\big\langle e^{-\Delta s_{\rm tot}/k_B}\big\rangle=1,$$

and Jensen's inequality returns the second law, $\langle\Delta s_{\rm tot}\rangle\ge0$. The equality requires trajectories on which entropy decreases, and it fixes their weight: the probability of a decrease by at least $A$ is at most $e^{-A/k_B}$. In a steady state the **detailed theorem** relates the two tails, $P(\Delta s)/P(-\Delta s)=e^{\Delta s/k_B}$. The Jarzynski and Crooks relations are the same statements for work done in a driven process that starts in equilibrium. Their estimators, and the bias that arises because the rare low-work trajectories dominate the average, are treated in Appendix A and applied to pulling experiments in Ch. 239 and Ch. 591.

Two misreadings are common. The theorems do not permit violation of the second law, which is a statement about averages. And the exponential average is dominated by trajectories that are not observed once dissipation reaches several $k_BT$, so failure to verify the equality in data usually reports insufficient sampling.

## Models of motors

A motor is a Markov network whose states are chemical and conformational and whose transitions may carry a displacement and consume fuel. Each cycle $c$ has an **affinity**, the free energy dissipated per completion, $\mathcal A_c=n_c\Delta\mu-f d_c$. Three topologies cover most cases.

- **Unicyclic, tightly coupled.** One ATP, one step. Stall occurs when $f d=\Delta\mu$, at which the motor runs reversibly and stops consuming fuel.
- **Multicyclic with futile hydrolysis.** ATP is sometimes consumed without a step. Consumption continues at stall, and efficiency there falls to zero instead of rising to one.
- **Multicyclic with backstepping by a different route.** Backward steps at high load also hydrolyze ATP forwards. Stall is then a kinetic balance and not a thermodynamic one, as in kinesin (Ch. 236).

Mean velocity gives little information about which applies. The fluctuations do. The **randomness parameter** $r=2D/(vd)$, with $D$ the effective diffusion constant and $d$ the step, is 1 for a single rate-limiting step and approaches $1/N$ for $N$ equal sequential ones, so $1/r$ is a lower bound on the number of slow states per cycle.

## The thermodynamic uncertainty relation

For any steady-state current with mean $\langle J\rangle$ and variance in a Markov network with total entropy production $\sigma t$ (Barato and Seifert, *Phys. Rev. Lett.* 2015; Gingrich et al., *Phys. Rev. Lett.* 2016)

$$\frac{\operatorname{Var}(J)}{\langle J\rangle^2}\;\ge\;\frac{2k_B}{\sigma t},\qquad\text{or for a motor}\qquad \frac{\sigma D}{v^2}\ge k_B .$$

Precision has a price: halving the relative error of a molecular clock requires four times the dissipation. Because $\sigma T$ is the input minus the output power, the relation bounds efficiency by quantities measurable from motion alone (Pietzonka et al., arXiv:1609.08046):

$$\eta=\frac{fv}{\dot N\Delta\mu}\;\le\;\frac{1}{1+v\,k_BT/(Df)} .$$

No knowledge of the mechanism or the ATP consumption is needed.

The program computes velocity, diffusion constant and fuel use exactly for a two-state motor by the *tilted generator* method. Every rate is multiplied by $e^{qx}$, with $x$ the quantity it counts, and derivatives of the largest eigenvalue at $q=0$ give the cumulants. The rates are illustrative. The model is run without and with a futile channel.

```python
import numpy as np

KT, STEP, DMU = 4.11, 8.0, 20.0                 # pN nm, nm, ATP free energy in kT

def channels(F, kon=1000.0, kcat=100.0, koff=50.0, futile=0.0, theta=0.3):
    """Two chemical states. Each channel: (from, to, rate, displacement, ATP used).
    Reverse rates follow from local detailed balance; F (pN) opposes the step."""
    back = kon * kcat / koff * np.exp(-DMU)       # reverse of catalysis at zero load
    load = F * STEP / KT
    ch = [(0, 1, kon, 0, 0), (1, 0, koff, 0, 0),
          (1, 0, kcat * np.exp(-theta * load), STEP, 1),
          (0, 1, back * np.exp((1 - theta) * load), -STEP, -1)]
    if futile:                                   # same chemistry, no step
        ch += [(1, 0, futile, 0, 1), (0, 1, futile * back / kcat, 0, -1)]
    return ch

def moments(ch, weight, h=1e-3):
    """Rate and diffusion constant of a counted quantity, from the tilted generator."""
    def scgf(q):
        L = np.zeros((2, 2))
        for i, j, k, *w in ch:
            L[j, i] += k * np.exp(q * w[weight]); L[i, i] -= k
        return np.linalg.eigvals(L).real.max()
    a, b, c = scgf(-h), scgf(0.0), scgf(h)
    return (c - a) / (2 * h), (c - 2 * b + a) / (2 * h * h)

print("load  futile   v nm/s  ATP/s   efficiency  TUR bound   sigma kT/s  v^2/D kT/s")
for futile in (0.0, 30.0):
    for F in (1.0, 3.0, 5.0, 7.0, 9.0):
        ch = channels(F, futile=futile)
        v, D = moments(ch, 0); r, _ = moments(ch, 1)
        sigma = r * DMU - F * v / KT             # entropy production rate in units of k_B
        eta = F * v / (r * DMU * KT)
        bound = 1 / (1 + v * KT / (D * F))
        print(f"{F:4.0f} {futile:6.0f} {v:9.1f} {r:7.1f} {eta:10.2f} {bound:11.2f} {sigma:12.1f} {v*v/D:11.1f}")
```

In the tightly coupled motor the efficiency climbs from 0.10 at 1 pN to 0.88 at 9 pN, and the bound tightens around it, from 0.47 to 0.91. Close to stall the machine is near equilibrium and the inequality is nearly an equality. Under light load it is loose, and the bound says little.

Adding futile hydrolysis changes the efficiency drastically, to 0.01 at 9 pN, and leaves velocity, diffusion constant and therefore the bound almost untouched. The last two columns say the same thing in terms of dissipation: motion certifies at least $v^2/D$, which at 7 pN is 3 $k_BT$ per second against a true 565. **A bound computed from observed motion constrains the visible part of the cycle only.** It can rule out a claimed efficiency and cannot establish one.

### What measured machines do

Expressed as the product $\mathcal Q=\Delta s\operatorname{Var}(J)/\langle J\rangle^2$, whose minimum is $2k_B$, motors at 1 pN load and 1 mM ATP lie at about 7 to 15 (kinesin-1 at 7, with a neck-linker mutant at 19), an exonuclease-deficient T7 DNA polymerase near 10, the *E. coli* ribosome at 45 to 50, and GroEL and the KaiABC clock at $10^3$ or more (Song and Hyeon, arXiv:2101.03673). Transport motors are within an order of magnitude of the limit. Machines whose purpose is accuracy or folding are not, since they spend energy on something other than regular forward motion.

Whether motors are *optimized* for efficiency is less clear than such lists suggest. In a two-state model of kinesin pulling a cargo in cell-like conditions, thermodynamic efficiency did not exceed 0.18 and the efficiency relative to the uncertainty bound was about 0.25 to 0.28, with about 80% of the free energy of ATP dissipated inside the motor. The authors conclude that kinesin is not optimized for the efficiencies examined, and attribute part of the difference from earlier, higher estimates to modelling choices (Kato et al., arXiv:2607.18905). Efficiency is defined relative to a system boundary, a useful output and a model, so two values are comparable only when all three match.

## Measuring dissipation

Calorimetry of single molecules is out of reach, so entropy production is inferred. Four routes differ in the data they need.

| Route | Input | What it returns |
|---|---|---|
| Fitted Markov model | Full kinetic scheme | $\sigma$ exactly, if every channel is present |
| Uncertainty relation | Mean and variance of one current | Lower bound; tight near equilibrium |
| Path irreversibility | Long state or position trajectories | Lower bound from the divergence between forward and reversed statistics |
| Response against fluctuation | Correlation and response functions | Dissipation through violation of the fluctuation-dissipation relation |

The third uses

$$\sigma\ge\frac{k_B}{\tau}\,D_{\rm KL}\big[P(\text{sequence of length }\tau)\,\|\,P(\text{its reversal})\big]$$

(Roldán and Parrondo, *Phys. Rev. Lett.* 2010). Neural estimators replace the explicit divergence with a variational objective trained on trajectories, which extends the method to continuous and high-dimensional data. Each estimator is a lower bound because coarse-graining can only hide irreversibility. In the extreme case, a two-state observable shows no net current however much is being dissipated, and only its waiting-time statistics can reveal it.

Finite-sample bias runs in the opposite direction. The divergence between two empirical distributions from the *same* reversible process is positive, so a small apparent entropy production is expected from equilibrium data. The control is to apply the estimator to time-reversed and to simulated reversible trajectories of the same length and noise, and to report the excess.

The method has been used on cells as well as molecules. Fluctuations of a hair bundle disagree with its response to a small force (Martin et al., *PNAS* 2001), and probability currents in the shape space of beating flagella and primary cilia show broken detailed balance at mesoscopic scale (Battle et al., *Science* 2016). Such observations establish that a fluctuation is active. They do not measure the metabolic cost, for the reason the futile cycle shows.

## The cost of accuracy

At equilibrium the error of a recognition process cannot fall below $e^{-\Delta\Delta G/k_BT}$. Kinetic proofreading spends fuel to go below it, and the scheme and its simulation are given in Ch. 236. The thermodynamic points that matter for engineering are these.

- **Discrimination is purchased by a driven cycle**, so no affinity improvement substitutes for it and no equilibrium design can show it. A purported proofreading circuit should lose its extra specificity when the driving affinity is removed.
- **Speed, accuracy and dissipation trade three ways.** Waiting longer at each checkpoint lowers error, lowers throughput and raises the fuel used per correct product through futile rejection.
- **Error suppression saturates.** Each checkpoint contributes at most one factor of $e^{-\Delta\Delta G/k_BT}$. Beyond the affinity needed to make the cycle irreversible, additional fuel buys nothing.

Information carries a price of the same kind. Erasing one bit costs at least $k_BT\ln2$, or 0.7 $k_BT$, and a feedback controller can extract at most $k_BT$ per nat of information it obtains. Cellular sensing operates far above those minima, since the cost of maintaining receptors and phosphorylation cycles dominates.

## Limits for engineered devices

A designed DNA walker, rotary motor, molecular clock or gene-circuit oscillator is subject to the same constraints, and four checks can be made before synthesis.

**Is there a driven cycle?** Directed motion needs a nonzero affinity around a cycle and an asymmetry that couples it to position. A ratchet-shaped potential in a single thermal bath does nothing. Switching a molecule between two states by an external stimulus moves it forwards and then back unless a second gating step breaks the symmetry, which is the difference between a molecular *switch* and a molecular *motor*.

**Is the maximum force consistent with the step?** Stall force cannot exceed $\Delta\mu/d$. With ATP at 20 $k_BT$ and an 8-nm step that is about 10 pN, and a 36-nm step brings it to about 2.3 pN. A design claiming more has a free-energy source that has not been counted.

**Is the precision affordable?** To run at a timing error of 1% over a measurement, a clock must dissipate at least $2/(0.01)^2=2\times10^4\,k_BT$ in that period, a thousand ATP. A single molecule can meet that only over many cycles. Averaging over copies does not evade the bound: $N$ independent molecules reduce the relative error by $\sqrt N$ at $N$ times the cost.

**Where does the fuel go?** Leak reactions, futile hydrolysis and undocking set the performance of most synthetic motors. Measured fuel use per step, compared with the ideal, is the first diagnostic. Speed is a poor one, because the model above moves at nearly the same speed while wasting almost all its fuel.

Learned design of motor proteins should adopt the same accounting. A generative model conditioned on one structural state optimizes a well, whereas motor function depends on the relative depths and barriers of several states under load. The minimum objective contains at least two states and the coupling between them (Ch. 206, Ch. 244).
