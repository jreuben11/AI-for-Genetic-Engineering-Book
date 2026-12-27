# Chapter 324 - Dynamic DNA Systems

- [Toehold-mediated strand displacement](#toehold-mediated-strand-displacement)
- [Leak](#leak)
- [Seesaw gates](#seesaw-gates)
- [Compiling chemical reaction networks to DNA](#compiling-chemical-reaction-networks-to-dna)
- [Localized and spatially organized circuits](#localized-and-spatially-organized-circuits)
- [Operating in biological environments](#operating-in-biological-environments)

## Toehold-mediated strand displacement

The reaction that makes nucleic acid circuits possible. A duplex presents a short single-stranded overhang (the *toehold*, 0–10 nt). An invading strand complementary to toehold plus adjacent duplex region binds the toehold, then displaces the incumbent strand by a random walk of branch migration, releasing it:

$$\mathrm{X} + \mathrm{G{:}Y} \;\rightleftharpoons\; \mathrm{G{:}X} + \mathrm{Y}$$

The design lever is the toehold. Rate constant $k$ depends on toehold length and sequence over roughly six orders of magnitude:

| Toehold length | $k$ (M⁻¹s⁻¹), order | Regime |
|---|---|---|
| 0 (blunt) | $10^{0}$–$10^{1}$ | leak; no designed function |
| 1–2 | $10^{1}$–$10^{3}$ | rising steeply |
| 3–5 | $10^{3}$–$10^{6}$ | tunable design range |
| 6–10 | $\sim 6 \times 10^{6}$ | saturated at the hybridization-limited rate |

Saturation occurs because once the toehold is long enough that dissociation before branch migration completes is negligible, the rate is set by bimolecular association. The useful consequence: toeholds of 3–5 nt give a programmable rate dial, and toeholds of 6+ nt give a fast, effectively irreversible step. Reversibility is set by the *net* base pairs gained: a displacement that gains pairs is thermodynamically downhill; one that merely exchanges an equal number is reversible and is the basis of strand exchange equilibria.

**Toehold exchange** generalizes this: the invader's binding releases the incumbent and simultaneously exposes a new toehold on the product, so the reaction is reversible with a designed ratio of forward and reverse rates. This is what makes catalytic and reusable gates possible.

A kinetic model adequate for circuit design:

```python
import numpy as np
from scipy.integrate import solve_ivp

def toehold_rate(length, dg_toehold_per_nt=-1.7, k_max=6e6, k_blunt=1.0):
    """Empirical toehold-length dependence of displacement rate.

    Below saturation, rate rises ~exponentially with toehold binding energy;
    above ~6 nt it plateaus at the hybridization-limited rate.
    """
    if length == 0:
        return k_blunt
    dg = dg_toehold_per_nt * length
    k = k_max * np.exp(min(0.0, (dg + 7.0) / 0.6))   # 0.6 kcal/mol ~ RT at 37C
    return float(np.clip(k, k_blunt, k_max))

def simulate_displacement_cascade(n_stages, input_conc=10e-9, gate_conc=100e-9,
                                  toehold_nt=5, leak_rate=1.0, t_end=7200):
    """Cascade of n irreversible displacement stages with blunt-end leak.

    Species per stage: gate G_i, output O_i. Input drives stage 0.
    Leak: every gate releases output spontaneously at leak_rate (M^-1 s^-1)
    on collision with any strand, modelled here as a pseudo-first-order term.
    """
    k = toehold_rate(toehold_nt)

    def rhs(t, y):
        G = y[:n_stages]
        O = y[n_stages:]
        dG = np.zeros(n_stages)
        dO = np.zeros(n_stages)
        driver = np.concatenate(([y[2 * n_stages]], O[:-1]))
        for i in range(n_stages):
            flux = k * driver[i] * G[i]
            leak = leak_rate * gate_conc * G[i]
            dG[i] = -(flux + leak)
            dO[i] = flux + leak
        dIn = -k * y[2 * n_stages] * G[0]
        return np.concatenate([dG, dO, [dIn]])

    y0 = np.concatenate([np.full(n_stages, gate_conc),
                         np.zeros(n_stages), [input_conc]])
    sol = solve_ivp(rhs, (0, t_end), y0, method="LSODA",
                    dense_output=True, rtol=1e-8, atol=1e-16)
    O_final = sol.y[n_stages:2 * n_stages, -1]
    return dict(output=float(O_final[-1]),
                fraction_of_gate=float(O_final[-1] / gate_conc),
                sol=sol)

for n in (1, 2, 4, 8):
    on = simulate_displacement_cascade(n, input_conc=10e-9)
    off = simulate_displacement_cascade(n, input_conc=0.0)
    print(f"stages={n}  ON={on['output']:.2e}  OFF(leak)={off['output']:.2e}  "
          f"ratio={on['output']/max(off['output'],1e-18):.1f}")
```

The printed ratio falls as stages are added, which is the central scaling problem of the field and the subject of the next section.

## Leak

Leak is output produced without input. Its sources, in order of practical importance:

**Blunt-end strand displacement.** A gate's duplex can be invaded without a toehold at rate $\sim 1$ M⁻¹s⁻¹. With gates at 100 nM and reactions running for hours, the integrated leak is substantial: $k[\mathrm{G}][\mathrm{X}]t$ with $k=1$, $[\mathrm{G}]=[\mathrm{X}]=10^{-7}$ M and $t = 10^4$ s gives $10^{-10}$ M of spurious product, which is 0.1% of the gate — tolerable for one stage, fatal for a cascade where each stage amplifies the previous stage's leak.

**Synthesis impurities.** Truncated strands (Ch. 315) lacking their 3′ or 5′ terminal bases present spurious toeholds on gate complexes. This is often the dominant leak in practice and is why purified (PAGE or HPLC) strands materially improve circuit performance.

**Incorrect stoichiometry during annealing.** Excess of one strand in a gate complex leaves unbound strands that act as spurious inputs. Gates are annealed with the "top" strand limiting so that excess is always of the strand that does nothing.

Leak mitigation, each with its cost:

| Mitigation | Mechanism | Cost |
|---|---|---|
| Clamp domains | 1–2 bp mismatched or extra bases at the blunt end block spontaneous invasion | small reduction in intended rate |
| Purified strands | removes truncation products | synthesis cost |
| Threshold / drain gates | absorb sub-threshold signal stoichiometrically | consumes signal; sets a detection floor |
| Lower concentration | leak is second order, signal pathway also second order | slower circuits |
| Non-natural base pairs | engineered pairs excluded from spurious interactions | custom synthesis; limited availability |
| Two-domain / localized designs | reduce the number of free diffusing species | design complexity |

Thresholding is the one that scales. A threshold gate has a longer toehold than the signal-consuming gate, so it reacts faster and absorbs the first $T$ molarity of signal before any passes to the downstream gate. Setting $T$ above the expected leak makes a circuit's OFF state exactly zero rather than small, at the cost of subtracting $T$ from the ON signal.

## Seesaw gates

The seesaw motif is the engineering realization that made multi-layer DNA circuits work. Every node is the same physical motif — a gate strand with two recognition domains flanking a central toehold, plus fuel — so the circuit is built from one component type with different sequences. Operations available at a node: catalysis (fuel regenerates the gate so one input molecule turns over many outputs), thresholding, and reporting.

Composition rules in the seesaw abstraction:

- **Dual-rail logic.** Each logical variable is represented by two species, one for TRUE and one for FALSE, so that NOT is wiring (swap the rails) rather than a gate. This doubles the species count and eliminates the need for an inverting gate, which strand displacement cannot implement directly because displacement only produces output, never removes it.
- **AND and OR by thresholding.** A node summing two inputs with a threshold at 1.5 input-units is an AND; a threshold at 0.5 is an OR. Logic is therefore set by a concentration, which is a continuous design parameter rather than a topological choice.
- **Fan-out by stoichiometry.** One node's output can drive several downstream nodes if enough output is produced, which requires catalytic turnover and sufficient fuel.
- **Signal restoration.** Each node's threshold plus catalysis restores a degraded signal to a full logic level, which is what permits depth greater than two or three.

Dual-rail is the structural reason DNA circuit species counts grow quickly: a $k$-input, $m$-gate Boolean circuit needs $O(m)$ nodes but $2\times$ the signal species, plus a threshold and a fuel species per node, so a 10-gate circuit is tens of distinct strands, all of which must be mutually orthogonal (Ch. 322).

## Compiling chemical reaction networks to DNA

Any chemical reaction network with unimolecular and bimolecular reactions can be approximated by a DNA strand displacement system. The construction: represent each formal species by a signal strand, and implement each formal reaction by a cascade of displacement steps through intermediate gate complexes, with fuel species supplying the thermodynamic drive. Reaction rate constants are tuned by toehold lengths.

Significance: it makes CRNs a *programming language* for molecular systems. A designer specifies dynamics as a CRN — an oscillator, a consensus protocol, a feedback controller, a polynomial computation — and the compiler emits sequences. Tools in this family (the DSD language and its compiler, Peppercorn/`peppercornenumerator` for domain-level enumeration, `nuskell` for translation and verification) implement both directions: compile a CRN to DNA, and enumerate the actual reaction network a given DNA system implements.

The verification problem this creates is non-trivial: the emitted DNA system has many more species and reactions than the formal CRN, and whether it correctly implements the formal CRN is a formal question. Pathway-decomposition approaches (Shin, Thachuk and Winfree, arXiv:1411.0782) define a notion of correctness by decomposing the implementation's trajectories into formal reactions and checking that the resulting formal behaviours match, and domain-level enumerators (Grun et al., arXiv:1505.03738) generate the complete reachable network including unintended pathways so that verification has something to run on.

```python
# Domain-level enumeration of unintended pathways, with peppercornenumerator
from peppercornenumerator import Enumerator, read_pil

system = """
length t = 5
length a = 15
length b = 15
length c = 15

# Gate: a b held by complement, with toehold t exposed
G = a b c( + ) t*
X = t a
"""
complexes, reactions = read_pil(system)
enum = Enumerator(list(complexes.values()), list(reactions))
enum.k_slow = 1e-4          # include slow (blunt-end) pathways
enum.enumerate()
print(f"{len(list(enum.complexes))} complexes, "
      f"{len(list(enum.reactions))} reactions reachable")
for rxn in enum.reactions:
    if rxn.rate_constant[0] < 1e2:
        print("slow/leak pathway:", rxn)
```

Setting `k_slow` to include blunt-end pathways is what turns the enumerator from a check on the intended design into a leak audit: the reactions it then reports are the spurious ones, and their count grows combinatorially with the number of species, which is the formal counterpart of the empirical scaling problem.

## Localized and spatially organized circuits

Tethering circuit components to an origami surface (Ch. 322) changes the kinetics qualitatively. Reactants held at a defined separation have a high effective local concentration and do not have to find each other by bulk diffusion, so cascades run faster and leak between non-adjacent components falls because they never meet. The trade-off is that a localized circuit is a single-copy device whose output is one molecule's worth of signal, so readout requires either amplification or single-molecule detection, and the circuit cannot be reused without resetting every component in place.

## Operating in biological environments

Taking strand displacement from a buffer into serum, lysate or a cell introduces failure modes absent *in vitro*: nucleases degrade unprotected strands, endogenous nucleic acids provide spurious complementarity, and Mg²⁺ is far lower than the 10–12 mM typical of *in vitro* circuits. Current approaches: chemical modification of backbones (phosphorothioate, 2′-O-methyl, LNA) to resist nucleases, non-natural base pairs (bioRxiv 10.1101/2025.06.28.662084) to place circuit interactions outside the natural four-letter alphabet and thereby outside competition with cellular nucleic acids, and genetically encoded RNA strand-exchange circuits (bioRxiv 10.1101/2025.09.24.678369) that are transcribed in the cell rather than delivered, trading delivery for the loss of precise stoichiometric control. Cross-domain modelling efforts (bioRxiv 10.64898/2026.07.22.739222) aim at making toehold-mediated strand-exchange circuits interoperable between the DNA nanotechnology and engineering biology tool stacks, which is a prerequisite for designing a circuit whose components are partly delivered and partly transcribed.
