# Chapter 333 - Protein-Level Circuits

- [The speed argument](#the-speed-argument)
- [Protease-based circuits](#protease-based-circuits)
- [Degron and stability circuits](#degron-and-stability-circuits)
- [Phosphorylation circuits](#phosphorylation-circuits)
- [Protein switches and allosteric sensors](#protein-switches-and-allosteric-sensors)
- [Where post-translational circuits are used](#where-post-translational-circuits-are-used)

## The speed argument

A transcriptional circuit's response time is bounded below by transcription, translation, and the dilution or degradation of the output protein. For a stable protein in a cell doubling every 30 minutes, the output's time constant is ~30 minutes; with a degradation tag, a few minutes. A transcriptional cascade's layer delay is therefore minutes at best and tens of minutes typically.

Post-translational circuits operate on already-synthesized proteins. A protease cleaving a substrate, a kinase phosphorylating a target, or a degron being exposed happens on a timescale of seconds to minutes and does not require new synthesis. The cost: the circuit's components must be pre-expressed and maintained, so the circuit consumes resources continuously whether or not it is computing, and its state is held in protein modification rather than in expression level.

| Property | Transcriptional | Post-translational |
|---|---|---|
| Layer delay | minutes to tens of minutes | seconds to minutes |
| Resting burden | low (off-state is cheap) | high (components always expressed) |
| State variable | concentration | modification state / cleavage state |
| Orthogonal part supply | tens of repressors | tens of protease–site pairs; kinase specificity is poor |
| Amplification | high (one TF, many transcripts) | stoichiometric unless enzymatic |
| Works in cells without transcription | no | yes (enucleated cells, synaptic compartments, cell-free) |

## Protease-based circuits

The architecture that has produced the most complete post-translational logic. The elements:

- **Proteases with orthogonal recognition sites.** Viral proteases (TEV from tobacco etch virus, TVMV, SuMMV, HCV NS3, and relatives from the potyvirus family) recognize 6–7 residue sites with high specificity, cleave only their own site, and are small enough to express readily. A set of such proteases with mutually orthogonal sites is the part library.
- **Protease-cleavable degrons.** A degron (a sequence targeting a protein for proteasomal or ClpXP degradation) placed behind a protease site; cleavage either exposes or removes the degron, so a protease controls a target's stability.
- **Split proteases.** A protease split into two fragments that reconstitute on induced proximity, so protease activity becomes an AND of two inputs.
- **Protease–substrate cascades.** One protease's cleavage activates another protease (by removing an inhibitory domain or by reconstituting a split form), giving layered logic.

The gate set this provides is complete. A protease cleaving a degron off a reporter is an activating gate; a protease cleaving a reporter itself, or exposing a degron on it, is an inverting gate. Split proteases give AND directly. Published circuits combine these into multi-input logic and into feedback loops, with response times of minutes.

```python
import jax, jax.numpy as jnp
import diffrax

def protease_circuit(t, y, args):
    """Two-input protease AND with degron-controlled output.

    Inputs drive two halves of a split protease; reconstituted protease
    cleaves a degron off the reporter, stabilizing it.
    """
    (k_assoc, k_dissoc, kcat, Km, k_syn_rep, k_deg_fast, k_deg_slow,
     mu, in1_fn, in2_fn) = args
    pa, pb, prot, rep_degron, rep_stable = y
    u1, u2 = in1_fn(t), in2_fn(t)

    assoc = k_assoc * pa * pb
    dissoc = k_dissoc * prot
    cleave = kcat * prot * rep_degron / (Km + rep_degron)

    dpa = u1 - assoc + dissoc - mu * pa
    dpb = u2 - assoc + dissoc - mu * pb
    dprot = assoc - dissoc - mu * prot
    drep_d = k_syn_rep - cleave - (k_deg_fast + mu) * rep_degron
    drep_s = cleave - (k_deg_slow + mu) * rep_stable
    return jnp.array([dpa, dpb, dprot, drep_d, drep_s])

def truth_table(levels=(0.0, 1.0), t_end=120.0):
    out = {}
    for u1 in levels:
        for u2 in levels:
            args = (10.0, 0.1, 5.0, 1.0, 1.0, 2.0, 0.05, 0.023,
                    lambda t, v=u1: v, lambda t, v=u2: v)
            y0 = jnp.zeros(5)
            sol = diffrax.diffeqsolve(
                diffrax.ODETerm(protease_circuit), diffrax.Kvaerno5(),
                t0=0.0, t1=t_end, dt0=1e-3, y0=y0, args=args,
                stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-10),
                max_steps=10**6, saveat=diffrax.SaveAt(t1=True))
            out[(u1, u2)] = float(sol.ys[0, 4])
    on = min(v for k, v in out.items() if all(k))
    off = max(v for k, v in out.items() if not all(k))
    return out, dict(on_min=on, off_max=off, ratio=on / max(off, 1e-12))

def response_time(args, threshold=0.5, t_end=120.0):
    """Time to reach `threshold` of final output after input onset."""
    import numpy as np
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(protease_circuit), diffrax.Kvaerno5(),
        t0=0.0, t1=t_end, dt0=1e-3, y0=jnp.zeros(5), args=args,
        stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-10),
        max_steps=10**6, saveat=diffrax.SaveAt(ts=jnp.linspace(0, t_end, 1200)))
    y = np.asarray(sol.ys[:, 4])
    final = y[-1]
    idx = np.argmax(y >= threshold * final)
    return float(np.asarray(sol.ts)[idx])
```

The on/off ratio from `truth_table` is set by the split protease's dissociation constant relative to the leak: spontaneous reconstitution of the two fragments without input is the dominant OFF-state leak, and it is reduced by choosing a split site that gives fragments with low intrinsic affinity, at the cost of requiring stronger induced proximity.

**Dependencies on the host.** Protease circuits run on the host's degradation machinery. The degron must be read by the host's proteasome (eukaryotes) or by ClpXP/Lon (bacteria), and those machines are shared and saturable: a circuit that generates many degron-tagged substrates queues at the protease and couples all tagged proteins in the cell — the same resource-competition pathology as Ch. 313, in a different resource. The measurable signature is that adding a second degron-tagged protein slows the first one's degradation.

## Degron and stability circuits

Degrons give a direct handle on protein concentration without transcription:

- **Constitutive degrons.** ssrA/LAA tags in bacteria, N-end rule degrons, PEST sequences. Used to shorten a protein's half-life so that a transcriptional circuit's dynamics become observable (Ch. 314, Ch. 330).
- **Conditional degrons.** Auxin-inducible degron (AID), where an auxin-dependent F-box protein (TIR1) recruits the tagged protein to the ubiquitin ligase only in the presence of auxin; dTAG and related chemical-induced proximity systems. Degradation within minutes, reversible on ligand removal.
- **Light-controlled degrons.** A photoreceptor domain caging a degron so that illumination exposes it, giving degradation with spatial and temporal control.
- **Protease-gated degrons.** As above — the link between protease circuits and stability control.

The design value of degrons is that they act on the *existing* pool, so the response is not limited by synthesis. The design cost is that the system's components (TIR1, the ligase adaptors) must be expressed, and that off-target degradation of untagged proteins and basal degradation of tagged ones set the dynamic range.

## Phosphorylation circuits

Two-component systems (a sensor histidine kinase and a response regulator) are the bacterial phospho-signalling module and the natural substrate for engineering: the kinase's sensor domain and the regulator's output domain are modular, so chimeric kinases sensing a new input and regulators driving a new promoter can be built. Specificity between kinase and its cognate regulator is determined by a small set of coevolving interface residues, which have been mapped well enough that rewiring specificity is a design rather than a screen.

Limits: the number of mutually orthogonal two-component pairs usable in one cell is small, because cross-phosphorylation between non-cognate pairs is common; and kinases are membrane proteins whose expression level is constrained by membrane capacity.

In eukaryotes, engineering phosphorylation circuits is harder because kinase specificity is low and the signalling network is densely connected, so an introduced kinase perturbs endogenous pathways. The workaround that has succeeded is importing a bacterial phosphotransfer module into mammalian cells specifically because it is orthogonal to the mammalian network — the design principle behind phosphorylation-driven synthetic receptors (Ch. 350).

## Protein switches and allosteric sensors

A protein switch changes activity in response to a ligand or a conformational input. Construction routes:

| Route | Mechanism | Design maturity |
|---|---|---|
| Domain insertion | insert a sensor domain into a surface loop of the output protein so binding perturbs the active site | empirical; library screening of insertion sites |
| Split-protein complementation | split the output protein; reconstitution on induced proximity restores activity | well established (split luciferase, split TEV, split Cas9) |
| Autoinhibition relief | fuse an inhibitory peptide by a linker that is cleaved or displaced on input | design-friendly |
| Computational allosteric design | design a conformational switch de novo | now feasible with deep-learning design methods (Track B, Part XVI) |
| Chemically induced dimerization | rapamycin/FKBP-FRB, abscisic acid, gibberellin systems | the standard proximity input |

Split-protein complementation is the workhorse because it converts any proximity input into any enzymatic output, and because split sites for common outputs are catalogued. Its limitation is spontaneous reconstitution, which sets the OFF level, and the fact that a split protein's halves are often unstable alone, so their expression levels are not independent.

De novo designed switches are the development that changes this category: protein design methods can now produce binders and conformational switches to specification, so the sensor and the actuator can be designed rather than discovered. The chapters in Part XVI cover the methods; the relevance here is that the part-supply bottleneck that limits every other circuit layer — tens of orthogonal repressors, tens of protease–site pairs, a handful of two-component pairs — is the one bottleneck that protein design plausibly removes.

## Where post-translational circuits are used

- **Speed-critical applications.** Signalling that must respond within seconds, such as feedback on a fast metabolic flux.
- **Transcription-independent contexts.** Cell-free systems without transcription, enucleated cells, local compartments such as dendrites or axons.
- **Receptor signal processing.** The output of a synthetic receptor is a proximity or cleavage event, so the first stage of processing it is necessarily post-translational (Ch. 350, Ch. 351).
- **Safety switches.** A kill switch triggered post-translationally acts faster than one requiring new transcription (Ch. 352, Ch. 359).

Where they are not used: anywhere the resting burden matters, and anywhere requiring large amplification, since post-translational steps are stoichiometric unless the modifier is catalytic and the substrate is in excess. The practical pattern in realized systems is a hybrid — post-translational processing at the input for speed, feeding a transcriptional layer for amplification and memory.
