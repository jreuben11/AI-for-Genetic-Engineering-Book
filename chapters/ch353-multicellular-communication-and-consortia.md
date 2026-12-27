# Chapter 353 - Multicellular Communication and Consortia

- [Why distribute a circuit](#why-distribute-a-circuit)
- [Bacterial consortia](#bacterial-consortia)
- [Mammalian synthetic communication](#mammalian-synthetic-communication)
- [Keeping a consortium together](#keeping-a-consortium-together)
- [Spatial patterning](#spatial-patterning)
- [Synthetic cells as senders](#synthetic-cells-as-senders)
- [Division of labour](#division-of-labour)

## Why distribute a circuit

A circuit split across cell types gains three things that a single-cell circuit cannot have: each cell carries a fraction of the total expression burden, so resource competition becomes competition between populations rather than within a cell (Ch. 313); parts can be reused in different cells without cross-talk, relaxing the orthogonal-part supply limit (Ch. 328); and the system acquires spatial structure, so position becomes a computational variable (Ch. 354).

It loses: speed, because communication requires secretion, diffusion and reception; precision, because signal levels depend on population ratios and cell density; and stability, because differential growth changes the composition of the consortium over time.

## Bacterial consortia

Quorum-sensing systems supply the communication layer. An acyl-homoserine lactone (AHL) synthase produces a diffusible signal; a cognate receptor–activator detects it and drives a promoter.

| System | Signal | Orthogonality notes |
|---|---|---|
| LuxI/LuxR | 3OC6-HSL | the original; cross-talks with several others |
| LasI/LasR | 3OC12-HSL | long acyl chain; partial cross-talk with Lux |
| RhlI/RhlR | C4-HSL | short chain; relatively distinct |
| RpaI/RpaR | pC-HSL (aryl) | aryl signal; good orthogonality to acyl systems |
| CinI/CinR, TraI/TraR, EsaI/EsaR | various AHLs | curated orthogonal sets exist with measured cross-talk matrices |

Cross-talk in AHL systems is substantial and asymmetric: a receptor often responds to several AHLs with different sensitivities, and a synthase often produces several species. The usable number of orthogonal channels, measured by the crosstalk-matrix procedure of Ch. 342, is a handful rather than a dozen — and signals with distinct chemistry (aryl versus acyl) are the ones that separate cleanly.

Non-AHL channels extend the set: peptide-based quorum systems from Gram-positive bacteria, which use exported peptides and membrane receptors rather than diffusing through the membrane; and gaseous or volatile signals (H₂O₂, acetate, pH) that travel further and are correspondingly less specific.

## Mammalian synthetic communication

Mammalian cells have no quorum-sensing equivalent, so the communication layer must be built. The requirement is a secreted ligand orthogonal to every endogenous mammalian ligand, paired with a receptor orthogonal to every endogenous receptor (Ch. 350).

**Secreted coiled-coil ligands.** The approach that has produced a scalable orthogonal platform: designed coiled-coil peptides, which bind their designed partners with defined specificity and affinity, assembled into multidomain secreted proteins. One domain binds the receiver cell's receptor; others provide specificity, multimerization or a linker. Because coiled-coil interaction specificity is a designed, computable property, an orthogonal set is *constructed* rather than mined — which is what makes the platform scalable, in contrast to the AHL case (bioRxiv 10.1101/2023.01.18.524631).

With orthogonal sender–receiver pairs available, multicellular logic follows:

- **Three-population AND logic.** Two sender populations each secrete a different ligand; a receiver population responds only when both are present. This distributes an AND gate across three cell types, so no single cell carries both input modules.
- **Receptor cascades.** A receiver population that is also a sender passes a signal on, so genetic load is distributed across a chain of engineered cell lines rather than stacked in one.

The load-distribution argument is quantitative: a three-layer circuit in one cell expresses all three layers' components simultaneously, while the same circuit across three populations expresses one layer per cell. For mammalian cells, where delivery capacity is the binding constraint (Ch. 352), this is often the difference between a circuit that can be delivered and one that cannot.

```python
import numpy as np
from scipy.integrate import solve_ivp

def consortium_and_gate(fractions, input_a, input_b, t_end_h=48,
                        k_secrete=1.0, k_diffuse=0.5, k_degrade_ligand=0.2,
                        K_rec=1.0, n_rec=2.0, density=1.0):
    """Three-population AND: senders A and B secrete orthogonal ligands,
    receiver responds to both.

    fractions: (f_A, f_B, f_R) summing to 1; density scales absolute cell number.
    """
    f_a, f_b, f_r = fractions

    def rhs(t, y):
        La, Lb, out = y
        dLa = k_secrete * f_a * density * input_a - k_degrade_ligand * La
        dLb = k_secrete * f_b * density * input_b - k_degrade_ligand * Lb
        rec_a = (La / K_rec) ** n_rec / (1 + (La / K_rec) ** n_rec)
        rec_b = (Lb / K_rec) ** n_rec / (1 + (Lb / K_rec) ** n_rec)
        dout = f_r * density * rec_a * rec_b - 0.1 * out
        return [dLa, dLb, dout]

    sol = solve_ivp(rhs, (0, t_end_h * 3600), [0, 0, 0], method="LSODA",
                    rtol=1e-9, atol=1e-14)
    return float(sol.y[2, -1])

def composition_sensitivity(input_states=((1, 1), (1, 0), (0, 1), (0, 0))):
    """How the AND gate's logic degrades as population ratios drift."""
    rows = []
    for f_a in (0.1, 0.2, 0.33, 0.5, 0.7):
        f_b = (1 - f_a) / 2
        f_r = 1 - f_a - f_b
        outs = {s: consortium_and_gate((f_a, f_b, f_r), *s) for s in input_states}
        on = outs[(1, 1)]
        off = max(v for s, v in outs.items() if s != (1, 1))
        rows.append(dict(f_A=f_a, f_B=round(f_b, 3), f_R=round(f_r, 3),
                         on=round(on, 4), off=round(off, 4),
                         ratio=round(on / max(off, 1e-9), 1)))
    return rows

for r in composition_sensitivity():
    print(r)
```

The output shows the characteristic weakness: logic separation depends on population composition, and because the populations grow at different rates, composition is a function of time. A consortium circuit therefore needs either composition control or a design whose logic is composition-robust over the range the populations will traverse.

## Keeping a consortium together

| Mechanism | How it works | Limitation |
|---|---|---|
| Mutual auxotrophy (syntrophy) | each population produces an amino acid or metabolite the other requires | growth rate is coupled to exchange rate; slow |
| Toxin–antitoxin cross-protection | each population protects the other | breaks if one population mutates to self-protection |
| Quorum-based growth regulation | each population inhibits its own growth above a threshold density | adds burden; the regulator must be tight |
| Compartmentalization | physical separation with controlled exchange (membranes, hydrogels, encapsulation) | restricts contact-dependent signalling |
| Continuous reinoculation | composition reset externally | not autonomous; unavailable in vivo |
| Feedback control on composition | a controller measures and corrects the ratio | requires a composition sensor; demonstrated only in bioreactors |

Mutual auxotrophy is the most-used and the most instructive: it stabilizes composition because neither population can outgrow the other, and it does so by making both grow at the slower exchange-limited rate. The stability is bought with productivity.

## Spatial patterning

A consortium in space becomes a patterning system. Senders establish a morphogen gradient, receivers interpret it with a band-pass response (Ch. 330), and the result is a spatial pattern of gene expression — the synthetic realization of positional information.

Design elements:

- **Gradient formation.** Secretion rate, diffusion coefficient and degradation rate set the gradient's length scale $\lambda = \sqrt{D/k}$. For an AHL in agar, $\lambda$ is millimetres; for a secreted protein in tissue, tens to hundreds of micrometres.
- **Interpretation.** Band-pass receivers tuned to different thresholds produce distinct bands; the sharpness of each boundary is set by the receiver's cooperativity.
- **Feedback on the gradient.** Receivers that degrade or sequester the morphogen sharpen boundaries and make the pattern robust to source strength — the self-enhanced-degradation mechanism natural systems use.

The failures are informative. Patterns in bacterial colonies are reproducible in their sequence of bands and variable in their absolute positions, because position depends on growth history and on the initial inoculation geometry, and because diffusion in a growing colony is not the diffusion assumed by the design. In vivo spatial coordination with synthetic paracrine signalling (bioRxiv 10.64898/2026.06.26.734902) is the mammalian equivalent operating in tissue, where the gradient's length scale is set by clearance and by extracellular matrix rather than by free diffusion.

## Synthetic cells as senders

The communication layer need not be made of living cells. DNA-programmable synthetic cells can communicate with mammalian cells through synthetic receptors: a synthetic-cell sender releases a diffusible protein ligand under programmable control, and an engineered mammalian receiver detects it through an orthogonal receptor (bioRxiv 10.64898/2026.11.06.764853). This couples Ch. 338's compartments to Ch. 350's receptors and has a specific advantage over a living sender — a synthetic cell does not grow, so it cannot outcompete the receiver population, and it cannot evolve away from its programme.

## Division of labour

The application where consortia are already the right answer rather than a research direction: metabolic pathways split across strains, each expressing a subset of the enzymes. The arguments are the burden argument above, plus the ability to optimize each strain's conditions separately, plus the avoidance of intermediate toxicity in a single host. The costs are intermediate transport between cells, which is often the flux bottleneck, and composition stability.

The design question for any proposed consortium is whether the communication cost is lower than the burden saved. For a pathway whose intermediate crosses membranes freely and whose enzymes are a heavy load, it is; for a pathway with a membrane-impermeable intermediate, it is not, and no amount of circuit design fixes transport.
