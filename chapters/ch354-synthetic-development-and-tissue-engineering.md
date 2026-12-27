# Chapter 354 - Synthetic Development and Tissue Engineering

- [The objective](#the-objective)
- [The primitives](#the-primitives)
- [Designing a developmental programme](#designing-a-developmental-programme)
- [Material-to-cell signalling](#material-to-cell-signalling)
- [Synthetic morphogen systems](#synthetic-morphogen-systems)
- [Organoid patterning](#organoid-patterning)
- [The honest assessment](#the-honest-assessment)

## The objective

Natural development builds structure from a single cell through local rules: cells signal to neighbours, interpret gradients, differentiate, move, and change their adhesion. Synthetic development asks whether those rules can be written rather than inherited — whether a designed circuit in a starting cell population produces a specified multicellular structure.

The engineering motivation is organ and tissue construction. The scientific motivation is a test of whether the rules of development are understood well enough to be specified, which is a stronger test than explaining a structure after the fact.

## The primitives

| Primitive | Natural mechanism | Synthetic implementation |
|---|---|---|
| Local signalling | Notch–Delta, juxtacrine ligands | synNotch with a surface-bound ligand (Ch. 350) |
| Long-range signalling | morphogen gradients (Wnt, Shh, BMP) | secreted orthogonal ligands with designed receptors (Ch. 353) |
| Positional interpretation | threshold responses to morphogen concentration | band-pass receivers; thresholded transcription (Ch. 330) |
| Differential adhesion | cadherin expression levels | synNotch-driven cadherin expression |
| Cell-fate switching | transcription factor networks with bistability | toggle switches; TF overexpression (Ch. 329) |
| Proliferation and death control | growth factor dependence, apoptosis | inducible proliferation genes; safety switches (Ch. 352) |
| Mechanics and motility | cytoskeletal regulation, matrix remodelling | less developed; largely absent from synthetic circuits |

Differential adhesion is the primitive that makes synthetic morphogenesis work. Cells with different cadherin types or levels sort spontaneously — the differential adhesion hypothesis — so a circuit that makes cadherin expression depend on a received signal converts a signalling pattern into a physical rearrangement. This is the mechanism behind the synthetic multicellular structures that self-organize into layered spheres and more complex forms: a synNotch circuit in which contact with a sender drives both a cadherin and a second ligand produces, from a mixed population, a structure with concentric differentiated layers.

## Designing a developmental programme

```python
import numpy as np

class SyntheticMorphogenesis:
    """Agent model of synNotch-driven sorting: contact signalling drives
    adhesion and a secondary ligand, giving layered self-organization.
    """

    def __init__(self, n_cells=400, seed=0, box=20.0):
        rng = np.random.default_rng(seed)
        self.pos = rng.uniform(0, box, size=(n_cells, 2))
        self.box = box
        self.state = np.zeros(n_cells, dtype=int)          # 0 = naive
        self.state[rng.choice(n_cells, size=n_cells // 10, replace=False)] = 1  # senders
        self.cadherin = np.where(self.state == 1, 1.0, 0.1)
        self.ligand = np.where(self.state == 1, 1.0, 0.0)
        self.signal = np.zeros(n_cells)

    def neighbours(self, radius=1.5):
        d = np.linalg.norm(self.pos[:, None, :] - self.pos[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        return d < radius, d

    def step(self, dt=0.1, k_signal=1.0, k_decay=0.2,
             cadherin_gain=2.0, adhesion_strength=0.4, noise=0.02, rng=None):
        rng = rng or np.random.default_rng(0)
        contact, d = self.neighbours()

        # juxtacrine signalling: received signal is ligand on contacting cells
        received = (contact * self.ligand[None, :]).sum(axis=1)
        self.signal += dt * (k_signal * received - k_decay * self.signal)

        # circuit: signal above threshold -> differentiate, raise cadherin,
        # express the next ligand (a propagating programme)
        newly = (self.signal > 1.0) & (self.state == 0)
        self.state[newly] = 2
        self.cadherin = np.where(self.state == 2,
                                 0.1 + cadherin_gain * np.tanh(self.signal),
                                 self.cadherin)
        self.ligand = np.where(self.state == 2, 0.5, self.ligand)

        # differential adhesion: like-cadherin pairs attract more strongly
        force = np.zeros_like(self.pos)
        idx_i, idx_j = np.where(contact)
        for i, j in zip(idx_i, idx_j):
            vec = self.pos[j] - self.pos[i]
            dist = max(np.linalg.norm(vec), 1e-6)
            affinity = min(self.cadherin[i], self.cadherin[j])
            # attract if adhesive and not too close; repel below hard-core radius
            f = adhesion_strength * affinity * (dist - 1.0) if dist > 0.9 \
                else -2.0 * (0.9 - dist)
            force[i] += f * vec / dist
        self.pos += dt * force + noise * rng.normal(size=self.pos.shape)
        self.pos = np.clip(self.pos, 0, self.box)

    def layer_metric(self):
        """Radial ordering: are differentiated cells shelled around senders?"""
        centre = self.pos[self.state == 1].mean(axis=0) if (self.state == 1).any() \
            else self.pos.mean(axis=0)
        r = np.linalg.norm(self.pos - centre, axis=1)
        return dict(mean_r_sender=float(r[self.state == 1].mean()),
                    mean_r_differentiated=float(r[self.state == 2].mean())
                    if (self.state == 2).any() else None,
                    mean_r_naive=float(r[self.state == 0].mean())
                    if (self.state == 0).any() else None,
                    n_differentiated=int((self.state == 2).sum()))

sim = SyntheticMorphogenesis()
rng = np.random.default_rng(1)
for _ in range(600):
    sim.step(rng=rng)
print(sim.layer_metric())
```

The model reproduces the mechanism rather than any particular published structure: contact signalling propagates outward from senders, differentiated cells raise their adhesion and become a cohesive shell, and the radial ordering in `layer_metric` is the readout. The parameters that matter most are the signalling threshold relative to the contact number (which sets how far the programme propagates) and the adhesion ratio between states (which sets whether sorting occurs at all).

## Material-to-cell signalling

Extending the input layer beyond cells: a synthetic receptor whose ligand is immobilized on a material rather than on a cell. Because synNotch requires a surface-bound ligand and force (Ch. 350), a ligand patterned on a hydrogel, a fibre or a printed scaffold activates receiver cells in contact with it.

This converts material patterning into gene expression patterning, and it is the cleanest available route to spatial control of differentiation in an engineered construct: the designer patterns the material with standard fabrication methods — photolithography, bioprinting, microcontact printing — and the cells read the pattern. The control is external and persistent, unlike a morphogen gradient that the cells themselves must establish and maintain.

Design parameters: ligand surface density (which sets receptor occupancy and therefore whether the force threshold is reached), ligand presentation geometry and tether length (which set whether force can be transmitted), material stiffness (since force transmission requires the ligand to resist being pulled), and degradation rate if the material is resorbable.

The constraint that stiffness imposes is specific to mechanically-activated receptors: a ligand tethered to a soft gel yields rather than resisting, so no force develops and the receptor does not activate. A synNotch-based material interface therefore requires a stiffness above a threshold, which conflicts with the soft matrices many tissue types require.

## Synthetic morphogen systems

Building a gradient rather than relying on a material pattern requires a source, a diffusible ligand, and degradation or sequestration setting the length scale (Ch. 353). The additions that make a synthetic gradient behave like a developmental one:

- **Self-enhanced degradation.** Receivers that respond to the morphogen by upregulating its degradation sharpen boundaries and make the pattern robust to variation in source strength. Without it, pattern position is proportional to source output, so a twofold change in source cells shifts every boundary.
- **Feedback on the source.** A reaction–diffusion arrangement in which the receiver's output feeds back on the sender produces the Turing-type instabilities that generate periodic patterns from uniform fields; realized synthetic Turing systems in bacteria exist and the patterns are coarse and variable.
- **Multiple morphogens with different length scales.** Two gradients with different $\lambda$ give two-dimensional positional information, which is what distinguishes a position from a distance.

## Organoid patterning

Organoids self-organize but do not do so reproducibly: the same protocol produces organoids with variable size, composition and architecture, because the initial symmetry breaking is stochastic. Synthetic circuits address this by *imposing* the symmetry break:

- A sender population introduced at a defined position or ratio establishes an axis.
- Material-patterned ligands define a boundary before the organoid forms.
- Inducible expression of a fate-determining TF in a controlled subpopulation sets an initial condition rather than waiting for one.

The measurable objective is reproducibility — the variance in architecture across organoids from one batch — and this is the metric by which a synthetic-development intervention should be judged, rather than by whether a desired structure appeared at all.

## The honest assessment

**Demonstrated:** multicellular structures that self-organize into reproducible layered architectures from designed synNotch-plus-cadherin circuits; spatial control of differentiation by material-presented ligands; synthetic morphogen gradients with threshold-interpreting receivers; circuits that impose symmetry breaking in organoids.

**Not demonstrated:** a designed circuit producing a functional tissue with the cell-type composition and architecture of a natural one; control of mechanics, motility and matrix remodelling as circuit outputs; programmes that run for the duration of real development without silencing (Ch. 349).

The gap that matters most is the last primitive in the table. Natural morphogenesis is as much mechanical as it is transcriptional — cells migrate, tissues fold, matrix is remodelled under tension — and synthetic circuits currently control transcription and adhesion and essentially nothing else. A circuit that specifies a signalling pattern and an adhesion pattern specifies a sorted aggregate, not a folded tissue. Part XXXIV's tissue models are where the mechanical description lives, and connecting a designed circuit to it is the open problem in this area.
