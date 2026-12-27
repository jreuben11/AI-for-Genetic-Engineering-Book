# Chapter 137 - Diffusion for Protein Backbones

- [Diffusing frames](#diffusing-frames)
- [Sampling and its knobs](#sampling-and-its-knobs)
- [Unconditional generation](#unconditional-generation)
- [Motif scaffolding](#motif-scaffolding)
- [Symmetric oligomers](#symmetric-oligomers)
- [Binder design](#binder-design)
- [Functional site design](#functional-site-design)
- [Limitations](#limitations)

## Diffusing frames

RFdiffusion (Watson et al., *Nature* 2023) is a denoising diffusion probabilistic model over protein backbones, where a backbone is a set of rigid residue frames: a C$\alpha$ coordinate plus an N-C$\alpha$-C orientation (Ch. 11, Ch. 129).

The forward process noises both components in their natural geometry. Translations receive isotropic 3D Gaussian noise. Orientations undergo Brownian motion on SO(3), the manifold of rotation matrices — adding Gaussian noise to the nine entries of a rotation matrix would leave the manifold and require projection at every step, whereas Brownian motion on SO(3) stays on it by construction. Training noises PDB structures for up to 200 steps and learns to reverse the process.

The loss is mean squared error between predicted and true frames, computed **without alignment**. This is a deliberate departure from RoseTTAFold's and AlphaFold2's FAPE loss (Ch. 129). FAPE is alignment-invariant, which is correct for structure prediction, where global pose is arbitrary. In diffusion the global frame is not arbitrary: the denoising trajectory must be consistent from one timestep to the next, and an alignment-invariant loss permits the model to produce a correct structure in an arbitrary pose at each step, so the trajectory does not converge.

Two training choices carried most of the performance. **Self-conditioning** feeds the model its own previous $\hat{x}_0$ prediction alongside the current noisy structure, substantially improving in-silico success — the model refines a hypothesis rather than re-deriving it. And **fine-tuning from pretrained RoseTTAFold weights** worked far better than training from random initialisation for the same compute: the structure predictor has already learned what protein geometry looks like, and the diffusion objective only has to learn to generate from it.

```python
import numpy as np

def so3_brownian_noise(R, sigma, rng=np.random.default_rng()):
    """Right-multiply a rotation by a random rotation with axis-angle magnitude ~ sigma.
    This is the forward noising step for orientations: it stays on SO(3) exactly,
    unlike adding Gaussian noise to matrix entries and re-orthogonalising."""
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    angle = rng.normal(scale=sigma)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    dR = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)   # Rodrigues
    return R @ dR

def forward_noise(frames, t, T=200, beta_max=1.0, rng=np.random.default_rng()):
    """frames: list of (R (3,3), x (3,)). Translations get Gaussian noise, rotations
    Brownian motion on SO(3), both scaled by the timestep's noise level."""
    sigma = np.sqrt(beta_max * t / T)
    return [(so3_brownian_noise(R, sigma, rng), x + rng.normal(scale=sigma, size=3))
            for R, x in frames]
```

## Sampling and its knobs

Generation starts from random frames and runs 200 reverse steps by default. Three settings trade quality, diversity and cost.

**Step count.** Fewer steps, or early stopping around steps 50-75, retains success rates while cutting compute substantially. The late steps refine local geometry that the subsequent inverse folding and refolding stages largely re-determine anyway.

**Injected noise.** Reducing the noise added at each reverse step raises success rates and lowers diversity. This is the single most important knob for campaign design: a low-noise run gives a high pass rate on structurally similar designs, a high-noise run gives a low pass rate on a diverse set. For a fixed number of wet-lab slots the diverse set usually hedges better (Ch. 136).

**Sequence design.** ProteinMPNN typically generates 8 sequences per backbone (Ch. 132).

In-silico success requires a single-sequence AlphaFold2 prediction with pAE < 5, within 2 Å backbone RMSD of the design globally, and within 1 Å on any scaffolded motif.

## Unconditional generation

Designs reach ~600 residues and are generally recapitulated by AlphaFold2 and ESMFold, with recapitulation degrading beyond ~400 residues. They span $\alpha$, $\beta$ and mixed $\alpha/\beta$ topologies and are novel relative to the PDB. Against RoseTTAFold hallucination — the preceding generation of methods, which optimised a structure predictor's confidence by gradient ascent on sequence — RFdiffusion is strongly better, and hallucination's success collapses beyond ~100 residues. Of 18 unconditional designs tested, 9 expressed solubly with CD spectra consistent with the models and high thermostability.

**Fold conditioning** supplies a target secondary-structure string and block-adjacency matrix, giving in-silico success of 42.5% for TIM barrels and 54.1% for NTF2 folds, with at least 8 of 11 tested TIM-barrel designs soluble, thermostable and model-consistent. TIM barrels matter specifically because they are the dominant enzyme scaffold, so being able to generate them on demand is a prerequisite for enzyme design (Ch. 141).

## Motif scaffolding

The central conditional task: given a functional motif — a binding helix, a catalytic arrangement, an epitope — generate a protein that holds it in the required geometry. Conditioning is by inpainting: the motif's frames are fixed at every reverse step and the rest is denoised around them.

On a 25-problem benchmark assembled from six prior studies, RFdiffusion solved 23, against 15 for hallucination and 19 for RFjoint inpainting, with a higher success rate than both alternatives on 19 of the 23 it solved.

The headline experimental result is the p53-helix binder to MDM2. The native p53 peptide binds at ~600 nM; designs scaffolding that helix bound at 0.5 nM and 0.7 nM, roughly a thousandfold improvement, with 55 of 96 designs binding at 10 µM. The mechanism is entropic: a peptide pays a conformational entropy penalty on binding, and a designed scaffold that presents the same helix pre-organised does not. This is the clearest demonstration that scaffolding a known binding element is both easier and more effective than designing recognition from scratch.

Symmetric motif scaffolding works too: C3 trimers presenting three copies of an ACE2-mimic binder were predicted by AlphaFold2 at 0.6 Å RMSD over the asymmetric unit.

## Symmetric oligomers

RFdiffusion was not trained on symmetric inputs, yet generates cyclic, dihedral, tetrahedral, octahedral and icosahedral assemblies by applying the symmetry operator to the noisy structure at every reverse step so that the denoiser only ever sees symmetric inputs. Of 608 designs tested by SEC, at least 87 matched the intended oligomeric state within the 95% confidence interval and 126 within 99%. Negative-stain EM supported several, including a C3 trimer of 350 residues per chain, expanded TIM-like barrels at C6 and C8, a D4 assembly confirmed by cryo-EM, and a 15 nm icosahedron.

Symmetrising the input rather than the architecture is worth noting as a general technique: a symmetry constraint that can be applied to the state at each step requires no change to the model, and the same device appears in symmetric sequence design through tied positions in ProteinMPNN (Ch. 132) and in symmetric oligomer materials design (Ch. 146).

## Binder design

Fine-tuned on complexes and conditioned on target hotspot residues, with an optional fold-conditioned variant, RFdiffusion was run against influenza HA, IL-7R$\alpha$, PD-L1, insulin receptor and TrkA, testing 95 designs each. The overall experimental success rate was 19% by single-point biolayer interferometry at 10 µM, with binders found for all five targets — roughly two orders of magnitude above the authors' earlier Rosetta-based pipeline. Affinities were nanomolar without optimisation, including ~30 nM for HA and IL-7R$\alpha$ binders, and a 2.9 Å cryo-EM structure of the top HA binder (28 nM) matched the design model at 0.6 Å RMSD over the binder alone.

The two-orders-of-magnitude improvement over physics-based design is the result that reoriented the field. Ch. 142 covers what came after.

## Functional site design

After fine-tuning, RFdiffusion scaffolds enzyme active sites across five EC classes, with an external potential used to model a retroaldolase substrate implicitly — the substrate is not represented as atoms, only as a repulsive/attractive field, which is precisely the limitation RFdiffusion2 and RFdiffusion3 remove (Ch. 138).

Metal-binding assemblies give the cleanest causal validation in the paper. Of 44 expressed C4 designs, 37 had the intended oligomeric state by SEC; of 36 tested by ITC, 18 bound Ni$^{2+}$ with $K_d$ from low nanomolar to low micromolar. Mutating the scaffolded histidine (H52A) abolished or sharply reduced binding in all 17 cases that expressed, establishing that binding comes from the designed coordination rather than from adventitious surface chemistry. A knockout control of this kind is what distinguishes a demonstrated designed function from a measured activity of unknown origin, and it should be standard in any design paper claiming function.

## Limitations

**Backbone only.** RFdiffusion generates protein backbones. Ligands, nucleic acids, metals and modifications are representable only as external potentials, which is a crude encoding of a precise constraint and the main reason enzyme design success rates were low in this generation.

**Motifs must be indexed and rotamer-specified.** The baseline enzyme pipeline requires sampling inverse rotamers and sequence indices for the catalytic residues, and the choice of index assignment and rotamer is a combinatorial search outside the model. RFdiffusion2 eliminates both (Ch. 138).

**Designability is not function.** Every result above is a protein that folds as designed. Whether it does chemistry is a separate question with far lower success rates (Ch. 141).

**The filter is AlphaFold2.** RFdiffusion is fine-tuned from RoseTTAFold, and both learned from the PDB. The circularity is structural and unremoved (Ch. 136, Ch. 154).
