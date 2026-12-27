# Chapter 177 - Fragment, Linker, and Scaffold Operations

- [The operations](#the-operations)
- [Fragment growing](#fragment-growing)
- [Linker design](#linker-design)
- [Scaffold hopping](#scaffold-hopping)
- [Motif and geometry conditioning](#motif-and-geometry-conditioning)
- [Evaluation for constrained operations](#evaluation-for-constrained-operations)
- [Practical recommendation](#practical-recommendation)

Unconstrained de novo generation is the least useful and most studied configuration of generative chemistry. The constrained operations — grow this fragment, link these two, replace this core, keep this pharmacophore — are where generation delivers, because the constraint supplies the chemistry the model lacks, keeps the output near the training distribution, and matches how medicinal chemistry actually proceeds.

## The operations

| Operation | Fixed | Generated | Typical use |
|---|---|---|---|
| **Fragment growing** | a fragment and its pose | an extension at one vector | fragment-to-lead (Ch. 171) |
| **Linker design** | two or more fragments and their poses | the connecting chemistry | fragment linking, PROTACs (Ch. 200), bivalent ligands |
| **Scaffold decoration** | a core | R-groups at defined vectors | lead optimization, analogue series |
| **Scaffold hopping** | the R-groups and the pharmacophore | the core | IP escape, property fix, selectivity |
| **Fragment replacement** | the molecule minus one piece | that piece | localized optimization, metabolic soft-spot removal |
| **Motif conditioning** | a substructure anywhere in the molecule | the rest | preserving a warhead, a binding motif, a handle |

All of them are instances of one problem: sample $p(\text{molecule} \mid \text{fixed substructure}, \text{geometric constraints})$.

## Fragment growing

The 2D version is R-group enumeration against a vector; the 3D version holds the fragment's crystallographic pose and generates atoms outward. The 3D formulation is the one worth using here, because the whole value of a fragment hit is its known pose and the growth direction it implies.

Implementation in a diffusion or flow model: **inpainting**. At every denoising step, overwrite the fixed atoms with their known (noised, at the appropriate level) coordinates and types, so the model denoises only the new atoms conditioned on the fixed ones.

```python
def inpainting_step(z_t, t, fixed_mask, z_fixed_0, model, params, pocket, alpha_t, sigma_t, key):
    """One reverse step with hard conditioning on fixed atoms.
    fixed_mask: [N] boolean; z_fixed_0: ground-truth state of the fixed atoms."""
    z_pred = model.apply({"params": params}, z_t, t, pocket)       # reverse update

    # Re-noise the fixed atoms to level t and overwrite. This keeps the fixed
    # part on its own forward trajectory rather than letting the model move it.
    noise = jax.random.normal(key, z_fixed_0.shape)
    z_fixed_t = alpha_t * z_fixed_0 + sigma_t * noise
    return jnp.where(fixed_mask[:, None], z_fixed_t, z_pred)
```

Naive inpainting has a known defect: the model never sees the fixed region during *its* denoising, so the generated part can be inconsistent with it — a bond that should form does not, or the new atoms grow into the fixed ones. Remedies, in increasing effectiveness: resampling steps (Repaint-style: alternate denoising and re-noising several times per level so information propagates from the fixed region); training with the conditioning task explicitly (mask random substructures during training, which is what FLOWR and FLOWR.root do); and anisotropic priors placed at the growth site with a covariance encoding the growth direction (Ch. 175), which makes the generated atoms start in roughly the right place rather than having to migrate there.

**Autoregressive fragment diffusion** combines both ideas: grow by adding whole fragments from a vocabulary, with each fragment's position and orientation sampled by a diffusion over its rigid-body degrees of freedom, conditioned on the already-placed part. Each intermediate is a valid molecule with sensible internal geometry, because the geometry comes from the fragment rather than from the model.

## Linker design

Given two fragments with fixed poses, generate a linker. This is the operation where generative models have the clearest advantage over enumeration, because the space of chemically valid linkers that span a specific distance with a specific exit-vector geometry is large, catalogue-poor, and geometrically constrained in a way that a 2D method cannot evaluate.

The geometric specification is three numbers and two directions: the distance between attachment points, and the angles the two exit vectors make with the inter-fragment axis and with each other. A linker that is the right length but the wrong exit geometry forces strain that destroys the fragments' poses.

```python
import numpy as np

def linker_geometry(mol, anchor_a, exit_a, anchor_b, exit_b):
    """Geometric constraints a linker must satisfy, from the two fragments' poses.
    anchor_*: index of the fragment atom the linker attaches to.
    exit_*:   index of the atom (often a hydrogen) defining the exit direction."""
    pos = mol.GetConformer().GetPositions()
    pa, pb = pos[anchor_a], pos[anchor_b]
    va = pos[exit_a] - pa; va /= np.linalg.norm(va)
    vb = pos[exit_b] - pb; vb /= np.linalg.norm(vb)
    axis = pb - pa
    dist = np.linalg.norm(axis); axis /= dist
    return {
        "distance": float(dist),
        "angle_a": float(np.degrees(np.arccos(np.clip(va @ axis, -1, 1)))),
        "angle_b": float(np.degrees(np.arccos(np.clip(vb @ -axis, -1, 1)))),
        "dihedral_proxy": float(np.degrees(np.arccos(np.clip(va @ vb, -1, 1)))),
    }
```

Models that do this: DeLinker and its 3D successors condition on the distance and angle between exit vectors; DiffLinker performs equivariant 3D-conditional linker generation with a variable number of linker atoms (which is the trans-dimensional problem of Ch. 176 in its most useful instance, since linker length is exactly what must adapt); FLOWR's fragment mode handles it within the general framework.

The evaluation that matters for a linker is not validity but whether the linked molecule *retains both fragments' poses*. Generate, relax in the pocket, and measure the RMSD of each fragment from its original crystallographic position: a linker that moves either fragment by more than ~1 Å has not done its job, whatever it scores.

For PROTACs the problem is harder still, because the linker must stabilize a ternary complex rather than span a fixed geometry, and the "correct" geometry is not known in advance (Ch. 200).

## Scaffold hopping

Replace the core while preserving the decoration and the pharmacophore. Why a programme does this, the overlay and bioisostere-table methods that predate generative models, and the replacement tables themselves are in Ch. 379; what follows is the operation expressed as conditional generation.

Two formulations, differing in what is held fixed:

- **Constrained generation.** Fix the R-groups and their exit vectors, generate the core. This is the inverse of scaffold decoration and uses the same inpainting machinery, with the same defect: the core must form bonds to fixed atoms at fixed positions, so naive inpainting produces cores that reach the exit vectors with strained geometry or do not reach them at all. Exit-vector positions and directions, not just the R-group identities, have to be part of the conditioning.
- **Pharmacophore-conditioned generation.** Specify the pharmacophore features and their 3D positions, generate anything that presents them. The most general formulation and the one most prone to producing unsynthesizable answers, because nothing in the constraint rewards a makeable ring system over an exotic one.

```python
from rdkit import Chem
from rdkit.Chem import AllChem

PHARMACOPHORE_SMARTS = {
    "donor":     "[#7,#8;!H0]",
    "acceptor":  "[#7,#8;!$([#7]([#6])(=O));!$([#8]C=O)]",
    "aromatic":  "a1aaaaa1",
    "cation":    "[+,$([NX3;H2,H1;!$(N[!#6]);!$(N=*)])]",
    "anion":     "[-,$([CX3](=O)[OX1H0-,OX2H1])]",
    "hydrophobe": "[CX4;!$(C[!#6;!#1])]",
}

def pharmacophore_points(mol, conf_id=0):
    """3D pharmacophore feature positions: the constraint a scaffold hop must preserve."""
    pos = mol.GetConformer(conf_id).GetPositions()
    out = []
    for name, smarts in PHARMACOPHORE_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        for match in mol.GetSubstructMatches(patt):
            out.append({"type": name, "centre": pos[list(match)].mean(axis=0).tolist()})
    return out
```

## Motif and geometry conditioning

The general form: specify a substructure that must appear, and optionally where its atoms must sit in space. Uses beyond scaffold work:

- **Preserving a covalent warhead** at a fixed distance and trajectory from the target cysteine (Ch. 171).
- **Preserving a metal-coordinating motif** with its coordination geometry.
- **Preserving a known hinge binder** in a kinase series while varying everything else.
- **Enforcing a handle** for conjugation (a click handle, a lysine for ADC conjugation).

Interaction conditioning is the dual specification: rather than fixing atoms, fix the *interactions* — "make a hydrogen bond to this backbone NH, a hydrophobic contact with this Leu, and keep this water bridge" — and let the model choose the chemistry that achieves them. FLOWR and FLOWR.root support this directly, and it is arguably the most natural interface for a medicinal chemist, because interactions are what a chemist reasons about.

```python
def interaction_constraint(pocket_mol, residue_specs):
    """Encode desired protein-ligand interactions as a conditioning tensor.
    residue_specs: [(residue_id, atom_name, interaction_type, max_distance), ...]"""
    conf = pocket_mol.GetConformer()
    cons = []
    for res_id, atom_name, itype, dmax in residue_specs:
        idx = find_atom(pocket_mol, res_id, atom_name)
        cons.append({"anchor_xyz": list(conf.GetAtomPosition(idx)),
                     "type": itype, "max_distance": dmax})
    return cons
```

## Evaluation for constrained operations

The metrics of Ch. 173 apply, plus constraint-specific ones that are the actual measure of success:

1. **Constraint satisfaction.** Fraction of generated molecules that contain the required substructure, exactly, with the required stereochemistry. A model that "mostly" preserves the warhead has failed.
2. **Pose retention.** Per-fragment RMSD from the input pose after pocket relaxation. The number that decides whether a linker or a grown fragment is usable.
3. **Strain introduced.** Energy difference between the generated molecule in its generated conformation and its relaxed conformation (Ch. 178). Linkers are the worst offenders because a linker that spans a distance it does not naturally span is strained by construction.
4. **Novelty relative to the constraint, not to the training set.** The question is whether the generated R-group or linker differs from the known ones, not whether the whole molecule is novel — the whole molecule is trivially novel because its core was fixed.
5. **Synthetic accessibility of the operation**, not of the molecule. Growing a fragment at a vector that requires a late-stage C–H functionalization is a different proposition from growing at an amine. Retrosynthesis of the *transformation* is the relevant check.

## Practical recommendation

For a project with a known ligand or fragment and a structure, constrained generation is the configuration to use, in this order:

1. Fix what is known — the fragment pose, the pharmacophore, the warhead — and generate only what is in question.
2. Use anisotropic priors or explicit conditioning training rather than naive inpainting.
3. Relax in the pocket and filter on pose retention and strain before looking at scores.
4. Query the catalogue for the generated R-groups and linkers: a large fraction of useful answers are purchasable, and a purchasable answer is worth more than a better unpurchasable one (Ch. 156, Ch. 179).
5. Compare against bioisostere tables and MMP transformations, which encode what has actually worked and will sometimes supply the answer with no model at all.
