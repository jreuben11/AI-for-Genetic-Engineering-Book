# Chapter 129 - AlphaFold2 and the Structure Prediction Revolution

- [The problem and the input](#the-problem-and-the-input)
- [Evoformer](#evoformer)
- [Structure module](#structure-module)
- [Confidence](#confidence)
- [What "solved" does and does not mean](#what-solved-does-and-does-not-mean)
- [Interpretability](#interpretability)

## The problem and the input

AlphaFold2 (Jumper et al., *Nature* 2021) is the reference system for this chapter. Given an amino acid sequence, predict the 3D coordinates of every atom. AlphaFold2's inputs are the sequence, a multiple sequence alignment of its homologs (Ch. 128), and optionally structural templates from the PDB. Its output is all-atom coordinates with per-residue and per-residue-pair confidence estimates.

Two representations are maintained throughout and exchange information at every layer. The **MSA representation** is $(N_{\mathrm{seq}}, N_{\mathrm{res}}, c_m)$ — one embedding per sequence per position. The **pair representation** is $(N_{\mathrm{res}}, N_{\mathrm{res}}, c_z)$ — one embedding per residue pair, which is where geometry lives. Every architectural element exists to move information between them or to enforce geometric consistency within the pair representation.

## Evoformer

48 blocks, each performing the following operations.

**MSA row-wise attention with pair bias.** Attention along the sequence axis within each MSA row, biased by the current pair representation. The pair representation's belief about which residues are close modulates which positions attend to each other.

**MSA column-wise attention.** Attention across sequences at a fixed position. This is where covariation enters — the operation compares what different homologs have at the same site, which is the learned analogue of DCA's column statistics.

**Outer product mean.** Project the MSA representation to the pair representation: for each residue pair $(i,j)$, take the outer product of their embeddings averaged over sequences. This is the explicit channel from covariation to geometry.

**Triangle multiplicative updates.** For each pair $(i,j)$, aggregate over all $k$ using products of $(i,k)$ and $(j,k)$ embeddings, in both "outgoing" and "incoming" orientations. This enforces the triangle inequality structurally: if $i$ is near $k$ and $j$ is near $k$, then $i$ and $j$ cannot be arbitrarily far apart. Imposing a metric-space constraint on the pair representation is what distinguishes this from generic attention over pairs.

**Triangle self-attention.** Attention over the pair representation around starting and ending nodes, with the same triangular structure, allowing learned rather than purely multiplicative propagation of distance constraints.

```python
import jax.numpy as jnp

def triangle_multiply_outgoing(z, mask, a_proj, b_proj, g_proj, out_proj, ln_in, ln_out):
    """z: (N, N, c). Updates pair (i,j) from sum_k a_ik * b_jk — the 'outgoing' edges.
    This single operation is what makes the pair representation metrically consistent."""
    z = ln_in(z)
    a = jnp.einsum("ijc,cd->ijd", z, a_proj) * jax.nn.sigmoid(jnp.einsum("ijc,cd->ijd", z, g_proj))
    b = jnp.einsum("ijc,cd->ijd", z, b_proj) * jax.nn.sigmoid(jnp.einsum("ijc,cd->ijd", z, g_proj))
    a = a * mask[..., None]; b = b * mask[..., None]
    upd = jnp.einsum("ikd,jkd->ijd", a, b)            # the triangle closure
    return jnp.einsum("ijd,de->ije", ln_out(upd), out_proj)
```

The $O(N^3 c)$ cost of the triangle operations dominates Evoformer and is why structure prediction memory scales so steeply with chain length, and why Boltz-2 invests in a specialised triangle-attention kernel and bfloat16 for the same stack (Ch. 130).

## Structure module

Eight shared-weight blocks convert the pair and single representations into coordinates.

Each residue is a **rigid frame**: a rotation and translation placing its backbone N, C$\alpha$, C atoms, with side chains parameterised by torsion angles predicted per residue. Representing a protein as a set of frames rather than as free atoms encodes the fact that backbone geometry is locally rigid and that the degrees of freedom are rotations and torsions.

**Invariant point attention (IPA)** is the attention mechanism over frames. Queries, keys and values include points in each residue's local frame; attention logits depend on the squared distances between query and key points after transformation into the global frame. Because only distances enter, the operation is invariant to global rotation and translation — the network cannot learn a preferred orientation of the molecule, which would be a wasted degree of freedom and a generalisation failure.

The loss is **FAPE** (frame-aligned point error): for every pair of (frame, atom), compute the atom's position in that frame for both prediction and ground truth and take the clamped L2 distance, averaged over all pairs. Measuring error from every frame's point of view, rather than after one global superposition, penalises local geometry errors that a global RMSD would average away, and makes the loss invariant to global pose by construction.

**Recycling** runs the whole network up to three additional times, feeding the previous iteration's pair representation and predicted C$\beta$ distances back as input. This is iterative refinement implemented as weight-shared depth: the model reconsiders the alignment given a structural hypothesis. It is also the main inference-time compute knob — more recycles improve hard targets at linear cost.

**Self-distillation** trained a second model on its own high-confidence predictions for 350,000 unlabelled Uniclust sequences, which effectively enlarged the structural training set far beyond the PDB. The same technique reappears in AlphaGenome's distillation (Ch. 120) and Boltz-2's use of high-confidence AlphaFold2 predictions (Ch. 130).

## Confidence

AlphaFold2's confidence estimates are the reason its predictions can be used rather than merely admired.

**pLDDT** is a per-residue predicted lDDT-C$\alpha$ on 0-100, trained as a classification over 50 bins. It is well calibrated against true lDDT. Conventional bands: >90 very high and suitable for fine mechanistic work; 70-90 confident backbone, side chains less certain; 50-70 low and treat with caution; <50 should not be interpreted as structure. Critically, low pLDDT in a region is itself informative — intrinsically disordered regions reliably receive low pLDDT, so the score doubles as a disorder predictor.

**PAE** (predicted aligned error) is a per-pair estimate: the expected positional error of residue $j$ when the structure is aligned on residue $i$. This is what determines whether two confidently-predicted domains are confidently positioned *relative to each other*. A two-domain protein can have pLDDT > 90 throughout and high inter-domain PAE, meaning both domains are right and their relative arrangement is unknown.

**ipTM** is the interface-focused variant used for complexes, and it is the standard screen in binder design campaigns (Ch. 142).

```python
import numpy as np

def domain_confidence(pae: np.ndarray, plddt: np.ndarray, domains: dict[str, slice]):
    """Report intra-domain and inter-domain confidence separately.
    A single mean pLDDT over a multi-domain protein hides the question that matters."""
    rep = {}
    for n, s in domains.items():
        rep[f"plddt[{n}]"] = float(plddt[s].mean())
        rep[f"pae[{n},{n}]"] = float(pae[s, s].mean())
    names = list(domains)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = np.concatenate([pae[domains[a], domains[b]].ravel(),
                                    pae[domains[b], domains[a]].ravel()])
            rep[f"pae[{a},{b}]"] = float(inter.mean())   # >10 A: relative pose unresolved
    return rep
```

## What "solved" does and does not mean

AlphaFold2 reached experimental accuracy for the median single-domain protein at CASP14, and the AlphaFold Protein Structure Database now covers over 200 million sequences. Five limitations bound what that result licenses.

**One structure, not an ensemble.** AlphaFold2 predicts a single conformation. Proteins are dynamic: allosteric proteins have multiple functional states, transporters alternate between inward- and outward-facing, kinases have active and inactive conformations. The prediction is typically the dominant or the most-represented-in-the-PDB state, with no indication that others exist. MSA subsampling and clustering can elicit alternative states, and ensemble-trained successors (Boltz-2's NMR and MD supervision, Ch. 130) address it directly, but a single AlphaFold2 model is not a conformational ensemble and should not be used as one.

**Point mutations are largely invisible.** Feeding a mutant sequence usually returns essentially the wild-type structure, because the MSA — which dominates the prediction — barely changes. AlphaFold2 is therefore not a $\Delta\Delta G$ predictor and not a variant effect predictor in its own right (Ch. 121, Ch. 133). The models built on its architecture for that purpose (AlphaMissense) train explicitly on variant labels.

**Accuracy tracks alignment depth.** For targets with shallow or no alignment, accuracy falls substantially. Orphan proteins, fast-evolving viral proteins, antibody CDR loops and de novo designs are the hard cases, and the last of these is exactly what Part XVI generates — which is why designed structures are evaluated by self-consistency between a designer and a predictor rather than by prediction accuracy alone (Ch. 136).

**Complexes needed a separate model.** AlphaFold-Multimer added paired MSAs and complex-specific training; AlphaFold3 unified this (Ch. 130). Accuracy for protein-protein interfaces remains well below monomer accuracy, especially for transient and weak complexes.

**It does not predict function.** A structure constrains function but does not determine it. Cofactors, post-translational modifications, oligomeric state, membrane environment and partner proteins all matter and were not inputs.

## Interpretability

Sparse autoencoders applied to ESMFold's trunk (arXiv:2610.36226) track the internal progression from sequence to structure and find features corresponding to folding-relevant intermediates, validated by intervention. This line of work matters for a practical reason beyond mechanism: a structure predictor used as a design oracle can be reward-hacked (Ch. 143), and understanding which internal features drive a confidence score is the route to detecting when a design has exploited them rather than satisfied the physics.
