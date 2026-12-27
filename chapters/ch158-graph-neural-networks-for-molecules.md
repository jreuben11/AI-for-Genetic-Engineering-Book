# Chapter 158 - Graph Neural Networks for Molecules

- [Message passing](#message-passing)
  - [Directed message passing](#directed-message-passing)
  - [Other 2D architectures in use](#other-2d-architectures-in-use)
- [Equivariant GNNs for 3D](#equivariant-gnns-for-3d)
- [Pretraining molecular GNNs](#pretraining-molecular-gnns)
- [When GNNs beat fingerprints, and when they do not](#when-gnns-beat-fingerprints-and-when-they-do-not)
  - [Over-smoothing and over-squashing](#over-smoothing-and-over-squashing)
- [Training details that matter](#training-details-that-matter)
- [Evaluating a GNN claim](#evaluating-a-gnn-claim)

A molecular graph neural network learns the featurization that Ch. 155 hand-codes. Atoms carry hidden states, messages pass along bonds, and a readout pools atom states into a molecular vector. The architecture is a natural fit to the data and its practical advantage over a fingerprint baseline is narrower than the literature suggests; this chapter covers both the mechanics and the conditions.

## Message passing

The message-passing neural network (MPNN) formalism: for atom $v$ with hidden state $h_v^{(t)}$ and neighbours $\mathcal{N}(v)$,

$$m_v^{(t+1)} = \sum_{w \in \mathcal{N}(v)} M_t\!\left(h_v^{(t)}, h_w^{(t)}, e_{vw}\right), \qquad h_v^{(t+1)} = U_t\!\left(h_v^{(t)}, m_v^{(t+1)}\right),$$

followed after $T$ steps by a readout $\hat{y} = R(\{h_v^{(T)}\})$ that must be permutation-invariant. $T$ steps give each atom a receptive field of $T$ bonds, which is the direct analogue of ECFP's radius.

### Directed message passing

Chemprop's D-MPNN passes messages on directed bonds rather than atoms. The state $h_{vw}$ lives on the directed edge $v \to w$, and its update excludes the reverse edge:

$$m_{vw}^{(t+1)} = \sum_{u \in \mathcal{N}(v) \setminus \{w\}} h_{uv}^{(t)}, \qquad h_{vw}^{(t+1)} = \mathrm{ReLU}\!\left(h_{vw}^{(0)} + W\, m_{vw}^{(t+1)}\right),$$

with $h_{vw}^{(0)} = \mathrm{ReLU}(W_i [x_v \,\|\, e_{vw}])$. Excluding the reverse edge prevents a message from immediately returning to its origin, which in atom-based passing creates "totters" — walks that oscillate along one bond and inflate the contribution of local structure. Atom states are recovered at the end by summing incident edge states, and the readout is a sum followed by an MLP.

D-MPNN is the architecture that most consistently matches or beats fingerprint baselines on molecular property prediction, and Chemprop remains the reference implementation. Its other contribution is practical: concatenating RDKit descriptors to the learned molecular vector before the final MLP. This usually improves results and is an admission that the learned representation does not capture the global properties (logP, TPSA, molecular weight) that a descriptor supplies for free.

```python
import jax, jax.numpy as jnp
from flax import linen as nn

class DMPNN(nn.Module):
    hidden: int = 300
    depth: int = 3
    ffn_hidden: int = 300
    n_tasks: int = 1

    @nn.compact
    def __call__(self, atom_f, bond_f, b2a, b2rev, a2b_mask, mol_idx, n_mols,
                 extra_desc=None, train: bool = True):
        """
        atom_f   [A, Fa]   atom features
        bond_f   [B, Fb]   bond features, directed (each bond appears twice)
        b2a      [B]       origin atom of each directed bond
        b2rev    [B]       index of the reverse of each directed bond
        a2b_mask [A, B]    0/1, a2b_mask[a, b] = 1 iff bond b points into atom a
        mol_idx  [A]       molecule index of each atom
        """
        # h^0 on directed bonds: features of the origin atom concat bond features
        h0 = nn.relu(nn.Dense(self.hidden, use_bias=False)(
            jnp.concatenate([atom_f[b2a], bond_f], axis=-1)))
        h = h0
        W = nn.Dense(self.hidden, use_bias=False)

        for _ in range(self.depth - 1):
            # Sum incoming bond states per atom, then subtract the reverse bond.
            a_msg = a2b_mask @ h                      # [A, hidden]
            m = a_msg[b2a] - h[b2rev]                 # exclude the reverse edge
            h = nn.relu(h0 + W(m))
            h = nn.Dropout(0.0, deterministic=not train)(h)

        atom_h = nn.relu(nn.Dense(self.hidden)(
            jnp.concatenate([atom_f, a2b_mask @ h], axis=-1)))

        # Mean readout per molecule.
        seg_sum = jax.ops.segment_sum(atom_h, mol_idx, num_segments=n_mols)
        seg_cnt = jax.ops.segment_sum(jnp.ones((atom_h.shape[0], 1)), mol_idx,
                                      num_segments=n_mols)
        mol_h = seg_sum / seg_cnt

        if extra_desc is not None:
            mol_h = jnp.concatenate([mol_h, extra_desc], axis=-1)

        z = nn.relu(nn.Dense(self.ffn_hidden)(mol_h))
        return nn.Dense(self.n_tasks)(z)
```

The `a2b_mask` dense matrix is the readable formulation; production code uses scatter-add over a bond-to-atom index array, which is what Chemprop does and what scales.

### Other 2D architectures in use

- **GCN / GIN**: no edge features in the base formulation, so bond order is lost unless injected. GIN's sum aggregator is maximally expressive among 1-WL-bounded aggregators and is the standard pretraining backbone, including for the molecular pretraining schemes benchmarked below.
- **GAT / graph transformers**: attention over neighbours, or over all atom pairs with a structural bias. MAT and R-MAT add distance and bond-type biases to self-attention; R-MAT's relative-position encoding over atom pairs was among the few learned representations that reached practical equivalence with ECFP in the AGH frozen-embedding benchmark.
- **AttentiveFP**: attention-based readout with a gated recurrent update; still a common baseline.
- **Attention-based readouts in general** (Set2Set, attention pooling) outperform mean/sum pooling on tasks where one substructure determines the label (toxicity alerts) and make no difference on additive properties.

## Equivariant GNNs for 3D

When the input is a conformer, the network must respect the symmetries of Euclidean space: the prediction of a scalar must be invariant to rotation, translation and reflection; the prediction of a force must be equivariant.

The cheapest correct construction is to use only interatomic distances, which are invariant. SchNet does this with continuous-filter convolutions over radial basis expansions of $\|r_{ij}\|$. Distance-only networks cannot distinguish all geometries — they are blind to chirality and to certain angular arrangements — so successive architectures add angles (DimeNet, via directional messages over triplets), dihedrals (SphereNet, GemNet), or vector/tensor features that transform under $O(3)$ (PaiNN with vector features, NequIP and MACE with higher-order spherical tensors).

The full treatment of equivariant architectures and their expressivity belongs with machine-learned interatomic potentials, where the stakes are highest; see Ch. 193. For property prediction on drug-like molecules, two points carry over:

- Chirality requires either explicit tetrahedral parity features in a 2D model or a network that is equivariant to rotation but *not* invariant to reflection, i.e. one carrying odd-parity features. A distance-only or invariant-feature network cannot distinguish enantiomers and will average their labels.
- 3D networks on a single conformer inherit the conformer-selection problem, which is Ch. 160's subject and is the dominant source of error in practice.

## Pretraining molecular GNNs

The transfer-learning recipe — pretrain on $10^6$–$10^8$ unlabelled molecules, fine-tune on $10^3$ labels — was imported from NLP and has underdelivered.

Objectives in use: attribute masking (predict masked atom or bond features), context prediction (match a subgraph to its surrounding context), edge prediction, graph-level motif prediction, contrastive learning over graph augmentations (GraphCL, MolCLR), 2D–3D contrastive alignment (GraphMVP), and joint objectives with geometry (GEM, Uni-Mol).

The empirical record:

- In the 25-model frozen-embedding benchmark of Praski et al. (2025), evaluated on 25 classification datasets from MoleculeNet and TDC under scaffold splits with Bayesian Bradley–Terry testing against a practical-equivalence region, **GNNs performed poorly as a class**. The best GNN-based model, MolR, reached average rank 13.8 of 25; GraphMVP, GEM and GraphFP were among the worst performers, with GraphFP last overall. The only model statistically significantly better than count-ECFP was CLAMP, itself fingerprint-based.
- Naive graph augmentations used in contrastive pretraining (node dropping, edge perturbation) are chemically destructive: deleting an atom changes the molecule, so the "positive pair" is a different compound. This is a plausible mechanism for the weak transfer and motivates motif- or reaction-aware augmentations.
- A LeJEPA-style joint-embedding pretraining study on molecular graphs reached the same place from the other direction: whether pretraining helps molecular GNNs at all remains contested (arXiv:2609.04261).

What does transfer: supervised multi-task pretraining on large *labelled* collections (ChEMBL multi-task, PubChem bioassays), and chemistry-specific regression pretraining. ChemBERTa's multi-task-regression variant substantially outperformed its masked-language-modelling variant at every pretraining data size, which is the same lesson in the sequence-model setting (Ch. 159).

## When GNNs beat fingerprints, and when they do not

**GNNs win when:**

- The dataset is large relative to the task's complexity — roughly $>10^4$ labels for a single endpoint, where the learned featurization has enough signal to beat a fixed one.
- Many correlated tasks share a backbone. Multi-task D-MPNN on an ADMET panel is where the architecture is clearly worth its cost.
- The property depends on long-range or whole-molecule structure that a radius-2 fingerprint truncates. Atom-wise allocation of message-passing depth — letting each atom choose its receptive field rather than fixing $T$ globally — is a direct attack on this, motivated by the observation that solvation is governed by local polar groups while bioactivity depends on extended substructures (arXiv:2611.02277).
- Atom-level outputs are required: per-atom partial charges, site-of-metabolism prediction, reactivity maps. A fingerprint has no atom-level output.

**Fingerprints win when:**

- Labels are few ($<10^3$), which is the common case for a new target.
- The task is dominated by the presence or absence of specific substructures — the exact thing ECFP enumerates.
- Activity cliffs dominate (Ch. 157): on MoleculeACE's cliff-focused benchmarks, descriptor-based SVM and GBM beat graph and sequence deep learning.
- The evaluation is honest. A large part of the reported GNN advantage over fingerprints evaporates under scaffold splits, strong tuned baselines, and statistical testing across datasets rather than single-dataset comparison. The 2026 virtual-screening analysis (arXiv:2612.17675) attributes the "deep learning wins" narrative to evaluation design rather than architecture.

### Over-smoothing and over-squashing

Two failure modes bound depth. **Over-smoothing**: repeated neighbourhood averaging drives atom states toward a constant, so deep GNNs lose the local distinctions they need. **Over-squashing**: information from an exponentially growing receptive field is compressed into a fixed-width vector, so long-range dependencies are lost even when $T$ is large enough topologically.

For drug-like molecules (20–60 heavy atoms, diameter 10–20 bonds) the practical consequence is that $T$ beyond ~5 rarely helps. Mitigations: residual connections and layer normalization; virtual nodes connected to every atom, which give an $O(1)$ global path and are cheap and effective; graph transformers with global attention and a structural bias; and graph rewiring. A virtual node is usually the first thing to try.

## Training details that matter

**Normalization of targets.** Standardize $y$ per task; with multi-task training, per-task standardization is essential or the loss is dominated by whichever endpoint has the largest variance.

**Masked multi-task loss.** Sparse label matrices are the norm — a compound measured in 3 of 20 assays. Mask the loss, and weight per task by $1/\sqrt{n_{\text{task}}}$ or similar to stop large tasks dominating.

```python
def masked_mse(pred, target, mask, task_weight):
    se = jnp.where(mask, (pred - target) ** 2, 0.0)
    per_task = se.sum(axis=0) / jnp.maximum(mask.sum(axis=0), 1)
    return (per_task * task_weight).sum() / task_weight.sum()
```

**Ensembling.** Five independently initialized models, averaged, is worth roughly as much as any architectural change in this literature, and supplies the variance estimate used for uncertainty (Ch. 163).

**Hyperparameters.** Chemprop's defaults (hidden 300, depth 3, FFN 300, dropout 0, Noam learning-rate schedule with warmup) are a strong starting point; the single most valuable tuning knob is whether to include RDKit descriptors in the readout.

**Scaffold-split cross-validation**, not a single split. Variance across scaffold splits is large enough that single-split comparisons between architectures are uninformative.

## Evaluating a GNN claim

A claim that architecture X beats baseline Y on molecular property prediction should be checked against:

1. Is the baseline count-ECFP with a tuned tree ensemble, or a weakened version?
2. Is the split scaffold, cluster or temporal — and is it cross-validated?
3. Are multiple datasets evaluated, with a statistical test across them rather than a mean of means?
4. Is the comparison at matched data budget, or does X use pretraining data that Y cannot?
5. Is the metric decision-relevant (enrichment at the fraction you will actually synthesize) or ROC-AUC over the whole set?

Most published comparisons fail at least two of these, which is why the field's consensus about architecture has turned over repeatedly without the underlying accuracy moving much.
