# Chapter 257 - Graph Representation Learning

- [Shallow embeddings](#shallow-embeddings)
- [Message passing](#message-passing)
- [Knowledge-graph embedding](#knowledge-graph-embedding)
- [Sign, and why it needs its own machinery](#sign-and-why-it-needs-its-own-machinery)
- [Graph foundation models](#graph-foundation-models)
- [A signed heterogeneous layer](#a-signed-heterogeneous-layer)
- [Evaluating honestly](#evaluating-honestly)

Given the graphs of Ch. 254 and Ch. 256, the task is to learn vector representations of nodes, edges or whole graphs that support prediction. The architectures are shared with the wider GNN literature; what is specific to biology is the structure of the graphs — heterogeneous, signed, directed, incomplete, and biased — and the fact that ignoring any of those properties produces a model that scores well and reasons wrongly.

## Shallow embeddings

**Random-walk methods.** DeepWalk and node2vec sample walks and apply skip-gram with negative sampling, learning embeddings in which nodes co-occurring in walks are close. node2vec's $p$ and $q$ interpolate between breadth-first (structural role) and depth-first (community) exploration. These methods are implicitly factorizing a transformed random-walk transition matrix (the NetMF result), which makes them a baseline rather than a modelling choice: for a fixed graph with no node features they are competitive with GNNs on link prediction and far cheaper.

**metapath2vec** generalizes to heterogeneous graphs by restricting walks to a specified metapath schema (compound–gene–disease–gene–compound, say), which is how type information enters a shallow model. Choosing the metapaths is the modelling work, and the choice encodes a hypothesis about which relational chains carry signal.

The structural limitation of all shallow embeddings is transductivity: a node absent at training time has no embedding, so they cannot score a new compound. For drug discovery, where the interesting compounds are precisely the ones not in the graph, this disqualifies them from the main use case.

## Message passing

The general form, for node $i$ at layer $l$:

$$h_i^{(l+1)} = \phi\left(h_i^{(l)},\ \bigoplus_{j \in \mathcal{N}(i)} \psi\left(h_i^{(l)}, h_j^{(l)}, e_{ij}\right)\right)$$

with $\bigoplus$ a permutation-invariant aggregator. Instantiations: GCN (symmetric-normalized mean, no edge features), GraphSAGE (neighbour sampling with mean/max/LSTM aggregation, inductive), GAT (attention-weighted sum), GIN (sum aggregation with an MLP, maximally expressive among message-passing networks under the 1-Weisfeiler-Leman bound).

**Relational variants** handle typed edges. R-GCN gives each relation its own weight matrix, with basis or block decomposition to control the parameter count when relations number in the dozens; CompGCN composes entity and relation embeddings with a chosen operator (subtraction, multiplication, circular correlation) so that relation representations are learned jointly; HGT applies type-dependent attention with per-type projections and is the standard choice when node types as well as edge types are heterogeneous.

Two practical limits bound depth. **Over-smoothing**: repeated averaging drives node representations toward a common value, so accuracy typically peaks at two or three layers on homophilous graphs. **Over-squashing**: information from an exponentially growing receptive field is compressed into a fixed-width vector, which bottlenecks at graph structures with high effective resistance between source and target. Both argue against deep stacks on biological graphs, where the useful signal is mostly within two or three hops anyway.

## Knowledge-graph embedding

For a typed triple $(h, r, t)$, a scoring function $f(h,r,t)$ is trained so that observed triples score above sampled corruptions.

| Model | Score | Expresses |
|---|---|---|
| TransE | $-\lVert \mathbf{h} + \mathbf{r} - \mathbf{t} \rVert$ | antisymmetry, inversion, composition; **not** symmetry or 1-to-N |
| DistMult | $\langle \mathbf{h}, \mathbf{r}, \mathbf{t}\rangle$ | symmetry only (symmetric by construction) |
| ComplEx | $\mathrm{Re}\langle \mathbf{h}, \mathbf{r}, \bar{\mathbf{t}}\rangle$ | symmetry and antisymmetry |
| RotatE | $-\lVert \mathbf{h} \circ \mathbf{r} - \mathbf{t}\rVert$, $|r_i| = 1$ | symmetry, antisymmetry, inversion, composition |

The expressiveness column decides suitability. `interacts_with` is symmetric, so TransE cannot represent it; `activates` is antisymmetric, so DistMult cannot. A graph mixing both needs ComplEx or RotatE at minimum. This is not a subtle point and it is routinely ignored: a DistMult model on a signalling graph is forced to score $A \to B$ and $B \to A$ identically.

## Sign, and why it needs its own machinery

A relational GNN treats `activates` and `inhibits` as two categorical labels with independent weight matrices. That is sufficient to distinguish them at one hop and insufficient to compose them across hops, because nothing ties the two matrices to each other by the algebraic relation that sign actually obeys: inhibiting an inhibitor is activation. Composition along a path is the product of signs, and a model that learns independent per-relation transforms has to rediscover that product from data at every path length.

**Structural balance theory** (Heider) supplies the inductive bias. A signed cycle is *balanced* if the product of its edge signs is positive. Balance theory predicts that real signed networks are dominated by balanced cycles, and in SIGMA-KG (below) 99.6% of closed triads are balanced — a strong, measured regularity that justifies building it into the architecture rather than learning it.

**Signed GNNs** maintain separate representations for balanced and unbalanced neighbourhoods. SGCN propagates along balanced and unbalanced paths in two channels, aggregating a node's positively linked neighbours' balanced representations with its negatively linked neighbours' unbalanced representations and vice versa. SNEA adds attention; SDGNN adds directionality and multiple sign-aware losses. All three were designed for social networks at a scale well below biomedical atlases and become the computational bottleneck at millions of edges.

## Graph foundation models

The pattern: pretrain on a large graph with a self-supervised objective, freeze the encoder, and attach a light head per task. Objectives in use:

- **Contrastive / mutual information**: DGI maximizes MI between patch representations and a graph summary against corrupted graphs; GRACE and similar use node-level contrastive views.
- **Bootstrap**: BGRL avoids negatives with a target network, which matters on graphs where negative sampling is ill-defined (Ch. 256).
- **Masked reconstruction**: GraphMAE masks node features and reconstructs them, the graph analogue of masked language modelling.
- **Link-sign prediction**: use the observed edge signs themselves as the pretraining signal.

**The SIGMA-KG / FLASH case.** Mottaqi et al. built SIGMA-KG, a signed directed heterogeneous atlas of 127,422 nodes — 76,009 compounds (PubChem CIDs), 19,245 genes (HGNC), 18,609 proteins (UniProt) and 13,559 diseases and phenotypes (HPO) — with 3,887,829 signed edges across twelve relation types harmonized from 16 resources, at an average degree of 30.5. Chemical coverage is the design point: comparable graphs encode on the order of a thousand approved compounds, so a graph with 76,009 small molecules addresses a different task. Each edge carries $\pm 1$ polarity — activation/inhibition, up/down-regulation, indication/contraindication — and low-confidence edges participating in unbalanced cycles are pruned to enforce structural balance.

FLASH is the accompanying encoder: separate positive and negative message-passing channels with motif-aware attention over seven signed patterns, pretrained with a link-sign-product loss that pulls positively connected nodes together and pushes negatively connected nodes apart. The evaluation freezes 256-dimensional embeddings and trains only an MLP head, against nine self-supervised baselines spanning unsigned (BGRL, DGI, InfoGraph, GraphSAGE), relational (HGATE, DMGI) and signed (SGCN, SNEA, SDGNN) architectures, all initialized from identical truncated-SVD features. Reported outcome: FLASH matches or exceeds all nine on target-specific mode of action, drug-induced clinical response and drug–drug interaction prediction without task-specific fine-tuning, with DDI evaluated by external transfer to DrugBank and MUDI. Efficiency is the clearer margin: 55 s to train on a 2.5-million-edge subgraph against 531 s for SNEA and 409 s for SGCN, at 10.8 GB peak GPU memory against 15.6–17.3 GB for the signed baselines, on a single 48 GB L40S. The repurposing case study reports a 69.6% external clinical validation success rate across four diseases.

The authors' own stated limitations are the ones to carry forward: edge signs are consensus, context-averaged effects that cannot express sign reversal across tissue, dose or disease stage; the transcriptomic layer is cell-line-derived, with the ascertainment bias that implies; and the three-class negative sampling assumes unobserved associations are true negatives, which Ch. 256 says they are not.

## A signed heterogeneous layer

The reference implementations in this area are PyTorch Geometric, so this one is too.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class SignedChannelConv(MessagePassing):
    """One sign channel of a balance-aware layer, with per-relation attention.

    Maintains the SGCN separation: a node's 'balanced' representation is built
    from the balanced representations of its positive neighbours and the
    unbalanced representations of its negative neighbours, so that sign composes
    multiplicatively along paths instead of being relearned per hop.
    """

    def __init__(self, in_dim, out_dim, n_relations, heads=4):
        super().__init__(aggr="add", node_dim=0)
        self.heads, self.d = heads, out_dim // heads
        assert out_dim % heads == 0
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.rel_emb = nn.Embedding(n_relations, heads * self.d)
        self.att = nn.Parameter(torch.empty(1, heads, 3 * self.d))
        nn.init.xavier_uniform_(self.att)

    def forward(self, x_src, x_dst, edge_index, edge_type):
        src = self.lin_src(x_src).view(-1, self.heads, self.d)
        dst = self.lin_dst(x_dst).view(-1, self.heads, self.d)
        rel = self.rel_emb(edge_type).view(-1, self.heads, self.d)
        return self.propagate(edge_index, x=(src, dst), rel=rel,
                              size=(x_src.size(0), x_dst.size(0)))

    def message(self, x_j, x_i, rel, index, ptr, size_i):
        a = (torch.cat([x_i, x_j, rel], dim=-1) * self.att).sum(-1)
        a = softmax(F.leaky_relu(a, 0.2), index, ptr, size_i)
        return (x_j + rel) * a.unsqueeze(-1)


class FlashLayer(nn.Module):
    """Balanced/unbalanced dual-channel layer over a signed heterogeneous graph."""

    def __init__(self, in_dim, out_dim, n_relations):
        super().__init__()
        self.bal_from_pos = SignedChannelConv(in_dim, out_dim, n_relations)
        self.bal_from_neg = SignedChannelConv(in_dim, out_dim, n_relations)
        self.unb_from_pos = SignedChannelConv(in_dim, out_dim, n_relations)
        self.unb_from_neg = SignedChannelConv(in_dim, out_dim, n_relations)
        self.mix_b = nn.Linear(2 * out_dim, out_dim)
        self.mix_u = nn.Linear(2 * out_dim, out_dim)

    def forward(self, h_bal, h_unb, pos_index, pos_type, neg_index, neg_type):
        n = h_bal.size(0)
        bb = self.bal_from_pos(h_bal, h_bal, pos_index, pos_type).view(n, -1)
        bu = self.bal_from_neg(h_unb, h_bal, neg_index, neg_type).view(n, -1)
        ub = self.unb_from_pos(h_unb, h_unb, pos_index, pos_type).view(n, -1)
        uu = self.unb_from_neg(h_bal, h_unb, neg_index, neg_type).view(n, -1)
        new_bal = F.relu(self.mix_b(torch.cat([bb, bu], dim=-1)))
        new_unb = F.relu(self.mix_u(torch.cat([ub, uu], dim=-1)))
        return new_bal, new_unb


def link_sign_product_loss(z, edge_index, sign, tau=0.5):
    """Self-supervised objective: the inner product of two nodes' embeddings
    should carry the sign of the edge between them."""
    zi = F.normalize(z[edge_index[0]], dim=-1)
    zj = F.normalize(z[edge_index[1]], dim=-1)
    logits = (zi * zj).sum(-1) / tau
    return F.softplus(-sign.float() * logits).mean()
```

The cross-terms in `FlashLayer.forward` are the whole mechanism: `bu` reads *unbalanced* representations across *negative* edges into the balanced channel, which is the algebraic statement that a negative edge from an unbalanced context yields a balanced one. Remove the cross-terms and the layer degenerates into two independent relational GNNs that cannot compose sign.

## Evaluating honestly

The failure modes are the same as Ch. 255 and Ch. 256, instantiated in a model.

- **Degree baseline.** Fit a predictor on node degree and type alone. On curated biomedical graphs this is strong, because degree encodes study intensity and well-studied entities carry most positive labels. Report it.
- **Negative sampling.** Uniformly sampled non-edges are mostly trivially negative (wrong types, disconnected regions) and inflate AUROC. Sample negatives matched on type and degree, and state that the negative set contains unknown true positives.
- **Transductive versus inductive.** A random edge split leaves both endpoints in the training graph. The application — scoring a new compound — is inductive. Construct splits so that test edges involve at least one entity absent from training, as the FLASH DDI evaluation does, and report the transductive and inductive numbers separately; the gap is typically large.
- **Temporal splits.** Train on the graph as of version $T$, test on edges added after. This is the only split that asks whether the model anticipates curation rather than imitates it.
- **External transfer.** Pretrain on one graph, evaluate on a benchmark assembled independently. Performance drops, and the size of the drop is the useful number.

What representation learning over these graphs reliably delivers is ranking for experimental follow-up and mechanism hypotheses expressible as signed paths. What it does not deliver is calibrated probability of a biological claim, because the training signal is curation, not nature, and no held-out split fixes that.
