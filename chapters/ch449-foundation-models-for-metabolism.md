# Chapter 449 - Foundation Models for Metabolism

- [Canopy: the heterograph formulation](#canopy-the-heterograph-formulation)
- [Reaction and pathway embeddings](#reaction-and-pathway-embeddings)
- [Transfer across hosts and products](#transfer-across-hosts-and-products)
- [Agentic interfaces to metabolic models](#agentic-interfaces-to-metabolic-models)
- [What to expect](#what-to-expect)

Metabolic engineering has two kinds of computational asset that do not talk to each other: stoichiometric models, which encode relational structure exactly and cannot learn from experimental data, and tabular machine learning over hand-crafted strain features, which learns from data and discards the relational structure. A foundation model for metabolism attempts to hold both — a pretrained representation over the relational structure, fine-tunable on measured outcomes.

## Canopy: the heterograph formulation

Canopy (Twig Bio, 2026) is the clearest instance and a useful template because its design decisions are each a response to a specific defect of the alternatives.

**The knowledge graph.** Ten public and proprietary data sources are integrated into a single graph of **6.9 million nodes across 13 node types and 34 edge types**, covering genes, proteins, metabolites, reactions, pathways, strains and fermentation experiments. Including strains and fermentation experiments as node types is the decision that makes it an engineering model rather than a biochemistry model: a strain's performance is a property of a node in the same graph as the reactions it contains, so performance prediction is a node-level task over the pretrained structure.

**Multi-modal node features from domain foundation models.** Node features are not learned from scratch. Protein nodes are encoded by ESM-2 over their sequences, metabolite nodes by MoLFormer over SMILES, and text-associated nodes by PubMedBERT. This composes three separately pretrained representations into one graph, which is the cheapest available route to a multi-modal model and transfers whatever those models learned about sequence and chemistry.

**Architecture.** A Heterogeneous Graph Transformer, with per-edge-type attention so that a gene-encodes-protein edge and a reaction-consumes-metabolite edge are not conflated, augmented with SignNet positional encodings (sign-invariant Laplacian eigenvector encodings, which give nodes a position in the graph's spectral geometry), Jumping Knowledge aggregation (combining representations from several message-passing depths, so that both local and multi-hop structure reach the readout), and virtual nodes (global nodes connected to all others, which shortcut long-range propagation).

**Pretraining.** Four self-supervised objectives jointly: link prediction, masked node modelling, distance prediction, and contrastive clustering of experiments. The losses are balanced by learned homoscedastic uncertainty weighting rather than by hand-tuned coefficients, which matters when four objectives on different scales would otherwise require a grid search the data cannot support.

**Result.** On the downstream task of fermentation titer prediction, frozen Canopy embeddings with a lightweight probe achieve **R² = 0.41**, against a best tabular baseline of **R² = 0.24** and lower figures for homogeneous GNN variants.

That comparison is the informative one. Frozen embeddings plus a linear probe beating engineered tabular features says the pretrained graph representation carries transferable structure; the heterogeneous architecture beating homogeneous GNN variants says the edge-type distinction is doing work rather than being decoration. R² = 0.41 on titer is also a sober number: useful for ranking candidates, insufficient to predict a titer.

```python
import torch
from torch_geometric.nn import HGTConv, JumpingKnowledge

class MetabolicHGT(torch.nn.Module):
    """Heterograph transformer over a metabolic knowledge graph.

    node_types / edge_types come from the graph schema; per-edge-type attention
    is the point — a 'gene encodes protein' edge and a 'reaction consumes
    metabolite' edge carry different semantics and must not share parameters.
    """
    def __init__(self, metadata, in_dims, hidden=256, layers=4, heads=8):
        super().__init__()
        self.proj = torch.nn.ModuleDict({
            nt: torch.nn.Linear(d, hidden) for nt, d in in_dims.items()})
        self.convs = torch.nn.ModuleList([
            HGTConv(hidden, hidden, metadata, heads=heads) for _ in range(layers)])
        self.jk = JumpingKnowledge("cat", channels=hidden, num_layers=layers)
        self.out = torch.nn.Linear(hidden * layers, hidden)

    def forward(self, x_dict, edge_index_dict):
        h = {nt: torch.relu(self.proj[nt](x)) for nt, x in x_dict.items()}
        per_layer = {nt: [] for nt in h}
        for conv in self.convs:
            h = conv(h, edge_index_dict)
            h = {nt: torch.relu(v) for nt, v in h.items()}
            for nt, v in h.items():
                per_layer[nt].append(v)
        return {nt: self.out(self.jk(vs)) for nt, vs in per_layer.items()}

class UncertaintyWeightedLoss(torch.nn.Module):
    """Kendall-style homoscedastic weighting of several pretraining objectives.

    Each task gets a learned log-variance; the loss is sum_i(L_i/(2 s_i^2) +
    log s_i), so tasks on different scales balance without a coefficient sweep.
    """
    def __init__(self, n_tasks):
        super().__init__()
        self.log_var = torch.nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        prec = torch.exp(-self.log_var)
        return (prec * torch.stack(losses) + self.log_var).sum()
```

## Reaction and pathway embeddings

A component problem with independent value: representing a reaction or a pathway as a vector.

**Reaction embeddings** are built either from the embeddings of their participating molecules — the difference of product and substrate fingerprints (a reaction fingerprint, standard in retrosynthesis, Track C) — or from a learned encoder over the reaction graph, or from the enzyme's sequence embedding. The three capture different things: the molecular difference captures the chemical transformation, the enzyme embedding captures what catalyses it, and a strain-design model needs both because the same transformation by a different enzyme is a different design.

**Pathway embeddings** aggregate reaction embeddings along a path. Order matters (a pathway is a sequence of transformations with intermediates) and the aggregation must respect it, which argues for a sequence model over the reaction sequence rather than a mean.

```python
import numpy as np

def reaction_fingerprint(sub_fps: np.ndarray, prod_fps: np.ndarray) -> np.ndarray:
    """Difference fingerprint: the chemical transformation, enzyme-agnostic."""
    return prod_fps.sum(axis=0) - sub_fps.sum(axis=0)

def reaction_embedding(sub_fps, prod_fps, enzyme_emb):
    """Transformation plus catalyst. Both are needed: the same transformation
    by a different enzyme has different kinetics, expression and host fit."""
    return np.concatenate([reaction_fingerprint(sub_fps, prod_fps), enzyme_emb])
```

## Transfer across hosts and products

The claim that makes a foundation model worth building here is transfer: a representation pretrained across organisms and products should support prediction for a host-product pair with few or no measured strains, which is exactly the regime a new programme starts in. Three transfer axes:

**Across products in one host.** The easiest, because the host's metabolism is shared and only the pathway differs. A model that has seen many pathways in *E. coli* should predict a new pathway's performance from its reaction embeddings.

**Across hosts for one product.** Harder. Host metabolism differs in redox cofactor usage, precursor availability and compartmentalization; a pathway that works in yeast often fails in *E. coli* for reasons (cytochrome P450 activity, ER membrane availability) that a graph of reactions does not represent.

**Across both.** The target, and unvalidated.

The honest state is that reported transfer is within-corpus — the fermentation experiments in the pretraining graph and the downstream task come from overlapping sources — so the demonstrated capability is representation quality, not out-of-corpus transfer. Evaluating this properly requires holding out a host or a product class entirely, which is the split the benchmarking literature of Ch. 439 arrived at for cells and which this area has not yet adopted.

## Agentic interfaces to metabolic models

A separate and more immediately practical line wraps GEMs in a natural-language agent interface. ChatGEM-class architectures let a user specify a simulation in words and have an agent assemble the COBRA calls, run them and interpret the result; agentic virtual-cell systems extend this to specifying experimental conditions and composing mechanistic simulation with predictive models. The motivation is adoption rather than capability: GEMs are predictive for the questions in Ch. 445 and are used by few groups because the tooling demands expertise.

The evaluation question for these systems is the one from Ch. 466: what fraction of specified analyses are executed correctly, and what are the failure modes — and the relevant failure mode for a metabolic agent is silently running a valid simulation that answers a different question than the one asked (wrong medium, wrong objective, wrong bounds), which produces a plausible number and no error.

## What to expect

A metabolic foundation model is at the stage single-cell foundation models were at a few years earlier: the representation is demonstrably better than hand-crafted features on an in-corpus task, the architecture choices are justified by ablation, and the generalization claim that would make it transformative is untested by a split that could falsify it. The two things that would establish it: a held-out-host or held-out-product-class evaluation, and a prospective campaign where the model's recommendations are built and measured against a matched baseline campaign. Both are expensive, and both are the standard that Ch. 471 argues every claim in this book should meet.
