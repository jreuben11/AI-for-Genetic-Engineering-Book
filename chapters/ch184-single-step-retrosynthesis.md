# Chapter 184 - Single-Step Retrosynthesis

- [Three formulations](#three-formulations)
  - [Template-based](#template-based)
  - [Template-free (sequence-to-sequence)](#template-free-sequence-to-sequence)
  - [Semi-template and graph-edit](#semi-template-and-graph-edit)
- [What the benchmark numbers mean](#what-the-benchmark-numbers-mean)
- [Single-step quality does not predict planning success](#single-step-quality-does-not-predict-planning-success)
- [The one-to-many problem](#the-one-to-many-problem)
- [Precedent retrieval](#precedent-retrieval)
- [Choosing a model](#choosing-a-model)

Given a product, propose precursor sets. Single-step retrosynthesis is the expansion operator inside every multi-step planner (Ch. 185), and its quality determines what the planner can find. It is also the task whose benchmark the field has most comprehensively misread: USPTO-50K top-$k$ accuracy does not predict route-finding success, and the models that top that leaderboard are not necessarily the ones to plan with.

## Three formulations

### Template-based

Classify the product into one of $N$ extracted templates (Ch. 182), then apply the template to get precursors.

- **RetroSim** retrieves templates from similar products by fingerprint similarity. No training; a strong baseline.
- **NeuralSym** is a feed-forward classifier over templates from a product fingerprint, the original neural formulation.
- **GLN** (Graph Logic Network) models template applicability as a conditional graphical model over product and template subgraphs, which handles the applicability constraint explicitly rather than hoping the classifier respects it.
- **MHNreact** uses a modern Hopfield network to associate products with templates, which gives it a form of few-shot behaviour on rare templates.
- **LocalRetro** classifies at the *atom and bond* level — which atom or bond is the reaction centre, and which local template applies there — rather than over whole-molecule templates. Smaller output space, better rare-template behaviour.
- **RetroKNN** augments a local-template model with $k$-nearest-neighbour retrieval over a datastore of training reactions, interpolating between the parametric prediction and retrieved precedents.

Structural properties: precursors are guaranteed chemically constructible by a known transformation; nothing outside the template set is reachable; and coverage of rare chemistry is poor by construction, since a template seen once is hard to classify into.

### Template-free (sequence-to-sequence)

Translate the product SMILES into the reactant SMILES.

- **Chemformer** is a BART-style pretrained model fine-tuned for the task.
- **RootAligned (R-SMILES)** applies the root alignment of Ch. 182 so the edit is local, and achieves strong top-1 accuracy.
- **Retroformer** and the transformer variants add reaction-centre awareness to the attention.
- LLM-based: **RetroDFM-R** (arXiv:2507.17448) trains reasoning-driven retrosynthesis with reinforcement learning, on the argument that existing methods pattern-match rather than reason, and that a model rewarded for correct outcomes can learn transferable chemical reasoning.

Properties: unbounded output space, so novel disconnections are reachable; no guarantee of validity (though high in practice); and slower, since generation is autoregressive over a full SMILES string.

### Semi-template and graph-edit

Predict the transformation as a graph edit rather than as a template index or a string.

- **G2Gs** and **GraphRetro** first predict the reaction centre, splitting the product into synthons, then complete each synthon into a reactant by attaching a leaving group from a learned vocabulary. The two-stage decomposition mirrors how a chemist thinks and makes each stage a small prediction.
- **MEGAN** predicts a sequence of graph edits directly.
- **Graph2Edits** generates the edit sequence autoregressively.
- **RetroGEF** (arXiv:2609.38484) formulates it as a dynamic graph edit flow; **RetroSynFlow** (arXiv:2506.04439) uses discrete flow matching for accuracy and diversity; electron-pushing discrete flow matching with Feynman–Kac steering (arXiv:2611.03696) goes further and represents the transformation mechanistically as electron flow, which is both more interpretable and closer to how a chemist reasons about purpose.

Properties: the leaving-group vocabulary is a bounded set, so semi-template methods inherit a weaker version of the template limitation; the edit representation transfers better than a whole template; and the predictions come atom-mapped.

## What the benchmark numbers mean

On USPTO-50K, top-50 accuracy approaches 100% for most modern methods and top-1 sits in the 50–60% range. Neither number is what it appears.

**Evaluation choices move the numbers and the rankings.** Syntheseus re-evaluated eight models (Chemformer, GLN, Graph2Edits, LocalRetro, MEGAN, MHNreact, RootAligned, RetroKNN) under one protocol and found published results both overstated and understated (Maziarz et al., 2023, arXiv:2310.19796):

- **Deduplicating outputs raises top-$k$** for $k > 1$; GLN's accuracies rose substantially once duplicate predictions were collapsed. Models whose published numbers did not deduplicate were understated.
- **Requiring exact stereochemistry lowers** LocalRetro's and RetroKNN's numbers, which had been reported under a relaxed match. Those were overstated.
- The net effect **changed the ranking of state-of-the-art models.**

**Generalization collapses off USPTO-50K.** On Pistachio (3.4M reactions), the same models' rankings largely transferred but performance degraded severely: **top-50 accuracy below 55%**, against nearly 100% on USPTO-50K. And template-free models were *not* better out of distribution than template-based ones, contradicting the main theoretical argument for the template-free formulation.

**There is a speed–accuracy frontier.** Models that decode reactant SMILES from scratch with a transformer (RootAligned, Chemformer) are slower; graph-transformation models often surpass them at higher $k$, which Maziarz et al. attribute to transformation-based models covering the training data distribution more evenly in their diverse predictions. RetroKNN was at or near best across metrics on both datasets while being among the faster models. Since a planner makes thousands of single-step calls per target, inference time is a first-class property, not an implementation detail.

**RetroOOD** (arXiv:2312.10900) measures the out-of-distribution degradation directly and is the benchmark to use for a generalization claim.

## Single-step quality does not predict planning success

The most consequential result in this chapter. Torren-Peraire et al. (arXiv:2308.05522, "Models Matter", from Helmholtz Munich, Janssen, Leiden, Pfizer and AstraZeneca) embedded multiple single-step models inside a multi-step planner and evaluated on public and proprietary reaction data. They found **a disconnection between high single-step performance and route-finding success**: the single-step model used changes planning outcomes substantially, but its top-$k$ accuracy does not predict which model plans better.

Two conclusions follow, and the paper states both. Single-step models must be evaluated *within* synthesis planning rather than in isolation. And USPTO-50K is insufficient as the benchmark, because the task it poses does not represent model performance or scalability on realistic data.

The mechanism is not mysterious. A planner rewards a model that proposes *diverse, applicable, reliably-forward-correct* precursor sets for an arbitrary molecule, including molecules unlike anything in the training distribution, within a tight time budget. Top-$k$ recall on a curated benchmark measures the ability to recover one recorded answer for a familiar molecule. These are different properties and they come apart.

## The one-to-many problem

A product has many valid precursor sets. Training and evaluating against the single recorded one treats every alternative as wrong, which:

- **Penalizes correct predictions.** A model proposing a better disconnection than the patent's is scored as failing.
- **Gives no positive signal for alternatives**, so the model learns the distribution of recorded choices rather than of valid ones.
- **Makes top-1 accuracy an odd quantity** — it is agreement with one chemist's historical decision.

Responses:

- **Round-trip accuracy** as a precision measure (Ch. 183): what fraction of the proposed sets does a forward model map back to the target. This measures validity rather than agreement.
- **Multi-reference evaluation.** Insilico's line of work makes this case explicitly — single-answer evaluation is inadequate for an intrinsically one-to-many task (arXiv:2602.03554), chemical-plausibility-aware training addresses it (arXiv:2608.18940), and URSA (arXiv:2607.04688) is their chemistry-aware benchmark for utilitarian assessment.
- **RL from forward feedback** (arXiv:2610.15141): reward any precursor set the forward model maps to the target, rather than only the recorded one. This supplies the positive signal that reference-based training lacks.
- **Controllability.** Chemists often need to choose among precursor sets for a reason — available starting materials, a protecting-group strategy, a convergent plan. Route-instruction grounding and steering (arXiv:2609.39955) and steerable flow-matching formulations (arXiv:2611.03696) make the choice an input rather than an artefact of the ranking.

## Precedent retrieval

A substantial fraction of single-step failures are coverage failures rather than reasoning failures. Retrieval addresses coverage directly: find similar reactions in a corpus and adapt their disconnection.

A 2026 study restricted both training and retrieval over 2.71 million reactions to isolate how far reaction precedents compensate for gaps in task-specific training coverage (arXiv:2610.40249). The architecture-level version is RetroKNN's datastore interpolation; the agent-level version is RetroAgent's structured memory (Ch. 185).

```python
import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator as rfg

class PrecedentRetriever:
    """Retrieve reactions whose product resembles the query, and transfer the
    disconnection by applying the precedent's extracted template."""

    def __init__(self, reactions, radius=2, n_bits=2048):
        self.gen = rfg.GetMorganGenerator(radius=radius, fpSize=n_bits)
        self.reactions = reactions                      # (product, template) pairs
        self.fps = [self.gen.GetFingerprint(p) for p, _ in reactions]

    def retrieve(self, product_mol, k=20, min_sim=0.3):
        q = self.gen.GetFingerprint(product_mol)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(q, self.fps))
        order = np.argsort(-sims)[:k]
        return [(self.reactions[i][1], float(sims[i]))
                for i in order if sims[i] >= min_sim]

    def propose(self, product_smiles, product_mol, k=20):
        from rdchiral.main import rdchiralRunText
        out = []
        for template, sim in self.retrieve(product_mol, k=k):
            try:
                for precursors in rdchiralRunText(template, product_smiles):
                    out.append((precursors, sim))
            except Exception:
                continue
        # Deduplicate, keeping the highest-similarity precedent for each proposal.
        best = {}
        for p, s in out:
            best[p] = max(best.get(p, 0.0), s)
        return sorted(best.items(), key=lambda t: -t[1])
```

## Choosing a model

For use inside a planner:

- **Speed matters as much as accuracy.** Budget: thousands of calls per target within a wall-clock limit. Measure throughput at batch size 1, since that is how a planner calls it.
- **Diversity of proposals matters more than top-1.** The planner explores; it needs several applicable disconnections, not one agreement with history.
- **Precision matters**, measured by round-trip accuracy, because a planner that expands on impossible reactions wastes its budget and returns impossible routes.
- **Evaluate on your own target distribution.** If the molecules are drug-like and the corpus is patents, USPTO-derived models are in domain; if they are natural products, macrocycles or materials, they are not, and the Pistachio degradation figures are the right expectation.
- **Prefer a model evaluated in a planner** (Ch. 186) over one evaluated on USPTO-50K alone.

For use as a standalone suggestion tool for a chemist, the criteria invert: top-1 agreement with recorded chemistry is what a chemist is checking against, interpretability of the disconnection matters, and speed does not.
