# Chapter 159 - Chemical Language and Molecular Foundation Models

- [The model families](#the-model-families)
  - [Encoder-only](#encoder-only)
  - [Encoder–decoder and decoder-only](#encoderdecoder-and-decoder-only)
  - [Reaction models](#reaction-models)
  - [Chemistry-adapted general LLMs](#chemistry-adapted-general-llms)
- [Pretraining objectives, ranked by what they deliver](#pretraining-objectives-ranked-by-what-they-deliver)
- [Fine-tuning](#fine-tuning)
  - [Standard recipe](#standard-recipe)
  - [Parameter-efficient fine-tuning](#parameter-efficient-fine-tuning)
  - [Data-efficient fine-tuning in the low-data regime](#data-efficient-fine-tuning-in-the-low-data-regime)
  - [Test-time augmentation](#test-time-augmentation)
- [What chemical language models are actually good for](#what-chemical-language-models-are-actually-good-for)
- [Evaluation hygiene for foundation-model claims](#evaluation-hygiene-for-foundation-model-claims)

A chemical language model treats a molecule as a token sequence (Ch. 155) and applies the transformer recipe: pretrain on $10^7$–$10^9$ unlabelled SMILES, fine-tune on labelled endpoints. The architectural transfer is clean. The empirical transfer is not, and the gap between the two is the substance of this chapter.

## The model families

### Encoder-only

**ChemBERTa** (2020) is RoBERTa on 77M PubChem SMILES with masked-token prediction. **ChemBERTa-2** (2022) scales to 77M molecules from PubChem with two pretraining objectives: masked language modelling (MLM) and multi-task regression (MTR) on 200 computed molecular properties. The MTR variant substantially outperforms the MLM variant at every pretraining data size tested — a result that recurs throughout this literature and is the single most reliable finding in it.

**MolFormer** (IBM, 2022) is an encoder with linear attention and rotary position embeddings, trained on 1.1 billion molecules from PubChem and ZINC. Its rotary embeddings give relative position information over the SMILES string, which is a weak proxy for graph distance.

**MolBERT** and **ChemFM** follow the same template with different corpora and objectives; ChemFM was trained under a scaling-law analysis on a curated "informative chemicals" corpus.

### Encoder–decoder and decoder-only

**Chemformer** is BART on SMILES, pretrained with denoising objectives (masking and span corruption) and fine-tuned for both generation and prediction. Encoder–decoder is the right shape for sequence-to-sequence chemistry: forward reaction prediction, retrosynthesis, molecular translation.

**GP-MolFormer** adapts the MolFormer backbone to generation. **ChemGPT** is GPT on SELFIES.

### Reaction models

**ReactionT5** pretrains T5 on large reaction corpora (ORD) with reactant→product and product→reactant objectives, then fine-tunes on small downstream reaction datasets. The motivating claim is specifically about data efficiency: pretraining on abundant reaction text so that fine-tuning works on the few hundred to few thousand reactions a project actually has.

**ChemBART** pretrains a BART-style reaction language model for synthesis planning covering forward prediction, retrosynthesis and condition generation in one backbone.

Reaction representation and the downstream tasks are Ch. 182–Ch. 184; here the point is that reaction corpora support a distinct pretraining signal — the transformation, not the molecule — and that this signal transfers better than molecular MLM does.

### Chemistry-adapted general LLMs

**Chemma** fine-tunes LLaMA-2-7B on 1.28 million chemical-reaction question–answer pairs constructed from the Open Reaction Database and USPTO-50k, with prompt templates generated with GPT-4 assistance. Its training mix is skewed to the reactions that dominate medicinal chemistry: heteroatom alkylation and arylation 30.3%, oxidations 23.8%, deprotections 16.5%, C–C bond formation 11.3%. Reported results: 72.2% top-1 single-step retrosynthesis accuracy on USPTO-50k, and yield prediction at $R^2 = 0.83$ (Suzuki–Miyaura), 0.79 (Buchwald–Hartwig), 0.74 (C–H arylation), with $R^2 \approx 0.8$ maintained on held-out substrate scopes where a random forest degrades substantially. Deployed in an active-learning loop on an unreported Suzuki–Miyaura coupling of cyclic aminoboronates with aryl halides, it reached 67% yield in 15 experimental runs, converging on Pd(TFA)₂ / PAd₃ / 1,4-dioxane. Read that number carefully: 15 runs to 67% yield on one reaction, with a chemist choosing which suggestions to test. It is a credible human-in-the-loop result, not an autonomous one.

**SynAsk** wraps a fine-tuned LLM in a tool-calling agent over organic-synthesis tools (retrosynthesis, condition prediction, property lookup), which is the pattern that most chemistry "LLM platforms" follow: the language model is the interface, and the predictions come from specialist models behind it. Evaluate the tools, not the wrapper.

**ChemDFM-R**, **Chem-R** and **ChemVLM** extend this toward chemical reasoning and multimodal input (structure images, spectra). The reasoning-model direction is young enough that reported gains are mostly on exam-style benchmarks rather than on prospective chemistry.

## Pretraining objectives, ranked by what they deliver

| Objective | Signal | Downstream transfer |
|---|---|---|
| Masked token prediction on SMILES | token co-occurrence, grammar | weak; saturates early |
| Span corruption / denoising (BART, T5) | grammar plus some structure | weak for prediction, good for generation |
| Multi-task regression on computed descriptors | physico-chemical properties | consistently positive, the strongest single finding |
| Multi-task classification on bioassays (ChEMBL, PubChem) | bioactivity structure | positive where assays overlap the target domain |
| Contrastive over SMILES randomizations | invariance to traversal order | modest; useful as augmentation regardless |
| 2D–3D contrastive alignment | geometry | mixed; see Ch. 158 for the GNN version |
| Reaction transformation objectives | reactivity | positive for reaction tasks specifically |

The central negative result, and it is robust: **masked-language pretraining on SMILES does not scale into downstream property-prediction accuracy.** Sieben and Zimmermann (arXiv:2610.18651) evaluated a series of CLMs across 64 molecular property-prediction datasets and found that downstream gains from pretraining do not scale with pretraining compute or corpus size, and that performance saturates *below* gradient-boosting baselines. Only supervised pretraining on classical physico-chemical descriptors consistently improved downstream performance; some pretraining schemes produced models *worse than a randomly initialized encoder*. Their probing result is the sharpest part: the models resolve molecular structure, but no better than a random initialization does, implying the pretraining adds descriptor-like information and low-level token statistics and "surprisingly little chemistry beyond what classical molecular features already capture."

Two independent lines agree. The 25-model frozen-embedding benchmark (Ch. 155, Ch. 158) found only one model statistically better than count-ECFP, with ChemBERTa-MTR, MolBERT, CDDD and R-MAT merely practically equivalent, and SELFIES-based models among the worst. Sparse-autoencoder analysis of MolFormer (arXiv:2606.23443) pushes the other way, recovering interpretable features corresponding to functional groups and scaffolds in the residual stream — so the representations are not *only* surface statistics. Both can be true: the model encodes chemistry that a fingerprint also encodes, and adds little that a fingerprint does not.

A related mechanical defect: equivalent SMILES for the same molecule can yield different predictions from a SMILES language model, because nothing in the architecture enforces invariance to traversal order. Structure-aligned tokenization schemes attack this directly (arXiv:2611.41215), and test-time augmentation over randomized SMILES mitigates it cheaply.

## Fine-tuning

### Standard recipe

```python
import jax, jax.numpy as jnp, optax
from transformers import FlaxAutoModel, AutoTokenizer
from flax import linen as nn

CKPT = "ibm/MoLFormer-XL-both-10pct"
tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
backbone = FlaxAutoModel.from_pretrained(CKPT, trust_remote_code=True,
                                        from_pt=True)

class Head(nn.Module):
    n_tasks: int = 1
    @nn.compact
    def __call__(self, pooled, train: bool = True):
        h = nn.Dropout(0.1, deterministic=not train)(pooled)
        h = nn.gelu(nn.Dense(256)(h))
        return nn.Dense(self.n_tasks)(h)

def pooled_repr(params, input_ids, attention_mask):
    out = backbone.module.apply({"params": params}, input_ids,
                                attention_mask=attention_mask)
    h = out.last_hidden_state                       # [B, L, D]
    m = attention_mask[..., None].astype(h.dtype)
    return (h * m).sum(axis=1) / jnp.maximum(m.sum(axis=1), 1e-6)

# Discriminative learning rates: the head learns fast, the backbone slowly.
tx = optax.multi_transform(
    {"backbone": optax.adamw(1e-5, weight_decay=0.01),
     "head":     optax.adamw(1e-3, weight_decay=0.01)},
    param_labels={"backbone": "backbone", "head": "head"})
```

Mean pooling over non-padding tokens beats `[CLS]` pooling for frozen-embedding use on most of these checkpoints, because the pretraining objective never trained `[CLS]` to summarize anything.

### Parameter-efficient fine-tuning

LoRA on attention projections is the default for the 7B-scale chemistry LLMs and typically recovers most of full fine-tuning at a fraction of the memory. For the 100M-scale encoders, full fine-tuning is cheap enough that PEFT buys only regularization — which, on a 500-compound dataset, is worth having.

### Data-efficient fine-tuning in the low-data regime

With $<10^3$ labels, fine-tuning a pretrained transformer overfits. Options that work:

- **Freeze and use a classical head.** Extract embeddings, fit RF or a Tanimoto-kernel GP. This is the regime the frozen-embedding benchmarks evaluate, and where pretrained embeddings are at their most useful relative to their cost.
- **Prototype-guided latent alignment.** Build class or property prototypes in the latent space and fine-tune with a loss that pulls molecules toward their prototype while preserving pretrained geometry, rather than retraining the whole representation on a handful of labels. The effect is a constrained adaptation: the model shifts where it needs to without collapsing the pretrained structure.
- **Multi-task fine-tuning.** Fine-tune on the target endpoint jointly with related endpoints, which is the only reliable way to get the pretrained backbone to contribute in low data.
- **Tabular in-context learners.** Tabular foundation models (TabPFN-class) over frozen molecular embeddings are competitive in the low-data and structural-shift regimes (arXiv:2609.38744, arXiv:2606.31126), which is an awkward result for the representation-learning narrative: the win comes from the *head*, not the representation.

### Test-time augmentation

Predict over $k$ randomized SMILES and average. Essentially free, improves both accuracy and calibration, and partially repairs the traversal-order sensitivity noted above.

```python
def predict_tta(smiles: str, k: int = 10) -> float:
    variants = randomize(smiles, k)                 # Ch. 155
    batch = tok(variants, padding=True, return_tensors="np")
    reps = pooled_repr(params["backbone"], batch["input_ids"],
                       batch["attention_mask"])
    return float(head.apply({"params": params["head"]}, reps,
                            train=False).mean())
```

## What chemical language models are actually good for

The negative results above concern *property prediction*, where a fingerprint plus a tree is the incumbent. Chemical LMs are the right tool for three things they are not competing with fingerprints on:

**Sequence-to-sequence chemistry.** Forward reaction prediction, retrosynthesis, atom mapping, molecular captioning and translation are natively sequence tasks with no fingerprint formulation. The Molecular Transformer (Ch. 183) is the canonical case and remains the backbone of production reaction prediction.

**Conditional generation.** An autoregressive SMILES model is a sampler over chemical space and conditions easily on a prefix, a scaffold, or a property token. This is Ch. 174's subject.

**Natural-language interfaces over chemistry.** Extracting structured reaction data from procedure text, answering questions over chemical corpora, translating a literature protocol into machine-readable steps (Ch. 189). Here the language model is doing language work, which it is good at.

**Few-shot transfer across assays** where no training data exists for the new assay but related assays appear in the pretraining or instruction-tuning mix.

## Evaluation hygiene for foundation-model claims

Pretraining corpora are enormous and curated from public sources. The downstream benchmarks are drawn from the same public sources. Contamination is therefore the default assumption, not the exception, and it is rarely checked: a MolFormer pretrained on 1.1B PubChem and ZINC molecules has seen essentially every molecule in MoleculeNet. For classification this inflates nothing by itself — the pretraining is unlabelled — but for any model instruction-tuned on QA pairs built from USPTO or ChEMBL, label contamination is live and must be excluded by construction, not by assertion.

The checklist for reading a chemical foundation-model paper:

1. Is the baseline count-ECFP with a tuned GBDT, under the same split?
2. Is the split scaffold or temporal, cross-validated, with variance reported?
3. Are gains reported as a function of pretraining scale, and do they scale, or saturate?
4. Is the comparison between the model's MTR/supervised variant and its MLM variant reported? (If only one variant appears, assume the other was worse.)
5. For an instruction-tuned LLM, what excludes the evaluation set from the instruction-tuning data?
6. Is the metric the one that governs the decision — enrichment in the top $k$ you will synthesize — or AUROC over everything?

The honest summary of the state of the field as of late 2026: chemical language models are production tools for reaction prediction, generation and text interfaces, and they are not yet a better molecular representation than a count fingerprint for property prediction. The one pretraining signal that reliably transfers to property prediction is supervision on computed physico-chemical descriptors, which is to say: the thing that works is teaching the model the descriptors you could have just computed.
