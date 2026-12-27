# Chapter 507 - Multimodal Biological Foundation Models

- [What is being joined](#what-is-being-joined)
- [When the biological input is actually used](#when-the-biological-input-is-actually-used)
- [What unification would require](#what-unification-would-require)

A cell's behaviour is determined jointly by its genome, its transcriptional state, the structures its proteins adopt and the perturbations applied to it. Single-modality foundation models each see one projection of that system. The programme of this chapter is to train one model over several modalities so that the representation captures the couplings a single-modality model cannot, and the current evidence is that the architectures work, the benchmarks improve, and the improvement frequently does not come from the biological modality.

## What is being joined

Three integration strategies are in use, and they differ in where the modalities meet.

**Native multimodal pretraining.** A single architecture consumes several modalities as token streams from the start. `BioMatrix` integrates sequences, structures and natural language for both molecules and proteins in one decoder-only architecture (arXiv:2606.22138); `MIMIC` is trained across sequence, structure, regulation, evolution and cellular context on the premise that biological function emerges from coupled constraints across them (arXiv:2604.24506); `MolToken` unifies graph tokenization across chemical and biological space (arXiv:2612.28622). This is the most expensive strategy and the only one in which cross-modal structure can be learned rather than imposed.

**Central-dogma composition.** DNA, mRNA and protein models composed along the dogma's own information flow, so that the architecture mirrors the mechanism. `BioLangFusion` fuses pretrained DNA, mRNA and protein language models into unified molecular representations (arXiv:2506.08936); the Central Dogma Transformer line pursues the same composition with interpretability as the objective, aiming to connect learned representations to the molecular processes they model (arXiv:2601.01089, arXiv:2603.23361). The appeal is that the modality boundaries coincide with real mechanistic boundaries, so an attribution across them is interpretable in a way that an attribution across arbitrary token types is not.

**Representation alignment to a language model.** The cheapest and most common: freeze or lightly adapt existing biological foundation models, project their embeddings into a language model's input space, and post-train on biological question answering. `BioReason` couples a DNA foundation model to an LLM to produce multimodal biological reasoning (arXiv:2505.23579); `BioVERSE` aligns several biomedical modalities to an LLM for multi-modal reasoning (arXiv:2510.01428); `MAMMAL` provides a molecular-aligned multimodal architecture with a shared language (arXiv:2410.22367); `ES-Merging` merges single-modality biological multimodal LLMs using embedding-space signals rather than retraining (arXiv:2603.14405). Because the biological encoder is reached only through a projection trained on text supervision, this family carries a specific failure mode, and it has been measured.

## When the biological input is actually used

The critical result for this chapter is an ablation study rather than a model. Asking whether biological reasoning models use their biological inputs, and testing by replacing a representation with one recomputed from a shuffled sequence, yields a split answer across systems (arXiv:2610.00898, Harvard and MIT).

For `BioReason`, disease prediction accuracy is unchanged under shuffled DNA inputs — 0.847 against 0.847 — while 101 of 1,449 answers change, 7.0%. The largest accuracy decrease comes not from destroying the sequence but from removing the gene name from the text. In the editing variant, shuffling the sequence lowers accuracy on identifying the edited base pair by 0.549 while lowering disease prediction accuracy by only 0.021: the model reads the sequence for the question that requires it and not for the question whose answer the text already supports. For `BioReason-Pro`, substituting the ESM3 embedding of a shuffled protein sequence leaves accuracy essentially unchanged (0.685 against 0.682), though the predicted GO-term set changes for 46.8% of 14,102 proteins at a mean Jaccard similarity of 0.89 to the original — the output moves, the score does not.

Conflict tests make the mechanism explicit. When the biological representation is taken from one entity and the accompanying text from another, `BioReason` follows the text in 97.9% of conflicts and `BioReason-Pro` in 99.7%. Linear probes trained directly on the Evo 2 representations reach 0.736 and 0.735 accuracy, partly driven by one gene (98 of 165 queries concerned *PRNP*), which bounds how much task-relevant information the representation carries independently of the text.

Not every system behaves this way. `ChatNT`, trained to use sequence natively, degrades sharply under shuffling — 0.988 to 0.502 on splice donors, 0.987 to 0.502 on splice acceptors, 0.971 to 0.577 on TATA promoters — and `Prot2Text-V2` prefers its sequence input over a conflicting protein name in 97.0% of conflicts. In the single-cell setting, `C2S-Scale` at 27B falls from 0.446 to 0.351 mean cell-type accuracy across five atlases under gene-order shuffling and to 0.406 when genes are resampled from all expressed genes, so the gene sentence is doing real work there.

Two conclusions follow, and the second is the more dangerous one. A multimodal benchmark score is not evidence that the model reasons over the biological modality: the ablation and conflict tests are the evidence, and they must be run per system. And post-training improvements do not imply increased reliance on the biological input — supervised fine-tuning and RL raise accuracy for `BioReason` and `BioReason-Pro`, while the SFT checkpoint scores 0.823 with the original representation against 0.814 with one recomputed from shuffled sequence, so the gain is largely independent of the modality it is supposed to be integrating. Complementary analyses of how post-training shapes these models (arXiv:2606.16517) and of how the training text itself determines DNA dependence (bioRxiv 10.64898/2026.12.01.770548) reach the same place: the text distribution decides whether the model needs the sequence, so a dataset whose questions are answerable from gene names trains a model that ignores genomes.

```python
import numpy as np

def modality_dependence(model, examples, shuffle_fn, metric):
    """Does the model use its biological input? Replace the representation with
    one recomputed from a shuffled input and remeasure. A score that does not
    move is the diagnostic; the answers may still change, so report both.
    """
    base = [model(e) for e in examples]
    shuf = [model({**e, "bio": shuffle_fn(e["bio"])}) for e in examples]
    changed = sum(b != s for b, s in zip(base, shuf))
    return {"score_intact": metric(base, examples),
            "score_shuffled": metric(shuf, examples),
            "answers_changed": changed / len(examples)}

def conflict_preference(model, pairs):
    """Give the biological representation from entity A and the text from
    entity B. Which source does the answer follow? A text preference near 1.0
    means the biological channel is decorative for this task."""
    follow_text = follow_bio = neither = 0
    for a, b in pairs:
        out = model({"bio": a["bio"], "text": b["text"]})
        if out == b["label"]:
            follow_text += 1
        elif out == a["label"]:
            follow_bio += 1
        else:
            neither += 1
    n = len(pairs)
    return {"text": follow_text / n, "bio": follow_bio / n, "neither": neither / n}

def shuffle_preserving_composition(seq, rng):
    """Shuffling preserves nucleotide composition and destroys order, so a model
    relying on composition alone (Ch. 14) is not distinguished by this control.
    Pair it with a k-mer-frequency baseline."""
    arr = np.frombuffer(seq.encode(), dtype="S1").copy()
    rng.shuffle(arr)
    return b"".join(arr).decode()
```

## What unification would require

The ambition stated in the field's position papers is a representation in which the modalities are not merely concatenated but mutually constraining: the structure a sequence adopts, the expression state it produces and the literature describing it all predictable from one another. Progress toward it is limited by four things, none of which is architecture.

**Paired data.** Cross-modal learning needs the modalities measured on the same entity. Sequence and structure are paired at PDB scale; sequence and single-cell state are paired only through perturbation screens; structure and expression are barely paired at all. Any-to-any completion over multi-omic measurements is an active response to this (`scAnyOmics`, arXiv:2610.41399), and it works because it treats missingness as the central problem rather than an inconvenience.

**Evaluation under the right split.** A multimodal model has more routes to leakage than a single-modality one, because an entity can be held out in one modality and present in another. The requirements of Ch. 14 compose rather than transfer, and the ablation and conflict tests above are the modality-specific additions.

**Interpretability across the modality boundary.** If the point is that the modalities constrain each other, the evidence has to be an attribution showing which modality carried which prediction. This is the explicit motivation for mechanism-oriented designs that follow the dogma, and it is why "the benchmark went up" is not an answer to it.

**A statement of what was integrated.** Single-cell foundation models that ignore cell-type lineage structure present in the ontology are discarding a known constraint (arXiv:2611.10838), and the broader knowledge-boundary question — what these models can and cannot be expected to know (arXiv:2611.17015) — is the same question asked of the whole stack. A unified biological representation is a claim about what the model knows jointly, and the field does not yet have an instrument that measures jointness directly.

The honest position is that multimodal architectures are now straightforward to build and that demonstrating they use what they consume is harder than building them. Until a model reports its modality-dependence and conflict-preference measurements alongside its benchmark scores, the benchmark scores do not distinguish a unified biological representation from a language model with a decorative biological input.
