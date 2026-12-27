# Chapter 140 - Language-Model Generation of Proteins

- [Generation without structure](#generation-without-structure)
- [ProGen](#progen)
- [ProtGPT2 and ProGen2](#protgpt2-and-progen2)
- [Sampling](#sampling)
- [Diversity and quality](#diversity-and-quality)
- [Where sequence models fit](#where-sequence-models-fit)

## Generation without structure

Structure-based design (Ch. 137, Ch. 138) requires knowing the geometry of the desired function. A language model requires knowing the family. Sampling from $p_\theta(\text{sequence})$ conditioned on a family or function tag produces sequences resembling members of that family without any structure being specified, predicted or filtered.

This is the right tool when the objective is "another member of this family, different from the known ones" — a new enzyme in a characterised class, a diverse library around a scaffold, a sequence that evades an immune response while retaining activity. It is the wrong tool when the objective is a precise geometric arrangement, because nothing in the model's conditioning can express one.

## ProGen

ProGen (Madani et al., *Nat. Biotechnol.* 2023) is a 1.2B-parameter decoder transformer, 36 layers with 8 self-attention heads per layer, trained on ~280 million sequences from over 19,000 Pfam families drawn from UniParc, UniProtKB, Pfam and NCBI taxonomy. Conditioning is by control tags prepended to the sequence: ~1,100 keyword terms largely derived from Gene Ontology, ~100,000 NCBI taxonomic terms, and Pfam family identifiers.

Prepending tags rather than fine-tuning per family is the architectural choice that matters. Conditioning becomes a prompt, multiple tags compose — a Pfam family plus a taxon plus a function keyword — and new conditioning combinations require no retraining. The cost is that the model can only be conditioned on vocabulary it saw in training, and the vocabulary is family- and keyword-level, not reaction-level (Ch. 131).

**The lysozyme campaign** is the most thoroughly validated language-model protein design to date. ProGen was fine-tuned on 55,948 sequences from five lysozyme families — phage lysozyme, pesticin, glucosaminidase, glycoside hydrolase family 108, and transglycosylase — and one million sequences were generated across them. Selection ranked candidates by an adversarial discriminator and by log-likelihood, yielding 100 designs for synthesis with no two sharing over 80% identity.

| Measure | Artificial | Natural control |
|---|---|---|
| Expressed well | 72% (72/100) | 72% |
| Functional | 73% (66/90) | 59% (53/90) |

The bmDCA comparison method expressed at 60% (30/50) on two families and could not be fitted to the other three. Functional designs spanned roughly 40-90% maximum identity to natural proteins. Two designs, L056 and L070, had Michaelis-Menten parameters comparable to hen egg white lysozyme. The crystal structure of L056 at 2.5 Å (PDB 7RGR) differs from the trRosetta prediction by 2.9 Å C$\alpha$ RMSD and from wild-type T4 lysozyme by 2.3 Å, with catalytic Glu15 and Thr30 correctly positioned and a well-packed hydrophobic core; the largest divergence is the $\beta$-hairpin at residues 18-31, part of the substrate-binding cleft.

A deliberately harder batch probed the identity limit: for two families, 95 sequences below 40% identity to any natural protein were generated, 89 tested, 88% expressed, and 31% of those 78 were soluble. The lowest-identity active design, D4 at 31.4% identity, had $k_{\mathrm{cat}}/K_M$ of 20.2 M$^{-1}$s$^{-1}$, about 200-fold below HEWL.

The shape of this result generalises. At 40-90% identity, generated sequences match natural proteins on expression and *exceed* them on activity — unsurprising, since the model samples from a smoothed distribution and avoids the idiosyncratic features of any single natural sequence. Below 40% identity, expression holds up, solubility drops to 31%, and activity falls by orders of magnitude. The distance at which a language model stops producing working proteins is around 40% identity for this family, and there is no reason to expect the same threshold elsewhere.

## ProtGPT2 and ProGen2

ProtGPT2 (Ferruz et al., *Nat. Commun.* 2022) applies the GPT-2 architecture at 738M parameters to UniRef50, generating sequences with amino-acid propensities, disorder content and predicted structural properties resembling natural proteins, and occupying regions of sequence space distinct from known families. Its validation is computational rather than experimental, which is the main distinction from ProGen.

ProGen2 (Nijkamp et al., *Cell Syst.* 2023) scales the ProGen recipe to 6.4B parameters and reports that model likelihood alone is a weaker fitness predictor than expected, with calibration against measured fitness improving when the training distribution is matched to the application — the protein-side version of Ch. 125's finding that perplexity and downstream capability diverge.

## Sampling

The sampling procedure matters as much as the model, and the parameters interact with the filtering stack (Ch. 136).

```python
import torch, numpy as np

@torch.no_grad()
def sample(model, tokenizer, prompt: str, max_len=400, temperature=0.8,
           top_p=0.95, top_k=0, repetition_penalty=1.0, device="cuda"):
    """Nucleus sampling with an optional repetition penalty. The penalty matters for
    proteins: unconstrained sampling produces low-complexity runs that no natural
    sequence has, and which defeat downstream synthesis (Ch. 145)."""
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    for _ in range(max_len):
        logits = model(ids).logits[0, -1].float()
        if repetition_penalty != 1.0:
            for t in set(ids[0].tolist()):
                logits[t] /= repetition_penalty
        logits = logits / temperature
        if top_k:
            kth = torch.topk(logits, top_k).values[-1]
            logits[logits < kth] = -float("inf")
        if top_p < 1.0:
            srt, idx = torch.sort(logits, descending=True)
            cum = torch.cumsum(torch.softmax(srt, -1), -1)
            srt[cum - torch.softmax(srt, -1) > top_p] = -float("inf")
            logits = torch.full_like(logits, -float("inf")).scatter_(0, idx, srt)
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        ids = torch.cat([ids, nxt[None]], dim=-1)
        if nxt.item() == tokenizer.eos_token_id:
            break
    return tokenizer.decode(ids[0])

def complexity_filter(seq: str, max_run=5, min_entropy=3.4):
    """Reject low-complexity output before it reaches a synthesis order.
    min_entropy in bits; natural proteins sit near 4.1 of a maximum 4.32."""
    runs = 1; worst = 1
    for a, b in zip(seq, seq[1:]):
        runs = runs + 1 if a == b else 1
        worst = max(worst, runs)
    _, counts = np.unique(list(seq), return_counts=True)
    p = counts / counts.sum()
    H = float(-(p * np.log2(p)).sum())
    return {"max_run": worst, "entropy": H,
            "pass": worst <= max_run and H >= min_entropy}
```

**Temperature** is the quality-diversity knob. Below ~0.7 the model reproduces family consensus, which is safe and uninteresting; above ~1.0 diversity rises and functional rate falls. The ProGen campaign's effective strategy — generate a million, filter hard, synthesise 100 — is the correct response: sample at a temperature that produces diversity and spend the selection budget recovering quality.

**Nucleus sampling** truncates the tail, removing the low-probability residues that produce most catastrophic failures while preserving diversity among plausible choices. Pure top-$k$ is worse for proteins because the appropriate $k$ varies enormously by position: a buried core position may have two acceptable residues and a surface loop fifteen.

**Reranking** is where most of the quality comes from. ProGen used an adversarial discriminator plus log-likelihood; the modern equivalent is to score candidates with an independent model — a pLM's pseudo-likelihood, ESMFold's pLDDT, a fitness predictor — and keep the top fraction. Because sampling is cheap and synthesis is not, the ratio of generated to synthesised candidates should be $10^3$-$10^4$.

## Diversity and quality

The trade-off is explicit and measurable. Report both axes for any generated library:

- **Quality**: predicted fold confidence (pLDDT), model pseudo-likelihood, and identity to the nearest natural sequence — the last being a quality signal, since very low identity predicts low solubility as the ProGen D4 result shows.
- **Diversity**: mean pairwise identity within the set, number of clusters at a given identity threshold, and coverage of the family's known subtypes.

A set with 95% mean pairwise identity is one design. A set with 25% mean pairwise identity will mostly not fold. The ProGen campaign's 80% maximum-pairwise-identity cap on the synthesised 100 is a reasonable operating point for a family-conditioned library.

## Where sequence models fit

Against structure-based design, sequence generation has a narrow but real advantage: it needs no structural hypothesis, so it works where the function is known to reside in a family but the mechanism is not understood well enough to specify a geometry. Its ceiling is that it can only produce what the family already does. A language model conditioned on lysozyme families generates lysozymes; it cannot be asked for an enzyme catalysing a reaction no protein performs, which is what Ch. 141's theozyme-based methods address.

The two approaches compose. A language model can supply the scaffold distribution and a structure-based method the active site — which is, in effect, what ESM3's chain-of-thought does by generating structure tokens before sequence (Ch. 131), and what enzyme design pipelines do when they scaffold a theozyme onto a family-conditioned backbone.
