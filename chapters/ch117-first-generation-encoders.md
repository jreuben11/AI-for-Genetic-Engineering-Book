# Chapter 117 - First-Generation Encoders

- [DNABERT and the k-mer trap](#dnabert-and-the-k-mer-trap)
- [DNABERT-2: byte-pair encoding and the efficiency argument](#dnabert-2-byte-pair-encoding-and-the-efficiency-argument)
- [Nucleotide Transformer: scale and multi-species breadth](#nucleotide-transformer-scale-and-multi-species-breadth)
- [Layer selection in practice](#layer-selection-in-practice)
- [DNABERT-S: making the embedding space species-aware](#dnabert-s-making-the-embedding-space-species-aware)
- [Alignment-based encoders: GPN and GPN-MSA](#alignment-based-encoders-gpn-and-gpn-msa)

## DNABERT and the k-mer trap

DNABERT (Ji et al., *Bioinformatics* 2021) took BERT-base unchanged — 12 layers, 768 hidden, 12 heads — and applied it to the human reference genome tokenized into overlapping $k$-mers for $k \in \{3,4,5,6\}$, each $k$ giving a separate model. A 512-token context covers 512 bases with $k=6$ overlapping. Pretraining masked contiguous spans of 1-10 tokens rather than isolated tokens, because masking one token out of an overlapping $k$-mer sequence is trivial: the neighbours of position $i$ share $k-1$ of its characters, so the masked token is almost fully determined by its immediate context. The authors of DNABERT-2 later quantified this as "significant information leakage" and it remains the clearest illustration of why tokenization is not a detail in this field (Ch. 10).

Non-overlapping $k$-mers remove the leakage and introduce a different failure. Shifting the input window by one base re-frames every token, so two sequences differing by a single-base offset receive entirely different tokenizations and the model must learn each phase independently. This is sample-inefficient, and it is why substitution of a single nucleotide — the operation that variant effect prediction requires — maps unpredictably onto token space.

## DNABERT-2: byte-pair encoding and the efficiency argument

DNABERT-2 (Zhou et al., ICLR 2024, arXiv:2306.15006) replaced $k$-mers with byte-pair encoding over nucleotides, implemented in SentencePiece with a vocabulary of $2^{12} = 4096$ tokens selected by sweeping $2^8$ to $2^{15}$. BPE compresses sequence by roughly $5\times$, so a 512-token context covers ~2.5 kb, and no two adjacent tokens share characters. The architecture adds ALiBi in place of learned positional embeddings, which lets a model pretrained at short lengths extrapolate to longer inputs; FlashAttention; GEGLU activations; and low-precision layer normalisation. LoRA is used for downstream fine-tuning.

The pretraining corpus is 32.49 Gb across 135 species in six taxonomic categories, roughly $12\times$ the 2.75 Gb human-only corpus. At 117M parameters DNABERT-2 reaches average performance comparable to the 2.5B-parameter Nucleotide Transformer on the GUE benchmark with about $21\times$ fewer parameters, $19\times$ fewer FLOPs and, by the authors' accounting, $92\times$ less pretraining GPU time; it beats DNABERT on 23 of 28 GUE datasets. GUE itself is the paper's contribution to evaluation: 28 datasets across 7 tasks with inputs of 70-1000 bp spanning human, mouse, yeast and virus, plus a GUE+ extension at 5-10 kb for enhancer-promoter interaction and fungal and viral classification.

The efficiency result is the more durable contribution. It established that on short-context classification tasks, parameter count is not the binding constraint — tokenization, positional encoding and training recipe dominate, and a model two orders of magnitude smaller can match a flagship.

BPE's cost is the one that matters for Part XIV's downstream applications. Because the token boundaries depend on the sequence content, a single-nucleotide substitution can re-segment an entire window; a reference and its variant may tokenize to different token counts. Masked-marginal scoring at a token position is then ill-defined, and this is the structural reason the variant-effect chapters (Ch. 121) rely on single-nucleotide models.

## Nucleotide Transformer: scale and multi-species breadth

The Nucleotide Transformer (Dalla-Torre et al., *Nat. Methods* 2025, bioRxiv 2023.01.11.523679) explored the other axis. Version 1 released four models — human reference 500M, 1000 Genomes 500M, 1000 Genomes 2.5B, and multispecies 2.5B — tokenized into non-overlapping 6-mers with a 6 kb context (~1000 tokens); NT-v2 extends to 12 kb and spans 50M to 500M parameters. The three corpora isolate three hypotheses: that the single human reference is enough, that human population diversity (3,202 genomes from the 1000 Genomes Project) adds signal, and that cross-species breadth (850 species including 11 model organisms) adds more.

The multispecies corpus wins. Evaluated on 18 curated tasks — splice sites from GENCODE, promoters from the Eukaryotic Promoter Database, histone marks and enhancers from ENCODE — with 10-fold cross-validation, NT-v2 250M reached the best average MCC of 0.769 against BPNet baselines at 0.665 (original) and 0.683 (28M-parameter version). Parameter-efficient fine-tuning, training about 0.1% of weights, matched 6 and surpassed 12 of 18 tasks, outperforming linear and MLP probing, which matched 5 and surpassed 8.

Two findings from this paper generalise beyond it and should shape how any encoder is used.

**Intermediate layers carry the best representations.** Probing ten layers, the best-performing layer is never the last. On the enhancer-types task the spread between best and worst layer reached 38%. The final layer is specialised to the masked-token reconstruction objective and discards information that the task needs; the representation to extract is somewhere in the middle, and where exactly depends on both model and task. Any pipeline that reflexively takes `last_hidden_state` is leaving a large fraction of the available accuracy on the table.

**Population diversity adds less than species diversity.** The 1000 Genomes corpus contains 3,202 human genomes that differ from the reference at ~$3 \times 10^6$ positions each — almost all of them neutral or nearly so. Cross-species sequence differs at positions where selection has had tens of millions of years to act. The informative variation for a constraint-learning objective is the second kind.

## Layer selection in practice

```python
import numpy as np, torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import cross_val_score

@torch.no_grad()
def layer_embeddings(model, tokenizer, seqs, device="cuda", batch=16):
    """Mean-pooled hidden states from every layer: (n_layers+1, n_seqs, hidden)."""
    outs = []
    for i in range(0, len(seqs), batch):
        enc = tokenizer(seqs[i:i + batch], return_tensors="pt",
                        padding=True, truncation=True).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states   # tuple of (B, T, H)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = [ (h * mask).sum(1) / mask.sum(1) for h in hs ]      # masked mean pool
        outs.append(torch.stack(pooled).float().cpu().numpy())
    return np.concatenate(outs, axis=1)

def best_layer(model, tokenizer, seqs, y, cv=5):
    """Select the probing layer by cross-validated score, not by convention."""
    E = layer_embeddings(model, tokenizer, seqs)
    scores = [cross_val_score(LogisticRegressionCV(max_iter=2000, n_jobs=-1),
                              E[l], y, cv=cv, scoring="roc_auc").mean()
              for l in range(E.shape[0])]
    return int(np.argmax(scores)), scores
```

The layer sweep costs one forward pass over the probe set and a logistic regression per layer. Report the sweep, not just the maximum: a model whose accuracy is flat across layers is representing the task feature broadly, while a sharp peak indicates a feature that exists at one depth only and may not survive a distribution shift.

## DNABERT-S: making the embedding space species-aware

Masked-LM pretraining optimises reconstruction, not geometry. Nothing in the objective requires that two sequences from the same genome embed near each other, and in practice they frequently do not — which breaks the main application of DNA embeddings in metagenomics, where reads of unknown origin must be clustered into species-level bins (Ch. 85).

DNABERT-S (Zhou et al., arXiv:2402.08777) fixes the geometry with a two-phase contrastive curriculum, initialised from DNABERT-2 (117M). Positive pairs are two non-overlapping 10 kb sequences from the same reference genome, so the only shared label is species identity.

*Phase I* trains one epoch of weighted SimCLR: a cosine-similarity contrastive loss at temperature 0.05 in which nearer negatives receive higher weight, concentrating gradient on the hard negatives that a uniform InfoNCE would dilute.

*Phase II* trains two epochs of Manifold Instance Mixup. A random intermediate layer is selected per step; the batch's hidden states at that layer are shuffled and blended with weight drawn from Beta(1.0, 1.0); the blended states continue through the remaining layers and the contrastive loss is computed against correspondingly mixed virtual labels. Mixing in representation space rather than input space is essential here — interpolating two nucleotide sequences produces nothing, whereas interpolating two hidden states produces a point on the manifold between two species, and the model is forced to keep the manifold smooth and the species directions linearly separable.

Training used ~2M pairs from viral, fungal and bacterial GenBank reference genomes, Adam at 3e-6, batch 48, ~48 hours on 8 A100-80GB. The result is a K-means ARI of 53.80 averaged across datasets against 26.47 for the strongest baseline (tetranucleotide frequency), roughly twice the clustering quality; about twice as many species recovered at F1 > 0.5 in metagenomic binning, over 80% of species on synthetic datasets and ~40% on the realistic Marine and Plant sets; and few-shot classification with 2 labelled examples per species that beats the best baseline given 10.

Two conclusions follow. First, the tetranucleotide-frequency baseline at ARI 26.47 is not negligible — composition alone carries much of the species signal, which is the recurring theme of the audit literature (Ch. 122). Second, the embedding geometry a model produces is a function of the objective, and if an application needs a particular geometry, the objective must ask for it. Masked-LM pretraining plus a contrastive post-training stage is the standard recipe for this, and it recurs in single-cell models (Ch. 437).

## Alignment-based encoders: GPN and GPN-MSA

A separate first-generation line kept the alignment rather than amortising it. GPN trains a convolutional masked language model on unaligned genomes; GPN-MSA (Benegas et al., bioRxiv 2023.10.10.561776; 86M parameters) conditions each human position on the corresponding column of a whole-genome alignment of 100 vertebrates, so the model receives the evolutionary evidence directly instead of inferring it from weights. The result is a genome-wide variant effect predictor that reaches AUROC ~0.90 on held-out clinical variant sets with two orders of magnitude fewer parameters than Evo 2, at the cost of requiring a whole-genome alignment at inference.

The architectural descendant, RAGenome (168M, arXiv:2610.11761), makes the retrieval explicit. For a human query it retrieves aligned homologs from a 100-vertebrate whole-genome alignment, strips the gap tokens (73% of the alignment), preserves each residual token's original alignment column as its rotary position index, and samples species under a fixed token budget by round-robin across phylogenetic clades so no clade dominates — 89 retrieved species after excluding the query's own clade. Each species carries a taxonomy embedding derived from its NCBI lineage. The network is 15 layers: 12 sliding-window local attention layers with window 512, and 3 cross-attention layers where the query attends to the retrieved set. Context reaches 13,312 nucleotides, about $100\times$ the 128-256 nt of earlier MSA-conditioned gLMs, trained in four stages of progressively extended context.

The reported comparison is the most useful single table for calibrating what pretraining scale buys:

| Model | Params | MSA | Gene finding (MCC) | Variant effect (AUROC) |
|---|---|---|---|---|
| RAGenome | 168M | yes | 0.60 | 0.87 |
| GPN-Star | 200M | yes | 0.45 | 0.92 |
| GPN-MSA | 86M | yes | 0.43 | 0.90 |
| NT-MS | 2.5B | no | 0.66 | 0.57 |
| Evo 2 | 7B | no | 0.81 | 0.80 |
| HyenaDNA | 1M ctx | no | 0.33 | - |

The two columns disagree about which model is best, and the disagreement is informative. Gene finding rewards learned sequence grammar, so the large unaligned models lead. Variant effect prediction rewards knowing which positions are conserved, so the alignment-conditioned models lead despite being 10-30$\times$ smaller; NT-MS at 2.5B scores 0.57, barely above chance. RAGenome's total training cost was ~16,000 GPU hours against Evo 2's months on >2,000 GPUs.

The honest reading is that "foundation model" conflates two capabilities that scale differently. If the downstream question is conservation, supplying the alignment is dramatically more compute-efficient than making the model rediscover it. If the downstream question requires generation, or if no alignment exists — synthetic sequence, a newly assembled non-model genome, a designed regulatory element — the alignment-free model is the only option. Design pipelines in Part XVII are in the second regime by construction.
