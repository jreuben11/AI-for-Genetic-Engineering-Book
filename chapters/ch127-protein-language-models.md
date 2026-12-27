# Chapter 127 - Protein Language Models

- [The corpus and the objective](#the-corpus-and-the-objective)
- [What the objective recovers](#what-the-objective-recovers)
- [Where the representations fail](#where-the-representations-fail)
- [Beyond sequence-only modelling](#beyond-sequence-only-modelling)
- [Choosing a model](#choosing-a-model)

## The corpus and the objective

A protein language model is trained on amino acid sequences with a masked or autoregressive objective. The corpus is UniProt and its clustered derivatives — UniRef100, UniRef90, UniRef50 — plus metagenome-derived sets (MGnify, BFD, OMG), totalling $10^8$-$10^9$ sequences. Unlike genomic DNA (Ch. 116), the alphabet has 20 letters, the functional unit is unambiguous — the residue — and the sequence length is short enough (median ~350 residues) that quadratic attention is affordable without architectural substitution.

The ESM lineage defines the field's reference points. ESM-1b (Rives et al., *PNAS* 2021) is a 650M-parameter masked LM on UniRef50. ESM-2 (Lin et al., *Science* 2023) scales the same recipe to 8M, 35M, 150M, 650M, 3B and 15B parameters with improved positional encoding, and the 650M checkpoint remains the default in production pipelines because the larger ones do not reliably improve downstream task performance (Ch. 125). ESMFold (Lin et al., *Science* 2023) attaches a structure head to ESM-2's representations and folds from a single sequence with no MSA, trading accuracy for a roughly order-of-magnitude speedup over AlphaFold2 and enabling the ESM Metagenomic Atlas of ~617M predicted structures.

The ProtTrans family (ProtBERT, ProtT5, ProtXLNet) ports the standard NLP encoder zoo, with ProtT5 embeddings widely used for per-residue annotation tasks. ProGen (Madani et al., *Nat. Biotechnol.* 2023) and ProGen2 (Nijkamp et al., *Cell Syst.* 2023) are autoregressive and conditional: sequences are prefixed with control tags for taxonomy and function (Pfam family, GO terms, keywords), so generation can be steered by conditioning on tags rather than by fine-tuning (Ch. 140).

## What the objective recovers

A masked LM trained only on sequence recovers structural and functional information that was never in its loss.

**Contacts from attention.** Attention maps in ESM-1b and ESM-2 contain residue-residue contact information recoverable by a logistic regression on the attention weights — the model learns which residue pairs co-vary and expresses that as attention, which is a rediscovery of the direct-coupling signal (Ch. 128) without an explicit alignment.

**Structure from embeddings.** ESMFold's folding head works because the trunk's representation already encodes enough geometry; the head is comparatively shallow.

**Fitness from likelihood.** Masked marginals (Ch. 116) correlate with deep mutational scanning fitness across hundreds of assays (Ch. 135), with no supervision from any fitness measurement.

**Function from clustering.** Mean-pooled embeddings separate EC classes, GO terms and remote homologs, which is the basis of the annotation methods in Ch. 134.

The mechanism is the same in each case. Selection constrains which sequences exist; a density model over existing sequences estimates those constraints; and the constraints are structural and functional.

## Where the representations fail

The ESM-specific audit literature is substantial and bears directly on engineering use.

**Scaling is unreliable for representations.** Within a model family, downstream task performance plateaus or decreases with scale on many tasks even as perplexity improves. A 35M-parameter model trained on a reduced token set has been shown to reach perplexity comparable to ESM-2 15B and xTrimoPGLM 100B (arXiv:2406.07249; Ch. 125). Reverse distillation and related techniques exist specifically to make representation quality scale monotonically. The practical rule is to benchmark 150M, 650M and 3B on the actual task rather than selecting the largest checkpoint.

**The long tail is represented unevenly.** Viral proteins, underrepresented and divergent, occupy a measurably distinct region of ESM embedding geometry across model sizes (arXiv:2606.12609). Combining genomic with metagenomic protein atlases changes performance specifically on functionally diverse families. A model's apparent competence on a benchmark dominated by well-sampled families says little about a designed or orphan protein.

**Stability prediction has a structural deficiency.** pLMs such as ESM-2 are widely used for $\Delta\Delta G$ prediction on the assumption that evolutionary likelihood tracks thermodynamic stability. It does so only partially: evolutionary constraint reflects function as well as stability, and a residue conserved because it is catalytic is not conserved because it is stabilising. Diagnostic work on pLM-based stability prediction (arXiv:2612.16089) confirms systematic failures traceable to missing structural context, which is why the stability-specific models of Ch. 133 use structure.

**Quantization fails non-uniformly.** Benchmarking six numerical precision configurations for ESM-2 on variant-effect workloads (bioRxiv 10.64898/2026.08.10.744024) shows that benchmark averages hide the cases where reduced precision breaks down. Throughput and memory gains from int8 or fp8 inference are real, and so is accuracy loss concentrated in particular variant classes — which averaging conceals.

**Memorisation is measurable.** Pseudoperplexity on training sequences probes memorisation directly, and the redundancy of UniRef means held-out perplexity partly reflects recall of near-duplicates that clustering failed to remove.

**Epistasis information is partially inaccessible.** Order-resolved analysis of what interaction information survives through ESM-2 (ORBIT-FMIB, arXiv:2610.00672) shows that predictive performance alone does not establish which forms of biological interaction the representation retains — relevant to Ch. 135, where epistasis is the quantity that matters for multi-mutant design.

## Beyond sequence-only modelling

The ESM lineage's current head, ESM3 (Hayes et al., *Science* 2025, bioRxiv 2024.07.01.600583), abandons sequence-only modelling: it discretises structure and functional annotation into per-residue token tracks alongside sequence and trains one bidirectional transformer over the joint distribution, which makes any conditioning pattern a masking pattern and turns the model into a generator as well as an encoder. Ch. 131 covers the tokenization, the training scale, the sampling procedure and the esmGFP design campaign.

## Choosing a model

| Use | Model |
|---|---|
| Per-residue or per-protein features for a supervised head | ESM-2 650M; sweep 150M/650M/3B and layers (Ch. 117) |
| Zero-shot variant effects | ESM-1b or ESM-2 masked marginals; AlphaMissense if clinical (Ch. 121) |
| Single-sequence structure | ESMFold; AlphaFold2 with MSA if accuracy matters (Ch. 129) |
| Conditional sequence generation from family/function tags | ProGen2 |
| Joint sequence-structure-function generation, motif scaffolding | ESM3 (Ch. 131) |
| Stability ($\Delta\Delta G$) | Structure-based predictors, not pLM likelihood (Ch. 133) |

The one combination to avoid is a large pLM's zero-shot likelihood used as a stability oracle in a design loop. It conflates function with stability, has documented structural deficiencies, and is cheap to replace with a model trained on the quantity of interest.
