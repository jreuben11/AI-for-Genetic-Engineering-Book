# Chapter 127 - Protein Language Models

## The corpus and the objective

A protein language model is trained on amino acid sequences with a masked or autoregressive objective. The corpus is UniProt and its clustered derivatives — UniRef100, UniRef90, UniRef50 — plus metagenome-derived sets (MGnify, BFD, OMG), totalling $10^8$-$10^9$ sequences. Unlike genomic DNA (Ch. 116), the alphabet has 20 letters, the functional unit is unambiguous — the residue — and the sequence length is short enough (median ~350 residues) that quadratic attention is affordable without architectural substitution.

The ESM lineage defines the field's reference points. ESM-1b is a 650M-parameter masked LM on UniRef50. ESM-2 scales the same recipe to 8M, 35M, 150M, 650M, 3B and 15B parameters with improved positional encoding, and the 650M checkpoint remains the default in production pipelines because the larger ones do not reliably improve downstream task performance (Ch. 125). ESMFold attaches a structure head to ESM-2's representations and folds from a single sequence with no MSA, trading accuracy for a roughly order-of-magnitude speedup over AlphaFold2 and enabling the ESM Metagenomic Atlas of ~617M predicted structures.

The ProtTrans family (ProtBERT, ProtT5, ProtXLNet) ports the standard NLP encoder zoo, with ProtT5 embeddings widely used for per-residue annotation tasks. ProGen and ProGen2 are autoregressive and conditional: sequences are prefixed with control tags for taxonomy and function (Pfam family, GO terms, keywords), so generation can be steered by conditioning on tags rather than by fine-tuning (Ch. 140).

## What the objective recovers

A masked LM trained only on sequence recovers structural and functional information that was never in its loss.

**Contacts from attention.** Attention maps in ESM-1b and ESM-2 contain residue-residue contact information recoverable by a logistic regression on the attention weights — the model learns which residue pairs co-vary and expresses that as attention, which is a rediscovery of the direct-coupling signal (Ch. 128) without an explicit alignment.

**Structure from embeddings.** ESMFold's folding head works because the trunk's representation already encodes enough geometry; the head is comparatively shallow.

**Fitness from likelihood.** Masked marginals (Ch. 116) correlate with deep mutational scanning fitness across hundreds of assays (Ch. 135), with no supervision from any fitness measurement.

**Function from clustering.** Mean-pooled embeddings separate EC classes, GO terms and remote homologs, which is the basis of the annotation methods in Ch. 134.

The mechanism is the same in each case. Selection constrains which sequences exist; a density model over existing sequences estimates those constraints; and the constraints are structural and functional.

## Where the representations fail

The ESM-specific audit literature is substantial and bears directly on engineering use.

**Scaling is unreliable for representations.** Within a model family, downstream task performance plateaus or decreases with scale on many tasks even as perplexity improves. A 35M-parameter model trained on a reduced token set has been shown to reach perplexity comparable to ESM-2 15B and xTrimoPGLM 100B (Ch. 125). Reverse distillation and related techniques exist specifically to make representation quality scale monotonically. The practical rule is to benchmark 150M, 650M and 3B on the actual task rather than selecting the largest checkpoint.

**The long tail is represented unevenly.** Viral proteins, underrepresented and divergent, occupy a measurably distinct region of ESM embedding geometry across model sizes. Combining genomic with metagenomic protein atlases changes performance specifically on functionally diverse families. A model's apparent competence on a benchmark dominated by well-sampled families says little about a designed or orphan protein.

**Stability prediction has a structural deficiency.** pLMs such as ESM-2 are widely used for $\Delta\Delta G$ prediction on the assumption that evolutionary likelihood tracks thermodynamic stability. It does so only partially: evolutionary constraint reflects function as well as stability, and a residue conserved because it is catalytic is not conserved because it is stabilising. Diagnostic work on pLM-based stability prediction confirms systematic failures traceable to missing structural context, which is why the stability-specific models of Ch. 133 use structure.

**Quantization fails non-uniformly.** Benchmarking six numerical precision configurations for ESM-2 on variant-effect workloads shows that benchmark averages hide the cases where reduced precision breaks down. Throughput and memory gains from int8 or fp8 inference are real, and so is accuracy loss concentrated in particular variant classes — which averaging conceals.

**Memorisation is measurable.** Pseudoperplexity on training sequences probes memorisation directly, and the redundancy of UniRef means held-out perplexity partly reflects recall of near-duplicates that clustering failed to remove.

**Epistasis information is partially inaccessible.** Order-resolved analysis of what interaction information survives through ESM-2 shows that predictive performance alone does not establish which forms of biological interaction the representation retains — relevant to Ch. 135, where epistasis is the quantity that matters for multi-mutant design.

## ESM3: sequence, structure and function in one model

ESM3 changes the formulation from "model sequence" to "model the joint distribution of sequence, structure and function", with every modality discretised into tokens in a shared latent space.

**Tokenization.** Sequence tokens are amino acids. Structure tokens come from a discrete autoencoder that encodes the local atomic neighbourhood around each residue into one token per residue, with reconstruction under 0.5 Å RMSD on CAMEO — so a structure is a string of the same length as its sequence, and structure becomes something a language model can read and write. Function is represented by keyword tokens from InterPro and GO plus residue-level multi-hot annotations, with additional SS8 secondary-structure and SASA tracks as higher-level abstractions.

Per-residue structure tokenization is the central design decision. Alternative structure representations — coordinates, distance matrices, frames (Ch. 11) — are continuous and require architecture built for them. A one-token-per-residue discrete code makes structure exactly as modellable as sequence, lets a single transformer handle both, and makes any conditioning pattern expressible as a masking pattern.

**Architecture and objective.** A bidirectional transformer with shallow per-track MLP heads and geometric attention in the first block conditioning on backbone coordinates. Training is generative masked language modelling with supervision across all masking rates under a noise schedule: high masking rates favour generation, low rates favour representation learning. One model therefore serves both uses, which fixed-rate BERT-style masking does not.

**Scale.** 1.4B, 7B and 98B parameters, the largest with 216 transformer blocks, trained with ~$1.07 \times 10^{24}$ FLOPs on 2.78 billion natural proteins and 771 billion unique tokens; training data totals 3.15 billion sequences, 236 million structures and 539 million proteins with function annotations, plus synthetic sequences from an inverse folding model.

**Generation.** Tokens are sampled iteratively from a fully or partially masked context, one at a time or in parallel, in any order. Because masking is the only conditioning mechanism, any combination of prompts works without retraining: fix an active site's structure tokens and generate the rest; fix a function keyword and generate sequence and structure; fix a sequence and fill in structure.

```python
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig

model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda")

# Scaffold a catalytic triad: positions fixed, everything else generated.
# Underscore = masked. Sequence and structure are prompted independently.
prompt = ESMProtein(sequence="_" * 60 + "H" + "_" * 40 + "D" + "_" * 30 + "S" + "_" * 68)

chain_of_thought = [
    GenerationConfig(track="structure", num_steps=8,  temperature=0.7),
    GenerationConfig(track="sequence",  num_steps=16, temperature=0.7),
    GenerationConfig(track="structure", num_steps=8,  temperature=0.0),  # refine
]
out = prompt
for cfg in chain_of_thought:
    out = model.generate(out, cfg)
```

The ordering is the method, not a detail. Generating structure first and sequence second conditions the sequence on a geometry that can be checked before any sequence exists, which is why the GFP campaign below used exactly this order.

**esmGFP.** The design target was a fluorescent protein distant from all known ones. The chain of thought generated structure tokens first, filtered backbones for active-site geometry, generated sequence conditioned on that structure, then jointly optimised sequence and structure while rejecting chains that lost active-site coordination. Tens of thousands of candidates were drawn from intermediate and final optimisation points, bucketed by similarity to known fluorescent proteins and ranked.

Round 1 tested 88 designs on a 96-well plate in *E. coli*; the best (well B8) had 57% identity to the nearest known fluorescent protein and was ~50$\times$ dimmer than natural GFPs. Round 2 continued the chain of thought from B8 and produced esmGFP (well C10): 58% identity to tagRFP, its closest known relative, with 96 mutations, and 36% identity to *A. victoria* GFP. After two days of maturation esmGFP reached brightness comparable to avGFP, cgreGFP and ppluGFP, though it matured more slowly; peak excitation 496 nm (EGFP 489 nm) and peak emission 512 nm. Mutating Thr65 and Tyr66 to glycine abolished fluorescence, confirming the chromophore. The authors estimate the design is equivalent to over 500 million years of natural evolution from its closest known relative.

Two aspects of this result deserve separation. The protein is real and works, which is a genuine demonstration that a generative model can produce a functional protein far outside the natural distribution for a non-trivial function requiring precise chromophore chemistry. The campaign required two rounds of wet-lab testing of 88 and ~96 designs, with round 1's best hit 50$\times$ dimmer than natural, and the "500 million years" figure is a calibration of sequence distance against molecular-clock rates, not a measurement. The honest summary is a two-round, ~200-construct campaign with a working output — which is excellent by de novo design standards (Ch. 145) and not the same as one-shot generation.

## Choosing a model

| Use | Model |
|---|---|
| Per-residue or per-protein features for a supervised head | ESM-2 650M; sweep 150M/650M/3B and layers (Ch. 117) |
| Zero-shot variant effects | ESM-1b or ESM-2 masked marginals; AlphaMissense if clinical (Ch. 121) |
| Single-sequence structure | ESMFold; AlphaFold2 with MSA if accuracy matters (Ch. 129) |
| Conditional sequence generation from family/function tags | ProGen2 |
| Joint sequence-structure-function generation, motif scaffolding | ESM3 |
| Stability ($\Delta\Delta G$) | Structure-based predictors, not pLM likelihood (Ch. 133) |

The one combination to avoid is a large pLM's zero-shot likelihood used as a stability oracle in a design loop. It conflates function with stability, has documented structural deficiencies, and is cheap to replace with a model trained on the quantity of interest.
