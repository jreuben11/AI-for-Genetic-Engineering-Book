# Chapter 131 - Multimodal Protein Models

- [Modalities as token tracks](#modalities-as-token-tracks)
- [The all-rates masking objective](#the-all-rates-masking-objective)
- [Generative sampling across modalities](#generative-sampling-across-modalities)
- [Function conditioning](#function-conditioning)
- [esmGFP](#esmgfp)
- [Where multimodal models fit](#where-multimodal-models-fit)

## Modalities as token tracks

A protein has a sequence, a structure, and a set of functional annotations. Models that handle only one of these need a separate model for every direction of inference: a folding model for sequence to structure (Ch. 129), an inverse folding model for structure to sequence (Ch. 132), an annotation model for sequence to function (Ch. 134). A joint model over all three handles every direction, and every partial-information case, with one set of weights.

ESM3 (Hayes et al., *Science* 2025, bioRxiv 2024.07.01.600583) is the model this chapter follows. The obstacle is that the modalities are of different types. Sequence is discrete and one-dimensional. Structure is continuous and three-dimensional. Function is a set-valued annotation drawn from controlled vocabularies. ESM3's solution is to discretise all of them into per-residue token tracks, so each modality is a string of the same length and a single transformer reads and writes all of them.

**Structure tokenization.** A discrete autoencoder encodes the local atomic neighbourhood around each residue into one token per residue, reconstructing structure to under 0.5 Å RMSD on CAMEO. A structure becomes a string of codebook indices aligned one-to-one with the sequence. The alternative representations of Ch. 11 — coordinates, distance maps, frames — are continuous and need purpose-built equivariant architecture; a discrete per-residue code needs none, at the cost of quantisation error and of discarding global pose, which must be recovered by a separate decoder.

**Function tokenization.** Keyword tokens derived from InterPro and GO terms, plus residue-level multi-hot annotations. Two further derived tracks, SS8 secondary structure and solvent-accessible surface area, give coarser structural abstractions that are easier to specify in a prompt than structure tokens are.

**Architecture.** A bidirectional transformer with shallow per-track MLP output heads and a geometric attention mechanism in the first block that conditions on backbone coordinates directly, so the continuous geometry is available where it is most informative rather than only through quantised tokens.

## The all-rates masking objective

Training is generative masked language modelling, but supervision spans *all* masking rates under a noise schedule rather than the fixed ~15% of BERT. High masking rates teach generation from little context; low rates teach representation. A single model therefore serves as both an encoder for downstream probing and a generator, which a fixed-rate masked LM does not: a model trained only at 15% masking is poor at generating from a nearly empty context, because it has never been asked to.

This is the same insight as discrete diffusion (Ch. 139) arrived at from the other direction. A diffusion model over discrete sequence is trained across all noise levels by construction, with masking as the forward process. ESM3's objective is a masked LM that has become a discrete diffusion model in all but name, and the iterative decoding procedure below is the reverse process.

**Scale.** 1.4B, 7B and 98B parameters, the largest with 216 transformer blocks, trained at ~$1.07 \times 10^{24}$ FLOPs on 2.78 billion natural proteins and 771 billion unique tokens. Training data totals 3.15 billion sequences, 236 million structures and 539 million proteins with function annotations, augmented with synthetic sequences from an inverse folding model — the structural corpus being far smaller than the sequence corpus is the main asymmetry the architecture has to absorb.

## Generative sampling across modalities

Tokens are sampled iteratively from a fully or partially masked context, one at a time or in parallel, in any order, until nothing remains masked. Because masking is the only conditioning mechanism, arbitrary conditioning patterns are available with no retraining:

| Prompt | Task |
|---|---|
| Sequence given, structure masked | Folding |
| Structure given, sequence masked | Inverse folding |
| Sequence given, function masked | Annotation |
| Function keyword given, rest masked | Functional de novo design |
| Partial structure at specified positions, rest masked | Motif scaffolding (Ch. 137) |
| Sequence with gaps, structure given | Loop design, library design |

```python
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig
import torch

model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda")

def generate(prompt: ESMProtein, schedule, seed=0):
    """A chain of thought is an ordered list of (track, steps, temperature).
    Order matters: generating structure before sequence lets the backbone be filtered
    on geometry before any sequence exists, so sequence work is never spent on a
    backbone that already fails the design constraint."""
    torch.manual_seed(seed)
    out = prompt
    for track, steps, temp in schedule:
        out = model.generate(out, GenerationConfig(track=track, num_steps=steps,
                                                   temperature=temp))
    return out

# Function-conditioned generation: name the activity, let the model supply the rest.
prompt = ESMProtein(sequence="_" * 220, function_annotations=None)
design = generate(prompt, [("structure", 12, 0.8),
                           ("sequence", 24, 0.7),
                           ("structure",  8, 0.0)])

# Scaffolding a fixed motif: the motif's own coordinates are the prompt.
motif = ESMProtein.from_pdb("site.pdb")
scaffold_prompt = ESMProtein(
    sequence="_" * 40 + motif.sequence + "_" * 60,
    coordinates=torch.cat([torch.full((40, 37, 3), float("nan")),
                           motif.coordinates,
                           torch.full((60, 37, 3), float("nan"))]),
)
scaffold = generate(scaffold_prompt, [("structure", 16, 0.7), ("sequence", 24, 0.6)])
```

Two sampling parameters carry the quality-diversity trade-off. `num_steps` sets how many decoding iterations the track takes; more steps means fewer tokens committed per step and better joint consistency, at linear cost. `temperature` sets sequence diversity; a final pass at temperature 0 refines rather than explores, which is why the schedules above end with one.

## Function conditioning

Conditioning on a function keyword is the capability that distinguishes this class of model from a structure generator. RFdiffusion (Ch. 137) generates backbones from geometric specifications; it has no notion of "an esterase". ESM3 can be prompted with InterPro or GO terms and will generate sequence and structure consistent with that annotation, because annotation was a training track.

The limitation is inherited from the annotation vocabulary. InterPro and GO terms describe families and broad activities, not specific reactions on specific substrates; a keyword specifies "hydrolase activity", not "hydrolyses this ester at pH 6 with this $k_{\mathrm{cat}}$". Function conditioning therefore produces a protein that resembles members of the annotated class, which is a prior rather than a specification. Enzyme design against a defined reaction still requires the explicit catalytic-geometry machinery of Ch. 141.

Enzyme-specific fine-tunes narrow the gap by retraining on reaction-annotated subsets, so that conditioning tokens correspond to EC numbers or reaction classes rather than to broad families, and by using the model as an enzyme inverse-folding component inside a pocket-design pipeline rather than as an end-to-end generator.

## esmGFP

The design target was a fluorescent protein distant from every known one — a demanding test because fluorescence requires an autocatalytically formed chromophore held in a precise geometry inside a $\beta$-barrel, so almost all sequence changes abolish it.

The chain of thought generated structure tokens first, filtered backbones for active-site geometry, generated sequence conditioned on the surviving structures, then jointly optimised sequence and structure while rejecting chains that lost active-site coordination. Tens of thousands of candidates were drawn from intermediate and final optimisation points, bucketed by similarity to known fluorescent proteins, and ranked.

Round 1 expressed 88 designs in *E. coli* on a single 96-well plate and measured fluorescence at 485 nm excitation. The best, well B8, had 57% identity to its nearest known fluorescent protein and was about 50$\times$ dimmer than natural GFPs. Round 2 continued the chain of thought from B8 and produced esmGFP at well C10.

esmGFP has 58% sequence identity to tagRFP, its closest known relative, differing by 96 mutations, and 36% identity to *A. victoria* GFP. Fluorescence was tracked at 0, 2 and 7 days of maturation: after two days it reached brightness comparable to avGFP, cgreGFP and ppluGFP, maturing more slowly than natural proteins. Peak excitation was 496 nm against EGFP's 489 nm, with peak emission 512 nm for both. Mutating Thr65 and Tyr66 to glycine abolished fluorescence, confirming that the designed chromophore is the source. The authors estimate the design corresponds to over 500 million years of natural evolution from the closest known protein.

What the result establishes: a generative model can produce a functional protein far outside the natural sequence distribution for a function requiring precise chemistry, and it can do so with a wet-lab budget of roughly 200 constructs across two rounds. What it does not establish: one-shot generation. Round 1's best hit was 50$\times$ dimmer than natural and the working protein came from a second round seeded on it, which is a closed-loop campaign (Ch. 458) rather than a single sample. The evolutionary-time figure is a conversion of sequence distance through molecular-clock rates, not a measurement, and should be read as a distance claim.

## Where multimodal models fit

Against the specialists, the joint model trades peak accuracy for flexibility. AlphaFold3 and Boltz-2 fold better (Ch. 130); LigandMPNN designs sequence on a fixed backbone better (Ch. 132); RFdiffusion3 generates backbones in ligand context better (Ch. 138). What no specialist offers is arbitrary partial conditioning: given a fixed catalytic triad's coordinates, a target length, a function keyword and three solvent-exposure constraints, generate the rest. Expressing that as a masking pattern takes one line; expressing it as a pipeline of specialists takes a pipeline, and each interface between stages loses information.

The practical pattern in current design campaigns is to use the joint model for proposal under complex constraints and the specialists for scoring, which keeps generator and oracle architecturally independent (Ch. 136, Ch. 154).
