# Chapter 33 - Polishing and Neural Consensus

- [Read consensus: DeepConsensus](#read-consensus-deepconsensus)
  - [Inputs](#inputs)
  - [Architecture](#architecture)
  - [The alignment loss](#the-alignment-loss)
  - [Reported effect](#reported-effect)
- [Assembly polishing: Medaka and dorado polish](#assembly-polishing-medaka-and-dorado-polish)
  - [Medaka](#medaka)
  - [dorado polish](#dorado-polish)
- [Measured performance](#measured-performance)
- [When polishing introduces error](#when-polishing-introduces-error)
  - [Homopolymers](#homopolymers)
  - [Atypical DNA modifications](#atypical-dna-modifications)
  - [Model and draft mismatch](#model-and-draft-mismatch)
  - [Repeat regions and paralog pull](#repeat-regions-and-paralog-pull)
  - [When not to polish at all](#when-not-to-polish-at-all)

Polishing is consensus calling given an existing sequence hypothesis. The draft supplies coordinates, reads are aligned to it, and a model decides what each position should have been. The operation appears at two distinct points in a pipeline, and conflating them produces most of the confusion in this area: *read* polishing improves individual reads before assembly, and *assembly* polishing improves a consensus after. DeepConsensus and `dorado correct` do the first. Medaka and `dorado polish` do the second.

Both are learned models over alignment-derived features, and both share a structural hazard: a polisher trained on one error distribution, applied to data from another, systematically converts correct bases into incorrect ones while the standard accuracy metrics report improvement (Ch. 32).

## Read consensus: DeepConsensus

PacBio HiFi reads are not single observations. A circularized template is read repeatedly by one zero-mode waveguide, producing *subreads* at roughly 10-15% error each, which `pbccs` collapses into one circular consensus sequence. DeepConsensus (Baid et al., *Nat Biotechnol*, 2023) replaces the collapse step with a learned model.

### Inputs

Subreads and the `pbccs` draft are aligned, and the CIGAR is used to place every subread base against a draft coordinate. The resulting matrix is cut into 100 bp windows, with up to 20 subreads per window. Each position carries:

| Feature | Range | Embedding size |
|---|---|---|
| subread base | A, C, G, T, gap | 8 |
| pulse width (PW) | capped at 9 | 8 |
| interpulse duration (IPD) | capped at 9 | 8 |
| subread strand | 2 values | 2 |
| signal-to-noise per base type (SN) | rounded, capped at 15 | 8 |
| `pbccs` draft base | A, C, G, T, gap | 8 |

PW and IPD are kinetic features: how long the polymerase dwelled on an incorporation and how long it paused before it. They carry information the base identity does not, which is why the model beats a purely base-level consensus, and they are the same class of feature as ONT's move tables below.

### Architecture

A six-layer encoder-only transformer, hidden dimension 560, two attention heads per layer, feedforward inner dimension 2048, with a shared feedforward head and softmax over $\{A, C, G, T, \$\}$ at each position. There is no decoder: fixed padding tokens let the output exceed the input length, so insertions relative to the draft are representable, and the gap token `$` is stripped at inference.

```python
import jax
import jax.numpy as jnp
import flax.linen as nn

N_BASE, N_PW, N_IPD, N_SN, N_STRAND, EMB = 5, 10, 10, 16, 2, 8
GAP_ID = 4


def sinusoidal_positions(length: int, d_model: int) -> jnp.ndarray:
    pos = jnp.arange(length)[:, None]
    i = jnp.arange(d_model // 2)[None, :]
    angle = pos / jnp.power(10000.0, (2.0 * i) / d_model)
    return jnp.concatenate([jnp.sin(angle), jnp.cos(angle)], axis=-1)[None]


class DeepConsensusEncoder(nn.Module):
    """Gap-aware transformer encoder over a window of aligned subreads."""
    d_model: int = 560
    n_layers: int = 6
    n_heads: int = 2
    d_ff: int = 2048
    dropout: float = 0.1

    @nn.compact
    def __call__(self, feats, train: bool = False):
        """feats:
             bases, pw, ipd, strand : int32 (B, S, W)
             ccs                    : int32 (B, W)
             sn                     : int32 (B, 4)
           returns logits (B, W, N_BASE)
        """
        B, S, W = feats["bases"].shape
        e_base = nn.Embed(N_BASE, EMB, name="emb_base")(feats["bases"])
        e_pw = nn.Embed(N_PW, EMB, name="emb_pw")(feats["pw"])
        e_ipd = nn.Embed(N_IPD, EMB, name="emb_ipd")(feats["ipd"])
        e_strand = nn.Embed(N_STRAND, 2, name="emb_strand")(feats["strand"])

        # (B, S, W, 26) -> (B, W, S*26): subreads become channels of a position
        per_read = jnp.concatenate([e_base, e_pw, e_ipd, e_strand], axis=-1)
        per_read = per_read.transpose(0, 2, 1, 3).reshape(B, W, S * (3 * EMB + 2))

        e_ccs = nn.Embed(N_BASE, EMB, name="emb_ccs")(feats["ccs"])        # (B,W,8)
        e_sn = nn.Embed(N_SN, EMB, name="emb_sn")(feats["sn"])             # (B,4,8)
        e_sn = jnp.repeat(e_sn.reshape(B, 1, 4 * EMB), W, axis=1)          # (B,W,32)

        x = jnp.concatenate([per_read, e_ccs, e_sn], axis=-1)
        x = nn.Dense(self.d_model, name="proj")(x)
        x = x + sinusoidal_positions(W, self.d_model)

        for i in range(self.n_layers):
            h = nn.LayerNorm(name=f"ln_attn_{i}")(x)
            h = nn.MultiHeadDotProductAttention(
                num_heads=self.n_heads,
                qkv_features=self.d_model,
                dropout_rate=self.dropout,
                deterministic=not train,
                name=f"attn_{i}",
            )(h, h)
            x = x + h
            h = nn.LayerNorm(name=f"ln_ff_{i}")(x)
            h = nn.Dense(self.d_ff, name=f"ff_in_{i}")(h)
            h = nn.relu(h)
            h = nn.Dropout(self.dropout, deterministic=not train)(h)
            h = nn.Dense(self.d_model, name=f"ff_out_{i}")(h)
            x = x + h

        x = nn.LayerNorm(name="ln_out")(x)
        return nn.Dense(N_BASE, name="head")(x)
```

### The alignment loss

Per-position cross-entropy against a fixed label sequence is the wrong objective here, because the model's output length need not equal the label length and the correspondence between output positions and true bases is not given. DeepConsensus optimizes a loss defined as a smooth minimum over *alignments* between the output and the truth.

An alignment is an increasing set of position pairs. Aligned output positions pay cross-entropy against the true base, output positions left unaligned (insertions) pay cross-entropy against `$` so they are removed at inference, and true bases with no output position (deletions) pay a tuned fixed penalty $\gamma > 0$. With cost matrix $C_{ij} = -\log p_i(y_j)$, insertion cost $I_i = -\log p_i(\$)$, and $\text{softmin}_\epsilon(v) = -\epsilon \log \sum_u e^{-v_u/\epsilon}$:

$$D_{ij} = \text{softmin}_\epsilon\big(D_{i-1,j-1} + C_{ij},\; D_{i-1,j} + I_i,\; D_{i,j-1} + \gamma\big),$$

with $D_{0j} = j\gamma$ and $D_{i0} = \sum_{i' \le i} I_{i'}$, and the loss is $D_{nm}$. At $\epsilon = 0$ the softmin is a hard min and the loss is the single best alignment's cost; $\epsilon > 0$ averages over alignments and makes the loss differentiable in the usual sense rather than only subdifferentiable.

```python
def gate_loss(logits, labels, label_len: int, gamma: float = 1.0, eps: float = 0.1):
    """Gap-aware alignment loss for one example.

    logits    : (W, N_BASE) model output
    labels    : (M,) int32 true base ids (no gap token)
    label_len : M, static (shapes must be known at trace time)
    eps = 0.0 recovers the single best alignment.
    """
    logp = jax.nn.log_softmax(logits, axis=-1)
    match = -logp[:, labels]          # (W, M) cost of aligning output i to base j
    insert = -logp[:, GAP_ID]         # (W,)   cost of calling output i an insertion

    if eps == 0.0:
        softmin = jnp.min
    else:
        softmin = lambda v: -eps * jax.scipy.special.logsumexp(-v / eps)

    def row_step(prev_row, inputs):
        m_row, ins_i = inputs                      # (M,), scalar
        d0 = prev_row[0] + ins_i                   # column 0: output i is an insertion

        def col_step(d_left, j):
            cand = jnp.stack([
                prev_row[j] + m_row[j],            # D[i-1, j-1] + C[i, j]
                prev_row[j + 1] + ins_i,           # D[i-1, j]   + I[i]
                d_left + gamma,                    # D[i, j-1]   + gamma
            ])
            d = softmin(cand)
            return d, d

        _, rest = jax.lax.scan(col_step, d0, jnp.arange(label_len))
        return jnp.concatenate([d0[None], rest]), None

    init_row = gamma * jnp.arange(label_len + 1, dtype=logits.dtype)
    final_row, _ = jax.lax.scan(row_step, init_row, (match, insert))
    return final_row[label_len]
```

The nested scan above is $O(WM)$ sequential steps and is correct but slow; the reference implementation uses a wavefront formulation that computes each anti-diagonal in parallel, which is what makes it viable on GPU and TPU. Inference is `argmax` per position with `$` tokens dropped.

Labels come from mapping each `pbccs` CCS read to the HG002 diploid assembly and extracting the label sequence at the primary alignment's coordinates, which is why labels can be longer than any subread supports: the truth asserts bases that no subread observed. Training used Adam at $10^{-4}$, dropout 0.1, 50 epochs on 128 TPU v3 cores at batch size 256 per core, with chromosomes 1-19 for training and 21-22 for tuning, and HG003, HG004, HG006 and HG007 as full holdouts.

### Reported effect

| Metric | `pbccs` | DeepConsensus |
|---|---|---|
| Read errors | baseline | 42% reduction |
| Yield at Q20 | baseline | +9% |
| Yield at Q30 | baseline | +27% |
| Yield at Q40 | baseline | +90% |
| Mean Qconcordance | 26.6 | 28.94 |

Downstream, hifiasm on two SMRT Cells of HG003 reads: NG50 4.9 Mb to 17.2 Mb, gene completeness 94% to 97%, false gene duplication 1.1% to 0.5%, base accuracy Q43 to Q45, variant-calling errors down 24%.

The yield figures are the operationally important ones and they are strongly non-uniform: +9% at Q20 against +90% at Q40. The model does not shift the whole accuracy distribution by a constant; it moves reads that were nearly good enough across the threshold. The consequence for assembly is the NG50 jump from 4.9 to 17.2 Mb on a two-cell dataset: at marginal coverage, the number of reads above the assembler's usable-accuracy threshold is what limits contiguity, and that is exactly what DeepConsensus increases. At high coverage the gain in assembly contiguity is correspondingly smaller, because the assembler already had enough usable reads.

## Assembly polishing: Medaka and dorado polish

### Medaka

Medaka applies a neural network to a pileup of reads aligned to a draft, and since version 2.0 is implemented in PyTorch. The workflow is align, infer per region, aggregate:

```bash
# one-shot wrapper: model auto-selected from basecaller annotations in the input
medaka_consensus -i reads.fastq.gz -d draft.fasta -o medaka_out -t 16

# bacterial methylation model, for R10 chemistries
medaka_consensus -i reads.fastq.gz -d draft.fasta -o medaka_out -t 16 --bacteria

# explicit stages, for parallelisation across regions
mini_align -i reads.fastq.gz -r draft.fasta -m -p calls_to_draft -t 16
medaka inference calls_to_draft.bam medaka.hdf \
  --model dna_r10.4.1_e8.2_400bps_hac@v4.1.0:consensus --region chr1 chr2
medaka sequence medaka*.hdf draft.fasta consensus.fasta
```

Model selection is the part that breaks. Medaka resolves the model from basecaller annotations in the input (`medaka tools resolve_model --auto_model` previews the choice); `--bacteria` selects the latest compatible bacterial model and *errors out* when compatibility cannot be determined, for instance when basecaller version information is missing. Named models carry a `:consensus` or `:variant` suffix. The available bacterial models are `r1041_e82_400bps_bacterial_methylation_v2` and its predecessor `r1041_e82_400bps_bacterial_methylation`. Diploid variant calling in medaka is deprecated in favour of Clair3 (Ch. 40), and the read-level models are documented as intended mainly for human genome polishing, computationally heavy, not auto-selected, and superseded by `dorado polish`.

One documented caveat is easy to overlook and has real consequences: medaka was trained on Flye drafts, and the documentation states that drafts from other sources may give different results. A polisher learns the error distribution of *the draft it was trained on*, not only of the reads.

### dorado polish

```bash
dorado aligner draft.fasta unmapped_reads.bam \
  | samtools sort --threads 16 > aligned_reads.bam
samtools index aligned_reads.bam

dorado polish aligned_reads.bam draft.fasta > polished.fasta
dorado polish aligned_reads.bam draft.fasta --bacteria > polished.fasta
dorado polish aligned_reads.bam draft.fasta -o out_dir --qualities   # consensus.fastq
dorado polish aligned_reads.bam draft.fasta --vcf  > variants.vcf
dorado polish aligned_reads.bam draft.fasta --gvcf > all_positions.vcf
```

The input constraints are strict and each one is a failure mode in practice. Only BAMs aligned with `dorado aligner` are accepted. `@RG` lines naming the basecaller model are required, or model auto-resolution fails. If the `mv` tag (move tables, produced by basecalling with `--emit-moves`) is present, a move-aware model is selected automatically; otherwise the non-move model is used. Duplex models are unsupported. Multiple read groups with *different* basecaller models cause an error that `--ignore-read-groups` does not override, because one run uses one model; select a single group with `--RG`. Mixing simplex and duplex reads in one BAM is the common cause.

```bash
# verify move tables are present: this count should equal samtools view -c
samtools view --keep-tag "mv" -c aligned_reads.bam
```

**`dorado polish` is haploid and does no phasing.** For a diploid or polyploid assembly the haplotypes must be separated beforehand (Ch. 30). Polishing a diploid assembly with unphased reads drives every heterozygous site toward the majority allele or toward a chimera, systematically erasing heterozygosity, which is both an accuracy loss and the destruction of the information the diploid assembly existed to capture.

Move tables are the ONT analogue of PacBio's PW and IPD: they encode the dwell time of the signal under each called base. They matter most where base identity alone is ambiguous, which is homopolymers, where the number of bases is a function of dwell duration rather than of signal level (Ch. 25).

## Measured performance

Ten bacterial genomes, nine unique species, 44.9 Mbp total. Drafts were Raven assemblies from 50x-subsampled ONT reads with large indels manually corrected, containing 270 base errors in total (Q52.2). Errors counted per base; counting each indel as a single event gives 174 instead of 270. All runs on CPU (Wick, 2025-02-07).

| Method | Model | Errors | Overall Q | Median time | Median RAM |
|---|---|---|---|---|---|
| none (draft) | - | 270 | 52.2 | - | - |
| medaka | bacterial methylation | 26 | 62.4 | 2:09 | 7.2 GB |
| medaka | sup v5.0.0 | 100 | 56.5 | 1:44 | 7.1 GB |
| dorado polish | bacterial | 25 | 62.5 | 3:30 | 10.3 GB |
| dorado polish | sup, no move tables | 203 | 53.4 | 1:00:35 | 46.5 GB |
| dorado polish | sup, move-aware | 101 | 56.5 | 1:02:23 | 46.7 GB |

Three results worth extracting. The bacterial models cut errors roughly tenfold (270 to 25 or 26) and the general sup models did not (270 to 100-203): a model matched to the organism class beats a bigger model matched to the chemistry. Medaka's and dorado's bacterial outputs differed by 1 bp across all ten genomes and their weights were confirmed identical, so the choice between them is about runtime and memory, not accuracy. Move tables halved the error count for the read-level sup model (203 to 101) and changed the bacterial model's output not at all, because the bacterial model is a pileup model and does not consume dwell information.

A later study (Wick, 2026-06-19) scaled this up: 5 genomes × 3 basecalling models (hac@v5.2.0, hac@v6.0.0, sup@v5.2.0) × 10 read subsets = 150 assemblies, 3 excluded, 147 polished with 3 model variants for 441 polished assemblies. On an H100, the bacterial model took 4-5 s per assembly and the read-level models 10-12 s.

| Polisher | Assemblies worse | Same | Better | Degrading changes | Neutral | Improving changes |
|---|---|---|---|---|---|---|
| bacterial (pileup) | 6 | 12 | 129 | 300 | 18 | 1,615 |
| read-level | 22 | 10 | 115 | 604 | 20 | 1,275 |
| read-level + moves | 14 | 16 | 117 | 587 | 21 | 1,288 |

Median errors fell for every polishing model and every basecalling model, and polished hac@v6.0.0 assemblies remained behind sup@v5.2.0. The columns that matter are the left ones. The best model made 300 degrading changes out of 1,933 total, and made 6 of 147 assemblies worse overall. The read-level models made roughly twice as many degrading changes. Polishing is a net improvement with a roughly 15-30% per-change error rate, which is acceptable when a draft sits at Q52 and irrelevant when it sits at Q60, because at Q60 the polisher's own error rate exceeds the draft's.

## When polishing introduces error

### Homopolymers

Homopolymer length is the residual error class for both major long-read technologies, for the same underlying reason in different physics: the signal distinguishing $n$ from $n+1$ identical bases is duration, not identity, and duration estimates have variance that grows with $n$. ONT basecalls carry the error, and a polisher trained on reads with that bias learns to reproduce a biased length distribution rather than to correct it. The move-table result quantifies the effect: giving the read-level model access to dwell times halved its error count, which means roughly half of its errors were length calls it could not make without timing information. Verkko restores homopolymers only in its final consensus stage (Ch. 30), so homopolymer length in a Verkko assembly is determined entirely by that stage and is the correct target for polishing.

Two practical consequences. First, a polisher without move tables is materially worse at exactly the error class that dominates, so basecall with `--emit-moves` if `dorado polish` will be used. Second, homopolymer errors in coding sequence cause frameshifts, which is why gene-space completeness (Ch. 32) is sensitive to polishing in a way that QV is not, and why short tandem repeat genotyping is basecalling-model dependent (Ch. 44).

### Atypical DNA modifications

The sharpest documented case of polishing failing systematically is a *Klebsiella* genome that carried far more errors than the others in the 2026 benchmark and in which read-level polishing produced little or no improvement, while the pileup bacterial model still helped. The initial hypothesis, phosphorothioate modification, was rejected after no `dnd` or `ssp` gene cluster was found. The *dpd* system, which installs 7-deazaguanine modifications, was found in the genome and is the likely cause.

The mechanism is general and worth stating in the abstract, because it will recur with every new organism: a nanopore basecaller is a learned map from ionic current to base identity, trained on DNA carrying the modifications present in its training set. A modification absent from that set shifts the current signature of the modified base and its neighbours, producing a *systematic* miscall at every occurrence. A polishing model trained on the same distribution then sees reads that agree with each other on the wrong base and confirms it. Every observation is consistent and every observation is wrong, so coverage does not help and read-level modelling does not help. The defences are: use a pileup model rather than a read-level one, since it depends less on per-read signal features that the modification has shifted; screen the genome for modification systems (*dnd*/*ssp* for phosphorothioate, *dpd* for 7-deazaguanine, the organism's restriction-modification complement generally); and treat an assembly whose error count is an outlier against its cohort as suspect for this cause rather than for coverage.

This case is also the clearest demonstration of the QV blind spot from Ch. 32. The assembly agrees with the reads, so the reads' k-mers confirm the assembly's k-mers, and a Merqury QV computed from the same ONT data reports high accuracy on sequence that is systematically wrong. Only an orthogonal measurement (Illumina k-mers, a reference, or the gene annotation showing impossible frameshifts) detects it.

### Model and draft mismatch

Every polisher in current use is a model of a specific joint distribution over chemistry, basecaller version, organism class and draft assembler. Mismatching any of the four degrades results, and the tools enforce only some of the constraints:

| Mismatch | Enforced? | Consequence |
|---|---|---|
| basecaller model vs polishing model | yes (`@RG` resolution; error on mixed RGs) | run fails rather than silently degrades |
| missing move tables | partially (non-move model auto-selected) | roughly 2x error rate, silently |
| duplex reads to `dorado polish` | yes (unsupported) | run fails |
| chemistry vs `--bacteria` model | yes (medaka errors if incompatible) | run fails |
| organism class vs model | no | medaka-sup gives 100 errors where medaka-bac gives 26 |
| draft assembler vs training drafts | no | undocumented magnitude; medaka was trained on Flye |
| diploid assembly to a haploid polisher | no | heterozygous sites collapsed toward one allele |

The unenforced rows are the dangerous ones, and the last is the worst because it produces a confidently wrong, internally consistent result.

### Repeat regions and paralog pull

Reads from a segmental duplication's other copy will align to a draft copy when the divergence between copies is near the read error rate (Ch. 29). The polisher then sees a pileup mixing two paralogs and calls consensus toward the majority, erasing the paralogous sequence variants that distinguish them. The result is a polished assembly with better genome-wide QV and *collapsed* duplications, measurable only by multi-copy gene recovery (`asmgene -i.99`) and not by QV at all. Mitigation is mapping-quality filtering, haplotype-aware alignment, or excluding flagged duplicated and collapsed blocks (HMM-Flagger's `Dup` and `Col`, Ch. 32) from polishing.

### When not to polish at all

A HiFi-based hifiasm or Verkko assembly arrives at QV 50-56 (Ch. 30). The measured per-change degradation rate of ONT polishers is high enough that applying one to such a draft is likely to be neutral or harmful. The ordering that works is: polish reads before assembly (DeepConsensus for HiFi, `dorado correct` for ONT), polish an ONT-only assembly with a model matched to organism and chemistry, and do not polish a HiFi assembly with ONT reads. T2T-HG002 v1.1 reached Q68.9 not through an off-the-shelf polisher but through three rounds of curation making 38,037 small corrections and 210 larger consensus patches (Ch. 31), which is the honest characterization of what it takes to improve on a modern HiFi draft.

The decision rule that follows from the measurements: estimate the draft's error count, estimate the polisher's degrading-change rate on comparable data, and polish only when the expected improvement exceeds the expected damage. For a Q52 bacterial draft with 270 errors and a bacterial model making roughly 2 degrading changes per 11 improving ones, that is a clear yes. For a Q55 human HiFi assembly polished with ONT reads and a general model, it is not.
