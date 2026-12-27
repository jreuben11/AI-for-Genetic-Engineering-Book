# Chapter 39 - Deep Learning Variant Callers

- [The reframing](#the-reframing)
- [What each channel encodes](#what-each-channel-encodes)
  - [Why image classification transfers](#why-image-classification-transfers)
- [Reported generalization](#reported-generalization)
- [Encoding and classifying, concretely](#encoding-and-classifying-concretely)
- [Building the tensor from a BAM](#building-the-tensor-from-a-bam)
- [The Clair lineage](#the-clair-lineage)
- [Where learned callers fail](#where-learned-callers-fail)

## The reframing

DeepVariant replaces the likelihood model of Ch. 38 with a classifier. The pipeline has three stages, and the division of labour between them is the design:

1. **Candidate generation**, deliberately high-sensitivity and low-specificity. Reads are scanned for any non-reference allele meeting trivial thresholds (DeepVariant's original criteria: usable read, base quality $\geq 10$ for every base of the allele, at least two supporting reads, allele fraction $\geq 0.12$ for short reads). The resulting candidate set has near-complete recall and a positive predictive value that in the original work averaged 57.6% across eight sequencing protocols, falling as low as 8.1% on Ion AmpliSeq exomes.
2. **Encoding**, in which the reads and reference around each candidate allele are written into a fixed-size tensor.
3. **Classification** of that tensor into $\{$hom-ref, het, hom-alt$\}$, emitting the three class probabilities directly as the VCF `GL` field.

The claim being made is not that convolution is a good inductive bias for genomics in the abstract. It is narrower and checkable: GATK's model assumes independent read errors, this assumption is known to be false, the correct joint likelihood over correlated reads has no closed form, and a network that sees every read at the locus at once can fit it. Poplin et al. (2018) verified the consequence rather than the premise, showing that DeepVariant's emitted genotype probabilities track the observed error rate closely while GATK's do not. Calibration, not raw F1, is the load-bearing result.

Biallelic decomposition makes the three-class formulation sufficient. A multi-allelic candidate is split into biallelic sub-candidates, each encoded and classified separately, and records at the same start position are merged afterwards. The cost is that genotypes like 1/2 are reconstructed from two independent classifications rather than modelled jointly.

## What each channel encodes

The 2016 version literally built a 221 x 100 RGB image: red encoded base identity, green encoded base quality, blue encoded strand, and the alpha channel distinguished reference rows from read rows. The production rewrite dropped the RGB fiction for a multi-channel tensor, which is the form used since. The six channels present in every DeepVariant model are:

| Channel | Encodes | Why it is needed |
|---|---|---|
| read base | A/C/G/T mapped to distinct intensities, gap/no-coverage to 0 | the allele evidence itself |
| base quality | $\min(Q, 40)$ rescaled | weights each observation; a cluster of low-quality mismatches is an error signature |
| mapping quality | $\min(\mathrm{MQ}, 60)$ rescaled | mismapping from paralogues is the dominant short-read false-positive source |
| strand | forward / reverse as two intensities | strand bias is the signature of PCR and sequencing chemistry artifacts, and is invisible to a per-base likelihood |
| read supports variant | per read, whether its allele at the candidate matches the alt under test | identifies *which* candidate allele this example is about; without it the tensor is ambiguous for multi-allelic sites |
| base differs from reference | per base, mismatch indicator | a derived channel, redundant given base + reference rows, that makes the mismatch pattern linearly available in the first layer |

The top five rows hold the reference sequence, encoded in the same channels with quality fixed at Q60 and strand fixed to forward. Reads are stacked below, sorted by alignment start (and, in haplotype-aware modes, by haplotype tag), truncated at the row limit, with coverage above the limit randomly subsampled.

Three further channels appear in the PacBio production model and are worth understanding because they encode information the base six cannot express:

- **Alt-aligned pileups** (two channels). The reads are realigned to each candidate *alternate* haplotype rather than the reference, and the resulting pileups appended. An indel that aligns cleanly to the alt haplotype but raggedly to the reference is visibly distinguishable from a sequencing artifact in this representation. Google reports a 24% reduction in PacBio indel errors from this change.
- **Haplotype tag.** The read's phase assignment from a prior phasing pass, reported as a 22% error reduction.

A population allele frequency channel (Chen et al., 2023) injects an external prior into the tensor, and is the mechanism DeepSomatic reuses for tumor-only calling (Ch. 43).

### Why image classification transfers

Four properties of the encoding, not of genomics, make convolutional architectures a fit.

**The dependency structure is spatial.** The thing the hand-built model cannot represent is a column of reads whose errors co-occur, or a diagonal band of mismatches tracking a misaligned indel. Both are local 2-D patterns over the (read, position) grid and are exactly what a stack of small convolutions detects.

**Row order is nearly exchangeable.** Reads are interchangeable up to their start position, so convolution's weight sharing along the row axis is close to the correct symmetry. It is not exact: pooling over rows discards the count, which is why coverage must be normalized by subsampling rather than left to the network.

**The window is translation-equivariant along the position axis.** An artifact caused by a homopolymer three bases to the left of the candidate looks the same as one three bases to the right; the convolution does not need to learn each offset separately.

**The output is a three-way classification over a fixed-size input.** This is not an analogy to image classification; it is the same problem shape, which is why an ImageNet-pretrained Inception checkpoint was a usable initialization in the original work. That shortcut has since been retired in favour of initializing new models from an existing DeepVariant WGS model, which transfers genomics-specific features instead of natural-image ones.

The original authors were explicit about the cost: "representing variant calls as images and applying general image-classification models is certainly suboptimal, as we were unable to effectively encode all of the available information in the reads and reference into the three-channel image". The channel additions since are a decade-long retreat from that compromise, one hand-specified feature at a time.

## Reported generalization

The generalization claims are specific and were measured on held-out data.

| Transfer | Result | Comparison |
|---|---|---|
| Trained on GRCh37, applied to GRCh38 | overall F1 99.45% | 99.53% for a model trained on GRCh38 |
| Trained on human, applied to mouse (Keane et al. 2011 data) | F1 98.29% | 97.84% for a model trained on the mouse data itself |
| Trained on NA12878, blind-evaluated on NA24385 (precisionFDA Truth Challenge, May 2016) | SNP F1 99.95%, indel F1 98.98%, 4,652 total errors | 9,531 errors for the next-best method |

The mouse result is the interesting one, and it is more demanding than the species difference alone suggests: the human training data was 50x 2x148 bp Illumina TruSeq on a HiSeq 2500 and the mouse test data was 27x 2x100 bp from a custom preparation on a Genome Analyzer II, so read length, depth, library protocol, instrument, genome build and species all changed simultaneously, and the human-trained model still beat the mouse-trained one. The practical consequence is the one the authors drew: resequencing projects in species with no truth set can borrow a human-trained model rather than build their own.

Technology transfer is a weaker claim and should not be conflated with the above. Retraining across eight GIAB protocols raised mean positive predictive value from 57.6% to 99.3% while losing 2.3% of candidate sensitivity on average, but the per-technology results show the ceiling clearly: the SOLiD color-space whole-genome candidates had 14.3% overall PPV and a final F1 of 86.4%, and the 2016-era PacBio candidates had 1.4% indel PPV and a final F1 of 92.7%. Overall accuracy is driven almost entirely by *candidate recall*, since the network can raise precision far more than it can recover a variant the candidate generator never proposed. Retraining buys precision; it does not buy sensitivity.

## Encoding and classifying, concretely

The encoder is pure array manipulation once per-read features have been extracted.

```python
import jax, jax.numpy as jnp
from functools import partial

# A, C, G, T, gap/no-coverage; DeepVariant's base intensities
BASE_INTENSITY = jnp.array([250, 30, 180, 100, 0], dtype=jnp.float32)
REF_ROWS, HEIGHT, WIDTH, CHANNELS = 5, 100, 221, 6

@partial(jax.jit, static_argnames=())
def encode_pileup(ref_bases, read_bases, read_quals, read_mapq,
                  read_fwd, read_support):
    """Build one (HEIGHT, WIDTH, 6) pileup tensor, values in [0, 1].

    ref_bases    : (WIDTH,)        int32, 0..3
    read_bases   : (R, WIDTH)      int32, 0..3, 4 = gap / uncovered
    read_quals   : (R, WIDTH)      float32 phred, 0 where uncovered
    read_mapq    : (R,)            float32 phred
    read_fwd     : (R,)            bool
    read_support : (R,)            bool, read's allele == candidate alt
    """
    R = read_bases.shape[0]
    covered = read_bases < 4

    base   = BASE_INTENSITY[read_bases] / 255.0
    bq     = jnp.minimum(read_quals, 40.0) / 40.0 * covered
    mq     = (jnp.minimum(read_mapq, 60.0) / 60.0)[:, None] * covered
    strand = jnp.where(read_fwd[:, None], 240.0, 70.0) / 255.0 * covered
    supp   = jnp.where(read_support[:, None], 254.0, 70.0) / 255.0 * covered
    diff   = (read_bases != ref_bases[None, :]) * covered * 1.0

    rows = jnp.stack([base, bq, mq, strand, supp, diff], axis=-1)  # (R,W,6)

    # Reference rows: Q60, forward strand, supports nothing, matches itself
    r_base = jnp.broadcast_to(BASE_INTENSITY[ref_bases] / 255.0, (REF_ROWS, WIDTH))
    r_rows = jnp.stack([r_base,
                        jnp.ones((REF_ROWS, WIDTH)),
                        jnp.ones((REF_ROWS, WIDTH)),
                        jnp.full((REF_ROWS, WIDTH), 240.0 / 255.0),
                        jnp.full((REF_ROWS, WIDTH), 70.0 / 255.0),
                        jnp.zeros((REF_ROWS, WIDTH))], axis=-1)

    body = jnp.zeros((HEIGHT - REF_ROWS, WIDTH, CHANNELS))
    n = jnp.minimum(R, HEIGHT - REF_ROWS)
    body = jax.lax.dynamic_update_slice(body, rows[:HEIGHT - REF_ROWS], (0, 0, 0))
    body = jnp.where(jnp.arange(HEIGHT - REF_ROWS)[:, None, None] < n, body, 0.0)
    return jnp.concatenate([r_rows, body], axis=0)
```

The classifier does not need to be large. Clair3's full-alignment ResNet has 2,989,210 parameters against roughly 24 million for the Inception-v3 used by DeepVariant and PEPPER, at comparable or better accuracy, which indicates the task is not capacity-bound.

```python
import flax.linen as nn
import optax

class PileupCNN(nn.Module):
    """~0.9M parameters. Asymmetric kernels: wide along position, narrow
    along reads, because the informative structure is columnar."""
    widths: tuple = (32, 64, 96)

    @nn.compact
    def __call__(self, x, train: bool = True):
        for i, w in enumerate(self.widths):
            x = nn.Conv(w, kernel_size=(3, 5), strides=(1, 2 if i else 1),
                        padding="SAME", use_bias=False)(x)
            x = nn.BatchNorm(use_running_average=not train)(x)
            x = nn.relu(x)
            x = nn.Conv(w, kernel_size=(5, 3), padding="SAME",
                        use_bias=False)(x)
            x = nn.BatchNorm(use_running_average=not train)(x)
            x = nn.relu(x)
            x = nn.max_pool(x, (2, 2), strides=(2, 2))
        x = jnp.mean(x, axis=(1, 2))                       # pool over rows+cols
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dropout(0.3, deterministic=not train)(x)
        return nn.Dense(3)(x)                               # hom-ref, het, hom-alt

def make_train_step(model, tx):
    def loss_fn(params, bn, batch, rng):
        logits, updates = model.apply(
            {"params": params, "batch_stats": bn}, batch["x"], train=True,
            mutable=["batch_stats"], rngs={"dropout": rng})
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits, batch["y"]).mean()
        return loss, (updates["batch_stats"], logits)

    @jax.jit
    def step(params, bn, opt_state, batch, rng):
        (loss, (bn, logits)), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(params, bn, batch, rng)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        acc = (jnp.argmax(logits, -1) == batch["y"]).mean()
        return params, bn, opt_state, loss, acc
    return step
```

Cross-entropy on the softmax output is what produces the calibration result: the network is trained to report a probability distribution over genotypes, and the softmax output is used unmodified as `GL`. Any post-hoc thresholding (DeepVariant emits a call when the argmax is het or hom-alt with at least Q4 confidence) discards that calibration, so the quality score, not the filter, is the thing worth trusting.

## Building the tensor from a BAM

The encoder above assumes per-read feature arrays. Producing them requires a CIGAR walk per read per candidate, which at whole-genome scale is tens of billions of operations and belongs in a compiled language.

```rust
use rust_htslib::bam::{self, record::Cigar, record::Record, Read};
use rust_htslib::errors::Result as HtsResult;

pub const REF_ROWS: usize = 5;
pub const HEIGHT: usize = 100;
pub const WIDTH: usize = 221;
pub const CHANNELS: usize = 6;

/// The candidate allele under test, in event form rather than VCF string
/// form, so that "read supports variant" is unambiguous for indels.
pub enum Candidate {
    Snv { alt: u8 },        // base code 0..3
    Ins { seq: Vec<u8> },   // inserted bases, base codes
    Del { len: u32 },
}

#[inline]
fn base_code(b: u8) -> u8 {
    // rust-htslib's Seq indexing yields the decoded ASCII base, not the
    // 4-bit nibble; everything else maps to 4 = "no usable base".
    match b { b'A' => 0, b'C' => 1, b'G' => 2, b'T' => 3, _ => 4 }
}

#[inline]
fn usable(r: &Record) -> bool {
    !r.is_duplicate() && !r.is_quality_check_failed() && !r.is_unmapped()
        && !r.is_secondary() && !r.is_supplementary() && r.mapq() >= 10
        && (!r.is_paired() || r.is_proper_pair())
}

struct Walk {
    /// (column in [0, WIDTH), base code, base quality)
    cols: Vec<(usize, u8, u8)>,
    ins:  Vec<(i64, Vec<u8>)>,   // anchored at the preceding reference position
    del:  Vec<(i64, u32)>,
}

/// Single pass over the CIGAR, projecting query bases onto reference columns.
fn walk_read(rec: &Record, win_start: i64) -> Walk {
    let seq = rec.seq();
    let quals = rec.qual();
    let mut w = Walk { cols: Vec::with_capacity(WIDTH), ins: vec![], del: vec![] };
    let mut rpos: i64 = rec.pos();      // 0-based reference
    let mut qpos: usize = 0;            // 0-based query

    for op in rec.cigar().iter() {
        match *op {
            Cigar::Match(l) | Cigar::Equal(l) | Cigar::Diff(l) => {
                for k in 0..l as usize {
                    let col = rpos + k as i64 - win_start;
                    if col >= 0 && (col as usize) < WIDTH {
                        w.cols.push((col as usize,
                                     base_code(seq[qpos + k]),
                                     quals[qpos + k]));
                    }
                }
                rpos += l as i64;
                qpos += l as usize;
            }
            Cigar::Ins(l) => {
                let bases = (0..l as usize)
                    .map(|k| base_code(seq[qpos + k]))
                    .collect::<Vec<_>>();
                w.ins.push((rpos - 1, bases));   // anchor = last matched ref base
                qpos += l as usize;
            }
            Cigar::Del(l) => {
                w.del.push((rpos - 1, l));
                rpos += l as i64;
            }
            Cigar::RefSkip(l) => { rpos += l as i64; }
            Cigar::SoftClip(l) => { qpos += l as usize; }
            Cigar::HardClip(_) | Cigar::Pad(_) => {}
        }
    }
    w
}

fn supports(w: &Walk, pos: i64, cand: &Candidate, win_start: i64) -> bool {
    match cand {
        Candidate::Snv { alt } => {
            let col = (pos - win_start) as usize;
            w.cols.iter().any(|&(c, b, _)| c == col && b == *alt)
        }
        Candidate::Ins { seq } =>
            w.ins.iter().any(|(p, s)| *p == pos && s == seq),
        Candidate::Del { len } =>
            w.del.iter().any(|&(p, l)| p == pos && l == *len),
    }
}

/// Fill one (CHANNELS, HEIGHT, WIDTH) tensor, channel-major, u8.
pub fn encode_candidate(
    reader: &mut bam::IndexedReader,
    tid: u32,
    pos: i64,
    cand: &Candidate,
    ref_codes: &[u8],          // WIDTH reference base codes
) -> HtsResult<Vec<u8>> {
    let win_start = pos - (WIDTH as i64 - 1) / 2;
    let mut t = vec![0u8; CHANNELS * HEIGHT * WIDTH];
    let at = |c: usize, r: usize, x: usize| c * HEIGHT * WIDTH + r * WIDTH + x;
    const INTENSITY: [u8; 5] = [250, 30, 180, 100, 0];

    for r in 0..REF_ROWS {
        for x in 0..WIDTH {
            t[at(0, r, x)] = INTENSITY[ref_codes[x] as usize];
            t[at(1, r, x)] = 254;          // reference is Q60
            t[at(2, r, x)] = 254;
            t[at(3, r, x)] = 240;          // forward
            t[at(4, r, x)] = 70;           // supports nothing
        }
    }

    reader.fetch((tid, win_start.max(0), win_start + WIDTH as i64))?;
    let mut row = REF_ROWS;
    let mut rec = Record::new();
    while let Some(res) = reader.read(&mut rec) {
        res?;
        if row >= HEIGHT { break; }
        if !usable(&rec) { continue; }

        let w = walk_read(&rec, win_start);
        if w.cols.is_empty() { continue; }
        let sup = supports(&w, pos, cand, win_start);
        let mq = ((rec.mapq().min(60) as u32 * 254) / 60) as u8;
        let st = if rec.is_reverse() { 70u8 } else { 240u8 };
        let sv = if sup { 254u8 } else { 70u8 };

        for &(x, b, q) in &w.cols {
            if q < 10 { continue; }        // DeepVariant's base-quality floor
            t[at(0, row, x)] = INTENSITY[b as usize];
            t[at(1, row, x)] = ((q.min(40) as u32 * 254) / 40) as u8;
            t[at(2, row, x)] = mq;
            t[at(3, row, x)] = st;
            t[at(4, row, x)] = sv;
            t[at(5, row, x)] = if b != ref_codes[x] { 254 } else { 0 };
        }
        row += 1;
    }
    Ok(t)
}
```

Two details matter for correctness. Insertions are anchored at `rpos - 1`, the last reference position consumed, matching VCF's convention of placing an insertion's anchor base before the inserted sequence; getting this off by one silently breaks the support channel for every indel. And reads are consumed in coordinate order and truncated at `HEIGHT`, which biases the retained reads toward those starting earliest in the window; DeepVariant randomly subsamples instead, which matters at high coverage.

## The Clair lineage

A second architectural line, developed by Luo and colleagues at HKU, made different choices and converged on a hybrid.

**Clairvoyante** (Luo et al., 2019) and **Clair** (Luo et al., 2020) are pileup-based: read alignments are summarized into per-position feature counts before the network sees them, so the input is $O(W \times F)$ rather than $O(W \times \text{depth} \times C)$. This is tens of times smaller, which is why pileup callers are fast, and it discards the per-read spatial structure, which is why they are less precise. Both use multi-task outputs (genotype, zygosity, indel length) rather than a three-way classification.

**Clair3** (Zheng et al., 2022) runs both representations and routes between them. The pileup input is 594 integers: 33 positions x 18 features, the features being strand-split counts of A, C, G, T, insertion starts, the single best-supported insertion start, deletion starts, the single best-supported deletion start, and deleted-base continuations. The full-alignment input is 23,496 integers: 8 channels x 33 positions x 89 reads, with coverage above 89 randomly subsampled. The pileup network is two bidirectional LSTM layers (128 and 160 units); the full-alignment network is three residual blocks with a spatial pyramid pooling layer that makes the network tolerant of varying coverage, which matters because removing the SPP layer cost roughly 10 points of indel F1 at 10x.

The routing rule is the contribution. All candidates pass through the cheap pileup network; its variant quality separates true from false calls well (on HG003 at 50x, most false calls score 0-10 and most true calls 15-30), so only the bottom 30% of variant calls and bottom 10% of reference calls are sent to full-alignment calling. Roughly 60% of pileup-failed variant calls and 30% of pileup-failed reference calls are then rescued. The result matches full-alignment-only accuracy at roughly one third the runtime.

Clair3 also addresses a problem every learned caller has: **representation unification**. The same event can be written several ways, so truth variants and read-derived candidates may disagree on representation and produce mislabelled training examples. Clair3 phases both, enumerates the Cartesian product of candidate and truth haplotypes in small windows, and aligns the truth representation to the read-supported one. This alone raised SNP recall by roughly 0.2% and indel recall by roughly 2%, and it is the kind of data-side fix that no architectural change substitutes for. Training on phased alignments (two examples per variant, phased and unphased, so the model degrades gracefully when phasing fails) added roughly 0.1% SNP F1 and 6% indel F1.

Measured against PEPPER on 20x ONT Guppy 5 HG003, Clair3 reached SNP precision 99.22% and recall 99.42% (PEPPER: 99.66% and 98.99%) and indel precision 88.56% and recall 62.33% (PEPPER: 86.06% and 63.26%), in roughly 5 hours against PEPPER's roughly 20. On noisier Guppy 4 data the gap widens: SNP precision 99.17% and recall 98.77% against PEPPER's 90.40% and 98.95%. Low-coverage and high-error regimes are where pileup/full-alignment routing pays.

```bash
# DeepVariant, Illumina WGS. model_type selects channels and weights:
# WGS | WES | PACBIO | ONT_R104 | HYBRID_PACBIO_ILLUMINA
docker run -v "$PWD":/data google/deepvariant:1.9.0 \
  /opt/deepvariant/bin/run_deepvariant \
    --model_type=WGS \
    --ref=/data/GRCh38.fa \
    --reads=/data/HG002.bam \
    --output_vcf=/data/HG002.dv.vcf.gz \
    --output_gvcf=/data/HG002.dv.g.vcf.gz \
    --num_shards=32 \
    --intermediate_results_dir=/data/dv_tmp

# Clair3, ONT R10.4.1 simplex, with phasing
run_clair3.sh \
  --bam_fn=HG002.ont.bam \
  --ref_fn=GRCh38.fa \
  --threads=32 \
  --platform=ont \
  --model_path=/opt/models/r1041_e82_400bps_sup_v500 \
  --output=clair3_hg002 \
  --sample_name=HG002 \
  --gvcf \
  --enable_phasing
```

## Where learned callers fail

**The training distribution is the easy part of the genome.** Models are trained on GIAB high-confidence regions, which were constructed by requiring concordance among methods and therefore systematically exclude the regions where methods disagree. Clair3's authors tested including variants outside high-confidence regions and found it *reduced* performance, because the labels there are unreliable. The consequence is structural: calibration holds inside the benchmark regions and is unmeasured outside them, which is precisely where a clinical user needs it.

**Candidate generation is the ceiling.** Overall F1 is driven by candidate recall; the network can convert 8% PPV into 99.7% PPV but cannot recover a variant never proposed. A caller that looks technology-agnostic is often just a technology-specific candidate generator with a retrained head.

**Coverage normalization is lossy.** Fixed-height tensors force subsampling above the limit and zero-padding below it, so absolute depth, a genuinely informative quantity, reaches the network only through whatever the padding pattern leaks. SPP (Clair3) and explicit depth channels are partial answers.

**Benchmark leakage is endemic.** HG002, HG003 and HG004 are a trio, so a model trained on HG002 has seen roughly half of HG003's variants. The hybrid-calling study in Ch. 41 had to remove HG002-shared variants from both the truth set and every tool's output before its HG003 numbers meant anything, and not every published comparison does this. The chr20-holdout convention guards against memorizing a chromosome, not against relatedness.

**Errors are not explainable.** When GATK makes a false call, the annotation that caused it can be read off the VCF. When DeepVariant makes one, the tensor can be visualized and little else. Clair3 ships a guided-backpropagation activation viewer for exactly this reason, which is an admission of the problem rather than a solution to it.

**Retraining is required, and the data to retrain on often does not exist.** The germline case is fortunate: seven GIAB samples provide millions of labelled variants. Every adjacent problem is data-starved. Somatic calling has tens of thousands of labelled variants rather than millions (Ch. 43), and the resulting reliance on synthetic training data is the main methodological fault line in that field.
