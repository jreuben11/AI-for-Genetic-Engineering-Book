# Chapter 25 - Raw Signal and Neural Basecalling

- [The measurement](#the-measurement)
- [Basecalling as sequence transduction](#basecalling-as-sequence-transduction)
  - [Connectionist temporal classification](#connectionist-temporal-classification)
  - [Conditional random field decoding](#conditional-random-field-decoding)
- [Model tiers](#model-tiers)
  - [Effect on genotyping](#effect-on-genotyping)
  - [Where tiers fail together](#where-tiers-fail-together)
- [Modified-base calling](#modified-base-calling)
- [Open GPU decoding](#open-gpu-decoding)
- [Raw-signal mapping](#raw-signal-mapping)
  - [RawHash2](#rawhash2)
  - [Sigmoni](#sigmoni)
- [Adaptive sampling](#adaptive-sampling)

Nanopore sequencing does not read bases. It reads an electrical current, and a neural network infers bases from it. Every error mode downstream of a nanopore run (Ch. 26, Ch. 31) traces back to properties of that current and to the inductive biases of the network that transduces it. The signal is the primary datum; the base sequence is a lossy, model-dependent projection of it, and recalling the same signal with a better model changes the answer.

## The measurement

A nanopore flow cell holds an insulating membrane perforated by engineered protein pores (CsgG derivatives in R9 and R10 chemistries). A voltage across the membrane drives an ionic current of order 100-300 pA through each open pore. A motor protein (a helicase) bound to the DNA duplex ratchets one strand through the pore in discrete steps, roughly one base at a time, at the translocation rate the chemistry is named for (ONT's current DNA models carry it in their names, as in `dna_r10.4.1_e8.2_400bps_hac@v5.0.0`). The current is sampled at 4 or 5 kHz depending on chemistry, so each base occupies on average 10-12 samples.

The current is not set by the base in the pore. It is set by the whole set of bases occupying the pore's narrowest constriction, the *reader head*. R9.4.1 pores had a single reader head; R10.4.1 introduced a longer barrel with two, which both lengthens the contributing window and separates the two heads' contributions, so homopolymer length becomes partially identifiable from level rather than only from dwell. The forward problem is therefore

$$ i_t = g(s_{t}) + \varepsilon_t, \qquad s_t \in \{A,C,G,T\}^{m} $$

with $g$ the *pore model* mapping an $m$-mer to an expected current and $\varepsilon_t$ a noise term that is neither white nor stationary: it carries pore-to-pore offset and gain variation, slow drift as the pore fouls, and occasional large excursions when a strand stalls or a blockage clears. ONT's published pore models use $m = 6$ for R9 and $m = 9$ for R10 (Firtina et al., 2024), so the tables have 4096 and 262 144 entries.

Three properties make inversion hard.

**Degeneracy.** $g$ is not injective. Many $m$-mers map to currents within the noise of each other, so a single current level does not identify an $m$-mer; only a trajectory does.

**Variable dwell.** The helicase steps stochastically. Dwell time per base is approximately geometric, so the number of samples per base varies from 1 to tens. A *stay* (the signal advances with no base change) and a *skip* (two bases translocate within one sampling interval) are both common. Dwell is sequence-dependent: some $m$-mers hold the motor longer.

**Homopolymers.** Inside a run of 8 adenines, the reader-head content does not change, so the current is constant and the only information about run length is dwell time, which is a noisy geometric observation. Expected length error grows with run length. Of the 99 bp of residual error in 30 bacterial assemblies basecalled with Dorado's `sup@v5.2.0` model, 44 were homopolymer-length errors with indels up to 4 bp (Wick, 2025); homopolymers remain the dominant residual failure mode at the current state of the art.

Before anything is inferred, the signal is normalised. ONT tooling uses median and median absolute deviation,

$$ \tilde i_t = \frac{i_t - \mathrm{med}(i)}{1.4826 \cdot \mathrm{MAD}(i)}, $$

the factor 1.4826 making MAD a consistent estimator of $\sigma$ under Gaussian noise. Median statistics rather than mean and standard deviation, because a stalled-pore excursion spanning 5% of a read would otherwise shift the scale of the whole read.

## Basecalling as sequence transduction

Basecalling maps a length-$T$ real-valued sequence to a length-$L$ base sequence with $L \ll T$ and no known alignment between them. This is the same problem as acoustic speech recognition, and the same loss solved it.

### Connectionist temporal classification

CTC augments the output alphabet with a blank symbol $\varnothing$ and defines a collapse map $\mathcal{B}$ that removes blanks and merges adjacent repeats. The likelihood of a label sequence $y$ marginalises over all length-$T$ paths that collapse to it:

$$ p(y \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} p_t(\pi_t \mid x). $$

The sum is computed in $O(T|y|)$ by a forward-backward recursion over a lattice of $2|y|+1$ states. The product form is CTC's defining assumption and its defining weakness: outputs are conditionally independent given $x$. The physical process is not. Dwell at $t$ is correlated with dwell at $t+1$, and the current at $t$ already constrains the current at $t+1$ through the shared reader-head content.

**Chiron** (Teng et al., 2018, *GigaScience*) was the first basecaller to apply this end to end, with no event segmentation. Five 256-channel residual convolutional blocks (each a $1\times1$ reshaping branch summed with a $1\times1$, $1\times3$, $1\times1$ branch, batch-normalised, stride 1) feed three bidirectional LSTM layers of 200 hidden units, then a fully connected softmax over $\{A,C,G,T,\varnothing\}$, trained with CTC on a 300-sample sliding window shifted by 30 samples and reassembled by consensus. Chiron with beam width 50 reached 91.90% identity on *E. coli*, above Albacore v2's 91.22% on the same data, from training on only 4000 reads. Its cost was the lesson: 21 bases per second on one CPU core, 1652 bases per second on a K80, against Albacore's 2975 per core. A real-time basecaller has to keep up with 400 bases per second per pore across up to 6960 pores.

### Conditional random field decoding

Modern basecallers replace the independent-per-timestep softmax with a linear-chain CRF over *transitions*. A state is an $n$-mer; the network emits, at each timestep, a score for every (state, move) pair, where a move either appends one of four bases or stays. For state length $n$ there are $4^n$ states and 5 moves, giving $5 \cdot 4^n$ outputs per timestep. Dorado's fully connected head emits 1280 values per timestep, which factors as $256$ four-base states $\times\ 5$ moves; the CiMBA analysis (Simon et al., 2025) reduces this to 20 by dropping to state length 1, confirming the factorisation.

The model is a CRF, so the score of a path is additive and the normaliser is a forward recursion. Writing $\theta_t(s, j)$ for the emitted score of move $j$ from state $s$ at time $t$, and $\delta(s,j)$ for the successor state,

$$ \alpha_{t+1}(s') = \operatorname*{logsumexp}_{(s,j):\, \delta(s,j)=s'} \big[ \alpha_t(s) + \theta_t(s,j) \big], \qquad \log Z = \operatorname*{logsumexp}_{s} \alpha_T(s). $$

The successor structure is what makes this cheap. Appending base $b$ to state $s$ gives $s' = ((s \ll 2) \mid b) \bmod 4^n$, so every target state $s'$ has exactly four appending predecessors, $\{(s' \gg 2) + i \cdot 4^{n-1} : i = 0,\dots,3\}$, all of which append the same base $b = s' \ \&\ 3$, plus itself via the stay. The recursion is a gather of width 5, not a dense $4^n \times 4^n$ matrix product.

```python
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from functools import partial

def _predecessors(n):
    """For each target state, its four appending predecessors and the base
    they all append. Appending b to s gives ((s << 2) | b) mod 4**n, so the
    predecessors of s' are (s' >> 2) + i * 4**(n-1) for i in 0..3, and they
    all append b = s' & 3."""
    states = jnp.arange(4 ** n)
    pred = (states[:, None] >> 2) + jnp.arange(4)[None, :] * (4 ** (n - 1))
    base = states & 3
    return pred, base

@partial(jax.jit, static_argnums=(1,))
def log_partition(theta, n):
    """theta: [T, 4**n, 5] transition scores, move 4 being the stay.
    Returns log Z over all paths starting in state 0."""
    pred, base = _predecessors(n)
    n_states = 4 ** n
    alpha0 = jnp.full((n_states,), -jnp.inf).at[0].set(0.0)

    def step(alpha, theta_t):
        # Four appending moves into each state, plus the stay. Gather of
        # width 5, not a dense 4**n x 4**n product.
        emit = alpha[pred] + theta_t[pred, base[:, None]]
        stay = (alpha + theta_t[:, 4])[:, None]
        return logsumexp(jnp.concatenate([emit, stay], 1), axis=1), None

    alpha, _ = jax.lax.scan(step, alpha0, theta)
    return logsumexp(alpha)

@partial(jax.jit, static_argnums=(1,))
def viterbi(theta, n):
    """Maximum-scoring path. Returns (score, states, moves): states[t] is the
    state occupied before step t, and moves[t] indexes theta's move axis, so
    0..3 is the base appended and 4 is a stay."""
    pred, base = _predecessors(n)
    n_states = 4 ** n
    delta0 = jnp.full((n_states,), -jnp.inf).at[0].set(0.0)

    def step(delta, theta_t):
        emit = delta[pred] + theta_t[pred, base[:, None]]
        stay = (delta + theta_t[:, 4])[:, None]
        cand = jnp.concatenate([emit, stay], 1)          # [S, 5]
        j = jnp.argmax(cand, axis=1)
        prev = jnp.where(j < 4, pred[jnp.arange(n_states), jnp.minimum(j, 3)],
                         jnp.arange(n_states))
        return jnp.take_along_axis(cand, j[:, None], 1)[:, 0], (prev, j)

    delta, (prev, j) = jax.lax.scan(step, delta0, theta)
    end = jnp.argmax(delta)

    def back(s, pj):
        p, jj = pj
        # The carry s is the state *after* this step. The emit columns of
        # `cand` index which of the four predecessors was taken, and every
        # predecessor of s appends the same base s & 3, so the move in
        # theta's own indexing is s & 3, or 4 for a stay.
        move = jnp.where(jj[s] < 4, s & 3, 4)
        return p[s], (p[s], move)

    _, (states, moves) = jax.lax.scan(back, end, (prev, j), reverse=True)
    return delta[end], states, moves

def move_posteriors(theta, n):
    """Posterior of every (state, move) at every timestep. One backward pass
    yields all of them, because d log Z / d theta_t(s, j) is exactly the
    probability that the path takes move j from state s at time t."""
    return jax.grad(lambda th: log_partition(th, n))(theta)

def base_qscores(theta, n):
    """Phred confidence for each base emitted on the maximum-scoring path.
    Stay steps emit nothing and are dropped."""
    post = move_posteriors(theta, n)
    _, states, moves = viterbi(theta, n)
    t = jnp.arange(theta.shape[0])
    p = post[t, states, moves]
    q = -10.0 * jnp.log10(jnp.clip(1.0 - p, 1e-10, 1.0))
    emitted = moves < 4
    return moves[emitted], q[emitted]
```

The recursions above were validated against exhaustive path enumeration for $n \in \{1,2,3\}$ at $T=5$: `log_partition` reproduces the log-sum-exp over all $5^T$ paths, `viterbi` reproduces the maximum, and the returned `(states, moves)` replays to that maximum when summed as $\sum_t \theta_t(\text{states}_t, \text{moves}_t)$, all to within $10^{-9}$. The gradient identity in `move_posteriors` was checked by central differences on the same instances: the posteriors sum to exactly 1 at every timestep and lie in $[0,1]$.

This identity is how Bonito and Dorado obtain the per-base qualities written into the FASTQ: one backward pass over the already-computed score tensor yields every per-timestep marginal. The cost is architectural: the entire $T \times 5 \cdot 4^n$ score tensor must be materialised before the gradient can be taken, which is why basecalling memory scales with chunk length and why Dorado and Bonito split reads into overlapping chunks and stitch the results. The overlap is pure waste: Bonito's defaults of a 4000-sample chunk with 500-sample overlap cause 25% of bases to be basecalled twice (Simon et al., 2025).

## Model tiers

Dorado ships three sizes of the same hybrid architecture: three 1-D convolutions (the last with stride 5, so the LSTM stack runs at one fifth the sample rate), five LSTM layers of alternating direction, and the CRF head.

| Tier | Parameters | GMACs/inference | Measured accuracy | Measured speed |
|---|---|---|---|---|
| `fast` | 0.47 M | 0.59 | not measured in the cited benchmark | 2.3 h per human genome, 4x MI250X |
| `hac` | 6.2 M (v5.0.0), 8.79 M (v5.2.0) | 5.15 | median read identity Q16.3 → Q17.0 (97.65% → 97.99%) from v5.0.0 to v5.2.0 | $1.91\times10^{8}$ → $1.53\times10^{8}$ samples/s, H100 |
| `sup` | 78.7 M | 21.6 | assembly mean accuracy Q60.4 (v5.0.0) → Q61.6 (v5.2.0) | $2.01\times10^{7}$ → $2.69\times10^{7}$ samples/s, H100 |

Parameter counts and GMACs from Simon et al. (2025) and Wick (2025); read and assembly accuracy and H100 throughput from Wick's 30-genome bacterial benchmark (not tightly controlled, in the author's own caveat); per-genome wall times from the Slorado/AMD benchmark on HG002 PromethION data.

Assembly-level consensus accuracy separates the tiers far more sharply than read identity does. On the same 30 bacterial genomes, median errors per assembly were 37.5 for `hac@v5.0.0`, 13 for `hac@v5.2.0` (mean Q50.6 → Q54.5), and 3 for `sup` at both versions (mean Q60.4 → Q61.6). A 0.34 percentage-point gain in read identity became a 65% reduction in assembly errors, because consensus averages independent read errors but cannot average *systematic* ones. Errors a basecaller makes at the same locus on every read survive to the consensus; errors it makes randomly do not.

### Effect on genotyping

The practitioner's question is whether tier choice changes variant calls. Hall et al. (*eLife*, 2024) benchmarked six callers against *Mycobacterium tuberculosis* and 13 other bacterial truth sets at up to 100x. The reported medians: Clair3 on `sup` simplex reads reached SNP F1 99.99% and indel F1 99.53%; DeepVariant on `sup` simplex reached indel F1 99.61%. `sup` gave the highest F1 for every caller tested, with `hac` close behind, while `fast`-model reads were described as roughly an order of magnitude worse in F1 error than either, falling below short-read Illumina F1 and reaching parity with it only for SNPs in the best case. With `hac` or `sup`, the deep-learning callers matched or exceeded Illumina for both SNPs and indels. Per-tier F1 values for the remaining callers appear only in that paper's figures and are not quoted here.

The structural conclusion: `fast` is for triage (adaptive sampling decisions, species ID, rough coverage), `hac` is adequate for SNP calling, and indel calling at clinical thresholds requires `sup`. Tier selection is not reversible after the fact unless the raw signal is retained, which is the single strongest argument for archiving POD5 rather than FASTQ (Ch. 28).

### Where tiers fail together

Neither tier fixes systematic error. Both inherit the training distribution: species-specific basecallers improve accuracy on plants, and models trained predominantly on human and bacterial DNA degrade on unusual base composition, heavily modified genomes, and non-standard chemistries. Both degrade on short fragments, where the chunking and stitching logic has less context. Both are blind to a modification they were not trained on: an unmodelled 6mA shifts the current and is absorbed as a substitution or indel in the canonical call.

## Modified-base calling

The same current that encodes the base encodes covalent modifications to it, because a methyl group changes the steric and electrostatic environment of the constriction. Nanopore detects 5-methylcytosine (5mC), 5-hydroxymethylcytosine (5hmC), N6-methyladenine (6mA) and N4-methylcytosine (4mC) in DNA, plus m5C, m6A, inosine and pseudouridine in direct RNA, without bisulfite conversion and without losing read length.

Dorado's modified-base models (Remora-derived) are separate small networks that run on the signal window anchored to each candidate base by the canonical basecall's move table. Dorado names them by the modification and the context they call: `5mCG` and `5mCG_5hmCG` call only CpG sites; `5mC` and `5mC_5hmC` call every cytosine; `6mA` calls adenines; `4mC_5mC` calls both cytosine modifications. The per-base output is written into the aligned record as SAM `MM`/`ML` tags: `MM` carries the modification code (`C+m` for 5mC, `C+h` for 5hmC, `A+a` for 6mA, `C+21839` for 4mC by ChEBI id) together with the counts of skipped candidate bases between called ones, and `ML` carries the probability quantised to an 8-bit integer in $[0,255]$. Dorado's `--modified-bases-threshold` filters which probabilities are written without changing the probabilities themselves, so a threshold of 0.45 omits values below roughly 115.

Failure modes are specific and consequential.

**Context restriction is a prior, not a filter.** A CpG-only model cannot report non-CpG methylation, which is abundant in plants (CHG, CHH) and in mammalian neurons. Running a CpG model on a plant genome does not produce low non-CpG signal; it produces no non-CpG signal.

**5mC/5hmC confusion.** The two differ by one hydroxyl and produce a smaller current perturbation between each other than either does from unmodified C. Joint models separate them less confidently than they separate modified from unmodified, and the 5hmC channel is the less reliable of the two.

**Ground truth is circular.** Modified-base models are trained and validated against bisulfite or enzymatic conversion data, which has its own biases (incomplete conversion, degradation, and in the case of standard bisulfite, no ability to distinguish 5mC from 5hmC at all). Reported concordance is concordance with a flawed reference, not with truth.

**Per-read calls are noisy; per-site calls are not.** A single read's methylation call at one CpG carries a posterior that is often near 0.5. Allele-specific or single-molecule analyses that treat per-read calls as hard labels overstate their resolution. Aggregating to per-site frequency across coverage recovers accuracy at the cost of the single-molecule information that was the reason to use nanopore.

## Open GPU decoding

Dorado's decoder historically depended on closed NVIDIA components, which locked basecalling to one vendor and made the decoding step unauditable. Two open projects address this. **Openfish** implements CRF-CTC decoding for GPUs as a standalone library, released publicly for both CUDA and HIP targets. **Slorado**, from UNSW Sydney with AMD Research, is a simplified Dorado built on the S/BLOW5 signal format and openfish, and runs on AMD Instinct and Radeon GPUs through ROCm.

Measured on HG002 PromethION data, Slorado's total basecalling wall time was 2.3 h (`fast`), 5.4 h (`hac`) and 15.4 h (`sup` v5) using 4x MI250X per node on Setonix, and 0.8 h, 2.3 h and 3.7 h on an 8-way MI300X system. Against the roughly 48 h a human genome run spends producing about 1 TB of raw signal, `sup` basecalling on the MI300X configuration finishes well inside the sequencing window, which is the condition for live basecalling.

The qualification: Slorado incorporates components under the Oxford Nanopore Technologies Public License v1.0, research use only. The decoder is open; the trained models are not freely licensed. Openfish's repository metadata describes it as "GPU CRF-CTC decoding for nanopore basecalling"; the specific decoding variants it implements (Viterbi, forward-backward, beam width) are not stated on the pages consulted here and are not asserted.

## Raw-signal mapping

If the question is *where does this read come from*, basecalling is wasted work: it reconstructs the full sequence in order to answer a membership query. Raw-signal mappers answer the query in signal space.

The common structure is to project the reference into signal space using the pore model, quantise both sides so that noisy-but-equal values collide, and index the result.

```rust
/// Two-resolution ("adaptive") quantisation. Normalised event values cluster
/// near zero, so a uniform quantiser wastes most of its buckets on the tails
/// and collides in the dense middle. A `fine_frac` share of the bucket budget
/// is spent on `[lo, hi]`; the rest is split between the two tails.
pub struct Quantizer {
    levels: u32,
    lo: f32,
    hi: f32,
    fine_frac: f32,
}

impl Quantizer {
    pub fn new(levels: u32, lo: f32, hi: f32, fine_frac: f32) -> Self {
        assert!(hi > lo && (0.0..=1.0).contains(&fine_frac) && levels >= 4);
        Self { levels, lo, hi, fine_frac }
    }

    /// Bits needed to hold one quantised value.
    #[inline]
    pub fn bits(&self) -> u32 {
        u32::BITS - (self.levels - 1).leading_zeros()
    }

    #[inline]
    pub fn quantize(&self, s: f32) -> u32 {
        let n = self.levels as f32;
        let coarse = (1.0 - self.fine_frac) * 0.5;
        let q = if s < self.lo {
            coarse * ((s - self.lo) / (self.hi - self.lo) + 1.0).clamp(0.0, 1.0)
        } else if s > self.hi {
            coarse + self.fine_frac
                + coarse * ((s - self.hi) / (self.hi - self.lo)).clamp(0.0, 1.0)
        } else {
            coarse + self.fine_frac * (s - self.lo) / (self.hi - self.lo)
        };
        ((q * n) as u32).min(self.levels - 1)
    }
}

/// Packs `span` consecutive quantised events into one seed, then mixes it.
/// The number of bits per event comes from the quantiser, so the packing can
/// never silently truncate a quantised value. Matching raw signal to a
/// reference requires the *same* quantisation of the reference's expected
/// event values, which come from the pore model.
pub fn seeds(events: &[f32], q: &Quantizer, span: usize) -> Vec<u64> {
    let bits = q.bits();
    assert!(span * bits as usize <= 64, "seed does not fit in 64 bits");
    if events.len() < span {
        return Vec::new();
    }
    let width = span * bits as usize;
    let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    let mut acc = 0u64;
    let mut out = Vec::with_capacity(events.len() - span + 1);
    for (i, &e) in events.iter().enumerate() {
        acc = ((acc << bits) | q.quantize(e) as u64) & mask;
        if i + 1 >= span {
            out.push(mix64(acc));
        }
    }
    out
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}
```

Events come from segmenting the normalised signal at points where the DC level steps, which is where the motor ratcheted. A rolling Welch $t$ statistic between the window before and the window after each sample, peak-picked above a threshold with a refractory period, is the standard detector:

```rust
/// Segments the signal into events by peak-picking a rolling Welch t
/// statistic between the window before and the window after each position.
pub fn detect_events(sig: &[f32], window: usize, threshold: f32) -> Vec<f32> {
    assert!(window >= 2);
    if sig.len() < 2 * window {
        return Vec::new();
    }
    let n = sig.len();
    let mut s1 = vec![0f64; n + 1];
    let mut s2 = vec![0f64; n + 1];
    for i in 0..n {
        s1[i + 1] = s1[i] + sig[i] as f64;
        s2[i + 1] = s2[i] + (sig[i] as f64) * (sig[i] as f64);
    }
    let moments = |a: usize, b: usize| -> (f64, f64) {
        let m = (b - a) as f64;
        let mean = (s1[b] - s1[a]) / m;
        let var = ((s2[b] - s2[a]) / m - mean * mean).max(1e-12);
        (mean, var)
    };

    let mut tstat = vec![0f32; n];
    for i in window..(n - window) {
        let (m0, v0) = moments(i - window, i);
        let (m1, v1) = moments(i, i + window);
        let se = ((v0 + v1) / window as f64).sqrt();
        tstat[i] = ((m1 - m0).abs() / se) as f32;
    }

    let mut bounds = vec![0usize];
    let mut i = window;
    while i < n - window {
        if tstat[i] >= threshold && tstat[i] >= tstat[i - 1] && tstat[i] > tstat[i + 1] {
            bounds.push(i);
            i += window;
        } else {
            i += 1;
        }
    }
    bounds.push(n);

    bounds
        .windows(2)
        .filter(|w| w[1] > w[0])
        .map(|w| ((s1[w[1]] - s1[w[0]]) / (w[1] - w[0]) as f64) as f32)
        .collect()
}
```

On a synthetic 2000-sample squiggle built from ten pore levels at 10 samples per level with $\sigma = 2.5$ pA noise, this detector returns 226 events where 200 bases were simulated, a 13% over-segmentation. Over-segmentation is the dominant failure of threshold-based event detection and it propagates: RawHash2's authors report that their segmentation produced about 35% more events on R10.4.1 than on R10.4, which was enough to break mapping accuracy on R10.4.1 entirely.

### RawHash2

**RawHash2** (Firtina et al., *Bioinformatics*, 2024) indexes hashes of consecutive quantised reference events and queries them with hashes from the read, then chains seed hits with minimap2's gap penalty $\gamma_c(l) = 0.01 \cdot w \cdot |l| + 0.5 \log_2 |l|$ rather than Sigmap's penalty-free score, filters seeds that occur too often in the reference, and decides whether a read is mapped from a weighted sum of several features rather than from any single threshold. Its adaptive quantisation splits the normalised range into a fine interval and two coarse tails, in the manner of the `Quantizer` above.

Against RawHash it gives 10.57% better F1 on average (up to 20.25%) and 4.0x better throughput (up to 9.9x); against UNCALLED and Sigmap, 26.5x and 19.2x average throughput. A minimizer-sketched variant adds a further 2.5x throughput for a small accuracy cost.

| Dataset | RawHash2 | RawHash2-Minimizer | RawHash | UNCALLED | Sigmap |
|---|---|---|---|---|---|
| SARS-CoV-2 (F1) | 0.9867 | 0.9691 | 0.9252 | 0.9725 | 0.7112 |
| *E. coli* (F1) | 0.9748 | 0.9631 | 0.9280 | 0.9731 | 0.9670 |
| Yeast (F1) | 0.9602 | 0.9472 | 0.9060 | 0.9407 | 0.9469 |
| Green algae (F1) | 0.9351 | 0.9191 | 0.8114 | 0.8277 | 0.9350 |
| Human (F1) | 0.7599 | 0.6699 | 0.5574 | 0.3197 | 0.3269 |
| Contamination (precision) | 0.9595 | 0.9424 | 0.8702 | 0.9378 | 0.7856 |

(Firtina et al., 2024, Table 1; R9.4.1 FAST5, 32 threads on AMD EPYC 7742.)

The human row is the honest summary of the field. At 0.76 F1, raw-signal mapping to a 3 Gb repetitive reference is a filter, not a mapper. The authors attribute the gap to the difficulty of distinguishing the correct chain among many chains of similar score in repetitive regions, a direct consequence of quantisation: quantising to make true matches collide also makes false matches collide, and in a repeat-rich genome the false matches win. Reducing quantisation coarseness recovers accuracy and destroys throughput.

### Sigmoni

**Sigmoni** (Shivakumar et al., *Bioinformatics*, 2024) takes the opposite approach to the index. Rather than hashing fixed-span seeds, it bins each event's mean current into one of $n$ buckets (default alphabet size 6) spanning the pore model's expected pA range, homopolymer-compresses both read and reference so that stay errors do not break exact matches, and queries an $r$-index built with SPUMONI over the run-length-encoded BWT. Matching statistics come as *pseudo-matching lengths*, computed in one pass over the binned query; peaks in the PML profile (positions where $P[i] \ge P[i-1]$) mark new matches, and each read is assigned to the reference document maximising the sum of peak PMLs weighted by a sampled document array, with a complexity factor down-weighting low-complexity matches. References are split into 100 kbp *shreds*, each with its own label, so matches localise.

The payoff is index size on large reference collections. On the HPRC pangenome (286.5 Gbp) Sigmoni's index was 12.6 GB against RawHash2's 3563 GB on the same input, a consequence of run-length compression over a highly redundant collection. On human host depletion from Zymo reads, Sigmoni reached F1 0.929 (recall 0.979, precision 0.882) with a 14.7 GB index and nothing unclassified, against RawHash2's F1 0.912 with 24.0% unclassified and a 41.1 GB index; it was 90x-360x faster than RawHash2 over the first ten chunks. On the Zymo binary yeast-versus-bacteria task it had precision 1.0, recall 0.928, weighted F1 0.963, with a 177.6 MB index.

Where it fails is the same place: human chromosome-level classification (NA12878 reads against CHM13 chromosomes) scored 0.689, against Sigmap's 0.374 and RawHash2's 0.628. Discriminating among near-identical sequences in signal space is hard regardless of index. Both tools are classifiers at pangenome scale and mappers only on small, non-repetitive references.

| Tool | Index | Query primitive | Assumes | Scales to pangenome |
|---|---|---|---|---|
| UNCALLED | FM-index over probabilistic $k$-mer expansion | branching FM search | R9 pore model | no |
| Sigmap | $k$-d tree over event vectors | nearest-neighbour + chaining | event-level normalisation | no |
| RawHash2 | hash table of quantised event spans | exact hash match + chaining | quantisation makes true matches collide | index grows with collection |
| Sigmoni | $r$-index over binned, HP-compressed signal | pseudo-matching lengths | discretised alphabet suffices | yes, via run-length compression |

## Adaptive sampling

Nanopore is the only major platform where the computation can change the experiment while it runs. The Read Until API streams signal chunks (once per second by default on PromethION, roughly 4000 samples or about 420 bases per chunk) and accepts an `unblock` command that reverses the voltage across a channel, ejecting the strand so the pore can take another. Enriching a target panel means ejecting everything that is not in it; depleting a host means ejecting everything that is.

The constraint is a hard real-time one. If basecalling, alignment and the decision together exceed the chunk interval, the analysis falls behind and the decision arrives after the molecule has already been sequenced, which costs pore time without gaining anything. **readfish** (Payne et al., 2021; Munro et al., *Genome Research*, 2025) is the reference implementation. Scaling it from GridION to PromethION required replacing single-threaded `mappy` with `mappy-rs`, a multithreaded Rust wrapper in which threads share one minimap2 index: single-threaded `mappy` lagged "upwards of 14 sec within 2 min of sequencing" on PromethION, while `mappy-rs` alignment times never exceeded 1.3 s. Because the aligner is a separate component, the reference can be swapped mid-run.

Measured enrichment, three human cancer cell lines on one flow cell: 12x, 15x and 12x on a 1330-pore GridION cell (target median coverage 12, off-target median 1); 9x, 7x and 7x on a 6960-pore PromethION cell (target median 31, off-target median 4). Rejected-read yield was 67.29 Gb on PromethION and 15.80 Gb on GridION, which is the cost of the strategy made explicit: that sequencing happened and was discarded.

Why enrichment saturates well below the ratio of genome to panel size:

- **Minimum sequenced length.** A decision cannot be made before roughly 420 bases have passed through the pore, and in practice several chunks are needed for a confident alignment. Every rejected read still consumes that much pore time plus the unblock and recapture latency, so enrichment is bounded by (target fraction + rejection overhead)$^{-1}$, not by target fraction alone.
- **Pore cost.** Repeated voltage reversal shortens pore lifetime. A run that ejects 95% of molecules loses sequencing capacity over its lifetime relative to an unselected run, which is why reported fold-enrichment falls as flow cell size (and therefore the number of ejections per unit time) rises, visible in the GridION-versus-PromethION numbers above.
- **Short targets.** A target shorter than the minimum decision length cannot be enriched at all, and a target whose flanks are repetitive cannot be identified from its first chunk.

Raw-signal mappers were built for this budget: a decision from quantised events skips the basecaller entirely. RawHash2 reduces the average sequenced length before a decision to 2130.59 bases on human, against RawHash's 4773.58 and UNCALLED's 6060.23; Sigmoni classifies from a single chunk 7x faster than Sigmap and UNCALLED and 3x faster than RawHash2 on Zymo. Against that, readfish with `fast`-model basecalling and `mappy-rs` reaches higher accuracy on large references, and `fast` basecalling has become cheap enough on current GPUs that the signal-space route is now most compelling on resource-constrained devices and on very large reference collections, where Sigmoni's index-size advantage is decisive.
