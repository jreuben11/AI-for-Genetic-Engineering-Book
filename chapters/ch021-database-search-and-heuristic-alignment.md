# Chapter 21 - Database Search and Heuristic Alignment

- [Alignment statistics](#alignment-statistics)
- [BLAST: seed and extend](#blast-seed-and-extend)
- [Seed design and the sensitivity-speed frontier](#seed-design-and-the-sensitivity-speed-frontier)
- [DIAMOND](#diamond)
- [MMseqs2](#mmseqs2)
- [Profile methods](#profile-methods)
- [Iterative search and homology drift](#iterative-search-and-homology-drift)

Exact pairwise alignment (Ch. 20) answers whether two sequences are related and how. Database search asks a different question: given one query and $10^8$ to $10^9$ subjects, which of them are related, and how confident should that answer be after correcting for the number of comparisons made? The two halves of the problem, the search heuristic and the significance model, developed together and remain coupled: a heuristic that misses a class of alignments changes the effective search space, and an E-value computed against the wrong search space is meaningless.

## Alignment statistics

For ungapped local alignment between random sequences with residue frequencies $f$ and a substitution matrix $\sigma$ whose expected score $\sum_{x,y} f_x f_y \sigma(x,y)$ is negative and which has at least one positive entry, the maximal segment score is asymptotically Gumbel-distributed (Karlin and Altschul, 1990). The number of distinct local alignments with score at least $S$ in a comparison of sequences of length $n$ and $m$ follows a Poisson distribution with mean

$$
E = K n m \, e^{-\lambda S},
$$

where $\lambda$ is the unique positive root of $\sum_{x,y} f_x f_y e^{\lambda \sigma(x,y)} = 1$ and $K$ is a constant depending on $\sigma$ and $f$. The *bit score*

$$
S' = \frac{\lambda S - \ln K}{\ln 2}
$$

removes the dependence on the matrix scale, so that $E = nm \, 2^{-S'}$ and bit scores are comparable across scoring systems. Searching a database of total length $M$ replaces $m$ with $M$, which is why the same alignment is significant against Swiss-Prot and marginal against nr.

Two practical consequences. First, $\lambda$ and $K$ have no closed form for *gapped* alignment; BLAST uses values estimated by simulation for each supported matrix and gap-penalty combination, which is why BLAST refuses arbitrary gap penalties. Second, the search space correction uses *edge effects* (an alignment cannot start near the end of either sequence), so BLAST reports effective lengths rather than raw ones, and E-values from different tools are not interchangeable even at identical scores.

## BLAST: seed and extend

BLAST (Altschul, Gish, Miller, Myers and Lipman, 1990; gapped BLAST and PSI-BLAST in Altschul et al., 1997) is built on one observation: a high-scoring local alignment almost always contains a short exact or near-exact match, so the quadratic alignment can be restricted to neighborhoods of such matches.

The protein pipeline:

1. **Word neighborhood.** For each length-$w$ word in the query (default $w = 3$ for BLASTP), enumerate all words in $\Sigma^w$ scoring at least $T$ against it under the substitution matrix. For BLOSUM62 and $T = 11$, this is a few dozen words per query position. The neighborhood is indexed in a lookup table or deterministic finite automaton.
2. **Two-hit trigger.** A single word hit is too frequent to justify extension. BLAST 2.0 extends only when two non-overlapping hits lie on the same diagonal within $A$ positions (default $A = 40$). This cut the extension count by roughly an order of magnitude at a modest sensitivity cost, and is the single change that made gapped BLAST practical.
3. **Ungapped extension with X-drop.** Extend the hit in both directions, tracking the running score, and stop when the score falls more than $X$ below the best seen. The result is a high-scoring segment pair (HSP).
4. **Gapped extension.** HSPs above a threshold are re-extended with a banded gapped DP seeded at the HSP's maximal-scoring point, again under an X-drop criterion.
5. **Traceback and statistics.** Survivors get a full traceback and a gapped E-value.

The diagonal bookkeeping and X-drop extension are the hot loop:

```rust
#[derive(Debug, Clone, Copy)]
pub struct Hsp { pub score: i32, pub q_beg: usize, pub t_beg: usize, pub len: usize }

/// Ungapped extension with X-drop around a seed hit.
/// Residues are encoded 0..25; `sub[a * 25 + b]` is their substitution score.
pub fn ungapped_xdrop(
    q: &[u8], t: &[u8],
    q_seed: usize, t_seed: usize, seed_len: usize,
    sub: &[i8; 625], x: i32,
) -> Hsp {
    let s_at = |i: usize, j: usize| sub[q[i] as usize * 25 + t[j] as usize] as i32;

    let mut core = 0i32;
    for d in 0..seed_len {
        core += s_at(q_seed + d, t_seed + d);
    }

    // Left extension.
    let (mut best_l, mut back) = (0i32, 0usize);
    let mut cur = 0i32;
    for d in 1..=q_seed.min(t_seed) {
        cur += s_at(q_seed - d, t_seed - d);
        if cur > best_l {
            best_l = cur;
            back = d;
        }
        if best_l - cur > x {
            break;
        }
    }

    // Right extension.
    let (mut best_r, mut fwd) = (0i32, 0usize);
    cur = 0;
    let room = (q.len() - (q_seed + seed_len)).min(t.len() - (t_seed + seed_len));
    for d in 0..room {
        cur += s_at(q_seed + seed_len + d, t_seed + seed_len + d);
        if cur > best_r {
            best_r = cur;
            fwd = d + 1;
        }
        if best_r - cur > x {
            break;
        }
    }

    Hsp {
        score: core + best_l + best_r,
        q_beg: q_seed - back,
        t_beg: t_seed - back,
        len: seed_len + back + fwd,
    }
}

use std::collections::HashMap;

/// Two-hit trigger: extend only where two non-overlapping hits share a
/// diagonal and lie within `a` positions. `hits` must be sorted by `t`.
pub fn two_hit_trigger(
    hits: &[(usize, usize)], seed_len: usize, a: usize,
) -> Vec<(usize, usize)> {
    let mut last: HashMap<isize, usize> = HashMap::new();
    let mut triggered = Vec::new();
    for &(qi, ti) in hits {
        let diag = qi as isize - ti as isize;
        match last.get(&diag) {
            Some(&prev) if ti >= prev + seed_len && ti - prev <= a => {
                triggered.push((qi, ti));
                last.remove(&diag); // one extension per hit pair
            }
            _ => {
                last.insert(diag, ti);
            }
        }
    }
    triggered
}
```

BLASTN uses a different regime: exact word matches of length 11 (or 28 for `-task megablast`) with no neighborhood, because the nucleotide alphabet makes neighborhoods useless. This is why BLASTN's sensitivity falls off a cliff below roughly 80% nucleotide identity, and why long-read and cross-species DNA comparison moved to minimap2-class tools (Ch. 23) rather than staying with BLAST.

## Seed design and the sensitivity-speed frontier

A contiguous seed of weight $w$ hits a homologous region only if $w$ consecutive positions all match. A *spaced* seed of the same weight distributes its required-match positions over a longer span, so that consecutive seed placements overlap in fewer required positions, decorrelating their hit probabilities. PatternHunter (Ma, Tromp and Li, 2002) introduced the weight-11 span-18 seed `111010010100110111` and showed it dominates the contiguous weight-11 seed at every divergence.

Seed sensitivity under a Bernoulli match model has an exact dynamic program over the last $L-1$ match/mismatch outcomes:

```python
import numpy as np

def seed_sensitivity(seed, n, p):
    """P(seed hits) in a homologous region of length n where each position
    matches independently with probability p. '1' = position must match."""
    L = len(seed)
    mask = int(seed, 2)
    half = 1 << (L - 1)          # histories of the last L-1 outcomes
    keep = half - 1
    prob = np.zeros(half)
    prob[0] = 1.0                # padded with mismatches; any useful seed
                                 # starts with '1', so this cannot create a hit
    h_mis = np.arange(half) << 1
    h_mat = h_mis | 1
    is_hit = {0: (h_mis & mask) == mask, 1: (h_mat & mask) == mask}
    hit = 0.0
    for _ in range(n):
        nxt = np.zeros(half)
        for bit, q in ((0, 1.0 - p), (1, p)):
            h = h_mat if bit else h_mis
            w = prob * q
            hit += w[is_hit[bit]].sum()
            live = ~is_hit[bit]
            np.add.at(nxt, h[live] & keep, w[live])
        prob = nxt
    return hit

for p in (0.70, 0.75, 0.80):
    print(p,
          round(seed_sensitivity("1" * 11, 64, p), 4),
          round(seed_sensitivity("111010010100110111", 64, p), 4))
```

Over a 64 bp homologous region the contiguous weight-11 seed reaches 0.300 at 70% identity, 0.495 at 75% and 0.714 at 80%; the PatternHunter seed reaches 0.467, 0.696 and 0.882 at the same identities and the same weight, hence at the same number of chance hits. Optimal seed selection for a given weight and target identity is NP-hard in general, and production tools use precomputed shape sets.

The generalization used by protein search tools is *multiple* spaced seeds: $k$ shapes, each less sensitive alone, whose union covers more of the alignment space at $k$ times the index cost. Sensitivity then becomes a tunable: DIAMOND v2.0.7's modes use 2 shapes of weight 10 (fast), 16 shapes of weight 8 (sensitive), 14 shapes of weight 7 (very-sensitive) and 64 shapes of weight 7 (ultra-sensitive).

A separate lever is *alphabet reduction*: grouping chemically similar residues (DIAMOND's original 11-letter alphabet) makes an exact word match in the reduced alphabet approximate an inexact match in the full one, so the neighborhood enumeration disappears.

## DIAMOND

DIAMOND (Buchfink, Xie and Huson, 2015; Buchfink, Reuter and Drost, *Nature Methods*, 2021 for v2) is built around *double indexing*: rather than looking up each query seed in a reference index, which issues one cache-missing random access per seed, both query and reference are indexed on the fly and the two seed lists are combined with a sorted hash join. Sequential streaming replaces random access, so the search is bandwidth-bound rather than latency-bound. Storing a full index of NCBI nr would need about 64 TB; DIAMOND's ultra-sensitive mode runs in under 16 GB by processing blocks.

The filter chain after seeding:

| Stage | Mechanism | Reported effect |
|---|---|---|
| Hamming-distance filter | SSE, no scoring matrix | ~10x faster than scored ungapped extension; cuts hits 1-2 orders of magnitude |
| Ungapped extension | AVX2, one query vs 32 subjects | inter-sequence layout, no $F$ dependency |
| Leftmost-seed filter | removes duplicate hits from double indexing | - |
| Adaptive ranking | targets in chunks of 400, early stop on an empty chunk | - |
| Gapped-extension filter | heuristic, ~5x faster than SWIPE | ~1 order of magnitude fewer spurious hits in the most sensitive mode |
| Banded SWIPE | 8-bit with 16-bit recompute on overflow | 80-90% register load efficiency on large databases |

Chaining of protein seeds, added in v2.0.7, sets the band for the final alignment. Repeat masking uses tantan rather than SEG, with `--comp-based-stats 3` restoring BLASTP-style SEG for comparability.

Benchmarked on about 1.71 million SCOPe-annotated nr queries against UniRef50 (about 37.5 million sequences), with AUC1 (family coverage before the first false positive) as the metric and SCOPe ASTRAL40 v2.07 as ground truth, BLASTP v2.10.0 scored AUC1 0.622. Ultra-sensitive DIAMOND matched BLASTP sensitivity at about 80x the speed; the least sensitive mode ran about 8000x faster than BLASTP at much lower sensitivity. Against MMseqs2 release 11, DIAMOND v2.0.7 was reported 12-15x faster at similar sensitivity, a figure that predates several MMseqs2 releases and should not be treated as current. The largest reported run, all of nr (about 281 million sequences) against UniRef50 on 520 nodes (20,800 cores), completed in 5.42 hours in very-sensitive mode and 17.77 hours in ultra-sensitive mode, producing about 23 billion alignments, against an estimated two months for BLASTP on the same hardware.

## MMseqs2

MMseqs2 (Steinegger and Söding, *Nature Biotechnology*, 2017) attacks the same problem with a different prefilter. Instead of spaced seeds over a reduced alphabet, it enumerates, for each query 7-mer, the set of *similar* 7-mers scoring above a threshold (about 600 to 60,000 per position depending on the sensitivity setting `-s`), and requires a target to carry **two consecutive similar-7-mer matches on the same diagonal**. The evidence behind one passing target is therefore up to $2 \times 7 = 14$ residues, against $2 \times 3$ in BLASTP and 12 letters over an 11-letter alphabet in DIAMOND v1, which is the structural reason for its sensitivity at speed. Survivors go through a vectorized ungapped diagonal scoring stage and then gapped Smith-Waterman.

Reported on 6,370 SCOP-annotated queries against 3.4 million UniProt sequences plus 27 million reversed decoys: MMseqs2-sensitive matched BLAST's sensitivity at 36x the speed, and matched SWIPE's (exact Smith-Waterman) sensitivity. On E-value calibration, DIAMOND produced 69,211 false positives at $E < 10^{-3}$ where 0.637 were expected, affecting 5% of searches against an expected 0.1%; MMseqs2 produced 54. Three-iteration profile search was more sensitive than PSI-BLAST at 433x the speed. Annotating 1.1 billion sequences against 16,479 Pfam 31.0 profiles took 8.3 hours on one 2x14-core server at `-s 5`, about 0.76 ms per query per core; on 1,100 sampled sequences HMMER3 took 10.6 s per sequence per core, about 14,000x slower, and found 514 annotations against MMseqs2's 415 (474 at `-s 7`).

MMseqs2-GPU (Kallenborn, Chacon, Hundt, Karin, Söding, Schmidt and Steinegger, 2025) ports the prefilter and the Smith-Waterman-Gotoh stage to CUDA, adapting CUDASW++4.0's kernels to operate on position-specific scoring matrices. The GPU gapless filter scores every reference sequence against the query PSSM with the profile resident in shared memory, using 16-bit packed arithmetic and warp shuffles; database batches stream through asynchronous CUDA streams and are cached in GPU memory across queries, cutting memory from about 7 bytes to 1 byte per residue. A persistent `gpuserver` process avoids the roughly 300 ms CUDA initialization per call, which matters because ColabFold issues six prefilter calls per search. Reported against 2x64-core CPU MMseqs2: the gapless kernel ran 18.4x faster on one L40S and 110x on eight, peaking at 11.3 and 67.5 TCUPS. Single-query search was 6x faster than CPU methods, 177x faster than JackHMMER. End to end, ColabFold with MMseqs2-GPU was 31.8x faster than AlphaFold2 and 1.65x faster than ColabFold with CPU MMseqs2; MSA generation alone was 176.3x faster than AlphaFold2, reducing the MSA share of total runtime from 83% to 14.7% at equivalent accuracy (0.70 $\pm$ 0.05 TM-score). This is the change that made per-query MSA generation cheap relative to structure inference, with consequences for every MSA-conditioned model in Part XV.

```bash
# DIAMOND: build once, search in a chosen sensitivity mode
diamond makedb --in uniref50.fasta.gz -d uniref50 --threads 48
diamond blastp -d uniref50 -q query.faa -o hits.tsv \
  --very-sensitive --evalue 1e-3 --max-target-seqs 100 \
  --outfmt 6 qseqid sseqid pident length evalue bitscore \
  --block-size 8 --index-chunks 1 --threads 48

# MMseqs2: CPU search, then three-iteration profile search
mmseqs createdb query.faa queryDB
mmseqs createdb uniref50.fasta targetDB
mmseqs search queryDB targetDB resultDB tmp -s 7.5 -e 1e-3 --max-seqs 300
mmseqs convertalis queryDB targetDB resultDB hits.tsv \
  --format-output "query,target,fident,alnlen,evalue,bits"
mmseqs search queryDB targetDB iterDB tmp --num-iterations 3 -s 7.5

# MMseqs2-GPU: padded target DB, persistent server, then search
mmseqs makepaddedseqdb targetDB targetDB_gpu
mmseqs createindex targetDB_gpu tmp --index-subset 2
mmseqs gpuserver targetDB_gpu &
mmseqs search queryDB targetDB_gpu resultDB tmp \
  --gpu 1 --gpu-server 1 --db-load-mode 2
```

GPU search runs at maximum sensitivity by construction, so `-s` has no speed-sensitivity meaning there.

## Profile methods

A single sequence is a poor query for remote homology because it carries no information about which positions tolerate substitution. A *profile* replaces the substitution matrix with position-specific scores derived from an alignment of known family members.

**PSSMs and PSI-BLAST.** A position-specific scoring matrix assigns $\sigma_i(x) = \log(q_i(x)/f_x)/\lambda$ at each query position $i$, with $q_i$ estimated from an alignment with sequence weighting and pseudocounts. PSI-BLAST builds the PSSM from the significant hits of a BLASTP search, re-searches, and iterates. Karlin-Altschul statistics apply to PSSM scores with a position-specific $\lambda$.

**Profile HMMs.** A profile HMM (Krogh, Brown, Mian, Sjölander and Haussler, 1994; Durbin, Eddy, Krogh and Mitchison, 1998) adds position-specific *gap* probabilities via an explicit state architecture: match, insert and delete states per consensus column, with transitions carrying their own log-odds. This is the model behind Pfam. Scoring a sequence against the model is the Forward algorithm (full likelihood) or Viterbi (best path), both $O(LM)$ for sequence length $L$ and model length $M$.

HMMER3 (Eddy, *PLoS Computational Biology*, 2011) made full Forward scoring affordable with a filter cascade:

| Stage | Computation | Default pass threshold |
|---|---|---|
| MSV | ungapped multiple-segment Viterbi, 8-bit, 16-way SIMD | $P < 0.02$ |
| Bias filter | two-state composition correction, rescore | $P < 0.02$ |
| Viterbi filter | gapped Viterbi, 16-bit, 8-way SIMD, 1/500-bit units | $P < 0.001$ |
| Forward | full Forward score | - |
| Backward + domain definition | posterior decoding | - |

The MSV stage is the key invention: it scores the best *set* of ungapped local segments rather than a single one, which preserves nearly all of the gapped model's discriminating power while fitting in 8-bit saturating arithmetic (score range about $-61$ to $21$ bits at scale 3, offset 190). Reported speeds: 100- to 1000-fold over HMMER2, with about 100-fold attributed to MSV and up to 140x measured for typical queries; roughly 2-3x slower than NCBI BLAST and about 3x faster than WU-BLAST; about 600x faster than SAM. Forward/Backward is about 16x faster than a serial implementation and about 30x slower than MSV, which sets the filter thresholds. On real searches throughput can fall about 20-fold below typical, mostly because of biased-composition sequences that survive the filters.

**HMM-HMM comparison.** HH-suite (Söding, 2005; Steinegger et al., *BMC Bioinformatics*, 2019 for HH-suite3) compares two profile HMMs rather than a sequence against a profile, which is the most sensitive practical homology detection method short of structure comparison. The alignment score is the log-odds that the two HMMs co-emit the same sequence:

$$
S_{aa}(q_i, t_j) = \log \sum_{a \in \Sigma} \frac{q_i(a)\, t_j(a)}{f_a},
$$

summed over aligned match-match columns and penalized by position-specific delete-open, delete-extend, insert-open and insert-extend terms from both models. Only five pair states are scored (MM, MI, IM, DG, GD); II and DD are dropped for speed. An optional secondary-structure term $S_{ss}$ is added when predicted or observed structure is available.

HHblits reduces the candidate set with a two-stage prefilter that discretizes each target HMM into a sequence over a 219-letter alphabet of archetypal profile columns, then runs ungapped and gapped profile-to-sequence DP; each stage removes 95-99% of targets. HH-suite3 rewrote the Viterbi kernel from cell-parallel to **sequence-parallel** SIMD, aligning one query HMM against 4 (SSE2) or 8 (AVX2) targets at once with no intra-alignment data dependency, with targets padded to the batch maximum and the database sorted by decreasing length. Measured on 1,644 queries against PDB70: HHsearch 3.2x (SSE2) and 4.2x (AVX2) faster than version 2.0.16 on average, rising to 5.0x and 7.4x for queries longer than 1,000 residues. HHblits against uniprot20 gained 1.2-1.4x (SSE2) and 1.9-2.3x (AVX2) over 2.0.16 for one to three iterations, and AVX2 HHblits was 14x, 20x and 29x faster than HMMER3 and 9x, 10x and 11x faster than PSI-BLAST at one, two and three iterations.

```bash
# HMMER: build a model from an alignment, search a proteome at gathering cutoffs
hmmbuild --amino PF00069.hmm PF00069.sto
hmmpress Pfam-A.hmm
hmmsearch --cut_ga --cpu 16 --domtblout hits.domtbl Pfam-A.hmm proteome.faa
# iterative sequence search, saving the final alignment
jackhmmer -N 5 --incE 1e-3 -A query.sto query.faa uniref90.fasta

# HH-suite: three iterations against a clustered UniRef, then PDB70
hhblits -i query.fasta -d UniRef30_2023_02/UniRef30_2023_02 \
        -oa3m query.a3m -n 3 -e 1e-3 -cpu 16
hhsearch -i query.a3m -d pdb70/pdb70 -o query.hhr -cpu 16
```

## Iterative search and homology drift

Every iterative method (PSI-BLAST, jackhmmer, HHblits, MMseqs2 `--num-iterations`) implements the same loop: search, select hits below an inclusion threshold, rebuild the profile, repeat. Sensitivity rises sharply for the first two or three iterations and the method reaches sequences no single-sequence search finds.

The failure mode is *homology drift* (sometimes profile corruption). The profile is a point estimate rebuilt from a set that includes, with probability proportional to the inclusion threshold, at least one false positive. Once a non-homolog enters, the profile acquires its positional preferences, the next iteration recruits that protein's true homologs, and the profile walks away from the original family. The resulting hits have excellent E-values against a profile that no longer represents the query. Three partial mitigations are standard, and none is complete:

- **Composition-based statistics.** Rescaling $\lambda$ per sequence to account for compositional bias removes a large class of spurious hits. It is on by default in BLASTP and DIAMOND.
- **Low-complexity masking.** Masking the *profile* as well as the query, since a profile built from a family with a shared coiled-coil will recruit every coiled-coil protein.
- **Conservative inclusion.** An inclusion threshold stricter than the reporting threshold ($-$`-incE` in HMMER), and manual inspection of the sequences entering each round.

Two further limits apply to every method above.

**The twilight zone.** Below roughly 25-30% pairwise identity over a full protein domain, sequence similarity and homology decouple: genuinely homologous pairs fall below significance and chance similarities rise above it (Rost, 1999). Profile and profile-HMM methods push the boundary down but do not remove it. Structure is conserved far beyond sequence, which is why structural alphabets changed this problem: Foldseek's 3Di alphabet turns structure comparison into sequence search over a 20-letter alphabet and detects homology well past the sequence twilight zone, at the cost of needing a structure (predicted structures suffice). The method is treated with multiple structure alignment in Ch. 22.

**Database redundancy inflates apparent sensitivity.** A benchmark measuring hits found, rather than *families* found, rewards a tool for returning 500 near-identical orthologs of one hit. This is why the DIAMOND and MMseqs2 benchmarks above use AUC1 against SCOPe family annotations rather than raw hit counts, and why `--max-target-seqs` interacts with sensitivity in ways that make naive tool comparisons unreliable: the flag truncates per-query output, so a tool configured with a small value will appear to miss remote homologs that it actually scored.
