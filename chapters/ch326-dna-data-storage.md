# Chapter 326 - DNA Data Storage

- [The channel](#the-channel)
- [Codec architecture](#codec-architecture)
- [Random access](#random-access)
- [Consensus reconstruction](#consensus-reconstruction)
- [Scaling economics](#scaling-economics)
- [Where DNA storage actually stands](#where-dna-storage-actually-stands)

## The channel

DNA storage is a communication channel with an unusual error profile, and every design decision follows from characterizing it correctly.

| Channel property | Value / behaviour | Design consequence |
|---|---|---|
| Symbol alphabet | 4 (A, C, G, T) | 2 bits/nt information-theoretic ceiling |
| Strand length | 100–300 nt (chemical synthesis, Ch. 315) | data is fragmented into short unordered pieces |
| Ordering | none; the pool is a multiset | every strand needs an index |
| Dropout | some strands absent from any sequenced sample | erasure channel, not just a substitution channel |
| Copy-number skew | 1–2 orders of magnitude across strands | coverage per strand is highly non-uniform |
| Substitution errors | synthesis + sequencing, ~$10^{-3}$–$10^{-2}$/nt | per-strand error correction |
| Indels | homopolymer-dependent, nanopore-dominant | alignment-based consensus, not positional codes alone |
| Constraints | GC fraction, homopolymer runs, no strong structure | constrained coding, not just error correction |
| Random access | by PCR with primer pairs | reserve orthogonal primer sites; primers cannot collide with payload |

The combination "unordered multiset of short noisy strands with dropouts and skew" is what distinguishes this from any conventional storage channel, and it is why DNA storage codecs are not off-the-shelf error-correcting codes.

## Codec architecture

The standard architecture has four layers:

1. **Outer code across strands.** Protects against strand dropout and against strands that cannot be recovered. Reed–Solomon across strands, or a fountain code.
2. **Indexing.** Each strand carries its position, so the pool can be reassembled.
3. **Inner code within a strand.** Protects against substitutions and indels within a recovered strand. Reed–Solomon over a small field, or a convolutional/LDPC code.
4. **Constrained mapping.** Maps binary to nucleotides subject to GC and homopolymer constraints, which costs information rate.

**DNA Fountain** (Erlich and Zielinski, *Science* 2017) is the architecture that demonstrated the rate achievable with this structure. It stored a 2,146,816-byte compressed archive (containing a 1.4 MB graphical operating system and a \$50 gift card) in 72,000 oligos generated from 67,088 input segments, a redundancy of about 7%. Each oligo was 200 nt including Illumina adapter sites, with a 152 nt payload. Coding density was **1.57 bits/nt**, about 14% below the ~1.83 bits/nt Shannon capacity the authors compute for practical architectures and 60% above previous studies at comparable scale; biochemical constraints alone cap coding potential at 1.98 bits/nt. Physical density was **215 Pb/g**, over two orders of magnitude above previous reports and approaching the 680 Pbyte/g predicted earlier. Nine serial PCR amplifications were performed, estimated to be capable of yielding 2.28 quadrillion copies in principle, and the file was still fully recovered from the deep copy, with a down-sample to 5 million reads succeeding in 10 of 10 trials. The per-droplet structure was 38 bytes: a 4-byte seed, a 32-byte payload, and a 2-byte Reed–Solomon code used to reject erroneous oligos.

The design insight in DNA Fountain is the combination of a Luby-transform fountain code with *screening*: because a fountain code generates an unbounded stream of droplets from the input segments, droplets that violate the GC or homopolymer constraint can simply be discarded and regenerated, rather than the constraint being enforced by a rate-costing mapping. The constraint becomes a rejection filter on an infinite supply instead of a restriction on the code.

A working implementation of the core:

```python
import numpy as np
import hashlib
from reedsolo import RSCodec

BASES = "ACGT"

def bits_to_dna(bits):
    """2 bits per nucleotide, no constraint handling (screening does that)."""
    assert len(bits) % 2 == 0
    return "".join(BASES[bits[i] * 2 + bits[i + 1]] for i in range(0, len(bits), 2))

def dna_to_bits(seq):
    out = []
    for b in seq:
        v = BASES.index(b)
        out.extend([v >> 1, v & 1])
    return np.array(out, dtype=np.uint8)

def screen(seq, gc_lo=0.45, gc_hi=0.55, max_run=3):
    gc = (seq.count("G") + seq.count("C")) / len(seq)
    if not (gc_lo <= gc <= gc_hi):
        return False
    run, prev = 1, ""
    for b in seq:
        run = run + 1 if b == prev else 1
        if run > max_run:
            return False
        prev = b
    return True

def soliton_degree(k, rng, c=0.025, delta=0.001):
    """Robust soliton distribution degree sample."""
    rho = np.zeros(k + 1)
    rho[1] = 1.0 / k
    for d in range(2, k + 1):
        rho[d] = 1.0 / (d * (d - 1))
    R = c * np.log(k / delta) * np.sqrt(k)
    tau = np.zeros(k + 1)
    pivot = max(1, int(round(k / R)))
    for d in range(1, pivot):
        tau[d] = R / (d * k)
    tau[pivot] = R * np.log(R / delta) / k
    mu = rho + tau
    mu /= mu.sum()
    return int(rng.choice(np.arange(k + 1), p=mu))

def encode_fountain(segments, seg_bytes=32, redundancy=1.07, rs_bytes=2,
                    oligo_payload_nt=152, seed0=0):
    """Generate screened droplets covering `segments` with given redundancy."""
    k = len(segments)
    rsc = RSCodec(rs_bytes)
    n_target = int(np.ceil(k * redundancy))
    droplets, seed = [], seed0
    while len(droplets) < n_target:
        rng = np.random.default_rng(seed)
        d = soliton_degree(k, rng)
        idx = rng.choice(k, size=max(1, d), replace=False)
        payload = np.zeros(seg_bytes, dtype=np.uint8)
        for i in idx:
            payload ^= segments[i]
        packet = seed.to_bytes(4, "big") + bytes(payload)
        coded = bytes(rsc.encode(packet))
        bits = np.unpackbits(np.frombuffer(coded, dtype=np.uint8))
        seq = bits_to_dna(bits)
        if len(seq) <= oligo_payload_nt and screen(seq):
            droplets.append((seed, seq))
        seed += 1
    return droplets

def decode_fountain(droplets, k, seg_bytes=32, rs_bytes=2):
    """Belief-propagation decode: peel degree-1 droplets iteratively."""
    rsc = RSCodec(rs_bytes)
    parsed = []
    for seq in droplets:
        bits = dna_to_bits(seq)
        raw = np.packbits(bits).tobytes()
        try:
            packet = bytes(rsc.decode(raw)[0])
        except Exception:
            continue                                   # reject corrupt oligo
        seed = int.from_bytes(packet[:4], "big")
        payload = np.frombuffer(packet[4:4 + seg_bytes], dtype=np.uint8).copy()
        rng = np.random.default_rng(seed)
        d = soliton_degree(k, rng)
        idx = set(rng.choice(k, size=max(1, d), replace=False).tolist())
        parsed.append([idx, payload])

    solved = {}
    progress = True
    while progress and len(solved) < k:
        progress = False
        for entry in parsed:
            idx, payload = entry
            known = idx & solved.keys()
            for i in known:
                payload ^= solved[i]
            idx -= known
            if known:
                progress = True
            if len(idx) == 1:
                i = next(iter(idx))
                if i not in solved:
                    solved[i] = payload.copy()
                    idx.clear()
                    progress = True
    return solved if len(solved) == k else None
```

The `rsc.decode` failure path is the mechanism that makes the inner code a *detector* rather than a corrector in this architecture: a 2-byte Reed–Solomon code over a 36-byte packet can correct one byte error, but its more valuable role is rejecting oligos that are wrong, because a wrongly decoded droplet poisons every segment it touches during peeling. Rejecting is cheap when the fountain supplies redundant droplets; correcting is what matters only when coverage is low.

## Random access

Storing a petabyte and reading one file requires not sequencing the whole pool. The standard mechanism: partition the archive into files, give each file a pair of orthogonal primer sites, and retrieve by PCR. Published demonstrations have scaled this to hundreds of megabytes with random access to individual files.

Design problems this creates:

- **Primer orthogonality at scale.** Thousands of primer pairs must be mutually orthogonal and must not bind anywhere in the payload. The payload is pseudorandom, so a 20 nt primer has an expected number of near-matches that grows with archive size; primers and payload therefore cannot be designed independently, and the codec must exclude primer-like sequences from payloads.
- **Amplification bias.** PCR distorts the copy-number distribution, worsening skew exactly where coverage is already lowest.
- **Nested access.** Hierarchical primer schemes (outer primer selects a partition, inner primer selects a file) reduce primer count but multiply the bias.

```python
def check_primer_against_pool(primer, oligo_seqs, max_match=12):
    """Reject a primer that has a long exact match anywhere in the payload pool."""
    rc = primer.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    probes = {primer[i:i + max_match] for i in range(len(primer) - max_match + 1)}
    probes |= {rc[i:i + max_match] for i in range(len(rc) - max_match + 1)}
    for s in oligo_seqs:
        for p in probes:
            if p in s:
                return False, p
    return True, None
```

## Consensus reconstruction

Reads of one strand carry substitutions and, with nanopore, indels. Recovering the strand is a *trace reconstruction* problem: recover a string from independent noisy copies passed through a substitution–insertion–deletion channel.

```python
import numpy as np
from collections import Counter

def consensus_from_reads(reads, length=None):
    """Multiple-alignment-free consensus via iterative centre-star refinement."""
    import difflib
    if not reads:
        return None
    length = length or int(np.median([len(r) for r in reads]))
    # seed: the read closest in length to the median, as the centre
    centre = min(reads, key=lambda r: abs(len(r) - length))
    for _ in range(3):
        columns = [Counter() for _ in range(len(centre))]
        for r in reads:
            sm = difflib.SequenceMatcher(None, centre, r, autojunk=False)
            for a, b, n in sm.get_matching_blocks():
                for t in range(n):
                    columns[a + t][r[b + t]] += 1
            # charge unmatched centre positions as deletions
            matched = {a + t for a, b, n in sm.get_matching_blocks()
                       for t in range(n)}
            for pos in range(len(centre)):
                if pos not in matched:
                    columns[pos]["-"] += 1
        new = "".join(c.most_common(1)[0][0] for c in columns if c)
        new = new.replace("-", "")
        if new == centre:
            break
        centre = new
    return centre

def coverage_required(p_error_per_base, strand_len, target_strand_error=1e-4):
    """Reads per strand needed so consensus error is below target."""
    from math import ceil, log
    n = 1
    while True:
        # majority vote over n reads fails if > n/2 reads wrong at a position
        from scipy.stats import binom
        p_pos_wrong = binom.sf(n // 2, n, p_error_per_base)
        if 1 - (1 - p_pos_wrong) ** strand_len < target_strand_error:
            return n
        n += 2
        if n > 1001:
            return None
```

`coverage_required` sets the read budget, and the read budget sets the read cost, which is the dominant operational cost of DNA storage once the archive is written. The skew in copy number means the required coverage must be met for the *least represented* strand, so the sequencing depth is set by the tail of the distribution, not its mean — which is why fountain-code redundancy, which tolerates losing the tail entirely, is more valuable than raising depth.

## Scaling economics

The cost model, per byte stored:

$$C = \underbrace{C_{\text{syn}}/\rho}_{\text{write}} + \underbrace{C_{\text{seq}} \cdot n_{\text{cov}}/\rho}_{\text{read, per read event}} + \underbrace{C_{\text{store}} \cdot T}_{\text{custody}}$$

with $\rho$ the realized bits per nucleotide (≈1.57 for DNA Fountain-class codecs) and $n_{\text{cov}}$ the required coverage.

The terms behave very differently. Custody is near-free and is DNA's decisive advantage: dried DNA at low temperature is stable for centuries to millennia, with no migration, no refresh cycle and no format obsolescence, against the few-year replacement cycle of magnetic and solid-state media. Read cost is falling with sequencing cost and is already acceptable for archival access patterns. Write cost is the whole problem: at any current per-base price for the synthesis of $10^{6}$-plus distinct sequences, the cost per megabyte written is many orders of magnitude above tape.

This is why Ch. 316 is a dependency rather than a digression. The projected economics of DNA storage assume a synthesis cost per base reachable only by enzymatic methods, and specifically by methods whose error profile the codec can absorb. The two interact: terminator-free kinetically controlled enzymatic synthesis produces run-length uncertainty rather than defined sequence, which a conventional codec cannot use and a run-length-insensitive codec can — so the codec design and the synthesis chemistry have to be co-designed. A codec that encodes information in *transitions* rather than in bases, so that a homopolymer of unknown length carries one symbol, converts the enzymatic platform's main weakness into a non-issue at a cost of roughly $\log_2 3 = 1.585$ bits per transition rather than 2 bits per base.

```python
def transition_encode(bits):
    """Encode in base transitions: each symbol is a change to one of the
    three other bases, so homopolymer run length carries no information."""
    out, prev = [], "A"
    others = {b: [x for x in BASES if x != b] for b in BASES}
    i = 0
    trits = []
    # convert bits to base-3 digits
    v = int("".join(map(str, bits)), 2) if len(bits) else 0
    while v:
        trits.append(v % 3)
        v //= 3
    for t in reversed(trits or [0]):
        nxt = others[prev][t]
        out.append(nxt)
        prev = nxt
    return "".join(out)
```

## Where DNA storage actually stands

What is demonstrated: megabyte-scale archives written and recovered with full fidelity, coding densities within ~15% of the practical Shannon limit, physical densities of hundreds of petabits per gram, random access to individual files within hundred-megabyte archives, and recovery after many rounds of amplification. What is not: a write cost within several orders of magnitude of competing archival media, automated end-to-end write–store–read without manual handling, and a standardized format that would let one organization's archive be read by another's reader. The last of these is a coordination problem rather than a technical one, and it is becoming binding as the field accumulates mutually incompatible codecs.
