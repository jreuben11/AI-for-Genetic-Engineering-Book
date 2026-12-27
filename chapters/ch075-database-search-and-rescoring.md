# Chapter 75 - Database Search and Rescoring

- [The candidate set and how large it is](#the-candidate-set-and-how-large-it-is)
- [Scoring functions](#scoring-functions)
- [Fragment-ion indexing](#fragment-ion-indexing)
- [Target-decoy false discovery rate](#target-decoy-false-discovery-rate)
  - [Decoy construction](#decoy-construction)
  - [Competition and separate search](#competition-and-separate-search)
  - [Where target-decoy breaks](#where-target-decoy-breaks)
  - [Protein-level FDR, inference and razor peptides](#protein-level-fdr-inference-and-razor-peptides)
- [Percolator: semi-supervised rescoring and why the cross-validation is mandatory](#percolator-semi-supervised-rescoring-and-why-the-cross-validation-is-mandatory)
- [Deep-learning rescoring](#deep-learning-rescoring)
- [End-to-end trained DDA identification](#end-to-end-trained-dda-identification)

Given an observed MS2 spectrum and a protein sequence database, the search problem is to find the peptide whose theoretical fragment spectrum best explains the observed peaks, and then to decide whether "best" is good enough to report. The first half is a similarity computation over a candidate set defined by precursor mass; the second is a statistical problem that is harder than it looks and that fails in specific, documented ways. Both halves are the subject of this chapter; the measurement that produced the spectrum is Ch. 74.

## The candidate set and how large it is

Candidates come from an in-silico digest of the database under the configured protease rules (Ch. 74), filtered to those whose neutral monoisotopic mass falls within the precursor tolerance. The size of that set is the dominant cost term, and it grows multiplicatively with each relaxation:

- **Database**: a human reference proteome with reversed decoys gives a tryptic index with one missed cleavage of about 1.6 GB in MSFragger's fragment-indexed representation; adding methionine oxidation and N-terminal acetylation raises it to about 2.9 GB, HLA-length non-enzymatic peptides to about 22.6 GB, semi-tryptic peptides to about 55.8 GB, and variably phosphorylated peptides to about 86.5 GB (Kong et al., *Nat. Methods* 2017, 14, 513-520). Metaproteomic and proteogenomic databases are larger again.
- **Enzyme constraint**: relaxing from fully tryptic to semi-tryptic to non-enzymatic grows the peptide space by orders of magnitude. For a human database, fragment-ion indexing reduced the number of candidates that reach full scoring by roughly 400- to 800-fold relative to a precursor-indexed search (McGann et al., 2024, bioRxiv 2024.10.11.617953).
- **Precursor tolerance**: a ±20 ppm window admits a handful of candidates; a ±500 Da **open search** admits every peptide in the database of appropriate length, which is the point — it allows an unanticipated modification or substitution to be detected as a precursor mass offset rather than specified in advance (Chick et al., *Nat. Biotechnol.* 2015, 33, 743-749).

Two different kinds of error follow from this. A larger candidate set makes it more likely that some wrong peptide scores highly by chance, which the statistics below must absorb. And if the correct peptide is absent from the database — a variant, an unanticipated modification, a contaminant species — the search will still return its best wrong answer, and nothing in the target-decoy machinery detects that case.

## Scoring functions

The scoring function compares an observed peak list to a theoretical fragment ladder. Three families are in current use.

**Cross-correlation (XCorr)**, from SEQUEST and reimplemented in Comet and Tide, bins both spectra on a fixed grid, takes the dot product, and subtracts the mean dot product over a range of m/z offsets, so that the score measures how much better the in-register match is than the typical out-of-register match. The background subtraction makes XCorr robust to spectra with many peaks, and the binning makes it fast, but the raw value depends on peptide length and spectrum quality, so it is not comparable across spectra without calibration.

**Hyperscore**, from X!Tandem and reused by MSFragger, is the summed intensity of matched peaks weighted by the factorial of the number of matched ions in each series. The factorial term is what gives it discrimination: matching eight consecutive y ions is far more than twice as surprising as matching four.

**Probabilistic scores** state an explicit null. Andromeda, the engine inside MaxQuant, computes the binomial probability of matching at least the observed number of the q most intense peaks per 100 Th by chance (Cox et al., *J. Proteome Res.* 2011, 10, 1794-1805). MS-GF+ computes a generating-function score, the exact probability under a null model over all peptides of the given mass. Comet converts XCorr to an **E-value** by fitting the survival function of the score distribution for that spectrum, which calibrates across spectra and is better for target-decoy discrimination than XCorr itself (Eng et al., *J. Proteome Res.* 2015).

```python
import numpy as np
from math import lgamma
from pyteomics import mass

PROTON, H2O = 1.00727646688, mass.calculate_mass(formula="H2O")
AA = mass.std_aa_mass

def by_ladder(seq, max_charge=1):
    res = np.array([AA[a] for a in seq])
    pre, suf = np.cumsum(res)[:-1], np.cumsum(res[::-1])[:-1]
    b = np.concatenate([(pre + z * PROTON) / z for z in range(1, max_charge + 1)])
    y = np.concatenate([(suf + H2O + z * PROTON) / z for z in range(1, max_charge + 1)])
    return b, y

def hyperscore(obs_mz, obs_int, theo_b, theo_y, tol_da=0.02):
    """X!Tandem-style hyperscore, as reused by MSFragger: summed matched
    intensity weighted by the factorial of the number of matched ions in each
    series. Factorials are taken in log space; a 30-residue peptide overflows
    double precision otherwise."""
    def match(theo):
        hits, total = 0, 0.0
        for t in theo:
            j = np.searchsorted(obs_mz, t)
            cand = [k for k in (j - 1, j) if 0 <= k < len(obs_mz)]
            if cand:
                k = min(cand, key=lambda k: abs(obs_mz[k] - t))
                if abs(obs_mz[k] - t) <= tol_da:
                    hits, total = hits + 1, total + obs_int[k]
        return hits, total
    nb, ib = match(theo_b)
    ny, iy = match(theo_y)
    if nb + ny == 0:
        return 0.0
    return lgamma(nb + 1) + lgamma(ny + 1) + np.log(ib + iy)

rng = np.random.default_rng(1)
b, y = by_ladder("SAMPLER")
obs_mz = np.sort(np.concatenate([b, y, rng.uniform(100, 800, 60)]))   # ladder plus noise
obs_int = np.where(np.isin(obs_mz, np.concatenate([b, y])),
                   rng.lognormal(9, 0.5, obs_mz.size),
                   rng.lognormal(6, 0.8, obs_mz.size))

for cand in ["SAMPLER", "SAMPELR", "SMAPLER", "TIDEAQKR"]:
    cb, cy = by_ladder(cand)
    print(f"{cand:<10} hyperscore {hyperscore(obs_mz, obs_int, cb, cy):7.3f}  "
          f"neutral mass {sum(AA[a] for a in cand) + H2O:9.4f}")
```

The output states the central difficulty plainly: the three isobaric permutations of SAMPLER separate by under four hyperscore units, because a local residue swap changes only the fragments that span the swap. The mass-mismatched candidate is far away, so precursor mass does most of the filtering work and the fragment score discriminates only within an isobaric set. Every failure mode discussed below is a consequence of that asymmetry.

## Fragment-ion indexing

A naive search iterates over candidates and, for each, generates a theoretical spectrum and scores it: cost is (number of candidates) × (ions per candidate). Fragment-ion indexing, introduced by MSFragger (Kong et al., *Nat. Methods* 2017, 14, 513-520), inverts the loop. The index is built once, offline: peptides are digested, deduplicated, and sorted by precursor mass so that peptide IDs are mass-ordered; every theoretical fragment of every peptide is then binned by m/z, and each bin holds the list of (peptide ID, ion identity) pairs falling in it, sorted by peptide ID. An entry is 8 bytes.

At query time, the precursor mass window becomes a contiguous range of peptide IDs, found by two binary searches. For each observed peak, the search looks up its bin and the two neighbours, binary-searches within the bin to the start of the ID range, and walks forward incrementing a per-candidate match counter until the range ends. Cost is now (number of observed peaks) × (entries per bin within the range), and the overwhelming majority of candidates are never touched at all. Candidates with fewer than a configured number of matched fragments — two by default in Comet-FI — are dropped before the expensive scoring function runs.

The measured effect is large and scales with the size of the candidate set. For a narrow-window search of one LC-MS/MS run, MSFragger took 0.4 min against 1.7 min for Comet, 1.7 min for X!Tandem and 9.3 min for SEQUEST; for a ±500 Da open search of the same data, 5.4 min against 815.4, 976.0 and 673.0 min respectively, over 150-fold (Kong et al., *Nat. Methods* 2017, 14, 513-520). Comet's own fragment-indexed implementation, Comet-FI, closed most of that gap: it performed open searching about 50 times faster than classic Comet and ran 18-fold faster on non-enzymatic searches, leaving MSFragger 3.8-fold ahead on open search (an average of 21 min per file against 80 min) rather than 151-fold (McGann et al., 2024, bioRxiv 2024.10.11.617953). Sage implements the same idea in Rust with a comparable profile (Lazear, *J. Proteome Res.* 2023, 22, 3652-3659).

```rust
// Fragment-ion index: an inverted index from binned fragment m/z to the peptides
// that produce that fragment. Query cost scales with the number of observed peaks,
// not with the number of candidate peptides.
use std::collections::HashMap;

const PROTON: f64 = 1.007_276_466_88;
const H2O: f64 = 18.010_564_684;

fn residue_mass(a: u8) -> f64 {
    match a {
        b'G' => 57.021_464, b'A' => 71.037_114, b'S' => 87.032_028, b'P' => 97.052_764,
        b'V' => 99.068_414, b'T' => 101.047_679, b'C' => 103.009_185, b'L' | b'I' => 113.084_064,
        b'N' => 114.042_927, b'D' => 115.026_943, b'Q' => 128.058_578, b'K' => 128.094_963,
        b'E' => 129.042_593, b'M' => 131.040_485, b'H' => 137.058_912, b'F' => 147.068_414,
        b'R' => 156.101_111, b'Y' => 163.063_329, b'W' => 186.079_313, _ => f64::NAN,
    }
}

#[derive(Clone, Copy)]
struct Entry { peptide: u32, ion: u16 }

pub struct FragmentIndex {
    bin_width: f64,
    /// bins[k] holds every theoretical fragment whose m/z falls in bin k,
    /// sorted by peptide id, which is itself sorted by precursor mass.
    bins: HashMap<i64, Vec<Entry>>,
    precursor_mass: Vec<f64>,
    sequences: Vec<String>,
}

impl FragmentIndex {
    pub fn build(mut peptides: Vec<String>, bin_width: f64, max_frag_charge: u8) -> Self {
        peptides.sort_by(|a, b| neutral_mass(a).partial_cmp(&neutral_mass(b)).unwrap());
        let mut bins: HashMap<i64, Vec<Entry>> = HashMap::new();
        let mut precursor_mass = Vec::with_capacity(peptides.len());
        for (pid, seq) in peptides.iter().enumerate() {
            let res: Vec<f64> = seq.bytes().map(residue_mass).collect();
            precursor_mass.push(res.iter().sum::<f64>() + H2O);
            let n = res.len();
            let (mut prefix, mut suffix) = (0.0, 0.0);
            for i in 0..n - 1 {
                prefix += res[i];
                suffix += res[n - 1 - i];
                for (base, tag) in [(prefix, 0u16), (suffix + H2O, 1u16)] {
                    for z in 1..=max_frag_charge {
                        let mz = (base + z as f64 * PROTON) / z as f64;
                        let key = (mz / bin_width).round() as i64;
                        bins.entry(key).or_default().push(Entry {
                            peptide: pid as u32,
                            ion: tag | ((i as u16) << 2) | ((z as u16) << 10),
                        });
                    }
                }
            }
        }
        for v in bins.values_mut() {
            v.sort_by_key(|e| e.peptide);
        }
        FragmentIndex { bin_width, bins, precursor_mass, sequences: peptides }
    }

    /// Candidates within the precursor window, as the half-open id range
    /// [lo, hi); ids are mass-ordered, so this is two binary searches.
    fn precursor_range(&self, target: f64, tol_da: f64) -> (u32, u32) {
        let lo = self.precursor_mass.partition_point(|&m| m < target - tol_da);
        let hi = self.precursor_mass.partition_point(|&m| m <= target + tol_da);
        (lo as u32, hi as u32)
    }

    /// Matched b and y fragments per candidate. One pass over the observed peaks;
    /// peptides outside the precursor window are never touched.
    pub fn count_matches(&self, peaks: &[f64], precursor_neutral: f64, tol_da: f64)
        -> Vec<(u32, [u32; 2])>
    {
        let (lo, hi) = self.precursor_range(precursor_neutral, tol_da);
        let mut counts: HashMap<u32, [u32; 2]> = HashMap::new();
        for &mz in peaks {
            let key = (mz / self.bin_width).round() as i64;
            for k in [key - 1, key, key + 1] {
                if let Some(entries) = self.bins.get(&k) {
                    let start = entries.partition_point(|e| e.peptide < lo);
                    for e in &entries[start..] {
                        if e.peptide >= hi { break; }
                        counts.entry(e.peptide).or_insert([0, 0])[(e.ion & 3) as usize] += 1;
                    }
                }
            }
        }
        let mut v: Vec<(u32, [u32; 2])> = counts.into_iter().collect();
        v.sort_by_key(|&(_, c)| std::cmp::Reverse(c[0] + c[1]));
        v
    }

    pub fn sequence(&self, pid: u32) -> &str { &self.sequences[pid as usize] }
}

fn neutral_mass(seq: &str) -> f64 {
    seq.bytes().map(residue_mass).sum::<f64>() + H2O
}

fn main() {
    let peptides: Vec<String> = ["SAMPLER", "SAMPELR", "TIDEAQK", "FYTDSLASVLR", "VLAAGIVGLNLGGK"]
        .iter().map(|s| s.to_string()).collect();
    let index = FragmentIndex::build(peptides, 0.02, 1);

    // synthetic spectrum: the singly charged b/y ladder of SAMPLER
    let target = "SAMPLER";
    let res: Vec<f64> = target.bytes().map(residue_mass).collect();
    let mut peaks = Vec::new();
    let (mut pre, mut suf) = (0.0, 0.0);
    for i in 0..res.len() - 1 {
        pre += res[i];
        suf += res[res.len() - 1 - i];
        peaks.push(pre + PROTON);
        peaks.push(suf + H2O + PROTON);
    }

    for (pid, c) in index.count_matches(&peaks, neutral_mass(target), 0.02).iter().take(3) {
        println!("{:<16} matched b: {}  y: {}", index.sequence(*pid), c[0], c[1]);
    }
}
```

Indexing changes the statistics as well as the speed, and not always benignly. Skipping candidates below the matched-fragment threshold removes exactly the low-scoring matches from which Comet's E-value regression is fitted, which distorts the fitted survival function. Requiring two or more matched fragments and then ranking by E-value alone severely reduced the number of HLA peptide-spectrum matches passing a 1% FDR filter; when the same results were post-processed with Percolator or mokapot instead, the difference between requiring zero, one or two matched ions was negligible (McGann et al., 2024, bioRxiv 2024.10.11.617953). A per-spectrum calibrated score and an index that truncates the score distribution are not compatible, and the practical resolution has been to stop relying on the engine's own E-value.

The index also enables modification-tolerant search directly. In **open search** the precursor tolerance is widened to hundreds of daltons and the fragment index is queried on the fragments alone; a candidate whose b/y ions match but whose precursor is offset by Δm is reported with that offset, to be interpreted afterwards. Localisation-aware variants place the offset on the residue best supported by the shifted fragment ions, since fragments on one side of a modified residue are unshifted and those on the other side carry the full Δm (Yu et al., *Nat. Commun.* 2020, 11, 4065). Open search raised PSMs by 33.6% over a narrow search (609,897 against 456,548) in the original MSFragger report, and identified 12,622 peptides seen only in modified form (Kong et al., *Nat. Methods* 2017, 14, 513-520). It also breaks FDR estimation, for reasons given below. Mass-offset and detailed-offset searches, top-down and crosslinking variants are in Ch. 79.

## Target-decoy false discovery rate

A search returns a best-scoring peptide for every spectrum, including spectra generated by peptides absent from the database and spectra that are noise. The score threshold that separates correct from incorrect matches cannot be set from the score alone, because its null distribution depends on the spectrum, the candidate-set size and the search configuration. The target-decoy approach estimates that null empirically by searching a database of sequences known to be wrong.

### Decoy construction

Decoys are generated by transforming the target sequences while preserving the properties the search depends on: amino acid composition, length distribution, and the digestion-defining residues. The common strategies are **reversal** (reverse the sequence, keeping the C-terminal K or R fixed), **pseudo-reversal** (reverse only internal residues, keeping both termini, as Sage does), **shuffling** (random permutation under the same constraints), and **targeted mutation** (replace residues at specified positions, as DIA-NN did up to version 1.8.1). Decoys can be made at the protein level, digested like targets, or at the peptide level after digestion; protein-level construction lets miscleaved peptides inherit isobaric relationships to targets that peptide-level construction avoids.

Two conditions make a decoy set adequate, and they pull in opposite directions (Reznikov et al., 2026, bioRxiv 10.64898/2026.03.27.714819):

- **Null exchangeability**. For a spectrum whose correct peptide is not in the target database, a target win and a decoy win must be equally likely. This requires the decoys to look like targets at the population level, allowing for the effective target-to-decoy ratio after duplicates, overlaps and mass filtering.
- **Target protection**. For a spectrum generated by a peptide that is in the database, no decoy may outscore it. This requires decoys not to imitate any specific target too closely.

Neither property belongs to the generator alone; both depend on the search engine, the data and the target database, which is why decoy adequacy cannot be certified in advance. Diagnostics for it are of three kinds, and none suffices alone. A sequence-only classifier trained to tell targets from decoys measures construction fingerprints: in that audit the control (two halves of the human proteome) scored AUC 0.50, reverse decoys 0.67, shuffle 0.64, ESM2-generated decoys 0.56-0.69 depending on masking rate, and DIA-NN's fixed-substitution decoys 0.91 — the fixed rule leaks a signature even though the sequences are never scored directly. Predicted-spectrum neighbourhood diagnostics measure local competition: for reverse and shuffle decoys the closest decoy to a target was its own paired decoy for about 5-10% of peptides, producing a reciprocal target-decoy asymmetry inconsistent with null exchangeability. End-to-end entrapment benchmarks measure whether any of it matters, and there reverse decoys remained a strong baseline, with PLM-generated decoys giving no significant end-to-end gain.

### Competition and separate search

Under **target-decoy competition** (TDC) the target and decoy databases are searched together, one winner is taken per spectrum, and a decoy win stands in one-for-one for an incorrect target win. The estimator at a score threshold is

```
FDR = (#decoys above threshold + 1) / (#targets above threshold)
```

The +1 is a finite-sample correction that keeps the estimate conservative at the top of the list, where the decoy count is small and its relative variance large (Käll et al., *J. Proteome Res.* 2008, 7, 29-34). Under a **separate search**, targets and decoys are searched independently and both best hits retained; there is no competition, so the decoy count estimates the number of incorrect targets only after scaling by π<sub>0</sub>, the proportion of spectra with no correct target match. π<sub>0</sub> must itself be estimated, and a wrong π<sub>0</sub> propagates linearly into every q-value.

The **q-value** of a PSM is the smallest FDR at which it is accepted, computed by taking the running FDR down the ranked list and making it monotone from the tail upward. Reporting a q-value rather than a score makes thresholds comparable across runs; it does not make them correct if the decoy model is wrong.

```python
import numpy as np

def tdc_qvalues(scores, is_decoy, plus_one=True):
    """Target-decoy competition: one winning PSM per spectrum has already been
    chosen, so a decoy win stands in for a target false positive one-for-one.
    The +1 keeps the estimator conservative at the top of the list, where the
    decoy count is small (Kall et al., J. Proteome Res. 2008)."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    d = np.cumsum(np.asarray(is_decoy, dtype=int)[order])
    t = np.cumsum(1 - np.asarray(is_decoy, dtype=int)[order])
    fdr = (d + (1 if plus_one else 0)) / np.maximum(t, 1)
    q = np.minimum.accumulate(fdr[::-1])[::-1]          # monotone from the tail up
    out = np.empty_like(q)
    out[order] = q
    return out

def separate_search_qvalues(scores, is_decoy, pi0=None):
    """Decoys searched in a separate database do not compete, so the decoy count
    estimates false targets only after scaling by pi0, the fraction of spectra
    with no correct target match."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    dec = np.asarray(is_decoy, dtype=int)[order]
    d, t = np.cumsum(dec), np.cumsum(1 - dec)
    if pi0 is None:
        lam = np.quantile(scores, 0.5)                  # Storey-style plateau estimate
        above = np.asarray(scores) > lam
        pi0 = min(1.0, (above & np.asarray(is_decoy, dtype=bool)).sum()
                  / max(1, (above & ~np.asarray(is_decoy, dtype=bool)).sum()))
    fdr = pi0 * d / np.maximum(t, 1)
    q = np.minimum.accumulate(fdr[::-1])[::-1]
    out = np.empty_like(q, dtype=float)
    out[order] = q
    return out, pi0

rng = np.random.default_rng(3)
n_correct, n_null = 4000, 16000
scores = np.concatenate([rng.normal(26, 3.0, n_correct), rng.gumbel(14, 2.0, n_null)])
truth = np.concatenate([np.ones(n_correct, bool), np.zeros(n_null, bool)])
is_decoy = np.zeros(len(scores), bool)
is_decoy[n_correct:] = rng.random(n_null) < 0.5          # null spectra won 50/50

q = tdc_qvalues(scores, is_decoy)
qs, pi0 = separate_search_qvalues(scores, is_decoy)
for thr in (0.001, 0.01, 0.05):
    acc = (~is_decoy) & (q <= thr)
    acc_s = (~is_decoy) & (qs <= thr)
    fmt = lambda a: (f"{a.sum():6d} accepted, FDP "
                     f"{1 - truth[a].sum() / a.sum():.4f}" if a.sum() else f"{0:6d} accepted")
    print(f"q<={thr:<6} TDC: {fmt(acc)} | separate (pi0={pi0:.2f}): {fmt(acc_s)}")
```

With the null spectra genuinely exchangeable, competition is calibrated and the separate-search estimator with a mis-estimated π<sub>0</sub> is not. The failure direction is the dangerous one: the separate search accepts more PSMs at a nominally stricter threshold.

### Where target-decoy breaks

**Open and modification-tolerant search.** The decoy model assumes an incorrect target match is statistically like a decoy match. Under an open search this is false, because a wide precursor window admits the *correct* peptide carrying an unmodelled modification: its fragment ions still match, so it is a target win, not a decoy win, and it is not an error in any useful sense — but there is no corresponding decoy event. In the original MSFragger analysis, spectra from carbamylated and oxidised peptides matched targets about 6-fold and over 9-fold as often as decoys (Kong et al., *Nat. Methods* 2017, 14, 513-520). The practical response is group-wise FDR, estimating the error rate separately within each precursor mass-offset bin, since within a bin the target and decoy populations are comparable again.

**Short peptides.** In predicted-spectrum space, the distance from a target to its nearest decoy falls sharply with peptide length, with the strongest crowding at lengths 7-9 (Reznikov et al., 2026, bioRxiv 10.64898/2026.03.27.714819). Short peptides occupy a small combinatorial space, so as databases grow close target-decoy neighbours become unavoidable for any generator; among the nearest reverse-decoy collisions, the recurring motifs are I↔L equivalence and local XY↔YX swaps. This makes target protection fail exactly where immunopeptidomics operates.

**Entrapment** is the only direct check. A database is augmented with sequences from an organism absent from the sample, and the proportion of accepted PSMs assigned to entrapment sequences bounds the false discovery proportion. The entrapment proteome must be chosen with care: in a sequence-only separability audit, human peptides against *Archaea* reached AUC 0.83 while closer species were much harder, so an entrapment database matched only on size can be either trivially separable or unrealistically hard (Reznikov et al., 2026, bioRxiv 10.64898/2026.03.27.714819).

### Protein-level FDR, inference and razor peptides

Peptide-level FDR does not transfer to proteins. A protein supported by one PSM at 1% peptide FDR is not a protein identified at 1% protein FDR, because the number of proteins is smaller than the number of peptides and single-peptide evidence concentrates in the error tail. Worse, proteins must first be *inferred*: a tryptic peptide can map to many entries, and with isoforms and TrEMBL entries included up to 63% of peptides in a SwissProt+Isoforms+TrEMBL database are shared between protein groups, 75% in one set of MaxQuant results (The et al., *Mol. Cell. Proteomics* 2022).

The standard remedies and their costs:

- **Subset grouping** merges a protein whose identified peptides are a subset of another's into that protein's group. This is MaxQuant's rule and makes the reported unit a protein group, not a protein.
- **Razor peptides** assign each shared peptide to the group with the most unique identified peptides, breaking ties at random. The assignment is a guess, and when it is wrong the decoy model never catches it, which makes razor-based protein FDR anti-conservative. In simulations over 10 to 500 experiments the bias grew with the number of experiments combined, and above 300 experiments razor-based methods returned no protein groups at a 1% entrapment FDR (The et al., *Mol. Cell. Proteomics* 2022).
- **Picked target-decoy** pairs each target protein with its own reversed or shuffled decoy and keeps only the higher-scoring member of the pair, which restores the assumption that false target proteins and decoy proteins share a score distribution (Savitski et al., *Mol. Cell. Proteomics* 2015). **Picked protein group FDR** extends this to groups: groups are sorted by score and any lower-scoring group containing the counterpart of a leading protein from a higher-scoring group is removed. On a ProteomicsDB reanalysis against SwissProt+Isoforms+TrEMBL this reported 18,000 protein groups against 10,500 for the picked-protein method, a 71% increase, while remaining calibrated against entrapment databases with 50% shared peptides where razor-based methods were anti-conservative (The et al., *Mol. Cell. Proteomics* 2022).

Downstream quantification inherits all of this: a protein group is the unit that gets a number, and a razor assignment that moved a peptide between groups moves its intensity with it (Ch. 78).

## Percolator: semi-supervised rescoring and why the cross-validation is mandatory

A single score discards information the search already has: precursor mass error, fragment coverage, the gap to the runner-up peptide, charge state, peptide length, missed cleavages, enzymatic termini, retention time deviation. Percolator combines them into one discriminant by training a linear SVM to separate confident targets from decoys, and iterating: the current discriminant selects a positive training set at a chosen training FDR, the SVM is retrained on that set against all decoys, and the process repeats until the selected set stops growing (Käll et al., *Nat. Methods* 2007, 4, 923-925). mokapot reimplements the approach in Python with pluggable classifiers (Fondrie and Noble, *J. Proteome Res.* 2021, 20, 1966-1971).

The semi-supervision is what makes it work and what makes it dangerous. The positive training labels are chosen by the very score being learned, so a classifier trained and evaluated on the same PSMs can fit the noise that put those PSMs above threshold — the features that happened to be favourable for this particular set of spectra. The learned discriminant then separates targets from decoys partly for reasons unrelated to match quality, the decoy-based FDR no longer bounds the error of the selected set, and the result is more accepted PSMs at a true error rate above nominal. Percolator avoids this by partitioning the **spectra** into folds, learning weights on the other folds, and scoring each fold only with weights its own PSMs did not influence; hyperparameters are selected within each fold's training partition (Granholm et al., *BMC Bioinformatics* 2012, 13, S3). Partitioning PSMs rather than spectra leaks, because the target and decoy PSMs of one spectrum are not independent.

```python
import numpy as np

def hinge_svm(X, y, w_pos, w_neg, c=1.0, epochs=300, lr=0.1):
    """Linear SVM by full-batch subgradient descent on class-weighted hinge loss.
    Percolator's solver differs; what matters here is that the classifier is
    linear in the features and weights the classes unequally, because decoys
    outnumber the selected positives."""
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    sw = np.where(y > 0, w_pos, w_neg)
    for _ in range(epochs):
        active = y * (X @ w + b) < 1
        w -= lr * (w - c * (X[active] * (sw[active] * y[active])[:, None]).sum(0) / n)
        b -= lr * (-c * (sw[active] * y[active]).sum() / n)
    return w, b

def qvalues(scores, is_decoy):
    order = np.argsort(-scores, kind="stable")
    d = np.cumsum(is_decoy[order].astype(int))
    t = np.cumsum(1 - is_decoy[order].astype(int))
    q = np.minimum.accumulate(((d + 1) / np.maximum(t, 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = q
    return out

def percolator(X, is_decoy, spectrum_id, train_fdr=0.01, n_folds=3, iterations=10, seed=0):
    """Semi-supervised rescoring with cross-validation over spectra. n_folds=1
    trains and scores on the same PSMs, which is the leak."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    rng = np.random.default_rng(seed)
    spectra = np.unique(spectrum_id)
    fold_of = dict(zip(spectra, rng.integers(0, n_folds, spectra.size)))
    fold = np.array([fold_of[s] for s in spectrum_id])

    final = np.zeros(len(X))
    for f in range(n_folds):
        test = fold == f
        train = test if n_folds == 1 else ~test
        w, b = np.zeros(X.shape[1]), 0.0
        w[0] = 1.0                                  # fall back to the input score
        Xtr, dtr = X[train], is_decoy[train]
        q = qvalues(X[:, 0][train], dtr)            # seed with the search-engine score
        for _ in range(iterations):
            pos = (~dtr) & (q <= train_fdr)
            if pos.sum() < 10:
                break
            mask = pos | dtr
            y = np.where(pos[mask], 1, -1)
            w, b = hinge_svm(Xtr[mask], y, w_pos=1.0,
                             w_neg=pos.sum() / max(dtr.sum(), 1))
            s = Xtr @ w + b
            if (~dtr & (qvalues(s, dtr) <= train_fdr)).sum() < pos.sum():
                break                               # stop when the set stops growing
            q = qvalues(s, dtr)
        final[test] = X[test] @ w + b
    return final

rng = np.random.default_rng(11)
n_spec = 1500
correct = rng.random(n_spec) < 0.45
# search score, fragment coverage, delta to runner-up, |mass error| ppm, peptide
# length, missed cleavages, then 300 pure-noise columns. Real feature sets are
# this wide and most columns carry little signal.
def draw(k, good):
    return np.column_stack([
        rng.normal(22 if good else 14, 3.0, k),
        rng.beta(6, 2, k) if good else rng.beta(2, 5, k),
        rng.gamma(3, 1.2, k) if good else rng.gamma(1, 0.8, k),
        np.abs(rng.normal(0, 1.5 if good else 4.0, k)),
        rng.integers(7, 30, k).astype(float),
        rng.integers(0, 3, k).astype(float),
        *[rng.normal(0, 1, k) for _ in range(300)]])
X = np.vstack([draw(correct.sum(), True), draw((~correct).sum(), False)])
truth = np.concatenate([np.ones(correct.sum(), bool), np.zeros((~correct).sum(), bool)])
is_decoy = np.zeros(len(X), bool)
is_decoy[correct.sum():] = rng.random((~correct).sum()) < 0.5
spectrum_id = np.arange(len(X))

for name, s in [("search score alone", X[:, 0]),
                ("rescored, cross-validated", percolator(X, is_decoy, spectrum_id)),
                ("rescored, no CV (leaks)",
                 percolator(X, is_decoy, np.zeros(len(X), int), n_folds=1))]:
    q = qvalues(s, is_decoy)
    acc = (~is_decoy) & (q <= 0.01)
    print(f"{name:<28} {acc.sum():6d} targets at q<=0.01, "
          f"true FDP {1 - truth[acc].sum() / max(acc.sum(), 1):.4f}")
```

The 300 noise features and 1,500 spectra exaggerate the regime, but the direction is the point: the uncross-validated variant accepts the most PSMs and has the highest true FDP while reporting the same nominal 1%. The severity scales with the number of features relative to the number of selected positives, which is why the leak bites hardest on small single-run analyses — immunopeptidomics, single-cell proteomics — and why deep-learning feature sets, which add tens of features, make it worse rather than better.

## Deep-learning rescoring

Prediction of fragment intensities and retention time from sequence (Ch. 76) supplies features that are independent of the search engine's own scoring: the spectral angle between the predicted and observed fragment spectrum, correlations over subsets of ions, the number of predicted-intense ions that are absent, and the deviation between predicted and observed retention time after per-run calibration. These features discriminate precisely where the engine score does not — among isobaric candidates whose fragment *masses* coincide but whose fragment *intensities* do not.

The tools differ in integration rather than in principle. **MS2Rescore** rescores the output of several engines, one at a time, through Percolator or mokapot and retains multiple PSMs per spectrum (Buur et al., *J. Proteome Res.* 2024, 23, 3200-3207); **TIMS2Rescore** adapts it to ddaPASEF data (Declercq et al., 2024, bioRxiv 2024.05.29.596400). **MSBooster** rescores chimeric MSFragger output inside FragPipe (Yang et al., *Nat. Commun.* 2023, 14, 4539). **inSPIRE** uses Prosit predictions (Cormican et al., *Mol. Cell. Proteomics* 2022, 21, 100432). **Oktoberfest** is Prosit's own pipeline and also does collision-energy calibration and library generation (Picciani et al., *Proteomics* 2024, 24, e2300112).

The measured gains are largest where the search space is large and the engine score weakest. Prosit's timsTOF model yielded up to threefold more immunopeptides in timsTOF data (Adams et al., *Nat. Commun.* 2024, 15, 3956). Oktoberfest 1.0, rescoring the merged candidates of MSFragger and Sage across 14 species with entrapment databases, identified a median of 48% more PSMs than both engines without prediction-based rescoring, and 9% and 25% more than rescoring either engine alone, at a false discovery proportion close to the nominal 1% (Gabriel et al., 2026, bioRxiv 10.64898/2026.12.18.775167).

That work also shows where single-PSM rescoring loses information. Searching the same data with MSFragger in DDA+ mode and Sage in chimeric wide-window mode, 93% of the 57.3 million spectra with a target candidate had two or more target candidates before rescoring, and 24% of identified spectra ultimately yielded two or more peptides. Rescoring candidates independently cannot arbitrate between them, because they share most of their peaks. Two strategies exist: distribute a shared peak's intensity over the peptides that explain it, as CHIMERYS does, or subtract the peaks matched by a higher-ranked candidate before scoring the next, as MSFragger-DDA+, MSBooster and Oktoberfest do. On the ProteoBench DDA precursor modules, the lower-ranked PSMs of chimeric spectra added 39% and 45% more quantified precursors on a Q Exactive and an Orbitrap Astral respectively, at a slightly higher quantification error (Gabriel et al., 2026, bioRxiv 10.64898/2026.12.18.775167).

## End-to-end trained DDA identification

Rescoring leaves the search itself unchanged: the engine selects candidates on mass and scores them on fragment mass matches, and prediction enters only afterwards. CHIMERYS moves prediction inside the search (Frejno et al., *Nat. Methods* 2025). Candidates are drawn from those whose predicted retention time is near the scan's and whose precursor isotope envelope overlaps the isolation window — so the isolation window, not a single selected precursor m/z, defines the candidate set. Candidates passing match-quality filters then compete for the observed fragment intensity in one step: the chimeric spectrum is modelled as a non-negative linear combination of predicted pure spectra and fitted with L1 regularisation, so that as much intensity as possible is explained by as few peptides as possible. Shared fragment intensity is apportioned by the fitted coefficients, and each coefficient reads directly as that peptide's interference-corrected ion current, which makes identification and quantification the same computation.

Reported gains over conventional engines are substantial and vary with sample type: protein groups against Sequest HT and MSFragger respectively rose by 21%/11% in urine, 17%/4% in CSF, 10%/−10% in plasma, 35%/21% in FFPE and 13%/1% in *Arabidopsis*; at precursor level in PTM-enriched samples, phosphorylation by 64%/36%, acetylation by 98%/8% and ubiquitination by 88%/45%. On legacy ion-trap HeLa data against Sequest HT, 74% more PSMs on unprocessed spectra. PSM-level FDR is controlled with mokapot, and on pancreatic mouse digests with isolation windows from 1.4 to 20.4 Th the reported peptide-group q-values matched empirical entrapment q-values regardless of window width (Frejno et al., *Nat. Methods* 2025).

The approach has the failure mode its premise implies. An L1 fit of predicted spectra to observed intensity inherits every systematic error of the prediction model: a peptide class predicted badly — non-tryptic, unusually modified, acquired at a collision energy outside the training range — competes badly for intensity and is lost, and nothing in the residual distinguishes "this peptide is absent" from "this peptide's spectrum was mispredicted". The scope of that problem, and the extent to which it can be fixed by fine-tuning, is Ch. 76's. The alternative of abandoning the database entirely, and reading the sequence from the spectrum, is Ch. 77's.
