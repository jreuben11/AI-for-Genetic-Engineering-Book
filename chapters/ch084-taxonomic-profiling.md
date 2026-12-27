# Chapter 84 - Taxonomic Profiling

- [k-mer classification against a lowest-common-ancestor index](#k-mer-classification-against-a-lowest-common-ancestor-index)
  - [Kraken2's index](#kraken2s-index)
  - [Root bias, and the cost of a crowded database](#root-bias-and-the-cost-of-a-crowded-database)
  - [Why read-level counts are not abundances, and what Bracken assumes](#why-read-level-counts-are-not-abundances-and-what-bracken-assumes)
- [Marker-gene profiling](#marker-gene-profiling)
  - [The unknown fraction](#the-unknown-fraction)
- [Joint amino-acid and DNA classification](#joint-amino-acid-and-dna-classification)
- [Post-hoc refinement from dataset-internal features](#post-hoc-refinement-from-dataset-internal-features)
- [What benchmarks measure, and what they do not](#what-benchmarks-measure-and-what-they-do-not)

A 150 bp read from an environmental sample has a true origin, and the question of which taxon it came from has an answer only to the extent that something related is in the reference database. Classifier design is largely a set of choices about what to do when nothing closely related is there: assign the read to the nearest relative and be wrong at species level, assign it to a high-ranking ancestor and be uninformative, or leave it unclassified and understate the community. All three choices are made by every tool, and the rank at which each is made is the main thing that distinguishes them.

Two quantities get conflated and should not be. **Relative sequence abundance** is the share of DNA, or of reads, that a taxon contributes. **Relative taxon abundance** is the share of cells or genomes. They differ by genome length and by rRNA copy number for amplicon data (Ch. 83). Read-level classifiers natively estimate the first; marker-gene profilers natively estimate the second. Benchmarks that do not state which they measure produce rankings that reverse when the convention is switched.

## k-mer classification against a lowest-common-ancestor index

### Kraken2's index

Kraken 2 (Wood, Lu & Langmead, *Genome Biol.* 2019, 20:257) indexes the reference by k-mer, but stores only one entry per *minimizer* rather than one per k-mer. For each k-mer (default k = 35) it takes the minimal l-mer under a hash ordering within that k-mer (default l = 31, with 7 of the minimizer's bit positions masked out so that the ordering is a spaced seed), and stores that minimizer in a compact hash table. Each cell of the table holds a truncated hash of the key plus a taxon identifier in 32 bits total, which is what makes the index small enough to be resident: consecutive k-mers in a genome overwhelmingly share a minimizer, so the number of distinct minimizers is a small fraction of the number of distinct k-mers.

The stored taxon is the **lowest common ancestor** of every reference genome in which that minimizer occurs. This is the design decision that determines the tool's whole behaviour. A minimizer found only in one *E. coli* strain stores that strain; a minimizer shared across the Enterobacteriaceae stores that family; a minimizer in a conserved ribosomal gene stores the domain or the root.

Classification builds a weighted taxonomy from a read's minimizer hits: each hit contributes a vote to its stored taxon. Every root-to-leaf path is scored by the sum of votes at nodes along it, and the read is assigned to the leaf of the highest-scoring path. The **confidence** of the assignment is the fraction of the read's k-mers whose votes lie on that path, and the `--confidence` threshold forces an assignment upward in the taxonomy until the threshold is met, or to unclassified.

```rust
// Kraken2-style read classification: canonical minimizer extraction over a
// 2-bit encoded read, LCA lookup, root-to-leaf path scoring, confidence.
use std::collections::HashMap;

const K: usize = 31;
const L: usize = 19; // minimizer length; real Kraken2 defaults are k=35, l=31

#[inline]
fn base2bit(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

#[inline]
fn revcomp(mut code: u64, len: usize) -> u64 {
    let mut rc = 0u64;
    for _ in 0..len {
        rc = (rc << 2) | (3 - (code & 3));
        code >>= 2;
    }
    rc
}

/// Kraken2 spreads the key bits before taking the minimum, so that the ordering
/// is not dominated by low-complexity prefixes.
#[inline]
fn scramble(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

/// One canonical minimizer per k-mer window; consecutive windows usually agree,
/// so the output is deduplicated in order.
fn minimizers(seq: &[u8]) -> Vec<u64> {
    let mask_l = (1u64 << (2 * L)) - 1;
    let mut codes: Vec<Option<u64>> = Vec::with_capacity(seq.len());
    let mut fwd = 0u64;
    let mut valid = 0usize;
    for &b in seq {
        match base2bit(b) {
            Some(c) => {
                fwd = ((fwd << 2) | c) & mask_l;
                valid += 1;
            }
            None => {
                valid = 0;
            }
        }
        codes.push(if valid >= L {
            let r = revcomp(fwd, L);
            Some(fwd.min(r)) // canonical: strand-agnostic
        } else {
            None
        });
    }
    let per_kmer = K - L + 1;
    let mut out: Vec<u64> = Vec::new();
    if seq.len() < K {
        return out;
    }
    for start in 0..=(seq.len() - K) {
        let window = &codes[start + L - 1..start + L - 1 + per_kmer];
        let best = window
            .iter()
            .filter_map(|c| c.map(|v| (scramble(v), v)))
            .min_by_key(|&(h, _)| h)
            .map(|(_, v)| v);
        if let Some(m) = best {
            if out.last() != Some(&m) {
                out.push(m);
            }
        }
    }
    out
}

#[inline]
fn is_ancestor_or_self(anc: u32, mut node: u32, parent: &HashMap<u32, u32>) -> bool {
    loop {
        if node == anc {
            return true;
        }
        match parent.get(&node) {
            Some(&p) if p != node => node = p,
            _ => return false,
        }
    }
}

/// Votes on t and on t's ancestors: the root-to-leaf path sum.
fn path_score(t: u32, hits: &HashMap<u32, u32>, parent: &HashMap<u32, u32>) -> u32 {
    hits.iter()
        .filter(|(&h, _)| is_ancestor_or_self(h, t, parent))
        .map(|(_, &v)| v)
        .sum()
}

/// Votes in the clade rooted at t, plus votes on t's ancestors. Equals
/// path_score for a leaf, and is what the confidence is computed from.
fn clade_score(t: u32, hits: &HashMap<u32, u32>, parent: &HashMap<u32, u32>) -> u32 {
    hits.iter()
        .filter(|(&h, _)| is_ancestor_or_self(t, h, parent) || is_ancestor_or_self(h, t, parent))
        .map(|(_, &v)| v)
        .sum()
}

/// Assign to the leaf of the highest-scoring root-to-leaf path, then walk the
/// assignment upward until the confidence threshold is met.
/// Returns (assigned taxon, confidence). Taxon 0 means unclassified.
fn classify(
    hits: &HashMap<u32, u32>,
    parent: &HashMap<u32, u32>,
    total_kmers: u32,
    min_confidence: f64,
) -> (u32, f64) {
    // Candidates are hit taxa with no hit taxon strictly below them.
    let mut taxon = 0u32;
    let mut best = 0u32;
    for (&cand, _) in hits.iter() {
        let has_descendant = hits
            .keys()
            .any(|&h| h != cand && is_ancestor_or_self(cand, h, parent));
        if has_descendant {
            continue;
        }
        let s = path_score(cand, hits, parent);
        if s > best || (s == best && cand < taxon) {
            taxon = cand;
            best = s;
        }
    }
    loop {
        let conf = clade_score(taxon, hits, parent) as f64 / total_kmers.max(1) as f64;
        if taxon == 0 || conf >= min_confidence {
            return (taxon, conf);
        }
        match parent.get(&taxon) {
            Some(&p) if p != taxon => taxon = p,
            // Already at the root: the threshold cannot be met any other way,
            // because some of the read's minimizers hit nothing at all.
            _ => return (taxon, conf),
        }
    }
}

fn main() {
    // Toy taxonomy: 1 root, 2 Enterobacteriaceae, 3 E. coli, 4 Salmonella.
    let parent: HashMap<u32, u32> =
        [(1, 1), (2, 1), (3, 2), (4, 2)].into_iter().collect();

    // Index: minimizer -> LCA taxon. Built once from the reference genomes;
    // sequence shared between the two species stores the family, not a species.
    let mut index: HashMap<u64, u32> = HashMap::new();
    let shared = b"GGTTAACGTTAGGCATTTACCGGATTCAGCGTAACCGTTAGCATTCAGGTACCGATTGCAGGTTCAGCATTACCGGATCAGGTTACGCAT";
    let ecoli_only = b"ATGCGTACGTTAGCACCGTTAGCATTCAGGATTACCGGTTAACGTTAGGCAATCGGTACGATTGCAGCTTAAGCCGTATCAGGTTCAGCA";
    let salmonella_only = b"TTGACCATGCAACGTTCCGAATTGCGCATTAGGCTACCAAGTTCGATGCATTGCCAAGTTCGGATCAAGCTTAGCCATGGTTACGAATCC";
    for m in minimizers(shared) {
        index.insert(m, 2);
    }
    for m in minimizers(ecoli_only) {
        index.insert(m, 3);
    }
    for m in minimizers(salmonella_only) {
        index.insert(m, 4);
    }

    // A read that is mostly E. coli but carries a stretch matching Salmonella.
    let read = b"ATGCGTACGTTAGCACCGTTAGCATTCAGGATTACCGGTTAACGTTAGGCAATCGGTACGATTGCAGCTTGCGCATTAGGCTACCAAGTTCGATGCATT";
    let ms = minimizers(read);
    let mut hits: HashMap<u32, u32> = HashMap::new();
    for m in &ms {
        if let Some(&t) = index.get(m) {
            *hits.entry(t).or_insert(0) += 1;
        }
    }
    println!("hits {hits:?} of {} minimizers", ms.len());
    // Raising the threshold moves the assignment up from E. coli (3) to the
    // family (2): the same read, a less specific answer, fewer false species.
    for threshold in [0.0, 0.6, 0.75] {
        let (taxon, conf) = classify(&hits, &parent, ms.len() as u32, threshold);
        println!("threshold {threshold}: taxon {taxon}, confidence {conf:.3}");
    }
    // hits: 9 for taxon 3 and 1 for taxon 4, of 13 minimizers
    // threshold 0:    taxon 3, confidence 0.692
    // threshold 0.6:  taxon 3, confidence 0.692
    // threshold 0.75: taxon 2, confidence 0.769
}
```

### Root bias, and the cost of a crowded database

Because the stored label is an LCA, adding genomes to the database makes assignments *less* specific for exactly the organisms that are now better represented. A read from a species with twenty sequenced close relatives shares most of its minimizers with all of them, so the highest-scoring path terminates at their common ancestor. This is correct behaviour, since the read genuinely does not distinguish them, but it means read counts at species level are systematically depleted for well-sampled clades and systematically inflated for clades with a single representative. The same mechanism produces the CAMI2 strain-madness result (below): when 97% of the genomes in a dataset have a close relative, species-level classification has little to work with.

At the other end, with no confidence threshold Kraken 2 assigns almost every read somewhere, which produces large numbers of spurious species. Wright, Comeau & Langille (bioRxiv 10.1101/2022.04.27.489753) measured the effect across eight databases and the full range of confidence thresholds: in human-associated samples the median number of species called ranged from a difference of -22 to +4,250 against truth depending on threshold, closest at 0.60 with the full NCBI RefSeq Complete V205 database, and at threshold 1.00 the same database called a median of 27 species while MiniKraken2 V2 called 2 and the size-limited 100 GB build called 0. In environmental samples at threshold 1.00 fewer than 1% of reads were classified at all. The precision of a Kraken 2 run is a function of the threshold, and reporting a Kraken 2 result without the threshold and the database build is reporting an unspecified measurement.

KrakenUniq (Breitwieser, Baker & Salzberg, *Genome Biol.* 2018, 19:198) attacks the same false-positive problem by counting *distinct* minimizers supporting each taxon, on the argument that a genuine organism's reads cover its genome while a spurious call concentrates on one repeat. Wright et al. found minimizer-count filtering less effective than the confidence threshold for raising precision, because it discarded more reads for the same precision gain and because true and false positive taxa had similar maximum distinct-minimizer counts.

### Why read-level counts are not abundances, and what Bracken assumes

Three distinct effects separate read counts from abundances. A longer genome contributes more reads per cell. Reads falling in sequence shared between species get assigned to an ancestral node and so are absent from every species' count. And reads from a species absent from the database are assigned to whichever relative is present, or to an ancestor.

Bracken (Lu, Breitwieser, Thielen & Salzberg, *PeerJ Comput. Sci.* 2017, 3:e104) addresses the second of these. During database construction it slides a window of the intended read length *r* across every reference genome and classifies each window exactly as Kraken would, recording for each genome *S* the fraction of its windows that land on each ancestral node *G*: P(G|S) = N_G(S)/(L_S − r + 1). At profiling time, reads assigned at a node above species level are redistributed to the species beneath it in proportion to P(G|S_i)·P(S_i), where the prior P(S_i) is derived from the species' observed read count divided by the fraction of its k-mers that are unique to it, which corrects for the fact that a species with few unique k-mers accumulates few direct assignments.

How much this matters depends entirely on the clade. In a nine-species skin mock community only about 1.3 million of 78.2 million classified reads (1.6%) were assigned at genus or above, so Bracken changed little. Within the *Mycobacterium* genus of the i100 dataset, 285,414 of 295,147 *M. tuberculosis* reads, about 97%, were assigned above species level, and redistribution is the whole analysis. On i100 as a whole, Bracken's average relative error was 1.75% across 85 species with a 693-genome database and 1.89% with a 2,635-taxon database, at false positive rates of 0.13% and 0.24%; on the skin mock, species estimates ranged from 7.3% to 14.8% against an expected 11% each while the *Staphylococcus* genus estimate was 43.3% against 44%.

The assumptions are specific and consequential. Reads are taken to be sampled uniformly along genomes, which non-uniform coverage and GC bias violate. The read length used to build the distribution file must match the experiment. Unique k-mer fraction must be a usable proxy for abundance. And the database must contain the species present: a species absent from it has its reads redistributed, with high nominal confidence, onto its sequenced relatives. Bracken converts a read-level assignment into an abundance estimate; it does not and cannot detect that the target of the estimate is the wrong organism.

```python
# Bracken-style redistribution of above-species assignments.
import numpy as np

species = ["S_a", "S_b", "S_c"]
# P(G|S): fraction of each species' read-length windows classified at each node.
# Columns: assignment node (species itself, then the shared genus node).
#   S_a is well separated, S_b and S_c are near-identical sisters.
p_given_s = np.array([
    #  S_a    S_b    S_c   genus
    [0.93,  0.00,  0.00,  0.07],   # from S_a
    [0.00,  0.12,  0.04,  0.84],   # from S_b
    [0.00,  0.05,  0.11,  0.84],   # from S_c
])
genome_len = np.array([4.6e6, 2.8e6, 2.9e6])
unique_frac = np.array([0.74, 0.11, 0.10])   # unique k-mers / genome length

# Kraken's raw output for this genus: per-species reads plus the genus node.
kraken_species = np.array([120_000, 9_000, 7_500])
kraken_genus = 310_000

def bracken(kraken_species, kraken_node, p_given_s, unique_frac, node_col):
    """Redistribute reads at one ancestral node down to the species below it."""
    prior = kraken_species / unique_frac
    prior = prior / prior.sum()                       # P(S_i)
    w = p_given_s[:, node_col] * prior                # P(G|S_i) P(S_i)
    posterior = w / w.sum()                           # P(S_i | read at G)
    return kraken_species + kraken_node * posterior

reads = bracken(kraken_species, kraken_genus, p_given_s, unique_frac, node_col=3)
seq_abundance = reads / reads.sum()
# Sequence abundance -> taxon (cell) abundance divides out genome length.
taxon_abundance = (reads / genome_len) / (reads / genome_len).sum()

for i, s in enumerate(species):
    print(f"{s}: kraken {kraken_species[i]:>7}  bracken {reads[i]:>9.0f}  "
          f"seq {seq_abundance[i]:.3f}  cells {taxon_abundance[i]:.3f}")
# S_b and S_c receive almost all of the 310,000 genus-level reads, split by a
# prior built from the few reads that distinguished them. If a fourth sister
# species were present in the sample but absent from the database, its reads
# would also land at the genus node and be divided among these three.
```

## Marker-gene profiling

MetaPhlAn takes the opposite approach: instead of classifying every read, it maps reads against a curated catalogue of clade-specific marker genes (sequences unique to one clade across the whole reference collection), and estimates each clade's relative abundance from the coverage of its markers. Because the markers are a fixed per-clade sample of each genome, the estimate is natively a relative *taxon* abundance, and no genome-length correction is needed. The coverage statistic is deliberately robust: the clade's abundance is the average marker coverage with the top and bottom 20% of markers excluded, and a clade is called present only when a minimum fraction of its markers (default 20%) is detected. Both defaults exist to stop a single conserved or horizontally transferred marker from generating a taxon.

MetaPhlAn 4 (Blanco-Míguez et al., *Nat. Biotechnol.* 2023; figures from bioRxiv 10.1101/2022.08.22.504593) reorganised the catalogue around **species-level genome bins**, clusters of genomes and MAGs at 5% genome-wide divergence, rather than named species. From 1.01M reference genomes and MAGs, 729,195 passed quality control (>50% completeness, <5% contamination) and clustered into 70,927 SGBs, of which 47.6k had no cultured representative. Retaining only uSGBs supported by at least five MAGs from distinct samples gave 29.4k quality-controlled SGBs, and marker extraction yielded 5.1M markers covering 26,970 SGBs: 21,978 with isolate representatives and 4,992 defined solely from MAGs, averaging 189 ± 34 markers per SGB against 84 ± 47 per species in MetaPhlAn 3.

Decoupling the taxonomic unit from the named species fixes two failure modes at once. Genomes independently named as separate species but 98.7% identical are merged (*Lawsonibacter asaccharolyticus* and *Clostridium phoceensis* into one SGB), and genetically distinct subclades of one named species are split (*Prevotella copri* into four SGBs, *Faecalibacterium prausnitzii* likewise). Against the gold standards of 118 CAMI2 synthetic metagenomes plus non-human synthetic samples, MetaPhlAn 4 reached an average Bray-Curtis distance of 0.14 ± 0.07 to the true composition against 0.21 ± 0.12 for MetaPhlAn 3, and when evaluated on SGB-based rather than NCBI taxonomy reached F1 0.96 ± 0.024 and Bray-Curtis 0.034 ± 0.022. Detection of uSGBs, clades with no cultured isolate at all, was as accurate as detection of known species (F1 0.97 ± 0.02), including on synthetic samples built from MAGs deposited after the database was frozen (F1 0.98 ± 0.006).

### The unknown fraction

A marker-based profiler reports relative abundances among the clades it knows, which sums to 1 regardless of how much of the sample it actually explains. The size of the unexplained remainder is the single most important number for interpreting an environmental profile, and it is not in the default output. MetaPhlAn 4 quantified the improvement in explained reads over version 3 across 24.5k metagenomes from 145 studies: 1.95-fold for human airways, 3.26-fold for wild mouse gut, 6.65-fold for ocean, and 14.15-fold for rumen, with soil remaining poorly explained (only 2,495 MAGs defining 26 uSGBs in the database). An average human gut metagenome yielded 48 uSGBs; individual rumen samples exceeded 700. The fold-changes are a direct measurement of how severely the earlier reference-based profiles of non-human environments had been truncated, and of how much of the remaining gap is a database problem rather than a method problem.

Tools estimate the unknown fraction in different ways. MetaPhlAn provides an unclassified-estimation mode that reports the share of reads not attributable to any catalogued SGB. mOTUs (Milanese et al., *Nat. Commun.* 2019, 10:1014) profiles universal single-copy marker genes, which are present in every prokaryote and therefore detect and quantify lineages with no genome in any database, at the cost of coarser taxonomic labels. sylph (bioRxiv 10.1101/2023.11.20.567879) estimates containment from k-mer sketches (Ch. 28) with an abundance correction, which gives a direct estimate of what fraction of the sample is covered by the reference set.

The comparison with read-level classifiers follows from the architecture. Wright et al. found MetaPhlAn 3 called a median of 64 species in human-associated samples (a difference of -71.5 against truth, consistently too few) while Kraken 2 with a large database and no threshold called thousands too many. Best mean F1 was 0.55 for Kraken 2 with a ChocoPhlAn-equivalent 73 GB database at threshold 0.90, against 0.54 and 0.51 for MetaPhlAn 3 with its two Bowtie 2 sensitivity settings: the two paradigms land in the same place from opposite directions, with recall always higher for Kraken 2 and precision always higher for MetaPhlAn 3. For non-human samples MetaPhlAn 3 was not appropriate at all, classifying almost nothing, which is a property of the marker catalogue and not of marker-gene profiling as such; MetaPhlAn 4's non-human fold-changes are the measurement of that.

## Joint amino-acid and DNA classification

DNA-level matching resolves close relatives because synonymous and neutral substitutions are visible at nucleotide level; it loses divergent organisms because those same substitutions accumulate until no exact k-mer matches. Amino-acid-level matching has the opposite profile: the genetic code's degeneracy absorbs most third-position change, so protein-level identity persists long after nucleotide identity is gone, but strains that differ only synonymously are indistinguishable. Classifiers have historically had to choose, and a real metagenome contains organisms at every distance from the database simultaneously.

Metabuli (Kim & Steinegger, *Nat. Methods* 2024; bioRxiv 10.1101/2023.05.31.543018) does both in one index by encoding both in one k-mer. A **metamer** encodes a 24-nucleotide fragment of eight codons in 60 bits: 36 bits for the eight amino acids, and 24 bits for which of each residue's at most six synonymous codons was used (three bits each). Joint encoding costs two thirds of what separate amino-acid and nucleotide indexes would. The amino-acid bits occupy the most significant positions, so numerically sorting the metamer list groups all metamers with identical translation into a contiguous block, ordered within it by codon usage. Matching is then a single linear pass over sorted query and reference lists: exact amino-acid matches are found first, giving sensitivity, and among them the reference metamers with minimum DNA Hamming distance are selected, giving specificity. Hamming distance is read from a precomputed lookup table over the codon bits.

Reference metamers come from Prodigal ORF predictions extended to cover intergenic regions in the predicted frame, so the whole genome is indexed rather than only coding sequence, which is the gap left by classifiers that index proteomes only. TANTAN masks low-complexity regions at repeat probability above 0.9. Metamers redundant within a species are discarded, and the sorted list is delta-encoded in 15-bit slices with an end flag, which on a RefSeq release 217 database achieved roughly threefold compression. Queries are scanned in all six translational frames, carried through stop codons, and candidate taxa are scored from matches across frames, which makes the method tolerant of the frameshifting indels that dominate long-read error.

The benchmark design is the part worth copying. An **inclusion test** simulated reads from 1,191 GTDB species that had at least two subspecies in the database and measured precision and recall at subspecies rank. That is a test of specificity, and DNA-based tools classified roughly twice as many reads correctly as amino-acid tools. An **exclusion test** simulated reads from 367 species that were then removed from the database and measured at the LCA of query and its remaining siblings. That is a test of sensitivity to novel taxa, and amino-acid tools reached recall above 0.4 against below 0.25 for DNA tools. Metabuli was at the top of both. On CAMI2 plant-associated data, the hardest of the three in query-to-database distance, Metabuli's genus-level true positives covered 99.6% of the intersection of Kaiju's and Kraken 2's, 79.2% of Kaiju's exclusive set and 95.3% of Kraken 2's exclusive set, with a further 4.1% of total reads correct only in Metabuli. On real data the contrast between environments is stark: in a human gut sample Kraken 2 and Kaiju classified 50% and 65% of reads, and in a marine sample 30% and 12%, while Metabuli classified the most in both and covered over 98.9% of the Kaiju-Kraken 2 intersection.

The inclusion/exclusion pair is the honest form of a classifier benchmark because it separates the two failure modes that a single aggregate score averages into meaninglessness.

## Post-hoc refinement from dataset-internal features

Every classifier above treats each read or contig in isolation, matching it against references and ignoring everything else in the dataset. Binning (Ch. 85) does the opposite: it uses tetranucleotide frequency and cross-sample co-abundance to group contigs by genome of origin, with no reference at all. Taxometer (Kutuzova et al., bioRxiv 10.1101/2023.11.23.568413) applies the binning features to the annotation problem: it trains a small network on a dataset's own contig abundances and tetranucleotide frequencies to predict the taxonomic labels that a classifier assigned, then applies it to all contigs, filling gaps and overwriting labels that are inconsistent with the dataset's own structure.

The output is a likelihood for every node of a taxonomy tree built from the labels actually present in the classifier's output, trained with a flat-softmax hierarchical loss: softmax over leaves, internal-node likelihood as the recursive sum of its children's, and negative log-likelihood accumulated over the true node and all its ancestors, so partially annotated contigs still contribute. Predictions descend the tree while a child's likelihood exceeds 0.5 and stop otherwise, so an uncertain contig is left unannotated below the rank where confidence ran out. The model is trained per dataset and never transferred, because contig abundances are dataset-specific.

Measured on CAMI2, it moved MMseqs2's correct species-level contig annotations from an average 66.6% to 86.2% over the five human microbiome datasets, 78.6% to 90% on Marine, and 61.1% to 80.9% on Rhizosphere. For classifiers that were already near-perfect on the human datasets (Metabuli, Centrifuge and Kraken 2 all above 94.8% correct), it neither helped nor hurt (absolute F1 change below 0.002), and on the hard datasets it removed wrong labels: Metabuli's wrong species annotations fell from 12.7% to 7.6% on Marine and 37.6% to 15.4% on Rhizosphere, Centrifuge's from 68.7% to 39.5% and Kraken 2's from 28.7% to 13.3% on Rhizosphere. The cost is 1.6-3.3% of correct MMseqs2 species labels reassigned incorrectly on the human datasets.

The failure mode is precisely the one a reader should expect. Deleting five species' annotations before training and asking what happens to their contigs, the correct genus was predicted for all of them, but between 6% and 82% were given a wrong species label rather than no label. Errors concentrated where the wrongly assigned species was more prevalent in the training set than the deleted one and where their mean feature vectors were highly correlated: 1,312 of 1,879 *Staphylococcus epidermidis* contigs were labelled *S. aureus*, and 183 of 229 *Butyrivibrio hungatei* contigs were labelled a *Butyrivibrio* species with only 8 contigs of its own, whose mean feature vector correlated with the deleted species' at r = 0.99. Refinement propagates the reference database's prevalence bias into the contigs that the database cannot explain.

A side effect is useful on its own. Because a classifier that labels same-origin contigs inconsistently is harder to reproduce from intrinsic features, the F1 score of Taxometer predicting a classifier's own labels under k-fold cross-validation correlates with that classifier's F1 against ground truth (Pearson 0.86 across 28 dataset-classifier combinations), which gives a way to rank classifiers on real data where no ground truth exists. On two PacBio HiFi datasets where GTDB- and NCBI-based classifiers disagreed on 28-39% of contigs at species level, this ranked MMseqs2 highest (0.85 on human gut, against Metabuli 0.64, Kraken 2 0.52, Centrifuge 0.34). The limitation is structural: read-level data is required to compute abundances, so contigs downloaded without their reads cannot be refined.

## What benchmarks measure, and what they do not

CAMI2 (Meyer et al., *Nat. Methods* 2022, 19:429) remains the reference evaluation. Its datasets were built from 1,680 microbial genomes and 599 circular elements, 772 of the genomes newly sequenced: marine (10 samples, 100 GB), plant-associated (21 samples, 315 GB, 894 genomes) and strain-madness (100 samples, 400 GB, 408 new genomes of which 395, or 97%, had a closely related strain present). Across 4,195 profiling results from 22 method versions, mOTUs v2.5.1 and MetaPhlAn v2.9.22 ranked best on marine and plant-associated data, and mOTUs v.cami1 and MetaPhlAn v2.9.22 on strain-madness.

Three findings from it generalise. Performance was high at genus rank and above and dropped substantially at bacterial species: on strain-madness at genus rank MetaPhlAn reached 89.2% completeness and 92.8% purity, and mOTUs 92.9% completeness at 69.1% purity, while no method excelled at species rank. Abundance estimation and taxon identification are different problems with different difficulty orderings: average L1 norm was better on strain-madness (0.3) than marine (0.44), and weighted UniFrac error 3.79 against 4.65, the opposite ordering from identification. And community type dominates: the gap between a community of well-sequenced relatives and a community of divergent novel lineages is larger than the gap between any two tools.

The conclusion that most often goes unsaid is that **the reference database determines classifier ranking more than the algorithm does**. Wright et al. ran eight databases across the full confidence-threshold range and found the NCBI RefSeq Complete V205 build better than every alternative on essentially every metric, with performance degrading in proportion to the extent of minimizer down-sampling in size-limited builds; the 500 GB build was second best overall at 2.5x smaller, a curated 73 GB ChocoPhlAn-equivalent build outperformed the 51 GB standard build, and the widely used MiniKraken2 V2 was worse than every other database tested and could not be rescued by any threshold. Database coverage of the actual sample is the mechanism: RefSeq Complete V205 covered a median 99.1% of taxa and 99.9% of reads in their mock samples, and for CAMI2 rhizosphere samples only the two largest databases covered more than 90% of taxa at genus level while the others covered 52-68%. A published comparison of classifiers run on their respective default databases is a comparison of default databases.

This makes the standard benchmark design optimistic in a specific way. Simulating reads from genomes that are in the database measures how well a classifier resolves organisms it already has, which is the easier half of the real task and the half that improves automatically as databases grow. Field performance depends on the other half. The honest protocol is novel-taxon holdout: remove the query organism, or its whole genus or family, from the reference before classifying, as Metabuli's exclusion test does at species level and as family-level holdout does more aggressively (Ch. 14). A classifier tuned and selected on a database-matched benchmark will be the wrong choice for a soil or marine sample, and the size of that error is bounded below by the difference between the inclusion and exclusion results, which for DNA-based tools in Metabuli's benchmark was recall above 0.4 collapsing to below 0.25.

Three practical consequences follow for anyone reporting a profile. Report the database build and version, and for Kraken 2 the confidence threshold, because the result is not defined without them. Report the fraction of reads classified alongside the composition, because a composition over 12% of the reads and one over 88% are not the same measurement. And prefer consensus across paradigms for any claim that drives a conclusion: a taxon called by a k-mer classifier, a marker-gene profiler and a translated search, with the same relative rank, is supported by three partly independent error models, and a taxon called by one is supported by that tool's database.
