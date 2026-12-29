# Chapter 101 - Environmental DNA and Biodiversity Monitoring

- [Markers and the resolution–conservation tradeoff](#markers-and-the-resolutionconservation-tradeoff)
- [Degenerate primers and in-silico PCR](#degenerate-primers-and-in-silico-pcr)
- [Primer bias is a systematic, taxon-correlated distortion](#primer-bias-is-a-systematic-taxon-correlated-distortion)
- [Reference databases and the structure of their gaps](#reference-databases-and-the-structure-of-their-gaps)
- [From reads to sequence variants](#from-reads-to-sequence-variants)
- [ASVs versus OTUs](#asvs-versus-otus)
- [Taxonomic assignment and the threshold problem](#taxonomic-assignment-and-the-threshold-problem)
- [A reproducible pipeline](#a-reproducible-pipeline)
- [Multi-scale occupancy: the model](#multi-scale-occupancy-the-model)
- [Fitting the model](#fitting-the-model)
- [False positives, and why they are harder than false negatives](#false-positives-and-why-they-are-harder-than-false-negatives)
- [Biodiversity metrics at scale](#biodiversity-metrics-at-scale)
- [Is a read count an abundance?](#is-a-read-count-an-abundance)
- [What eDNA is not measuring](#what-edna-is-not-measuring)
- [Conservation genomics beyond detection](#conservation-genomics-beyond-detection)
- [Genetic diversity indicators in policy](#genetic-diversity-indicators-in-policy)

A fish in a lake is not an observation. The observation is a sequence read that a classifier assigns to that species, and between the fish and the read sit at least eight conditional events: the animal sheds mucus, scales, faeces or gametes; the shed material survives nuclease activity, UV and microbial attack; water movement carries it to where a bottle is dipped or a filter pumped; the filter retains it; extraction releases DNA without co-eluting enough humic acid to poison the polymerase; the primers anneal to that species' template well enough to amplify it against the competing templates of everything else present; the sequencer reads the amplicon; and the bioinformatics assigns it to a reference that exists and is correctly labelled. Each event has probability below one, several are strongly species-specific, and the product is what a survey measures. Occupancy modelling decomposes that product; everything else in eDNA practice raises one factor at the risk of silently lowering another.

Shotgun eDNA shares the read-level machinery of metagenomics (Ch. 84, Ch. 86); eDNA metabarcoding is amplicon-based, and its distinctive failure modes come from the PCR. Pathogen-directed environmental surveillance is Ch. 108; the damage signature and authentication criteria that sedimentary DNA inherits from ancient DNA are Ch. 99.

## Markers and the resolution–conservation tradeoff

A metabarcode is a short locus flanked by regions conserved enough that one primer pair amplifies across a clade, and variable enough inside that the amplicon separates species. The two requirements are in direct opposition, and marker choice resolves the opposition for a taxon.

The standard animal barcode is a 658 bp fragment of mitochondrial cytochrome *c* oxidase subunit I (COI) (Hebert et al., 2003, *Proc. R. Soc. B* 270:313). Its third codon positions are nearly saturated with synonymous variation, so it discriminates congeners well, but its flanks are protein-coding and variable too: no COI primer pair is universal across Metazoa, and the widely used Leray fragment (Leray et al., 2013, *Front. Zool.* 10:34) trades length for amplification breadth. Vertebrate eDNA has largely moved to mitochondrial 12S rRNA, where the hyper-variable V5 loop sits between stems conserved across ray-finned fishes — the basis of MiFish (Miya et al., 2015, *R. Soc. Open Sci.* 2:150088) and the shorter *teleo* assay. The structural conservation that makes 12S amplifiable is why its ~170 bp amplicon fails to separate recently diverged congeners. Mitochondrial 16S serves mammals, amphibians and aquatic insects; 18S rRNA covers eukaryotes broadly but resolves most metazoans no finer than family; plants use plastid *rbcL* and *matK*, diatoms a 312 bp *rbcL* fragment against diat.barcode (Rimet et al., 2019, *Sci. Rep.* 9:15116), fungi the nuclear ITS, whose length variation defeats fixed-length alignment.

Multi-marker designs are the normal response. Claver et al. (*Environ. DNA* 2023, 10.1002/edn3.433) assayed Northeast Atlantic and Mediterranean marine fish with both 12S barcodes and report that of the 94 species identified, "only 30% were detected by both barcodes" — at once the argument for multi-marker surveys and a warning that single-marker species lists are not comparable across studies.

## Degenerate primers and in-silico PCR

Primers for a clade are written with IUPAC ambiguity codes, each position standing for a set of bases, so one oligonucleotide order yields a pool of sequences. Degeneracy multiplies across positions: three twofold and one fourfold position is a pool of 32 molecules, each at one thirty-second of the nominal concentration. It buys taxonomic breadth and pays in effective concentration and off-target priming. The position of a mismatch matters more than the count — one within the last three bases of the 3′ end blocks extension far more effectively than one at the 5′ end, so tallies that ignore position mispredict amplification.

```python
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
         "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
         "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def degeneracy(primer):
    """Number of distinct oligonucleotides in the synthesised pool."""
    n = 1
    for base in primer.upper():
        n *= len(IUPAC[base])
    return n


def revcomp_iupac(primer):
    """Reverse complement, preserving ambiguity: the reverse primer must be
    matched against the plus strand in this form."""
    inv = {v: k for k, v in
           sorted(((k, "".join(sorted(v))) for k, v in IUPAC.items()),
                  key=lambda kv: kv[0] != kv[1])}
    out = []
    for base in reversed(primer.upper()):
        comp = "".join(sorted(COMPLEMENT[b] for b in IUPAC[base]))
        out.append(inv[comp])
    return "".join(out)


def mismatch_profile(primer, template):
    """Positions (0-based, 5'->3' along the primer) where no expansion of the
    ambiguity code matches the template. Returns (count, 3'-terminal count)."""
    positions = [i for i, (p, t) in enumerate(zip(primer.upper(), template.upper()))
                 if t not in IUPAC[p]]
    terminal = sum(1 for i in positions if i >= len(primer) - 3)
    return len(positions), terminal


def amplifiable(primer, template, max_mm=3, max_terminal_mm=0):
    """Whether a site is expected to prime, under the standard heuristic that
    3'-terminal mismatches are disqualifying rather than merely costly."""
    total, terminal = mismatch_profile(primer, template)
    return total <= max_mm and terminal <= max_terminal_mm


MIFISH_F = "GTCGGTAAAACTCGTGCCAGC"
MIFISH_R = "CATAGTGGGGTATCTAATCCCAGTTTG"
print(degeneracy(MIFISH_F), degeneracy(MIFISH_R))
print(revcomp_iupac(MIFISH_R))
print(mismatch_profile(MIFISH_F, "GTCGGTAAAACTCGTGCCAGT"))
```

Measuring coverage means running this match over a reference database: in-silico PCR, which reports whether both primers find a site in the correct orientation within a plausible amplicon length. `obipcr` in OBITools4 is the standard implementation and applies its mismatch budget per primer rather than globally.

```bash
# In-silico amplification of a taxonomy-annotated reference against MiFish-U.
obipcr --forward GTCGGTAAAACTCGTGCCAGC \
       --reverse CATAGTGGGGTATCTAATCCCAGTTTG \
       --allowed-mismatches 3 --min-length 100 --max-length 250 \
       --taxonomy ncbitaxo --circular \
       refseq_mitochondrion.fasta.gz > mifish_amplicons.fasta
```

Against a large reference set the inner loop — a degenerate, mismatch-tolerant scan of two patterns over every position of every sequence — dominates. Encoding each primer position as a 4-bit mask over {A,C,G,T} turns the ambiguity test into a single AND.

```rust
//! Degenerate, mismatch-tolerant in-silico PCR over a plus-strand reference.

/// 4-bit mask per IUPAC symbol: bit0=A, bit1=C, bit2=G, bit3=T.
fn iupac_mask(c: u8) -> u8 {
    match c.to_ascii_uppercase() {
        b'A' => 0b0001, b'C' => 0b0010, b'G' => 0b0100,
        b'T' | b'U' => 0b1000,
        b'R' => 0b0101, b'Y' => 0b1010, b'S' => 0b0110, b'W' => 0b1001,
        b'K' => 0b1100, b'M' => 0b0011,
        b'B' => 0b1110, b'D' => 0b1101, b'H' => 0b1011, b'V' => 0b0111,
        b'N' => 0b1111,
        _ => 0b0000, // unmatchable: gaps and other junk never prime
    }
}

pub struct Primer {
    masks: Vec<u8>,
    max_mm: usize,
    /// Mismatches disallowed within this many bases of the 3' end.
    clamp_3p: usize,
}

impl Primer {
    pub fn forward(seq: &str, max_mm: usize, clamp_3p: usize) -> Self {
        Primer { masks: seq.bytes().map(iupac_mask).collect(), max_mm, clamp_3p }
    }

    /// Reverse primer, stored as its reverse complement so it is matched
    /// against the plus strand like the forward primer.
    pub fn reverse(seq: &str, max_mm: usize, clamp_3p: usize) -> Self {
        let masks = seq.bytes().rev()
            .map(|c| {
                let m = iupac_mask(c);
                // complement by swapping A<->T (bits 0,3) and C<->G (bits 1,2)
                ((m & 0b0001) << 3) | ((m & 0b1000) >> 3)
                    | ((m & 0b0010) << 1) | ((m & 0b0100) >> 1)
            })
            .collect();
        Primer { masks, max_mm, clamp_3p }
    }

    pub fn len(&self) -> usize { self.masks.len() }

    /// Does the primer prime at `pos`? The 3' end is the last base for a
    /// forward primer and, after reverse-complementing, the first base for a
    /// reverse primer; `rc` selects which end is clamped.
    fn primes_at(&self, seq: &[u8], pos: usize, rc: bool) -> bool {
        if pos + self.masks.len() > seq.len() { return false; }
        let n = self.masks.len();
        let mut mm = 0usize;
        for (i, &m) in self.masks.iter().enumerate() {
            if m & iupac_mask(seq[pos + i]) == 0 {
                let from_3p = if rc { i } else { n - 1 - i };
                if from_3p < self.clamp_3p { return false; }
                mm += 1;
                if mm > self.max_mm { return false; }
            }
        }
        true
    }
}

/// Amplicon start, end (exclusive, primers included) and inner length.
pub fn amplify(
    seq: &[u8], fwd: &Primer, rev: &Primer, min_len: usize, max_len: usize,
) -> Vec<(usize, usize, usize)> {
    let starts: Vec<usize> = (0..seq.len())
        .filter(|&i| fwd.primes_at(seq, i, false))
        .collect();
    let ends: Vec<usize> = (0..seq.len())
        .filter(|&i| rev.primes_at(seq, i, true))
        .collect();
    let mut out = Vec::new();
    for &s in &starts {
        let inner_from = s + fwd.len();
        for &e in &ends {
            if e < inner_from { continue; }
            let inner = e - inner_from;
            if inner > max_len { break; } // ends are ascending
            if inner >= min_len { out.push((s, e + rev.len(), inner)); }
        }
    }
    out
}

fn main() {
    let fwd = Primer::forward("GTCGGTAAAACTCGTGCCAGC", 3, 2);
    let rev = Primer::reverse("CATAGTGGGGTATCTAATCCCAGTTTG", 3, 2);
    for rec in std::io::stdin().lines().filter_map(Result::ok) {
        if rec.starts_with('>') { println!("{rec}"); continue; }
        for (s, e, inner) in amplify(rec.as_bytes(), &fwd, &rev, 100, 250) {
            println!("  amplicon {s}..{e} inner={inner}");
        }
    }
}
```

In-silico coverage is an upper bound, because it ignores competition: in a mixed pool a species whose primer sites match perfectly outcompetes one with two mismatches, whose reads can fall below any sensible threshold despite being amplifiable in isolation. An Amazon fish comparison (bioRxiv 2025.11.07.686145) shows the gap — MiFish recovered 78 species against a combined reference while a modified 12S-V5 pair recovered 130, attributed to primers that "do not efficiently amplify related taxa" rather than to database coverage.

## Primer bias is a systematic, taxon-correlated distortion

Amplification of species *i* follows A = c(1+a)^N, with c the starting template copies, a the per-cycle efficiency and N cycles. Because a enters as a power of N, a modest efficiency difference becomes an order-of-magnitude difference in amplicon counts after 35 cycles. Efficiency is a deterministic function of the primer–template duplex, so the distortion is not noise that averages away over replicates: it is a fixed, phylogenetically structured multiplier on every sample an assay touches.

Shaffer et al. (*Mol. Ecol. Resour.* 2025, 10.1111/1755-0998.14119) model species-specific log-ratio efficiency as a linear function of primer–template mismatch count, amplicon GC content and amplicon length, fitted against mock communities of known composition, and report that these predictors explain 64.2% of observed amplification efficiency. Mean absolute bias under template calibration was 0.0088 for MarVer1, which has no mismatches to any mock species, against 0.036 for MiFishU, which does. They conclude that "primer choice therefore largely drives the observed metabarcoding output", and that the unexplained ~36% means bias cannot currently be corrected away — hence narrow, mismatch-free primer sets for quantitative work and a mock community on every run. The calibration reference matters too: "calibrating observed read proportions based on template DNA concentration is most appropriate as it isolates PCR amplification bias", which needs digital PCR on each mock constituent rather than a Qubit reading of total genomic DNA.

## Reference databases and the structure of their gaps

A barcode reference is a sequence, a taxon name and the chain of evidence connecting them to a vouchered specimen, and all three fail independently. The name may be a synonym, an unaccepted combination, or a taxon concept since split; the sequence may be a nuclear mitochondrial pseudogene (NUMT), a contaminant or a chimaera; the specimen may have been misidentified at the bench.

Keck, Couton and Altermatt (*Mol. Ecol. Resour.* 2023, 23:742) enumerate seven failure classes — taxonomic mislabelling, sequencing error, sequence conflict, taxonomic conflict, low taxonomic resolution, missing taxa, missing intraspecific variants — and quantify several. Citing Schoch et al. (2020), they report that in 2019 "83% of the described invertebrate taxa were missing from the NCBI Taxonomy", the same 83% for fungi, 62% for green plants, 32% for vertebrates and 1% for bacteria, cautioning that "these numbers are based only on the taxa already described". Resolution is as damaging as absence: "54% of the records labelled as animals are not identified at the species level in BOLD", and in a GenBank arthropod COI extract "45.8% of the sequences were not identified at the species level", with "47,762 species (51.6%) represented by only one single sequence". Names diverge too — 3.4% of species names and up to 10% of class names differ between BOLD and NCBI — so merging the two without harmonisation creates duplicate taxa that read as distinct detections.

Per-marker coverage is worse than per-taxon coverage, because a species with any barcode may lack the amplicon an assay reads. Claver et al. compiled 1,791 Northeast Atlantic and Mediterranean marine fish species and found COI records for 1,277 (70%), 12S for 1,067 and 16S for 1,047 (both about 60%), while "12S rRNA barcodes cover between 40% (*teleo*) and 48% (*MiFish*) of the species". In the Amazon basin, "the 324 species with 12S DNA reference sequences represent only 10% of the described fish species diversity".

Coverage is not missing at random: Keck et al. report that "gaps in reference databases of fish species increase towards the tropics" and that mislabelling "is thus more prevalent for taxonomically understudied groups". The bias runs with the ecological signal, so a global survey underestimates tropical relative to temperate richness for bibliographic reasons. An unassigned read is then uninformative between "novel taxon" and "known taxon with no reference", while an *assigned* read carries the database's errors — in the Claver et al. *teleo* dataset, erroneous *Istiophorus albicans* references absorbed 35% of reads before curation. Discarding unassigned reads as noise discards exactly the signal a survey in an undersampled region was commissioned to find.

## From reads to sequence variants

Demultiplexing assigns reads to samples by index or in-line tag and primer trimming removes the primer so that biological variation is not contaminated by the degenerate oligonucleotide pool. Leaving a degenerate primer in place creates ASVs differing only at ambiguous primer positions, and anchoring the trim (`^`) prevents internal spurious matches.

```bash
cutadapt -e 0.15 --no-indels --discard-untrimmed \
  -g "^GTCGGTAAAACTCGTGCCAGC" -G "^CATAGTGGGGTATCTAATCCCAGTTTG" \
  --minimum-length 80 \
  -o trimmed_R1.fastq.gz -p trimmed_R2.fastq.gz \
  raw_R1.fastq.gz raw_R2.fastq.gz
```

Tag jumping — reads carrying a tag combination that was never used, created when chimaeras form during post-ligation PCR or when T4 polymerase blunt-ending transfers a tag between semi-complementary single strands — places a species' reads in samples that never contained it, preferentially from high- to low-concentration samples. The Tagsteady study (bioRxiv 10.1101/2020.01.22.915009) quantifies it: libraries with post-ligation PCR had "on average 22.7% of total sequences carrying new combinations of used tags", blunt-ended pools with many single-stranded amplicons reached "76.99% (SD: 6.55)", and the protocol avoiding both steps left "an average of only 0.19% (SD: 0.13)". Unique dual twin tags make the jumps detectable; the rate is otherwise unmeasurable and lands as false positives in exactly the rare-species cells of the table.

Denoising replaces similarity clustering with a generative error model. DADA2 (Callahan et al., 2016, *Nat. Methods* 13:581) posits a rate λ<sub>ji</sub> at which a read with sequence *i* is produced from true sequence *j*, the product over aligned positions of a transition probability conditioned on the source base, the observed base and the quality score:

λ<sub>ji</sub> = Π<sub>l</sub> p(j(l) → i(l), q<sub>i</sub>(l))

Given a partition with centre *j* and read count n<sub>j</sub>, the expected count of *i* under error alone is n<sub>j</sub>λ<sub>ji</sub>, and the abundance p-value is the Poisson tail at or above the observed abundance a<sub>i</sub>, conditioned on *i* being seen at least once:

p<sub>A</sub>(j → i) = [1 − ρ<sub>pois</sub>(n<sub>j</sub>λ<sub>ji</sub>, 0)]<sup>−1</sup> Σ<sub>a ≥ a<sub>i</sub></sub> ρ<sub>pois</sub>(n<sub>j</sub>λ<sub>ji</sub>, a)

Division proceeds greedily: the sequence with the smallest Bonferroni-corrected p-value below OMEGA_A becomes a new partition centre, every unique sequence joins the partition most likely to have produced it, and division stops when all p-values exceed OMEGA_A. The 16 × 41 transition matrix is learned by `selfConsist`, which "alternates sample inference (conditional on the parameters of the error model) with parameter estimation" until the two agree. Two properties follow: a singleton has p<sub>A</sub> = 1 and can never found its own partition, so DADA2 cannot report a true variant seen once; and because λ depends on quality scores, binned quality encodings break the loess fit and need an explicit error-function override.

```r
library(dada2)
filt <- file.path("filt", basename(fnFs))
filterAndTrim(fnFs, filt, truncQ = 2, maxEE = 2, minLen = 80,
              rm.phix = TRUE, compress = TRUE, multithread = TRUE)
err  <- learnErrors(filt, multithread = TRUE, nbases = 1e8)  # selfConsist
dd   <- dada(filt, err = err, pool = "pseudo", multithread = TRUE)
seqtab <- makeSequenceTable(dd)
seqtab <- removeBimeraDenovo(seqtab, method = "consensus", multithread = TRUE)
# Pooled inference recovers variants that are singletons per sample but not
# per study; "pseudo" approximates full pooling at linear cost.
```

Chimaera removal follows denoising: `removeBimeraDenovo` asks whether each variant is reconstructible from a left fragment of one more-abundant parent and a right fragment of another, so chimaeras survive wherever one parent is rare.

## ASVs versus OTUs

Callahan, McMurdie and Holmes (2017, *ISME J.* 11:2639) argue that exact sequence variants should replace OTUs because ASVs "represent a biological reality that exists outside of the data being analyzed" and so "remain consistent into the indefinite future", whereas de novo OTU boundaries depend on the dataset they were defined in and closed-reference OTUs change whenever the reference does. They rank reusability above the resolution gain, and concede that "the same genome can contain multiple ASVs if there are multiple copies of the targeted genetic locus" and that ASVs carry "no guarantee of ecological coherence or even monophyly".

Schloss (2021, *mSphere* 6:e00191-21) turns that concession into the central objection. Across 20,427 genomes from 5,972 species in the rrnDB, averaged over genomes, there were 0.58 distinct ASVs per *rrn* copy for full-length 16S and 0.32, 0.25 and 0.27 for V3-V4, V4 and V4-V5, and collapsing 95% of seven-copy species into one OTU required a 5.25% threshold. He concludes that "the significant risk of artificially splitting genomes into separate clusters is too high to warrant their use", since "individual bacteria are defined at the cellular or chromosomal level and not at the gene level", and accepts the cost: at 3%, 27.4% of full-length OTUs contained multiple species against 4.1% of unclustered ASVs.

Both positions hold within their scope, and the scope is the marker's copy-number behaviour. Multi-copy nuclear rRNA with intragenomic heterogeneity — 16S in bacteria, 18S and ITS in eukaryotes — splits genomes into several ASVs and inflates apparent richness. Animal mitochondrial markers do not, except where heteroplasmy or NUMTs intervene, which is why COI metabarcoding frequently denoises and then clusters at 97% rather than choosing: error removal and haplotype collapse are separate operations. Antich et al. (2021, *BMC Bioinformatics* 22:177) argue that for COI they answer different questions, denoising serving metaphylogeography and clustering richness. Reporting ASV counts as species richness for a multi-copy marker overstates diversity in proportion to copy-number variation across the community.

## Taxonomic assignment and the threshold problem

Similarity search with a lowest-common-ancestor rule (`vsearch` or BLAST, then the LCA of hits within some identity window of the best) degrades to high-rank assignments rather than confident errors when the reference is absent. Naive Bayes k-mer classifiers (RDP, QIIME 2's `classify-sklearn`) and SINTAX give a per-rank confidence score and are fast, but that confidence is calibrated against the reference's composition and is overconfident when the query's clade is missing. Phylogenetic placement (EPA-ng, pplacer, APPLES) puts the query on a fixed reference tree and reports a likelihood distribution over branches, the only one of the three that degrades gracefully to "somewhere in this clade" with a defensible uncertainty.

The identity threshold is the dominant free parameter and is not transferable across taxa: 97% COI identity may span congeners in one insect family and sit within a species in another. One threshold across a dataset applies a taxon-dependent error, and taxon-specific thresholds require the reference density undersampled clades lack.

The honest framing is out-of-distribution detection: can a classifier say "I do not know"? Fujisawa and Imai (bioRxiv 2025.10.19.683333) evaluate this on BOLD COI data, splitting species into in-distribution (≥15 specimens) and out-of-distribution sets across 20 insect genera and 34,408 sequences, 17% of them OOD. In-distribution identification is close to solved — 0.97 accuracy for a CNN, 0.971 and 0.973 for K2P-distance and BLAST 1-nearest-neighbour at 650 bp — but at a 95% threshold the OOD false negative rate was 0.128, 0.105 and 0.101 respectively, rising to 0.242, 0.272 and 0.270 with 2% simulated sequencing noise. The ceiling is information, not method: 6.1% of OOD specimens at 650 bp and 16.1% at 150 bp had zero genetic distance from some in-distribution sequence. Their Discussion propagates this — "assuming that the current proportion (17%) of bulk specimens is of the OOD type, up to ~3% of the total specimens may be misidentified as referenced species".

Barcode-specific sequence models outperform general DNA foundation models here. BarcodeBERT (Millan Arias et al., arXiv:2311.02401), pretrained by masked language modelling on 893,744 invertebrate barcodes with non-overlapping 4-mer tokenisation, matches BLAST's 99.7% species accuracy on seen species while 55× faster, and reaches 78.5% genus-level 1-NN accuracy on unseen species against BLAST's 83.9% and DNABERT's 48.1% — the gap between barcode-pretrained and genome-pretrained models exceeding the gap between architectures. BarcodeMamba (arXiv:2412.11084) and BarcodeMAE (arXiv:2502.18405) extend the line to state-space backbones and to masking schemes that avoid exposing the encoder to `[MASK]` tokens absent at inference. BarcodeBERT's authors name the limitation: trained on Canadian invertebrates, "its training data may have taxonomic and geographical biases".

Evaluating these models is a leakage problem of the kind developed in Ch. 14. Reference libraries hold many near-identical barcodes of one species from one collecting event, so a random sequence-level split puts near-duplicates on both sides and measures memorisation. The split must sit at the level of the novelty claimed, as the BarcodeBERT partitions do by holding out rare species entirely.

## A reproducible pipeline

Marker-specific processing with shared QC makes the workflow a natural DSL2 composition (Ch. 18 for the engine and provenance conventions).

```nextflow
nextflow.enable.dsl = 2

params.markers = ['tele02': [f: 'AAACTCGTGCCAGCCACC',  r: 'GGGTATCTAATCCCAGTTTG',
                             db: 'midori2_srna_12s.fa', min: 140, max: 200],
                  'fwhF2' : [f: 'GGDACWGGWTGAACWGTWTAYCCHCC', r: 'GTRATWGCHCCDGCTARWACWGG',
                             db: 'bold_coi_313.fa',     min: 180, max: 230]]

process TRIM {
    tag "${sample}:${marker}"
    input:  tuple val(sample), val(marker), val(p), path(r1), path(r2)
    output: tuple val(sample), val(marker), path("t_1.fq.gz"), path("t_2.fq.gz")
    script:
    """
    cutadapt -e 0.15 --no-indels --discard-untrimmed \
      -g "^${p.f}" -G "^${p.r}" --minimum-length 80 -j ${task.cpus} \
      -o t_1.fq.gz -p t_2.fq.gz ${r1} ${r2}
    """
}

process DENOISE {
    tag "${marker}"
    input:  tuple val(marker), val(p), path(reads)
    output: tuple val(marker), val(p), path("asv.fa"), path("asv_table.tsv")
    script:
    """
    dada2_denoise.R --reads . --min ${p.min} --max ${p.max} \
                    --out-fasta asv.fa --out-table asv_table.tsv
    """
}

process ASSIGN {
    tag "${marker}"
    input:  tuple val(marker), val(p), path(asv), path(table)
    output: tuple val(marker), path("assignments.tsv"), path(table)
    script:
    """
    vsearch --usearch_global ${asv} --db ${p.db} --id 0.90 \
            --maxaccepts 100 --maxrejects 100 --top_hits_only \
            --blast6out hits.tsv --threads ${task.cpus}
    lca.py --hits hits.tsv --min-identity 0.97 --window 0.01 \
           --out assignments.tsv
    """
}

workflow {
    reads = Channel.fromFilePairs(params.reads)
    jobs  = reads.combine(Channel.from(params.markers.entrySet()))
                 .map { s, fq, e -> tuple(s, e.key, e.value, fq[0], fq[1]) }
    trimmed = TRIM(jobs)
    DENOISE(trimmed.map { s, m, a, b -> tuple(m, params.markers[m], [a, b]) }
                   .groupTuple(by: 0)
                   .map { m, p, f -> tuple(m, p[0], f.flatten()) })
        | ASSIGN
}
```

## Multi-scale occupancy: the model

Naive occupancy — the fraction of sites with at least one detection — is biased downward by exactly the probability of missing an occupied site, and the bias propagates into everything computed from it: occupancy-environment regressions attenuate toward zero, trends confound real change with changes in detectability, and species comparisons rank detectability as much as abundance (Ch. 554).

The single-season formulation of MacKenzie et al. (2002, *Ecology* 83:2248) has a latent indicator z<sub>i</sub> ~ Bernoulli(ψ<sub>i</sub>) and detections y<sub>ik</sub> | z<sub>i</sub> ~ Bernoulli(z<sub>i</sub> p<sub>ik</sub>) over K visits. eDNA has an extra level, because a water sample is itself a sample of the DNA at the site and the PCR a sample of the sample. The multi-scale version (Schmidt et al., 2013, *Methods Ecol. Evol.* 4:646; Dorazio and Erickson, 2018, *Mol. Ecol. Resour.* 18:368) nests three Bernoulli trials:

z<sub>i</sub> ~ Bernoulli(ψ<sub>i</sub>),  a<sub>ij</sub> | z<sub>i</sub> ~ Bernoulli(z<sub>i</sub> θ<sub>ij</sub>),  y<sub>ijk</sub> | a<sub>ij</sub> ~ Bernoulli(a<sub>ij</sub> p<sub>ijk</sub>)

with ψ the site occupancy probability, θ the probability that a sample from an occupied site captures the target's DNA, and p the per-replicate detection probability. Each takes a linear predictor on the logit scale: x<sub>i</sub><sup>⊤</sup>β on site covariates, w<sub>ij</sub><sup>⊤</sup>α on sample covariates such as filtered volume, v<sub>ijk</sub><sup>⊤</sup>γ on replicate covariates such as inhibition. The three map to the physical chain above: ψ to presence, θ to shedding, transport, capture and extraction, p to amplification, sequencing and assignment.

The likelihood marginalises the latent indicators. Writing y<sub>ij</sub> = Σ<sub>k</sub> y<sub>ijk</sub> for the count of positive replicates out of K<sub>ij</sub>, a sample contributes

P(y<sub>ij</sub> | z<sub>i</sub> = 1) = θ<sub>ij</sub> p<sub>ij</sub><sup>y<sub>ij</sub></sup>(1 − p<sub>ij</sub>)<sup>K<sub>ij</sub> − y<sub>ij</sub></sup> + (1 − θ<sub>ij</sub>) 1{y<sub>ij</sub> = 0}

and P(y<sub>ij</sub> | z<sub>i</sub> = 0) = 1{y<sub>ij</sub> = 0}, so the site likelihood is

L<sub>i</sub> = ψ<sub>i</sub> Π<sub>j</sub> P(y<sub>ij</sub> | z<sub>i</sub> = 1) + (1 − ψ<sub>i</sub>) 1{all y<sub>ij</sub> = 0}

This expression is the argument for replication. A site with one sample cannot separate θ from ψ, and a sample with one PCR cannot separate p from θ, because the mixture collapses to a product depending only on ψθ or θp. Replication at a level makes that level's parameter identifiable, and replication at an upper level reduces the posterior contribution of noise at that level *and all levels below it* — so biological replicates buy more than PCR replicates, and both buy more than depth. Fukaya and Hasebe's aquatic-insect study (bioRxiv 2025.01.09.632116) prices this at fixed effort: two replicates of 400 ml filtered at 40k reads each were predicted to detect 52.6 species per site against 46.4 for one replicate of 800 ml at 80k reads.

## Fitting the model

The marginal likelihood is differentiable in (β, α, γ) and small enough to fit by direct maximisation with automatic differentiation; the Hessian at the optimum gives asymptotic standard errors on the logit scale. Ragged designs are handled by padding to the maximum number of samples per site and masking.

```python
import jax
import jax.numpy as jnp
from jax.scipy.special import expit, logsumexp
from jax.scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
NEG_INF = -1e30


def unpack(params, d_psi, d_theta, d_p):
    i, j = d_psi, d_psi + d_theta
    return params[:i], params[i:j], params[j:j + d_p]


def site_loglik(beta, alpha, gamma, X, W, V, y, K, mask):
    """Marginal log-likelihood per site for the three-level occupancy model.

    X    (n, d_psi)       site covariates
    W    (n, M, d_theta)  sample covariates, rows padded where mask == 0
    V    (n, M, d_p)      replicate covariates, aggregated to the sample
    y    (n, M)           positive PCR replicates
    K    (n, M)           PCR replicates attempted
    mask (n, M)           1 where the sample exists
    """
    logit_psi = X @ beta
    log_psi = jax.nn.log_sigmoid(logit_psi)
    log_1mpsi = jax.nn.log_sigmoid(-logit_psi)

    logit_theta = jnp.einsum("nmd,d->nm", W, alpha)
    logit_p = jnp.einsum("nmd,d->nm", V, gamma)

    # log P(y_ij | a_ij = 1, z_i = 1), binomial kernel without the coefficient
    log_detect = (jax.nn.log_sigmoid(logit_theta)
                  + y * jax.nn.log_sigmoid(logit_p)
                  + (K - y) * jax.nn.log_sigmoid(-logit_p))
    # log P(y_ij | a_ij = 0): the sample held no DNA, so only y == 0 is possible
    log_miss = jnp.where(y == 0, jax.nn.log_sigmoid(-logit_theta), NEG_INF)

    per_sample = jnp.logaddexp(log_detect, log_miss) * mask
    log_p_occ = per_sample.sum(axis=1)

    any_detect = (y * mask).sum(axis=1) > 0
    log_p_unocc = jnp.where(any_detect, NEG_INF, 0.0)

    return jnp.logaddexp(log_psi + log_p_occ, log_1mpsi + log_p_unocc)


def make_objective(X, W, V, y, K, mask):
    d_psi, d_theta, d_p = X.shape[1], W.shape[2], V.shape[2]

    def nll(params):
        beta, alpha, gamma = unpack(params, d_psi, d_theta, d_p)
        return -site_loglik(beta, alpha, gamma, X, W, V, y, K, mask).sum()

    return nll, (d_psi, d_theta, d_p)


def simulate(key, n=200, M=4, K=8, beta=(-0.4, 1.3), alpha=(0.1, 0.9),
             gamma=(-0.7,)):
    """Sites with one environmental covariate; samples with one volume
    covariate; a constant per-replicate detection probability."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    env = jax.random.normal(k1, (n,))
    X = jnp.stack([jnp.ones(n), env], axis=1)
    vol = jax.random.normal(k2, (n, M))
    W = jnp.stack([jnp.ones((n, M)), vol], axis=2)
    V = jnp.ones((n, M, 1))

    psi = expit(X @ jnp.asarray(beta))
    theta = expit(jnp.einsum("nmd,d->nm", W, jnp.asarray(alpha)))
    p = expit(jnp.einsum("nmd,d->nm", V, jnp.asarray(gamma)))

    z = jax.random.bernoulli(k3, psi)
    a = jax.random.bernoulli(k4, theta * z[:, None])
    y = jax.random.binomial(k5, K, p * a).astype(jnp.float64)
    return X, W, V, y, jnp.full((n, M), float(K)), jnp.ones((n, M)), psi, z


X, W, V, y, K, mask, psi_true, z_true = simulate(jax.random.PRNGKey(0))
nll, dims = make_objective(X, W, V, y, K, mask)

init = jnp.zeros(sum(dims))
fit = minimize(nll, init, method="BFGS")
beta_hat, alpha_hat, gamma_hat = unpack(fit.x, *dims)

se = jnp.sqrt(jnp.diag(jnp.linalg.inv(jax.hessian(nll)(fit.x))))
print("beta  (psi)  ", beta_hat, "+/-", se[:dims[0]])
print("alpha (theta)", alpha_hat, "+/-", se[dims[0]:dims[0] + dims[1]])
print("gamma (p)    ", gamma_hat, "+/-", se[dims[0] + dims[1]:])

naive = ((y * mask).sum(axis=1) > 0).mean()
print("naive occupancy", naive,
      "| model-based", expit(X @ beta_hat).mean(),
      "| truth", z_true.mean())
```

Conditional occupancy at undetected sites follows from Bayes' rule and is what a manager needs — the posterior probability that a site with no detection is occupied,

P(z<sub>i</sub> = 1 | y<sub>i</sub> = 0) = ψ<sub>i</sub> Π<sub>j</sub>[θ<sub>ij</sub>(1 − p<sub>ij</sub>)<sup>K<sub>ij</sub></sup> + (1 − θ<sub>ij</sub>)] / L<sub>i</sub>

which is the exponent of `log_psi + log_p_occ` minus the site log-likelihood at the all-zero sites. Software fitting this class: `eDNAoccupancy` and `msocc` for single-species multi-scale models, `unmarked` for maximum-likelihood single-season and `spOccupancy` (Doser et al., arXiv:2111.12163) for spatial and multi-species formulations, `occumb` for the multinomial read-count variant, and hand-written Stan, JAGS or NIMBLE wherever the design departs from what a package assumes.

That multinomial variant replaces the Bernoulli observation submodel with read counts. Fukaya et al. (2022, *Methods Ecol. Evol.* 13:183) model y<sub>jk</sub> ~ Multinomial(N<sub>jk</sub>, π<sub>jk</sub>) with π<sub>ijk</sub> ∝ u<sub>ijk</sub> r<sub>ijk</sub>, where u<sub>ijk</sub> ~ Bernoulli(z<sub>ij</sub>θ<sub>ijk</sub>) indicates the species' sequence being in the library and r<sub>ijk</sub> ~ Gamma(φ<sub>ijk</sub>, 1) carries its relative dominance. This avoids the ad-hoc read-count cutoff binary models require and makes primer bias estimable: regressing log φ on primer–template mismatch count recovers a negative effect, primer bias measured inside the occupancy model rather than assumed away. eDNAPlus (Diana et al., arXiv:2211.12213) models log biomass as a matrix-normal field over sites and species, with sample-level collection, PCR-level amplification, species-specific efficiencies, the normalisation offsets from volume aliquoting, and spike-in internal standards. Its identifiability analysis states the limit: baseline biomass β<sub>0</sub><sup>s</sup>, baseline collection rate η<sup>s</sup> and baseline amplification rate λ<sup>s</sup> are mutually confounded, so "we cannot infer the amount of available biomass separately from the collection rate" and "comparisons of absolute amount of biomass across species are not meaningful".

## False positives, and why they are harder than false negatives

Contamination, tag jumping and misassignment break the assumption that a detection implies presence somewhere up the chain, and break it hardest at low occupancy, where a small absolute false-positive rate dominates a small absolute number of true detections — precisely the regime of rare and invasive species where eDNA is most often deployed.

Admitting false positives means adding θ<sub>10</sub>, the probability of DNA in a sample from an unoccupied site, and p<sub>10</sub>, the probability of a positive replicate from a sample with no target DNA. Griffin et al. (2020, *J. R. Stat. Soc. C* 69:377) write the hierarchy as z<sub>s</sub> ~ Bernoulli(ψ<sub>s</sub>), w<sub>sm</sub> | z<sub>s</sub> ~ Bernoulli(θ<sub>11s</sub> or θ<sub>10s</sub>), y<sub>sm</sub> | w<sub>sm</sub> ~ Binomial(K, p<sub>11s</sub> or p<sub>10s</sub>). The marginal for y<sub>sm</sub> is a two-component mixture and the model "is only locally identifiable since there are four equally supported solutions" — the true-positive and false-positive labels can swap independently at each stage. Confirmed presences reduce this to two, and resolve it entirely only with an ordering constraint: Griffin et al. impose an informative prior placing low probability on p<sub>11</sub> < p<sub>10</sub>, while Guillera-Arroita et al. (2017, *Methods Ecol. Evol.* 8:1081) take the constraint from laboratory calibration. Either way the false-positive rate is not identified by field data alone, and a model reporting one without an external anchor has reported its prior; the same parameter recurs in surveys scored by acoustic classifiers (Ch. 547). On great crested newt data, Griffin et al. estimate the Stage 1 false-positive probability at three times the Stage 2 value (posterior means 0.15 against 0.05), consistent with field and extraction contamination exceeding PCR contamination.

This is why controls belong in the likelihood rather than in a quality gate. Field, extraction and no-template PCR blanks are samples with known z = 0 and a positive control one with known presence; in the eDNAPlus formulation they enter as additional samples with the relevant latent indicators fixed, and spike-ins as species with known v<sub>im</sub>, identifying the per-PCR pipeline effect shared across species. Thresholding on a multiple of a species' maximum read count in the blanks substitutes an arbitrary quantity for an estimated one, and per-ASV read subtraction is worse, being a non-linear operation on a compositional table.

## Biodiversity metrics at scale

Observed richness increases with effort and cannot be compared between samples of unequal effort. Non-parametric estimators extrapolate from the rare-species tail: Chao1 adds f<sub>1</sub><sup>2</sup>/(2f<sub>2</sub>) to the observed count, ACE uses the full low-abundance spectrum. Both are lower bounds resting on an unstable foundation, because the singleton count is whatever the denoising threshold left behind — DADA2 cannot emit per-sample singletons at all, so Chao1 on an ASV table estimates a property of OMEGA_A as much as of the community.

Hill numbers resolve richness, Shannon and Simpson into one family indexed by a sensitivity parameter *q*:

<sup>q</sup>D = (Σ<sub>i</sub> p<sub>i</sub><sup>q</sup>)<sup>1/(1−q)</sup>

with <sup>0</sup>D richness, <sup>1</sup>D the exponential of Shannon entropy, <sup>2</sup>D the inverse Simpson concentration (Chao et al., 2014, *Ecol. Monogr.* 84:45). All are in units of species and so comparable along *q*, and increasing *q* downweights rare taxa — for metabarcoding, exactly the cells most affected by contamination, tag jumping and denoising thresholds. Reporting the profile over *q* exposes whether a result depends on the rare tail. Standardisation should then be by sample coverage, the proportion of reads in the community belonging to species represented in the sample, rather than by sample size: rarefying to equal coverage compares assemblages at equal completeness, whereas rarefying to equal reads compares a rich assemblage at low completeness against a poor one at high completeness (Chao and Jost, 2012, *Ecology* 93:2533; `iNEXT`, Hsieh et al., 2016, *Methods Ecol. Evol.* 7:1451).

```python
import numpy as np


def hill(counts, q):
    """Hill number of order q from a count vector; q == 1 by continuity."""
    x = np.asarray(counts, dtype=float)
    p = x[x > 0] / x.sum()
    if np.isclose(q, 1.0):
        return float(np.exp(-(p * np.log(p)).sum()))
    return float((p ** q).sum() ** (1.0 / (1.0 - q)))


def coverage(counts):
    """Good-Turing sample coverage with the Chao correction."""
    x = np.asarray(counts, dtype=float)
    n = x.sum()
    f1, f2 = float((x == 1).sum()), float((x == 2).sum())
    if f1 == 0:
        return 1.0
    denom = (n - 1.0) * f1 + 2.0 * f2
    return 1.0 - (f1 / n) * ((n - 1.0) * f1 / denom if denom > 0 else 1.0)


def chao1(counts):
    x = np.asarray(counts, dtype=float)
    s_obs = float((x > 0).sum())
    f1, f2 = float((x == 1).sum()), float((x == 2).sum())
    if f2 > 0:
        return s_obs + f1 * f1 / (2.0 * f2)
    return s_obs + f1 * (f1 - 1.0) / 2.0  # bias-corrected form when f2 == 0
```

Beta diversity splits on the same choice. Presence–absence dissimilarities (Jaccard, Sørensen) weight a 1-read and a 100,000-read detection equally, so they are maximally sensitive to the contamination and threshold decisions governing whether a rare taxon appears at all; abundance-weighted dissimilarities (Bray-Curtis, Horn) are dominated by the taxa carrying most reads, which is to say by those whose primer efficiency is highest. The two choices on one table routinely disagree about which gradient structures the community, and neither is wrong: one answers a question about composition, the other about primer-weighted abundance. Read counts are also compositional — depth is set by the instrument, not the sample — so any statistic treating counts as absolute abundance is reading an arbitrary normalisation (Ch. 12), and the log-ratio transforms that follow need structural zeros handled, which in a sparse amplicon table is most of the matrix.

## Is a read count an abundance?

The published evidence does not settle this. Lamb et al. (2019, *Mol. Ecol.* 28:420) meta-analysed 22 studies relating read counts to known input and report a pooled slope of 0.52 ± 0.34 (*p* < 0.01) with I² = 88.5% — a relationship that exists, is far from proportional, and is heterogeneous enough that no single study's calibration transfers; none of their moderators (platform, species count, starting material) explained the variance. They conclude that metabarcoding "possesses some quantitative ability" but "would advise against count-based inferences without a priori knowledge of the community being assessed".

Work since has hardened the position that reads are semi-quantitative within a species and not comparable between species. A study of 20 experimental lakes (bioRxiv 2025.01.22.634322) fits a zero-inflated beta-binomial to eDNA against ordinal fisheries abundance categories and concludes that metabarcoding "can be used semi-quantitatively to distinguish between sites" where a species is rare versus abundant — but the input was ordinal categories, not counts, and eDNA signal appeared in lakes where gillnet surveys recorded absence. Between species, the eDNAPlus identifiability result forbids the comparison outright. Junger et al. (bioRxiv 2026.12.15.774237) give the operational version: differences in primer affinity, amplification efficiency, gene copy number, extraction efficiency and depth mean "uncalibrated relative read abundances do not necessarily correspond to relative organism abundances", and the quantitative claims in their own case studies rest on targeted droplet digital PCR.

Even a calibrated read count is a count of DNA, and the mapping from DNA to organisms is itself biology. The German year-long time series of Macher et al. (bioRxiv 2026.02.12.705487) detected over 1,000 species across the tree of life, found read proportions far more strongly associated with abiotic variables than richness was, and attributes winter peaks in burbot and northern pike eDNA to spawning, "consistent with increased DNA release during reproduction rather than biomass changes". A read count tracks shedding, and shedding tracks behaviour.

## What eDNA is not measuring

Persistence and transport set the spatial and temporal support of a detection, and that support rarely matches the support the question assumes. In connected mesocosms, Morgado-Gamero et al. (*Mol. Ecol. Resour.* 2025, 10.1111/1755-0998.70028) estimate *Daphnia* eDNA decay constants of 0.013 ± 0.003 h⁻¹ for COI against eRNA constants of 1.473 ± 0.148 h⁻¹, with eDNA predicted to stay above a 0.15 copies µL⁻¹ detection limit for 34.1 ± 7.56 days and eRNA for 6 ± 1 h. A positive eDNA detection in flowing water is therefore a statement about an unknown upstream catchment over an unknown preceding month; attaching it to the coordinates of the sampling point is a modelling assumption, and the sampling point is usually chosen by road access.

That mismatch is a design problem rather than a statistical one. Occupancy models assume a design: sites defined before sampling, samples that are exchangeable replicates of the site, replicates that are exchangeable replicates of the sample. Real surveys are laid out at bridges, at gauging stations and at whatever a boat could reach in a day; samples from one site are often drawn from one cast at one time and so share their shedding, transport and degradation conditions completely; and PCR replicates are frequently pooled before sequencing to save library cost, destroying the replication the model needs to identify p. Fitting a three-level model to such data returns parameters that decompose whatever variance the design happened to leave at each level, labelled with the names of processes it did not isolate. Checking that the design can identify what the model claims to estimate — that samples vary in something other than pipetting, that replicates were sequenced separately, that controls were carried through every stage and retained as data — determines whether the fitted ψ means anything, and it happens before the first bottle is filled.

## Conservation genomics beyond detection

Detection says nothing about whether a population will persist. That question is about within-population genetic variation, and it requires genotypes from individuals, not pooled environmental amplicons.

Genome-wide heterozygosity is the first summary and the least informative alone: it integrates over the whole demographic history and is comparable across populations only within a species, since mutation rate, assembly quality and variant-calling pipeline all shift it. Runs of homozygosity carry the temporal structure heterozygosity lacks. A ROH is a tract homozygous because both copies descend from one recent ancestor, and its expected length is inversely proportional to the generations since that ancestor — recombination breaks an identical-by-descent tract at roughly 1/(2g) Morgans per generation — so the length spectrum resolves recent from ancient inbreeding. F<sub>ROH</sub>, the fraction of the autosome in ROH above a length threshold, is the operational inbreeding coefficient, and unlike a pedigree coefficient it captures ancestral as well as recent consanguinity.

```bash
# ROH calling. The window parameters matter more than the length threshold:
# too small a window and SNP-array gaps create false ROH, too large and short
# tracts are missed. --homozyg-kb sets the minimum tract length in kb.
plink --bfile population --homozyg \
      --homozyg-snp 50 --homozyg-kb 500 --homozyg-density 50 \
      --homozyg-window-snp 50 --homozyg-window-het 1 \
      --homozyg-window-missing 5 --homozyg-gap 1000 \
      --out population_roh
```

A 2025 systematic review and meta-analysis, "Runs of Homozygosity Predict Inbreeding Depression Across Taxa" (PMID 42677385), is the current evidence on whether F<sub>ROH</sub> predicts fitness: across 62 effect sizes from 23 studies it reports a significant negative association with fitness (Fisher's z = −0.103, *r* = −0.10, *p* < 0.0001), with I² near 99% and the strongest signal in survival traits (*r* = −0.217). Its result on length classes cuts against the practice of restricting to long tracts: studies using only ROH ≥ 1 Mb detected weaker inbreeding depression (*r* = −0.078) than those including shorter segments (*r* = −0.181, *p* = 0.008), read as evidence that "cumulative genetic load across the genome, including shorter segments" matters. The sample behind that contrast is small and the authors say so.

Genetic load — the fitness cost of segregating deleterious alleles — is the mechanism, and its management implications run counter to intuition. Recessive deleterious alleles hide in heterozygotes in a large population; as it contracts they are exposed as homozygotes, which is inbreeding depression, but exposure is also what lets selection remove them. A long-small population may therefore have purged much of its recessive load and tolerate inbreeding that would be lethal in a recently bottlenecked population of the same size. Purging is not reliable: it works on highly recessive, strongly deleterious variants and is ineffective against the mildly deleterious variants that drift fixes, so a long-small population can have low segregating load and high fixed load. Estimating load requires annotating variants by predicted effect and weighting by dominance, and dominance coefficients are almost never known for the species in question, so load estimates are ordinal comparisons at best. Genetic rescue by translocation (Ch. 562) carries an asymmetry: the benefit of masking recessives is immediate, while the cost of introgressed deleterious variation appears generations later.

Conservation units are where genomics meets statute. Evolutionarily significant units, designatable units, distinct population segments and management units are statutory categories with discontinuous consequences applied to continuous data: reciprocal monophyly at mitochondrial loci answers a different question from an F<sub>ST</sub> threshold on nuclear markers, and both differ from demographic independence, which is what management usually means. Genomic data has worsened the problem by resolving structure at every scale examined, so the number of units is a function of marker count and clustering threshold, and the boundary is a policy choice presented as a result.

## Genetic diversity indicators in policy

Target 4 of the Kunming-Montreal Global Biodiversity Framework commits parties to maintaining genetic diversity, and headline indicator A.4 operationalises it as the proportion of populations within species with an effective population size greater than 500 — the threshold for retaining adaptive potential, against the Ne > 50 short-term threshold for avoiding acute inbreeding depression. Mastretta-Yanes et al. (2024, *Ecol. Lett.* 27:e14461) evaluated it and two complementary indicators across 919 taxa and 5,271 populations in nine countries, and the methodological content is in how Ne is obtained. Genetic Ne estimates are rare, so census size Nc is converted with "a conservative ratio of 0.1 (i.e., Ne being equivalent to 10% of Nc)", justified as "a conservative minimum threshold covering 95% of plants and 77% of animal species", with sensitivity tests at 0.2 and 0.3 showing "only small changes". The indicator is therefore computable from population counts alone — by design, so that countries without sequencing capacity can report it — at the cost of measuring census size filtered through a constant rather than the coalescent rate Ne denotes (Ch. 97). The populations-maintained indicator is extant populations divided by extant plus extinct; the DNA-based monitoring indicator counts species with genetic data from two or more time periods.

The results are the argument for the indicators. Of 4,589 populations with Ne data, 84% were below 500; of 568 taxa, 58% had all populations below the threshold; among 1,615 populations with point estimates, 57% had Ne below 50. Of 518 taxa with populations-maintained values, 41% had lost at least one population in ten. Values were low in some Least Concern and Near Threatened taxa, so "the loss of genetic diversity shown by these indicators would go unnoticed by other biodiversity assessments". The stated limitations are equally pointed: extinct-population counts were unknown for 43% of taxa, so "we could be underestimating population loss"; an indicator from a subset of a species' populations "is an imperfect summary"; and where populations are delimited by genetic clustering, "assessments of genetic clusters should consider whether genetic differences are due to recent bottleneck effects", which would inflate the population count and deflate the indicator at once.

The gap between what eDNA measures and what these indicators require is structural. A 170 bp amplicon from pooled environmental template cannot yield heterozygosity, ROH or Ne. eDNA can tell a party which species are present across more sites and more often than any field programme it could afford — Macher et al. report €229 per multi-taxon sample against roughly six times that for equivalent conventional monitoring, and a 2.4-fold increase in reported invertebrate species over the restoration baseline — and that is a contribution to the occurrence and composition variables, not the genetic ones. Indicator A.4 will be reported from census counts and a 0.1 ratio for the foreseeable future, and the species whose populations it flags will have been located, if at all, by the detection machinery of the preceding sections, with all of its conditional probabilities below one.
