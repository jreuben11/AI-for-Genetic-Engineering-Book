# Chapter 89 - Mining Metagenomes for Engineering Parts

- [CRISPR effector discovery](#crispr-effector-discovery)
  - [The genomic-context signal](#the-genomic-context-signal)
  - [From locus to candidate effector](#from-locus-to-candidate-effector)
  - [Compact effectors](#compact-effectors)
  - [The validation gap](#the-validation-gap)
- [Robust enzymes from environment-conditioned search](#robust-enzymes-from-environment-conditioned-search)
- [Phage and anti-phage systems](#phage-and-anti-phage-systems)
  - [Defence islands as the search signal](#defence-islands-as-the-search-signal)
  - [Learned alternatives and what they add](#learned-alternatives-and-what-they-add)
  - [Anti-CRISPR proteins](#anti-crispr-proteins)
- [Biosynthetic gene cluster detection](#biosynthetic-gene-cluster-detection)
  - [Rule-based detection](#rule-based-detection)
  - [Learned detection](#learned-detection)
  - [Clustering and scale](#clustering-and-scale)
- [Structure-based mining at metagenome scale](#structure-based-mining-at-metagenome-scale)

A mining campaign is judged by one number: the fraction of ordered candidates that work in the assay. Doron et al. filtered 14,083 protein families across more than 45,000 bacterial and archaeal genomes down to 335 candidate families, then 41 candidate systems, then 28 with broad phylogenetic distribution, cloned 61 representative instances, and found that 9 of the 26 systems successfully tested (35%) protected against at least one phage (*Science* 2018, 359:eaar4120), compared with three of six known systems used as positive controls in the same assay. Gussow et al. ranked 1,546,505 candidate anti-CRISPR proteins, reported 2,500 candidate families covering 16,919 putative proteins, synthesised 29 genes, cloned 23, and obtained four active inhibitors of type I-C CRISPR-Cas, two of which were new (*Nat. Commun.* 2020, doi:10.1038/s41467-020-17652-0). These rates (tens of percent for a well-chosen genomic-context signal, under ten percent for a learned ranking over a near-unconstrained search space) set the scale against which any new method has to be read.

The asymmetry that shapes every design decision here is that corpus-scale computation is cheap and wet-lab validation is not. A structural search over hundreds of millions of predicted models runs overnight; synthesising, cloning, expressing and assaying one candidate costs days of bench time and a non-trivial reagent budget, and the budget is typically ten to a hundred constructs. The useful figure of merit is therefore precision at the top of the ranked list, not AUROC over the whole corpus, and a method that improves AUROC while leaving precision at a few percent has not improved the campaign. Mordret et al. state the problem plainly for defence-system prediction: "A common limitation of all approaches evaluated is the precision which remains very low. This hinders the speed of discovery of novel systems which still requires manual curation" (Mordret et al., 2025, bioRxiv 2025.01.08.631966).

Reported recall is also the quantity most easily inflated. A classifier trained on known parts and evaluated on a random split of the same families measures interpolation within characterised space, which is not the task. Mordret et al. handled this by partitioning the 137 defence-system types identified by DefenseFinder into disjoint train, validation and test sets so that all protein families of a given system land in one partition; the measured consequence is visible in their performance figures below. Homology-aware splitting, and the general accounting of what a benchmark number means when train and test share ancestry, is Ch. 14.

## CRISPR effector discovery

### The genomic-context signal

A CRISPR-Cas locus has two modules with very different detectability. The adaptation module (*cas1* and *cas2*, which capture new spacers) is conserved across types and recognisable by profile search; so is the CRISPR array itself, a run of near-identical direct repeats of 23-50 bp separated by unique spacers of comparable length. The interference module, the effector nuclease that is the actual engineering part, is the divergent component. The signal that makes discovery tractable is the conjunction: an uncharacterised large protein adjacent to a CRISPR array, with or without a nearby adaptation module, is a candidate effector regardless of whether its sequence resembles anything known.

Array detection is therefore the entry point, and it is a periodicity problem rather than a homology problem. PILER-CR (Edgar, *BMC Bioinformatics* 2007, 8:18) and CRT, whose reimplementation MinCED is the tool most pipelines actually invoke (Bland et al., *BMC Bioinformatics* 2007, 8:209), both seed on short exact repeats and then extend; CRISPRCasFinder adds repeat-family classification and *cas* gene annotation. The failure mode is tandem and interspersed repeats that are not CRISPR arrays (rRNA operons, VNTRs, transposon ends), which is why spacer-length regularity and spacer uniqueness carry as much weight as repeat conservation.

```rust
//! CRISPR array detection on a contig: exact-seed chaining, then repeat extension.
use std::collections::HashMap;

const SEED: usize = 16;          // exact seed expected to fall inside the repeat
const MIN_PERIOD: usize = 44;    // repeat + spacer, lower bound
const MAX_PERIOD: usize = 110;   // repeat + spacer, upper bound
const PERIOD_TOL: usize = 8;     // allowed drift between consecutive periods
const MIN_REPEATS: usize = 3;
const MAX_REPEAT_LEN: usize = 50;
const MIN_SPACER: usize = 15;
const MAX_SPACER: usize = 60;

#[derive(Debug)]
pub struct Array {
    pub starts: Vec<usize>,
    pub repeat_len: usize,
    pub consensus: String,
}

impl Array {
    pub fn spacers<'a>(&self, seq: &'a [u8]) -> Vec<&'a [u8]> {
        self.starts
            .windows(2)
            .map(|w| &seq[w[0] + self.repeat_len..w[1]])
            .collect()
    }
}

/// A column is conserved if the plurality base covers all copies but at most n/4 of them.
fn consensus_base(seq: &[u8], starts: &[usize], off: isize) -> Option<u8> {
    let mut counts = [0usize; 4];
    for &s in starts {
        let i = s as isize + off;
        if i < 0 || i as usize >= seq.len() {
            return None;
        }
        let j = b"ACGT".iter().position(|&b| b == seq[i as usize])?;
        counts[j] += 1;
    }
    let (j, &n) = counts.iter().enumerate().max_by_key(|&(_, c)| *c)?;
    (starts.len() - n <= starts.len() / 4).then(|| b"ACGT"[j])
}

/// Longest run of occurrences whose consecutive gaps lie in the period band and drift little.
fn longest_chain(positions: &[usize]) -> Vec<usize> {
    let mut best: Vec<usize> = Vec::new();
    let mut cur: Vec<usize> = vec![positions[0]];
    for &p in &positions[1..] {
        let gap = p - *cur.last().unwrap();
        let ok = (MIN_PERIOD..=MAX_PERIOD).contains(&gap)
            && (cur.len() < 2 || gap.abs_diff(cur[cur.len() - 1] - cur[cur.len() - 2]) <= PERIOD_TOL);
        if ok {
            cur.push(p);
        } else {
            if cur.len() > best.len() {
                best = std::mem::take(&mut cur);
            } else {
                cur.clear();
            }
            cur.push(p);
        }
    }
    if cur.len() > best.len() {
        best = cur;
    }
    best
}

pub fn find_arrays(seq: &[u8]) -> Vec<Array> {
    let mut index: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for i in 0..seq.len().saturating_sub(SEED) {
        index.entry(&seq[i..i + SEED]).or_default().push(i);
    }

    // candidate chains, longest first: a longer chain gives a better consensus
    let mut chains: Vec<Vec<usize>> = index
        .values()
        .filter(|p| p.len() >= MIN_REPEATS)
        .map(|p| longest_chain(p))
        .filter(|c| c.len() >= MIN_REPEATS)
        .collect();
    chains.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));

    let mut arrays = Vec::new();
    let mut claimed = vec![false; seq.len()];
    for chain in chains {
        if chain.iter().any(|&s| claimed[s]) {
            continue;
        }
        // extend the seed right, then left, while columns stay conserved
        let mut right = SEED;
        while right < MAX_REPEAT_LEN && consensus_base(seq, &chain, right as isize).is_some() {
            right += 1;
        }
        let mut left = 0usize;
        while right + left < MAX_REPEAT_LEN
            && chain[0] > left
            && consensus_base(seq, &chain, -((left + 1) as isize)).is_some()
        {
            left += 1;
        }
        let starts: Vec<usize> = chain.iter().map(|&s| s - left).collect();
        let repeat_len = right + left;

        let spacers: Vec<usize> = starts.windows(2).map(|w| w[1] - w[0] - repeat_len).collect();
        if spacers.iter().any(|&g| !(MIN_SPACER..=MAX_SPACER).contains(&g)) {
            continue;
        }
        let consensus: String = (0..repeat_len)
            .map(|c| consensus_base(seq, &starts, c as isize).unwrap_or(b'N') as char)
            .collect();
        for &s in &starts {
            claimed[s..(s + repeat_len).min(seq.len())].fill(true);
        }
        arrays.push(Array { starts, repeat_len, consensus });
    }
    arrays.sort_by_key(|a| a.starts[0]);
    arrays
}

// ---- synthetic contig: one array of 5 repeats inside random flanks ----
struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn dna(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| b"ACGT"[(self.next_u32() % 4) as usize]).collect()
    }
}

fn main() {
    let mut rng = Lcg(42);
    let repeat = b"GTTTCAATCCACGCACCCGTGGGGATGAACCG"; // 32 bp
    let mut contig = rng.dna(400);
    for i in 0..5 {
        let mut r = repeat.to_vec();
        if i == 3 {
            r[20] = b'A'; // one degenerate copy, as real arrays carry
        }
        contig.extend_from_slice(&r);
        contig.extend_from_slice(&rng.dna(32 + (i % 3) * 2)); // spacers 32-36 bp
    }
    contig.extend_from_slice(&rng.dna(500));

    for a in find_arrays(&contig) {
        println!(
            "array: {} repeats at {:?}, repeat_len={}\n  consensus {}",
            a.starts.len(), a.starts, a.repeat_len, a.consensus
        );
        for (i, sp) in a.spacers(&contig).iter().enumerate() {
            println!("  spacer {} ({} bp) {}", i + 1, sp.len(), String::from_utf8_lossy(sp));
        }
    }
}
```

The seed length is the parameter that decides what the detector can see. A seed long enough to be unique in a bacterial genome will fail on any repeat copy carrying a substitution inside the seed window, which is why real arrays, whose terminal copies are routinely degenerate, need either a short seed with a periodicity filter, as above, or an explicit mismatch-tolerant search.

### From locus to candidate effector

The pipeline downstream of array detection is: call open reading frames in a window around each array (Prodigal, Hyatt et al., *BMC Bioinformatics* 2010, 11:119); cluster the resulting proteins to collapse redundancy; classify the locus against known subtypes (CRISPRCasTyper, Russel et al., *CRISPR J.* 2020, 3:462-469); and retain proteins that fail classification but satisfy structural prerequisites for an effector — a length window, and intact catalytic residues such as the RuvC DED triad.

Clustering is the step that determines whether rare systems survive. Altae-Tran et al. built a database of 8.8 Tbp of prokaryotic genomic and metagenomic contigs containing 8 billion proteins and 10.2 million CRISPR arrays, and clustered it with a locality-sensitive-hashing scheme (FLSHclust) into 1.3 billion clusters at 90% identity and 499.9 million at 30% identity; roughly 130,000 clusters carried associations to CRISPR-like repeats, from which they identified 188 previously unreported CRISPR-linked systems (*Science* 2023, doi:10.1126/science.adi1910). Clustering depth matters because a rare effector is, by construction, represented by few sequences: at 50% identity the same corpus gave 646.4 million clusters, and shallower clustering merges divergent families into their abundant relatives.

Validation in that study followed the usual funnel. Three HNH-nuclease-containing CRISPR systems plus a candidate type VII were characterised; a type IV-A variant with a DinG-HNH fusion reduced plasmid transformation efficiency by three orders of magnitude when the full operon and correct PAM were present, Cas8-HNH and Cas5-HNH variants produced indels in mammalian cells at up to approximately 13%, and the type VII complex cleaved target RNA. Dropping Cas11/Cse2 from the Cas5-HNH variant cut activity to approximately 6%, and dropping Cas7 to approximately 1% — a reminder that a Class 1 effector is a multi-subunit complex and that "the effector" is not a single gene.

### Compact effectors

Delivery, not activity, drives the search for small nucleases: an AAV genome of roughly 4.7 kb cannot carry a *Streptococcus pyogenes* Cas9 expression cassette plus a guide and regulatory elements without being split across two vectors. The size gap is large. Cas12 proteins run 1,000-1,500 aa, while Fanzor and TnpB run 400-700 and 400-500 aa respectively (Saito et al., *Nature* 2023, doi:10.1038/s41586-023-06356-2). Averages measured over newly discovered families put Cas12f at 481 aa, Cas12n at 544 aa (485 after removing the unstructured C-terminal tail that encodes its tracrRNA), and ancestral TnpB at 415 aa (de los Santos et al., 2026, bioRxiv 2026.03.27.714800).

Four discovery routes produced the compact effectors now in use.

**Cas12f (Cas14)** came from targeted search of uncultivated archaeal and bacterial genomes for small RuvC-domain proteins beside CRISPR arrays. Cas12f is a dimeric nuclease, and its dimerisation requirement constrains engineering of the guide scaffold (Xiao et al., *Nucleic Acids Res.* 2021, 49:4120-4128).

**CasΦ (Cas12j)** came from metagenomically reconstructed huge phage genomes — the Biggiephage clade of Al-Shayeb et al., *Nature* 2020, 578:425-431. It is a single protein of approximately 70-80 kDa, "about half the size of the Cas9 and Cas12a", recognises 5'-TBN PAMs (B = G, T or C), uses one RuvC active site for both pre-crRNA processing and DNA cleavage so that no tracrRNA is needed, and edited up to 33% of human cells in the original report (Pausch et al., *Science* 2020, 369:333-337). That phages encode CRISPR systems at all is the signal here: a phage carrying an array targeting competing phages is under selection for a compact, self-contained effector.

**IscB and TnpB** are the ancestral RuvC-domain nucleases encoded by IS200/IS605-family transposons, found by searching for proteins containing an HNH or split-RuvC endonuclease domain rather than by CRISPR association. IscB is approximately 400 aa with a RuvC domain split by a bridge helix, IsrB approximately 350 aa, and IshB approximately 180 aa; an HMMER search identified more than a million *tnpB* loci in public prokaryotic genomes, and of 2,811 *iscB* loci only 31 were CRISPR-associated (Altae-Tran et al., *Science* 2021). Their guide is an ωRNA transcribed from a conserved intergenic region of about 300 bp upstream of the ORF, and guide-encoding ωRNA arrays were found in only 15 of 3,356 unique IscB/IsrB loci (0.4%). Activity in human cells was real but modest: OgeuIscB produced indels at 28 of 46 target sites, with efficiency up to 4.4%.

**Fanzor** is the eukaryotic TnpB relative, and its discovery is the clearest case of structure-first mining in this area. Saito et al. combined structural mining of an AlphaFold database with sequence-profile mining of NCBI nr, obtaining 162,187 Fanzor-homologous sequences that were clustered and curated to 3,003 representatives spanning 80 viral and 649 eukaryotic proteins; four orthologues were tested in human cells, where NlovFz2 gave up to 11.8% indels and 111 single-point mutants of SpuFz1 yielded an engineered SpuFz1-v2 reaching up to 18.4%. Each has a strict target-adjacent motif (5'-CATA for SpuFz1, 5'-CCG for NlovFz2), and for SpuFz1 "mutating any base in the TAM sequence completely abolished cleavage". An independent search of 22,497 eukaryotic and viral GenBank assemblies found 3,655 unique putative Fanzor nucleases averaging 620 residues against 480 for TnpB, of which five showed RNA-guided DNA cleavage and one did not, with endogenous-locus editing from approximately 0.5% to 15% (Jiang et al., *Sci. Adv.* 2023).

### The validation gap

Between a predicted effector and a usable editor sit three separate inference problems, each with its own failure rate, and the published funnels make the attrition explicit.

*Guide RNA identification.* A Class 2 effector is useless without its non-coding RNA, and the RNA is not annotated. de los Santos et al. recovered tracrRNAs by exploiting structure rather than sequence: for Cas12n they located a consistent drop in ESMFold pLDDT after the final catalytic RuvC residue, marking the unstructured tail that carries the tracrRNA, then found the nearest antirepeat, yielding a 100-200 bp candidate that folds with the crRNA into three or four stem loops plus the antirepeat-repeat stem. The same procedure succeeded for two TranC clades and failed for the others.

*PAM determination.* Of the systems de los Santos et al. selected for characterisation (one Cas12b, one Cas12e, three Cas12h, 25 Cas12f, 34 Cas12n and 54 sequences from novel subtypes), PAMs were resolved for two of three Cas12h (67%), 21 of 25 Cas12f (84%), 18 of 34 Cas12n (53%), 15 TranC clade 11 (71%), nine TranC clade 3 (90%) and four of the novel clade 20 (31%), and for none of clades 4, 6 or 24. PAM profiling against an exhaustive 8-mer library is the throughput bottleneck of the whole pipeline, and approaches that read PAMs off mammalian genome repeats (GenomePAM, Yu et al., *Nat. Biomed. Eng.* 2025, doi:10.1038/s41551-025-01464-y) or off nanopore reads exist precisely because of it.

*Activity in the target cell.* The same study reports that in HEK293T "many of the systems demonstrated low, but detectable, editing", and six of the compact systems with the highest initial activity were taken forward. Starting from more than six million structural hits, the deliverable was six candidate editors.

The operational conclusion is that most predicted effectors do not work, and that the predicted failures are not random: the common causes are an unidentified guide RNA, a PAM too long or too restrictive to be useful, poor expression or nuclear localisation of a protein evolved in a thermophilic or phage context, and toxicity. Compacting, PAM engineering and activity maturation of a validated ortholog are Ch. 429.

## Robust enzymes from environment-conditioned search

Mining for a thermostable or solvent-tolerant enzyme usually takes the form of a metadata-filtered search: restrict the corpus to samples annotated as hot springs, hydrothermal vents, hypersaline lakes or industrial effluent, then search for the target enzyme family within that subset. The premise is that an enzyme from a hyperthermophile is more likely to be stable at 80 °C than one drawn at random.

At the level of organisms the premise holds. Across a dataset of 69 million homologous protein pairs from 4,739 mesophilic and 289 thermophilic organisms, third-party melting temperatures for 4,640 matched wild-type proteins correlated with source-organism optimal growth temperature at Spearman 0.85, with almost all proteins having Tm above their organism's OGT (Komp et al., *Sci. Data* 2023, 10, doi:10.1038/s41597-023-02553-w). The direction of that inequality is what limits the inference. OGT acts as a floor on Tm, not an estimate of it: an organism growing at 75 °C cannot have a proteome that denatures at 60 °C, but a mesophile's proteome contains individual proteins far more stable than its growth temperature requires, and the within-proteome spread is wide. Komp et al. also warn that "thermal stability is often specific to the protein fold itself", and that stabilising "patterns identified on average may even prove destabilising when applied to a new target".

Two practical defects compound the statistical one. Environmental metadata in public metagenome archives is incomplete and partly wrong, and the linkage from a predicted protein back to the sample that produced it is often broken: of 6,337,508 ESM Atlas protein hits in one structural search, only 51% could be traced to a source contig and full DNA sequence was recovered for only 14% (de los Santos et al., 2026, bioRxiv 2026.03.27.714800). A metadata filter cannot be applied to a sequence whose provenance has been lost. Study design and the metadata that should accompany a sample are Ch. 83; measurement of stability itself, and the out-of-distribution behaviour of ΔΔG predictors, is Ch. 218.

The alternative to search is construction. Consensus design takes a multiple alignment of a protein family and builds the sequence of per-position plurality residues; the empirical observation is that consensus variants are frequently more stable than any individual family member, on the argument that a residue conserved across a family is more often stabilising than the particular residue of any one ortholog. Ancestral sequence reconstruction instead infers internal nodes of the family phylogeny under a substitution model and synthesises the inferred ancestor, which is often more thermostable than extant descendants. Both assume that per-position effects are approximately additive, which epistasis violates; consensus design additionally assumes that conservation tracks stability rather than function, which fails precisely at catalytic and substrate-binding positions, where conserved residues are often destabilising and retained for activity. Reconstruction depends on the alignment, the taxon sampling and the substitution model, and the thermostability of reconstructed ancestors has an alternative explanation in reconstruction bias toward consensus-like sequences. ASR as an enzyme-engineering method is Ch. 229.

## Phage and anti-phage systems

### Defence islands as the search signal

Anti-phage defence systems are non-randomly distributed in bacterial genomes: they cluster in "defence islands", regions enriched for known systems and for mobile genetic elements (Makarova et al., *J. Bacteriol.* 2011, 193:6039-6056). The inference is guilt by association (a protein family that recurrently appears near known defence genes is a candidate defence gene), and it has been the most productive discovery signal in the field.

The statistic is a per-family enrichment. For each protein family, count the fraction of its genomic occurrences with a known defence gene (an "anchor") inside a window, and compare with the background rate over all non-anchor families. Doron et al. required at least 65% of a family's members to sit near known defence genes, with a context-variability score of at least 0.1 to exclude families that always occur in the same operon.

```python
"""Defence-island guilt-by-association: neighbourhood enrichment with a hypergeometric test."""
import numpy as np
from scipy.stats import hypergeom, false_discovery_control

rng = np.random.default_rng(0)

N_GENOMES, GENES_PER_GENOME, N_FAMILIES = 400, 300, 60
ANCHORS = {0, 1, 2, 3}          # families already known to be defensive
WINDOW = 5                      # genes either side counted as the neighbourhood

def simulate():
    """Genomes as ordered family-id arrays. Families 10-12 sit next to anchors;
    family 20 is abundant but randomly placed; the rest are background."""
    genomes = []
    for _ in range(N_GENOMES):
        g = rng.integers(4, N_FAMILIES, size=GENES_PER_GENOME)
        # plant one defence island of 2-4 anchors with a passenger nearby
        isl = rng.integers(20, GENES_PER_GENOME - 20)
        anchors = rng.choice(sorted(ANCHORS), size=rng.integers(2, 5), replace=False)
        g[isl : isl + len(anchors)] = anchors
        if rng.random() < 0.8:
            g[isl + len(anchors) + rng.integers(1, 4)] = rng.choice([10, 11, 12])
        # a second, anchor-free locus carrying family 20
        g[rng.integers(20, GENES_PER_GENOME - 20)] = 20
        genomes.append(g)
    return genomes

def defence_score(genomes, anchors=ANCHORS, window=WINDOW):
    """n_near[f] = occurrences of f with an anchor within `window` genes; n_tot[f] = all."""
    n_near = np.zeros(N_FAMILIES, dtype=int)
    n_tot = np.zeros(N_FAMILIES, dtype=int)
    for g in genomes:
        is_anchor = np.isin(g, list(anchors))
        # anchor presence in a sliding window, by prefix sums
        cs = np.concatenate([[0], np.cumsum(is_anchor)])
        lo = np.maximum(np.arange(len(g)) - window, 0)
        hi = np.minimum(np.arange(len(g)) + window + 1, len(g))
        near = (cs[hi] - cs[lo] - is_anchor) > 0
        np.add.at(n_tot, g, 1)
        np.add.at(n_near, g[near], 1)
    return n_near, n_tot

genomes = simulate()
n_near, n_tot = defence_score(genomes)

# Background: among all non-anchor gene positions, what fraction is anchor-adjacent?
mask = np.ones(N_FAMILIES, bool)
mask[list(ANCHORS)] = False
K, M = n_near[mask].sum(), n_tot[mask].sum()

# Enrichment of each family's neighbourhood, one-sided hypergeometric (sf at k-1).
fams = np.flatnonzero(mask)
p = np.array([hypergeom.sf(n_near[f] - 1, M, K, n_tot[f]) for f in fams])
q = false_discovery_control(p, method="bh")

order = np.argsort(p)
print(f"background anchor-adjacency {K/M:.3f}  (K={K}, M={M})")
print(f"{'family':>7}{'near':>7}{'total':>7}{'rate':>8}{'q':>12}")
for i in order[:6]:
    f = fams[i]
    print(f"{f:>7}{n_near[f]:>7}{n_tot[f]:>7}{n_near[f]/n_tot[f]:>8.3f}{q[i]:>12.2e}")
print(f"families with q < 0.01: {sorted(fams[q < 0.01].tolist())}")
```

The test recovers the planted families and rejects family 20, which is abundant but positionally random. Two caveats apply to the real version. First, the hypergeometric null treats gene positions as exchangeable, which they are not: operon structure, phylogenetic non-independence between closely related genomes, and the uneven sampling of the genome databases all inflate significance, so the usual remedy is to deduplicate genomes by species and to recompute the score against a contig-shuffled null. Second, the dominant class of false positives is mobile-element machinery (transposases, integrases, recombinases), which co-localises with defence systems because defence systems are mobile. Doron et al. found that 39% of their 335 candidate families (129 of 335) were non-defence mobile genetic elements on manual review.

The systems named from this signal are now a sizeable catalogue: Thoeris, Hachiman, Shedu, Gabija, Septu, Lamassu, Zorya, Kiwa and Druantia from the first systematic screen, together with the antiplasmid system Wadjet, which blocked no tested phage but consistently reduced plasmid transformation efficiency (Doron et al., *Science* 2018); a second wave including cyclic-oligonucleotide-based antiphage signalling systems (CBASS) and further enzymatic defences (Gao et al., *Science* 2020, 369:1077-1084); retrons and prokaryotic Argonautes; and a third expansion of the arsenal (Millman et al., *Cell Host Microbe* 2022, 30:1556-1569.e5).

Detection is now packaged. DefenseFinder covers 151 (sub)types grouped into 60 families using a database of 845 profiles, and applied to 21,738 fully sequenced prokaryotic genomes it reports an average of 5.2 antiviral systems per genome, with 78% of genomes encoding more than two and 1,450 encoding none; within *Pseudomonas aeruginosa* the count ranges from one to seventeen across strains (Tesson et al., *Nat. Commun.* 2022, 13). PADLOC additionally includes systems predicted as antiphage by virtue of being embedded in known systems (Payne et al., *Nucleic Acids Res.* 2021, 49:10868-10878). Neither is complete: of the 7,472 protein families Gao et al. predicted to be defensive by guilt by association, only 38% are covered by DefenseFinder or PADLOC profiles.

### Learned alternatives and what they add

Mordret et al. compared three predictors on the same labels. A fine-tuned ESM2-35M classifier (ESM-DefenseFinder) and the family-wise defence score performed comparably on a system-disjoint test set — AUROC 73.7% versus 78.2%, average precision 4.9% versus 1.1%, and at the best-F1 threshold precision 9.4% at recall 18% versus 2.9% at 25.3%. On an Actinomycetota corpus of 10,796 genomes whose 54 million proteins clustered into 4.2 million families, with the vocabulary capped at the 2^19 most common families covering 89% of proteins, a genomic language model over protein-family tokens (ALBERT-DefenseFinder, 44M parameters, pretrained by masked-token prediction over 6.7 million 64-gene fragments) reached AUROC 88.4% and average precision 7.7%, against 93.6%/12.3% for ESM-DefenseFinder, 85.9%/4.0% for a Word2Vec context baseline and 80.4%/4.4% for the defence score.

The important result is not the ranking but the disagreement. Only 463 of 23,344 families predicted positive by at least one of the three machine-learning methods were predicted by all three (1.98%), and the protein-model and context-model scores are close to orthogonal in a principal-component analysis of the four scores. A protein language model detects distant homology to known systems and therefore cannot find a system built from unfamiliar domains; a genomic context model detects co-localisation and therefore can. Experimental validation targeted the second: from over 200 automatically assembled candidate systems, ten were curated and synthesised in two evolutionarily distinct homologs each and integrated into *Streptomyces albus*; two were toxic, and six of the remaining eight gave more than 100-fold reductions in plaque-forming units against at least one of 12 phages, with the four-protein Ukko system giving about 1000-fold protection. Nine of the ten had low defence and ESM scores — they were selected for exactly the property that the homology-based methods lack.

### Anti-CRISPR proteins

Anti-CRISPRs are phage- and MGE-encoded inhibitors of CRISPR-Cas interference, and they are hard to find: they are short, unrelated to each other, and have no catalytic signature. Their guilt-by-association signal is a different one. *acr* genes are frequently followed by *aca* genes encoding small helix-turn-helix transcriptional regulators, and they are carried by prophages and other MGEs inside hosts whose own CRISPR array targets self sequence — a self-targeting genome implies that interference is being suppressed.

Gussow et al. turned those observations into features of an extremely randomised trees classifier (1,000 trees) alongside directon protein lengths and mean protein length, with the feature set chosen by a genetic algorithm. On an unseen test set the model reached AUC 0.83 (permutation p = 0.001), with precision 78% and recall 57% at the operating threshold. Ranking 1,546,505 candidates yielded 2,500 families covering 16,919 proteins, of which 29 were synthesised, 23 cloned and 4 found active against type I-C, two of them from previously unreported families. Self-targeting and *aca*-adjacency are themselves features of the model, so the learned predictor is not independent of the heuristics it is compared against — the authors say only that neither heuristic "provides a comprehensive methodology for detecting Acrs". Phage-host range prediction, defence-system modelling and cocktail design are Ch. 92.

## Biosynthetic gene cluster detection

A biosynthetic gene cluster is a contiguous set of genes encoding the enzymes of one small-molecule pathway — a non-ribosomal peptide, polyketide, terpene, ribosomally synthesised and post-translationally modified peptide (RiPP), or hybrid. Physical clustering is what makes genome mining possible at all: the pathway is recoverable as a locus, and in principle transferable as one.

### Rule-based detection

antiSMASH detects BGCs by curated rules over profile hidden Markov models of biosynthetic domains. A rule states which domain hits must co-occur within a cutoff distance for a region to be called a cluster of a given product class, after which the region is padded by an extension. Version 8 raised the number of detectable cluster types from 81 to 101 and added an `EXTENDS` condition to rule definitions "to cover cases where contiguous sections of some core genes were too far away from other core genes", used by the trans-AT PKS rules where the single acyltransferase domain is distant from the modules it serves (Blin et al., *Nucleic Acids Res.* 2025, 53(W1):W32-W38, doi:10.1093/nar/gkaf334). MIBiG supplies the curated reference set of experimentally characterised clusters that the rules are written against.

```python
"""antiSMASH-style rule evaluation: profile HMMs -> per-gene domains -> cluster rule."""
import random
from pyhmmer.easel import Alphabet, TextMSA, TextSequence, TextSequenceBlock
from pyhmmer.plan7 import Builder, Background, Pipeline

random.seed(0)
AA = "ACDEFGHIKLMNPQRSTVWY"
alphabet = Alphabet.amino()
background = Background(alphabet)

# Stand-ins for the biosynthetic profiles antiSMASH ships (Condensation, AMP-binding,
# PP-binding for NRPS; PF00109/PF02801 for PKS; Terpene_synth_C for terpenes).
MOTIFS = {
    "Condensation": "MNHLISDGWSFGIMLQELSA",
    "AMP_binding":  "TSGSTGKPKGVMVEHRNVVN",
    "PP_binding":   "LGLDSLGAVELRNRLEAELG",
    "Terpene_synth_C": "DDYYDFGKEEELLTCVELVN",
}

# cutoff: max gap between two core genes of the same rule; extension: flank added after.
RULES = {
    # NRPS needs a condensation domain plus an adenylation domain; a carrier protein
    # alone is not diagnostic, which is why PP_binding is not in the condition.
    "NRPS":    dict(core={"Condensation", "AMP_binding", "PP_binding"},
                    condition=lambda d: "Condensation" in d and "AMP_binding" in d,
                    cutoff=20_000, extension=20_000),
    "terpene": dict(core={"Terpene_synth_C"},
                    condition=lambda d: "Terpene_synth_C" in d,
                    cutoff=10_000, extension=10_000),
}

def jitter(seq, rate=0.10):
    return "".join(c if random.random() > rate else random.choice(AA) for c in seq)

def build_profile(name, motif, n=60):
    msa = TextMSA(
        name=name.encode(),
        sequences=[TextSequence(name=f"{name}{i}".encode(), sequence=jitter(motif))
                   for i in range(n)],
    ).digitize(alphabet)
    return Builder(alphabet).build_msa(msa, background)[0]

def synth_protein(domains, pad=70):
    s = "".join(random.choice(AA) for _ in range(50))
    for d in domains:
        s += jitter(MOTIFS[d]) + "".join(random.choice(AA) for _ in range(pad))
    return s

# A synthetic contig: gene id -> (start on contig, planted domains)
CONTIG = {
    "ctg_1": (1_000,  []),
    "ctg_2": (5_000,  ["Condensation", "PP_binding"]),
    "ctg_3": (9_000,  ["AMP_binding"]),
    "ctg_4": (40_000, []),
    "ctg_5": (95_000, ["Terpene_synth_C"]),
    "ctg_6": (140_000, ["PP_binding"]),      # carrier protein alone: no rule fires
}

profiles = {k: build_profile(k, m) for k, m in MOTIFS.items()}
block = TextSequenceBlock([
    TextSequence(name=g.encode(), sequence=synth_protein(d)) for g, (_, d) in CONTIG.items()
]).digitize(alphabet)

pipeline = Pipeline(alphabet, background=background, E=1e-3)
domains: dict[str, set[str]] = {g: set() for g in CONTIG}
for name, hmm in profiles.items():
    pipeline.clear()
    for hit in pipeline.search_hmm(hmm, block):
        gene = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
        domains[gene].add(name)

def call_clusters(contig, domains, rules):
    """Greedy left-to-right merge of core genes within a rule's cutoff distance."""
    genes = sorted(contig.items(), key=lambda kv: kv[1][0])
    out = []
    for product, rule in rules.items():
        core = [(g, pos) for g, (pos, _) in genes
                if domains[g] & rule["core"]]
        groups, cur = [], []
        for g, pos in core:
            if cur and pos - cur[-1][1] > rule["cutoff"]:
                groups.append(cur); cur = []
            cur.append((g, pos))
        if cur:
            groups.append(cur)
        for grp in groups:
            seen = set().union(*(domains[g] for g, _ in grp))
            if rule["condition"](seen):
                lo = grp[0][1] - rule["extension"]
                hi = grp[-1][1] + rule["extension"]
                out.append((product, max(lo, 0), hi, [g for g, _ in grp]))
    return out

for product, lo, hi, members in call_clusters(CONTIG, domains, RULES):
    print(f"{product}\t{lo}-{hi}\tcore={members}")
```

Rules work well for modular megasynthases because an NRPS or PKS module is assembled from a small set of catalytic domains that recur in every module of every such pathway: condensation, adenylation and peptidyl-carrier domains for NRPS; ketosynthase, acyltransferase and acyl-carrier domains for PKS. Those domains are long, under strong structural constraint, and consequently give profile HMMs with large bit-score margins. The rule then has little work to do — it asserts co-occurrence of two domain types that are individually unambiguous.

Rules fail where the chemistry is not encoded in a conserved catalytic domain. A RiPP's product is a short precursor peptide whose core region is under no homology constraint at all; what is detectable is the tailoring machinery (cyclodehydratases, lanthionine synthetases, radical SAM enzymes), so a RiPP rule recognises a class of modification, not a class of molecule, and a RiPP modified by an uncharacterised enzyme is invisible. More generally a rule is a statement about known chemistry, and a cluster whose enzymes have no characterised homolog produces no profile hits and therefore no call. The antiSMASH 8 authors are candid about the residual ambiguity even within covered classes: "it is hard to differentiate between linear azole-containing peptides and the thio-linked circularized thiopeptides", and "it is unclear how many of the remaining assignments are correct".

### Learned detection

DeepBGC replaces the rule with a sequence model over Pfam-domain sequences. Each domain is embedded as a 102-dimensional vector (a 100-dimensional pfam2vec skip-gram embedding plus two binary flags), and a 128-unit bidirectional LSTM with 0.2 dropout scores each domain position, trained with Adam at learning rate 1e-4 for 328 epochs on 617 of 667 labelled BGCs against 10,128 random gene clusters, with 1,406 MIBiG clusters for cross-validation (Hannigan et al., *Nucleic Acids Res.* 2019, 47:e110).

What it buys is novel-class recall. Under leave-class-out validation, where entire product classes are held out, DeepBGC reached AUC 0.946 against ClusterFinder's 0.865; on whole-genome positional accuracy over 65 validated BGCs, 0.923 against 0.847; on MIBiG cross-validation, 0.984 against 0.936. It also calls far fewer regions genome-wide than the earlier HMM-based ClusterFinder (10,926 against 62,491, with antiSMASH at 13,865), and at an 80% true-positive-rate threshold its precision was 44% against ClusterFinder's 9%.

What it costs is still precision in absolute terms. At 80% recall, 44% precision means the majority of calls are false, and about 5% (566) of DeepBGC's predictions were found by no other method and therefore have no independent support. The authors note that "the majority of BGC classes could not be confidently assigned", and their random-forest classifier of product class averaged AUC 0.792 against antiSMASH's 0.784 — learned detection did not improve classification, only detection. The correct reading is that rule-based and learned detection answer different questions: a rule returns regions matching known chemistry with high confidence in the chemistry, a learned model returns regions that look like clusters with no commitment about what they make.

### Clustering and scale

Individual BGC calls are not the unit of analysis; gene cluster families (GCFs) are, because near-identical clusters recur across strains and because a family is the level at which a chemical class can be assigned. BiG-SLiCE made this tractable by abandoning all-pairs comparison: BGCs are converted into feature vectors over 2,027 Boolean biosynthetic-Pfam hits and 3,889 sub-Pfam top-K bitscores, embedded in Euclidean space, and clustered with BIRCH in near-linear time. It processed 1,225,071 BGCs from 209,206 genomes and metagenome-assembled genomes, including 20,584 MAGs, plus 1,910 MIBiG v2.0 reference entries, in approximately 240 hours on a 36-core server — more than 150 times faster than the estimated 37,000 hours BiG-SCAPE's pairwise network would have needed (Kautsar et al., *GigaScience* 2021). BiG-FAM exposes the resulting families as a queryable database, and BGC Atlas adds taxonomic and environmental context at metagenome scale (BGC Atlas v2, 2026, bioRxiv 2026.09.14.751540).

Two numbers from that run matter for anyone planning a campaign. Only 802,287 of the input BGCs (65%) were non-fragmented and usable for building GCF models — BGCs are tens of kilobases long and assembly of complex communities fragments them (Ch. 85), so recall is capped by assembly contiguity and by MAG completeness (Ch. 86) before any detection method is applied. And of the 29,955 GCFs analysed at the T=900 threshold, "almost all (96.63%) GCFs remain uncharacterized (distantly related to any MIBiG BGC)". Running antiSMASH itself over large metagenomic assemblies requires reworking its workflow, which is what metaSMASH addresses (metaSMASH, 2026, bioRxiv 2026.07.22.739405).

A detected BGC is a prediction that a locus encodes a pathway. It is not a molecule, not a structure, and not a bioactivity. Connecting a cluster to a detected metabolite (molecular networking, dereplication against spectral libraries, strain prioritisation and cluster-to-structure prediction) is Ch. 91, and annotation quality for the component enzymes is Ch. 87.

## Structure-based mining at metagenome scale

Profile methods stop working when sequence identity falls below the twilight zone, but fold is conserved far beyond that. Structural search over predicted-structure corpora therefore reaches families that are defined structurally and divergent in sequence, which is precisely where unexploited engineering parts sit.

Foldseek made this operationally possible by discretising local backbone geometry. Each residue is described by its conformation relative to its nearest spatial neighbour, encoded in a 20-state "3Di" alphabet learned by a vector-quantised variational autoencoder over ten geometric features and trained so that the states are maximally evolutionarily conserved; structure comparison then becomes amino-acid-style sequence comparison with a substitution matrix, and the whole MMseqs2 prefilter-plus-alignment machinery applies. The reported speedup is four to five orders of magnitude: more than 4,000 times faster than TM-align and DALI and over 21,000 times faster than CE on SCOPe40, and for a SARS-CoV-2 RdRp query against AlphaFold DB, "10 d for Dali, 33 h for TM-align and 6 s for Foldseek", at sensitivity 86%, 88% and 133% of DALI, TM-align and CE respectively (van Kempen et al., *Nat. Biotechnol.* 2024, 42:243-246). The corpora are the ones catalogued in Ch. 81: AlphaFold DB at over 214 million models, and the ESM Metagenomic Atlas at over 617 million predicted structures of metagenomic proteins.

The Fanzor and compact-nuclease campaigns above are both instances of the resulting pattern, and the second shows the mechanics. de los Santos et al. extracted the RuvC fold from four RNA-guided nucleases with crystal structures (SpCas9, PDB 5F9R; FnCas12, 5NFV; Cas12f1, 7C7L; CasLambda, 8DC2) and used those four domains alone as Foldseek queries against a Foldcomp-compressed ESM Atlas plus an internal set of ESMFold predictions for coding sequences within 10 kb of CRISPR arrays detected by MinCED and PILER-CR in gut, environmental and viral metagenomes, with ORFs clustered at 90% identity and filtered to 300-1150 aa. An E-value cutoff of 1e-5 against at least one of the four queries, calibrated so that every known RNA-guided nuclease hit at least one, returned 6,337,508 hits. The design choices worth transferring are that a domain query outperforms a full-length query, because the rest of the protein diverges while the catalytic fold does not, and that the CasLambda RuvC "is so divergent from other examples that it was not readily identifiable from the primary sequence" — the query set itself has to span structural rather than sequence diversity.

Three failure modes limit the approach.

*Fold does not determine function.* TIM barrels, Rossmann folds, P-loop NTPases and helix-turn-helix domains are each shared across unrelated chemistries. A fold-level match yields a hypothesis about mechanism class, not about substrate, cofactor or direction of reaction. Consequently every published structural-mining pipeline adds non-structural filters after the search (catalytic-residue presence, genomic context, length), and those filters, not the structural hit, carry most of the specificity.

*The structures are predictions.* Metagenomic proteins have shallow or absent alignments and ESMFold models of them carry low pLDDT in exactly the divergent regions a search is reaching for, so poor local geometry degrades the 3Di string that the search depends on.

*Multi-domain artefacts.* In an all-versus-all self-search of AlphaFold DB, 1,675 high-scoring false positives arose mostly from multi-segment queries whose segments were folded correctly but placed at incorrect relative orientations, so globally dissimilar structures aligned segment-wise. Domain-level querying mitigates this on the query side and not on the target side.

Cost accounting follows from this. Where a precomputed corpus exists, search is the cheap step and curation is the expensive one. Where it does not (a newly sequenced environmental dataset), structure prediction dominates, and the pragmatic order is to call ORFs, filter by length and genomic context, fold only the survivors, then search. The same structure-first logic has produced results outside CRISPR: the ancestral clade of Cas13 ribonucleases (Yoon et al., *Science* 2024, 385:538-543), new deaminase functions found by structure-based protein clustering (Huang et al., *Cell* 2023, 186:3182-3195.e14), and PET hydrolases retrieved by protein-language-model structure-based search (Wu et al., *Nat. Commun.* 2025, 16:6211). Representations, their scaling behaviour and the embedding-based alternatives to explicit structure are Ch. 10 and Ch. 11; the mixed-modality genomic models that make genomic context itself a learned feature are Ch. 88.
