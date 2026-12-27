# Chapter 92 - Phage Biology and Therapy Design

- [Host range is two problems, not one](#host-range-is-two-problems-not-one)
- [Sequence-based host prediction](#sequence-based-host-prediction)
  - [Why strain-level host range is not a sequence problem](#why-strain-level-host-range-is-not-a-sequence-problem)
  - [CRISPR spacer matching at genome scale](#crispr-spacer-matching-at-genome-scale)
- [Receptor-binding proteins](#receptor-binding-proteins)
- [Resistance and cocktail composition](#resistance-and-cocktail-composition)
  - [Cocktail selection as a covering problem](#cocktail-selection-as-a-covering-problem)
- [Annotation](#annotation)
  - [Lifestyle prediction as a release criterion](#lifestyle-prediction-as-a-release-criterion)
- [Engineering](#engineering)
- [What is validated, and what is not](#what-is-validated-and-what-is-not)

A phage preparation that cannot infect the patient's isolate is worthless, and resistance to a single phage emerges within one growth experiment, so the design problem is to predict, before any culturing, which phages kill which bacterial strains and which combinations keep killing them after the bacteria respond. Sequence-based host prediction answers a weaker question than that, namely which *genus* a phage infects, and the gap between the two is still closed by a plate assay against the patient's own isolate.

A bacteriophage is a virus of bacteria: a protein capsid holding a DNA or RNA genome, usually with a tail that recognises the host surface and delivers the genome. Infection proceeds by *adsorption* (reversible contact, then irreversible binding of a receptor-binding protein to a surface receptor), genome injection, takeover of host transcription and translation, assembly, and lysis. A *virulent* (lytic) phage always does this. A *temperate* phage can instead integrate into the host chromosome as a *prophage* and replicate passively until induced, which makes it unsuitable as a therapeutic: it does not kill reliably, and it can move genes between strains. The quantitative readout of infection is the *efficiency of plating* (EOP), the titre on a test strain divided by the titre on the propagating strain, measured by counting plaques in a soft-agar overlay.

## Host range is two problems, not one

Productive infection requires both that the phage get in and that it survive once inside, and the two are determined by unrelated genetics.

**Adsorption** requires a receptor-binding protein (RBP), which is a tail fibre, a tail spike or, in tailless phages, a capsid-appended protein, matching a surface structure. In Gram-negative bacteria the usual receptors are the O-antigen and inner-core sugars of lipopolysaccharide, outer-membrane proteins (OmpC, OmpF, LamB, BtuB, TonB-dependent transporters, the efflux-pump channel OprM), the capsular polysaccharide, type IV pili and flagella. In Gram-positives they are wall teichoic acids, their glycosylation patterns, and surface polysaccharides. Capsular phages typically carry a tail-spike *depolymerase* that digests the capsule rather than binding it, so the capsular serotype is itself the specificity determinant.

**Intracellular survival** requires evading the host's defence systems. Restriction-modification cleaves unmethylated incoming DNA; CRISPR-Cas cleaves sequence matching a spacer already in the array; and a large class of abortive-infection systems detect infection and kill or arrest the cell before progeny are released, protecting the population rather than the individual. The systems themselves, their discovery, and their detection with DefenseFinder and PADLOC, including the per-genome counts, are Ch. 89. Two figures from that survey bear directly on host range: restriction-modification is present in 83% and CRISPR-Cas in 39% of 21,738 complete RefSeq genomes (Tesson, Hervé, Mordret, Touchon, d'Humières, Cury & Bernheim, *Nat. Commun.* 2022, 13:2561, doi:10.1038/s41467-022-30269-9), so a majority of candidate hosts carry at least one barrier that no adsorption model represents. Phages carry counter-defences in turn, including anti-CRISPR proteins and methyltransferases that pre-modify their own DNA.

Both sides are necessary and neither is sufficient, which means a predictor trained on observed infection labels is fitting the conjunction of two mechanisms from sequence features that mostly reflect one of them. Published host-range predictors model sequence-level correlations (shared k-mer composition, homology to reference phages, CRISPR spacer records) and almost none models adsorption and defence as separate terms.

The labels are also noisier than they look. A *spot test* applies a drop of lysate to a lawn and scores clearing; clearing can result from lysis from without, or from depolymerase activity, without productive replication. In the largest systematic *Klebsiella* interaction screen to date, a positive was a visible spot at 1:10 dilution, and the authors note explicitly that this reflects initial receptor binding rather than necessarily productive replication (Boeckaerts, Stock, Ferriol-González, Oteo-Iglesias, Sanjuán, Domingo-Calap, De Baets & Briers, *Nat. Commun.* 2024, 15:4355, doi:10.1038/s41467-024-48675-6). Spot-test and EOP labels are therefore different assays measuring different events, and pooling them is the assay-heterogeneity problem of Ch. 15.

## Sequence-based host prediction

Five signals carry host information, with sharply different precision and recall.

**CRISPR spacer matches** are direct evidence: a spacer in a bacterial CRISPR array is a record that an ancestor of that strain was infected by something carrying that sequence. A full-length spacer match to a phage genome is strong evidence of a past interaction, so precision is high; recall is low, because most bacteria lack a relevant array, metagenomic assemblies truncate arrays, and the record is historical rather than current.

**Homology** to prophages or to host genes picked up by horizontal transfer gives a second direct signal, with the same asymmetry.

**Composition** — tetranucleotide and longer k-mer frequency, codon usage, GC content, is indirect: a phage replicating in a host uses the host's tRNA pool and nucleotide pools, so its composition drifts toward the host's. This generalises to phages with no database relative, which is why it is the backbone of alignment-free predictors (WIsH, VirHostMatcher, PHP), and it is weak, because composition similarity also reflects shared environment and shared ancestry.

**tRNA matches** between phage and host are a narrow, high-precision special case of homology.

**Learned classifiers over phage proteins** (RaFAH, and the HostPhinder lineage) predict host taxonomy from protein content and depend on similarity to reference phages with known hosts.

**iPHoP** (Roux, Camargo, Coutinho, Dabdoub, Dutilh, Nayfach & Tritt, *PLoS Biol.* 2023, 21(4):e3002083, doi:10.1371/journal.pbio.3002083) integrates them: Blast, CRISPR spacer matching, WIsH, VirHostMatcher and PHP are each rescored by a neural network or random forest, combined into a host-based random-forest score, and merged with the phage-based RaFAH score. Trained on RefSeq release 201 and tested on INPHARED (January 2021) genomes absent from that release, 1,870 viruses over 170 host genera, the combined host score keeps estimated FDR at or below 10% at true-positive rates at or above 75%, an iPHoP score of 90 corresponds to estimated FDR below 10%, and at a fixed FDR iPHoP typically returns three to five times more predictions than the next best single tool. Applied to 216,015 high-quality IMG/VR genomes it gave 1.5 to 13 times more predictions than the original IMG/VR host calls at FDR ≤ 10%, with a host predicted for about 89% of human microbiome genomes.

Two caveats from the paper itself matter more than the headline. The split is by database provenance (RefSeq versus GenBank-only), not by host taxonomy, so test phages may have close relatives in training; the authors describe their FDR estimates as "approximated FDRs at best" and note that the classifier candidates were selected on the test set. This is the leakage pattern of Ch. 14 applied to virus-host pairs: a phage 95% identical to a training phage is not an independent test of generalisation. And the stated goal is "reliable host predictions at the genus rank", with the recommendation to interpret predictions at *family* rank for novel host genera.

### Why strain-level host range is not a sequence problem

The practically important question — will this phage kill *this* isolate — is a different question, and iPHoP's authors say so: phage therapy applications "will need to be more specific and reach the host species or strain level", which they expect to require detailed virus-host networks or receptor-binding protein analysis rather than the signals above.

The mechanism behind that boundary is simple and is the chapter's most important practical claim. Phenotypic host range at strain resolution is set by a molecular interaction between one phage protein and one surface structure. A single point mutation in a receptor gene, a frameshift in a capsule biosynthesis gene, a phase-variation switch in O-antigen glycosylation, or loss of a single porin abolishes infection, and none of these changes the strain's k-mer composition, its codon usage, its taxonomy or its phage-related homology detectably. Two isolates that are indistinguishable to every signal in the preceding list can differ completely in which phages plaque on them. Conversely, strains from different genera can share a receptor and be infected by the same phage. Genus-level prediction works because composition and homology track phylogeny; strain-level prediction fails for exactly the same reason.

The best case bounds what is attainable when the receptor class is known and fixed. The *Klebsiella* study above restricted the problem to one species and one receptor class: 105 phage genomes against 200 bacterial genomes, 10,006 spot tests yielding 333 confirmed interactions (3.33% — the matrix is sparse, which is itself the design constraint). Genes were called with PHANOTATE, 274 RBPs detected and filtered to 200-1500 residues, capsule loci typed with Kaptive into 89 KL-types, and each phage and each bacterium represented by the mean ESM-2 (t33_650M_UR50D) embedding of its proteins, concatenated into a 2,560-dimensional pair vector for an XGBoost classifier. Under leave-one-group-out splitting by K-locus identity, ROC-AUC ranged from 65.7% to 81.8% and fell as test strains became less similar to training strains. Prospectively, on 28 carbapenem-resistant clinical isolates with the top five predicted phages spot-tested, at least one hit appeared in the top five for 15 of 16 isolates that had any confirmed interaction (93.8%), ROC-AUC 79.3%, with 26 true positives, 114 false positives and 7 false negatives, giving about 18.6% precision within the top-five lists. The authors attribute the performance drop to overfitting of KL-type-specific patterns, note that the model only addresses RBP-K-antigen contacts and misses phages using other receptors, and report that defence systems were present in the isolates but could not be clearly correlated with outcome.

Read correctly, that is a useful result and not a solved problem: a ranked shortlist of five phages per isolate, four of which will fail, is a substantial reduction over screening a whole collection, and it is not a prediction of host range.

### CRISPR spacer matching at genome scale

Spacer matching is the one signal that is cheap, direct and worth computing exactly. Spacers are 25-50 bp, matches tolerate a small number of mismatches (spacers accumulate drift, and protospacers mutate under selection), and both strands must be searched. The workload is millions of spacers against hundreds of thousands of phage contigs, which makes it a seed-and-extend problem over an exact-match k-mer index.

```rust
// crispr_match.rs - seed-and-extend spacer matching against a phage contig set.
// Index k-mers of the contigs, seed from each spacer, verify with a mismatch cap.
// rustc -O crispr_match.rs
use std::collections::HashMap;

const K: usize = 16;

fn code(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter()
        .rev()
        .map(|&b| match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' => b'A',
            other => other,
        })
        .collect()
}

/// Rolling k-mer codes with their start offsets; windows containing a non-ACGT
/// base are skipped rather than coerced, because an N must not match anything.
fn kmers(seq: &[u8]) -> Vec<(u64, usize)> {
    let mask: u64 = if K >= 32 { u64::MAX } else { (1u64 << (2 * K)) - 1 };
    let mut out = Vec::new();
    let mut val: u64 = 0;
    let mut run: usize = 0;
    for (i, &b) in seq.iter().enumerate() {
        match code(b) {
            Some(c) => {
                val = ((val << 2) | c) & mask;
                run += 1;
                if run >= K {
                    out.push((val, i + 1 - K));
                }
            }
            None => {
                run = 0;
                val = 0;
            }
        }
    }
    out
}

struct ContigIndex {
    contigs: Vec<(String, Vec<u8>)>,
    seeds: HashMap<u64, Vec<(u32, u32)>>, // k-mer -> (contig id, offset)
}

impl ContigIndex {
    fn build(contigs: Vec<(String, Vec<u8>)>) -> Self {
        let mut seeds: HashMap<u64, Vec<(u32, u32)>> = HashMap::new();
        for (cid, (_, seq)) in contigs.iter().enumerate() {
            for (km, off) in kmers(seq) {
                seeds.entry(km).or_default().push((cid as u32, off as u32));
            }
        }
        ContigIndex { contigs, seeds }
    }

    /// Hamming distance of `spacer` against the contig window starting at `start`,
    /// aborting once it exceeds `cap`. Returns None if the window runs off the end.
    fn verify(&self, cid: usize, start: i64, spacer: &[u8], cap: usize) -> Option<usize> {
        let seq = &self.contigs[cid].1;
        if start < 0 || start as usize + spacer.len() > seq.len() {
            return None;
        }
        let w = &seq[start as usize..start as usize + spacer.len()];
        let mut mm = 0usize;
        for (a, b) in spacer.iter().zip(w.iter()) {
            if a.to_ascii_uppercase() != b.to_ascii_uppercase() {
                mm += 1;
                if mm > cap {
                    return None;
                }
            }
        }
        Some(mm)
    }

    /// Best hit per contig per strand, under a mismatch cap.
    fn search(&self, spacer: &[u8], max_mismatch: usize) -> Vec<(String, usize, char, usize)> {
        let mut best: HashMap<(usize, char), (usize, usize)> = HashMap::new();
        for (strand, probe) in [('+', spacer.to_vec()), ('-', revcomp(spacer))] {
            // A spacer with m mismatches over L bases has an exact k-mer somewhere
            // whenever L >= (m + 1) * K; with K = 16 and L >= 32, m <= 1 is guaranteed
            // seedable, and higher m is found opportunistically.
            for (km, qoff) in kmers(&probe) {
                let Some(hits) = self.seeds.get(&km) else { continue };
                for &(cid, toff) in hits {
                    let start = toff as i64 - qoff as i64;
                    if let Some(mm) = self.verify(cid as usize, start, &probe, max_mismatch) {
                        let key = (cid as usize, strand);
                        let entry = best.entry(key).or_insert((usize::MAX, 0));
                        if mm < entry.0 {
                            *entry = (mm, start as usize);
                        }
                    }
                }
            }
        }
        let mut out: Vec<_> = best
            .into_iter()
            .map(|((cid, strand), (mm, pos))| {
                (self.contigs[cid].0.clone(), pos, strand, mm)
            })
            .collect();
        out.sort_by_key(|r| (r.3, r.1));
        out
    }
}

fn main() {
    // Synthetic phage contigs; a 32 bp protospacer is planted in contig_A on the
    // forward strand and its reverse complement in contig_B with two mismatches.
    let mut rng: u64 = 0x5EED;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        b"ACGT"[(rng % 4) as usize]
    };
    let mut a: Vec<u8> = (0..4000).map(|_| next()).collect();
    let mut b: Vec<u8> = (0..4000).map(|_| next()).collect();
    let c: Vec<u8> = (0..4000).map(|_| next()).collect();

    let spacer = b"ACGTTGCAATCGGATCCGTTACGGATCAGTAC".to_vec();
    a[1500..1500 + spacer.len()].copy_from_slice(&spacer);
    let mut drifted = revcomp(&spacer);
    drifted[3] = if drifted[3] == b'A' { b'C' } else { b'A' };
    drifted[27] = if drifted[27] == b'G' { b'T' } else { b'G' };
    b[900..900 + drifted.len()].copy_from_slice(&drifted);

    let idx = ContigIndex::build(vec![
        ("contig_A".into(), a),
        ("contig_B".into(), b),
        ("contig_C".into(), c),
    ]);
    for (contig, pos, strand, mm) in idx.search(&spacer, 3) {
        println!("{contig}\t{pos}\t{strand}\t{mm} mismatches");
    }
}
```

The seeding bound in the comment is the design constraint: with a mismatch cap of *m* and spacer length *L*, an exact *K*-mer seed is guaranteed only when `L >= (m + 1) * K`, so raising the mismatch tolerance for short spacers requires either a smaller *K* (more spurious seeds, more verification work) or spaced seeds. Production pipelines use BLASTn with tuned word size or `minimap2`-class indexing for this step; the structure is identical. Scoring the result is the harder part: a one-mismatch full-length match from a metagenomic array of unknown provenance is weaker evidence than its score suggests, and the common practice of requiring protospacer-adjacent motif consistency removes a large fraction of coincidental hits.

## Receptor-binding proteins

If strain-level specificity is an RBP-receptor interaction, the RBP is where modelling effort belongs.

RBPs are modular. An N-terminal region attaches the protein to the baseplate or tail tube and is conserved within a phage family; a C-terminal region carries the receptor-binding or depolymerase activity and is not. The Ando et al. swap experiments establish the division functionally: in T3/T7-family phages, replacing only the C-terminal region of the tail fibre gene *gp17* transferred host specificity in several directions, while a *Klebsiella* retarget required *gp11* and *gp12* as well as *gp17*, because tail assembly itself constrains which fibres can be installed (*Cell Syst.* 2015, 1(3):187-196, doi:10.1016/j.cels.2015.08.013).

RBPs are also among the fastest-evolving phage proteins, under direct reciprocal selection with the receptor. Three consequences follow. Homology-based annotation identifies RBPs poorly in novel phages, because the diagnostic region is the divergent one. Sequence identity is a bad proxy for shared specificity, so a nearest-neighbour transfer of host range from an annotated RBP is unreliable in exactly the cases it is needed. And structure prediction is unusually hard for this class: fibres are elongated homotrimers built from intertwined β-helices and β-sandwich repeats, where the correct fold requires modelling three chains in register over a long, low-complexity, repetitive region. Phold reports that tail and lysis proteins had lower predicted structure quality than other categories (Bouras, Grigson, Mirdita, Heinzinger et al., *Nucleic Acids Res.* 2026, 54(1):gkaf1448, doi:10.1093/nar/gkaf1448); the general problem of reading confidence from pLDDT and PAE is Ch. 129.

Detection is nonetheless better from structure than from sequence. Dedicated sequence classifiers trained on curated RBP sets (the PhageRBPdetection tooling from the same group) nominate candidate RBPs where generic annotation returns hypothetical proteins; the structure-informed route is covered below. For the receptor side, capsule typing by Kaptive and O-antigen typing provide a discrete label that is a far better predictor than raw genome sequence, which is why the *Klebsiella* model was built around KL-type and why its accuracy collapses when K-locus identity to the training set falls.

RBP swapping remains the principal engineering handle for retargeting, and the Ando results show both its reach and its limits: specificity transferred in several host directions, but some single-gene swaps produced no viable phage at all.

## Resistance and cocktail composition

Bacteria become resistant to a single phage quickly, and by the cheapest available route: loss or modification of the receptor. Capsule-dependent phages select acapsular mutants, LPS-dependent phages select O-antigen truncations, porin-dependent phages select porin knockouts. In the 30-hour growth assays of Kim, Chen, Echterhof, Pennetzdorfer, McBride, Banaei, Burgener, Milla & Bollyky (*Nat. Commun.* 2024, 15:9987, doi:10.1038/s41467-024-53994-9), single-phage-treated *P. aeruginosa* PA14 cultures resumed growth after about 15 hours, and re-challenging a previously exposed strain with the same phage gave a Resistance Index of 90.1% in the DMS3vir case — near-complete resistance after a single exposure.

Two design responses follow, and they are different.

**Non-overlapping receptors.** Phages that select the same resistance mutation are not independent, so a cocktail of them is a single phage with extra manufacturing cost. The operational test is cross-resistance: grow bacteria on phage A, challenge with phage B, and group phages that cross-protect. Kim et al. call these *complementarity groups* and identified four among their *P. aeruginosa* phages. Their three-phage KIM-C1 cocktail (Luz24, OMKO1, PAML-31-1), drawn from different groups, suppressed growth of 81% of 153 clinical isolates planktonically at a >60% suppression threshold; aztreonam alone covered 39%; the combination covered 96% planktonically and suppressed 80% of the same isolates grown as biofilms. Cocktails of three or more phages from different groups suppressed resistance emergence more effectively than single phages or same-group combinations, and a same-group "mocktail" control was less effective in a murine wound model.

**Resistance trade-offs.** Where the receptor also performs a function the bacterium needs, resistance carries a cost that can be exploited. The canonical case is phage OMKO1, which binds the outer-membrane porin OprM, a component of the MexAB-OprM and MexXY-OprM multidrug efflux systems (Chan, Sistrom, Wertz, Kortright, Narayan & Turner, *Sci. Rep.* 2016, 6:26717, doi:10.1038/srep26717). Selecting for OMKO1 resistance selects against functional OprM, which impairs efflux, so the resistant population is more sensitive to the antibiotics those pumps export. A *P. aeruginosa* PAO1 ΔoprM knockout showed significantly greater sensitivity to tetracycline, ceftazidime and erythromycin (p < 0.01) and ciprofloxacin (p < 0.05), and spontaneous phage-resistant mutants of PA14, environmental and clinical isolates showed the same direction of effect; the authors note the resistant mutants' genotypes were not characterised, so the shared-mechanism explanation is inference from the knockout. *Phage steering* generalises this: choose phages whose receptors are virulence factors or efflux components, so that whichever way the population goes it loses something. *Phage-antibiotic synergy* is the adjacent effect, where sub-inhibitory antibiotic exposure increases phage production or lysis; Kim et al. report it as class-dependent, with β-lactams synergistic with most of their phages.

### Cocktail selection as a covering problem

Given an infection matrix over phages and target isolates, plus a receptor or complementarity-group label per phage, cocktail design is a maximum-coverage problem with a group-disjointness constraint and a size budget.

```python
# Maximum-coverage cocktail selection under receptor non-overlap, via MILP.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


def select_cocktail(infect: np.ndarray, groups: np.ndarray, max_phages: int,
                    per_group_max: int = 1, min_hits: int = 1):
    """infect: (P, N) boolean phage-by-isolate infection matrix.
    groups:  (P,) integer receptor / complementarity-group label per phage.
    min_hits: an isolate counts as covered only if this many chosen phages infect it.

    Variables: x in {0,1}^P (phage chosen), y in {0,1}^N (isolate covered).
    Maximise sum(y) subject to  min_hits * y_i <= sum_p infect[p, i] x_p,
                                sum(x) <= max_phages,
                                sum_{p in g} x_p <= per_group_max  for each group g.
    """
    infect = np.asarray(infect, dtype=float)
    n_p, n_i = infect.shape
    n_var = n_p + n_i
    c = np.concatenate([np.zeros(n_p), -np.ones(n_i)])      # milp minimises

    rows, lb, ub = [], [], []
    for i in range(n_i):                                     # coverage linking
        r = np.zeros(n_var)
        r[:n_p] = -infect[:, i]
        r[n_p + i] = float(min_hits)
        rows.append(r); lb.append(-np.inf); ub.append(0.0)

    r = np.zeros(n_var); r[:n_p] = 1.0                       # budget
    rows.append(r); lb.append(0.0); ub.append(float(max_phages))

    for g in np.unique(groups):                              # receptor non-overlap
        r = np.zeros(n_var)
        r[:n_p] = (groups == g).astype(float)
        rows.append(r); lb.append(0.0); ub.append(float(per_group_max))

    res = milp(c=c,
               constraints=LinearConstraint(np.array(rows), np.array(lb), np.array(ub)),
               integrality=np.ones(n_var),
               bounds=Bounds(np.zeros(n_var), np.ones(n_var)))
    if not res.success:
        raise RuntimeError(res.message)
    x = np.round(res.x[:n_p]).astype(bool)
    covered = np.round(res.x[n_p:]).astype(bool)
    return np.flatnonzero(x), covered


rng = np.random.default_rng(3)
n_phage, n_iso = 14, 60
groups = rng.integers(0, 4, size=n_phage)                    # 4 receptor groups
# Isolates carry a receptor profile. Receptor 0 is the permissive one, presented
# by most isolates; a phage infects an isolate presenting its receptor, with
# assay dropout standing in for infections that fail after adsorption.
presented_by = np.array([0.90, 0.30, 0.25, 0.20])
presents = rng.random((n_iso, 4)) < presented_by
infect = np.array([[presents[i, groups[p]] and rng.random() > 0.10
                    for i in range(n_iso)] for p in range(n_phage)])

chosen, covered = select_cocktail(infect, groups, max_phages=3)
print(sorted(groups[chosen].tolist()), covered.sum(), "/", n_iso)      # [0, 1, 2]  58 / 60

# Same budget, group constraint dropped: coverage rises by one isolate and two of
# the three phages share receptor 0, so one mutation defeats two thirds of the mix.
free, covered_free = select_cocktail(infect, np.arange(n_phage), max_phages=3)
print(sorted(groups[free].tolist()), covered_free.sum(), "/", n_iso)   # [0, 0, 1]  59 / 60

# Requiring two independent phages per isolate costs coverage and buys robustness.
robust, covered_robust = select_cocktail(infect, groups, max_phages=4, min_hits=2)
print(sorted(groups[robust].tolist()), covered_robust.sum(), "/", n_iso)  # [0, 1, 2, 3]  26 / 60
```

Three properties of the formulation matter more than the solver. The objective counts isolates, so it optimises breadth and is indifferent to depth: an isolate covered by one phage is scored the same as one covered by three, which is why `min_hits` exists and why it should be at least two for a therapeutic cocktail. The group constraint *reduces* the optimum — unconstrained selection will take the three best phages regardless of receptor, and those are often the three that share the most permissive receptor — so the constraint is paying coverage for resistance robustness, and that exchange rate should be reported rather than hidden. And the matrix entries are assay results, so a zero may mean no interaction or an untested pair; the *Klebsiella* screen's authors note explicitly that not all phages were tested against every isolate, which underestimates false negatives. A covering solution computed over a matrix with missing entries treated as zeros is biased toward phages that happened to be tested widely.

## Annotation

Phage genomes break standard bacterial gene callers, and the failures are structural rather than parametric.

Genomes are gene-dense with short intergenic regions; adjacent genes overlap and some are nested within others; genes are frequently all on one strand; there is no conserved gene set from which to build a universal training model, and a 40 kb genome gives too few genes to estimate start-codon statistics reliably; and a large fraction of proteins have no database homologue, so similarity-based rescue is unavailable. **PHANOTATE** (McNair, Zhou, Dinsdale, Souza & Edwards, *Bioinformatics* 2019, doi:10.1093/bioinformatics/btz265) reformulates calling as a shortest path through a weighted directed graph whose nodes are start and stop codons, with ORF edges (start to in-frame stop), gap edges and overlap edges (stop to an earlier start in another frame on the same strand), ORF weights derived from stop-codon-free probability adjusted by GC frame plot, ribosome-binding-site score and start-codon frequency, a 0.05 strand-switch penalty, and Bellman-Ford over inverted weights. Across 2,133 complete phage genomes it predicted 225,518 genes against 213,101 for GeneMarkS, 211,886 for Prodigal and 211,278 for Glimmer, with about 82% agreement among the four and 15,105 genes (about 6%) found by PHANOTATE alone. The paper reports no accuracy against ground truth, because there is none: GenBank annotations are not a reference and no proteomics was available, so the evidence for the unique calls is indirect (about 23% of predicted proteins matched nr at E < 10⁻¹⁰; metagenomic read-mapping gave unique ORFs a profile between predicted proteins and non-coding ORFs, which the authors describe as suggesting but not confirming that they are real).

**Stop-codon reassignment** breaks calling differently. Some phage lineages read TAG as glutamine (translation table 15) or TGA as tryptophan (table 4), so a caller assuming table 11 truncates every gene at the first reassigned codon. Cook, Telatin, Bouras, Camargo, Larralde, Edwards & Adriaenssens (bioRxiv 2023.12.19.572299) predict the table before calling: 49 of the INPHARED cultured genomes (0.24%) and 666 human-gut vOTUs (1.2%) use table 15, and 27 (0.13%) and 46 (0.08%) respectively use table 4. Assuming table 11 on a table-15 genome dropped median gene length from 481 to 287 bp in UHGV and from 550 to 318 bp in INPHARED, and median coding capacity from 90.0% to 66.8% and 89.8% to 69.0%; the major capsid protein was identified in 407 of 715 (56.9%) table-15 genomes under table 11 against 475 (66.4%) under table 15. The prevalence is low and the per-genome damage is total, which is the worst combination for a pipeline: a rare failure that produces plausible-looking output.

**The hypothetical fraction** is the standing problem. On 1,419 INPHARED genomes (148,194 CDS), Pharokka annotated 34.7% of coding sequences with MMseqs2 and 37.7% with PyHMMER against the PHROG profile set, leaving around 62-65% unannotated. Phold replaces homology search with structural search: ProstT5 converts each amino-acid sequence into predicted Foldseek 3Di structural tokens via a two-layer CNN over the model's embeddings, and Foldseek compares those against a database of about 1.36 million phage protein structures, transferring the top non-hypothetical hit. Phold annotated 49.4% of CDS with ProstT5 and 51.5% using ColabFold structures, with median per-phage annotation of 54.3% and 56.3% respectively, rising to 64% with Phynteny. An independent *Pseudomonas* study found Pharokka annotated 27% of cluster representatives across 10,498 protein clusters from 887 phages, while Foldseek search against PDB, AlphaFold DB and Phold gave at least one significant match for 69% of the remaining clusters, converting to 29% annotated by best hit and 40% after adding UniProt protein names (bioRxiv 2025.07.17.665397). Both benchmarks use predicted structures as pseudo ground truth, so they measure agreement with a reference pipeline rather than experimentally verified function. Structural search of sequence space is Ch. 81.

### Lifestyle prediction as a release criterion

For therapy, the annotation that matters most is whether the phage is temperate. **BACPHLIP** (Hockenberry & Wilke, *PeerJ* 2021, 9:e11396, doi:10.7717/peerj.11396) runs HMMER3 over six-frame translations for 206 lysogeny-associated Conserved Domain Database profiles (integrase, recombinase, transposase, excisionase and related terms, filtered from 371 candidates) and classifies with a random forest trained on 634 phages from Mavrich & Hatfull (2017). On 423 held-out phages it reached 98.3% accuracy against 79% for PHACTS and 95.5% for the Mavrich-Hatfull method, and 96.5% on a 157-genome phylogenetically independent subset against 82% for PHACTS.

The caveat is the operative part. BACPHLIP was built for complete genomes, and on fragmented assemblies the lysogeny domains may simply be absent, so the error is asymmetric in the dangerous direction: a fragment predicted temperate is probably temperate, a fragment predicted virulent may be a temperate phage with its integrase in a missing contig. Training is also biased toward *Caudovirales* of Actinobacteria, Gammaproteobacteria and Bacilli, and the authors caution against predicting lifestyles for phages of other host groups. PhaTYP and related language-model classifiers extend coverage to fragments but inherit the same label source.

A therapeutic candidate's annotation-based release criteria are therefore: a complete, closed genome (MAG-grade assembly is insufficient, Ch. 86); no integrase, excisionase, recombinase or repressor module and no attachment site; no toxin, virulence or antimicrobial-resistance gene, screened against VFDB and CARD; no generalised-transduction-associated packaging signature that would move host DNA; and a lifestyle call consistent across methods. A phage failing only the lysogeny criterion is a candidate for engineering rather than a rejection.

## Engineering

Four routes install a designed genome into a working phage particle, and the bottleneck is always the final rebooting step rather than the DNA construction.

**Yeast-based assembly and rebooting.** Overlapping genome fragments are co-transformed with a linearised yeast artificial chromosome into *S. cerevisiae*, assembled by gap repair, and the resulting yeast-maintained genome is transformed into a permissive bacterial host which restarts the life cycle (Ando et al., *Cell Syst.* 2015). Because assembly happens in a host the phage cannot kill, the design need carry no selectable marker and need not be viable at the assembly stage, which decouples genome engineering from phage fitness. Assembly succeeded for roughly 25% or more of clones for constructs of up to 11 fragments, over T3/T7-family genomes of 38-45 kb.

**Rebooting in cell-wall-deficient hosts.** Gram-positive cell walls prevent transfer of large genomes: walled *Listeria* accepts only supercoiled plasmids up to about 10 kb and poorly, and a 35.8 kb phage genome cannot be electroporated at all. Kilcher, Studer, Muessner, Klumpp & Loessner (*PNAS* 2018, 115(3):567-572, doi:10.1073/pnas.1714658115) transfect genomic DNA into wall-less *L. monocytogenes* L-form cells by PEG-mediated transfection, then release progeny by osmotic lysis. They rebooted eight *Listeria* phages plus, across genus boundaries, *Bacillus* phages TP21-L (37.46 kb) and Bastille (153.96 kb) and *Staphylococcus* phages 2638A (41.32 kb) and K (127.40 kb). Synthetic genomes rebooted at higher efficiency than native DNA (detection limit 1.1 pg versus 2.6 pg for native P35, about 66,000 genomes), and sequencing of rebooted clones found a single noncoding point mutation across four clones.

**Cell-free rebooting.** A TXTL reaction synthesises infectious particles from genomic DNA with no host at all. Rustad, Eastlund, Jardine & Noireaux (*Synth. Biol.* 2018, 3(1):ysy002, doi:10.1093/synbio/ysy002) assembled T4 (168,903 bp) in a single-tube batch reaction, following earlier TXTL synthesis of MS2, ΦX174 and T7, reaching 10⁷-10⁹ PFU/mL with most synthesis between 2 and 4 hours and a plateau at 6-10 hours. The yield corresponds to about 1.66 × 10⁻³ phage per genome added, PEG8000 concentration moves yields by orders of magnitude, and added dNTPs did not raise yield, suggesting no genome replication in the reaction. Cell-free rebooting removes the host-permissiveness constraint entirely, which is its point: a genome designed for a host that cannot be transformed can still be booted.

**Recombination in the infected cell.** BRED (bacteriophage recombineering of electroporated DNA) co-electroporates phage genomic DNA with a targeting substrate into a recombineering-proficient host, producing mixed plaques that are screened for the edit; it was developed in mycobacteriophages and does not require assembly of the whole genome. CRISPR-Cas counter-selection makes the screen a selection: a Cas nuclease programmed against the wild-type sequence kills unedited progeny, so the edited genome dominates the lysate. This is the practical route for small edits (deleting a lysogeny module, swapping an RBP C-terminal region, inserting a reporter or a payload) in phages with no assembly-and-reboot protocol.

**Lysogeny-module deletion** is the standard application. Deleting the integrase, excisionase and repressor converts a temperate phage into an obligately lytic one, which is how a phage with the right host range but the wrong lifestyle becomes a candidate. The deletion must be verified to be non-revertible and to have removed the attachment site, since a residual *attP* with a host-encoded integrase is a recombination substrate.

Genome-scale generative design of phages with sequence models is Ch. 153.

## What is validated, and what is not

Design platforms advertise end-to-end prediction: genome in, host range and therapeutic recommendation out. The validated components are narrow. Gene calling, structural annotation transfer and lifestyle classification on complete genomes are validated against reference annotations and perform as reported. Genus-level host assignment is validated at a stated FDR, on a split that overstates generalisation. Cross-resistance grouping is validated experimentally, by the assay that defines it. Rebooting and RBP swapping are validated by the resulting phages.

Not validated: strain-level host-range prediction from sequence, where the best published result is a top-five shortlist with about 19% precision within one species and one receptor class; prediction of whether a given defence-system complement will block a given phage, which the *Klebsiella* study could not correlate at all; prediction of resistance trajectory and therefore of cocktail durability in a patient, as opposed to in a 30-hour flask; and any in-silico substitute for the phenotypic screen against the patient's own isolate, which remains the gating step in every documented case.

Regulatory practice reflects that. Personalised preparations in Belgium are supplied under the magistral route: a pharmacist prepares a product for a nominal patient under a doctor's responsibility, against an internal monograph defining the phage active pharmaceutical ingredient and certificates of analysis from an approved laboratory, which avoids requiring each phage to be separately authorised and relaxes Good Manufacturing Practice compliance (Pirnay, Verbeken, Ceyssens, Huys, De Vos, Ameloot & Fauconnier, *Viruses* 2018, 10(2):64, doi:10.3390/v10020064). Conventional trials are hard for a self-amplifying agent whose composition is patient-specific: in PhagoBurn one cocktail batch took 20 months to manufacture, and because each product targeted a single species, physicians were reluctant to enrol patients at all.
