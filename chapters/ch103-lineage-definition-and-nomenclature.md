# Chapter 103 - Lineage Definition and Nomenclature

- [Pango: designation rules and the shape they impose](#pango-designation-rules-and-the-shape-they-impose)
- [Assignment maps a sequence to a label by modelling the label](#assignment-maps-a-sequence-to-a-label-by-modelling-the-label)
- [Nextstrain clades and Nextclade are a different system at a different grain](#nextstrain-clades-and-nextclade-are-a-different-system-at-a-different-grain)
- [Measured disagreement, and version pinning as a methodological requirement](#measured-disagreement-and-version-pinning-as-a-methodological-requirement)
- [Incomplete genomes bias assignment toward ancestral lineages](#incomplete-genomes-bias-assignment-toward-ancestral-lineages)
- [WHO labels sit above the phylogeny, not inside it](#who-labels-sit-above-the-phylogeny-not-inside-it)
- [Bacterial typing: why MLST looks the way it does](#bacterial-typing-why-mlst-looks-the-way-it-does)
- [cgMLST: the scheme, the allele database, and why profiles do not travel](#cgmlst-the-scheme-the-allele-database-and-why-profiles-do-not-travel)
- [The pairwise allelic distance under missing data](#the-pairwise-allelic-distance-under-missing-data)
- [wgMLST, accessory content and the resolution-applicability tradeoff](#wgmlst-accessory-content-and-the-resolution-applicability-tradeoff)
- [SNP distance and allelic distance are sensitive to different things](#snp-distance-and-allelic-distance-are-sensitive-to-different-things)
- [Thresholds become operational definitions, and the evidence is thin](#thresholds-become-operational-definitions-and-the-evidence-is-thin)
- [Where all of this breaks](#where-all-of-this-breaks)

A phylogeny is continuous. Every internal node is a candidate lineage, every branch a candidate boundary, and nothing in the tree marks where one named group should end. A nomenclature cuts that continuum into named pieces, and the cut is a human decision taken for a human purpose: so that two epidemiologists in different countries can say "B.1.1.7" or "ST131" and mean the same organisms. Nomenclature optimises communication, not inference.

The consequence propagates silently. A lineage frequency series, a growth-rate estimate, a cluster-based outbreak alert — each treats the label as if it denoted a natural kind with a fixed extension, when it denotes a committee's or a threshold's decision at a particular moment, implemented by a tool of a particular version. Two errors compound and are routinely conflated: *designation* error, where the label set itself is wrong, incomplete or revised, and *assignment* error, where a sequence is mapped to the wrong member of a correct label set.

Phylogenetic inference is Ch. 93 and parsimony placement onto mutation-annotated trees Ch. 94; both are taken as given. Pangenome graphs are Ch. 34, locus homology Ch. 95, assembly Ch. 29-33, variant calling Ch. 38-41. Defining a cluster is the subject here; inferring transmission inside one is Ch. 105.

## Pango: designation rules and the shape they impose

The Pango system (Rambaut et al., *Nat. Microbiol.* 2020, 5:1403; named "Pango" in the addendum, *Nat. Microbiol.* 2021, 10.1038/s41564-021-00872-5) was built for an epidemic in progress. A lineage is designated when the candidate clade "exhibits one or more shared nucleotide differences from the ancestral lineage" and its genomes share at least one nucleotide change among them, when it "comprises at least five genomes with >95% of the genome sequenced", and with "a bootstrap value >70% for the lineage defining node". Over those mechanical criteria sits a selection principle: "classification should focus on those that have exhibited onward spread in the population", the shared-change requirement serving to "focus attention only on lineages with evidence of on-going transmission". The nomenclature "is not intended to represent every evolutionary change in SARS-CoV-2".

That principle is the system's defining property and its chief source of downstream trouble. A monophyletic, well-supported, genetically distinct clade with no evidence of spread does not get a name; a clade that spreads does. The label set is a partition not of genetic diversity but of *epidemiologically salient* diversity, with salience judged retrospectively by people reading a tree, so a lineage exists in the nomenclature only once someone has noticed it and filed an issue.

Names are hierarchical and dotted, descending from the root haplotypes A and B, each descendant taking its parent's name plus a dot and the next free number. The process "can proceed for a maximum of three sublevels (e.g. A.1.1.1)", after which "new descendent lineages are given a letter" in "English alphabetical sequence from C". The cap exists because an uncapped dotted path grows without bound; the alias keeps names sayable. `BA` aliases `B.1.1.529` and `JN` aliases `B.1.1.529.2.86.1`. Aliases chain, so expanding a current name takes repeated substitution — the deepest in `alias_key.json` on the `cov-lineages/pango-designation` main branch, `QM`, expands to `B.1.1.529.2.86.1.1.11.1.1.1.3.8.1.2.1.2.1`, eighteen numeric levels below `B` and five chained aliases deep.

Recombinants take an `X` prefix assigned in sequence, with parents recorded in `lineage_notes.txt` (`XD` is "Recombinant lineage of Delta and BA.1"). Recombinant descendants exceeding the cap get ordinary aliases expanding to an `X`-rooted path (`EG` aliases `XBB.1.9.2`), and recombinants of recombinants exist (`XDV` lists `XDE` and `JN.1`). On the current main branch `lineage_notes.txt` holds 6,355 entries, 295 marked withdrawn and 1,114 of the active names `X`-prefixed; `alias_key.json` holds 622 keys, 425 ordinary aliases and 195 recombinant parent lists.

Curation is public and slow: lineages are proposed as issues with supporting sequences and a tree, then accepted or rejected by the designation team, and withdrawn names are never reused. Designation therefore lags circulation by weeks to months, and is formally distinct from assignment: "designation" is "a formal, definitive statement about lineage membership of a genome", restricted to genomes with under 5% missing or ambiguous sites outside the UTRs, whereas "assignation" is "an estimate or inference of the lineage to which a sequence most likely belongs" (O'Toole et al., bioRxiv 2021.08.10.455799). Assignment tools exist because designation cannot keep pace and most deposited genomes fail the coverage criterion.

## Assignment maps a sequence to a label by modelling the label

pangoLEARN treated assignment as supervised classification. Sequences were "represented as a vector of one-hot encoded nucleotides" with invariant sites dropped, and a scikit-learn decision tree was fitted to the designation list, chosen over logistic regression and random forests because its decisions are easier to inspect (O'Toole et al., *Virus Evol.* 2021, 7:veab064). On simulated divergence from lineage representatives, "At 100 per cent identity, pangolin correctly assigns 94 per cent of lineages", and "95 per cent of correct assignments occur when simulated divergence is 98.8 per cent identity or more".

Two weaknesses follow from the architecture. A classifier emits only labels it was trained on, so a lineage designated after the last model release is unassignable until retraining — designation lag becomes assignment failure. And the model has no notion of the hierarchy it predicts into: `AY.4` and `AY.4.2` are two of several thousand flat classes, with no constraint that a misassignment land on a relative. pangoLEARN was documented to overcall `AY.4` during the Delta wave, and greater pairwise SNP distances were found between genomes it assigned to one lineage than between those pUShER assigned to one lineage (de Bernardi Schneider et al., *Virus Evol.* 2024, 10:vead085; preprint bioRxiv 2023.05.26.542489).

pUShER instead places the query on a pruned UShER tree by maximum parsimony (Ch. 94) and reports the lineage of the attachment point. Because Pango is a phylogenetic nomenclature, model and label system are then the same kind of object, and placement error degrades along the tree rather than arbitrarily. The case for the switch, across 66,411 Californian and New York genomes and two global samples, rests on stability rather than headline accuracy: over five `pangolin` versions, 97% of sequences received at most two distinct pUShER calls against 81% for pangoLEARN, and 27% of pangoLEARN-assigned sequences had at least one *non-permitted* change — a reassignment to a lineage that is not a descendant of the previous call — against 7% for pUShER. MAPLE, an independent maximum-likelihood placement method, recovered 91.44% of pUShER's calls and 89.56% of pangoLEARN's (adjusted Rand indices 0.936 and 0.925), 86.9% and 87.3% of mismatches being ancestor-descendant pairs one or two levels apart rather than real disagreements about placement.

A third mechanism sat over both: `scorpio` matches hand-curated mutation constellations and, before v4.1, overrode the statistical assignment on conflict, covering designation lag in under 1% of cases. It worked until early BA.4 and BA.5 genomes of low quality lacked their lineage-defining mutations, at which point it overrode correct BA.4/BA.5 calls with BA.2.

```bash
# UShER placement, the default since pangolin v4. --skip-designation-hash forces
# a genuine assignment rather than a lookup of the sequence's own designation,
# which is the only honest setting when benchmarking an assigner.
pangolin --analysis-mode usher --skip-designation-hash \
         --threads 8 --outfile pangolin_usher.csv consensus.fasta

# Pin everything that can change the answer, and record it beside the output.
pangolin --all-versions > pangolin_versions.txt
```

## Nextstrain clades and Nextclade are a different system at a different grain

Nextstrain clades are a coarse layer, named by estimated year of emergence plus a letter (`19A`, `20A`, `21K`). A clade is named on any one of four criteria: a WHO Greek-letter label is assigned; it reaches ">20% global frequency for 2 or more months"; ">30% regional frequency" over the same period; or "consistent >0.05 per day growth in frequency where it's circulating" having reached 5% regionally. The last three additionally require "multiple mutations in S1 or particular mutations of known biological relevance". Each clade corresponds to a Pango lineage and is written with it in parentheses, and the Nextstrain team states plainly that "Nextstrain clades are coarser than the fine grained Pango lineages". Thresholds on circulating frequency and growth make this a different discretisation from Pango's "has it spread at all" rule, so the two are not nested refinements of one another.

Nextclade (Aksamentov, Roemer, Hodcroft & Neher, *J. Open Source Softw.* 2021, 6:3773) does reference-based alignment and mutation calling, places the query on a reference tree of around 3,000 sequences weighted toward widespread and recent lineages, and reports the clade of the attachment point. It can also emit Pango lineages, by labelling every internal node of that tree through `treetime` ancestral reconstruction over a pseudo-sequence encoding of the lineage hierarchy. Nextclade's QC metrics (private mutations, mutation clusters, missing data, mixed sites, frameshifts, premature stops) do work no assigner does: they flag sequences whose assignment should not be trusted, a different question from which label is most likely.

## Measured disagreement, and version pinning as a methodological requirement

The validation Nextstrain publishes for its Pango classifier is the clearest available quantification of how far assigners diverge, and it is worth reading past its own summary. Against the designation list, weighted by each lineage's frequency in GISAID, correct-call rates for the past 12 months were 97.8% (Nextclade), 98.0% (pangoLEARN) and 99.7% (UShER), and over all time 95.6%, 97.6% and 99.7%. The errors are structured: Nextclade is "too general" when it errs (1.7% one level too general over 12 months, 3.8% over all time), while "pangoLEARN has a tendency to be over-specific, i.e. to call lineages too deep in the tree". The page's headline — "UShER is the most accurate method with 99.7%" — carries an immediate caveat from its own authors, that UShER's rarity of error "may be partially a result of overfitting, due to the fact that UShER's tree is used to designate lineages".

The second benchmark on the same page inverts the ranking. Scored against a majority consensus of the three methods rather than against designations, correct-call rates become 97.7%/95.8% (Nextclade), 95.7%/96.0% (UShER) and 99.0%/98.7% (pangoLEARN), with UShER now most often one level too specific (2.2%/2.1%). The authors do not hide the circularity: "the consensus isn't necessarily correct. pangoLEARN might just often err in the same way as Nextclade, when it disagrees with UShER." One quarter of UShER's disagreements with that consensus are a single recurring case, UShER calling `BA.1` where the consensus calls `BA.1.1`. Two benchmarks on the same data rank the same three tools in opposite orders, because each benchmark's ground truth is partly produced by one of the tools being scored.

Pairwise agreement carries the fewest assumptions. On a GISAID subsample, agreement over all time was 93.2% (Nextclade-pangoLEARN), 90.5% (Nextclade-UShER) and 94.2% (pangoLEARN-UShER); over the last 12 months, 95.5%, 92.3% and 94.3%. All three agreed on 89% of a random sample of GISAID, rising to 91% from February 2021 onward, with genuine three-way disagreement for 0.4%. Four sources are distinguishable: label systems that are not interconvertible; granularity, most disagreements being parent-child pairs, so the tools agree about the tree and differ about how deep to commit; reference content, Nextclade's tree omitting rare early lineages that "cannot ever be assigned"; and uncertainty handling — "Nextclade's placement algorithm breaks ties arbitrarily without informing the user, while UShER outputs the lineages of all possible most parsimonious placements."

A lineage frequency series is therefore a property of a tool version as much as of an epidemic. That validation was itself run with Nextclade CLI 1.10.2 at pango-designation v1.2.123 against pangolin 3.1.20 with pangoLEARN at v1.2.124 — two tools built against *different* designation releases, in a study designed to compare them. A series assembled over a year of rolling releases mixes label sets differing by hundreds of designations, and the apparent rise of a sublineage can be an artefact of its designation date. Pinning tool, dataset and designation versions, and recording all three with the output, is what makes the series mean anything.

## Incomplete genomes bias assignment toward ancestral lineages

`pangolin` filters on a minimum length (default 10,000 bases) and a maximum fraction of N bases (default 50%), reporting `None` outside those bounds; Nextclade emits a call regardless, which makes its output more complete and its completeness less informative.

The mechanism is explicit in pangolin's own description: the machine-learning approach "does not natively handle ambiguous data", so ambiguous sites are replaced with the reference nucleotide, which the authors note "may" lead to "more rootward (basal) lineage assignments for sequences with low coverage". Substituting the reference at an undetermined site substitutes the ancestral state, and a genome with its lineage-defining sites masked is, to a classifier, a genome without those mutations. Beyond 24% ambiguity, `minimap2` fails to map at all.

Placement methods fail differently rather than not at all. In the five-version comparison, pangoLEARN calls per sequence were roughly independent of genome coverage, whereas pUShER produced more non-permitted changes, and so more distinct calls, as coverage fell — read by the authors as "the expected higher phylogenetic placement uncertainty of less complete genomes". A classifier that silently fills in the reference looks stable at low coverage and is wrong; a placement method looks unstable and is honest about why.

The bias is not random with respect to anything epidemiologically interesting. Coverage tracks viral load, which tracks time since onset, specimen type, transport and laboratory, all of which track who gets sampled (Ch. 102), so a frequency series over all deposited genomes under-represents recently designated descendant lineages in exactly the settings that sequence poorest.

```bash
# Reference-based mutation calling, clade assignment and QC in one pass.
nextclade dataset get --name sars-cov-2 --output-dir data/sars-cov-2
nextclade run --input-dataset data/sars-cov-2 \
              --output-tsv nextclade.tsv --output-tree auspice.json \
              consensus.fasta
# qc.overallStatus, qc.missingData.score, privateNucMutations.totalPrivate and
# coverage decide whether the clade and lineage columns are worth reading.
```

## WHO labels sit above the phylogeny, not inside it

The Greek-letter labels are a third layer with a fourth purpose. WHO "began assigning simple, easy-to-say labels for key variants" from May 2021, to "prioritize global monitoring and research, and to inform and adjust the COVID-19 response", under a naming scheme proposed for public discourse rather than as a replacement for phylogenetic nomenclature (Konings et al., *Nat. Microbiol.* 2021). Alpha, Beta, Gamma and Delta mapped to B.1.1.7, B.1.351, P.1 and B.1.617.2.

The mapping is one label to one lineage *and all its descendants*, which is why the layer cannot be refined: Omicron covers everything under B.1.1.529, recombinants of its descendants included, and has never been subdivided. The layer is a risk assessment rather than a classification — variant under monitoring, of interest and of concern are tiers of surveillance priority, revised as evidence accumulates, and a lineage moves between them without any change to its phylogenetic position. WHO's tracking page as of this writing lists no currently circulating VOCs, one VOI (JN.1, from December 2024) and five VUMs as of 19 November 2026: PQ.16.1.1, NB.1.8.1, XFG, BA.3.2 and PJ.2.1 — one of them a recombinant.

## Bacterial typing: why MLST looks the way it does

Multilocus sequence typing (Maiden et al., 1998, *PNAS* 95:3140) solved an interoperability problem, not a resolution problem. Band-pattern methods produced results depending on gel, enzyme batch and operator, shareable only as images. MLST replaced the pattern with a sequence, and sequence is portable: a laboratory anywhere obtains the same string and looks it up in the same table.

The design is shaped by Sanger sequencing — seven housekeeping loci, each represented not by its whole coding sequence but by an internal fragment short enough to read in one or two reactions. In the *Klebsiella pneumoniae* scheme the typed fragments run 318-501 nt against full coding sequences of 747-4,029 nt (Ovsepian et al., bioRxiv 2025.11.25.689980). Each distinct fragment sequence gets an integer allele number — *any* new sequence is a new allele, with no similarity threshold — and the seven-integer vector gets a sequence type. Clonal complexes group STs differing at no more than one or two loci.

Housekeeping loci were chosen because purifying selection makes them accumulate variation slowly, which is what makes STs stable enough to be a long-term identity. The same property is the resolution ceiling: about 3 kb of conserved sequence cannot separate isolates a few months of transmission apart. The ceiling is also non-uniform. In a 3,686-genome *Campylobacter jejuni* panel, 78.2% of 227 STs had all members in one cgMLST cluster at the point of highest congruence, but of 39 clonal complexes "only 25% had all the respective samples integrated in the same cluster", with "almost two thirds of the CCs" dispersed across three or more (Mixão et al., medRxiv 2024.07.24.24310933). In 2,974 *Salmonella enterica* genomes the same study found only about 30% of serotypes in one-to-one correspondence with a cgMLST cluster. Treating a CC or a serotype as a clade is a modelling error of measured magnitude.

```bash
# Seven-gene ST from an assembly, then the same call from reads for samples
# that were never assembled (stringMLST: Gupta, Jordan & Rishishwar,
# Bioinformatics 2017, 33:119).
mlst --scheme kpneumoniae --threads 8 assembly.fasta
stringMLST.py --predict -1 R1.fq.gz -2 R2.fq.gz \
              -P kpneumoniae/kpneumoniae -k 35 -o stringmlst.tsv

# Salmonella serovar, a separate label system again: SISTR from an assembly
# (Yoshida et al., PLoS ONE 2016), SeqSero2 from reads.
sistr --qc -f tab -o sistr.tsv -m assembly.fasta
SeqSero2_package.py -t 2 -i R1.fq.gz R2.fq.gz -m k -p 8 -d seqsero2_out
```

## cgMLST: the scheme, the allele database, and why profiles do not travel

Core-genome MLST (first applied to the 2011 *E. coli* O104:H4 outbreak, Mellmann et al., 2011, *PLoS ONE* 6:e22751) extends gene-by-gene typing to thousands of loci. A scheme is a fixed, ordered set of loci plus, for each, a database of every allele sequence seen so far; allele calling maps an assembly to a vector of allele identifiers, and comparing two vectors gives an allelic distance.

Scheme construction is a core-genome definition problem: which loci are present in enough members of the species to be typed across all of them. `chewBBACA` (Silva et al., *Microb. Genom.* 2018, 10.1099/mgen.0.000166; v3 in Mamede et al., *Genome Med.* 2026, 18:51) calls coding sequences with Prodigal, clusters them by all-against-all BLASTP at a pairwise BLAST Score Ratio of at least 0.6, and derives a cgMLST scheme by keeping loci present in a chosen fraction of strains, "typically 95%-99%". Calling classifies each locus outcome: `EXC` exact match, `INF` inferred new allele, `LNF` locus not found, `ASM`/`ALM` an allele more than 20% smaller or larger than the locus length mode, `NIPH`/`NIPHEM` a paralogous hit with two CDSs matching alleles of one locus, `PLOT` a match running off a contig end. Every non-`EXC` category becomes a missing value, and they mean different things: `PLOT` is an assembly problem, `NIPH` a biology problem, `ALM` a convention.

Allele identifiers are the portability failure. An allele number is an index into one database's insertion order; it carries no sequence information and no relation to another database's numbering. A profile is comparable only within one scheme *and* one allele database, and the scheme definition is itself algorithm-dependent — "the definition of locus is currently dependent on the algorithm used for comparing loci and defining the schema, hampering the comparison between different GbG approaches". PubMLST and BIGSdb (Jolley & Maiden, 2010, *BMC Bioinformatics* 11:595), BIGSdb-Pasteur, EnteroBase and cgMLST.org each maintain their own nomenclature, and alleles deposited in one cannot be matched to another's "due to different allele calling algorithms ... or scheme loci" (de Thoisy et al., bioRxiv 2026.11.26.769085). The distributed-cgMLST response names an allele by the MD5 hash of its nucleotide sequence, making identical sequences identical identifiers everywhere at the cost of no shared genotype nomenclature (Zhong et al., *Nat. Commun.* 2023, 14:7706).

How much a database's growth matters is now measured. CoreProfiler was run on 89 *K. pneumoniae* genomes against a BIGSdb-Pasteur `scgMLST629_S` snapshot (629 loci, 640,296 allele sequences) frozen 19 months before the same genomes were typed against the live nomenclature. Of 55,981 locus calls, 50,381 (90.0%) hit an existing identifier, all matching BIGSdb-Pasteur; the other 10.0% went to new-allele inference, yielding 1,289 distinct novel sequences. For 836 of those the live database had meanwhile defined an allele, and all but one matched. The exception is instructive: locus `ycfS_S` has two in-frame START codons six bases apart, and the two tools delineated the allele from different ones. For the remaining 453 the reference defined no allele, their length falling outside the locus's ±5% window.

Callers disagree on identical input too, systematically rather than randomly: chewBBACA predicts coding regions then matches them to the scheme, while BIGSdb aligns scheme alleles directly against contigs, so running chewBBACA on the EnteroBase *E. coli* scheme "systematically led to around 2% of loci" behaving differently from that schema's own caller (Mixão et al.).

```bash
# Build a wgMLST schema, then reduce it to core loci present in >=95% of a
# reference panel. The schema is one artefact; the allele database it accrues
# is a second artefact, local to this installation.
chewBBACA.py CreateSchema -i genomes/ -o schema_seed --ptf Kpneumoniae.trn \
    --cpu 16 --blast-score-ratio 0.6
chewBBACA.py AlleleCall -i genomes/ -g schema_seed/schema_seed -o calls_wg --cpu 16
chewBBACA.py RemoveGenes -i calls_wg/results_alleles.tsv \
    -gl calls_wg/paralogous_counts.tsv -o calls_wg/no_paralogs.tsv
chewBBACA.py ExtractCgMLST -i calls_wg/no_paralogs.tsv -o cgmlst --threshold 0.95
# cgmlst/cgMLSTschema.txt lists the retained loci; results_statistics.tsv gives
# the EXC/INF/LNF/PLOT/ASM/ALM/NIPH breakdown that decides which calls to trust.
```

## The pairwise allelic distance under missing data

Everything above arrives at one matrix, and this is where cgMLST comparisons go wrong in practice. The conventional allelic distance is a Hamming distance over allele identifiers — each differing locus contributes one, whether the alleles differ by one base or fifty (de Ruvo et al., cgDist, bioRxiv 2025.10.16.682749). Missing calls have no conventional treatment, and the two defensible choices give different numbers.

Ignoring missing loci pairwise counts only loci called in both profiles, scoring each pair on the evidence available for it. That uses the data maximally and makes distances non-comparable: a pair sharing 1,700 loci and a pair sharing 700 are measured on different instruments and compared against one threshold. Filtering columns globally drops every locus not called in enough samples and scores all pairs over the survivors, which makes distances comparable and lets one bad assembly delete evidence for every pair. cgDist implements the former with a `min_loci` floor below which no distance is emitted, plus sample and locus completeness thresholds (θ_s, θ_ℓ) for the latter; EnteroBase's HierCC builds its minimum spanning tree on "a special distance metric that minimizes the topological distortion due to missing genes" (Zhou, Charlesworth & Achtman, bioRxiv 2020.11.25.397539).

```python
import numpy as np

MISSING = 0  # reserved: 0 is never a valid allele identifier


def pairwise_ignoring_missing(profiles, min_shared=1):
    """Allelic distance over loci called in BOTH profiles.

    Returns (D, shared). D[i, j] counts shared loci carrying different alleles;
    it is NaN where fewer than `min_shared` loci are shared, because a distance
    measured over a handful of loci is not a distance.
    """
    P = np.asarray(profiles)
    called = P != MISSING
    n = P.shape[0]
    D = np.full((n, n), np.nan)
    S = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        both = called[i] & called                               # (n, L)
        S[i] = both.sum(axis=1)
        d = np.logical_and(P[i] != P, both).sum(axis=1).astype(float)
        d[S[i] < min_shared] = np.nan
        D[i] = d
    np.fill_diagonal(D, 0.0)
    return D, S


def pairwise_column_filtered(profiles, min_locus_call_rate=1.0):
    """Allelic distance over one fixed set of loci, identical for every pair.

    Loci called in fewer than `min_locus_call_rate` of samples are dropped for
    everyone; over the retained columns a remaining missing call counts as a
    difference, so no pair is scored on evidence another pair lacks.
    """
    P = np.asarray(profiles)
    keep = (P != MISSING).mean(axis=0) >= min_locus_call_rate
    Q = P[:, keep]
    n = Q.shape[0]
    D = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        D[i] = (Q[i] != Q).sum(axis=1)
    return D, int(keep.sum())
```

Cluster definitions come from such a matrix by single-linkage clustering at a threshold. Single linkage is the convention because it is the only linkage under which a new isolate can extend a cluster without recomputing existing assignments, which is what static cluster names require; HierCC's production mode attaches each new genome to a precalculated tree "without changing the cluster assignment of any existing genome". The cost is transitivity.

```python
def single_linkage(D, threshold):
    """Connected components of the graph with an edge wherever D <= threshold.

    NaN is never an edge, so a pair with too little shared evidence cannot join
    directly -- but it can still join through a third isolate, which is how
    poor-quality genomes enter clusters they were excluded from pairwise.
    """
    n = D.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            d = D[i, j]
            if d == d and d <= threshold:        # d == d rejects NaN
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)

    roots, labels = {}, np.empty(n, dtype=np.int64)
    for i in range(n):
        labels[i] = roots.setdefault(find(i), len(roots))
    return labels
```

Six isolates on a 1,748-locus scheme, one a poor assembly with 60% of loci uncalled:

```python
rng = np.random.default_rng(11)
L, n = 1748, 6                                  # Listeria cgMLST scheme size
P = np.tile(rng.integers(1, 40, size=L), (n, 1))
for i, k in {1: 4, 2: 9, 3: 26, 4: 31, 5: 6}.items():   # true differences from 0
    P[i, rng.choice(L, k, replace=False)] += 100
for i in range(n):                              # routine per-isolate dropout
    P[i, rng.choice(L, rng.integers(5, 40), replace=False)] = MISSING
P[5, rng.choice(L, int(0.60 * L), replace=False)] = MISSING   # poor assembly

D_pair, shared = pairwise_ignoring_missing(P, min_shared=int(0.5 * L))
D_col, kept = pairwise_column_filtered(P, min_locus_call_rate=1.0)
for t in (7, 10):
    print(t, single_linkage(D_pair, t).tolist(), single_linkage(D_col, t).tolist())
```

```text
loci retained by the column filter: 637 of 1748
ignoring missing (row 0): [ 0.  4.  9. 25. 30. nan]
column filtered   (row 0): [ 0  1  3 13  9  3]
threshold  7: ignoring-missing [0, 0, 1, 2, 3, 4]   column-filtered [0, 0, 0, 1, 2, 0]
threshold 10: ignoring-missing [0, 0, 0, 1, 2, 3]   column-filtered [0, 0, 0, 1, 0, 0]
```

Same isolates, same scheme, same threshold of 7: five clusters under one convention, three under the other. Ignoring missing loci recovers the true differences (4, 9, 25, 30) and refuses to score isolate 5 at all, because 674 shared loci falls below the floor. Column filtering at a 100% locus call rate retains 637 of 1,748 loci — isolate 5's dropout deletes those columns for *everyone* — so every distance shrinks by roughly the retained fraction, the threshold silently becomes about 2.7 times more permissive, and isolate 5 lands with isolates 0, 1 and 2 on three observed differences. One bad assembly rescaled the cluster definition for the whole dataset. A cluster reported without the missing-data convention, the locus call-rate filter and the per-pair shared-locus counts is a number whose units are unstated.

Exact-match allele calling against a scheme holding hundreds of thousands of sequences is the genome-scale inner loop here, and it is a hashing problem rather than an alignment problem. Grouping the alleles by length and rolling one polynomial hash per distinct length across each contig makes cost proportional to contig length times the number of distinct allele lengths, independent of how many alleles the database holds.

```rust
//! Exact-match allele calling ("autotag") over a cgMLST scheme.

use std::collections::HashMap;

const B: u64 = 0x100_0000_01b3; // FNV prime, used as the polynomial base

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AlleleId {
    pub locus: u32,
    pub allele: u32,
}

struct LenIndex {
    /// B^(k-1), for retiring the outgoing base when the window advances.
    top: u64,
    /// Rolling hash -> candidate alleles of this length. Collisions are
    /// resolved by comparing bytes, so a collision costs time, never a wrong
    /// call -- which matters when a wrong call becomes an allele identifier.
    table: HashMap<u64, Vec<(AlleleId, Box<[u8]>)>>,
}

pub struct Scheme {
    by_len: HashMap<usize, LenIndex>,
}

fn hash_window(w: &[u8]) -> u64 {
    w.iter().fold(0u64, |h, &c| h.wrapping_mul(B).wrapping_add(c as u64))
}

impl Scheme {
    pub fn new() -> Self {
        Scheme { by_len: HashMap::new() }
    }

    pub fn insert(&mut self, id: AlleleId, seq: &[u8]) {
        let k = seq.len();
        if k == 0 {
            return;
        }
        let idx = self.by_len.entry(k).or_insert_with(|| LenIndex {
            top: (0..k - 1).fold(1u64, |p, _| p.wrapping_mul(B)),
            table: HashMap::new(),
        });
        idx.table
            .entry(hash_window(seq))
            .or_default()
            .push((id, seq.to_vec().into_boxed_slice()));
    }

    /// Every exact occurrence of a scheme allele in `contig`, as
    /// (start offset, allele). One pass per distinct allele length.
    pub fn scan(&self, contig: &[u8]) -> Vec<(usize, AlleleId)> {
        let mut hits = Vec::new();
        for (&k, idx) in &self.by_len {
            if contig.len() < k {
                continue;
            }
            let mut h = hash_window(&contig[..k]);
            for start in 0..=contig.len() - k {
                if start > 0 {
                    let out = contig[start - 1] as u64;
                    h = h
                        .wrapping_sub(out.wrapping_mul(idx.top))
                        .wrapping_mul(B)
                        .wrapping_add(contig[start + k - 1] as u64);
                }
                if let Some(cands) = idx.table.get(&h) {
                    for (id, seq) in cands {
                        if &contig[start..start + k] == seq.as_ref() {
                            hits.push((start, *id));
                        }
                    }
                }
            }
        }
        hits
    }
}

pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|&c| match c {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            other => other, // N and friends stay put and never match
        })
        .collect()
}

/// One call per locus. A locus hit twice -- on both strands, at two offsets,
/// or on two contigs -- is a paralogous hit and is reported as missing rather
/// than as a call, because an allele identifier asserts a single copy.
pub fn call(scheme: &Scheme, contigs: &[Vec<u8>], n_loci: usize) -> Vec<Option<u32>> {
    let mut counts = vec![0usize; n_loci];
    let mut calls = vec![None; n_loci];
    for contig in contigs {
        let rc = revcomp(contig);
        for (_, id) in scheme.scan(contig).into_iter().chain(scheme.scan(&rc)) {
            counts[id.locus as usize] += 1;
            calls[id.locus as usize] = Some(id.allele);
        }
    }
    for (locus, &c) in counts.iter().enumerate() {
        if c != 1 {
            calls[locus] = None;
        }
    }
    calls
}
```

## wgMLST, accessory content and the resolution-applicability tradeoff

A cgMLST scheme's size is set by the phylogenetic breadth it must cover, because a locus must be present in essentially all target genomes to be callable in all of them. Broad schemes are small and universally applicable; narrow schemes are large and narrowly applicable. The arithmetic is unforgiving: "a typical Enterobacterales genome contains 4,000 to 6,000 genes, but the core genome at the species level is usually restricted to around 2,500 genes. Thus, nearly half of the genomic content is omitted from cgMLST analyses" (Ovsepian et al.). The widely used *Klebsiella pneumoniae* species complex scheme holds 629 loci.

wgMLST calls every locus in a pan-genome schema, core and accessory alike, which raises resolution and makes the distance depend on gene content: an isolate that has lost a locus and an isolate whose assembly failed there are indistinguishable in the profile, so presence-absence driven by plasmids, prophages and genomic islands enters the distance as if it were sequence divergence.

Cumulative cgMLST handles the tradeoff by nesting non-redundant schemes: loci conserved at the species-complex level, then within a species, then within a sublineage. Adding 2,752 *K. pneumoniae sensu stricto* loci to the 629-locus KpSC scheme raised mean pairwise allelic distance from 509 ± 84 to 2,856 ± 454, a 5.6-fold increase, at mean allele call rates of 99.1% or better across five validation panels; sublineage schemes for SL147 (852 loci) and SL307 (947) added a further 20% and 30%. On a 114-isolate SL147 outbreak the cumulative distances tracked whole-genome SNP distances at Pearson *r* = 0.97, with single-linkage clusterings agreeing at an adjusted Rand index of 0.95. Pangenome-based locus selection is the alternative, attractive because gene clusters are defined as distinct, but it inherits the pan-genome's open-endedness: emerging lineages bring gene families that must be distinguished from existing members before they can be loci.

## SNP distance and allelic distance are sensitive to different things

cgDist recovers the information allelic distance discards, by aligning the sequences behind differing identifiers and counting SNPs and indel events; the ordering d_cgMLST ≤ d_cgDist held across 4,983,517 pairwise comparisons with zero violations. But the same insensitivity is also a benefit: a recombination event replacing a locus wholesale contributes one unit rather than the dozens of substitutions it carries, so allelic distance is damped against homologous recombination, which is why gene-by-gene methods extend across more diversity than reference-based SNP calling.

SNP distance is sensitive to reference choice and to what the core alignment excludes, and the loss is not symmetric across lineages. SNP pipelines using an ST-specific reference gave higher discriminatory power than cgMLST, but one run against a single ST6 reference across five *Listeria* STs dropped resolution "even lower than the one provided by allele-based pipelines", leading Mixão et al. to conclude that "read mapping against a single reference for multiple STs does not provide enough resolution for routine surveillance and outbreak investigation". SNP distance is also undamped against recombination and mobile elements, which is why `Gubbins` or an equivalent filter is standard before a SNP phylogeny — and why that filter is itself a cluster-definition parameter.

## Thresholds become operational definitions, and the evidence is thin

A cluster is a connected component at a threshold, so the threshold *is* the case definition. The values in use are conventions whose evidential basis ranges from a single well-sampled study to none. *Listeria monocytogenes* uses 7 allelic differences, traced to Moura et al. (2016, *Nat. Microbiol.* 2:16185) and described as "conventionally used". For *Salmonella enterica* and *E. coli* the INNUENDO project proposed dynamic thresholds of 0.43% and 0.34% of scheme size — 14 and 8-9 allelic differences — "due to its good concordance with clusters of epidemiologically verified isolates". *Campylobacter jejuni* has "limited data about the cgMLST resolution levels with good epidemiological concordance", with 4 allelic differences "often pointed out as a proxy for generating outbreaks signals". For *M. tuberculosis*, Walker et al. (2013, *Lancet Infect. Dis.*) proposed 5- and 12-SNP thresholds from UK data, and 12 SNPs remains the standard cut.

The same threshold through different pipelines does not give the same clusters. Across nine European institutes typing identical datasets, at *Listeria*'s 7 differences each pipeline found 310-340 clusters, about 94.2% with matching composition in at least two pipelines and 5.8% unique to one. For *Salmonella* at 14 differences, only 62.6% of clusters were found with the exact same composition by *all* pipelines, rising to about 75% among pipelines sharing a schema; pairwise, clusters overlapped identically 79.0% of the time, rising to 89.8% with a 2-difference tolerance. *E. coli* at 9 differences gave 70.4% exact agreement; *C. jejuni* at 4 differences gave 36.6%, rising to 81.7% among those sharing the 1,343-locus PubMLST schema and 58.6% among the rest, because the competing schemes hold 678, 860, 899 and 1,343 loci and a fixed allele count means something different in each. Schema size, not clustering algorithm, dominated.

The thresholds are mostly inherited rather than derived. A survey of 55 published *S. aureus*, *C. difficile* and *K. pneumoniae* studies found cutoffs overwhelmingly between 0 and 50 SNPs and "no consistent relationship between the chosen cutoff and the characteristics that should affect it", concluding that "many researchers adopt cutoffs used in earlier studies, even though those values might not fit the genomic structure of their own datasets" (She et al., THRESHER, medRxiv 2026.10.07.26364951). Simulation with known cluster membership shows why conservative cutoffs are not the safe default: fixed cutoffs held near-perfect specificity (mean 99.86%) while sensitivity collapsed, at most 2.24% at 0 SNPs and below 20% at 10 SNPs, and even at 50 SNPs mean sensitivity ran from 70.56% at 20% sampling to 94.46% at complete sampling. The data-driven thresholds the same study infers rise as sampling degrades, from a median of 69 at complete sampling to 156.5 at 20%, because unsampled intermediates leave larger gaps between the genomes sampled. A threshold calibrated on a densely sampled outbreak is wrong, in a known direction, on a sparse one.

Fixed thresholds also fail to respect the tree. In a 3,341-genome high-burden *M. tuberculosis* panel, pairwise-SNP clustering "often generated non-monophyletic clusters, even by the 25-SNP threshold", and "none of the evaluated thresholds produced entirely monophyletic clusters" — against the original UK data, where at 12 SNPs or more all 79 multi-sample clusters were monophyletic (*mSystems* 2026, 10.1128/msystems.00641-26). The threshold did not change; the sampling density and population structure did.

Hierarchical schemes make the arbitrariness explicit rather than removing it. EnteroBase publishes HierCC assignments at HC0, HC2, HC5, HC10, HC20, HC50, HC100, HC200 and HC400, the top levels (HC1530-HC2850 depending on genus) corresponding to subspecies or species and levels around HC600-HC1100 matching the eBGs or ST complexes of seven-gene MLST. Which levels mean anything is itself estimated, by finding "stable blocks" of consecutive levels whose clusters agree at normalised mutual information above 0.9. Mixão et al. found such regions in *Listeria*, *Salmonella* and *E. coli* but none in *C. jejuni* below 55 allelic differences, "far above the common thresholds for outbreak detection", and consistently "low stability in the region of high resolution spanning the 'outbreak level'": the outbreak-relevant resolution is precisely where cluster assignments are least stable to a one-unit change in threshold. SNP addresses (Dallman et al., 2018, *Bioinformatics* 34:3028) and LIN codes (Palma et al., *PLoS Biol.* 2026, 24:e3003781) are the same idea in SNP and allele space.

## Where all of this breaks

Nomenclature churn defeats longitudinal analysis: new designations split old lineages, withdrawals remove names, and an analysis rerun six months later on the same sequences returns different labels. Pango's descendant-only reassignment rule bounds the damage for pUShER-assigned sequences, but only if the analysis aggregates to a fixed ancestral level; nothing bounds it for a classifier with no hierarchy.

Recombinants break the assumption both naming and assignment rest on. A dotted hierarchical name encodes a single line of descent; a recombinant has two. The `X` prefix records the fact and then continues with ordinary dotted naming below it, so `XBB.1.9.2` has a tree-shaped name under a non-tree-shaped root. Assignment is worse off: Nextclade's reference tree excluded recombinants because they "break the assumptions underlying the phylogenetic tree builder", and parsimony placement of a recombinant onto a bifurcating tree has no correct answer, only a least-bad one depending on which parent contributes more of the alignment. With 1,114 `X`-rooted lineages designated, this is the common case rather than the exception.

Allele databases are curated artefacts whose growth changes the interpretation of past profiles. A locus boundary convention, a length window, a START codon choice: each is a curation decision, and the nineteen-month CoreProfiler experiment shows what accumulates behind one. Archiving the scheme snapshot, not its name and version string, is the only way to make an old profile re-derivable.

In bacteria, "the genome" is the wrong unit. Horizontal transfer means two isolates can share a chromosome and differ by the plasmid carrying the resistance determinant that made the outbreak worth investigating, or share that plasmid and belong to unrelated lineages. cgMLST excludes the accessory genome by construction and cannot see either; wgMLST includes it and cannot distinguish gene loss from assembly failure. Recombination inflates distances between related isolates and fragments clusters, which is why cgDist applies a 3.0% mutation-density threshold within pairs already below 15 allelic differences — *Salmonella* recombining substantially more than *Listeria*.

And a cluster is a statement about genetic distance under a scheme, a missing-data convention, an allele database snapshot, a clustering algorithm and a threshold. It is not a statement about who infected whom, nor even that anybody did: isolates separated by transmission can exceed any threshold when intermediates are unsampled or when within-host diversity exceeds between-host divergence. Going from a cluster to a transmission claim needs the sampling model, the epidemiological data and the inference machinery of Ch. 105; the threshold-free alternatives (Stimson et al., 2019, *Mol. Biol. Evol.* 36:587; Hawken et al., 2022, *Lancet Microbe* 3:e652; Duval, Opatowski & Brisse, 2023, *Lancet Microbe* 4:e349) exist because the distance-threshold step discards exactly the information that step needs.
