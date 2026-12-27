# Chapter 59 - Transcript Assembly and Isoform Analysis

- [Reference-guided assembly from short reads](#reference-guided-assembly-from-short-reads)
- [Long-read isoform discovery](#long-read-isoform-discovery)
- [The false-discovery problem in novel-isoform calls](#the-false-discovery-problem-in-novel-isoform-calls)
- [SQANTI3: structural classification and filtering](#sqanti3-structural-classification-and-filtering)
- [Splicing quantification](#splicing-quantification)
  - [rMATS: exon-centric, with a model of replicate variability](#rmats-exon-centric-with-a-model-of-replicate-variability)
  - [LeafCutter: intron-centric and annotation-free](#leafcutter-intron-centric-and-annotation-free)
- [Validating a novel isoform](#validating-a-novel-isoform)

Quantification against a fixed annotation (Ch. 57) presupposes that the annotation contains the transcripts actually present. For well-studied tissues of well-studied species that is approximately true; for a tumour, a developmental stage, a non-model organism, or any sample where splicing is itself the phenotype, it is not. Transcript assembly reconstructs the isoform set from the data. The reconstruction is an underdetermined inverse problem for short reads and a nearly direct observation for long reads, and in both regimes the dominant practical difficulty is not sensitivity but false discovery: a pipeline that reports ten thousand novel isoforms cannot distinguish the fraction that are real from the fraction that are reverse-transcription artifacts, degradation products and misalignments, and the data alone do not settle the question.

## Reference-guided assembly from short reads

StringTie (Pertea et al., *Nat. Biotechnol.* 2015) builds, for each locus, a splice graph whose nodes are exonic intervals inferred from read coverage and whose edges are junctions observed in spliced alignments, then converts the graph into a flow network in which each node carries a capacity equal to its observed coverage. Transcripts are extracted iteratively: find the heaviest path through the network, assign it the maximum flow that path can carry, subtract that flow from the nodes along it, and repeat until the residual coverage falls below a threshold. Assembly and quantification are therefore a single operation, and the abundance estimate is the flow assigned to the path rather than a separate EM over the assembled set.

The formulation encodes a specific prior: the correct isoform set is the one that explains the coverage with the fewest high-abundance paths. Where the true transcripts are a dominant isoform plus several low-abundance variants, that prior is right. Where two isoforms share most of their structure at comparable abundance, the heaviest path is a chimera of both, and the second extraction corrects it only partially.

StringTie2 (Kovaka et al., *Genome Biol.* 2019) retains the network-flow core and changes the data handling. Reads aligning to identical positions are collapsed with a count; StringTie1's bit-vector graph representation becomes a sparse bit-vector, which reduced memory roughly 40-fold on three datasets; spliced alignments with more than 1% mismatches require 25% more supporting reads than the default of one read per base; and introns longer than 100 kb require a 25 bp anchor on each side rather than the default 10 bp. Averaged across 23 human short-read datasets, StringTie2 exceeded Scallop (Shao and Kingsford, *Nat. Biotechnol.* 2017) by 3.9% in sensitivity and 47.3% in precision while running 1.8 times faster with 17 times less memory, and on 150M simulated 75 bp paired-end reads reached Spearman 0.781 against the truth versus 0.726 for Scallop, rising to 0.788 with super-reads (short reads extended through unique $k$-unitigs before assembly).

```bash
# Reference-guided assembly, then merge across samples, then re-quantify
stringtie sample.sorted.bam -G gencode.v47.annotation.gtf \
    -o sample.gtf -p 16 -l SAMPLE \
    -c 1.5 -f 0.05 -j 2 -a 10 -m 200 \
    -A sample.gene_abund.tsv

stringtie --merge -G gencode.v47.annotation.gtf \
    -o merged.gtf -m 200 -c 1 -F 0.5 -T 0.5 -f 0.05 sample_gtfs.txt

stringtie sample.sorted.bam -G merged.gtf -e -B -o quant/sample.gtf -p 16
```

`-e` restricts the final pass to the supplied transcripts, which is required for the output to be a clean quantification; `-f` is the minimum isoform fraction relative to the locus's dominant isoform and is the single most consequential precision knob; `-j` is the minimum junction coverage.

The structural limit of short-read assembly is combinatorial. A gene with $k$ independent cassette exons admits $2^k$ exon-chain combinations, and 100 bp reads observe at most two adjacent junctions, so the data constrain local junction pairs and leave the global chain unidentified. StringTie's flow objective picks one chain; the likelihood is close to flat over many. This is the same identifiability failure as in transcript quantification (Ch. 57), now operating on the structure rather than the abundance.

## Long-read isoform discovery

A long read spanning a full transcript observes the exon chain directly, which removes the combinatorial problem and replaces it with an error problem: ONT and PacBio reads have indel-rich error profiles that displace splice-site coordinates, 5' degradation truncates transcripts, and reverse transcription generates artifacts that look exactly like novel isoforms. Discovery tools differ mainly in how aggressively they correct and filter.

Alignment is by minimap2 in splice mode (`-ax splice` for noisy cDNA, `-ax splice:hq -uf` for PacBio HiFi or ONT direct RNA), with junction coordinates subsequently snapped to annotated or consensus sites.

**FLAIR** (Tang et al., *Nat. Commun.* 2020) corrects splice sites against the annotation and against short-read junctions supplied with `--junction_bed`, then collapses corrected reads into isoforms by grouping identical exon chains and filtering by read support. The correction step makes FLAIR's output strongly annotation-dependent: with only 20% of the chr19 annotation available, FLAIR reached 30% sensitivity and 50% precision where StringTie2 reached 74% and 80% (Kovaka et al., 2019), and on real ONT direct-cDNA data FLAIR recovered 4,442 correct transcripts against StringTie2's 29,744.

**IsoQuant** (Prjibelski et al., *Nat. Biotechnol.* 2023) builds an **intron graph** whose vertices are splice junctions (donor-acceptor pairs) and whose directed edges connect junctions consecutive in at least one read, with read start and end positions added as terminal vertices and polyA sites clustered into terminal vertices of their own. Junction matching tolerates $\Delta = 4$ bp for PacBio CCS and 6 bp for ONT. Reads are classified as uniquely consistent, ambiguous, or inconsistent with annotated isoforms, and inconsistent reads whose discrepancy matches a known misalignment signature (a skipped short exon, an intron shifted beyond $\Delta$, a short unannotated terminal exon) are reclassified as conditionally consistent rather than taken as evidence for a novel structure. Graph tips and bulges are removed where an unannotated junction has at least twice lower read support than an alternative within 20 bp (10 bp for PacBio). Novel transcripts require at least five full-splice-match reads (three for PacBio) and at least 2% of the maximum coverage in their graph component.

The filtering shows in the discovery statistics. On simulated ONT R10.4 data with 15% of expressed mouse isoforms withheld from the annotation, IsoQuant reached 86.3% precision and 62.6% recall (3,848 of 5,311) for novel transcripts against Bambu's 69.9% precision and 1% recall (73 transcripts); on PacBio, 94.4% precision and 76.8% recall against Bambu's 95.8% and 18.7%. Against TALON, FLAIR and StringTie it showed at least a fivefold lower false-positive rate at comparable recall. On Lexogen SIRV spike-ins with 26 of 69 isoforms withheld, its novel-transcript F1 was at least fourfold higher than any other tool with roughly eightfold lower false-positive rate; TALON had higher recall (42.3% against 38.5%) at roughly a tenth the precision. On real ONT direct-RNA data with no ground truth, 70.1% of IsoQuant's transcripts were independently reported by at least three other tools and 3.5% (1,162) by none, against below 40% agreement and 18,000 to 48,000 unconfirmed transcripts for the other tools. Of 76 novel mouse brain isoforms later confirmed by GENCODE manual annotation, IsoQuant recovered 71% from PacBio data against StringTie's 37%.

**Bambu** (Chen et al., *Nat. Methods* 2023) makes the false-discovery tradeoff explicit rather than implicit. Reads are grouped into read classes by shared junction chains; an XGBoost model scores each class with a transcript probability score (TPS) from nine features including counts per million, the proportion of the gene's reads, strand proportion, the standard deviation of 5' and 3' read-end positions, and A/T frequency in the first and last 20 bp, trained on whether a read class's junctions match any reference transcript. The distinctive output is the **novel discovery rate**: the fraction of unannotated transcripts among all transcripts with an equal or higher score, decomposed as $\mathrm{NDR} = \mathrm{FDR} + \mathrm{VDR}$, where VDR is the valid discovery rate of genuinely novel transcripts and FDR the false one. NDR is an upper bound on false discovery under a complete annotation, and Bambu estimates the fraction of missing annotations in the data to recommend a threshold (0.244 in its spike-in analysis), falling back to a pretrained model where the estimated missing fraction exceeds 50%. Quantification is an EM over full-length and partial read classes; non-unique reads were 13.8-49.5% of reads across the datasets analysed.

```bash
# IsoQuant, reference-guided, ONT cDNA
isoquant.py --reference GRCh38.primary_assembly.genome.fa \
    --genedb gencode.v47.annotation.db \
    --fastq sample.fastq.gz \
    --data_type nanopore --complete_genedb \
    --model_construction_strategy default_ont \
    --threads 16 -o isoquant_out

# Bambu, with an explicit novel discovery rate
Rscript -e 'library(bambu);
  se <- bambu(reads = "sample.sorted.bam",
              annotations = prepareAnnotations("gencode.v47.annotation.gtf"),
              genome = "GRCh38.primary_assembly.genome.fa",
              NDR = 0.1, ncore = 16);
  writeBambuOutput(se, path = "bambu_out")'
```

| Tool | Representation | Novel-call control | Annotation dependence |
|---|---|---|---|
| StringTie2 (long-read mode) | splice graph, flow extraction | coverage and isoform-fraction thresholds | moderate; runs annotation-free |
| FLAIR | corrected read chains, collapse | read support after correction | high; correction uses the annotation |
| IsoQuant | intron graph with polyA vertices | FSM read count, coverage fraction, tip/bulge pruning | moderate; annotation-free mode available |
| Bambu | read classes scored by XGBoost | explicit NDR threshold | model trained against the annotation |
| TALON | annotated junction chains with novelty labels | reproducibility filters applied downstream | high |

Every comparison quoted above is from one of the compared tools' own publications, which is the normal situation in this subfield and a reason to discount the margins. Two systematic biases apply. Precision is measured against the reference annotation, so a transcript counted as a false positive may be a correct but unannotated isoform, and the authors of StringTie2 say so explicitly about their own figures. And the withheld-annotation protocol (hiding 15% or 20% of annotated isoforms and asking which are recovered) rewards tools whose discovery procedure resembles the annotation pipeline that produced the held-out transcripts. The community benchmark below is the only comparison in which no participant designed the evaluation.

## The false-discovery problem in novel-isoform calls

A novel isoform call is a claim that a particular exon chain exists as a polyadenylated molecule in the sample. Six mechanisms produce reads that support such a claim without the molecule existing.

**Reverse-transcriptase template switching** creates chimeric cDNA when the enzyme jumps between templates sharing short direct repeats, producing a read with a junction at a site with no splice motif. **Internal priming** on genomic A-rich stretches produces an oligo-dT-primed cDNA whose 3' end is internal to the transcript, read as a novel short 3' isoform. **Incompletely spliced pre-mRNA** is a real molecule and a real intermediate, so a retained-intron call is simultaneously correct about the molecule and wrong about the mature isoform set. **5' degradation** truncates transcripts, producing incomplete-splice-match fragments indistinguishable from genuine alternative-TSS isoforms. **Misalignment** near paralogues and repeats places junctions at the wrong coordinates. **Library chimeras** from ligation or PCR join unrelated fragments.

None of these is rare, and all produce reads whose alignments are internally consistent. The measured consequence is large. On SIRV spike-ins, unfiltered IsoSeq3 output reached 94% sensitivity with 32% precision (Pardo-Palacios et al., *Nat. Methods* 2024, SQANTI3), meaning roughly two thirds of reported isoforms were artifacts at a point where sensitivity looked excellent. In LRGASP, the community benchmark of long-read transcript identification (Pardo-Palacios et al., *Nat. Methods* 2024), PCR validation of selected novel isoforms succeeded for 100% of 743 novel isoforms detected consistently across pipelines, about 90% of low-reproducibility novel-in-catalogue isoforms (novel chains of known junctions), and about 50% of novel-not-in-catalogue isoforms (chains containing at least one unannotated junction); the authors note the validation set is small. In reference-free mode on mouse embryonic stem cell SIRVs, RNA-Bloom reached about 70% sensitivity with low precision and high false-discovery rate, while StringTie2 followed by IsoQuant and Bambu reached about 25% sensitivity with better false-discovery control.

Two conclusions follow and both are uncomfortable. The structural class of a novel call predicts its validation rate, with NNC calls validating at roughly chance under the LRGASP protocol. And reproducibility across independent pipelines is a better predictor of validity than any single tool's confidence score, which is why the agreement statistics reported for IsoQuant on real data function as a proxy for precision in the absence of truth.

## SQANTI3: structural classification and filtering

SQANTI3 (Pardo-Palacios et al., *Nat. Methods* 2024) standardizes the vocabulary and supplies the filter. Each query transcript is assigned a structural category by comparison of its junction chain to the reference:

| Category | Definition |
|---|---|
| Full-splice match (FSM) | junction chain identical to a reference transcript |
| Incomplete-splice match (ISM) | junction chain is a contiguous subset of a reference chain |
| Novel in catalogue (NIC) | novel chain composed entirely of known junctions, or known donors/acceptors in a new combination |
| Novel not in catalogue (NNC) | chain containing at least one unannotated donor or acceptor |
| Genic genomic | overlaps a gene's introns and exons without matching its structure |
| Antisense | overlaps a reference gene on the opposite strand |
| Fusion | spans two reference genes |
| Intergenic | no overlap with any reference gene |

FSM and ISM carry subcategories defined by their ends: reference match (both ends within 50 bp of the reference TSS and TTS), alternative 5' end, alternative 3' end, alternative 5' and 3' ends (differences of 50 bp or more), and mono-exon. ISM subcategories are 3' fragment (missing 5' junctions), 5' fragment, internal fragment, intron retention and mono-exon. The FSM/reference-match distinction matters because a transcript whose junctions match perfectly but whose ends differ by kilobases is reported as FSM, and summarizing an analysis at the category level conceals that.

The quality-control module computes up to 48 transcript-level and 18 junction-level attributes: non-canonical junctions, intrapriming (flagged at 60% A content in the genomic window downstream of the TTS), reverse-transcriptase switching signatures, short-read junction support (a common rule is at least three short reads), the TSS ratio of short-read coverage downstream versus upstream of the start, CAGE and Quant-seq peak overlap and distance, polyA motif presence and PolyASite annotation, and distance to the nearest reference TSS and TTS.

Filtering then takes one of two forms. The **rules filter** applies a JSON specification: requisites within a rule are conjunctive, rules for a category are disjunctive, and the defaults remove FSM transcripts flagged for intrapriming and require other categories to avoid intrapriming and RT switching and to have supported or canonical junctions. The **machine-learning filter** trains a random forest on a true-positive set (by default reference-match FSM transcripts) and a true-negative set (by default non-canonical NNC transcripts), each at least 250 transcripts and size-balanced, and passes transcripts scoring at least 0.7. On the SIRV benchmark the ML filter achieved the highest F-score among the filtering options. A rescue step recovers filtered transcripts whose underlying reads support a reference transcript instead: 11,599 artifacts (89%) were re-incorporated in the reported analysis, 94.1% of them matching a reference transcript.

The ML filter's weakness is its training-set definition. Reference-match FSM transcripts are positives by construction, so the classifier learns to recognize annotated structure, and a genuinely novel transcript with unusual but real features is penalized for exactly the properties that make it novel. The filter raises precision at a cost in sensitivity that is concentrated on the discoveries of interest.

## Splicing quantification

Isoform-level abundance and splicing-event-level inclusion answer different questions. Reconstructing full isoforms requires resolving the combinatorics; measuring whether a particular exon is included does not, and the event-level estimate is identifiable from local junction counts even where the isoform set is not. Two formulations dominate and they differ in what an "event" is.

### rMATS: exon-centric, with a model of replicate variability

rMATS (Shen et al., *PNAS* 2014) defines events of five types (exon skipping, alternative 5' splice site, alternative 3' splice site, mutually exclusive exons, retained intron), each reducing to a two-isoform competition, and models the inclusion level $\psi$ hierarchically. For event $i$, group $j$, replicate $k$, with inclusion count $I_{ijk}$ and skipping count $S_{ijk}$,

$$I_{ijk} \mid \psi_{ijk} \sim \mathrm{Binomial}\!\left(I_{ijk} + S_{ijk},\; f_i(\psi_{ijk})\right), \qquad f_i(\psi) = \frac{\ell_I \psi}{\ell_I \psi + \ell_S (1-\psi)},$$

$$\mathrm{logit}(\psi_{ijk}) \sim \mathcal{N}\!\left(\mathrm{logit}(\psi_{ij}),\, \sigma_{ij}^2\right),$$

where $\ell_I$ and $\ell_S$ are the effective lengths of the inclusion and skipping isoforms, counted as the number of isoform-specific read positions. The length normalization inside the binomial success probability is why a standard GLMM package cannot fit this model: $f_i$ is a non-standard link, and rMATS reimplements the fitting. For paired replicates the logit values are bivariate normal with an event-specific correlation $\rho_i$, reducing to the unpaired model at $\rho_i = 0$.

Inference is a likelihood-ratio test against an interval null,

$$H_0: |\psi_{i1} - \psi_{i2}| \le c \quad \text{versus} \quad H_1: |\psi_{i1} - \psi_{i2}| > c,$$

comparing the constrained and unconstrained maxima. The published analyses used $c = 0.05$. Testing against an interval rather than a point null is the design decision that makes rMATS usable at scale: with deep coverage, essentially every event has $\psi_1 \ne \psi_2$ at some decimal place, and a point null returns the whole transcriptome.

The model is confined to two-isoform events. A locus with three competing acceptors is decomposed into pairwise events whose $\psi$ values are not independent, and the resulting tests are correlated in a way that the Benjamini-Hochberg correction (Ch. 58) does not account for, since its guarantee covers positive regression dependence and not the arbitrary dependence this decomposition induces.

### LeafCutter: intron-centric and annotation-free

LeafCutter (Li et al., *Nat. Genet.* 2018) discards the event taxonomy. Split reads with at least 6 nt aligned into each flanking exon define introns; introns are grouped where they overlap, and within each group a graph is built whose nodes are introns and whose edges link introns sharing a splice site. Connected components are **intron clusters**. Each cluster is filtered iteratively: introns with fewer than 30 supporting reads across all samples, or less than 0.1% of the cluster's intronic reads, are removed and the cluster is re-formed from what remains.

```rust
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct Intron {
    pub start: u32,
    pub end: u32,
    pub count: u32,
}

/// Union-find over introns that share a donor or acceptor coordinate.
/// Returns cluster ids parallel to `introns`, after dropping introns with
/// fewer than `min_reads` total or below `min_frac` of their cluster's reads,
/// re-clustering until the assignment is stable (LeafCutter's procedure).
pub fn cluster_introns(introns: &[Intron], min_reads: u32, min_frac: f64) -> Vec<Option<u32>> {
    let n = introns.len();
    let mut keep: Vec<bool> = introns.iter().map(|i| i.count >= min_reads).collect();

    loop {
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        fn union(parent: &mut Vec<usize>, a: usize, b: usize) {
            let (ra, rb) = (find(parent, a), find(parent, b));
            if ra != rb {
                parent[rb] = ra;
            }
        }

        // Introns sharing an endpoint are in the same cluster.
        let mut by_coord: HashMap<u32, Vec<usize>> = HashMap::new();
        for (idx, iv) in introns.iter().enumerate() {
            if !keep[idx] {
                continue;
            }
            by_coord.entry(iv.start).or_default().push(idx);
            by_coord.entry(iv.end).or_default().push(idx);
        }
        for members in by_coord.values() {
            for w in members.windows(2) {
                union(&mut parent, w[0], w[1]);
            }
        }

        // Cluster read totals, then the fractional filter.
        let mut totals: HashMap<usize, u64> = HashMap::new();
        for idx in 0..n {
            if keep[idx] {
                let r = find(&mut parent, idx);
                *totals.entry(r).or_insert(0) += introns[idx].count as u64;
            }
        }
        let mut changed = false;
        for idx in 0..n {
            if !keep[idx] {
                continue;
            }
            let r = find(&mut parent, idx);
            let total = totals[&r] as f64;
            if total > 0.0 && (introns[idx].count as f64) / total < min_frac {
                keep[idx] = false;
                changed = true;
            }
        }
        if !changed {
            // Emit dense cluster ids; singletons are discarded.
            let mut sizes: HashMap<usize, u32> = HashMap::new();
            for idx in 0..n {
                if keep[idx] {
                    *sizes.entry(find(&mut parent, idx)).or_insert(0) += 1;
                }
            }
            let mut relabel: HashMap<usize, u32> = HashMap::new();
            let mut next = 0u32;
            return (0..n)
                .map(|idx| {
                    if !keep[idx] {
                        return None;
                    }
                    let r = find(&mut parent, idx);
                    if sizes[&r] < 2 {
                        return None;
                    }
                    Some(*relabel.entry(r).or_insert_with(|| {
                        let id = next;
                        next += 1;
                        id
                    }))
                })
                .collect();
        }
    }
}
```

Within cluster $C$ containing $J$ introns, sample $i$ has counts $y_{i1},\dots,y_{iJ}$ summing to $n_{iC}$, and the differential-splicing model is a Dirichlet-multinomial generalized linear model,

$$y_{i1},\dots,y_{iJ} \mid n_{iC} \sim \mathrm{DM}\!\left(n_{iC};\, \alpha_1 p_{i1},\dots,\alpha_J p_{iJ}\right), \qquad p_{ij} = \frac{\exp(x_i^\top\beta_j + \mu_j)}{\sum_{j'}\exp(x_i^\top\beta_{j'} + \mu_{j'})}.$$

The concentration parameters $\alpha_j$ control overdispersion: large $\alpha_j$ approaches a multinomial with no between-sample variability, small $\alpha_j$ allows substantial excess variance. A regularizing $\mathrm{Gamma}(1 + 10^{-4}, 10^{-4})$ prior on $\alpha$ keeps the estimate finite when a cluster is nearly deterministic. Differential splicing is a likelihood-ratio test of the full model against an intercept-only null with $K-1$ degrees of freedom for $K$ introns in the cluster. Testing requires an intron detected in at least five samples and at least four individuals per group with at least 20 spliced reads supporting the cluster.

```python
import numpy as np
import jax, jax.numpy as jnp
from jax.scipy.special import gammaln
from scipy.optimize import minimize
from scipy.stats import chi2

jax.config.update("jax_enable_x64", True)

def dm_loglik(params, counts, X, n_intron):
    """Dirichlet-multinomial GLM log-likelihood for one intron cluster.

    counts : int[n_samples, n_intron]
    X      : float[n_samples, n_cov]   design, no intercept column
    params : [mu (J), beta (n_cov*J), log_alpha (J)]
    """
    n_cov = X.shape[1]
    mu = params[:n_intron]
    beta = params[n_intron:n_intron + n_cov * n_intron].reshape(n_cov, n_intron)
    alpha = jnp.exp(params[-n_intron:])

    logits = X @ beta + mu                       # [n_samples, n_intron]
    p = jax.nn.softmax(logits, axis=1)
    conc = alpha * p                             # per-sample concentrations
    tot = counts.sum(axis=1)

    ll = (gammaln(conc.sum(axis=1)) - gammaln(tot + conc.sum(axis=1))
          + jnp.sum(gammaln(counts + conc) - gammaln(conc), axis=1))
    return jnp.sum(ll)

def leafcutter_lrt(counts, X):
    """LRT of the full DM-GLM against an intercept-only null. Returns p-value."""
    counts = jnp.asarray(counts, dtype=jnp.float64)
    X = jnp.asarray(X, dtype=jnp.float64)
    n_samp, J = counts.shape
    n_cov = X.shape[1]

    mu0 = jnp.log(jnp.maximum(counts.sum(axis=0), 1.0))
    mu0 = mu0 - mu0.mean()
    init_full = jnp.concatenate([mu0, jnp.zeros(n_cov * J), jnp.full(J, jnp.log(50.0))])
    init_null = jnp.concatenate([mu0, jnp.full(J, jnp.log(50.0))])

    def fit(init, design):
        # J fixes an array reshape, so it is closed over rather than passed as
        # an argument, which would make it a tracer.
        obj = jax.jit(lambda p: -dm_loglik(p, counts, design, J))
        grad = jax.jit(jax.grad(lambda p: -dm_loglik(p, counts, design, J)))
        res = minimize(lambda p: float(obj(jnp.asarray(p))),
                       np.asarray(init, dtype=np.float64),
                       jac=lambda p: np.asarray(grad(jnp.asarray(p))),
                       method="L-BFGS-B",
                       options={"maxiter": 2000})
        return res.fun

    nll_full = fit(init_full, X)
    nll_null = fit(init_null, jnp.zeros((n_samp, 0), dtype=jnp.float64))

    stat = 2.0 * (nll_null - nll_full)
    return float(chi2.sf(max(stat, 0.0), df=J - 1))
```

LeafCutter's advantages over event-based testing are measured. On 15-versus-15 lymphoblastoid comparisons it completed within an hour using under 400 MB, against 7.8 hours for Cufflinks2, 55.7 for rMATS and 66.2 for MAJIQ, the last requiring over 50 GB. Permuted-label $p$-values were close to uniform for LeafCutter and rMATS, conservative for Cufflinks2, and poorly calibrated for MAJIQ's posteriors. In 372 GEUVADIS European lymphoblastoid samples, 42,716 clusters yielded 5,774 splicing QTLs at 5% FDR and 4,543 at 1%, 1.4 to 2.1 times more than contemporary methods.

The cost of intron-centric testing is interpretability. A significant cluster says that the relative usage of introns within it changed; translating that into "exon 7 is skipped" requires mapping the cluster back onto the annotation, and for clusters spanning complex loci the mapping is not unique. LeafCutter also measures only spliced-read proportions, so intron retention, which produces unspliced reads, is invisible to it, exactly the event class where rMATS and exon-centric methods retain an advantage. MAJIQ (Vaquero-Garcia et al., *eLife* 2016) occupies an intermediate position, defining local splicing variations as all junctions sharing a single donor or acceptor, which handles complex loci explicitly at the cost of a vocabulary that does not reduce to the classical five event types.

## Validating a novel isoform

No single piece of evidence establishes a novel isoform, and the practical standard is a conjunction of orthogonal signals, each addressing a specific artifact class.

The 5' end requires independent TSS evidence: CAGE peaks (FANTOM5, ENCODE CAGE), ReCappable-seq, or 5' cap-selected long reads. Absent that, a truncated degradation product cannot be distinguished from a genuine alternative promoter, which is the entire ISM category. The 3' end requires a polyA signal motif within the expected window and ideally a PolyASite or Quant-seq peak; absent that, internal priming cannot be excluded, and the intrapriming A-content check is a weaker substitute. Internal junctions require short-read support from an independent library, at a coverage threshold, which is the single most effective filter because short-read junction evidence is independent of the long-read error profile. Non-canonical motifs at any junction raise the artifact prior substantially unless the junction is supported from both technologies.

Beyond per-feature evidence, two sample-level criteria carry most of the discriminating power. **Reproducibility across biological replicates** separates systematic artifacts from stochastic ones only partially, since RT template switching is reproducible; reproducibility across *library preparation chemistries* (direct RNA versus cDNA, PacBio versus ONT) is the stronger test, because the artifact mechanisms differ. And **independent pipeline agreement**, which LRGASP and IsoQuant both use as a proxy for precision, correlates with PCR validation rate: consistently detected novel isoforms validated at 100% in LRGASP against about 50% for NNC isoforms detected with low reproducibility.

Where the novel isoform's biological claim is a changed protein product, the open reading frame should be checked for consistency: a novel isoform that introduces a premature termination codon more than 50-55 nt upstream of the final exon junction is a nonsense-mediated decay target and is expected at low abundance, so a high-abundance NMD-targeted novel isoform is more likely an artifact than a discovery. SQANTI3 computes ORF and NMD predictions for exactly this check. Quantification accuracy also degrades at the same point: LRGASP reported that mis-estimation spiked for transcripts below about 2 TPM, so a novel isoform whose only evidence is a handful of reads is both poorly supported structurally and poorly quantified.
