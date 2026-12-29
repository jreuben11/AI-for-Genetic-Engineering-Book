# Chapter 95 - Comparative Genomics

- [Whole-genome alignment is not multiple sequence alignment](#whole-genome-alignment-is-not-multiple-sequence-alignment)
- [Progressive Cactus](#progressive-cactus)
  - [What the guide tree does](#what-the-guide-tree-does)
- [Synteny and rearrangement](#synteny-and-rearrangement)
- [Conserved-element detection](#conserved-element-detection)
  - [The neutral model is the result](#the-neutral-model-is-the-result)
- [Zoonomia-scale constraint](#zoonomia-scale-constraint)
- [Alignment-dependent failure modes](#alignment-dependent-failure-modes)
- [Ortholog inference](#ortholog-inference)
- [Constraint as a prior for variant interpretation](#constraint-as-a-prior-for-variant-interpretation)

Comparative genomics converts a set of genomes into a statement about which positions matter. The machinery is a chain of inferences — align the genomes, decide which columns are homologous in which sense, fit a model of neutral change, score each column against it — and every claim about constraint inherits the error of every link. The scores that emerge (phastCons, phyloP, GERP) are among the most heavily used features in variant interpretation, yet they are properties of an alignment and a model, not of a genome.

## Whole-genome alignment is not multiple sequence alignment

Multiple sequence alignment (Ch. 22) assumes one colinear homology relation across sequences of comparable length. Genomes violate that premise structurally, not marginally.

*Duplication.* A region present once in one genome is present five times in another, and the aligned column then relates a human base to five mouse bases, only one of which descends from it through speciation. Orthologs descend from a speciation event, paralogs from a duplication. An aligner enforcing one-to-one correspondence must pick one copy, and the pick is arbitrary unless duplication history is reconstructed; an aligner permitting one-to-many records the full relation and makes the consumer decide.

*Rearrangement.* Inversions, translocations and transpositions destroy global colinearity. Homology survives in blocks whose order and orientation differ between genomes, so the alignment is not a matrix but a graph of blocks plus an adjacency structure.

*Lineage-specific gain and loss.* Transposable elements insert and are purged, genes are lost, regulatory elements appear within a clade, and an alignment column may have no residue anywhere outside one order. Zoonomia found transposable elements to comprise 49.0%±7.5% of each placental genome on average (Christmas et al., *Science* 380:eabn3943, 2023).

An alignment is formally an equivalence relation on genome positions: reflexive, symmetric, transitive. Local pairwise alignments routinely violate transitivity — A aligns to B, B to C, but the implied A–C correspondence is wrong — and must be filtered before a consistent multiple alignment exists. Progressive Cactus does this with a graph filter (Armstrong et al., *Nature* 587:246–251, 2020).

Reference-based alignment projects every genome onto one, so sequence absent from the reference is absent from the alignment and positions deleted in the reference cannot be scored at all. Zoonomia had to reference its alignment on chimpanzee to score 10,032 human-specific deletions, because "these positions are deleted in humans, the human-referenced alignment does not score them" (Christmas et al. 2023). The bias also shows in coverage: Progressive Cactus aligned 69.4% of chicken against 64.9% for chicken-referenced MULTIZ, and 79% of zebra finch against 49.2% (Armstrong et al. 2020).

## Progressive Cactus

Cactus is reference-free: it builds an alignment indexed on every genome it contains, including reconstructed ancestors.

The representation is a sequence graph whose edges are alignment blocks. Filtering reduces it to 3-edge-connected components, producing a *cactus graph* in which every edge lies on exactly one simple cycle; each cycle is a *chain*, a maximal run of blocks in the same order and orientation. Chains and the *nets* between them form a hierarchy of rearrangements, which is what lets the structure carry duplications and inversions rather than flattening them. Because blocks need not be single-copy, the graph records multiple-orthology relations directly.

Progressive decomposition splits the problem along a guide tree. Each subproblem compares the children of one internal node (its *ingroups*) plus a bounded set of *outgroups*, by default the three nearest non-descendants by branch length; most subproblems compare two to five genomes. Pairwise seeds come from LASTZ, genomes are soft-masked by over-represented alignments, and a best-hit filter keeps the top alignment per base, reducing human-to-chimpanzee multiple mappings from 6.1% to 2.6%.

Each subproblem reconstructs an ancestral assembly at its internal node and aligns the children to it. Ancestral bases are called by maximum likelihood under Jukes–Cantor using Felsenstein's pruning algorithm, and the reconstruction records substitution, indel and rearrangement history. Reconstruction is incomplete and the deficit grows with depth: 86% of human coding bases are represented in the placental ancestor, 95% of chicken coding bases in the avian ancestor (Armstrong et al. 2020). Ancestors become inputs to subproblems higher in the tree, which is what makes cost linear rather than quadratic in genome count.

```bash
# seqFile: Newick guide tree on one line, then one name/path pair per line.
cat > mammals.txt <<'EOF'
((human:0.0067,chimp:0.0067)hc:0.0133,(mouse:0.0845,rat:0.0916)mr:0.1720)root;
human   /data/hg38.fa
chimp   /data/panTro6.fa
mouse   /data/mm39.fa
rat     /data/rn7.fa
EOF

cactus ./jobstore ./mammals.txt ./mammals.hal \
    --maxCores 64 --binariesMode local --gpu 4

halStats ./mammals.hal                      # genomes, branch lengths, segment counts
cactus-hal2maf ./js2 ./mammals.hal ./mammals.maf.gz --refGenome human \
    --chunkSize 1000000 --noAncestors
halLiftover ./mammals.hal human peaks.bed mouse peaks.mouse.bed
```

Unspecified branch lengths default to 1, which is a silent error when the tree is copied from a figure: branch lengths set outgroup selection and the ancestral reconstruction, and a uniform tree degrades both.

HAL stores the result (Hickey et al., *Bioinformatics* 2013, doi:10.1093/bioinformatics/btt128), decomposing the alignment into one pairwise alignment per branch of the rooted tree. Each genome carries a sequence array, a *top segment* array relating it to its ancestor, and a *bottom segment* array relating it to its descendants; edges join bottom segments of an ancestor to top segments of a descendant, and parse edges link overlapping top and bottom segments within a genome. Paralogs are sets of top segments sharing an ancestral segment, inversions are edge flags, missing data are N segments with no edges. The phylogenetic decomposition is what lets a subclade be queried without fragmentation from rearrangements in other lineages, and what makes `halLiftover` a graph traversal through ancestors rather than a chain lookup.

### What the guide tree does

Armstrong et al. (2020) tested robustness by aligning 48 birds under four guide trees — two published hypotheses, a consensus, and a random permutation — and reported "an average of 98.5% of aligned pairs identical between any two different alignments". That is a statement about pairwise agreement, not about downstream inference.

Tao and Grünewald (bioRxiv 10.64898/2026.07.06.736671) show the two come apart. On quartets of birds, aligning under each of the three possible ingroup topologies and inferring a tree from each alignment with IQ-TREE returned, in every case, the guide tree — with the highest log-likelihood and the longest internal edge going to whichever topology had guided the alignment. The mechanism is visible in the site patterns: for each of the three classes of parsimony-informative pattern, its frequency is highest in the alignment built under the corresponding guide tree. A star guide tree does not fix this; in simulation, star-tree alignments tend to recover the Farris topology and can exacerbate long-branch attraction. In a 43-taxon simulation, the split resolving the top-level polytomy (internal branch length 0.000303) was recovered by none of four fully resolved single-guide-tree alignments and by 5 and 11 of 100 replicates under two star-tree variants, against 93 of 100 for a consensus across four alignments. Their fix is to align under several guide trees differing only at unresolved nodes and keep the homology statements common to all, at an estimated 1.7-fold CPU cost for the 363-taxon Neoaves constraint tree; the trade is lower recall, the dropped columns being the hard-to-align ones. Guide-tree choice therefore matters most where phylogenetic signal is weak, and high pairwise alignment agreement is not evidence of downstream robustness.

The largest Progressive Cactus alignments are clade-scale: 605 amniote genomes combining Zoonomia's mammals with B10K's birds, covering more than 1 trillion bases at an estimated 35.4 neutral substitutions per site, for 2.1 million core-hours (Armstrong et al. 2020).

Within a species the progressive model is wrong, because a single tree cannot represent recombinant intraspecific ancestry. Minigraph-Cactus (Hickey et al., *Nat. Biotechnol.* 42:663–673, 2024) replaces the guide tree with a minigraph structural-variant graph on a reference backbone, maps each assembly back to it, splits by reference chromosome, and runs base-level alignment per chromosome. It requires at least one chromosome-level reference, reference choice alters graph topology, and unaligned stretches of 10 kb or more are clipped by default — the authors state that pangenomes from the pipeline "cannot be used, for instance, to study centromeres." Graph representations are Ch. 34–36; the point here is that this front end buys linear scaling by accepting reference bias the progressive mode avoids.

## Synteny and rearrangement

Synteny analysis asks which blocks of each genome descend from one ancestral block, in three stages: anchors, chaining, block definition. *Anchors* are local alignments or reciprocal-best gene pairs. Gene-level anchors (BLAST or DIAMOND hits restricted to within-orthogroup pairs) are robust to intergenic divergence and blind to intergenic rearrangement; sequence-level anchors (LASTZ, minimap2, `wfmash`) see everything, repeats included. *Chaining* is then a maximum-weight increasing-subsequence problem with a gap penalty, and the inner loop runs at genome scale.

```rust
/// Anchor-chaining kernel: minimap2-style collinear chaining with a gap penalty.
/// Anchors are (query_end, target_end, length), sorted ascending by query_end.
#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub qe: u32,
    pub te: u32,
    pub len: u32,
}

pub struct ChainParams {
    pub max_gap: u32,     // reject predecessor if either axis gap exceeds this
    pub bandwidth: u32,   // reject if |dq - dt| exceeds this (diagonal drift)
    pub max_skip: usize,  // give up after this many consecutive non-improving j
    pub min_score: f32,
}

/// Returns one Vec of anchor indices per chain, highest-scoring chain first.
pub fn chain(anchors: &[Anchor], p: &ChainParams) -> Vec<Vec<usize>> {
    let n = anchors.len();
    let mut f = vec![0f32; n];          // best chain score ending at i
    let mut prev = vec![usize::MAX; n]; // predecessor in that chain
    let avg_len: f32 =
        anchors.iter().map(|a| a.len as f32).sum::<f32>() / n.max(1) as f32;

    for i in 0..n {
        let ai = anchors[i];
        f[i] = ai.len as f32;
        let mut skips = 0usize;
        // Walk backwards; anchors are sorted by qe so dq is monotone.
        for j in (0..i).rev() {
            let aj = anchors[j];
            let dq = ai.qe.wrapping_sub(aj.qe);
            if dq == 0 || dq > p.max_gap {
                if dq > p.max_gap {
                    break; // no earlier j can be closer on the query axis
                }
                continue;
            }
            if ai.te <= aj.te {
                continue; // not collinear
            }
            let dt = ai.te - aj.te;
            if dt > p.max_gap {
                continue;
            }
            let drift = if dq > dt { dq - dt } else { dt - dq };
            if drift > p.bandwidth {
                continue;
            }
            // Matched bases contributed by i that j does not already cover.
            let gain = (dq.min(dt)).min(ai.len) as f32;
            // Gap penalty: linear in drift plus a log term, as in minimap2.
            let pen = if drift == 0 {
                0.0
            } else {
                0.01 * avg_len * drift as f32 + 0.5 * (drift as f32).log2()
            };
            let cand = f[j] + gain - pen;
            if cand > f[i] {
                f[i] = cand;
                prev[i] = j;
                skips = 0;
            } else {
                skips += 1;
                if skips > p.max_skip {
                    break;
                }
            }
        }
    }

    // Backtrack from best scores down, claiming anchors once.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| f[b].partial_cmp(&f[a]).unwrap());
    let mut used = vec![false; n];
    let mut chains = Vec::new();
    for &start in &order {
        if used[start] || f[start] < p.min_score {
            continue;
        }
        let mut path = Vec::new();
        let mut k = start;
        while k != usize::MAX && !used[k] {
            used[k] = true;
            path.push(k);
            k = prev[k];
        }
        path.reverse();
        chains.push(path);
    }
    chains
}
```

*Block definition is arbitrary, and the arbitrariness propagates.* GENESPACE (Lovell et al., *eLife* 11:e78526, 2022) exposes it as three parameters: `blkSize`, the minimum unique hits per block (default 5); `nGaps`, the maximum gaps tolerated within a block (default 5); and `synBuff`, the radius around an anchor within which a hit counts as syntenic (default 100). Raise `blkSize` and small blocks vanish, lowering the apparent rearrangement count; raise `nGaps` and adjacent blocks merge across a true breakpoint. Neither setting is wrong, and a reported count of synteny blocks or breakpoints is uninterpretable without them. GENESPACE's substantive move is to restrict synteny inference to hits whose genes share an OrthoFinder orthogroup, collapse tandem arrays to one representative, and recompute gene rank order on the resulting anchors, so presence–absence variation does not read as rearrangement. True orthologs outside syntenic regions are then flagged rather than placed.

SyRI (Goel et al., *Genome Biol.* 2019, doi:10.1186/s13059-019-1911-0) takes the opposite route, working from whole-genome alignments of two chromosome-level assemblies. It builds a DAG over forward alignments of each homologous chromosome pair and finds the highest-scoring path end to end; that path is the syntenic backbone. Inversions are then found by reverse-complementing one chromosome's inverted alignments, rebuilding the graph, and selecting the non-conflicting inversion set maximising total score. What remains is either rearranged footprint or repeat noise.

*Distinguishing rearrangement from assembly error is largely unsolved.* A misjoin produces exactly the alignment signature of a translocation, and a collapsed repeat that of a deletion. SyRI's own sensitivity tracks contiguity — more than 90% of assemblies with N50 above 470 kb reached sensitivity above 0.9 — which is a statement about assembly quality (Ch. 32), not biology. The authors' curation step is the honest answer: split contigs aligning to multiple chromosomes where the conflicting region lacks short-read support. Structural variants within a species are Ch. 42.

At clade scale, Zoonomia reconstructed a mammalian ancestral karyotype from 32 high-contiguity assemblies, assigning 87% of the human genome to 20 ancestral chromosomes and dating 365 rearrangements. Breakpoint rate averages about 2 per million years but varies forty-fold between branches: 3.9/My on the branch to the therian ancestor against 0.1/My between the placental and boreoeutherian ancestors. Nearly half the human genome lies in synteny blocks above 1 Mb shared across all mammals, the longest 22.1 Mb and containing the *HOXD* cluster (Christmas et al. 2023).

## Conserved-element detection

Conservation is scored by comparing observed substitution to what a neutral model predicts. Two formulations dominate and they answer different questions.

**phastCons** (Siepel et al., *Genome Res.* 15:1034–1050, 2005) is a two-state phylo-HMM. Both states carry the same phylogenetic model except that a scale factor $\rho \in [0,1]$ multiplies all branch lengths in the conserved state, so $\rho$ *is* the conserved-state substitution rate relative to neutral; the fitted value was 0.33 for vertebrates. Two transition parameters $\mu$ and $\nu$ determine the transition matrix and are reparameterised as expected conserved-element length and target coverage. Nonconserved branch lengths are fit by EM without annotation, which the authors note avoids depending on fourfold degenerate sites being free of selection. Calibration is the weak point and the paper says so: "We chose a target coverage of 65% (±1%), as estimated from human/mouse comparisons." The vertebrate predictions covered 4.3% of the human genome, but across calibration methods the estimate ranged from 2.8% to 8.1% — a factor of nearly three driven entirely by tuning. Discrete elements come from Viterbi decoding; per-base conservation scores are the forward-backward posterior of the conserved state.

**phyloP** (Pollard et al., *Genome Res.* 20:110–121, 2010) tests each site independently rather than segmenting. It offers four statistics: LRT compares maximum-likelihood fits of null and alternative models, with one-sided p-values from a 50:50 mixture of $\chi^2_1$ and a point mass at zero; SCORE uses a score statistic requiring only the null fit and is much faster; SPH uses the substitution count with an exact null distribution and is somewhat conservative; GERP reports rejected substitutions, expected minus observed. CONACC mode signs the output, positive for conservation and negative for acceleration. For all-branch tests the four have nearly identical power; LRT wins modestly for subtree-specific tests, especially on short elements, and power tracks branch length — primates lowest, laurasiatherians highest. The Discussion's own summary is that "in practice, these methodological differences seem to be relatively unimportant" and that "these methods all depend on accurate alignments of mammalian genomes."

The two differ in what they assert. A phastCons element says a *segment* was generated by a slow-rate process, borrowing power across neighbouring columns to say so; a phyloP score says a *single column* departs from neutral, independently of its neighbours. Asking phastCons where a single base is constrained misreads a segmentation as a per-base call; asking phyloP to delimit an element discards the spatial correlation that makes element-finding tractable.

```python
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

BASES = "ACGT"

def rate_matrix(pi, kappa=2.0):
    """HKY85 generator, normalised to one expected substitution per unit time."""
    Q = np.zeros((4, 4))
    purine = {0, 2}  # A, G
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            transition = (i in purine) == (j in purine)
            Q[i, j] = pi[j] * (kappa if transition else 1.0)
        Q[i, i] = -Q[i].sum()
    return Q / -np.sum(pi * np.diag(Q))

def prune(tree, order, leaf_cols, Q, pi, scale=1.0):
    """Felsenstein pruning over all columns at once.

    tree: {node: (parent, branch_length)}; root has parent None.
    order: node names in post-order (children before parents).
    leaf_cols: {leaf: int array of base indices, 4 meaning gap/missing}.
    Returns log-likelihood per column.
    """
    n_sites = len(next(iter(leaf_cols.values())))
    partial = {}
    for node in order:
        if node in leaf_cols:
            L = np.zeros((n_sites, 4))
            idx = leaf_cols[node]
            known = idx < 4
            L[known] = np.eye(4)[idx[known]]
            L[~known] = 1.0            # missing data contributes no information
            partial[node] = L
        else:
            L = np.ones((n_sites, 4))
            for child, (parent, blen) in tree.items():
                if parent != node:
                    continue
                P = expm(Q * blen * scale)          # 4x4 transition matrix
                L = L * (partial[child] @ P.T)
            partial[node] = L
    root = next(n for n, (p, _) in tree.items() if p is None)
    return np.log(partial[root] @ pi)

def phastcons_posterior(lnl_cons, lnl_neut, mu, nu):
    """Forward-backward posterior of the conserved state, in log space."""
    n = len(lnl_cons)
    log_em = np.vstack([lnl_cons, lnl_neut])                 # state 0 = conserved
    log_A = np.log(np.array([[1 - mu, mu], [nu, 1 - nu]]))
    log_pi0 = np.log(np.array([nu / (mu + nu), mu / (mu + nu)]))

    def lse(x, axis=0):
        m = x.max(axis=axis, keepdims=True)
        return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)

    fwd = np.empty((2, n)); fwd[:, 0] = log_pi0 + log_em[:, 0]
    for t in range(1, n):
        fwd[:, t] = log_em[:, t] + lse(fwd[:, t - 1][:, None] + log_A, axis=0)
    bwd = np.zeros((2, n))
    for t in range(n - 2, -1, -1):
        bwd[:, t] = lse(log_A + (log_em[:, t + 1] + bwd[:, t + 1])[None, :], axis=1)
    post = fwd + bwd
    return np.exp(post[0] - lse(post, axis=0))

def phylop_lrt(tree, order, leaf_cols, Q, pi, site):
    """Per-site LRT against the neutral model; returns CONACC-signed -log10 p."""
    cols = {leaf: idx[site:site + 1] for leaf, idx in leaf_cols.items()}
    ln0 = prune(tree, order, cols, Q, pi, scale=1.0)[0]
    fit = minimize_scalar(
        lambda s: -prune(tree, order, cols, Q, pi, scale=np.exp(s))[0],
        bounds=(np.log(1e-3), np.log(10.0)), method="bounded")
    ln1, s_hat = -fit.fun, np.exp(fit.x)
    # 50:50 mixture of chi2_1 and a point mass at 0 for the one-sided test.
    p = 0.5 * chi2.sf(max(2.0 * (ln1 - ln0), 0.0), df=1)
    score = -np.log10(max(p, 1e-300))
    return score if s_hat < 1.0 else -score
```

### The neutral model is the result

Everything above is calibrated against the neutral model, and the choice of neutral proxy sets the answer. Two proxies are standard and both are wrong in known directions. *Fourfold degenerate sites* — third codon positions where every base encodes the same amino acid — are free of amino-acid selection but not of codon-usage, splicing or regulatory selection; Zoonomia found fourfold degenerate sites overlapping ENCODE3 transcription factor binding sites ($N = 2{,}647{,}541$) significantly more constrained than other fourfold degenerate sites ($\chi^2$, $p < 2.2 \times 10^{-16}$). *Ancestral repeats* — transposon copies inserted before the clade's radiation — are abundant and genome-wide but mutate under repeat-specific biases and are themselves sometimes exapted. A model fitted too slowly inflates apparent constraint everywhere; too quickly and it vanishes.

```bash
# Neutral model from fourfold-degenerate sites of a coding annotation.
msa_view alignment.maf --in-format MAF --4d --features gencode.gff > 4d-codons.ss
msa_view 4d-codons.ss --in-format SS --out-format SS --tuple-size 1 > 4d-sites.ss
phyloFit --tree tree.nwk --msa-format SS --subst-mod REV --out-root neutral 4d-sites.ss

# phastCons: estimate rho from the data, emit elements and posterior scores.
phastCons --target-coverage 0.3 --expected-length 45 --estimate-rho conserved \
          --most-conserved elements.bed --score \
          alignment.ss neutral.mod > phastCons.wig

# phyloP: per-site LRT, signed for conservation and acceleration.
phyloP --method LRT --mode CONACC --wig-scores --msa-format SS \
       neutral.mod alignment.ss > phyloP.wig

# From a HAL directly, which trains the neutral model on the alignment itself.
halPhyloPTrain.py mammals.hal human ancestral_repeats.bed neutral.mod
cactus-phast ./js ./mammals.maf.gz ./mammals.hal human --phyloPMode CONACC
```

## Zoonomia-scale constraint

Zoonomia aligned whole genomes for 240 placental mammal species with Progressive Cactus — "the 241-way reference-free Cactus alignment, with 240 species (domestic dog has two representatives)" — and protein-coding sequence for 428 species with TOGA, covering 19,464 genes, human-referenced (Christmas et al. 2023).

The design target was single-base resolution, and the paper states the power calculation directly: with the 240 species selected, "only 191 positions in the human genome (0.000006%) are expected to be perfectly conserved by chance", against 3.6 million observed — 19,000-fold more. That is what branch length buys; the earlier 29-mammal alignment could not resolve constraint below the element level.

Two constraint figures come out of this and they are not interchangeable. The genome-wide lower bound: "We estimate that at least 10.7% (332 Mb) of the human genome is under constraint via purifying selection", obtained by comparing the genome-wide phyloP distribution against putatively neutrally evolving ancestral repeats. The comparison with 5.5% from 29 mammals (Lindblad-Toh et al., *Nature* 478:476–482, 2011) is a power difference, not a revision of biology.

The per-base call: "Single bases confidently (FDR<0.05) designated as evolutionarily constrained comprise 3.53% (101 Mb) of the human genome." The FDR 0.05 threshold is phyloP ≥ 2.270, and the primate phastCons threshold of ≥ 0.961 was chosen to capture an equivalent genome fraction. The companion paper reports the same analysis as 100,651,377 bases, "or 3.26% of the genome" (Sullivan et al., *Science* 380:eabn2937, 2023). The base counts agree; the implied denominators are 2.85 Gb and 3.09 Gb, so one percentage excludes gap and unplaced bases and the other does not. Quote the base count, not the percentage, unless the denominator is stated.

A single-base constraint call means that this column changed less across ~100 My of placental evolution than a neutral model predicts. It does not say in which cell type, at which life stage, or by which mechanism; Sullivan et al. put it as "a highly constrained base has an impact on some biological process" without specifying which. Constrained bases cluster: 80% lie within 5 bp of another constrained base, so most per-base calls rest on local context rather than standing alone. Coding structure shows the resolution working — 74.1% of non-degenerate sites are constrained against 18.5% of fourfold degenerate sites, start codons, stop codons and splice sites are enriched 24-, 19- and 25-fold ($\chi^2$, $p < 2.2 \times 10^{-16}$), and median phyloP runs 4.9 (IQR 5.8), 6.0 (IQR 4.0) and 0.68 (IQR 2.7) across the three codon positions.

Three element catalogues were derived at decreasing stringency: 4,552 zooUCEs (≥20 bp identical in at least 235 of 240 species, mean 28.9±13.0 bp, refining and expanding sevenfold the 481 original ultraconserved elements of Bejerano et al., *Science* 304:1321–1325, 2004); regions of contiguous constraint, of which 273 reach 500 bp; and 424,179 UNICORNs — unannotated intergenic constrained regions, mean 38±53 bp, together 0.5% of the genome. 48.5% of all constrained bases fall in regions ENCODE3 does not annotate in any cell type or condition.

Constraint here is phylogenetic conservation estimated from a cross-species alignment. Codon models, dN/dS, and tests for positive and balancing selection within or between populations are Ch. 96; the quantities are related but not the same, and a phyloP score carries no information about the direction of selection beyond the conservation/acceleration sign.

## Alignment-dependent failure modes

**The score is a property of the alignment.** Change the aligner, the guide tree, the species set or the masking, and the same genomic position gets a different score — and the guide-tree result above establishes that the alignment is not even a fixed function of the input genomes. This is stronger than "conservation scores have noise": there is no position-intrinsic quantity being estimated with error.

**"Unconstrained" frequently means "unalignable."** Alignment depth in the 241-way alignment varies enormously: only 11% of the human genome aligns to ≥95% (≥228) of the species, while 91% aligns to at least five — and there are five other hominids in the alignment, so the modal human base is supported by near-relatives alone. A column with few aligned species cannot reach the FDR threshold whatever its true constraint, so the per-base constraint map is partly a map of alignability. The pattern is visible by element class: ENCODE promoter-like and enhancer-like candidate cis-regulatory elements align well across most species, whereas CTCF-only elements turn over faster and align shallowly.

**Taxon sampling determines which lineage the signal is attributed to.** Shukla and Gallego Romero (bioRxiv 2025.10.14.682260) re-examined accelerated regions in the thylacine and the grey wolf (Ch. 562) using the 60-way vertebrate alignment, which contains 41 placental mammals from 40 of 127 extant families but only 4 marsupials from 4 of 22 families — three of them assemblies released in 2007, 2009 and 2011. Any change common to marsupials is therefore depleted among the comparison species and reads as lineage-specific. Their reanalysis reproduced 22.4% of the thylacine accelerated regions reported by Feigin et al. against 88.3% of the wolf ones; after adding 12 recent marsupial genomes, four of six reanalysed thylacine-and-wolf accelerated regions showed positive relative rates in other marsupials too, and across 8,505 conserved elements aligned to at least 20 vertebrates none had a relative evolutionary rate associated with the thylacine–wolf convergent phenotype at 5% FDR. The same holds for human accelerated regions: with 49 primates sampled, roughly two-thirds of HARs curated from sparser analyses are in fact conserved among primates.

**Saturation caps the return on depth.** Branch length increases power until neutral sites saturate, after which additional species add alignment burden without information. The 605-way amniote alignment spans an estimated 35.4 neutral substitutions per site; at that depth a neutral column retains essentially no information about its ancestral state.

**Genome quality is a per-species nuisance parameter.** Across a clade assembled from hundreds of projects, contiguity and base accuracy vary by orders of magnitude. A missing or fragmented region reduces alignment depth exactly as a true deletion does, and the deficit correlates with taxonomy, because poorly-assembled species are the hard-to-sample ones.

**One neutral model cannot hold across a large clade.** Generation time, effective population size and mutation spectrum vary across 240 mammals, so a single set of neutral branch lengths is misspecified for every lineage at once: a clade evolving faster than the global neutral model scores as accelerated and one slower as conserved, independently of selection.

**Treating absence of sequence as a character state converts absence of evidence into constraint.** Where conservation is computed as $1 - H/\log 21$ over an alphabet whose twenty-first symbol is the gap, a fully gapped column attains the maximum by construction (Karagöl and Karagöl, bioRxiv 10.64898/2026.10.20.760363).

## Ortholog inference

Scoring constraint needs columns; comparing gene content and function needs orthologs.

**Reciprocal best hits** are the baseline: gene $a$ in species A and $b$ in species B are orthologs if each is the other's best hit. RBH fails exactly where it is needed. After duplication a true ortholog may lose the reciprocity contest to its own paralog, a one-to-many relation cannot be expressed at all, and raw bit scores carry a length bias, since short sequences cannot attain high scores while long sequences generate many hits outscoring the best hits of short ones — on OrthoBench, OrthoMCL showed low recall for short genes and low precision for long ones (Emms and Kelly, *Genome Biol.* 16:157, 2015).

**Graph clustering with length normalisation.** OrthoFinder's original contribution was to remove that bias. For each species pair, hits are sorted by $L_{qh} = L_q \times L_h$ (the product beat the sum empirically), binned at 1,000 hits per bin, the top 5% by bit score retained per bin, and a line fitted in log-log space, $\log_{10} B_{qh} = a \log_{10} L_{qh} + b$; every bit score is then divided by the expected best-hit score at that length. Fitting per species pair also absorbs phylogenetic distance, so true orthologs in distant species are not systematically down-weighted. Each gene's lowest-scoring reciprocal best normalised hit sets its retention threshold, and surviving pairs form a weighted graph clustered by MCL at inflation 1.5. On OrthoBench this gave precision 0.85, recall 0.81, F-score 0.83 — 25% better than OrthoMCL.

**Tree-based reconciliation.** Orthogroups are not orthologs. OrthoFinder 2 (Emms and Kelly, *Genome Biol.* 20:238, 2019) builds a gene tree per orthogroup with DendroBLAST (or MSA plus FastTree), infers the species tree with STAG from unrooted orthogroup trees so that single-copy orthologs are not required, roots it with STRIDE using in-group duplications (Ch. 93, Ch. 94 for the tree machinery), roots each gene tree against the species tree, and classifies internal nodes as speciations or duplications by a hybrid of species overlap and the duplication-loss-coalescence model, using precomputed DLC interpretations so no tree search is needed. On simulated data the hybrid reached F-score 80% against 72% for species overlap alone; full DLCpar reached 91.8% but did not finish a four-species dataset within 120 h.

**OrthoFinder 3** (Emms et al., *Nat. Methods* 23:1327–1333, 2026; figures below from the authors' preprint, bioRxiv 2025.07.15.664860) adds phylogenetic orthogroup delineation — reconciling gene trees with the species tree, splitting orthogroups at ancient duplication nodes and pruning sequences inconsistent with the orthogroup's phylogenetic definition — plus a two-step scalable mode: a core set, recommended under about 100 species and analysed conventionally, and an assign set whose genes are placed into core orthogroups by SHOOT-style profiles searched with DIAMOND, with clades lacking core representation given their own run. FAMSA replaces MAFFT as default aligner and ASTRAL-Pro builds the revised species tree. Reported: a 7% relative increase in orthogroup inference accuracy, the only method to complete 1,024 species inside a seven-day cutoff (128 hours), about 8-fold faster than OrthoFinder 2 above 64 species. The stated cost is precision: SonicParanoid2 achieved 3.7% higher precision against 19% higher recall for OrthoFinder 3.

```bash
# Conventional run: proteomes as one FASTA per species, longest isoform only.
orthofinder -f proteomes/ -t 64 -a 16 -M msa -A famsa -T fasttree

# Scalable mode: core species analysed fully, the rest assigned to core orthogroups.
orthofinder --core core_proteomes/ --assign assign_proteomes/ -t 64
```

Where a whole-genome alignment already exists, TOGA (Kirilenko et al., *Science* 2023) instead classifies alignment chains with a machine-learning model to infer orthologous loci and project annotation through them — how Zoonomia produced coding alignments for 428 species. It inherits the alignment's errors by construction (Ch. 37).

**The benchmarks disagree because the reference is itself inferred.** The Quest for Orthologs benchmark service (Altenhoff et al., *NAR Genomics and Bioinformatics*, 2024, doi:10.1093/nargab/lqae167) runs eight benchmarks over the QfO Reference Proteomes 2022 set — 78 species (48 eukaryotes, 23 bacteria, 7 archaea), 1,383,730 sequences of which 988,778 are canonical — including species-tree discordance, enzyme classification, curated reference trees (SwissTree, TreeFam-A, VGNC) and a feature-architecture similarity test. The authors state plainly that "the methods have very different tradeoffs between recall and precision" and that which method is best "depends on which aspect is considered most important"; they call combining the measures into a single score tempting and advise against it. They add that "aiming for full-length protein orthology will inevitably miss some orthologous relationships", since domain-level events produce partial orthology. The curated reference trees are expert inferences from the same sequence data the methods use, so agreement with them is agreement with an inference procedure, not with history.

## Constraint as a prior for variant interpretation

Two distinct quantities get called constraint and are routinely conflated.

*Phylogenetic constraint* is the quantity above: reduced substitution across species over tens of millions of years, estimated from an alignment. *Human population constraint* — gnomAD's LOEUF and pLI at gene level, and depletion of variation in non-coding regions (Ch. 13) — measures reduced standing variation within one species over tens of thousands of years, estimated from allele frequencies. They correlate without being substitutes: the fraction of constrained coding bases per gene correlates with inverse LOEUF at Spearman $r = -0.55$, which Sullivan et al. read as mutual confirmation given that one reflects about 100 My of mammalian evolution and the other a human variant catalogue. Phylogenetic constraint sees selection against phenotypes that mattered to mammals; population constraint sees selection in the present human population, including on recently-evolved elements no alignment can reach.

Phylogenetic constraint is a strong prior. Across 63 independent GWAS, mammal-constrained bases showed $7.84 \pm 0.37$-fold SNP-heritability enrichment and primate-constrained bases $11.10 \pm 0.40$-fold, exceeding nonsynonymous coding variants ($7.20 \pm 0.78$) and fine-mapped eQTL SNPs ($4.81 \pm 0.31$); removing exonic variants left $6.15$-fold and $9.90$-fold. Bases constrained in both clades reached $16.52 \pm 0.73$-fold, against $8.66 \pm 0.38$ for primate-only and $3.56 \pm 0.40$ for mammal-only. Enrichment declines log-linearly with distance from a constrained base, remaining significant to about 100 kb, while SNPs 1 bp away are already significantly less enriched than constrained SNPs themselves. The coverage limit is equally concrete: 37.8% of protein-coding genes had no constrained coding SNPs at all (Sullivan et al. 2023).

Conservation enters variant classification through two doors. It is an input feature to essentially every variant effect predictor (Ch. 121), from SIFT and PolyPhen onward, and those predictors supply the PP3 and BP4 evidence criteria in ACMG/AMP classification (Ch. 48). It also enters directly: the 2015 ACMG/AMP guidelines state that a variant amino acid present in multiple non-human mammalian species within an otherwise well-conserved region is strong evidence for benignity, implemented by at least one major laboratory as a fixed-weight criterion.

That creates circularity beyond the two forms long recognised — variant-level, where training variants reappear in evaluation, and gene-level, where different variants from the same gene appear in both (Grimm et al., *Hum. Mutat.* 36:513–523, 2015). Tao and Marsh (bioRxiv 10.64898/2026.10.24.761512) demonstrate classification-level circularity empirically: the labels themselves are partly assigned by the predictors. Among rare missense variants from one major ClinVar submitter, likely-benign classifications shifted abruptly towards more benign scores between 2020 and 2021 and now score more benign than that submitter's *benign* variants. Restricting to variants last evaluated from 2023, the proportion classified likely-benign rather than uncertain shows a sharp step precisely at the calibrated BP4_Moderate threshold of BayesDel_noAF ($-0.36$), rising from about 4% to about 10%, while three other calibrated predictors show only a gradual trend. Of 52 predictors examined, all but one showed the same directional shift, including CPT-1, a population-free model not trained on clinical or population variant data and highly unlikely to have been used in classification, which placed third — the shared cause being evolutionary conservation, used by the classifiers and by the conservation-matching criterion alike. Temporal holdouts cannot remove this, because newer classifications rely *more* heavily on computational evidence, so a performance drop on recent variants may be masked or reversed. Shared errors propagate too: a pathogenic variant whose amino acid is tolerated in another species through compensatory change elsewhere in the protein will be called benign by the conservation criterion, scored benign by the predictors, and counted as a correct prediction.

The ascertainment that constraint cannot see is structural, not a gap more genomes will fill. An element that arose in the human or primate lineage has no cross-species signal by construction, and the recently-evolved regulatory fraction is large: 87% of primate-specific transcription factor binding sites overlap transposable elements against 30% of non-primate sites, and constraint is depleted in exactly the repeat classes — SINEs, LTRs — active most recently in primate evolution (Christmas et al. 2023). A variant in a human-specific enhancer receives a phyloP score near zero that means "no cross-species evidence", and a pipeline reading it as "not constrained, therefore tolerated" has converted missing data into evidence of benignity. Most transcription factor binding sites are unconstrained even in the mammalian alignment (Ch. 559), with a distinct constrained minority per factor; for CTCF, constrained sites are largely shared with macaque, rat, mouse and dog with function retained, while unconstrained sites are often shared with macaque alone. Phylogenetic constraint identifies the subset of function that is old, and says nothing about the rest.
