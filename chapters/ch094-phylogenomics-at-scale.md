# Chapter 94 - Phylogenomics at Scale

- [Why loci disagree](#why-loci-disagree)
- [Concatenation is not a species tree estimator](#concatenation-is-not-a-species-tree-estimator)
- [Summary coalescent methods](#summary-coalescent-methods)
  - [Paralogy](#paralogy)
  - [Bypassing gene trees](#bypassing-gene-trees)
- [Full-likelihood MSC](#full-likelihood-msc)
- [Discordance that is not ILS](#discordance-that-is-not-ils)
- [Pandemic-scale placement](#pandemic-scale-placement)
  - [Where placement stops being identifiable](#where-placement-stops-being-identifiable)
  - [Likelihood and support in the low-divergence regime](#likelihood-and-support-in-the-low-divergence-regime)
- [Neural approximations](#neural-approximations)

A single-locus phylogeny (Ch. 93) estimates the history of one stretch of DNA. Genome-scale data supplies thousands of such histories, and they disagree. The disagreement is not noise to be averaged away: under the standard population-genetic model of lineage divergence, loci are *expected* to have different topologies, and the most frequent gene tree topology can be the wrong species tree. Phylogenomics is the set of methods that infer a species history from many locus histories while respecting that fact, plus the separate engineering problem of inference on millions of near-identical sequences, where the obstacle is not model adequacy but the size of the tree.

## Why loci disagree

Within a population of constant diploid effective size $N_e$, two sampled copies of a locus coalesce to a common ancestor at rate $1/(2N_e)$ per generation, and $k$ copies coalesce pairwise at $\binom{k}{2}$ times that rate. Branch lengths measured in units of $2N_e$ generations are *coalescent units*, written $\tau$ below. The multispecies coalescent (MSC) composes these within-population processes along the branches of a species tree: lineages entering an ancestral branch coalesce at that rate, and any that fail to coalesce before the branch's upper end pass into the next ancestral population. Appendix A develops the process properly; what matters here is the consequence.

If two speciations are separated by a short internal branch, lineages often fail to coalesce within it. Three lineages entering the deeper ancestral population then coalesce in a random order, and in two of the three orders the gene tree topology does not match the species tree. This is **incomplete lineage sorting** (ILS). For a four-taxon species tree with internal branch length $\tau$ in coalescent units, the probability that a gene tree matches the species tree is $1 - \tfrac{2}{3}e^{-\tau}$, and the two discordant topologies each have probability $\tfrac{1}{3}e^{-\tau}$. The symmetry of those two minority frequencies is the model's sharpest testable prediction, and the basis of every introgression test built on quartet asymmetry (Ch. 96). Inverting the expression gives an estimator of internal branch length from an observed concordance factor $f$ (Ch. 93 defines gCF and sCF): $\hat{\tau} = -\ln\!\big(\tfrac{3}{2}(1-f)\big)$, valid for $f > 1/3$ (Sayyari and Mirarab, *Mol. Biol. Evol.* 33:1654–1668, 2016).

```python
import math
from collections import Counter
import dendropy

def induced_split(tree, quad):
    """Unrooted quartet topology induced on `quad`, as the frozenset of its two
    cherries. None if a taxon is absent from this gene tree or the quartet is
    unresolved (an unresolved quartet is evidence of nothing and must not be
    counted as support for the majority topology)."""
    present = {lf.taxon.label for lf in tree.leaf_node_iter()}
    if not set(quad) <= present:
        return None
    sub = tree.extract_tree_with_taxa_labels(labels=quad)
    for nd in sub.postorder_internal_node_iter():
        kids = nd.child_nodes()
        if len(kids) == 2 and all(k.is_leaf() for k in kids):
            ab = frozenset(k.taxon.label for k in kids)
            return frozenset((ab, frozenset(set(quad) - ab)))
    return None

def branch_diagnostics(gene_trees, quad):
    """quad = one representative taxon from each of the four blocks defined by a
    focal internal branch of the species tree, ordered so that quad[:2] and
    quad[2:] are the two sides the species tree joins."""
    counts = Counter()
    for gt in gene_trees:
        s = induced_split(gt, quad)
        if s is not None:
            counts[s] += 1
    n = sum(counts.values())
    concordant = frozenset((frozenset(quad[:2]), frozenset(quad[2:])))
    f = counts[concordant] / n
    minority = sorted((v for k, v in counts.items() if k != concordant), reverse=True)
    m1, m2 = (minority + [0, 0])[:2]
    return {
        "n_quartets": n,
        "cf": f,
        "coalescent_length": -math.log(1.5 * (1.0 - f)) if f > 1 / 3 else 0.0,
        # H0: ILS alone, so the two minority topologies are equally frequent
        "asymmetry_chi2_1df": (m1 - m2) ** 2 / (m1 + m2) if m1 + m2 else 0.0,
    }

trees = dendropy.TreeList.get(path="genetrees.nwk", schema="newick",
                              taxon_namespace=dendropy.TaxonNamespace())
print(branch_diagnostics(trees, ("Hsap", "Ptro", "Ggor", "Pabe")))
```

A $\hat{\tau}$ near zero with a non-significant asymmetry statistic says "short branch, ILS, nothing else in evidence". A significant asymmetry says the MSC alone does not account for the data, and the branch length estimate is then meaningless, having been derived under a model the data reject.

## Concatenation is not a species tree estimator

The default response to many loci — concatenate the alignments and run maximum likelihood on the supermatrix — assumes one history generated all sites. Under the MSC that assumption is false, and the error is not merely one of efficiency.

Degnan and Rosenberg (*PLoS Genet.* 2006, doi:10.1371/journal.pgen.0020068) define an **anomalous gene tree** as a topology more probable under the MSC than the topology matching the species tree, and the **anomaly zone** as the region of branch-length space producing one. Their results are structural, not empirical: no anomalous gene trees exist for rooted three-taxon species trees; for four taxa they arise only for asymmetric topologies with short, deep internal branches, symmetric four-taxon trees having no anomaly zone; and Proposition 2 states that "Any species tree topology with $n \ge 5$ taxa produces anomalies". Every species tree with five or more taxa therefore has branch lengths at which the modal gene tree is wrong, so choosing the most frequent gene tree — the "democratic vote" — is, in their words, "positively misleading": it converges on an incorrect answer as the number of loci grows.

Concatenation inherits the problem in a stronger form. Roch and Steel (*Theor. Popul. Biol.* 100:56–62, 2015) prove that maximum-likelihood reconstruction on a concatenation of aligned sequence data sets can be statistically inconsistent — the supermatrix estimate converges to a wrong topology with probability approaching one as data accumulate. That is a theorem about the estimator, not a claim about typical data sets, and its corollary matters more in practice than the inconsistency itself: because the supermatrix treats thousands of loci as one realisation, bootstrap support on a concatenated tree measures sampling variance in the alignment columns, not uncertainty about which history generated them. Concatenation routinely returns 100% support for branches that half the loci contradict. Support inflation, not topological error, is the usual symptom.

## Summary coalescent methods

Summary methods take estimated gene trees as input and return a species tree consistent under the MSC. ASTRAL's objective is quartet-based: find the species tree maximising the number of induced quartet topologies shared with the input gene trees. The choice of quartets is what makes consistency provable. For any four taxa, the MSC makes the species-tree quartet topology the most probable of the three whatever the surrounding topology, so the quartet-frequency majority consistently estimates each quartet, and a tree agreeing with the maximum number of quartets recovers the species tree as loci accumulate. ASTRAL-III (Zhang, Rabiee, Sayyari and Mirarab, *BMC Bioinformatics* 19(Suppl 6):153, 2018) states the condition carefully: summary methods "are all proved statistically consistent under the MSCM, given error-free input gene trees."

Exact maximisation is NP-hard, so ASTRAL searches a constrained space: "a set of clusters $X$ restricts bipartitions that the output species tree may include", and dynamic programming scores every tripartition buildable from $X$ against the internal nodes of the input gene trees. $X$ is seeded from the clusters present in the gene trees, and ASTRAL-III "limits the bipartition constraint set ($X$) to grow at most linearly with $n$ and $k$", giving $O(D(nk)^{1.726})$ time for $D$ the summed degree of unique input nodes. The optimum found is the optimum *within $X$*; consistency survives because the true species tree's bipartitions enter $X$ with probability approaching one as loci accumulate, not because the search is exhaustive.

Three practical features of the ASTRAL family are frequently misused.

**Polytomies are information.** ASTRAL-III scores a degree-$d$ polytomy in $\Theta(d)$ rather than $\Theta(d^3)$, so unresolved gene trees are a natural input, and the paper is explicit that "the gene tree should leave the relationship between identical sequences unresolved". Contracting very low-support gene-tree branches (around 10% bootstrap) often improves accuracy while aggressive filtering hurts, and contraction may cost the guarantee: "the resulting procedure may lose statistical guarantees of consistency."

**Branch support is local and conditional.** ASTRAL reports a local posterior probability computed from the quartet frequencies around each branch under the MSC with a Yule prior (Sayyari and Mirarab 2016): the probability that a quadripartition is in the species tree *assuming the four clusters around it are correct* — "we further assume that all four clusters around the branch we are scoring are correct." A local PP of 1.0 therefore does not bound error in the surrounding topology. Estimated gene trees have "a small impact on the precision but a substantial impact on the recall" of these values, and coalescent branch lengths are biased downward when gene tree error is high, so "should be treated as lower bounds."

**Weighting beats filtering.** wASTRAL (Zhang and Mirarab, *Mol. Biol. Evol.* 39:msac215, 2022) replaces the binary include/contract decision with continuous weights. A quartet's support weight is one minus the product of $(1 - s(e))$ over the branches on the path between its anchor nodes; its length weight is $e^{-L}$ for $L$ the summed terminal-branch length in substitution units, down-weighting quartets with long terminal branches; the hybrid multiplies the two. Weights are computed from $O(n)$ gene-tree branches rather than by enumerating $\Theta(n^4)$ quartets, giving $O(k \cdot n^{1.5+\epsilon} \cdot H)$ time for $k$ genes, $n$ species, mean gene-tree height $H$. Support weighting "essentially assumes support values are probabilities of correctness and that branches are independent", both of which the authors concede are disputable, and consistency was proven for support and length weighting separately, not for the hybrid. Length weighting is explicitly unsuitable when discordance comes from duplication-loss or horizontal transfer. The accuracy gain came from the objective, not the optimiser: the divide-and-conquer heuristic was *less* accurate than ASTRAL-III's search on complete data.

ASTER (Zhang, Nielsen and Mirarab, *Mol. Biol. Evol.* 42:msaf172, 2025) reimplements the family on a shared search engine — greedy stepwise placement, NNI refinement, then ASTRAL-style dynamic programming over tripartitions from the initial trees — and supersedes the standalone tools. **ASTRAL-IV** scales linearly in the number of genes; it inferred a 363-species bird phylogeny from 63,430 gene trees in about two hours on 32 CPU cores, against about 31 hours for GPU-enabled ASTRAL-MP on four P100s. **wASTRAL** is the recommended default for single-copy gene trees, with aBayes gene-tree support. **ASTRAL-Pro3** handles multi-copy families.

```bash
# single-copy gene trees, weighted by branch support and length (recommended default)
wastral --root Outgroup -i genetrees.nwk -o species.nwk -t 16

# unweighted, with substitution-unit branch lengths on the species tree
astral4 -i genetrees.nwk -o species.nwk -t 16

# multi-copy families: one gene tree per family, leaf labels mapped to species
astral-pro3 -a gene2species.map -i families.nwk -o species.nwk -t 16

# gene trees with aBayes support, for the weighting schemes above
iqtree3 -S loci_dir -m MFP --abayes -T AUTO --prefix loci
```

### Paralogy

Orthology inference (Ch. 95) is normally a prerequisite: one copy per species per locus. ASTRAL-Pro (Zhang, Scornavacca, Molloy and Mirarab, *Mol. Biol. Evol.* 2020, doi:10.1093/molbev/msaa139) removes it by tagging each internal node of a rooted gene tree as a duplication or a speciation, and counting only **speciation-driven quartets** — quartets on four distinct species for which the LCA of any three leaves is a speciation node. Quartets on the same four species sharing an anchor LCA form one equivalence class and count once, preventing a large family from contributing quartet weight proportional to its copy number. A node "can be tagged as speciation only if" its two child subtrees span mutually exclusive species sets; rooting and tagging use a parsimony criterion penalising duplications and losses equally and not penalising ILS.

The guarantees are narrower than the method's use suggests. ASTRAL-Pro is consistent under the MSC with single-copy input, where it reduces to ASTRAL, and under a duplication-loss model with correctly rooted and tagged trees. Under both processes jointly the authors state plainly: "we do not currently have a proof of consistency of ASTRAL-Pro under models that combine GDL and ILS." Tagging "is not guaranteed to find the correct tags or the root under complex scenarios" involving duplication followed by loss, and whole-genome duplication, interlocus gene conversion and hemiplasy were not simulated. Weighting is also unavailable for multi-copy input — ASTER reports that "no scalable algorithm has been devised to allow quartet weighting" there — so ASTRAL-Pro3 uses neither support nor branch lengths.

### Bypassing gene trees

Summary methods are only as good as their input gene trees, and short loci give poor ones. CASTER (Zhang, Nielsen and Mirarab, *Science* 2025) scores quartets directly from site patterns in a whole-genome alignment (Ch. 95), eliminating the need to predefine recombination-free loci. Each site pattern contributes a weight to each of the three topologies of each quartet, summed over sites and quartets without enumerating quartets. The weighting is derived to be a consistent estimator under JC69 and extended to F84 (CASTER-site) and GTR (CASTER-pair, which pairs sites assumed to "mutate independently but share the same evolutionary history", and is less robust to rate heterogeneity). On 241 mammalian genomes, 1.8 billion sites were analysed in 30 hours on a 64-core node. WASTER (Zhang and Nielsen, bioRxiv 2025.01.20.633983, since published in *Mol. Biol. Evol.*) pushes the same objective back to unassembled reads via $k$-mer-derived variable sites, recovering trees at 1.5× coverage, with the caution that it "is not well suited for reconstructing deep phylogenies".

Direct site-based inference trades gene-tree estimation error for a strong assumption that alignment columns are reliable. CASTER has no mechanism to down-weight misaligned regions; its authors list incorporating alignment quality into the objective as future work. Misalignment in a whole-genome alignment is systematic rather than random, which is the error mode a quartet-counting objective handles worst.

## Full-likelihood MSC

BPP (Flouri, Jiao, Rannala and Yang, *Mol. Biol. Evol.* 2018, doi:10.1093/molbev/msy147) and StarBeast3 (Douglas, Jiménez-Silva and Bouckaert, *Syst. Biol.* 71:901–916, 2022) integrate over gene trees rather than conditioning on point estimates, jointly sampling the species tree, divergence times, population sizes and every gene tree. They use the data more efficiently than summary methods at low information per locus, and propagate gene-tree uncertainty instead of assuming it away.

They stop scaling for reasons intrinsic to transdimensional MCMC rather than to any one implementation. Per-iteration cost is roughly linear in loci — "Increasing the number of loci should also have a near linear effect on the computation for each MCMC iteration" — but mixing degrades, "making it more difficult for the algorithm to move from one species tree to another", and the number of rooted species trees "increases explosively with the number of species." BPP's species-tree analyses are reported for 919 loci in shrews and about 10,000 in gibbons, with the caveat that "the algorithm was noted to have mixing problems in analysis of such large data sets", and the authors state that "many modern data sets are too large to be simultaneously analyzed using BPP in a reasonable time period (hours or days)". Its JC69 likelihood further restricts it to "closely related species with sequence divergences below ∼10%", and the model assumes no within-locus recombination, free recombination between loci, no gene flow, neutrality and a clock. StarBeast3's parallelised gene-tree operators converge "on large data sets with hundreds of genes" and run up to one-and-a-half orders of magnitude faster than StarBeast2, but its published benchmarks top out at tens of species, the 36-species spider data set requiring over a month. Monte Carlo error adds a floor: halving an estimate's standard error requires quadrupling the sample.

The binding constraint is therefore taxon count, not locus count: tens of species with hundreds to thousands of loci is full-likelihood territory, hundreds of species is summary-method territory, thousands is site-based or placement territory.

## Discordance that is not ILS

Summary methods assume all discordance is ILS. Four other processes produce it, and quartet counts alone cannot separate them.

**Paralogy.** Mistaking paralogues for orthologues inserts a duplication history into the species-tree estimate. ASTRAL-Pro addresses it by explicit tagging; summary methods on unverified single-copy sets do not.

**Horizontal transfer.** A transferred locus has a genuinely different topology. Length weighting is actively harmful here, because a transferred copy need not sit on a long terminal branch.

**Introgression.** Post-divergence gene flow raises one discordant topology above the other, breaking the MSC's symmetry prediction. The asymmetry statistic above is the detection signal; $D$/ABBA-BABA, QuIBL and HyDe formalise it (Ch. 96). Summary methods return a tree regardless, and ILS plus introgression can place the estimate outside the set of trees either process alone would favour.

**Alignment and model error.** Misalignment (Ch. 22) and model misspecification (Ch. 93) produce gene-tree error correlated across loci sharing the same compositional or rate heterogeneity, so it does not average out. Molloy and Warnow (*Syst. Biol.* 67:285–303, 2018) give the practical consequence: "much of the total discord is due to gene tree estimation error", so discordance between estimated gene trees and the species tree is a poor proxy for true ILS unless that error is very low. Their filtering results are counter-intuitive and worth following — removing high-error genes helps summary methods "only when ILS is sufficiently low", because high ILS needs many loci and discarding them costs more than the error they carry, while filtering on missing data "generally reduces accuracy for all methods, and so is not recommended."

That is the dominant failure mode in practice. At short internal branches gene-tree estimation error exceeds the ILS signal, and a summary method given erroneous gene trees is consistent for a model whose input it does not have. Diagnosing it means reporting gene-tree support distributions alongside the species tree, not the species tree's own support.

## Pandemic-scale placement

At the other extreme sit millions of genomes separated by a handful of substitutions each. Nothing above applies: there is one locus, no ILS, and the problem is that the tree has eight million tips.

The enabling data structure is the **mutation-annotated tree** (MAT), a phylogeny whose branches carry the nucleotide substitutions inferred on them rather than whose tips carry sequences. Each sample's genotype is the composition of the mutations on its root-to-tip path, so the alignment is never materialised. The compression is severe: UShER's original MAT occupied about 3.4 MB against 1.14 GB for the equivalent MSA, "a >300× improvement", and a three-million-sample MAT is 136 MB uncompressed against 88 GB as FASTA and 174 GB as VCF.

UShER (Turakhia et al., *Nat. Genet.* 2021, doi:10.1038/s41588-021-00862-7) places new samples by maximum parsimony. Fitch–Sankoff runs once to build the MAT; thereafter, placing a query means searching the whole reference tree for the branch minimising the **branch parsimony score**, "the minimum number of additional mutations (the parsimony score) required to accommodate a sample placement at a given branch." Parsimony rather than likelihood is the right choice for a specific reason, not for speed: "long branch attraction is not an issue" for SARS-CoV-2, because a new genome is separated by less than one mutation on average from its nearest neighbour, and in that regime parsimony and likelihood trees were practically consistent while the parsimony tree was more interpretable, mutations being labelled on internal branches. The reasoning fails as soon as divergence rises; the method is correct for its regime and wrong outside it.

The inner loop is a depth-first traversal that maintains the current node's genotype as a sparse difference from the reference, applying and undoing branch mutations in place.

```rust
use std::collections::HashMap;

/// Reference allele sentinel: a position absent from a state map holds the reference base.
const REF: u8 = b'.';

pub struct Mat {
    pub children: Vec<Vec<u32>>,
    pub branch_muts: Vec<Vec<(u32, u8)>>, // (genome position, derived allele)
    pub root: u32,
}

/// Mutations needed on a new terminal branch if `query` attaches below this node.
fn extra_mutations(state: &HashMap<u32, u8>, query: &HashMap<u32, u8>) -> u32 {
    let mut n = 0;
    for (&p, &a) in query {
        if *state.get(&p).unwrap_or(&REF) != a {
            n += 1;
        }
    }
    for (&p, &a) in state {
        if a != REF && !query.contains_key(&p) {
            n += 1;
        }
    }
    n
}

impl Mat {
    /// Minimum branch parsimony score and every node attaining it. More than one
    /// node attaining the minimum means the placement is not identifiable.
    pub fn place(&self, query: &HashMap<u32, u8>) -> (u32, Vec<u32>) {
        let mut state = HashMap::new();
        let mut best = u32::MAX;
        let mut hits = Vec::new();
        self.walk(self.root, query, &mut state, &mut best, &mut hits);
        (best, hits)
    }

    fn walk(&self, node: u32, query: &HashMap<u32, u8>, state: &mut HashMap<u32, u8>,
            best: &mut u32, hits: &mut Vec<u32>) {
        let mut undo = Vec::with_capacity(self.branch_muts[node as usize].len());
        for &(pos, allele) in &self.branch_muts[node as usize] {
            undo.push((pos, state.insert(pos, allele)));
        }
        let s = extra_mutations(state, query);
        if s < *best {
            *best = s;
            hits.clear();
            hits.push(node);
        } else if s == *best {
            hits.push(node);
        }
        for &c in &self.children[node as usize] {
            self.walk(c, query, state, best, hits);
        }
        for (pos, prev) in undo.into_iter().rev() {
            match prev {
                Some(a) => state.insert(pos, a),
                None => state.remove(&pos),
            };
        }
    }
}
```

Production UShER adds an upper-bound prune abandoning a subtree once its best attainable score exceeds the incumbent, early termination of the set-difference computation, and condensation of identical samples into one node. With a preprocessed MAT it places 1,000 samples in about 18 s on 16 threads, against about 27 min per sample for EPA-ng at 791.82 GB peak memory.

Sequential greedy placement "can occasionally lead to a suboptimal tree structure", which `matOptimize` repairs (Ye et al., *Bioinformatics* 38:3734–3740, 2022) by searching SPR moves in parallel and applying batches of non-conflicting profitable moves, the radius "limited to 2" in the first iteration and doubling thereafter. On a three-million-sample tree it finished in 7.7 h where TNT "did not even start applying profitable moves within the 24-h time limit"; on a one-million-sample tree a round took 109 min on 64 vCPUs and 11.5 min on 1,024, peak memory under 10 GB. On that three-million tree radius-2 moves captured only about 20% of the available improvement, so a short radius on a large tree under-optimises.

Inspection is its own problem at this size, solved by streaming a MAT into a WebGL renderer: Taxonium (Sanderson, *eLife* 11:e82392, 2022) "allows the exploration of trees with tens of millions of nodes in the browser for the first time", with client-side loading limited to roughly six million terminal nodes by browser memory. The public SARS-CoV-2 MAT, built from GenBank, COG-UK and CNCB sequences, held 8,473,447 genomes on 2026-12-26 in a 178 MB compressed protobuf (UCSC `hgdownload.gi.ucsc.edu/goldenPath/wuhCor1/UShER_SARS-CoV-2/`) — hence the downsampled `ShUShER` build. Surveillance use is Ch. 102 and Ch. 103; the placement machinery is what makes daily rebuilds possible.

```bash
curl -O https://hgdownload.gi.ucsc.edu/goldenPath/wuhCor1/UShER_SARS-CoV-2/public-latest.all.masked.pb.gz
gunzip public-latest.all.masked.pb.gz

# consensus genomes aligned against NC_045512.2 (reference first in the FASTA),
# converted to VCF with known problematic sites masked
faToVcf -maskSites=problematic_sites_sarsCov2.vcf aligned.fa new.vcf

usher -i public-latest.all.masked.pb -v new.vcf -o updated.pb -T 16 -d out/
matOptimize -i updated.pb -o optimized.pb -r 8 -T 16

# placement uncertainty per query: equally parsimonious placements and
# neighbourhood size score, plus the full list of candidate parents
matUtils uncertainty -i optimized.pb -s query_ids.txt -e epps.tsv -o placements.tsv

# a context subtree around the queries, and a Taxonium protobuf for inspection
matUtils extract -i optimized.pb -s query_ids.txt -k "query1:500" -t context.nwk
matUtils extract -i optimized.pb -M metadata.tsv -g ncbiGenes.gtf \
                 -f NC_045512v2.fa -l tree.taxonium.pb
```

### Where placement stops being identifiable

The limit is not computational. Parsimony cannot distinguish placements requiring the same number of mutations, and at SARS-CoV-2 divergence many do: "15% of real samples had more than 1 equally parsimonious placement on the reference phylogeny", while samples with a unique most-parsimonious placement were 97% consistent with the reference tree. Reporting a single placement for a sample with several equally parsimonious ones is the standard error in surveillance pipelines, and `matUtils uncertainty --find-epps` exists to prevent it.

Three further artefacts are structural. Missing data destroys resolution — with 50% of sites masked, "only 41.9% of samples were assigned identical sister nodes as their true placement". Correlated sequencing error is worse than random error: "Systematic errors should be rigorously identified and removed before sample placements are performed", because two perfectly correlated errors shared by unrelated samples "drastically affect UShER performance" by creating a spurious clade that parsimony prefers. And recombination violates the single-tree assumption outright; RIPPLES screens for recombinants on the premise that "a detectable recombinant sequence must have a long branch in its phylogenetic ancestry" (Ye et al., bioRxiv 2021.12.03.470766). UShER also ignores indels. Transmission inference built on these placements inherits every one of these limits (Ch. 105).

### Likelihood and support in the low-divergence regime

MAPLE's insight is that when every sequence differs from a reference by a fraction of a percent, the phylogenetic likelihood vectors are nearly identical to the reference's and can be stored as differences too, giving "much faster (although more approximate) likelihood calculation than the standard" pruning algorithm. CMAPLE (Ly-Trong, Bielow, De Maio and Minh, *Mol. Biol. Evol.* 2024, doi:10.1093/molbev/msae134) reimplements this in C++ and reconstructed a million-genome SARS-CoV-2 tree in 11 days using 15.4 GB RAM. Its validity conditions are explicit: "the CMAPLE algorithm only works on low divergence sequences", by default requiring each sequence to be at most 6.7% divergent from the reference with mean divergence at most 2%, and the algorithm "assumes all sites in the alignment evolve at the same substitution rate". Sequencing-error models are not implemented. IQ-TREE 3 (Wong, Ly-Trong, Ren, Demotte, Banos, Roger, Susko, Bielow, De Maio, Goldman, Hahn, dos Reis, Vinh, Huttley, Lanfear and Minh, *Mol. Biol. Evol.* 2026, msag117) integrates CMAPLE and exposes the regime decision as a switch: `--pathogen` "Apply CMAPLE tree search algorithm if sequence divergence is low, otherwise, apply IQ-TREE algorithm", with `--pathogen-force` overriding the test. Selecting the search algorithm by measured divergence rather than by the analyst's assumption makes the regime boundary auditable.

Branch support needed its own measure here. Bootstrap resampling of a 30 kb genome in which a branch is defined by one mutation is near-degenerate, and cladistic support measures are, as the SPRTA authors put it, infeasible on trees "too large for the feasible application of any existing cladistic branch support measure". SPRTA (De Maio, Ly-Trong, Martin, Minh and Goldman, *Nature* 2025, doi:10.1038/s41586-025-09567-x) scores each branch by the likelihood of the current tree divided by the summed likelihoods of all alternatives generated by single SPR moves relocating the subtree below that branch, screening candidates with fixed branch lengths and fully evaluating only those within about one mutation's log-likelihood cost. The quantity is not clade support: SPR moves on branch $b$ preserve the clade $b$ defines, so the score is "an approximate probability that $B$ evolved directly from $A$" — confidence in a lineage's inferred ancestor, which is the question a surveillance analyst actually asks. On 2,072,111 real SARS-CoV-2 genomes it ran where no cladistic measure could, and on genomes simulated along a 2,250,054-genome background tree it "is the only method that reliably assigns higher support to correctly inferred mutation events". Rogue taxa "by definition will have many possible placements but all with similarly low SPRTA support", and "mostly do not affect the SPRTA support scores of ancestral nodes" — the local formulation contains the damage rather than propagating it. Its stated limitation is the same regime boundary: at higher divergence, the mutation-based benchmark used to validate it "might not be readily interpretable."

```bash
iqtree3 --pathogen -s genomes.fa -m GTR --sprta --sprta-other-places \
        --estimate-MAT -T 16 --prefix run
```

## Neural approximations

Simulating sequence evolution is cheap; computing its likelihood is not. That asymmetry motivates amortised inference: simulate millions of (tree, alignment) pairs, train a network to invert the map, pay the cost once.

**Phyloformer** (Nesterenko, Blassel, Veber, Boussau and Jacob, *Mol. Biol. Evol.* 42:msaf051, 2025) predicts all $\binom{n}{2}$ pairwise evolutionary distances from an MSA using six axial self-attention blocks over pair-by-site representations, then hands the matrix to FastME. Maintaining a representation per *pair* rather than per sequence is the design choice that lets a pairwise distance estimate depend on the whole alignment, which is what distance methods normally discard. The validated conditions are narrow and stated: amino-acid alphabet, trained on 170,616 MSAs of 50 sequences and 500 sites simulated with AliSim under LG+GC along rescaled birth–death trees, tested on 10 to 100 leaves. Accuracy was stable outside the trained leaf count and sequence length, matched IQ-TREE's under LG+GC at up to 135× lower runtime, and exceeded all competitors under two models whose likelihoods are intractable — Cherry, with pairwise inter-site dependencies, and SelReg, with site-wise selective regimes. The authors are unambiguous that this is model-based inference: "it is not immune to model misspecification: we observed for example that Phyloformer trained on LG+GC underperformed on data simulated under Cherry or SelReg and vice-versa." Topological accuracy degraded relative to distance accuracy as leaf count grew.

**Phyloformer 2** (Blassel, Boussau, Lartillot and Jacob, arXiv:2510.12976) replaces the point estimate with a neural posterior estimator: an EvoFormer-derived encoder feeds a BayesNJ module factorising the tree distribution over successive cherry merges, with shifted-Gamma and Beta distributions on branch lengths. Trained on ~1.3M 50-taxon LG+G8 simulations and fine-tuned across 10–170 taxa, it beat IQ-TREE and FastTree topologically for 10–175 leaves and approximated RevBayes posteriors with reasonable calibration, one to two orders of magnitude faster. Its stated limits are the ones that matter: it caps out above 200 sequences, and "like other NPE methods, Phyloformer 2 would currently produce poor estimates with no warning when presented with inputs far from its training data" — a failure mode likelihood methods do not have, having no training distribution to leave.

**Quartet classifiers** came first and generalised worst. Zou, Zhang, Guan and Zhang (*Mol. Biol. Evol.* 2020, doi:10.1093/molbev/msz307) trained residual networks on 100,000 simulated amino-acid quartets — 85% ordinary, 15% constructed to be long-branch-attraction-prone, exchangeability matrices drawn from PAML's nine empirical matrices, per-branch heterotachy — and beat RAxML on their own test sets by small margins (1,881 against 1,868 correct of 2,000 on the mixed set; 1,659 against 1,600 on LBA trees). Zaharias, Grosshauser and Warnow (*J. Comput. Biol.* 29:74–89, 2022) found quartet networks plus quartet amalgamation less accurate than maximum likelihood and even maximum parsimony, attributing the gap to the quartet restriction itself: global methods estimate a tree from all taxa at once and exploit taxon sampling, which a quartet-at-a-time method cannot.

**Neural model selection.** ModelRevelator (Burgstaller-Muehlbacher, Crotty, Schmidt, Reden, Drucks and von Haeseler, *Mol. Phylogenet. Evol.* 188:107905, 2023) replaces ML+BIC selection with two networks: `NNmodelfind` choosing among JC, K2P, F81, HKY, TN93 and GTR, and `NNalphafind` deciding whether $\Gamma$ rate heterogeneity is needed and estimating $\alpha$. Trained on 242,688 Seq-Gen alignments over Yule trees of 8, 16, 64 and 128 taxa with parameters fitted to 1,843 empirical loci — `NNmodelfind` on 1 kb alignments, `NNalphafind` on 10 kb — the result has a revealing shape. Accuracy matched ML+BIC at the trained length, collapsed at 100 bp, and *failed to improve* at 100 kb where ML+BIC approached 100%, because the fixed-size input means a longer alignment contributes no more information. It held up at 256 and 1,024 taxa, where ML+BIC increasingly over-selected complex models. The network wins where likelihood selection is expensive and loses where it is easy.

**The simulation-to-reality gap is the live question.** Alizadeh Vandchali, Guang, Sapoval, Yan, Nakhleh and Kyrillidis (arXiv:2612.30157) trained a 664k-parameter column-wise pair encoder on 5.7M leaf pairs from GTR+$\Gamma$ simulations and cut mean squared error against IQ-TREE by a factor of 2.6 in distribution. On 250 OrthoMaM mammalian and 168 1KITE arthropod sub-alignments, the zero-parameter 1969 Jukes–Cantor correction beat the pair encoder, Phyloformer-DNA and FIREFLY on Pearson and Spearman correlation and on normalised Robinson–Foulds against per-MSA IQ-TREE GTR+$\Gamma_4$ references, winning 198/200 and 168/168 MSA-level head-to-heads; the reversal reproduced on the canonical DS1–DS8 benchmarks used by at least six neural-phylogenetics papers. Their own framing is the careful one: the references are "model-based references, not observable truth", and they decompose the risk into an information ceiling on what a sequence pair can reveal and a simulation-to-target shift, identifying neither as the sole cause. Two controls sharpen it. A parametric bootstrap on 1KITE — simulating under the very GTR+$\Gamma_4$ fits IQ-TREE produced for the real data — made the encoders *worse*, Pearson $r$ falling from 0.640 to 0.120 for one variant and from 0.688 to $-0.670$ for another while JC improved slightly, pointing away from reference misspecification and toward training-distribution mismatch; training distances had mean 0.31 and 95th percentile 1.30 against 1KITE's 1.45 and 2.75. And Pythia difficulty scores invert the convenient explanation: the real alignments on which the networks fail are easy (median 0.04–0.17) while the simulated data on which they succeed is hard (median 0.56).

Evaluation practice is the mechanism behind this, and it is the mechanism of Ch. 14. An estimator trained on simulations and tested on held-out simulations from the same generator has no test set in any useful sense: the split is random with respect to the only axis that matters, distance from the training distribution. Reporting in-distribution MSE alongside a zero-parameter classical baseline on real alignments is the minimum defensible protocol — and simulated MSE, the metric the networks directly optimise, produced the single favourable column in that study's grid, with JC winning even on simulated Robinson–Foulds and Pearson $r$.

The defensible position is narrow and real. Amortised inference is the only practical route to inference under substitution models whose likelihoods cannot be computed, which is a capability no likelihood method has. It is not a faster substitute for maximum likelihood under models that can be computed, and a trained estimator's validated conditions — alphabet, taxon count, sequence length, divergence range, simulator, substitution model — are its specification, not incidental experimental detail. Outside them performance is not established, and in the pairwise-distance case it has been measured and found worse than a formula from 1969.
