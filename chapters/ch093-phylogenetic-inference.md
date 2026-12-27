# Chapter 93 - Phylogenetic Inference

- [Parsimony](#parsimony)
- [Distance methods](#distance-methods)
- [Maximum likelihood](#maximum-likelihood)
- [Substitution models](#substitution-models)
  - [Rate heterogeneity across sites](#rate-heterogeneity-across-sites)
  - [Mixtures over amino-acid composition](#mixtures-over-amino-acid-composition)
  - [Nonreversible models and the root](#nonreversible-models-and-the-root)
- [Partitions and mixtures](#partitions-and-mixtures)
- [Model selection and model adequacy](#model-selection-and-model-adequacy)
- [Bayesian inference](#bayesian-inference)
- [Branch support](#branch-support)
- [Concordance factors](#concordance-factors)
- [Where inference fails](#where-inference-fails)

A phylogeny is a graph-structured latent variable: a bifurcating tree whose leaves are observed sequences, whose internal nodes are unobserved ancestors, and whose edges carry an expected amount of evolutionary change. Inference takes an aligned matrix of $n$ sequences by $m$ sites (alignment itself is Ch. 22) and returns a topology, branch lengths and the parameters of a stochastic process over characters. The estimand is discrete in one coordinate and continuous in the others; the discrete coordinate has $(2n-5)!!$ values for unrooted bifurcating trees, $2.8 \times 10^{74}$ at $n = 50$.

Three criteria dominate — minimise character changes, fit a distance matrix, or maximise or integrate a likelihood under an explicit substitution process — and they do not estimate one quantity. Parsimony and distance methods estimate a topology; likelihood estimates a topology *given a model*; Bayesian inference a distribution over topologies given a model and priors.

## Parsimony

The parsimony criterion scores a topology by the minimum number of character-state changes needed to explain the data on it. For a fixed tree and an unordered character with equal change costs, Fitch's algorithm computes this in one postorder traversal (Fitch, *Syst. Zool.* 20:406–416, 1971): an internal node's state set is the intersection of its children's sets where that is non-empty, otherwise their union, in which case the score increments by one. The rule is minimal only on bifurcating nodes.

```python
import dendropy

BITS = {"A": 1, "C": 2, "G": 4, "T": 8}
AMBIG = 15  # any nucleotide; gaps are missing data, not a fifth state


def fitch(tree: dendropy.Tree, matrix: dendropy.DnaCharacterMatrix) -> int:
    """Unweighted parsimony score of a bifurcating tree, summed over sites."""
    seqs = {t.label: matrix[t].symbols_as_string().upper() for t in matrix.taxon_namespace}
    score = 0
    for i in range(len(next(iter(seqs.values())))):
        for node in tree.postorder_node_iter():
            if node.is_leaf():
                node.pstate = BITS.get(seqs[node.taxon.label][i], AMBIG)
                continue
            inter, union = AMBIG, 0
            for c in node.child_node_iter():
                inter &= c.pstate
                union |= c.pstate
            if inter:
                node.pstate = inter
            else:
                node.pstate = union
                score += 1
    return score
```

Sankoff's algorithm generalises this to arbitrary state-transition costs (Sankoff, *SIAM J. Appl. Math.* 28:35–42, 1975). Each node $v$ carries a vector $g_v(i)$ of the minimum subtree cost given that $v$ is in state $i$:

$$g_v(i) = \sum_{c \in \text{children}(v)} \min_j \left[ c_{ij} + g_c(j) \right]$$

with a leaf's vector $0$ at its observed state and $\infty$ elsewhere, at $O(n s^2 m)$ against $O(n s m / w)$ for bitset Fitch. Sankoff is the choice when transitions and transversions, or codon changes, carry different weights — which is also where parsimony smuggles in a model without estimating one.

Finding the minimum-score topology is NP-hard, so parsimony search uses the hill-climbing machinery of likelihood search. Parsimony's decisive property is statistical, not computational. In the four-taxon case with two long branches separated by a short internal branch, parsimony converges on the wrong topology as sequence length increases (Felsenstein, *Syst. Zool.* 27:401–410, 1978). With $P$ the probability of change on each long branch and $Q$ that on each short branch, his equation (18) gives consistency when $P^2 < Q(1-Q)$, reducing for small $Q$ to $P \approx Q^{1/2}$. Outside that region, parallel changes on the long branches outnumber the informative synapomorphies on the internal branch and the method is *inconsistent*: more data increases confidence in the wrong tree. This is long-branch attraction — a property of the estimator, not of small samples — and bootstrapping cannot detect it, since every replicate carries the same excess of parallel changes.

Parsimony survives as a starting-tree generator — IQ-TREE builds initial trees by randomised stepwise-addition parsimony — and in the site-pattern counting behind concordance factors, not as a criterion for divergent sequences.

## Distance methods

Distance methods compress the $n \times m$ alignment to an $n \times n$ matrix of pairwise distances, then fit a tree to it. The compression is the whole story: a pairwise distance corrects observed differences for multiple substitutions under a two-sequence model, discarding which sites supported which inference, every character-state pattern shared by three or more taxa, and the covariance among distances induced by shared branches.

Neighbour-joining iteratively joins the pair minimising $Q_{ij} = (n-2)d_{ij} - r_i - r_j$, where $r_i = \sum_k d_{ik}$ (Saitou and Nei, *Mol. Biol. Evol.* 4:406–425, 1987). The $r$ correction is what makes NJ consistent for additive distances rather than a nearest-pair clusterer: subtracting row sums removes the effect of a taxon's own long terminal branch, which is long-branch attraction in clustering form. BIONJ weights the two merged subtrees by the estimated variance of their distances when reducing the matrix, since distances to distant taxa carry far larger variance (Gascuel, *Mol. Biol. Evol.* 14:685–695, 1997). Minimum evolution instead takes total tree length as the objective; FastME 2.0 implements balanced and ordinary-least-squares minimum evolution with NNI and SPR refinement at $O(kn^2)$ for $k$ iterations, so with $k < n$ its cost resembles NJ's $O(n^3)$ (Lefort, Desper and Gascuel, *Mol. Biol. Evol.* 32:2798–2800, 2015).

Distance methods persist because they are the only tree builders that run at hundreds of thousands of taxa, and they supply starting trees for likelihood search. DecentTree, the starting-tree engine inside IQ-TREE 3, reimplements NJ and BIONJ with vectorised and RapidNJ-style memory access, reporting itself "up to 6-fold faster than the fastest existing Neighbour-Joining software" at "∼1.5× to ∼3× more memory than RapidNJ" (Wang et al., *Bioinformatics* 2023, doi:10.1093/bioinformatics/btad536). The same paper records the limit: "more than 70% of branches in the 64 000 sequence COVID tree represent <1 substitution", so most short branches there are resolved at random.

## Maximum likelihood

Given a continuous-time Markov process with rate matrix $Q$, stationary distribution $\boldsymbol{\pi}$ and transition probabilities $P(t) = e^{Qt}$, a site's likelihood under a fixed tree sums over all assignments of states to internal nodes. Felsenstein's pruning algorithm does this in $O(n s^2)$ per site rather than $O(s^{n-1})$ by factorising the sum along the tree (Felsenstein, *J. Mol. Evol.* 17:368–376, 1981). With $L_v(i)$ the probability of the data below $v$ given $v$ in state $i$,

$$L_v(i) = \prod_{c \in \text{children}(v)} \left[ \sum_j P_{ij}(t_c) L_c(j) \right]$$

with $L_{\text{leaf}}(i) = \mathbb{1}[\text{observed state} = i]$ and site likelihood $\sum_i \pi_i L_{\text{root}}(i)$. Under a time-reversible model the result is independent of root placement, which is why reversible models yield unrooted trees.

```python
import jax.numpy as jnp
from jax.scipy.linalg import expm
from jax.scipy.optimize import minimize


def gtr_q(exch, pi):
    """GTR matrix from 6 exchangeabilities (AC,AG,AT,CG,CT,GT) and 4 frequencies,
    scaled to one expected substitution per unit branch length."""
    R = jnp.zeros((4, 4)).at[jnp.triu_indices(4, 1)].set(exch)
    Q = (R + R.T) * pi[None, :]
    Q = Q - jnp.diag(Q.sum(1))
    return Q / -jnp.sum(pi * jnp.diag(Q))


def pruning_loglik(Q, pi, order, child, brlen, tip_clv, rates, weights):
    """Felsenstein pruning under a discrete-rate mixture. order: internal node ids in
    postorder, root last. child: {node: (left, right)}. tip_clv: (n_tips, n_sites, 4).
    Production code rescales each clv and accumulates exponents to avoid underflow."""
    def one_rate(r):
        clv = list(tip_clv) + [None] * (len(brlen) - tip_clv.shape[0])
        for v in order:
            acc = jnp.ones_like(tip_clv[0])
            for c in child[v]:
                acc = acc * (clv[c] @ expm(Q * (r * brlen[c])).T)
            clv[v] = acc
        return clv[order[-1]] @ pi                       # (n_sites,)
    site_lk = jnp.sum(jnp.stack([one_rate(r) for r in rates]) * weights[:, None], 0)
    return jnp.sum(jnp.log(site_lk))


# branch lengths optimised in log space so they stay positive
Q = gtr_q(exch, pi)
obj = lambda lb: -pruning_loglik(Q, pi, order, child, jnp.exp(lb), tip_clv, rates, weights)
brlen_hat = jnp.exp(minimize(obj, jnp.log(brlen0), method="BFGS").x)
```

Conditional likelihoods underflow on deep trees; RAxML-NG keeps "per-rate scalers in the Γ model of rate heterogeneity to prevent numerical underflow on large trees" (Kozlov et al., *Bioinformatics* 35:4453–4455, 2019). They also dominate memory, at $O(n \cdot m \cdot s \cdot k)$ floats for $k$ rate categories, which is what makes profile mixtures expensive.

Branch lengths are optimised by coordinate-wise Newton or Brent updates, since the likelihood in one branch length is cheap once the conditional likelihoods on both sides exist. Topology search is discrete hill climbing: nearest-neighbour interchange (NNI) rearranges the four subtrees around an internal branch; subtree pruning and regrafting (SPR) detaches a clade and reattaches it elsewhere within a radius bound. RAxML-NG uses a greedy SPR search; IQ-TREE 3 (Wong et al., *Mol. Biol. Evol.* 2026, doi:10.1093/molbev/msag117) combines hill-climbing NNI with stochastic perturbation of a maintained candidate population, trading per-search speed for a lower chance of a local optimum. RAxML-NG "found the best-scoring tree for the highest number of datasets (19/21)" while "IQTree results show much lower variance", and its authors concede that "comparison to IQTree yielded mixed results."

A maximum-likelihood run returns one topology and a set of support values, not a distribution over topologies, and those support values are not posterior probabilities. Where the data support several topologies — short internal branches, discordant loci, recombination — the point estimate reports one, and the weight carried by the alternatives must be asked separately: by Bayesian inference, by topology tests (SH, AU, expected likelihood weights), or by concordance factors.

```bash
# IQ-TREE 3: model selection, tree search, ultrafast bootstrap and SH-aLRT in one run
iqtree3 -s aln.fa -m MFP -B 1000 -alrt 1000 -T AUTO --prefix run1

# RAxML-NG: 10 parsimony and 10 random starts, then standard bootstrap support
raxml-ng --msa aln.fa --model GTR+G4 --tree pars{10},rand{10} --threads auto --prefix r2
raxml-ng --all --msa aln.fa --model GTR+G4 --bs-trees 200 --threads auto --prefix r2bs
```

## Substitution models

The general time-reversible (GTR) model for nucleotides sets $Q_{ij} = \pi_j r_{ij}$ for $i \neq j$ with $r_{ij} = r_{ji}$, giving five free exchangeabilities after rate scaling and three free frequencies. Every standard DNA model is a constraint on it: JC69 equalises all rates and frequencies, K80 allows one transition/transversion ratio, F81 frees only the frequencies, HKY85 does both, TN93 splits the two transition rates, SYM frees rates but not frequencies. That nesting is what makes likelihood ratio tests between them valid. IQ-TREE 2 implements more than 200 time-reversible models (Minh et al., *Mol. Biol. Evol.* 37:1530–1534, 2020).

Amino-acid analysis almost never estimates a $20 \times 20$ exchangeability matrix per dataset; it uses an empirical matrix (LG, WAG, JTT) estimated once from a database. QMaker re-estimates these and adds clade-specific matrices — Q.pfam from 6,654 Pfam alignments, plus Q.bird, Q.insect, Q.mammal, Q.plant and Q.yeast, each from 1,000 loci of a published phylogenomic dataset (Minh et al., *Syst. Biol.* 70:1046–1060, 2021). "Q.plant was the best model for 92.2% of plant test MSAs", and the five are "remarkably distinct from one another". Codon models, treating the 61 sense codons as states with separate synonymous and nonsynonymous rates, are a third class; Ch. 96.

### Rate heterogeneity across sites

Sites do not evolve at the same rate. The discrete gamma model (+G) draws site rates from a gamma with mean fixed to 1 and shape $\alpha$, then discretises it into $k$ categories of *equal prior probability* $1/k$, each represented by its mean or median (Yang, *J. Mol. Evol.* 39:306–314, 1994); the site likelihood becomes $\frac{1}{k}\sum_k L(\text{site} \mid r_k)$ at $k$-fold cost. The equal-probability constraint, not the discretisation, is what biases branch lengths: fitting the discrete model to data generated under a continuous gamma overestimates them, the effect "increases with the number of sequences in the alignment", a six-category model "results in considerably more branch length expansion than a 4-category one", and a two-category analytic case overestimates "by about 20%" (Ferretti et al., *Syst. Biol.* doi:10.1093/sysbio/syag037).

The FreeRate model (+R$k$) drops the parametric family and estimates $k$ rates and $k$ weights directly, constrained only so that weights sum to one and mean rate is one, for $2k-2$ free parameters (Yang, *Genetics* 1995; Soubrier et al., *Mol. Biol. Evol.* 2012, doi:10.1093/molbev/mss140). Free weights mean it does not inherit the gamma bias. Across 130 TreeBASE datasets, allowing this family improved fit in 122 cases, 111 of them significantly, and "in 118 of the cases, the tree topology changed" (Kalyaanamoorthy et al., *Nat. Methods* 14:587–589, 2017). Rate-model choice is not a refinement of branch lengths; it changes the answer.

The invariant-sites term (+I) adds a point mass of zero-rate sites. With +G it is weakly identifiable: a small $\alpha$ already produces a near-zero rate category, so the two parameters trade off and neither is reliably estimated from +I+G alone.

### Mixtures over amino-acid composition

Rate heterogeneity does not capture the fact that each protein site accepts a *different subset* of amino acids. CAT modelled this with a Dirichlet process mixture over site-specific equilibrium frequency profiles (Lartillot and Philippe, *Mol. Biol. Evol.* 21:1095–1109, 2004); the C10–C60 profile mixtures are fixed empirical approximations to the CAT posterior, 10 to 60 frequency classes with estimated weights, usable in ML (Le, Gascuel and Lartillot, *Bioinformatics* 24:2317–2323, 2008). Memory and time scale with the class count. PMSF collapses the mixture to one estimated frequency vector per site — a posterior-weighted average of the component profiles on a guide tree — then fixes those vectors during tree search, which on one 68-taxon dataset was "8.3 and 23.1 times faster than LG+C20+F+ and LG+C60+F+, respectively", and in simulation "PMSF1 shows no LBA bias" (Wang, Minh, Susko and Roger, *Syst. Biol.* 67:216–235, 2018). Profile mixtures and PMSF are the standard remedy for long-branch attraction in deep phylogenomics, because site-wise composition heterogeneity is a principal source of the convergent substitutions that attract long branches.

GTRpmix fixes an inconsistency in pairing C60 with LG: LG was estimated under a single-profile assumption, so its exchangeabilities absorbed site-specific signal that the profile mixture now also models. GTRpmix estimates one exchangeability matrix (189 free parameters) jointly with the mixture, and supplies two precomputed matrices: ELM from a 240-protein pan-eukaryotic supermatrix (76,840 sites, 78 taxa) and EAL from a 54-protein eukaryote–Archaea supermatrix (Baños et al., *Mol. Biol. Evol.* 2024, doi:10.1093/molbev/msae174). The effect is topological: for Platyhelminths, ELM+C60+G4 "significantly prefers the true tree over the artefactual tree" where LG+C60+G4 does not, and in simulation the proportion of correct trees was 0.83 under GTR+C10+F+G4 against 0.58 under LG+C10+F+G4.

### Nonreversible models and the root

Time-reversible models are unrooted, so rooting conventionally needs an outgroup — importing the outgroup's own long-branch problem. Nonreversible models break the $\pi_i Q_{ij} = \pi_j Q_{ji}$ constraint, making the likelihood depend on root position, so the root becomes an estimated parameter. IQ-TREE supports Lie Markov models, nonreversible DNA and amino-acid models, and NQMaker-derived matrices (NQ.pfam, NQ.bird and others). Rootstrap support is the proportion of bootstrap replicates placing the root on a given branch. On five well-defined mammal clades, nonreversible amino-acid models "inferred the correct root with very high rootstrap support for all five" and nucleotide models got four of five right with lower support, but the authors state the approach "is no silver bullet" — bat and cetartiodactyl roots stayed unresolved, and the amino-acid analysis took 929 single-core hours (Naser-Khdour, Minh and Lanfear, *Syst. Biol.* 71:959–972, doi:10.1093/sysbio/syab067).

## Partitions and mixtures

A *partitioned* model gives each predefined block of sites its own model and parameters, with branch lengths linked, proportional or unlinked across blocks. A *mixture* model gives each site a probability of belonging to each of $k$ classes and sums over them, with no block assignment. Partitioning by gene or codon position is an assumption imposed on the data: it asserts that sites within a block share a process and that block boundaries coincide with process boundaries, neither of which the data guarantee.

Partition merging reduces over-parameterisation by hierarchically combining blocks with similar models. PartitionFinder 2 implements greedy and fast relaxed clustering (`rclusterf`), and its authors "urge caution with relying on purely data-driven approaches to partitioning such as k-means" (Lanfear et al., *Mol. Biol. Evol.* 34:772–773, doi:10.1093/molbev/msw260). IQ-TREE's `-m MFP+MERGE` runs the equivalent search inside the tree-search program.

MixtureFinder removes block assignment entirely for DNA: from the best one-class model chosen by ModelFinder it adds classes one at a time, re-optimising weights, choosing each new class's model by BIC and stopping when a further class no longer improves BIC (Ren et al., *Mol. Biol. Evol.* 42:msae264). On empirical data "the vast majority were best fit by a two-class mixture model in preference to a one-class model" (96.3% by BIC). The paper is explicit about the comparison it cannot make: "we know of no objective method to compare the fit of mixture models to partitioned models to a given alignment." The formulations are not nested, so choosing between them stays a judgement.

Both mix over *processes* on one tree. GHOST mixes over branch lengths, each class carrying its own on a shared topology, modelling heterotachy (Crotty et al., *Syst. Biol.* 2019, doi:10.1093/sysbio/syz051). MAST mixes across *topologies*: given $m$ candidate trees it estimates each tree's weight and branch lengths, with model parameters linked or unlinked across trees (Wong et al., *Syst. Biol.* 2024, doi:10.1093/sysbio/syae008). On Great Apes "it can recover the signal of ILS", and on a platyrrhine dataset it favoured the asymmetrical tree supported by gene-tree analyses where concatenated ML returned a symmetrical one. Its binding constraint: "the user must input a set of pre-specified tree topologies". MAST tests a hypothesis about topological heterogeneity; it does not discover one.

```bash
# partitioned model with merging, UFBoot2 + SH-aLRT
iqtree3 -s aln.fa -p partitions.nex -m MFP+MERGE -B 1000 -alrt 1000 --prefix part

iqtree3 -s aln.fa -m MIX+MF --prefix mix            # DNA mixture, classes chosen by BIC
iqtree3 -s prot.fa -m ELM+C60+G4 -B 1000 -pre pmix  # profile mixture, linked GTR
iqtree3 -s aln.fa -m GTR+FO*H4 --prefix ghost       # GHOST, 4 branch-length classes
```

## Model selection and model adequacy

Selection ranks a candidate set by a penalised likelihood: $\text{AIC} = -2\ln \hat{L} + 2p$, AICc with a small-sample correction, $\text{BIC} = -2\ln \hat{L} + p \ln m$. BIC penalises parameters more heavily as alignment length grows and is ModelFinder's default; under AIC or AICc "a 2-3% bias towards more parameter-rich RHAS models was found". The $m$ in the BIC penalty counts alignment columns, overstating independent observations wherever sites are correlated by linkage, secondary structure or shared ancestry, so BIC's nominal calibration is not its actual one.

Selection is relative: it names the best model in the candidate set and says nothing about whether that model can generate data resembling the observed alignment. Adequacy is the absolute question, answered by predictive simulation — simulate replicates from the fitted model on the fitted tree, compute a test statistic on each, locate the observed statistic in that distribution. RevBayes implements the fully Bayesian version, drawing parameters from the posterior; on 23 primate cytochrome *b* sequences the multinomial likelihood "does not detect model inadequacy" for the most complex model, while variance of GC content and of tree length flagged poor fit even under GTR+Γ+I (Höhna et al., *Mol. Biol. Evol.* 35:1028–1034, 2018). Parametric simulation from the ML fit is the cheaper analogue. The statistic decides what is detectable: across turtle, bird and mammal loci, "Xm2 and biochemical diversity statistics might provide the most informative tests out of those that we have explored", while conventional thresholds "can fail to reject the model when the phylogenetic inferences are inaccurate and imprecise" (Duchêne, Duchêne and Ho, *Genome Biol. Evol.* 10:1375–1388, 2018).

With a plain $\chi^2$ composition test at a standard cut-off, "the substitution model was rejected for 92% of the 3113 loci" of an avian dataset, whereas under the calibrated SDPD metric "1% of the loci fell beyond the SDPDmoderate threshold" (Duchêne, Duchêne and Ho, *Mol. Biol. Evol.* 34:1529–1534, 2017). A 92% rejection rate is not evidence that 92% of loci are unusable but that the test is miscalibrated for the question.

```bash
# parametric predictive check: 200 replicates under the fitted model and tree
iqtree3 --alisim ppc -t run1.treefile --length 5000 --num-alignments 200 -af fasta \
        -m "GTR{1.2,3.4,0.9,0.8,3.1}+F{0.3,0.2,0.2,0.3}+R4"
```

```python
import numpy as np, dendropy
from collections import Counter


def multinomial_loglik(path: str) -> float:
    """Unconstrained site-pattern log-likelihood: the bound no model can exceed."""
    m = dendropy.DnaCharacterMatrix.get(path=path, schema="fasta")
    counts = Counter(zip(*[m[t].symbols_as_string() for t in m.taxon_namespace]))
    return float(sum(c * np.log(c / sum(counts.values())) for c in counts.values()))


obs = multinomial_loglik("aln.fa")
sim = [multinomial_loglik(f"ppc_{i}.fa") for i in range(1, 201)]
print("tail probability:", float(np.mean(np.array(sim) <= obs)))
```

## Bayesian inference

Bayesian phylogenetics targets $p(\tau, \mathbf{t}, \theta \mid D) \propto p(D \mid \tau, \mathbf{t}, \theta) \, p(\tau) p(\mathbf{t}) p(\theta)$ and reports marginal posterior probabilities of clades. MrBayes 3.2 samples it with Metropolis-coupled MCMC, heated chains traversing likelihood valleys and periodically proposing swaps with the cold chain (Ronquist et al., *Syst. Biol.* 61:539–542, 2012). BEAST X, the current engine of the BEAST 1 lineage, adds Hamiltonian Monte Carlo kernels that "leverage gradients to produce distant proposals with relatively high acceptance rates", GPU likelihood evaluation through BEAGLE, and preorder traversals that "give rise to linear-in-$N$ evaluations of high-dimensional gradients" (Baele et al., *Nat. Methods* 2025, doi:10.1038/s41592-025-02751-x). Clock models and their epidemiological application are Ch. 104.

Priors are not neutral: a uniform prior on topologies is not uniform on clades, and an exponential branch-length prior with a poorly chosen mean inflates or deflates total tree length and shifts clade probabilities with it. Bayes factors need marginal likelihoods, which MrBayes estimates by stepping-stone sampling over "a series of so-called power posterior distributions"; harmonic-mean estimators are unstable.

Convergence has to be demonstrated. MrBayes reports the average standard deviation of split frequencies across runs, which "should approach 0.0 as runs converge to the same distribution"; the potential scale reduction factor, which "compares the variance within and between runs and should approach 1.0"; and effective sample size per parameter. None certifies convergence; each detects particular failures of it. Chains stuck in separate topological modes with similar split frequencies pass ASDSF, and the continuous-parameter diagnostics say nothing about topological mixing.

```text
begin mrbayes;
    lset nst=6 rates=invgamma ngammacat=4;
    prset statefreqpr=dirichlet(1,1,1,1) brlenspr=unconstrained:exp(10.0);
    mcmc ngen=10000000 samplefreq=1000 nchains=4 nruns=2
         temp=0.1 printfreq=10000 diagnfreq=10000 stoprule=yes stopval=0.01
         file=run;
    sumt relburnin=yes burninfrac=0.25;
    sump relburnin=yes burninfrac=0.25;
end;
```

```bash
mb analysis.nex | tee mb.log                        # MrBayes 3.2
beast -beagle_gpu -seed 42 -overwrite analysis.xml  # BEAST X
```

Variational inference is the alternative to MCMC over tree space: VBPI represents topologies with subsplit Bayesian networks, giving "competitive performance to MCMC" while "requiring much fewer (though more costly) iterations" (Zhang and Matsen, *J. Mach. Learn. Res.* 25(145):1–56, 2024) — but only over a subsplit support enumerated in advance from a cheap MCMC or bootstrap run.

## Branch support

The nonparametric bootstrap resamples alignment columns with replacement, re-infers a tree per replicate and reports each clade's frequency (Felsenstein, *Evolution* 39:783–791, 1985); it is expensive because it repeats the full search. RELL avoids the search by resampling site log-likelihoods of a fixed candidate set and re-ranking — cheap, but conditional on that set.

UFBoot builds on RELL, and UFBoot2 corrects two of its biases (Hoang et al., *Mol. Biol. Evol.* 35:518–522, 2018). The first is a polytomy artefact: rather than keeping the single best-RELL tree per replicate, UFBoot2 draws randomly among trees within $\epsilon_{\text{boot}}$ (default 0.5) of the best. The second is model violation, handled by an optional step in which "the best RELL-trees are further optimized using a hill-climbing nearest-neighbor interchange (NNI) search". Under correct models UFBoot2 "obtained almost unbiased branch supports"; under severe violation it overestimated support while UFBoot2+NNI "only slightly underestimated" it. Under no or mild violation "one can trust branches with UFBoot2 support ≥95%" — a different threshold from the conventional 70% for the standard bootstrap, and reading one as the other is a common error.

The approximate likelihood ratio test compares the best NNI configuration at a branch with its two alternatives, in a $\chi^2$ or Shimodaira–Hasegawa-corrected form (SH-aLRT); aBayes gives a local Bayesian statistic. All are local: they ask whether a branch beats its two immediate alternatives, not whether it survives rearrangement elsewhere. At pandemic scale even UFBoot is infeasible. SPRTA scores each branch by the likelihood of its current placement over the summed likelihood of SPR-reachable alternatives, cutting "runtime and memory demands by at least two orders of magnitude" relative to bootstrap methods; on 2,072,111 SARS-CoV-2 genomes, "126,308 out of all 1,827,786 inferred mutations have SPRTA support below 50%" (De Maio et al., *Nature* 2025, doi:10.1038/s41586-025-09567-x). Pandemic-scale placement is Ch. 94.

Bayesian posterior clade probabilities are on a different scale from bootstrap proportions and are more liberal: "BMCMC-PP assigned high (>95%) support to more incorrect internodes than either bootstrapping method", concentrated on very short internodes (Alfaro, Zoller and Lutzoni, *Mol. Biol. Evol.* 20:255–266, 2003). The same paper finds posteriors a less biased predictor of accuracy than bootstrap above 50% support, so both hold: posteriors are better calibrated in the middle of the range and overconfident at the top.

Every measure above answers one question — how consistently does a resampling or perturbation of *these data* recover this branch *under this model* — and none answers whether the branch is correct. Under a misspecified model all converge toward their maxima as data accumulate, which is why 100% bootstrap and 1.00 posterior probability on a wrong clade is a routine, reproducible outcome rather than an anomaly.

## Concordance factors

Concordance factors answer the question support values cannot. For a branch in a reference tree, the gene concordance factor is the proportion of *decisive* gene trees containing it — decisive meaning the gene tree has at least one taxon from each of the four subsets around the branch, non-decisive trees leaving the denominator as well as the numerator. The site concordance factor samples quartets spanning the branch and reports, per quartet, the proportion of decisive sites whose pattern groups the taxa as the reference branch does (Minh, Hahn and Lanfear, *Mol. Biol. Evol.* 37:2727–2733, 2020). Alongside gCF come gDF1, gDF2 and gDFP, the proportions supporting each alternative resolution and leaving the clade paraphyletic; the four sum to one, so discordance is decomposed.

The original sCF counts concordance by parsimony on observed tip states, so "homoplasy along any two branches will reduce the sCF, even when there is no discordance", and adding distant taxa lowers it further. The likelihood-based replacement computes posterior ancestral-state distributions at internal nodes and samples quartets from the nodes adjacent to the branch, which "substantially reduces—but does not abolish—the effects of homoplasy and taxon sampling" (Mo, Lanfear, Hahn and Minh, *Bioinformatics* 39:btac741). It is invoked with `--scfl` and is preferable to `--scf`.

```bash
# gene trees, one per locus
iqtree3 -S loci_dir --prefix loci -T AUTO

# concatenated reference tree with UFBoot2
iqtree3 -p loci_dir -m MFP+MERGE -B 1000 --prefix concat -T AUTO

iqtree3 -t concat.treefile --gcf loci.treefile --prefix gcf          # gCF
iqtree3 -te concat.treefile -s concat.fa --scfl 100 --prefix scfl    # sCF, 100 quartets
```

The `.cf.stat` table carries gCF, gDF1, gDF2, gDFP, gN, sCF and sN per branch; the useful plot is gCF against bootstrap support. On a 43-species, 3,220-locus lizard dataset, "the smallest gCF and sCF values are 4.5% and 33.2%, respectively" while all but one bootstrap value was 100%.

Concordance factors "are (estimates of) biological parameters" and are "not measures of statistical support for a clade"; support measures "will always increase toward their maximum possible value as we add more data", whereas "estimates of CFs will become more precise but will not approach any limiting value" (Lanfear and Hahn, *Mol. Biol. Evol.* 41:msae214, 2024). The analogy is exact: a concordance factor is like a standard deviation, a support value like a standard error. A branch with 100% bootstrap and 30% gCF is well estimated and genuinely contested by the loci. Interpreting that contest — incomplete lineage sorting, introgression, gene-tree error, model misspecification — is Ch. 94. The same paper notes that "multiple substitutions at a single site and variation in nucleotide substitution rates across a tree can cause sCFs to overestimate the amount of discordance", so a low sCF alone is not evidence of biological discordance.

## Where inference fails

**Saturation.** Multiple substitutions at a site erase earlier ones, and past a certain divergence a pairwise comparison carries no more information than two random sequences of the same composition. An entropy-based test flagged saturation as "highly prevalent in more than a quarter of the data sets examined (10 of 36)", flagged loci yielding "mean aLRT branch supports that were 4.8% lower on average" — though the same authors report that "the portion of saturated loci was not associated with the loss in branch support" and that exclusion gave "only limited improvement" on UCE data (Duchêne et al., *Syst. Biol.* doi:10.1093/sysbio/syab075).

**Compositional heterogeneity.** Standard models assume one stationary composition across the tree. When lineages differ — GC-rich bacteria, thermophiles, AT-biased mitochondria — unrelated taxa sharing a composition are drawn together into a well-supported artefact. Nonstationary models address this directly; recoding amino acids into compositionally neutral groups (Dayhoff-6, SR-4) does so by discarding information.

**Heterotachy.** Site rates are assumed constant along the tree. When a site's rate changes between lineages, one set of branch lengths cannot fit both and the misfit is absorbed into topology; GHOST and MAST are the model-based responses.

**Alignment error.** Topology inference conditions on an alignment that was itself inferred, and alignment error correlates with the divergence that makes topology hard. Filtering does not fix it: "the trees obtained from filtered MSAs are on average worse than those obtained from unfiltered MSAs", and "the false positive rate also increased in many combinations" — filtering produced more confidently supported wrong branches (Tan et al., *Syst. Biol.* 64:778–791, 2015). Their guidance: "filtering up to 20% of alignment positions is relatively safe", and "we do not generally recommend the use of current alignment filtering methods for phylogenetic inference."

**Model misspecification with high confidence.** Every support measure and concordance factor is computed under an assumed model, and when that model is wrong in a way correlated with the data's structure, support concentrates on the wrong answer while concordance factors mismeasure the discordance. Nothing internal to the analysis distinguishes this case from a correct one; recoding, adequacy tests, profile mixtures and agreement between independent data types are the external checks, each partial.

Benchmarks inherit the problems of Ch. 14 in a specific form: simulated alignments come from the same model families the methods assume, so simulated accuracy measures recovery under correct specification, while empirical benchmarks substitute a consensus tree for truth and cannot evaluate a method whose disagreement with it might be correct.
