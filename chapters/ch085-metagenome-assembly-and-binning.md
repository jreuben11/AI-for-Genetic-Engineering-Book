# Chapter 85 - Metagenome Assembly and Binning

- [Assembly of complex communities](#assembly-of-complex-communities)
- [Binning: two signals and an unsupervised clustering problem](#binning-two-signals-and-an-unsupervised-clustering-problem)
  - [Composition](#composition)
  - [Co-abundance](#co-abundance)
  - [Assembly-graph adjacency](#assembly-graph-adjacency)
- [From distance-based clustering to learned embeddings](#from-distance-based-clustering-to-learned-embeddings)
  - [TaxVAMB: taxonomy as a second modality](#taxvamb-taxonomy-as-a-second-modality)
  - [DNA language model features](#dna-language-model-features)
- [What rigorous benchmarking reports](#what-rigorous-benchmarking-reports)
  - [How benchmarks mislead](#how-benchmarks-mislead)
- [Pipeline](#pipeline)

Assembling a single genome is an attempt to reconstruct one sequence from reads drawn at roughly uniform depth. A metagenome offers neither: coverage spans five or more orders of magnitude across organisms in the same sample, and the sample contains sets of genomes at 99%-plus identity whose reads cannot be separated at all. Every assembler and every binner is a particular compromise between those two facts, and the compromise is visible in the output: on real MEGAHIT coassemblies of CAMI2 data, contigs covered 44.99% of the source genomes for the marine dataset, 14.1% for plant-associated and 8.4% for strain-madness, with mean contig lengths of 1,076, 954 and 670 bp (Yazhini et al., *Brief. Bioinform.* 2025, 26:bbaf617). The binning problem begins with fragments of that size.

## Assembly of complex communities

A de Bruijn assembler distinguishes sequencing error from true sequence by coverage: a k-mer seen once among reads of a 50x genome is an error, and a branch carrying 1% of the local coverage is a bubble to collapse. Both judgments are relative to an assumed single coverage level. In a metagenome the abundant organism's error k-mers occur at higher multiplicity than the rare organism's true k-mers, so no global threshold separates them. A metagenomic assembler must therefore make its error and repeat decisions locally.

**metaSPAdes** (Nurk et al., *Genome Res.* 2017) builds the de Bruijn graph and then transforms it, treating strain variation explicitly: bulges and bubbles created by closely related strains are collapsed onto the path of the dominant strain, producing a consensus backbone rather than a set of strain haplotypes. It also exploits the graph's structure to resolve repeats using read pairs with locally estimated coverage. The result is longer contigs for abundant organisms and deliberate loss of the strain signal.

**MEGAHIT** (Li et al., *Bioinformatics* 2015) uses a succinct de Bruijn graph, a compressed representation that fits far larger graphs in memory, and iterates over increasing k. Small k gives connectivity for low-coverage genomes where large-k k-mers are absent; large k resolves repeats where coverage is sufficient. Contigs from each iteration seed the next. Its memory profile is the reason large cohorts are assembled with MEGAHIT and the reason it appears in nearly every benchmark.

Strain variation is the structural limit. Two strains at 99.5% ANI produce a graph in which long identical stretches alternate with paired divergent paths. Collapsing the pairs yields a contiguous consensus of neither strain; keeping them fragments the assembly at every divergence; and no assembler resolves which variant at position *i* co-occurs with which variant at position *j* thousands of bases away from short reads alone. The CAMI2 strain-madness dataset makes this concrete: 395 of its 408 genomes (97%) have a closely related strain in the sample, and it is the dataset on which every method in every benchmark performs worst.

Long reads change the arithmetic rather than the problem. **metaFlye** (Kolmogorov et al., *Nat. Methods* 2020, 17:1103) builds a repeat graph from long reads and is explicitly designed for uneven coverage, and it emits read coverage per graph edge in its GFA output, which later became a binning feature. **hifiasm-meta** (Feng et al., arXiv:2110.08457) and **metaMDBG** (Benoit et al., bioRxiv 10.1101/2023.07.07.548136), the latter working in minimizer space, assemble PacBio HiFi metagenomes and are the assemblers behind most recent long-read MAG catalogues. A read that spans a strain-divergent region carries the phase of its variants directly, so long reads resolve strains that short reads cannot, but only for organisms at sufficient depth, and coverage, not read length, is what rare organisms lack.

## Binning: two signals and an unsupervised clustering problem

Binning groups contigs by genome of origin without reference genomes, because most organisms in most samples have no sequenced relative close enough to recruit against. Two signals carry essentially all of the information.

### Composition

Tetranucleotide frequency is the standard compositional feature. A DNA sequence has 4⁴ = 256 tetramers; a double-stranded molecule sequenced from either strand gives no information distinguishing a tetramer from its reverse complement, so the 256 collapse to 136 strand-symmetric classes (120 reverse-complement pairs plus 16 palindromes). VAMB further projects the 136-vector into a 103-dimensional orthonormal space, because overlapping-word constraints among tetramer counts make 33 of the 136 dimensions linearly dependent on the others, and then z-scales each dimension across contigs (Nissen et al., *Nat. Biotechnol.* 2021, 39:555).

The feature is genome-characteristic because the processes that shape it act genome-wide and roughly uniformly along a chromosome: strand-asymmetric replication and repair, methylation-dependent mutational context, codon and amino-acid usage, and avoidance of restriction and regulatory motifs. All of these are properties of the organism rather than of the locus, so two contigs from one genome have similar tetranucleotide profiles wherever they came from.

It fails for short contigs because the profile is estimated from a finite sample. A 1 kb contig yields 997 overlapping tetramers spread over 136 classes, roughly seven counts per class, so the sampling noise in each class is comparable to its value. Between-genome differences at genus level exceed that noise; between-species and between-strain differences do not. This is the standing empirical finding and the reason binning is a genus-level-plus problem when composition is the only signal available.

```rust
// Strand-symmetric tetranucleotide frequency. Genome-scale inner loop:
// one pass, rolling 2-bit code, table lookup into 136 canonical classes.
const K: usize = 4;
const N_TETRA: usize = 1 << (2 * K); // 256
pub const N_CANONICAL: usize = 136;

#[inline]
fn revcomp4(mut code: usize) -> usize {
    let mut rc = 0usize;
    for _ in 0..K {
        rc = (rc << 2) | (3 - (code & 3));
        code >>= 2;
    }
    rc
}

/// Map each of the 256 tetramers to one of 136 canonical classes.
/// A tetramer and its reverse complement share a class; palindromes are alone.
pub fn canonical_table() -> [usize; N_TETRA] {
    let mut table = [usize::MAX; N_TETRA];
    let mut next = 0usize;
    for code in 0..N_TETRA {
        if table[code] != usize::MAX {
            continue;
        }
        let rc = revcomp4(code);
        table[code] = next;
        table[rc] = next; // no-op when code is its own reverse complement
        next += 1;
    }
    debug_assert_eq!(next, N_CANONICAL);
    table
}

#[inline]
fn base2bit(b: u8) -> Option<usize> {
    match b | 0x20 {
        b'a' => Some(0),
        b'c' => Some(1),
        b'g' => Some(2),
        b't' => Some(3),
        _ => None,
    }
}

/// Counts of the 136 canonical tetramer classes over one contig.
/// Ambiguous bases reset the rolling window rather than being imputed.
pub fn tetranucleotide_counts(seq: &[u8], table: &[usize; N_TETRA]) -> [u32; N_CANONICAL] {
    let mut counts = [0u32; N_CANONICAL];
    let mask = N_TETRA - 1;
    let mut code = 0usize;
    let mut valid = 0usize;
    for &b in seq {
        match base2bit(b) {
            Some(c) => {
                code = ((code << 2) | c) & mask;
                valid += 1;
                if valid >= K {
                    counts[table[code]] += 1;
                }
            }
            None => {
                valid = 0;
                code = 0;
            }
        }
    }
    counts
}

pub fn frequencies(counts: &[u32; N_CANONICAL]) -> [f32; N_CANONICAL] {
    let total: u32 = counts.iter().sum();
    let mut f = [0f32; N_CANONICAL];
    if total > 0 {
        let inv = 1.0 / total as f32;
        for i in 0..N_CANONICAL {
            f[i] = counts[i] as f32 * inv;
        }
    }
    f
}

fn main() {
    let table = canonical_table();
    // Two contigs from one genome versus one from a compositionally distinct genome.
    let a = b"GCGCTGGCGATCGCTGGCGCAATCGCTGGCGCTGATCGGCGCTGGCGATCGCTGCGCA";
    let b = b"CGCTGGCGCAGATCGCTGGCGATCGGCGCTGATCGCTGGCGCAATCGCTGGCGCTGAT";
    let c = b"ATTAAATTTAAATATTTAAATTAAATTTATAAATTTAAATATTAAATTTAAATATTTA";

    let fs: Vec<_> = [a.as_slice(), b.as_slice(), c.as_slice()]
        .iter()
        .map(|s| frequencies(&tetranucleotide_counts(s, &table)))
        .collect();

    let l2 = |x: &[f32; N_CANONICAL], y: &[f32; N_CANONICAL]| -> f32 {
        x.iter().zip(y).map(|(p, q)| (p - q) * (p - q)).sum::<f32>().sqrt()
    };
    println!("d(a,b) = {:.4}   d(a,c) = {:.4}", l2(&fs[0], &fs[1]), l2(&fs[0], &fs[2]));
    // On ~60 bp the distances are dominated by counting noise. The same code on
    // 2 kb contigs separates genera; it does not separate congeneric species.
}
```

### Co-abundance

Contigs from one genome occur at one copy number per cell, so their sequencing depth is proportional to that organism's abundance. Across samples in which the organism's abundance varies, depths of its contigs covary. This is differential coverage binning (Albertsen et al., *Nat. Biotechnol.* 2013, 31:533).

It requires multiple samples for a simple reason. With one sample, a contig's depth is a scalar, and two genomes at similar abundance are indistinguishable, because the signal separates organisms only along one axis, and in a community of hundreds of organisms that axis is crowded. With *S* samples the depth profile is a point in *S* dimensions, and the chance that two genomes trace the same trajectory across all *S* falls rapidly with *S*. Co-abundance is the signal that lifts binning from genus to species and strain, and it is the signal that single-sample studies do not have.

TaxVAMB's sample-count experiment quantifies the dependence directly, using human gut metagenomes subsampled into chunks of 1,000, 100, 10 and 1 samples (Kutuzova et al., bioRxiv 10.1101/2024.10.25.620172). The gain from adding taxonomic labels to VAMB's intrinsic features, a proxy for how much the abundance vector is failing to deliver, was 3% more near-complete MAGs at 1,000 samples, 16% at 100, 23% at 10, and 48% at a single sample, rising to 118% on a single-sample wheat phyllosphere dataset. At ten samples, adding labels brought VAMB's yield up to its hundred-sample level.

### Assembly-graph adjacency

Two contigs that are adjacent in the assembly graph were assembled from overlapping reads, which is direct evidence that they belong to the same genome rather than a statistical proxy for it. Composition and co-abundance both approximate exactly this. The reason the direct signal is not simply used instead is that it is sparse (the graph is disconnected precisely where binning is hard) and that in strain-rich communities adjacency is actively misleading, because near-identical regions of different genomes connect their contigs in the graph.

## From distance-based clustering to learned embeddings

**MetaBAT2** (Kang et al., *PeerJ* 2019, 7:e7359) computes a composite pairwise distance from tetranucleotide frequency, scored against an empirical posterior learned from reference genomes, and from abundance, then clusters the resulting graph with label propagation and iterative refinement. It takes an abundance table directly, has essentially no tunable hyperparameters, and is the baseline that every learned method is measured against.

**VAMB** was the first deep binner. A variational autoencoder takes the concatenation of the 103-dimensional composition vector, *S* per-sample abundances and total abundance, and learns a low-dimensional latent representation; clustering proceeds in latent space with an iterative medoid algorithm that does not require the number of clusters. The reconstruction loss is split, with cross-entropy on the abundance vector treated as a distribution over samples and sum of squares on the composition vector, weighted so that abundance dominates, roughly 90% abundance to 10% composition (as described by Lamurias et al., bioRxiv 10.1101/2022.02.25.481923). Its other contribution is **multi-split**: assemble per sample, bin all samples' contigs together using multi-sample abundances, then split the resulting bins by sample of origin, which recovers strain-resolved bins that joint binning would merge.

```python
# VAMB-style VAE over composition + abundance, in JAX.
# Composition reconstructed with squared error; abundance reconstructed as a
# distribution over samples with cross-entropy, weighted far more heavily.
import jax, jax.numpy as jnp, optax

N_TNF, N_SAMPLES, N_HIDDEN, N_LATENT = 103, 8, 256, 32
W_TNF, W_ABUND, BETA = 0.10, 0.90, 1e-3

def init_params(key):
    def mlp(key, sizes):
        ps = []
        for kk, (i, o) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes, sizes[1:])):
            ps.append({"W": jax.random.normal(kk, (i, o)) * jnp.sqrt(2.0 / i),
                       "b": jnp.zeros(o)})
        return ps
    k1, k2, k3, k4 = jax.random.split(key, 4)
    d_in = N_TNF + N_SAMPLES + 1          # + total abundance
    return {
        "enc": mlp(k1, [d_in, N_HIDDEN, N_HIDDEN]),
        "mu": mlp(k2, [N_HIDDEN, N_LATENT]),
        "logvar": mlp(k3, [N_HIDDEN, N_LATENT]),
        "dec": mlp(k4, [N_LATENT, N_HIDDEN, N_HIDDEN, N_TNF + N_SAMPLES]),
    }

def apply_mlp(ps, x, final_activation=False):
    for i, p in enumerate(ps):
        x = x @ p["W"] + p["b"]
        if final_activation or i < len(ps) - 1:
            x = jax.nn.leaky_relu(x, 0.01)
    return x

def forward(params, x, key):
    h = apply_mlp(params["enc"], x, final_activation=True)
    mu = apply_mlp(params["mu"], h)
    logvar = apply_mlp(params["logvar"], h)
    z = mu + jnp.exp(0.5 * logvar) * jax.random.normal(key, mu.shape)
    out = apply_mlp(params["dec"], z)
    tnf_out, abund_logits = out[:, :N_TNF], out[:, N_TNF:]
    return mu, logvar, tnf_out, jax.nn.log_softmax(abund_logits, axis=-1)

def loss_fn(params, tnf, abund, key):
    total = abund.sum(axis=1, keepdims=True)
    x = jnp.concatenate([tnf, abund, jnp.log1p(total)], axis=1)
    mu, logvar, tnf_out, log_abund = forward(params, x, key)
    sse = jnp.sum((tnf_out - tnf) ** 2, axis=1)
    # abund rows sum to 1: cross-entropy of the reconstructed distribution.
    ce = -jnp.sum(log_abund * abund, axis=1)
    kl = -0.5 * jnp.sum(1.0 + logvar - mu**2 - jnp.exp(logvar), axis=1)
    return jnp.mean(W_TNF * sse + W_ABUND * ce + BETA * kl)

def embed(params, tnf, abund):
    """Latent means are the representation that gets clustered."""
    total = abund.sum(axis=1, keepdims=True)
    x = jnp.concatenate([tnf, abund, jnp.log1p(total)], axis=1)
    h = apply_mlp(params["enc"], x, final_activation=True)
    return apply_mlp(params["mu"], h)

# Synthetic: 6 genomes, each with its own composition centroid and abundance
# trajectory across 8 samples; 200 contigs each.
key = jax.random.PRNGKey(0)
k_c, k_a, k_t, k_d, k_init = jax.random.split(key, 5)
n_genomes, per_genome = 6, 200
n_contigs = n_genomes * per_genome
centroids = jax.random.normal(k_c, (n_genomes, N_TNF)) * 0.4
traj = jax.nn.softmax(jax.random.normal(k_a, (n_genomes, N_SAMPLES)) * 1.5, axis=-1)
labels = jnp.repeat(jnp.arange(n_genomes), per_genome)
tnf = centroids[labels] + jax.random.normal(k_t, (n_contigs, N_TNF)) * 0.25
tnf = (tnf - tnf.mean(0)) / tnf.std(0)   # VAMB z-scales each tetramer across contigs
abund = traj[labels] * jnp.exp(jax.random.normal(k_d, (n_contigs, N_SAMPLES)) * 0.2)
abund = abund / abund.sum(axis=1, keepdims=True)

@jax.jit
def train_step(params, state, tnf, abund, key):
    loss, grads = jax.value_and_grad(loss_fn)(params, tnf, abund, key)
    updates, state = opt.update(grads, state, params)
    return optax.apply_updates(params, updates), state, loss

params = init_params(k_init)
opt = optax.adam(1e-3)
state = opt.init(params)
for epoch in range(300):
    key, sub = jax.random.split(key)
    params, state, loss = train_step(params, state, tnf, abund, sub)
    if epoch % 100 == 0:
        print(f"epoch {epoch}: loss {loss:.4f}")

z = embed(params, tnf, abund)
# Separation in latent space: within-genome vs between-genome centroid distance.
cent = jnp.stack([z[labels == g].mean(0) for g in range(n_genomes)])
within = jnp.mean(jnp.linalg.norm(z - cent[labels], axis=1))
between = jnp.mean(jnp.linalg.norm(cent[:, None] - cent[None, :], axis=-1))
print(f"within {within:.3f}  between {between:.3f}  ratio {between / within:.2f}")
```

**AVAMB** (bioRxiv 10.1101/2023.02.27.527078) ensembles adversarial and variational autoencoders over the same features.

**SemiBin** and **SemiBin2** (Pan et al., *Bioinformatics* 2023; bioRxiv 10.1101/2023.01.09.523201) introduced contrastive learning to the problem. SemiBin 1 derived must-link and cannot-link constraints from reference annotation of contigs, which is expensive and imports the reference database's bias. SemiBin 2 generates them without references: splitting a contig into fragments and recomputing each fragment's composition and abundance yields a pair that must link, while fragments of different contigs are treated as cannot-link, and the network is trained to place must-link pairs together and cannot-link pairs apart. The change gained 8.3-21.5% more high-quality bins than SemiBin 1 on short-read data at about 25% of its runtime and 11% of its peak memory, and 13.1-26.3% more high-quality genomes than the second-best binner on long reads, where it also adds an ensemble DBSCAN clustering step.

**CLMB** (Zhang et al., arXiv:2111.09656) applies contrastive learning to noise robustness rather than to constraint satisfaction. Rather than denoising, it adds explicitly modelled noise to the feature vectors and forces the encoder to produce matching representations for both versions: Gaussian noise scaled to 0.15 of the feature mean (general sequencing noise), random masking of each dimension with probability 0.01 (undetected read mapping), and random shift of a tenth of one dimension's value into another at 1% of dimension pairs (base-level sequencing error distorting tetramer counts). The contrastive term joins VAMB's reconstruction and KL terms. On the five CAMI2 human microbiome datasets it recovered 4-21 more near-complete strains than the second-best binner on three of five and matched VAMB on the other two, up to 17% more; critically, the gain over VAMB was positively correlated (Pearson 0.85) with dataset difficulty defined as the reciprocal of the community's Shannon entropy, which is the behaviour the noise argument predicts. An ablation over k = 2 to 5 found k = 4 best or second best on every dataset, an independent confirmation of the tetranucleotide convention.

**COMEBin** extends contrastive learning with a larger set of augmented pairs, processes coverage and composition through separate networks rather than one concatenated vector, and clusters with the Leiden algorithm while optimising cluster boundaries against single-copy marker gene completeness and purity.

**GenomeFace** removes per-dataset training entirely: both of its embedding networks are pretrained and applied by inference. The composition network takes 1-5-mer frequencies plus 6-10-mer frequencies over a degenerate purine/pyrimidine alphabet with reverse complements merged, in 2,000 bp windows, and was trained on 43,096 GTDB genomes (filtered to under 5% contamination and at least 80% completeness, at most 25 genomes per genus) to predict taxonomic label through a 512-dimensional L2-normalised embedding, using softmax cross-entropy on normalised embeddings and weights with CurricularFace modifications, an angular-margin objective that makes intra-genome angular distance small and inter-genome distance large. The co-abundance network is permutation-invariant over samples by construction, using Set Transformer attention blocks over 16-dimensional per-sample features, so sample ordering cannot change the output. Clustering is a geodesic minimum spanning tree built with a GPU HDBSCAN kernel, from which a single-linkage dendrogram supplies 2N−1 candidate clusters; 40 universal single-copy genes are propagated up the dendrogram, each candidate is scored by an F1-based reward raised to the fourth power with a default 85% minimum purity, and dynamic programming selects the best non-overlapping set. On real soil and sediment metagenomes it reported 446 near-complete and 1,923 medium-quality genomes for Twitchell Island against VAMB's 254/1,240 and MetaBAT 2's 197/1,208, 322/1,574 for Harvard Forest against 218/1,204 and 137/985, and 189/674 for Puerto Rico against 68/365 and 61/273 (bioRxiv 10.1101/2024.02.07.579326). Its most important result is the one that is hardest to see: under family-level holdout on four CAMI2 datasets its performance was nearly identical to the unrestricted case, which is the evaluation design that matters (Ch. 14) and which almost no other binner reports.

**GraphMB** (Lamurias et al., bioRxiv 10.1101/2022.02.25.481923) uses the assembly graph during learning rather than after it. VAMB embeddings are node features; a GraphSAGE network aggregates each contig's embedding with those of its graph neighbours. The adaptation that matters is the sampling: metaFlye's GFA output carries read coverage per edge, and GraphMB samples a neighbour as a positive example with probability proportional to its edge coverage and as a negative with the inverse, then weights the positive term of the loss by normalised read coverage, so weakly supported links contribute little. Concatenated contig and graph embeddings are clustered with VAMB's iterative medoid algorithm. On long-read wastewater and soil assemblies it obtained on average 17.5% more high-quality bins than the best existing binners, and 13.7% more when results were aggregated across binners; per dataset it recovered 25 to 52 high-quality bins against VAMB's 12 to 28 and MetaBAT 2's 23 to 44, with 35 bins across all datasets that no other binner recovered. Its two failure modes are informative: on the soil sample, whose assembly graph has far more edges than the wastewater graphs, its advantage shrank, and on the one dataset where VAMB's contig embeddings were weak, GraphMB was 26.1% below MetaBAT 2: a GNN over a graph cannot repair bad node features. Earlier graph methods (GraphBin, MetaCoAG) used adjacency only to refine bins produced by other tools, which cannot recover a contig that the initial clustering never grouped.

### TaxVAMB: taxonomy as a second modality

Taxonomic annotations from alignment-based classifiers (Ch. 84) were long treated as unusable for binning, because they are incomplete (many contigs get no label) and noisy. TaxVAMB makes them a *modality* instead of a feature, which is what makes partial labelling tractable.

It implements VAEVAE, a bi-modal VAE with three encoders and two decoders. Modality one is the concatenation of composition and abundance; modality two is a binary vector over all nodes of the taxonomy at every rank, derived from any classifier's output and first refined by Taxometer (Ch. 84). The three encoders approximate q(z|x₁,x₂), q₁(z|x₁) and q₂(z|x₂); the loss adds KL terms pulling each unimodal posterior toward the joint one, plus unpaired terms for contigs seen in one modality only, so a contig with no taxonomic label still trains the model through the x₁ path. Labels are trained with the same flat-softmax hierarchical loss as Taxometer, where an internal node's likelihood is the recursive sum of its children's and the negative log-likelihood is accumulated over the true node and all its ancestors, which is what lets a contig annotated only to order contribute. The latent space is clustered with VAMB's algorithm, optionally followed by single-copy-gene reclustering.

The reported gains are large where the theory says they should be and absent where it says they should be absent. On CAMI2 human microbiome datasets it returned on average 40% more near-complete assemblies than the next best binner; on real long-read data 13% more near-complete bins and 14% more species; in single-sample mode 83% more high-quality bins than VAMB; and for genomes that were only partially present in the assembly, 255% more high-quality bins than the next best binner. Which classifier supplied the labels mattered: Metabuli gave the best bins on three of five CAMI2 datasets (5-20% more genomes), and TaxVAMB using Metabuli's labels outperformed Metabuli's own subspecies-level assignment by 16% in near-complete genomes and 13% in near-complete assemblies. On an anaerobic digester sludge dataset, a poorly characterised environment where classifiers return sparse and unreliable labels, TaxVAMB recovered 248 near-complete genomes against VAMB's 252 and AVAMB's 248, confirming that uninformative taxonomy neither helps nor harms. The bi-modal architecture beat a stacked autoencoder on the same inputs by an average of 16% with Metabuli labels across the CAMI2 datasets and by 13-18% on long reads, while being within 2.3% absolute on short-read datasets with the other classifiers' labels.

Two secondary results matter in practice. Majority voting over TaxVAMB's predicted contig labels annotated 95-98% of high-quality bins correctly to species level, against GTDB-tk's 98-99%, at no additional runtime and without restriction to prokaryotes. And on a 211-sample wheat phyllosphere dataset it recovered 614 high-quality and 647 medium-quality bacterial MAGs across five phyla plus two bins larger than 27 Mb that resolved as the fungal wheat pathogens *Zymoseptoria tritici* and *Pyrenophora tritici-repentis*, at BUSCO completeness 75% and 87%: eukaryotic genomes that single-copy-gene-driven binners cannot target because their marker sets are prokaryotic.

The bias this introduces is stated plainly by its authors: predicting labels for unlabelled contigs from labelled ones favours well-studied taxa, because those are the taxa a classifier labels in the first place. The mitigations are a confidence threshold that leaves ambiguous contigs unannotated below the uncertain rank, and the fact that the unsupervised path still bins contigs with no database match by composition and abundance alone.

### DNA language model features

**DCVBin** (Wang et al., *Brief. Bioinform.* 2026) continues pretraining of a DNA language model on metagenomic sequence, then feeds the resulting semantic embeddings together with 4-mer frequencies into a variational autoencoder, clustering with k-means where the cluster count comes from single-copy gene counts. It targets single-sample binning specifically, which is the regime where co-abundance provides least and composition must carry the work, which is the same regime in which TaxVAMB's taxonomy modality gives its largest gain. **DNABERT-S** (arXiv:2402.08777) trains species-aware embeddings explicitly for this purpose, so that sequences from different species separate in embedding space without clustering supervision.

Whether learned sequence representations beat tetranucleotide frequency for binning is genuinely open. Tetranucleotide frequency is a 136-dimensional sufficient statistic computable in one pass, with no training and no dependence on a pretraining corpus whose composition could bias it toward well-sequenced clades; a 2024 study found k-mer profiles remain competitive with learned genome representations while being far cheaper (arXiv:2411.02125). The case for language-model features rests on short contigs, where tetranucleotide estimates are dominated by counting noise and a model with sequence-order information has something left to use.

## What rigorous benchmarking reports

The most careful recent evaluation benchmarked COMEBin, GenomeFace, VAMB and McDevol on three CAMI2 datasets of differing complexity, separating embedding accuracy from clustering accuracy (Yazhini, Morice, Jochheim, Lieser & Söding, *Brief. Bioinform.* 2025, 26:bbaf617). The datasets differ in genome fraction covered (26-90%), contig contiguity (NGA50 from 87,911 to 682,777 bp) and strain diversity (81-395 strains).

Measured by training a linear classifier on the contig embeddings to predict the source genome under five-fold cross-validation, average embedding accuracy was 85.4% for marine, 44.0% for strain-madness and 57.7% for plant-associated: dataset complexity dominates method choice by a wide margin. Within datasets, GenomeFace led on marine (88.0%, against McDevol 86.3%, COMEBin 84.4%, VAMB 82.9%) and plant-associated (65.1%, against COMEBin 63.3%, VAMB 53.6%, McDevol 48.7%), and McDevol on the high-coverage strain-madness set (52.2%, against GenomeFace 46.1%, COMEBin 41.6%, VAMB 35.9%). Binning accuracy after clustering, by AMBER's definition of the proportion of correctly clustered base pairs, averaged 60.9%, 35.4% and 31.9% on the three datasets; COMEBin was best on marine (69.3%) and plant-associated (40.2%) and GenomeFace on strain-madness (48.2%). Embedding rank and binning rank do not coincide, because the methods that optimise clustering against single-copy marker genes convert a worse embedding into better bins.

The result that constrains expectations is on real MEGAHIT-assembled contigs assessed with CheckM2 (Ch. 86). For the marine dataset the high/medium/low-quality bin counts were GenomeFace 108/168/199, MetaBAT 2 110/167/198 and COMEBin 105/170/197; for strain-madness GenomeFace 13/19/20, MetaBAT 2 14/17/19 and McDevol 12/18/19; for plant-associated COMEBin 23/49/54, MetaBAT 2 22/47/49 and GenomeFace 17/41/55. MetaBAT 2, which is distance-based, carries no neural network and is among the fastest tools tested, is inside the spread of the deep binners on all three datasets. The MetaWRAP ensemble produced the highest totals (110/176/211 for marine, 25/54/60 for plant-associated), differing from the best single deep binner by 12 bins on marine and 5 on plant-associated, with the gain concentrated in medium- and low-quality bins. Five years of architectural work on this problem has produced real but modest average gains in recovered high-quality genomes, with dataset-dependent ranking.

Three findings from the same study change practice more than the choice of binner does.

**Binning strategy outweighs binner.** Of coassembly multi-sample, per-sample-assembly multi-sample, and single-sample binning, coassembly gave about 1.8x more quality bins than per-sample assembly on marine and 1.4x on plant-associated, while per-sample assembly gave about 1.4x more on strain-madness: low-coverage communities benefit from pooled coverage, strain-rich communities are hurt by the assembly fragmentation that pooling causes. Against single-sample binning the multi-sample gap is a different order of magnitude: on marine, COMEBin went from 43 to 141 bins, GenomeFace from 47 to 129, McDevol from 45 to 80, VAMB from 45 to 78 and MetaBAT 2 from 45 to 65. Under single-sample binning every tool produced 45-47 bins on marine and 2 on strain-madness; the binners are indistinguishable when the abundance signal is absent.

**Split before clustering, not after.** For multi-sample binning, splitting the embedding space by sample and clustering each sample separately beat clustering jointly and splitting the bins afterwards, the default in VAMB, COMEBin and McDevol, consistently: +72 high-quality bins for COMEBin on marine, +15 each for McDevol and VAMB, +7/+3/+2 on strain-madness and +19/+9/+1 on plant-associated.

**Reassembly helps exactly the bins that need it.** Extracting a bin's reads and reassembling them alone substantially improved completeness and marginally improved purity for low-coverage bins, and gave no benefit or harm for high-coverage bins, because a bin's own reads produce a much simpler de Bruijn graph than the whole community's and the ambiguities that fragmented low-coverage contigs disappear.

Costs differ by more than accuracy does. MetaBAT 2 took 0.2 and 1.6 minutes on strain-madness and plant-associated, 12x and 1.4x faster than GenomeFace; GenomeFace was fastest on marine at 2.6 minutes against MetaBAT 2's 5.6, with runtime independent of contig and sample count, but required a further 60, 6.6 and 39 CPU-minutes to identify single-copy marker genes. COMEBin was slowest, taking up to two days for multi-sample binning and running out of memory during clustering. Peak memory was 17.6/16/14.6 GB for GenomeFace against 1.8 GB for VAMB on marine and 1.7/2.1 GB for MetaBAT 2 on the other two.

### How benchmarks mislead

Binners become tuned to whatever the benchmark measures, and the measurement has choices in it (BinBencher, bioRxiv 10.1101/2024.05.06.592671). The most consequential is the recall denominator: **assembly** recall measures against the part of each genome that was actually present in the input contigs, while **genome** recall measures against the full source genome including whatever assembly failed to produce. Genome recall reflects MAG quality relative to the organism and is therefore dominated by assembly limitations; assembly recall isolates the binning algorithm's contribution. A method compared on one metric and deployed under the other will disappoint.

A second problem is circular. Several binners optimise their clustering against single-copy marker gene completeness and purity, and CheckM2 evaluates bins using marker genes. The quantity being optimised and the quantity being reported are not independent, which is why the separate evaluation of embedding accuracy by linear probe, before any marker-gene-aware clustering, is the more informative comparison of the representations themselves, and why TaxVAMB's reporting of results with and without single-copy-gene reclustering is the right form.

A third is scope. Binning tools, single-copy marker sets and the training data of CheckM2 and its successors are prokaryotic, so published benchmarks say nothing about eukaryotic MAG recovery even though protists and fungi are substantial components of soil, plant and gut communities. TaxVAMB's fungal MAGs and dedicated eukaryotic binners (REMAG, bioRxiv 10.64898/2026.03.05.709928) exist precisely because the standard evaluation does not cover them.

## Pipeline

```nextflow
#!/usr/bin/env nextflow
// Co-assembly multi-sample binning. Per-sample QC, pooled assembly, per-sample
// mapping back to the co-assembly, then multi-sample binning and QC.
// Reproducibility and container pinning conventions: see (Ch. 18).
nextflow.enable.dsl = 2

params.reads      = 'data/*_R{1,2}.fastq.gz'
params.host_index = null        // bowtie2 index prefix; null skips depletion
params.checkm2_db = null        // path to the CheckM2 DIAMOND database
params.min_contig = 2000        // binners discard shorter contigs anyway
params.gpu        = false
params.outdir     = 'results'

process FASTP {
    tag "$sample"
    container 'quay.io/biocontainers/fastp:0.23.4--hadf994f_2'
    cpus 4

    input:
    tuple val(sample), path(reads)

    output:
    tuple val(sample), path("${sample}_qc_{1,2}.fastq.gz"), emit: reads
    path "${sample}_fastp.json", emit: report

    script:
    """
    fastp -i ${reads[0]} -I ${reads[1]} \\
          -o ${sample}_qc_1.fastq.gz -O ${sample}_qc_2.fastq.gz \\
          --detect_adapter_for_pe --cut_tail --cut_tail_mean_quality 20 \\
          --length_required 50 --thread ${task.cpus} \\
          --json ${sample}_fastp.json --html /dev/null
    """
}

process HOST_DEPLETE {
    tag "$sample"
    container 'quay.io/biocontainers/bowtie2:2.5.2--py39h6fed5c7_0'
    cpus 8

    input:
    tuple val(sample), path(reads)
    path index_files

    output:
    tuple val(sample), path("${sample}_nohost_{1,2}.fastq.gz")

    script:
    // Recover the index prefix from any one of the staged .bt2 files.
    def prefix = index_files.first().name - ~/\.(rev\.)?\d\.bt2l?$/
    """
    # --un-conc-gz writes the pairs that did NOT align to the host reference.
    bowtie2 -p ${task.cpus} -x ${prefix} \\
            -1 ${reads[0]} -2 ${reads[1]} --very-sensitive \\
            --un-conc-gz ${sample}_nohost_%.fastq.gz > /dev/null
    """
}

process MEGAHIT_COASSEMBLY {
    container 'quay.io/biocontainers/megahit:1.2.9--h43eeafb_4'
    cpus 32
    memory '400 GB'
    publishDir "${params.outdir}/assembly", mode: 'copy'

    input:
    path r1
    path r2

    output:
    path 'coassembly.fa'

    script:
    """
    megahit -1 ${r1.join(',')} -2 ${r2.join(',')} \\
            --presets meta-sensitive -t ${task.cpus} \\
            --min-contig-len ${params.min_contig} -o megahit
    mv megahit/final.contigs.fa coassembly.fa
    """
}

process COVERM_MAKE {
    tag "$sample"
    container 'quay.io/biocontainers/coverm:0.7.0--h43eeafb_0'
    cpus 8

    input:
    tuple val(sample), path(reads)
    path contigs

    output:
    path "${sample}.bam"

    script:
    """
    # Every sample is mapped to the same co-assembly: this is what produces the
    # cross-sample depth profile that binning depends on.
    coverm make -r ${contigs} -c ${reads[0]} ${reads[1]} \\
                -o bams -t ${task.cpus}
    mv bams/*.bam ${sample}.bam
    """
}

process VAMB_BIN {
    container 'quay.io/biocontainers/vamb:4.1.3--py310h0dbaff4_0'
    cpus 8
    publishDir "${params.outdir}/bins", mode: 'copy'

    input:
    path contigs
    path bams

    output:
    path 'vamb/bins/*.fna', emit: bins
    path 'vamb/vae_clusters.tsv', emit: clusters

    script:
    """
    vamb bin default --outdir vamb --fasta ${contigs} --bamfiles ${bams} \\
         -m ${params.min_contig} ${params.gpu ? '--cuda' : ''}
    """
}

process CHECKM2 {
    container 'quay.io/biocontainers/checkm2:1.0.2--pyh7cba7a3_0'
    cpus 16
    publishDir "${params.outdir}/qc", mode: 'copy'

    input:
    path bins
    path db

    output:
    path 'checkm2/quality_report.tsv'

    script:
    """
    checkm2 predict --threads ${task.cpus} --database_path ${db} \\
            --input ${bins} --output-directory checkm2 -x fna
    """
}

workflow {
    Channel.fromFilePairs(params.reads, checkIfExists: true).set { raw }

    FASTP(raw)
    clean = params.host_index
        ? HOST_DEPLETE(FASTP.out.reads,
                       Channel.fromPath("${params.host_index}*.bt2*").collect())
        : FASTP.out.reads

    // Collect every sample's reads for one pooled assembly. .first() turns the
    // single-element result into a value channel so each sample can reuse it.
    contigs = MEGAHIT_COASSEMBLY(
        clean.map { sample, r -> r[0] }.collect(),
        clean.map { sample, r -> r[1] }.collect()
    ).first()

    bams = COVERM_MAKE(clean, contigs).collect()
    VAMB_BIN(contigs, bams)
    CHECKM2(VAMB_BIN.out.bins.collect(), file(params.checkm2_db))
}
```

Two choices in that pipeline are the ones that decide the outcome, and neither is the binner. Pooling reads for co-assembly rather than assembling per sample is right for a low-coverage community and wrong for a strain-rich one. And mapping every sample back to the co-assembly, rather than binning on single-sample depth, is what supplies the co-abundance signal. Without it, as the single-sample comparison above shows, every binner collapses to the same output.
