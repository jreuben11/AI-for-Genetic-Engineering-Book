# Chapter 81 - Structural Bioinformatics at Scale

- [What a deposited structure is](#what-a-deposited-structure-is)
- [Structural alignment](#structural-alignment)
  - [TM-score](#tm-score)
  - [DALI](#dali)
- [Foldseek: structure search as sequence search](#foldseek-structure-search-as-sequence-search)
- [Clustering the predicted universe](#clustering-the-predicted-universe)
- [Quality assessment of predicted models](#quality-assessment-of-predicted-models)
- [Function transfer](#function-transfer)
- [Structure-aware clustering of sequence space](#structure-aware-clustering-of-sequence-space)

The AlphaFold Protein Structure Database holds 214,684,311 predicted models (AlphaFold UniProt v3; Barrio-Hernandez et al., *Nature* 2023, 622, doi:10.1038/s41586-023-06510-w) and the ESM Metagenomic Atlas 617 million more, covering 99% of MGnify90 (Lin et al., *Science* 2023, doi:10.1126/science.ade2574). Every classical structural-bioinformatics operation was designed against a PDB of order 10⁵ entries, and the cost model inverted. Holm notes that the FSSP and DDD precomputed all-against-all resources were discontinued around 2000 because quadratically growing data stopped being cost-effective, and that even PDB25 at 21,125 chains implies over 400 million pairwise comparisons (*Protein Sci.* 2020, 29:128-140). A search that takes DALI ten days on one query is not a search.

Structure representations (coordinates, distance maps, frames) are defined in Ch. 11; the PDB and AlphaFold DB as resources, with licensing and provenance, in Ch. 13; the prediction methods that produced the predicted entries in Ch. 129 and Ch. 130, including the definitions of pLDDT and PAE as the predictors' own uncertainty heads.

## What a deposited structure is

An experimental PDB entry is a model fitted to data, not an observation. For a crystal structure the data are an electron-density map derived from diffraction intensities; for cryo-EM, a Coulomb-potential map; for NMR, an ensemble satisfying distance and angle restraints. Curation therefore means asking how well the model is determined by its data, and the wwPDB validation report carries the quantities that answer it:

- **Resolution** and **R-free**: the fit of the model to data withheld from refinement. R-free much above R indicates overfitting.
- **RSRZ-outliers**: residues whose local real-space fit to density is poor, normalised against entries at comparable resolution. A high-resolution structure can still have badly placed loops.
- **Clashscore**: non-bonded atom overlaps per 1,000 atoms.
- **Ramachandran and rotamer outliers**: backbone and side-chain torsions in disallowed regions. Modern refinement restrains these, so low outlier counts are weak evidence of correctness.
- **Ligand geometry and fit**: the most frequent source of serious error in structures used for drug discovery, because ligand restraints are often generated automatically and the density for a partially occupied ligand is weak.

Four further facts bite in any pipeline that consumes PDB coordinates in bulk. First, the *asymmetric unit* in the coordinate file is not necessarily the biological assembly; a dimer may appear as one chain plus symmetry operators, or a monomer may appear as four crystallographically independent copies. Any analysis of interfaces or oligomeric state must use the assembly, not the deposited chains. Second, residues with no interpretable density are simply absent from the file, so sequence and coordinates disagree; the SEQRES record, not the ATOM records, carries the construct. Third, alternate conformations (altloc) place two or more sets of coordinates on the same atom. Fourth, the construct is not the native protein: expression tags, surface-entropy-reduction mutations, thermostabilising mutations in GPCR structures, and crystallisation additives occupying functional sites are all common and none is flagged as artificial.

The PDB is also heavily redundant. Lysozyme, HIV protease and carbonic anhydrase account for thousands of entries. Training or evaluating on uniformly sampled chains therefore weights the data by crystallographic popularity, which correlates with neither biological importance nor sequence-space coverage. Clustering at a sequence-identity threshold before splitting is the minimum, and structure-based splitting is stricter still (Ch. 14).

## Structural alignment

### TM-score

An alignment needs a score, and RMSD is the wrong one: it is dominated by the worst-fitting residues and it grows with chain length for a fixed quality of match, so an RMSD of 4 Å means something different for 50 residues than for 500. The TM-score (Zhang & Skolnick, *Proteins* 2004, PMID 15476259) fixes both:

```
TM-score = max over superpositions of  (1 / L_N) * sum_{i=1}^{L_T} 1 / (1 + (d_i / d_0)^2)
```

where `L_N` is the length of the reference structure, `L_T` the number of aligned residue pairs, `d_i` the distance between the i-th aligned pair after superposition, and

```
d_0 = 1.24 * (L_N - 15)^(1/3) - 1.8
```

Two properties follow. The sum runs over *all* aligned residues rather than only those under a cutoff, so a single badly placed segment contributes little instead of dominating, unlike RMSD and unlike MaxSub's hard 3.5 Å threshold. And `d_0` grows with length — about 2.3 Å at 50 residues, about 6.4 Å at 300 — which is the point of the normalisation: with a constant cutoff, the score of a *random* pair of structures varies with protein size as a power law, so scores from proteins of different lengths are not comparable. Zhang and Skolnick fit `d_0` from the average distance between corresponding residues in random pairs so that random pairs score about the same regardless of length. Averaged over 3,656 PDB pairs below 30% sequence identity, that value is about 0.17, and they take 0.17 as the floor below which an alignment carries no information. The score is bounded in (0, 1] and is not symmetric: normalising by the query length and by the target length give different numbers, which is why tools report both and why a reported TM-score without its normalisation reference is ambiguous.

**TM-align** (Zhang & Skolnick, *Nucleic Acids Res.* 2005, 33:2302-2309) makes the score an alignment algorithm rather than an evaluation metric, for the case where the residue correspondence is unknown. It alternates two steps: given a superposition, compute a residue-pair score matrix from the TM-score terms and extract an alignment by dynamic programming; given an alignment, compute the optimal superposition. Because the alternation is a local search, it is seeded from several initial alignments (secondary-structure matching, gapless threading, fragment superpositions) and iterated to convergence from each. US-align generalises the same machinery to complexes, nucleic acids and non-sequential alignments.

### DALI

DALI (Holm & Sander, *J. Mol. Biol.* 1993, 233:123) works on *intramolecular* distance matrices rather than on coordinates, which makes it superposition-free and therefore tolerant of hinge motions and domain rearrangements that defeat rigid-body superposition. For an alignment of residue pairs, the objective sums similarities between corresponding intramolecular Cα-Cα distances in the two structures, on an elastic scale: the zero point depends on the *relative* rather than absolute deviation, distant atom pairs are downweighted by an exponential envelope, and the published parameters are θ = 0.2 and D = 20 Å (Holm, *Protein Sci.* 2020). Equivalent pairs can contribute negatively, so the optimum marks a structural core where the net contribution is positive rather than the longest possible alignment. Optimisation is by Monte Carlo over alignment seeds, which is why DALI is slow. The raw score is converted to a **Z-score** by subtracting a length-dependent mean fitted from random structure pairs and dividing by a standard deviation set to half that mean; Z = 2 is the cutoff below which the server returns nothing, treating the folds as dissimilar.

The two methods answer different questions. TM-align asks for the best rigid superposition, which is what a reader wants when transferring a binding site or building a homology model. DALI asks whether the internal geometry is shared, which is what a reader wants when the two proteins are in different conformational states. Neither is a substitute for the other, and a TM-score of 0.4 with a DALI Z of 15 is the signature of exactly that disagreement.

```python
# TM-score in JAX for a 1:1 aligned pair of Ca coordinate sets, with the
# iterative-extension search over seed fragments that TM-align uses.
import functools
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

def d0_of(length):
    """Length-dependent normalisation (Zhang & Skolnick, Proteins 2004)."""
    return jnp.maximum(1.24 * jnp.cbrt(jnp.maximum(length - 15.0, 0.0)) - 1.8, 0.5)

def weighted_superpose(P, Q, w):
    """Kabsch rotation and translation mapping P onto Q under weights w."""
    wsum = jnp.maximum(w.sum(), 1e-9)
    cp = (w[:, None] * P).sum(0) / wsum
    cq = (w[:, None] * Q).sum(0) / wsum
    H = ((w[:, None] * (P - cp)).T) @ (Q - cq)
    U, _, Vt = jnp.linalg.svd(H)
    d = jnp.sign(jnp.linalg.det(Vt.T @ U.T))          # reject reflections
    R = Vt.T @ jnp.diag(jnp.array([1.0, 1.0, d])) @ U.T
    return R, cq - R @ cp

def _tm_from_mask(P, Q, mask, d0, norm_len, n_iter=20):
    """Superpose on the selected core, reselect residues under the cutoff, repeat."""
    def body(_, state):
        w, best = state
        R, t = weighted_superpose(P, Q, w)
        d = jnp.linalg.norm((P @ R.T + t) - Q, axis=-1)
        tm = (1.0 / (1.0 + (d / d0) ** 2)).sum() / norm_len
        new = (d < jnp.maximum(d0, 3.0)).astype(P.dtype)
        keep4 = jnp.zeros_like(new).at[jnp.argsort(d)[:4]].set(1.0)
        new = jnp.where(new.sum() >= 4.0, new, keep4)   # keep the fit determined
        return new, jnp.maximum(best, tm)
    _, best = jax.lax.fori_loop(0, n_iter, body, (mask, jnp.array(0.0, P.dtype)))
    return best

@functools.partial(jax.jit, static_argnames=("n_iter",))
def _tm_seeds(P, Q, starts, seed_len, d0, norm_len, n_iter=20):
    idx = jnp.arange(P.shape[0])
    masks = ((idx[None, :] >= starts[:, None]) &
             (idx[None, :] < (starts + seed_len)[:, None])).astype(P.dtype)
    return jax.vmap(lambda m: _tm_from_mask(P, Q, m, d0, norm_len, n_iter))(masks).max()

def tm_score(coords_model, coords_ref, n_iter=20):
    """Normalised by the reference length, as the TM-score convention requires."""
    P = jnp.asarray(coords_model, dtype=jnp.float64)
    Q = jnp.asarray(coords_ref, dtype=jnp.float64)
    L = P.shape[0]
    d0, best, seed = d0_of(float(L)), 0.0, L
    while seed >= 4:
        starts = jnp.arange(0, L - seed + 1, max(1, seed // 2))
        best = max(best, float(_tm_seeds(P, Q, starts, seed, d0, float(L), n_iter)))
        seed //= 2
    return best

if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(7)
    i = np.arange(120)                      # ideal alpha-helical Ca trace
    ref = np.stack([2.3 * np.cos(np.deg2rad(100) * i),
                    2.3 * np.sin(np.deg2rad(100) * i), 1.5 * i], axis=-1)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    print("self            ", round(tm_score(ref, ref), 4))
    print("rotated+shifted ", round(tm_score(ref @ R.T + np.array([13., -4., 7.]), ref), 4))
    print("1.0 A noise     ", round(tm_score(ref + rng.normal(0, 1.0, ref.shape), ref), 4))
    print("3.0 A noise     ", round(tm_score(ref + rng.normal(0, 3.0, ref.shape), ref), 4))
    print("d0:", [round(float(d0_of(n)), 2) for n in (50., 120., 300.)])
```

`d0_of` returns 2.26, 4.05 and 6.36 Å at 50, 120 and 300 residues, reproducing the paper's quoted 2.3 and 6.4 Å endpoints. The random-pair baseline of 0.17 is measured on real PDB pairs and is not reproduced by scoring against a Gaussian point cloud, which scores lower because it has no secondary structure to partially match.

## Foldseek: structure search as sequence search

Foldseek (van Kempen et al., *Nat. Biotechnol.* 2024, doi:10.1038/s41587-023-01773-0) removes the quadratic barrier by changing the representation rather than the algorithm. Each residue is assigned one of **20 discrete states** describing its conformation relative to its **nearest tertiary interaction partner**, where the partner is the residue whose *virtual centre* is closest. The virtual centre is placed off the backbone (published optimum θ = 270°, τ = 0°, l = 2 Å) because a plain Cα- or Cβ-based nearest neighbour picks up chain neighbours rather than tertiary contacts. Ten geometric features computed from the six Cα atoms of residues {i-1, i, i+1} and {j-1, j, j+1} are discretised by a **VQ-VAE** trained to make the states maximally evolutionarily conserved — the objective is not reconstruction fidelity but that homologous residue pairs receive the same state. Training used batch size 512, learning rate 10⁻³, four epochs, and 100 initialisations with the best kept.

The consequence is that a structure becomes a string over a 20-letter alphabet the same size as the amino-acid alphabet, so the whole MMseqs2 machinery applies unchanged (Ch. 21). Foldseek substitutes 3Di sequences into MMseqs2's double-diagonal k-mer prefilter with k = 6 or 7 depending on database size, requiring two similar spaced 3Di k-mer matches on the same diagonal, where similarity is measured by a 3Di substitution matrix derived from the state-conservation statistics. Surviving pairs get a gapless alignment and those scoring at least 15 bits proceed to Smith-Waterman over a combined 3Di-plus-amino-acid score. The prefilter reduces the number of pairs needing full alignment by several orders of magnitude.

Measured speed, from the paper: on SCOPe40, over **4,000x** faster than TM-align and DALI and over **21,000x** faster than CE; on AlphaFold DB, about **23,000x** faster than TM-align and about **184,600x** faster than DALI; on a SARS-CoV-2 RdRp search against AFDB, DALI took 10 days, TM-align 33 hours and Foldseek 6 seconds. The sensitivity cost is explicit and modest: Foldseek reaches **86%, 88% and 133%** of the sensitivities of DALI, TM-align and CE respectively, where sensitivity is the area under the ROC curve up to the first false positive on the SCOPe benchmark. `--alignment-type 1` (Foldseek-TM) runs the ordinary 3Di search as a prefilter and then realigns hits with Foldseek's own TM-align implementation, about 1.7x faster than the original; the authors report this *improves* on plain TM-align because the prefilter suppresses high-scoring false positives, and Foldseek-TM and Foldseek take the highest and third-highest AUPR in their precision-recall comparison.

The assumption is that structural homology is detectable from local conformation relative to one tertiary partner. It breaks where the discriminating signal is global: two different folds built from the same local motifs can share long stretches of 3Di string, and a domain-swapped or circularly permuted pair is scored by the sequence-like alignment rather than by shape. The 3Di string is also a lossy projection, so it cannot be inverted to coordinates and gives no superposition, which is why Foldseek-TM exists.

```python
# A real 3Di-style discretisation: virtual centres, nearest tertiary partner,
# ten geometric features, a 20-state codebook fitted by k-means on real
# descriptors. This reimplements the idea, not Foldseek's trained alphabet;
# the substitution matrix and the VQ-VAE objective are what make that one work.
import jax
import jax.numpy as jnp

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"          # 20 states, as Foldseek uses

def virtual_centers(N, CA, CB, l=2.0):
    v = CB - CA
    v = v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    return CA + l * v

def nearest_partner(vc, min_sep=3):
    """Closest residue by virtual-centre distance, excluding chain neighbours."""
    d = jnp.linalg.norm(vc[:, None, :] - vc[None, :, :], axis=-1)
    idx = jnp.arange(vc.shape[0])
    local = jnp.abs(idx[:, None] - idx[None, :]) < min_sep
    return jnp.argmin(jnp.where(local, jnp.inf, d), axis=1)

def descriptors(CA, partner):
    """Ten features from the six Ca atoms of {i-1,i,i+1} and {j-1,j,j+1}."""
    n = CA.shape[0]
    idx = jnp.arange(n)
    prev_i, next_i = jnp.clip(idx - 1, 0, n - 1), jnp.clip(idx + 1, 0, n - 1)
    j = partner
    prev_j, next_j = jnp.clip(j - 1, 0, n - 1), jnp.clip(j + 1, 0, n - 1)
    unit = lambda x: x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    ui, uj = unit(CA[next_i] - CA[prev_i]), unit(CA[next_j] - CA[prev_j])
    bi = unit(CA[next_i] + CA[prev_i] - 2 * CA[idx])       # local curvature
    bj = unit(CA[next_j] + CA[prev_j] - 2 * CA[j])
    ij = CA[j] - CA[idx]
    uij, dij = unit(ij), jnp.linalg.norm(ij, axis=-1)
    return jnp.stack([
        (ui * uj).sum(-1), (bi * bj).sum(-1), (ui * bj).sum(-1), (bi * uj).sum(-1),
        (ui * uij).sum(-1), (uj * uij).sum(-1), (bi * uij).sum(-1), (bj * uij).sum(-1),
        jnp.log(dij + 1.0),
        jnp.clip(jnp.abs(j - idx).astype(CA.dtype), 0, 64) / 64.0,
    ], axis=-1)

def fit_codebook(X, k=20, iters=60, seed=0):
    C = X[jax.random.choice(jax.random.PRNGKey(seed), X.shape[0], (k,), replace=False)]
    def step(_, C):
        a = jnp.argmin(jnp.linalg.norm(X[:, None, :] - C[None, :, :], axis=-1), axis=1)
        oh = jax.nn.one_hot(a, k)
        cnt = oh.sum(0)[:, None]
        return jnp.where(cnt > 0, (oh.T @ X) / jnp.maximum(cnt, 1.0), C)
    return jax.lax.fori_loop(0, iters, step, C)

def encode(CA, N, CB, codebook):
    vc = virtual_centers(N, CA, CB)
    X = descriptors(CA, nearest_partner(vc))
    a = jnp.argmin(jnp.linalg.norm(X[:, None, :] - codebook[None, :, :], axis=-1), axis=1)
    return "".join(ALPHABET[int(c)] for c in a)
```

Run on a synthetic trace built from helical and extended segments, the encoder emits low-entropy repeats within each secondary-structure element (one repeating letter through a helix, a two-letter alternation through a strand) and switches state at the boundaries. That behaviour is the whole mechanism: a structural alphabet works because homologous structures produce similar strings, and strings are what fast search indexes.

## Clustering the predicted universe

Barrio-Hernandez et al. (*Nature* 2023, doi:10.1038/s41586-023-06510-w) clustered the 214,684,311 AFDB models in two cascaded stages: MMseqs2 at 50% sequence identity and 90% overlap, giving 52,327,413 clusters whose highest-pLDDT member becomes the representative, followed by Foldseek structural clustering adapted from Linclust at E-value 0.01 and 90% overlap. The structural step took 129 hours on 64 cores. The result is 18,661,407 clusters, of which 2,302,908 are non-singleton with an average of 13.05 members and 13,012,338 are singletons.

The reported findings and their limits:

- **711,705 clusters (30.9%) are "dark"**, lacking Pfam or TIGRFAM annotation. They cover only **4.06%** of the database, so the dark fraction is large in cluster count and small in sequence count — unannotated protein space is mostly rare protein space.
- **1,135,118 clusters (49%) are at least partly similar to a PDB structure**, leaving roughly 1.17 million that are not.
- **97.4%** of pairwise cluster members are consistent at the ECOD H-group level, which is the evidence that the clusters are predominantly homologues rather than fold coincidences.
- **10,722** predicted domain families with at least five representatives match no Pfam entry; the 5,388 non-redundant Pfam annotations recovered cover about 29% of roughly 19,000 known families.
- **532,478** clusters have representatives spanning the whole tree of life and 3.91% are species-specific.

For the ESM Atlas, Lin et al. report that about 225 million of the 617 million structures clear pLDDT > 70 with pTM > 0.7 (roughly 36%) and about 113 million clear pLDDT > 90. In a one-million-structure sample, 76.8% have under 90% sequence identity to any UniRef90 sequence and 3.4% have no significant UniRef90 match; 12.6% have no PDB structure at TM-score above 0.5, and 10.4% are both structurally distant (TM-score ≤ 0.5) and without a close homologue (under 30% identity). The last figure is the honest measure of novelty: 10.4% of a metagenomic sample is unreachable by either sequence or structure search against what was already known.

Treating a cluster representative as "a new fold" because it lacks a Pfam hit conflates three different things: absence of annotation, absence of a PDB relative, and absence of a structural relative anywhere. The three sets differ by an order of magnitude, and a confident prediction of an implausible structure also lands in the dark set.

```bash
# Real interface. Foldseek over AFDB and structure-aware clustering of a proteome.
foldseek databases Alphafold/UniProt afdb tmp          # ~23 TB; use a subset in practice

# Search with TM-align realignment of hits; report TM-score and alignment TM
foldseek easy-search query.pdb afdb hits.m8 tmp \
  --alignment-type 1 \
  --format-output "query,target,alntmscore,qtmscore,ttmscore,lddt,evalue,prob" \
  -e 0.001 --max-seqs 1000

# Structure-aware clustering: cluster a predicted proteome, then inspect
# which clusters have no AFDB neighbour at all
foldseek easy-cluster proteome_pdbs/ clu tmp -c 0.9 -e 0.01 --cluster-reassign 1
awk '{print $1}' clu_cluster.tsv | sort -u | wc -l       # representatives

# 3Di strings are plain sequences, so they can be written out and reused
foldseek createdb proteome_pdbs/ qdb
foldseek lndb qdb_h qdb_ss_h && foldseek convert2fasta qdb_ss proteome_3di.fasta
```

`alntmscore` is normalised over the alignment, `qtmscore` and `ttmscore` over the query and target lengths; the three differ for any partial match and quoting one without saying which is the ambiguity noted above.

## Quality assessment of predicted models

**pLDDT** is the predictor's estimate of its own per-residue lDDT score. **lDDT** (Mariani, Biasini, Barbato & Schwede, *Bioinformatics* 2013, 29:2722-2728) takes every pair of atoms in the reference that lies closer than an inclusion radius (default 15 Å) and not in the same residue, and reports the fraction of those distances reproduced in the model within tolerance, averaged over thresholds of 0.5, 1, 2 and 4 Å. It is superposition-free: because it scores rotation-invariant internal distances, a domain hinge does not destroy the score, which is why multidomain targets can be assessed without being cut into pieces first. **PAE** is the predicted aligned error: PAE[i, j] estimates the positional error at residue j when the model and the true structure are superposed on residue i, so it reports *relative* placement of regions, which pLDDT by construction cannot.

Other external measures. **GDT_TS** (Zemla, *Nucleic Acids Res.* 2003) is the mean over 1, 2, 4 and 8 Å of the percentage of residues superposable within that distance, and remains CASP's headline number for historical comparability despite its superposition dependence. **CAD-score** compares residue-residue contact areas rather than distances, making it sensitive to packing. **QMEANDisCo** (Studer et al., *Bioinformatics* 2020, PMID 31697312) predicts per-residue lDDT for a model with no reference available, by combining statistical potentials with distance constraints extracted from homologous structures — a genuine external check, unlike pLDDT, because its evidence is not the model's own forward pass. **CASP** (biennial, blind, human-curated targets) and **CAMEO** (continuous, automated, weekly pre-release PDB targets) are the assessment frameworks; CASP measures the hard tail and CAMEO measures routine performance, and a method's CAMEO numbers do not predict its CASP numbers.

Known failure modes of pLDDT, which matter because it is used as a filter at the scale of hundreds of millions of models:

- **Confident and wrong.** Sarti & Cazals (bioRxiv 10.64898/2025.12.19.695427) report that pLDDT "often assigns high confidence to physically unrealistic structures" when the local geometry is internally consistent, and that hallucinated long helices and beta solenoids are frequently assigned pLDDT above 50. In the human proteome, 3,711 of 23,393 predictions (15.8%) have at least 10% of residues with pLDDT ≥ 70 that their independent plausibility score flags as implausible. Orphan sequences with shallow or no alignment are the usual setting, because the prediction is then driven by the model's priors rather than by covariation (Ch. 128).
- **Low pLDDT is not the same as disordered.** Intrinsically disordered regions do score low, and correctly so, but the converse does not hold: low-confidence regions include genuine ordered regions the model failed on, and pLDDT does not track local flexibility in globular proteins. Across 49 model organisms, 30-40% of all residues fall in the low or very-low pLDDT bands.
- **Interfaces.** pLDDT is a per-residue monomer score and says nothing about whether two chains are correctly placed relative to each other; interface quality needs ipTM or PAE read across the chain boundary, and both are less reliable than the monomer numbers.

The structural point is more important than any of the individual failures. **pLDDT is a confidence in local geometry, not evidence of a biological state.** A model at pLDDT 95 is a confident prediction of *one* conformation — typically the one dominant in the training distribution. It is not evidence that the protein adopts that conformation in the cell, that it is the active state rather than the inhibited one, that the apo and holo forms coincide, or that the protein folds at all without a partner, a ligand or a membrane. Filtering a predicted proteome at pLDDT > 70 and calling the survivors "structures" imports every one of those assumptions silently.

```python
# Reading AFDB confidence: pLDDT from the mmCIF B-factor column, PAE from the
# companion JSON, and a domain-pair confidence summary that pLDDT cannot give.
import json
import numpy as np
import gemmi

def plddt_from_cif(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    chain = st[0][0]
    return np.array([res.sole_atom("CA").b_iso for res in chain], dtype=float)

def pae_from_json(path):
    d = json.load(open(path))
    d = d[0] if isinstance(d, list) else d
    key = next(k for k in ("predicted_aligned_error", "pae") if k in d)
    return np.asarray(d[key], dtype=float)

def interdomain_confidence(pae, seg_a, seg_b):
    """Mean PAE across a domain boundary, symmetrised. Low means the two
    segments are confidently placed relative to each other; high means the
    domains are each well modelled but their relative orientation is not."""
    a, b = slice(*seg_a), slice(*seg_b)
    return 0.5 * (pae[a, b].mean() + pae[b, a].mean())

if __name__ == "__main__":
    plddt = plddt_from_cif("AF-P00533-F1-model_v4.cif")
    pae = pae_from_json("AF-P00533-F1-predicted_aligned_error_v4.json")
    print("residues", plddt.size, "mean pLDDT", round(plddt.mean(), 1),
          "frac >= 70", round(float((plddt >= 70).mean()), 3))
    # confidently folded stretches of at least 20 residues
    conf = plddt >= 70
    edges = np.flatnonzero(np.diff(np.r_[0, conf.view(np.int8), 0]))
    segs = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= 20]
    print("confident segments", segs)
    for i in range(len(segs) - 1):
        print(f"  PAE between {segs[i]} and {segs[i+1]}: "
              f"{interdomain_confidence(pae, segs[i], segs[i+1]):.1f} A")
```

A pair of segments each at pLDDT 90 with an inter-segment PAE of 25 Å is the common and consequential case: two well-modelled domains on a linker whose relative arrangement is unknown. Docking a ligand into the interface between them, or measuring a distance across it, is unsupported by the model even though every residue involved is "very high confidence".

## Function transfer

Annotation transfer assumes that similarity implies shared function. Structure-based transfer outperforms sequence-based transfer for remote homologues, which is the expected result: structure is conserved longer than sequence, so a structural match survives below the twilight zone where sequence identity stops being informative. The AFDB clustering found remote relationships invisible to sequence search, including human TNFRSF4, BPI, AIM2 and gasdermin domains with bacterial or archaeal structural counterparts.

The assumption fails for *promiscuous folds*, where the fold does not determine the function. The TIM barrel (an eight-fold βα repeat closing into a barrel) hosts isomerases, aldolases, phosphatases, dehydratases and glycosidases; the Rossmann fold (a βαβ dinucleotide-binding motif) hosts hundreds of distinct dehydrogenases, methyltransferases and reductases acting on unrelated substrates. For these, a TM-score of 0.8 carries no information about the reaction catalysed, because catalytic identity lives in a handful of active-site residues and loop decorations that contribute almost nothing to a global superposition. A high TM-score to a Rossmann-fold protein of known function is close to uninformative about function, and a pipeline that transfers EC numbers by structural nearest-neighbour will confidently mislabel most of this space.

Structure-aware function predictors try to learn the distinction. **DeepFRI** (Gligorijević et al., *Nat. Commun.* 2021, doi:10.1038/s41467-021-23303-9) combines a frozen LSTM language model pretrained on about 10 million Pfam domain sequences with a three-layer graph convolutional network over Cα-Cα contact maps thresholded at 10 Å. Reported molecular-function Fmax: 0.455 trained on PDB alone and tested on experimental structures, 0.545 when SWISS-MODEL models are added to training, 0.657 on the ~700-chain PDB700 set with native structures against DeepGO's 0.525, and at most 30% sequence identity to training a median 0.545 against 0.514 for FunFams and 0.491 for DeepGO. Predicted structures cost little: 0.633 with DMPfold models and 0.619 with Rosetta models against 0.657 with native ones.

The generalisation result is the one to carry forward. On unseen Pfam families DeepFRI reaches Fmax about 0.6; on unseen CATH fold classes it falls **below 0.3 across all four folds tested**, which the authors describe as difficulty generalising to unseen fold classes. Structure-based function prediction works by recognising folds it has seen annotated, and degrades sharply exactly where the dark clusters live. The authors also note that some grad-CAM attributions for binding-related terms highlight regions that are merely conserved among sequences sharing the annotation, rather than the binding site — the model is partly reading phylogeny.

GO-benchmark evaluation has its own leakage problem, and the correct treatment is Ch. 14, which states the audits precisely. The short version for this chapter: GO term frequencies are extremely skewed, a naive-frequency baseline scores deceptively well on Fmax, and homologous proteins routinely straddle train and test splits unless identity-based clustering is applied, so a reported Fmax without a stated splitting protocol is uninterpretable. Function prediction and annotation as a modelling problem in its own right, including EC-number prediction and the annotation of the unannotated fraction, is Ch. 134.

## Structure-aware clustering of sequence space

Once structure search costs the same as sequence search, the natural unit of a protein dataset changes. Sequence-identity clustering at 30% leaves remote homologues in different clusters, so a train/test split built on it leaks structural similarity between folds; structure-based clustering closes that gap, and is the stricter split Ch. 14 recommends for any model consuming structure. The same operation serves three other purposes: deduplicating a predicted proteome before analysis, so that counts reflect distinct proteins rather than paralogue expansions; defining the representative set for a structural phylogeny or for structure-informed multiple alignment (Foldmason, Ch. 22); and measuring coverage, by asking what fraction of a new dataset falls into existing clusters rather than forming its own.

The practical pipeline is cascaded: MMseqs2 at high identity first, because it is cheaper and most redundancy is sequence redundancy, then Foldseek on the representatives. Running Foldseek first wastes most of the work on near-identical structures. The sequence stage must pick its representative by model confidence rather than arbitrarily, as Barrio-Hernandez et al. do with highest pLDDT, because a cluster containing one good and twenty poor predictions should be represented by the good one. Sketching and succinct-index techniques for the sequence stage are in Ch. 28, and the Rust implementations that make genome- and database-scale inner loops tractable in Ch. 17.

What structure-aware clustering does not give is a taxonomy. Clusters at E-value 0.01 and 90% coverage are an operational partition at one threshold, not fold families; ECOD H-group consistency of 97.4% says the partition is homology-respecting at that threshold, not that the clusters correspond to any hierarchical level. Reporting cluster counts as a count of fold families overstates what was measured.
