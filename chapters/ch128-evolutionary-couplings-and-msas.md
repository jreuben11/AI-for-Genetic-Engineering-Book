# Chapter 128 - Evolutionary Couplings and MSAs

- [Covariation as a structural signal](#covariation-as-a-structural-signal)
- [From contacts to fitness: EVmutation](#from-contacts-to-fitness-evmutation)
- [MSA Transformer and learned alignment processing](#msa-transformer-and-learned-alignment-processing)
- [The shift away from alignments](#the-shift-away-from-alignments)
- [What dropping alignments costs](#what-dropping-alignments-costs)
- [Building an alignment that is worth using](#building-an-alignment-that-is-worth-using)

## Covariation as a structural signal

Two residues in physical contact are under a joint constraint: a mutation at one that disrupts the interaction is tolerated only if compensated at the other. Over evolutionary time this produces correlated substitution patterns in a multiple sequence alignment (Ch. 22), and the inverse problem — recover contacts from covariation — is the foundation of everything in this Part.

Raw correlation fails because of transitivity. If residue $i$ contacts $j$ and $j$ contacts $k$, then $i$ and $k$ correlate without contacting. Phylogeny adds a second confound: sequences are related by descent, so any two columns correlate simply because closely related sequences resemble each other everywhere.

Direct coupling analysis separates direct from indirect correlation by fitting a maximum-entropy model over the alignment columns. With $L$ columns and 21 states (20 amino acids plus gap), the model is a Potts model:

$$P(\sigma_1, \ldots, \sigma_L) = \frac{1}{Z} \exp\left(\sum_i h_i(\sigma_i) + \sum_{i<j} J_{ij}(\sigma_i, \sigma_j)\right)$$

The fields $h_i$ capture per-column conservation; the couplings $J_{ij}$ capture pairwise constraint with indirect effects explained away by the other couplings. Contact prediction uses a scalar summary of each $J_{ij}$ matrix — the Frobenius norm after average-product correction, which removes the residual phylogenetic and entropic background.

Exact inference is intractable because $Z$ sums over $21^L$ states. Three approximations are standard: mean-field inversion of the empirical covariance (fast, used by the original EVcouplings; Marks et al., *PLoS ONE* 2011), pseudolikelihood maximisation (plmDCA, GREMLIN; Ekeberg et al., *Phys. Rev. E* 2013 — more accurate, the practical default), and Boltzmann-machine learning by MCMC (most accurate, expensive, used where the generative model itself is wanted rather than just the contacts).

```python
import numpy as np

def reweight(msa_int, theta=0.2):
    """Sequence weights that down-weight redundant clusters. msa_int: (N, L) ints.
    w_n = 1 / |{m : identity(n, m) > 1 - theta}|. This is the standard phylogenetic
    correction and it matters more than the choice of inference method."""
    N = msa_int.shape[0]
    ident = (msa_int[:, None, :] == msa_int[None, :, :]).mean(-1)
    return 1.0 / (ident > (1.0 - theta)).sum(1)

def mean_field_dca(msa_int, q=21, theta=0.2, pseudocount=0.5):
    """Mean-field DCA: invert the reweighted covariance, then APC-correct."""
    N, L = msa_int.shape
    w = reweight(msa_int, theta); Meff = w.sum()
    onehot = np.eye(q)[msa_int]                                  # (N, L, q)
    f1 = np.einsum("n,nlq->lq", w, onehot) / Meff
    f2 = np.einsum("n,nlq,nmr->lqmr", w, onehot, onehot) / Meff
    lam = pseudocount
    f1 = (1 - lam) * f1 + lam / q
    f2 = (1 - lam) * f2 + lam / q**2
    idx = np.arange(L)
    f2[idx, :, idx, :] = np.einsum("lq,qr->lqr", f1, np.eye(q))   # f2_ii = f1_i delta
    C = (f2[:, :q - 1, :, :q - 1] - np.einsum("lq,mr->lqmr", f1[:, :q - 1], f1[:, :q - 1]))
    C = C.reshape(L * (q - 1), L * (q - 1))
    J = -np.linalg.inv(C + 1e-6 * np.eye(C.shape[0])).reshape(L, q - 1, L, q - 1)

    fn = np.sqrt((J ** 2).sum(axis=(1, 3)))                      # Frobenius norm
    np.fill_diagonal(fn, 0.0)
    apc = fn.sum(0)[:, None] * fn.sum(0)[None, :] / fn.sum()     # average product correction
    return fn - apc
```

The reweighting step is where most of the quality lies. An alignment of 10,000 sequences dominated by one over-sampled clade has a far smaller effective depth $M_{\mathrm{eff}}$, and the usable rule of thumb is that DCA needs $M_{\mathrm{eff}} \gtrsim 5L$ for reliable contacts — which excludes most orphan families and all designed proteins.

## From contacts to fitness: EVmutation

The same Potts model scores variants. Because it is a generative model over sequences, the log-probability ratio between variant and wild type is an unsupervised fitness prediction:

$$\Delta E = \sum_i \left[h_i(\sigma_i') - h_i(\sigma_i)\right] + \sum_{i<j} \left[J_{ij}(\sigma_i', \sigma_j') - J_{ij}(\sigma_i, \sigma_j)\right]$$

EVmutation (Hopf et al., *Nat. Biotechnol.* 2017) showed that including the couplings substantially improves DMS correlation over an independent-site model — which is the same claim as "epistasis matters" (Ch. 135). DeepSequence (Riesselman et al., *Nat. Methods* 2018) replaced the Potts model with a VAE over the alignment, capturing higher-order dependencies the pairwise model cannot, and improved correlations again; EVE (Frazer et al., *Nature* 2021) applied the approach to human disease variants and produced the lineage that leads to AlphaMissense (Ch. 121).

The whole family shares one requirement: a deep, well-constructed alignment of the target's family. Alignment construction — the search tool, the E-value cutoff, the coverage filter, the number of iterations — changes the result more than the choice of model does, and is the most common source of irreproducibility in this literature.

## MSA Transformer and learned alignment processing

MSA Transformer (Rao et al., ICML 2021) takes the alignment as input rather than summarising it with a fitted Potts model. Its axial attention factorises over an $N \times L$ alignment into row attention (across positions within a sequence) and column attention (across sequences at a position), reducing cost from $O((NL)^2)$ to $O(N L^2 + N^2 L)$. Column attention is where the covariation signal enters; row attention carries sequence context. Trained with masked LM over alignments, it produces contact predictions better than DCA at equal alignment depth and markedly better at shallow depth, because it has learned a prior over what protein alignments look like from the whole training set — prior knowledge DCA fits per-family from scratch.

This is the key advantage of amortisation. A per-family Potts model knows only that family. A model trained across families knows what couplings typically look like and can regularise a shallow alignment toward that.

## The shift away from alignments

Three developments moved the field off alignments for many purposes.

**Single-sequence folding.** ESMFold (Lin et al., *Science* 2023) and OmegaFold fold from one sequence using a pLM trunk, with no search and no alignment. The accuracy cost is real — AlphaFold2 with a deep MSA remains better on most targets (Ch. 129) — but the latency cost of an MSA is eliminated, which is what made the 617M-structure ESM Metagenomic Atlas feasible.

**Fitness without alignments.** pLM masked marginals correlate with DMS data competitively with alignment-based methods on ProteinGym (Ch. 135), without building anything per-target.

**Designed proteins have no family.** This is the decisive point for Parts XVI and XVII. A de novo designed protein has no homologs, so no alignment exists, so DCA, EVmutation, DeepSequence, MSA Transformer and AlphaFold2-with-MSA are all inapplicable in their standard form. Any oracle used inside a design loop must be alignment-free, or must be fed a synthetic alignment generated by the design process itself — which is circular.

## What dropping alignments costs

The loss is concentrated and identifiable.

**Shallow or absent families.** For a protein with a deep alignment, the alignment contains target-specific evidence that no amount of general pretraining replaces. The pattern is the same as the genomic case in Ch. 117: RAGenome at 168M parameters with a 100-vertebrate alignment (arXiv:2610.11761) reaches variant-effect AUROC 0.87 against Evo 2 7B's 0.80 and NT-MS 2.5B's 0.57. Supplying the evolutionary evidence beats making a model infer it.

**Specific constraints versus typical constraints.** A pLM's prediction for a position reflects what is typical at structurally similar positions across its training set. An alignment reflects what is tolerated at *that* position in *that* family. Where the family is unusual — an enzyme with a non-canonical catalytic residue, a protein with a family-specific disulfide — the pLM regresses toward the typical and is wrong in a biologically meaningful way.

**Conditioning on a specific organism or subfamily.** An alignment can be filtered to thermophiles, to a taxonomic clade, or to sequences with a known phenotype, which conditions the fitness landscape on that context. A general pLM has no equivalent control, which matters for host-specific engineering (Ch. 133).

The resolution now standard in practice is not to choose: use the pLM where no alignment exists or latency forbids one, use the alignment where it is deep, and combine them where both are available. AlphaFold2 uses an MSA and a template; AlphaFold3 and Boltz-2 continue to use MSAs; ESM3 adds synthetic sequences from inverse folding to its corpus. The alignment has not been abandoned — it has been supplemented.

## Building an alignment that is worth using

Since alignment construction dominates downstream quality, the procedure matters more than the model choice:

1. **Search tool.** `jackhmmer` against UniRef90 for sensitivity, or `hhblits` against BFD/UniClust for speed and remote homology. MMseqs2 in profile mode for very large searches (Ch. 21).
2. **Iterations and inclusion threshold.** Too permissive and the alignment is contaminated with unrelated sequences, which inflates apparent depth and destroys the couplings; too strict and $M_{\mathrm{eff}}$ collapses. Bit-score thresholds normalised by query length (0.3-0.7 bits/residue) are the standard sweep.
3. **Coverage filters.** Drop columns with high gap fraction and sequences covering little of the query. A column that is 80% gap contributes noise to every coupling involving it.
4. **Report $M_{\mathrm{eff}}$, not $N$.** The reweighted effective depth is the quantity that determines whether the couplings mean anything.
5. **Check sensitivity to the threshold.** If contact predictions or fitness correlations change materially across the bit-score sweep, the alignment is the limiting factor and no model will fix it.
