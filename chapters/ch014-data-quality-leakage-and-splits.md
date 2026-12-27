# Chapter 14 - Data Quality, Leakage, and Splits

- [Why random splits fail here](#why-random-splits-fail-here)
- [Forms of leakage](#forms-of-leakage)
- [Homology-aware splitting](#homology-aware-splitting)
- [Genomic splits](#genomic-splits)
- [Temporal splits](#temporal-splits)
- [Cell line versus primary cell](#cell-line-versus-primary-cell)
- [Label quality](#label-quality)
- [A checklist that catches most of it](#a-checklist-that-catches-most-of-it)

## Why random splits fail here

A random train/test split estimates generalization under the assumption that examples are independent draws from one distribution. Biological sequence data violates this at the root: every sequence is related to every other by descent. Genomes contain high-copy repeats and segmental duplications (Ch. 2); protein families contain thousands of homologues; public datasets contain the same entity deposited many times. A random split therefore places near-copies of test examples in the training set, and the model is scored on retrieval, not on generalization.

The diagnostic is a **no-model baseline**: take each test example, find its most similar training example, and copy that label. If nearest-neighbour lookup matches the published model, the benchmark measures homology.

Two 2026 audits of genomic language model benchmarks (Tomar, alphaXiv preprints `2612.genomic-benchmark-leak-detection` and `2612.gene-position-genomic-model-benchmarks`, which release the `seqleak` linter) measured how far this goes, and their findings are more specific than the slogan. Copies and relatives occur in 8 of 11 DNA and RNA benchmarks published from 2024 to 2026, and train-test overlap or negatives built from positives let a rule or lookup exceed the best published score on 24 of 86 tasks across widely used DNA benchmarks. But on most tasks no leak rule comes close to the published score, and in pre-registered fine-tuning experiments relatives in the training set raised test scores only slightly on average. The large effect came from a different source: six models fine-tuned on GUE's constructed negatives rather than matched genome windows scored lower on matched genomic negatives by 0.15 and 0.41 AUROC for shuffled and segment-substituted negatives respectively, and by 0.14 and 0.31 on independent GC-matched test sets. The aggregate claim worth carrying is narrower than "benchmarks are broken": about two thirds of the improvement reported on GUE and the original Nucleotide Transformer tasks since their release does not exceed a no-model leak rule's score, so the published numbers alone cannot distinguish learned biology from leak exploitation — while on Genomic Benchmarks most of that improvement does clear the rule.

The companion analysis isolates position as the confounder. Gene position alone outperformed every language model compared on bacterial operon benchmarks, and intergenic distance matched or beat most published DNA language models on most eukaryotic long-range tasks; on operon labels rebuilt from nanopore reads of expressed genes, without genome layout, no model gained more than 0.002 AUROC over position. Real signal did remain at the gene level, apparently from the identity of genes and their neighbours. The conclusion is a requirement on evaluation design rather than a verdict on the models: a benchmark needs no-model baselines, metrics with position held fixed, labels built without genome layout, and leak-free inputs and splits.

The same pathology is documented across every subfield that has looked for it: protein function prediction, where protein language models reported to beat alignment-based methods even in the low-identity "twilight zone" do so partly because the evaluation leaks (bioRxiv 10.64898/2026.12.18.775253); protein-ligand affinity, where leakage-controlled benchmarks collapse reported accuracy (PLABench, bioRxiv 10.64898/2026.09.17.752433); protein-protein interaction prediction, where random pair splits let proteins recur across the split and constructed negatives add their own bias (bioRxiv 10.64898/2026.10.06.757125); antimicrobial peptide activity, where positive-class redundancy inflates every reported number; siRNA efficacy, where public datasets contain far fewer distinct molecules than rows; protease cleavage-site prediction, where substrate-level holdout gives AUC near 0.9 and protease-level holdout does not; and ion-channel classification, where random splits permit phylogenetic leakage across taxa (arXiv:2610.30394).

Three domains in this book carry the measurement rather than the slogan, and are worth reading as worked instances. Enzyme kinetic-parameter prediction is the sharpest case: every published model's rank correlation falls on sequences below 50% identity to its training data, and absolute predictions carry no information at all (Ch. 228). Protein stability prediction shows the trade directly, the same method losing in-distribution correlation as its out-of-distribution metrics improve, so the split decides what a headline number means (Ch. 218). NMR chemical-shift prediction supplies the cleanest decomposition, because the predictor separates into a homology-transfer module and a pure machine-learning module, and essentially all of the headline gain belongs to the transfer module (Ch. 245).

Treat a published benchmark number on this kind of data as unvalidated until the split protocol is stated and the compositional and nearest-neighbour baselines are reported.

## Forms of leakage

**Homology leakage.** Test sequences have close relatives in training. The dominant form, and the one the rest of this chapter is about.

**Duplicate leakage.** The same entity appears more than once, under different identifiers. Public databases are full of this: the same protein in multiple PDB entries, the same compound as different SMILES strings, the same cell in multiple CELLxGENE datasets (`is_primary_data`, Ch. 13), the same measurement republished in a second dataset. Deduplication must be on a canonical key — InChI for molecules, UniRef cluster for proteins, exact sequence hash as a floor — not on the dataset's own identifier.

**Target leakage.** A feature encodes the label. Conservation scores leak when the label derives from conservation; AlphaFold confidence leaks when the label is disorder; a quality-control field correlates with case/control status because cases were sequenced in a different batch; read depth encodes the capture kit which encodes the cohort.

**Temporal leakage.** The model has seen the future. This is specific and severe in this field because labels accumulate from the literature: a variant classified as pathogenic in 2024 may have been classified using the predictor being evaluated, or using a predictor that was trained on a predecessor of the test set. Pretraining corpora compound it — a protein language model trained on UniProt at a given date has seen any test protein deposited before that date, so "zero-shot" is only zero-shot with respect to labels, never with respect to sequences.

**Preprocessing leakage.** A transform fitted on all the data before splitting. In this field: selecting highly variable genes on the full matrix, fitting normalization size factors or batch correction across the split, choosing a PCA basis on everything, imputing before splitting, or selecting features by a univariate test against the label. All must happen inside the fold.

**Group leakage.** Observations sharing a group identity split across the boundary: multiple cells from one donor, multiple tumour regions from one patient, multiple assays on one cell line, multiple variants in one gene, multiple structures of one protein, technical replicates. The unit of independence is almost never the row.

## Homology-aware splitting

The principle: cluster at a sequence (or structure) identity threshold, then split clusters, never members.

**Protein, sequence-based.** MMseqs2 `easy-cluster` or CD-HIT at an identity threshold — 30% is the conventional "remote homology" boundary for function transfer, 50% and 90% for less stringent settings. Below roughly 30% identity, pairwise alignment identity stops being a reliable indicator of relatedness (the twilight zone), so identity-based clustering under-detects relationships at exactly the point where it matters; profile or structure methods are needed to catch those.

```bash
# Cluster at 30% identity with 80% coverage of the shorter sequence,
# then split the clusters, not the sequences.
mmseqs easy-cluster all.fasta clu tmp \
  --min-seq-id 0.3 -c 0.8 --cov-mode 1 --cluster-mode 2
# clu_cluster.tsv: representative<TAB>member
```

```python
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

def clusters_from_mmseqs(path: str) -> dict[str, str]:
    tsv = pd.read_csv(path, sep="\t", header=None, names=["rep", "member"])
    return dict(zip(tsv["member"], tsv["rep"]))

def grouped_split(ids: list[str], groups: dict[str, str], test_size=0.2, seed=0):
    g = np.array([groups.get(i, i) for i in ids])
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(ids)), groups=g))
    return train_idx, test_idx

def nearest_neighbour_baseline(train_emb, train_y, test_emb):
    """The control that detects leakage. If this matches your model, the
    benchmark is measuring similarity, not learned function."""
    sim = test_emb @ train_emb.T
    sim /= (np.linalg.norm(test_emb, axis=1, keepdims=True)
            * np.linalg.norm(train_emb, axis=1)[None, :] + 1e-12)
    nn = sim.argmax(axis=1)
    return train_y[nn], sim[np.arange(len(nn)), nn]
```

Single-linkage clustering by threshold is the common implementation and it chains: A-B at 31%, B-C at 31%, A-C at 15%, all one cluster. That is conservative and often produces one giant component that swallows most of the data. CHISEL (bioRxiv 10.64898/2026.12.08.772287) addresses this directly by formulating the split as an independent-set problem on the similarity graph over unaligned sequences, which gives splits that are both homology-safe and balanced — the practical problem with naive clustering being that the safe split is frequently also a useless one.

**Protein, structure-based.** Two proteins can share a fold below any detectable sequence identity, so sequence clustering alone does not prevent structural leakage. Split by CATH or SCOP superfamily, or cluster with Foldseek, when the task depends on structure. This is strictly stronger and strictly harder, and it is the right protocol for structure prediction and for structure-derived function prediction. NanoFold (arXiv:2612.09436) makes the related point for structure-prediction benchmarks: principled sampling of the evaluation set is required before architectural comparisons mean anything.

**Nucleotide.** Cluster with MMseqs2 in nucleotide mode or sketch with sourmash/Mash (Ch. 28) for large collections. For metagenomic data, split by sample *and* by genome cluster, since the same organism recurs across samples.

**Molecules.** Scaffold split (Bemis-Murcko framework) is the standard and is weak — scaffold identity is a crude similarity notion, and activity cliffs mean that scaffold-distinct molecules can be near-identical in the relevant sense. Time split (train on compounds synthesized before a date) correlates better with prospective performance, and UMAP- or cluster-based splits are intermediate. Report more than one.

## Genomic splits

**Chromosome holdout** is the standard protocol for sequence-to-function models: train on a subset of chromosomes, validate on another, test on held-out chromosomes. Common choices hold out chr8 and chr9, or chr1 as test. It is necessary and not sufficient, because paralogues and transposable-element families span chromosomes, so a held-out chromosome still contains sequences homologous to training sequences (Ch. 2). Supplement it with a repeat-aware or k-mer-overlap check across the boundary.

**Position confounding.** Because gene density, GC content, replication timing and conservation covary with genomic position, a model can score well by learning positional background. The control is a compositional baseline — k-mer frequency features (Ch. 10) — and the finding across 57 genomic classification datasets was that frozen representations from most DNA foundation models did not beat normalized k-mer frequencies, with NTv3 the consistent exception (arXiv:2610.15711). Report the k-mer baseline. If the model does not beat it, the model has not been shown to use sequence grammar.

**Variant-level splits.** For variant-effect prediction, holding out variants is wrong: variants in the same gene share the gene's conservation profile, its structure and its prior. Hold out genes. For clinical variant classification, hold out by gene *and* by submission date, and check whether the pathogenic labels were themselves assigned with help from a computational predictor (ClinVar records the assertion criteria; this is checkable).

**Cell-type and donor splits.** For any model consuming single-cell data, donor is a grouping variable and cells are not independent. For cross-cell-type generalization claims, hold out cell types, not cells. The scIB-style distinction between batch mixing and biology conservation (Ch. 12) applies here too: a split that removes donor effects may also remove the biology that differs between donors.

## Temporal splits

The honest protocol when labels accumulate over time: train on everything up to date $T$, test on what arrived after. This is what prospective use looks like, and it is consistently more pessimistic than any random or clustered split.

Two requirements that are easy to miss. The *pretraining* corpus cutoff must also precede $T$, or the sequence has been seen even if the label has not. And the evaluation must account for the fact that newly deposited entities are not a random sample — new PDB structures are biased toward what was hard or interesting, and new ClinVar entries toward genes under active study. CASP works because it is a true prospective evaluation on structures not yet released; its results are the reason CASP numbers and PDB-holdout numbers differ.

A related and under-reported problem: **standard benchmarking inflates gene-prioritization accuracy** because each system is tested with its current knowledge database against historical cases whose answers are already in that database (bioRxiv 10.64898/2026.11.24.768897). The same structure applies to any tool with a curated knowledge base.

## Cell line versus primary cell

A large share of perturbation data comes from immortalized cancer lines — HEK293, K562, HeLa, A549 (Ch. 7) — because they are the only systems that scale. They are aneuploid, mutationally altered, adapted to culture, and drifted between labs. Models trained on them transfer imperfectly to primary cells and worse to tissue:

- Cell lines have altered regulatory landscapes, so cis-regulatory models trained on them mispredict in primary cells.
- Essentiality in a cancer line reflects that line's genotype; DepMap dependencies are context-specific by design.
- Drug responses in 2D culture correlate only moderately with in vivo response, which is the standing reason for organoid and in vivo validation.

The evaluation implication: a claim of generalization requires a held-out *system*, not a held-out sample. Hold out a cell line, then a primary cell type, then a tissue, and report the degradation across that ladder rather than only the within-line number. For Tahoe-100M-scale resources (Ch. 13) this means holding out cell lines and compound scaffolds, not wells.

## Label quality

Splits control what the model has seen. Label quality bounds what any model can achieve.

**Noise ceiling.** The replicate correlation of the assay is the maximum achievable correlation. Reporting $r = 0.7$ against labels whose replicate correlation is 0.75 is near-perfect; against labels whose replicate correlation is 0.95 it is poor. Published benchmarks frequently omit this number, and it should be computed from the dataset's own replicates before any model is fit.

**Class imbalance and negative construction.** Many tasks have no true negatives, only unlabelled examples: non-binding sites, non-pathogenic variants, inactive compounds. Negatives are constructed, and the construction leaks. Random decoys differ from actives in trivial properties (molecular weight, charge, GC content), so the model learns the decoy-generation procedure. DUD-E's documented property bias is the canonical example in virtual screening; the same effect has been shown for antimicrobial peptide negative sets and for PPI negative pairs. Property-matched negatives, or a positive-unlabelled formulation, are the remedies.

**Annotation propagation.** A large fraction of database function annotations are computational, transferred from homologues by the same similarity the model exploits. Training on them and testing on them measures agreement with the transfer rule. UniProt's evidence codes distinguish experimental from inferred; GO's distinguish IEA (electronic) from experimental codes. Filter on them.

## A checklist that catches most of it

Before trusting any number on biological data:

1. State the unit of independence, and group by it. Not the row.
2. Cluster by homology at a stated threshold and split clusters. Report the threshold and the method.
3. Report the nearest-neighbour baseline and the compositional (k-mer, or physicochemical-property) baseline. A model that does not beat them has not been shown to work.
4. Fit every transform inside the fold, including feature selection, normalization and batch correction.
5. Check the pretraining cutoff against the test set's deposition dates.
6. Compute the assay's replicate correlation and quote performance against it.
7. Say how negatives were constructed and test whether a trivial property separates them.
8. Where generalization is claimed across systems, hold out the system.

Items 2 and 3 are where reported gains most often shrink, and on the benchmarks that have been audited a substantial share of the improvement claimed since release does not clear a no-model rule. The gains do not all vanish — real signal survives the controls on several task families — but which ones survive is not knowable from the published numbers alone. That is the useful thing to carry into the literature in the remaining Parts.
