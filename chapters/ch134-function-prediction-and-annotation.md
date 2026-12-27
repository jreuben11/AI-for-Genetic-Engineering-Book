# Chapter 134 - Function Prediction and Annotation

- [The unannotated fraction](#the-unannotated-fraction)
- [What "function" means, operationally](#what-function-means-operationally)
- [Sequence-based methods](#sequence-based-methods)
- [Structure-based methods](#structure-based-methods)
- [Remote homology detection](#remote-homology-detection)
- [Annotating designed proteins](#annotating-designed-proteins)

## The unannotated fraction

UniProtKB contains hundreds of millions of sequences; UniProtKB/Swiss-Prot, the manually reviewed subset, contains roughly 570,000. Everything else carries annotation transferred by automated homology inference, and a substantial fraction — larger in metagenomic data than in genomic — has no informative annotation at all. Metagenomic protein catalogues contain tens of millions of families with no characterised member.

The engineering motivation is direct. A designed enzyme needs a starting scaffold with the right chemistry; a biosynthetic pathway needs an enzyme for a specific step (Ch. 450); a metagenomic survey for a novel thermostable polymerase needs to identify candidates among sequences nobody has studied. All three are function prediction problems where homology to a characterised protein is weak or absent.

## What "function" means, operationally

Three controlled vocabularies carry most computational work.

**Enzyme Commission numbers** classify reactions in a four-level hierarchy (class.subclass.sub-subclass.serial), where the first three levels describe chemistry and the fourth identifies a specific reaction. EC prediction is a hierarchical classification problem with extreme class imbalance and a long tail of singleton classes.

**Gene Ontology terms** form three DAGs — molecular function, biological process, cellular component — with ~50,000 terms. Predictions must respect the DAG's true-path rule: predicting a child term entails predicting all its ancestors. GO prediction is evaluated by the CAFA challenges, whose protein-centric $F_{\max}$ and semantic-distance metrics account for the hierarchy and for information content, since predicting "catalytic activity" is nearly free and predicting a specific transferase activity is not.

**Pfam and InterPro** families are defined by profile HMMs over domains, giving architecture-level rather than activity-level annotation. Domain architecture is often what a designer actually needs, and it is the most reliable of the three to predict.

A persistent evaluation trap follows from all three being annotation-derived: homologs of the test protein carry the same labels and sit in the training set, so a model recovering those labels may be doing homology transfer. Any reported number must come with a sequence-identity-stratified breakdown, and the interesting column is the one below 30% identity (Ch. 14, Ch. 122).

## Sequence-based methods

**Homology transfer** remains the baseline and is not easily beaten within its range. BLAST or DIAMOND against Swiss-Prot and transfer the top hit's annotation (Ch. 21); profile methods (HMMER, HH-suite) extend into the twilight zone. The failure mode is systematic rather than random: paralogs with diverged function, promiscuous enzymes, and multi-domain proteins where the aligned domain is not the functional one all transfer the wrong label confidently.

**Embedding nearest-neighbour.** Mean-pooled pLM embeddings place functionally related proteins near one another even at low sequence identity, so $k$-NN in embedding space extends homology transfer beyond alignment's reach. This is the cheapest method that beats BLAST in the remote regime and should be the first thing tried.

**Supervised classifiers.** ProteInfer (Sanderson et al., *eLife* 2023) trains dilated CNNs directly on sequence for EC and GO. Heads on pLM embeddings do the same more cheaply. Both face the long-tail problem: a classifier with a fixed output layer cannot predict a class absent from training, which excludes exactly the novel chemistry a designer may be looking for.

**Contrastive formulations.** CLEAN (Yu et al., *Science* 2023) reframes EC prediction as metric learning: train an embedding in which proteins sharing an EC number are close, then assign a query by distance to class centroids. Two advantages follow. A new EC class is added by computing its centroid from a few examples rather than by retraining, and the distance to the nearest centroid is a usable confidence and abstention signal — a classifier with softmax outputs always names a class, while a metric model can report that the query is far from everything it knows. CLEAN reported improved precision over prior EC predictors on under-annotated and mislabelled cases, including corrections to existing database annotations.

```python
import numpy as np

class CentroidAnnotator:
    """Metric-space annotation with abstention. The distance threshold is the whole
    point: a softmax classifier cannot say 'this is something new'."""

    def fit(self, embeddings: np.ndarray, labels: list[str]):
        self.labels = sorted(set(labels))
        idx = {l: i for i, l in enumerate(self.labels)}
        C = np.zeros((len(self.labels), embeddings.shape[1]), dtype=np.float32)
        n = np.zeros(len(self.labels))
        for e, l in zip(embeddings, labels):
            C[idx[l]] += e; n[idx[l]] += 1
        self.centroids = C / n[:, None]
        # Calibrate: the distribution of within-class distances sets the novelty cutoff.
        d = self._dist(embeddings)
        own = d[np.arange(len(labels)), [idx[l] for l in labels]]
        self.threshold = float(np.quantile(own, 0.95))
        return self

    def _dist(self, E):
        return np.linalg.norm(E[:, None] - self.centroids[None], axis=-1)

    def predict(self, E, k=3):
        d = self._dist(E)
        out = []
        for row in d:
            order = np.argsort(row)[:k]
            top = [(self.labels[i], float(row[i])) for i in order]
            out.append({"calls": top, "novel": row[order[0]] > self.threshold})
        return out
```

## Structure-based methods

Structure is conserved beyond sequence, so structural comparison reaches further into the twilight zone than any sequence method. Two developments made this practical at database scale.

**Structural search at sequence speed.** Foldseek (van Kempen et al., *Nat. Biotechnol.* 2024) encodes tertiary interactions into a discrete "3Di" structural alphabet — one letter per residue describing its geometric relationship to its nearest neighbour in space — so structure comparison becomes sequence alignment over a 20-letter alphabet and inherits every fast sequence-search algorithm. The speedup over TM-align-class structural aligners is several orders of magnitude, which converts all-against-all comparison of the AlphaFold Database from infeasible to routine. The same discretisation idea reappears as ESM3's structure tokens (Ch. 131), from a different motivation.

**Predicted structures everywhere.** The AlphaFold Protein Structure Database (>200M) and the ESM Metagenomic Atlas (~617M) mean a structure exists for almost any query, so structure-based annotation is no longer gated on experimental structure determination.

**Structure-aware classifiers.** DeepFRI (Gligorijevic et al., *Nat. Commun.* 2021) combines a pLM sequence representation with a graph convolutional network over the contact map, predicting GO terms and localising them to residues via gradient-based attribution — giving a candidate active site alongside the functional call, which is directly useful for design (Ch. 141).

Structure-based transfer has its own failure mode, and it is the mirror of sequence-based transfer's. The TIM barrel, the Rossmann fold and the $\alpha/\beta$ hydrolase fold each host dozens of unrelated activities. Structural similarity establishes fold homology; it does not establish functional identity. The discriminating evidence is local — the identity and geometry of catalytic residues, the shape and electrostatics of the pocket — not global fold similarity, which is why active-site template matching remains valuable alongside global structural search.

## Remote homology detection

Posed as a retrieval problem rather than a classification problem: given a query, return structurally or functionally related proteins regardless of sequence identity. Embedding methods (TM-Vec, Hamamsy et al., *Nat. Biotechnol.* 2024, and similar) train on structural similarity labels so that embedding distance approximates TM-score, allowing structural-similarity search without structures — useful when the query is a sequence and computing its structure is too slow.

Benchmarks are built on SCOP or CATH with held-out superfamilies and folds, and the stratification is the result: performance at the family level is easy, at the superfamily level moderate, at the fold level hard. Reporting a single aggregate across all three conceals the only interesting number.

## Annotating designed proteins

For a de novo designed protein the question inverts: not "what does this do" but "does anything in the database resemble it", with two uses.

*Novelty verification.* A design claimed to be novel must be checked against the training corpus by alignment, not by model likelihood, because a memorised natural sequence scores as highly likely and a novelty metric based on likelihood will not catch it (Ch. 122, Ch. 154). The esmGFP campaign's 58% identity to tagRFP is exactly this measurement (Ch. 131).

*Unintended function screening.* A designed protein resembling a toxin, a virulence factor or a known allergen is a biosecurity and safety concern regardless of intent, and sequence and structure search against the relevant databases is a standard pre-synthesis gate (Ch. 500, Ch. 501). Post-hoc detection of AI-generated proteins from sequence alone (arXiv:2612.38435) is an emerging capability on the other side of the same problem.

```python
import subprocess, json, tempfile, os

def novelty_screen(seq: str, name: str, dbs: dict[str, str], threads=8):
    """Alignment-based novelty and hazard screening. Likelihood-based novelty metrics
    do not detect memorised training sequences; alignment does."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "q.fasta")
        open(fa, "w").write(f">{name}\n{seq}\n")
        report = {}
        for label, db in dbs.items():
            out = os.path.join(td, f"{label}.m8")
            subprocess.run(["mmseqs", "easy-search", fa, db, out, os.path.join(td, "tmp"),
                            "--threads", str(threads), "-s", "7.5",
                            "--format-output", "target,pident,alnlen,evalue,bits"],
                           check=True, stdout=subprocess.DEVNULL)
            rows = [l.split("\t") for l in open(out).read().splitlines()]
            report[label] = [{"target": r[0], "pident": float(r[1]),
                              "alnlen": int(r[2]), "evalue": float(r[3])}
                             for r in rows[:10]]
    return report

# dbs = {"training_corpus": ..., "uniref50": ..., "select_agents": ..., "allergens": ...}
```

Sensitivity settings matter here more than anywhere else in this book: a default-sensitivity search will miss a remote match to a hazard, so `-s 7.5` with profile iterations is the appropriate setting for a screen whose false negatives are the costly error.
