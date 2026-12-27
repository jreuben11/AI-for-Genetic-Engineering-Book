# Chapter 384 - Repertoires and Antibody Representation

- [The Observed Antibody Space](#the-observed-antibody-space)
- [Antibody-specific language models](#antibody-specific-language-models)
- [Why general PLMs underperform on CDRs](#why-general-plms-underperform-on-cdrs)
- [Humanness scoring](#humanness-scoring)
- [Germline assignment](#germline-assignment)

## The Observed Antibody Space

OAS (Kovaltsuk et al., *J Immunol* 2018; Olsen et al., 2022) aggregates antibody repertoire sequencing studies into a cleaned, numbered, annotated resource: on the order of 10⁹ unpaired heavy or light chain sequences and, critically, a much smaller paired subset (paired OAS, on the order of 10⁵–10⁶ VH–VL pairs). Entries carry species, B-cell source, disease state, V/D/J assignment, IMGT numbering via ANARCI and redundancy counts.

Four properties of the data that determine what can be learned from it:

**Pairing is nearly absent.** Bulk repertoire sequencing destroys the VH–VL association. Paired data requires single-cell sequencing, which is three orders of magnitude smaller. Any model of the VH–VL interface, of light-chain-dependent CDR-H3 conformation, or of paired design is trained on the small subset.

**Clonal redundancy.** Repertoires are dominated by expanded clones; a naively deduplicated set still over-represents large clones' somatic variants. Training without clonal-family-aware weighting fits the expansion structure of a few donors.

**Donor and study confounding.** Sequences cluster by donor (germline allele usage differs between individuals) and by study (primer set, sequencing platform, error-correction protocol). A random split leaks donor identity, and a model can score well by recognizing a donor's allele signature.

**Functional labels are absent.** OAS records that a sequence was observed in a B cell. It does not record what it binds, with what affinity, or whether the B cell was ever selected for antigen. The majority of a naive repertoire binds nothing of interest. This is the fundamental limitation: OAS is a model of what repertoires look like, not of what works.

```python
import pandas as pd
from anarci import number

def clonal_cluster(df, v_col="v_call", j_col="j_call",
                   cdr3_col="cdr3_aa", identity=0.85):
    """Group into clonal families: same V and J gene, same CDR3 length,
    CDR3 identity above threshold. Required before any train/test split."""
    import numpy as np
    from itertools import combinations

    def v_gene(call):
        return str(call).split("*")[0]

    df = df.copy()
    df["_vg"] = df[v_col].map(v_gene)
    df["_jg"] = df[j_col].map(v_gene)
    df["_len"] = df[cdr3_col].str.len()
    df["clone_id"] = -1
    cid = 0
    for _, grp in df.groupby(["_vg", "_jg", "_len"]):
        seqs = grp[cdr3_col].tolist()
        idx = grp.index.tolist()
        parent = list(range(len(seqs)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in combinations(range(len(seqs)), 2):
            same = sum(x == y for x, y in zip(seqs[a], seqs[b])) / len(seqs[a])
            if same >= identity:
                parent[find(a)] = find(b)
        roots = {}
        for i, ix in enumerate(idx):
            r = find(i)
            if r not in roots:
                roots[r] = cid
                cid += 1
            df.loc[ix, "clone_id"] = roots[r]
    return df.drop(columns=["_vg", "_jg", "_len"])
```

Splitting by `clone_id` — and, where donor metadata exists, by donor — is the minimum honest evaluation protocol for any model trained on repertoire data.

## Antibody-specific language models

The models, with their distinguishing design choices:

| Model | Training data | Architecture | Note |
|---|---|---|---|
| AntiBERTy | ~558M natural antibody sequences | BERT, 26M params | first at scale; embeddings used by IgFold |
| AbLang / AbLang2 | OAS heavy and light | RoBERTa-style, separate H and L models | built for restoring residues missing from sequencing reads |
| IgLM | ~558M sequences | GPT-style, conditioned on species and chain type | generative; infilling of CDR spans |
| BALM / AntiBERTa2 | OAS | RoFormer-based | AntiBERTa2 extends to paired input |
| IgBert / IgT5 | paired OAS (~2M pairs) plus unpaired | BERT and T5, paired input | explicitly paired-chain models |
| p-IgGen | paired | generative, paired | paired generation with developability steering |

The recurring empirical finding is that antibody-specific pretraining helps on repertoire-level tasks (species classification, germline assignment, naive-versus-memory discrimination, restoration of missing residues) and helps less, or not at all, on binding prediction. The ABodyBuilder3 authors found that general protein language model embeddings (ProtT5) outperformed their own paired antibody models (IgT5, IgBert) for structure prediction, and attributed it to dataset contamination and overfitting during antibody-specific pretraining — the antibody models have seen the structural test set's sequences in their pretraining corpus.

## Why general PLMs underperform on CDRs

A protein language model learns $p(x_i \mid x_{\setminus i})$ from evolutionary covariation. That signal exists because homologous proteins share a fold and a function under selection, so positions co-vary in interpretable ways.

CDR-H3 is generated somatically by V(D)J recombination with exonuclease trimming and non-templated N-nucleotide addition, then diversified by somatic hypermutation. It has no evolutionary history. Its residues do not co-vary with the rest of the protein in the way a structural contact does, because the loop's conformation and composition are not constrained by the conserved framework.

Consequences, each observable:

- **Perplexity is high in CDR-H3 and low in framework.** The framework is nearly deterministic given the germline assignment; the model's apparent overall performance on antibodies is dominated by framework prediction. Reporting whole-sequence perplexity for an antibody model hides this entirely.
- **Masked-token recovery in CDR-H3 approaches the germline/positional prior.** A model that predicts the most common residue at each IMGT position within the length class performs close to a large PLM on CDR-H3, which is the right baseline to report and is almost never reported.
- **Contact prediction fails in CDR-H3** because the contacts are with the antigen, which is absent from the input.

```python
import numpy as np
import torch

@torch.no_grad()
def regional_perplexity(model, tokenizer, sequence, regions):
    """Pseudo-perplexity per region. Framework and CDR must be reported
    separately; the aggregate is dominated by framework."""
    ids = tokenizer(sequence, return_tensors="pt")["input_ids"]
    nll = {}
    for name, positions in regions.items():
        losses = []
        for p in positions:
            masked = ids.clone()
            masked[0, p + 1] = tokenizer.mask_token_id    # +1 for CLS
            logits = model(masked).logits[0, p + 1]
            logp = torch.log_softmax(logits, dim=-1)
            losses.append(-logp[ids[0, p + 1]].item())
        nll[name] = float(np.exp(np.mean(losses))) if losses else float("nan")
    return nll

def positional_prior_baseline(train_sequences_by_imgt_position, query, positions):
    """The baseline any CDR model must beat: most common residue at each
    IMGT position within the matched length class."""
    correct = 0
    for p in positions:
        counts = train_sequences_by_imgt_position.get(p, {})
        if not counts:
            continue
        pred = max(counts, key=counts.get)
        correct += (pred == query[p])
    return correct / max(len(positions), 1)
```

## Humanness scoring

Humanness estimates how closely a sequence resembles a human repertoire, as a proxy for anti-drug antibody risk (Ch. 403). The approaches:

**Germline identity.** Percent identity to the closest human germline V gene. Simple, widely used, and a poor proxy for immunogenicity because it weights framework identity heavily while ADA responses often target CDR-derived T-cell epitopes.

**Repertoire-based.** **OASis** (Prihoda et al., *mAbs* 2022, the BioPhi package) slides a 9-mer window along the sequence and asks what fraction of windows are found in human repertoires above a prevalence threshold, reporting an identity score and a percentile against therapeutic antibodies. The 9-mer window is chosen to match the peptide length presented by MHC class II, which gives the score a mechanistic rationale that germline identity lacks.

**Model-based.** Hu-mAb (random forests per V-gene family), AbLang/AntiBERTy perplexity, and region-isolated language models that score framework and CDR separately — the last addresses the problem that a single score conflates framework humanness, which is easy to fix by germlining, with CDR humanness, which cannot be changed without affecting binding.

```python
def oasis_identity(sequence: str, human_9mer_set: set, k: int = 9):
    """Fraction of k-mers present in human repertoires. The threshold used
    to build human_9mer_set (minimum number of donors in which the k-mer
    occurs) determines the stringency and must be reported."""
    mers = [sequence[i:i + k] for i in range(len(sequence) - k + 1)]
    if not mers:
        return None
    hits = sum(m in human_9mer_set for m in mers)
    return {"identity": hits / len(mers), "n_windows": len(mers),
            "non_human_windows": [m for m in mers if m not in human_9mer_set]}
```

The list of non-human windows is the actionable output: it localizes the liability to specific positions, which is what a germlining or deimmunization campaign needs. A scalar humanness score tells an engineer nothing about what to change.

Humanness is a weak predictor of clinical immunogenicity. Fully human antibodies elicit ADAs — adalimumab's ADA incidence in rheumatoid arthritis is substantial and clinically consequential — and humanized murine antibodies often do not. Humanness screens out the worst candidates and does not rank the rest, and the mechanistic determinants (T-cell epitope content, aggregation propensity, dose, route, immune status of the patient population) are covered in Ch. 403.

## Germline assignment

Assigning V, D and J genes underlies annotation, humanness, clonal clustering and any germline-conditioned model. IgBLAST and MiXCR are standard; the germline reference is IMGT/GENE-DB or, increasingly, OGRDB for inferred alleles.

Two issues with practical consequences:

**Allelic diversity is under-catalogued.** The IGH locus is highly polymorphic and structurally variable, with population-specific alleles absent from the reference. A sequence from an under-represented population is assigned to the nearest catalogued allele and accumulates spurious "somatic hypermutations" that are actually germline differences. Personalized germline inference (TIgGER, IgDiscover) addresses this when there is enough data per donor.

**D-gene assignment is unreliable.** The D segment is short (10–37 nt) and heavily trimmed, so for many sequences no D assignment is statistically supportable. Pipelines that report a D gene for every sequence are reporting noise, and downstream analyses conditioned on D usage inherit it.
