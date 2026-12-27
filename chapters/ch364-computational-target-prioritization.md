# Chapter 364 - Computational Target Prioritization

- [Problem formulation](#problem-formulation)
- [GATher and the graph-attention family](#gather-and-the-graph-attention-family)
- [Evidence aggregation platforms](#evidence-aggregation-platforms)
- [Multi-modal frameworks and benchmarks](#multi-modal-frameworks-and-benchmarks)
- [What AI contributes here](#what-ai-contributes-here)

Target prioritization is a ranking problem over ~20,000 protein-coding genes, conditioned on a disease, where the label is whether the target–indication pair eventually succeeds clinically. The label is rare, delayed by a decade, censored, and confounded with the decision to pursue the target in the first place. Every methodological difficulty in this field follows from that label.

## Problem formulation

Three framings, with different label semantics:

**Link prediction on a biomedical knowledge graph.** Nodes are genes, diseases, phenotypes, pathways, GO terms, drugs; edges are curated relationships. The task is to score unobserved gene–disease edges. Labels are existing curated associations. This measures recovery of curated knowledge, which is not the quantity of interest.

**Clinical outcome regression.** The label is the maximum clinical phase reached by a target–indication pair, stratified by termination reason (positive efficacy, unmet efficacy, adverse effects, operational/unknown). This is the quantity of interest, and it is only available for the few thousand pairs that entered development.

**Evidence aggregation.** No learning: combine per-datasource evidence scores into a ranking with fixed weights. The Open Targets association score is the canonical instance. It is a convenience ranking and makes no claim to calibration.

The second framing is the right one, and it suffers from a severe selection problem: the set of pairs with outcome labels is the set someone chose to develop, which was itself a function of the evidence a model now uses as features.

## GATher and the graph-attention family

GATher (Narganes-Carlón et al., Exscientia/Dundee, arXiv:2409.16327) is the clearest published instance of the clinical-outcome framing. Its design decisions are worth reading because each addresses a specific failure of the naive version.

**Graph.** 2,228,495 unique undirected relationships (4,456,990 directed edges) across 19,200 gene nodes, 28,005 disease nodes, 18,438 GO terms, 2,906 pathways and 1,874 drugs, assembled from MONDO, HPO, Gene Ontology, Reactome, KEGG, Pathway Commons, Pharmaprojects and Open Targets.

**Node features.** Engineered features concatenated with learnable embeddings: Human Protein Atlas single-cell expression across 81 cell types summarized by a Jensen–Shannon specificity score, gnomAD LOEUF, haploinsufficiency and triploinsufficiency scores from Collins et al., a common-essentiality flag from CRISPR screens, Morgan fingerprints for drugs, and text embeddings for disease descriptions.

**Architecture.** GATv3 replaces GATv2's LeakyReLU attention scoring with a scaled dot product and applies one attention layer per edge type, aggregated by cross-relation attention (`GATv3HeteroConv`). The motivation is heterophily: in biomedical graphs, two genes are similar when they connect to the same diseases and pathways, not when they connect to each other.

**Training.** Multi-task pre-training on edge-type prediction, then fine-tuning to regress maximum clinical phase per outcome class. Hard negative sampling at 1:15, deliberately drawing negatives from frequently studied genes and diseases, to stop the model from simply ranking by node degree.

**Evaluation.** Trained on data available before 2018-01-01, evaluated on clinical trial outcomes through 2024. ROC AUC 0.69 for unmet-efficacy failure and 0.79 for positive efficacy across any phase transition; 0.67 and 0.81 respectively for Phase 2→3. Precision for the top 200 targets entering trials by 2024 was 14.1%, an absolute improvement of 3.5 points over PWAS and 4.3 points over the Open Targets global association score.

Read those numbers carefully. A top-200 precision of 14.1% means 28 of 200 nominated targets entered a trial within six years — not that they succeeded. The 4.3-point gain over the Open Targets association score is the comparison that matters, and it is a gain on a task whose positive label is *entering development*, which is partly a measure of what the field found interesting. The efficacy AUCs are the more meaningful figures and are the ones computed on the small set of pairs that reached the clinic.

The temporal split is what distinguishes this work. Random edge splits on a biomedical knowledge graph leak catastrophically: curated associations are not independent, popular genes have high degree, and a 2024 association is often a restatement of a 2018 one. Recent benchmark audits — including work showing that evaluating each gene-prioritization system against its own latest knowledge database inflates accuracy estimates, and temporal knowledge-graph oracles that ask whether a model forecast a target–indication pair's first trial or had already memorized it — find that a substantial part of reported performance in this literature is memorization. Treat any target-prioritization result without a date-based holdout as uninformative.

## Evidence aggregation platforms

Open Targets remains the workhorse. The platform computes a per-datasource score and a weighted harmonic-sum overall score across ~20 sources. For target prioritization specifically it also exposes a "target prioritization" view with per-attribute flags (tissue specificity, essentiality, safety liabilities, tractability, chemical probe availability) that is more useful than the single association score, because it keeps the dimensions separate rather than collapsing them.

```python
import requests
import pandas as pd

GQL = "https://api.platform.opentargets.org/api/v4/graphql"

Q = """
query Prioritize($efoId: String!, $size: Int!) {
  disease(efoId: $efoId) {
    name
    associatedTargets(page: {index: 0, size: $size}) {
      count
      rows {
        score
        target {
          id
          approvedSymbol
          tractability { label modality value }
          constraint { constraints { constraintType upperBin6 } }
        }
        datatypeScores { id score }
      }
    }
  }
}
"""

def associated_targets(efo_id: str, size: int = 300) -> pd.DataFrame:
    r = requests.post(GQL, json={"query": Q,
                                "variables": {"efoId": efo_id, "size": size}},
                      timeout=120)
    r.raise_for_status()
    rows = r.json()["data"]["disease"]["associatedTargets"]["rows"]
    recs = []
    for row in rows:
        t = row["target"]
        dts = {d["id"]: d["score"] for d in row["datatypeScores"]}
        sm = any(x["value"] and x["modality"] == "SM" for x in t["tractability"])
        ab = any(x["value"] and x["modality"] == "AB" for x in t["tractability"])
        recs.append({
            "symbol": t["approvedSymbol"],
            "overall": row["score"],
            "genetic": dts.get("genetic_association", 0.0),
            "somatic": dts.get("somatic_mutation", 0.0),
            "literature": dts.get("literature", 0.0),
            "rna": dts.get("rna_expression", 0.0),
            "animal": dts.get("animal_model", 0.0),
            "sm_tractable": sm,
            "ab_tractable": ab,
        })
    return pd.DataFrame(recs)

df = associated_targets("EFO_0000685")   # rheumatoid arthritis

# The overall score is dominated by literature for well-studied genes.
# Re-rank on human evidence only, excluding literature, and require tractability.
df["human_evidence"] = df[["genetic", "somatic"]].max(axis=1)
novel = df[(df.literature < 0.3) & (df.human_evidence > 0.4) &
           (df.sm_tractable | df.ab_tractable)]
print(novel.sort_values("human_evidence", ascending=False).head(20).to_string(index=False))
```

The reranking in the last three lines is the point of the example. The overall score ranks TNF, IL6 and JAK1 at the top for rheumatoid arthritis — correct, and useless, because they are already drugged. Literature evidence is a measure of attention, and attention follows drug programmes, so any aggregate score that includes it will rank the already-pursued highest. Excluding literature and requiring tractability converts the same data into a list that might contain something actionable.

## Multi-modal frameworks and benchmarks

Disease-specific integration frameworks assemble multiple target-identification models per disease and evaluate them against a curated benchmark of known targets. The TargetPro framework and its accompanying TargetBench evaluation system (Advancing Target Discovery Through Disease-Specific Integration of Multi-Modal Target Identification Models, bioRxiv 2025.08.06.668866) are the representative case: multi-omics inputs, per-disease model selection, and a benchmark designed to make cross-method comparison possible. The benchmark matters more than any individual model, because the field's chronic problem is that each paper evaluates on its own curated positive set.

Three structural problems that no current benchmark fully solves:

1. **Positives are approved or clinical-stage targets**, so a model is rewarded for recovering the historical pipeline, including its biases toward kinases, GPCRs and secreted proteins.
2. **Negatives are unlabelled**, not negative. A gene with no development history may be a bad target or simply an unexplored one. Treating all unlabelled genes as negatives penalizes exactly the novel predictions the model is for.
3. **The outcome is not binary.** A target can succeed in one indication and fail in five. Collapsing to per-gene labels destroys the indication dependence that is most of the signal.

A defensible evaluation protocol: date-based split with all features frozen at the split date; positives are target–indication pairs with positive efficacy readouts after the split; negatives are pairs with unmet-efficacy terminations after the split (not unlabelled pairs); report precision at the top-$k$ the organization can actually pursue, typically $k \le 50$; and report the comparison against the degree-ranked and Open-Targets-score baselines, because both are strong.

## What AI contributes here

The defensible claim, and the one the better papers in this area make, is that machine learning is useful for *connecting heterogeneous evidence* — human genetics, multi-omics, perturbation screens, imaging, literature, clinical records, structure — into ranked, testable hypotheses, at a speed and breadth no human review achieves. Ranking 20,000 candidate proteins by aggregated evidence weight takes hours instead of months, and the ranking's top decile is enriched for targets that subsequently enter development.

The claim these methods do not support is that they discover targets. Every feature in a GATher-class model is downstream of a human genetic study, a CRISPR screen, an expression atlas or a paper. The model reweights existing evidence; it generates none. When a prioritization output is described as having "discovered" a target, the operative question is which experiment produced the evidence the model reweighted, and whether anything in the model's output would have been different had that experiment not been run.

The practical consequence for a programme: prioritization output is a hypothesis-generation step whose value is realized only if the downstream validation capacity exists to test its top candidates (Ch. 366). An organization that can run twenty CRISPR validation arms per year gains little from a ranking that is good at top-200 precision and has not been evaluated at top-20.
