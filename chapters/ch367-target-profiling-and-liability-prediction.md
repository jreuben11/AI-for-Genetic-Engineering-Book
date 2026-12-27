# Chapter 367 - Target Profiling and Liability Prediction

- [Two distinct problems](#two-distinct-problems)
- [Proteome-scale activity prediction](#proteome-scale-activity-prediction)
- [Experimental off-target panels](#experimental-off-target-panels)
- [Anti-target avoidance in practice](#anti-target-avoidance-in-practice)
- [Building the safety hypothesis alongside the efficacy hypothesis](#building-the-safety-hypothesis-alongside-the-efficacy-hypothesis)

The safety hypothesis is built from the same evidence as the efficacy hypothesis and is usually built later, which is why safety-driven attrition keeps appearing after large sums have been committed. This chapter covers predicting what else a molecule will hit, and what the consequences of hitting it are.

## Two distinct problems

**Target liability.** Consequences of modulating the intended target, in the intended way, in tissues other than the intended one. On-mechanism toxicity. Predictable from human genetics and expression atlases, before any molecule exists.

**Off-target liability.** Consequences of the molecule binding proteins other than the intended target. Off-mechanism toxicity. Predictable only from the molecule, and therefore not available at target-selection time.

Target liability is the more valuable prediction because it arrives earlier and cannot be engineered away by chemistry. The evidence sources:

- **Human LOF phenotypes.** Homozygous and heterozygous LOF carriers from gnomAD, Genebass PheWAS, FinnGen and DECIPHER. A target whose heterozygous LOF causes a Mendelian disorder carries an on-mechanism risk at partial inhibition.
- **Essentiality.** DepMap common essentials and, more relevantly for whole-organism toxicity, mouse knockout lethality from IMPC/MGI. Embryonic lethality does not preclude an adult drug, but it raises the question of which adult tissue retains the dependency.
- **Expression.** Target protein abundance in heart, liver, kidney, CNS and haematopoietic compartments, measured rather than inferred — bulk RNA in GTEx is a poor proxy for protein in a specific cell type, and Human Protein Atlas immunohistochemistry has its own antibody-specificity problems. Single-cell atlases give cell-type resolution at the cost of dropout.
- **Family anti-targets.** Paralogues with distinct, safety-relevant functions, whose binding sites resemble the target's. The sequence identity at the binding site, not over the whole protein, is the quantity that predicts cross-reactivity.

## Proteome-scale activity prediction

Predicting a molecule's activity across hundreds of human targets converts off-target liability from a late empirical finding into an early computational filter. The approach is one model per target, trained on the public bioactivity record, applied to candidate structures.

**ProfhEX** (Beccari and co-workers) is the representative open platform: a suite of QSAR models covering hundreds of human targets grouped into pharmacologically coherent families (GPCRs, kinases, proteases, nuclear receptors, ion channels, transporters, epigenetic readers/writers/erasers), each trained on ChEMBL bioactivity with applicability-domain estimation. The architecture is unremarkable — the value is coverage, curation and a per-prediction confidence derived from distance to the training set.

Related resources: the Chemical Probes Portal and Open Targets for curated annotations; PIDGIN and SEA (Similarity Ensemble Approach) for ligand-set-similarity-based target prediction; SwissTargetPrediction; and the Polypharmacology Browser. All are ligand-based and inherit the sampling bias of ChEMBL: kinases and GPCRs are dense, everything else is sparse, and a "no predicted activity" result for a target with 40 recorded ligands is uninformative.

A minimal reimplementation, to make the applicability-domain point concrete:

```python
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def fp_array(smiles_list):
    arrs, keep = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = MORGAN.GetFingerprint(mol)
        a = np.zeros(2048, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, a)
        arrs.append(a)
        keep.append(i)
    return np.vstack(arrs), keep

class TargetModel:
    """Per-target activity classifier with a Tanimoto applicability domain."""

    def __init__(self, ad_threshold=0.35):
        self.clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                          class_weight="balanced", n_jobs=-1,
                                          random_state=0)
        self.ad_threshold = ad_threshold

    def fit(self, smiles, active, scaffold_groups):
        X, keep = fp_array(smiles)
        y = np.asarray(active)[keep]
        g = np.asarray(scaffold_groups)[keep]
        # scaffold-grouped CV is the only honest estimate here
        cv = GroupKFold(n_splits=5)
        self.cv_auc_ = []
        from sklearn.metrics import roc_auc_score
        for tr, te in cv.split(X, y, g):
            m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                       class_weight="balanced", n_jobs=-1,
                                       random_state=0).fit(X[tr], y[tr])
            if len(np.unique(y[te])) == 2:
                self.cv_auc_.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        self.clf.fit(X, y)
        self.train_fps_ = X
        return self

    def predict(self, smiles):
        X, keep = fp_array(smiles)
        p = self.clf.predict_proba(X)[:, 1]
        # max Tanimoto to any training compound, from bit vectors
        inter = X @ self.train_fps_.T
        sizes = X.sum(1)[:, None] + self.train_fps_.sum(1)[None, :]
        sim = inter / np.maximum(sizes - inter, 1)
        in_domain = sim.max(axis=1) >= self.ad_threshold
        return p, in_domain, keep
```

Scaffold-grouped cross-validation, not random splits, and an explicit in-domain flag. A per-target model reporting AUC 0.95 under random splits and 0.70 under scaffold splits is the normal result, and the second number is the one that transfers to a new chemotype. Predictions outside the applicability domain should be reported as absent, not as negative — the distinction matters because a safety review treats "no predicted hERG activity" and "cannot predict hERG activity for this chemotype" very differently.

## Experimental off-target panels

Computational prediction triages; panels decide. The standard tiers:

- **Secondary pharmacology panel.** 44–87 targets selected for known clinical adverse-event associations, assembled from the Bowes et al. (2012) minimal panel and its successors; covers aminergic GPCRs, ion channels (hERG, Naᵥ1.5, Caᵥ1.2), nuclear receptors, transporters and a handful of enzymes and kinases. Run at a single concentration (usually 10 μM) with follow-up dose–response on hits.
- **Kinome profiling.** KINOMEscan-type competition binding or activity panels across 400+ kinases, reported as percent control or $K_d$. Selectivity is summarized by the selectivity score $S(x) = N_{\text{hits at }x} / N_{\text{tested}}$ or by the Gini coefficient of the affinity distribution.
- **Chemoproteomics.** Unbiased, in cells or lysate, at the proteome scale. Thermal proteome profiling (CETSA/TPP) detects ligand-induced thermal stabilization; activity-based protein profiling with a competitive probe maps covalent and active-site engagement; photoaffinity labelling handles reversible binders. These find targets the panels do not include, which is their point — and they are biased toward abundant, soluble proteins.

## Anti-target avoidance in practice

The most consequential anti-targets are structural: hERG, where an unusually large, hydrophobic, aromatic-rich inner cavity accommodates a very broad range of basic lipophilic amines (Ch. 406); the aminergic GPCRs, where an aspartate in TM3 binds any protonated amine at the right distance from an aromatic cage; and the ATP sites of off-pathway kinases.

Avoidance is structural and physicochemical, not predictive. For hERG the operative levers are reducing basicity (lowering pKₐ below ~8 reduces the cationic fraction at pH 7.4), reducing lipophilicity (cLogP below ~3), and adding an acidic group or a zwitterionic motif. For aminergic GPCRs, removing or masking the basic centre. For kinase selectivity, exploiting gatekeeper differences and non-conserved back-pocket residues. These are design constraints that belong in the multiparameter objective from the start (Ch. 381), not filters applied to a finished series.

## Building the safety hypothesis alongside the efficacy hypothesis

The practical recommendation is a parallel document, written at nomination, containing:

1. **On-mechanism risk.** Human LOF phenotypes with carrier counts; mouse KO phenotype; expression in the five organ systems that produce most attrition; and the specific organ toxicity each would predict.
2. **Therapeutic index hypothesis.** The ratio between the exposure required for the efficacy hypothesis and the exposure at which the predicted on-mechanism toxicity appears, with the biomarker that would detect the latter first.
3. **Anti-target list.** Family members and structurally similar sites to be counter-screened, each with the clinical consequence named.
4. **Modality-specific risks.** Immunogenicity for biologics (Ch. 403); hepatic accumulation and complement activation for oligonucleotides; cytokine release for T-cell engagers; insertional mutagenesis and off-target editing for gene therapies.
5. **What would be seen first.** For each predicted toxicity, the earliest assay or species in which it would appear, and whether that assay is on the current plan. A predicted toxicity with no corresponding planned assay is an unmanaged risk regardless of how confidently it was predicted.

Item 5 is the discriminating one. Safety predictions are abundant and cheap; the organizational failure is that they are generated, filed, and not converted into experiments.
