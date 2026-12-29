# Chapter 299 - Genetic Tools for Neural Circuits

- [Enhancers as the specificity layer](#enhancers-as-the-specificity-layer)
- [Reaching the CNS](#reaching-the-cns)
- [Designing actuators](#designing-actuators)
- [Designing sensors](#designing-sensors)
- [Chemogenetics](#chemogenetics)

Perturbing one cell type in a living brain requires three independent things to work: a vector that reaches the tissue, a regulatory element that restricts expression to the intended population, and a protein that reports or drives activity on the right timescale. Each has a computational design problem, and each is solved against a different oracle. The failure mode of the field is to validate each part against its own oracle and assume the combination works.

## Enhancers as the specificity layer

Cell-type-specific promoters that work in an AAV are rare, because most endogenous promoters are long and depend on chromatin context. Short distal enhancers are the practical substitute: 300–700 bp of sequence, within the ~4.7 kb AAV packaging budget alongside a minimal promoter and the payload.

Discovery starts from the cell-type taxonomy (Ch. 296) with matched single-cell ATAC-seq. For a target subclass, candidate enhancers are peaks accessible in that subclass and closed elsewhere, near a marker gene, with sequence conservation across species if cross-species use is intended (Ch. 557, Ch. 559). Sequence-to-epigenome models (Ch. 120, Ch. 124) are then used as oracles to rank candidates and to propose truncations and point mutations that sharpen predicted specificity.

```python
import numpy as np


def enhancer_specificity(counts, target_idx, pseudocount=1.0):
    """Rank candidate enhancers by cell-type-restricted accessibility.

    counts: (n_peaks, n_celltypes) pseudobulk ATAC fragment counts, one column
            per taxonomy node at the resolution the tool must discriminate.
    target_idx: column index of the intended cell type.

    Returns log2 enrichment over the best off-target type (not over the mean:
    an AAV expressing in one unintended subclass is off-target even if the
    average across subclasses looks clean), plus normalised Shannon entropy
    as a breadth measure.
    """
    cpm = (counts + pseudocount) / (counts + pseudocount).sum(axis=0) * 1e6
    tgt = cpm[:, target_idx]
    off = np.delete(cpm, target_idx, axis=1)
    enrich = np.log2(tgt / off.max(axis=1))

    p = cpm / cpm.sum(axis=1, keepdims=True)
    entropy = -(p * np.log(p)).sum(axis=1) / np.log(cpm.shape[1])
    return enrich, entropy


def packaging_budget(payload_bp, itr_bp=145, min_promoter_bp=250,
                     polya_bp=250, capacity_bp=4700):
    """Enhancer length available after fixed cassette elements.

    AAV packaging falls off sharply past ~4.7 kb of genome including both
    ITRs; exceeding it yields truncated, non-functional particles rather
    than a graded drop in titre.
    """
    fixed = 2 * itr_bp + min_promoter_bp + polya_bp + payload_bp
    return capacity_bp - fixed
```

The largest systematic effort of this kind built cortical cell-type access from mouse and human transcriptomic and epigenomic taxonomies, producing 15 transgenic driver lines, 2 reporter lines and more than 1,000 enhancer AAV vectors covering most cortical subclasses (*Cell* 188:3045–3064.e23, 2025). The scale is the result: enhancer specificity is not predictable well enough to design one vector per type, so the working method is to generate a thousand and screen them.

Two limits bound what the computational layer contributes. First, specificity is defined relative to the taxonomy, so an enhancer "specific" to a subclass is not specific to a transcriptomic cluster (Ch. 296), and a tool validated at subclass resolution cannot support a cluster-level claim. Second, the oracle and the target are categorically different: a sequence-to-epigenome model predicts accessibility in native chromatin, whereas an enhancer in an AAV sits on a largely non-chromatinized episome at high copy number, with no distance to its target gene and no competing elements. Predicted accessibility is a useful prior over which candidates to build, not a prediction of cassette activity.

## Reaching the CNS

Capsid engineering is covered in Ch. 431 and barrier crossing in Ch. 432; only the constraint it imposes here matters. Systemically delivered CNS-tropic capsids of the AAV-PHP.B/PHP.eB class made whole-brain transduction from a peripheral injection routine in mice, and in doing so made cell-type-specific enhancer AAVs useful without surgery. That tropism turned out to depend on a specific receptor interaction that is not conserved: the capsid's brain entry requires LY6A, which varies across mouse strains and is not functionally present in primates, so the phenotype does not transfer. This is the general shape of the problem — an engineered tropism is an interaction with one host protein, and a selection run in one species optimizes against that species' allele.

## Designing actuators

Microbial opsins are hard to engineer because the properties that matter trade off and are measured in different assays: membrane localization, photocurrent amplitude, kinetics, and spectral sensitivity. Structure-guided mutagenesis improves one at a time.

Bedbrook, Yang, Robinson, Mackey, Gradinaru and Arnold (*Nat. Methods* 16:1176–1184, 2019) treated it as a regression problem over a recombination library. Gaussian-process models on sequence and contact-map features — Matérn kernel, 20-fold cross-validated AUC 0.78 for the localization/function classifier and Pearson 0.77–0.89 for regressors on peak and steady-state photocurrent, green-light sensitivity and off-kinetics — were trained on 102 library variants plus 61 published channelrhodopsins for classification and 124 variants for regression. Of ~120,000 possible recombinants, 1,161 passed the predicted localization threshold; 28 were selected by regression and all 28 were functional and membrane-localized. The in-vivo payoff was ChRger2: after systemic rAAV-PHP.eB delivery, 9 of 9 recorded neurons fired to light in slice against 1 of 36 for ChR2(H134R), and 20 mW of 447 nm light through a thinned-skull cannula over M2 drove turning that ChR2(H134R) could not.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel


def recombination_features(variants, block_assignment, contacts=None):
    """One-hot block identity, optionally expanded by structural contacts.

    variants:         (n_variants, n_blocks) int, parent index per block.
    block_assignment: (n_residues,) int, which block each residue comes from.
    contacts:         (n_residues, n_residues) bool contact map; when given,
                      features include contacting block-pair identities, which
                      is what lets the model represent epistasis between
                      blocks that are distant in sequence but adjacent in 3D.
    """
    n_parents = int(variants.max()) + 1
    blocks = np.eye(n_parents)[variants].reshape(len(variants), -1)
    if contacts is None:
        return blocks

    pairs = {(block_assignment[i], block_assignment[j])
             for i in range(len(block_assignment))
             for j in range(i + 1, len(block_assignment))
             if contacts[i, j] and block_assignment[i] != block_assignment[j]}
    extra = np.zeros((len(variants), len(pairs) * n_parents * n_parents))
    for v, var in enumerate(variants):
        for k, (b1, b2) in enumerate(sorted(pairs)):
            idx = var[b1] * n_parents + var[b2]
            extra[v, k * n_parents * n_parents + idx] = 1.0
    return np.hstack([blocks, extra])


def fit_property_models(X_cls, y_functional, X_reg, y_property):
    """Two-stage screen: classify localization/function, then rank property.

    The classifier is the gate because a non-localized variant has no
    measurable photocurrent, so the regression training set is necessarily
    restricted to functional variants and extrapolates badly outside them.
    """
    kernel_c = ConstantKernel() * Matern(nu=2.5)
    clf = GaussianProcessClassifier(kernel=kernel_c).fit(X_cls, y_functional)

    kernel_r = ConstantKernel() * Matern(nu=2.5) + WhiteKernel()
    reg = GaussianProcessRegressor(kernel=kernel_r, normalize_y=True,
                                   n_restarts_optimizer=3).fit(X_reg, y_property)
    return clf, reg


def select_designs(clf, reg, X_candidates, p_functional=0.4, n_select=28):
    """Filter on predicted function, then take the top predicted property."""
    keep = np.flatnonzero(clf.predict_proba(X_candidates)[:, 1] >= p_functional)
    mu, _sd = reg.predict(X_candidates[keep], return_std=True)
    return keep[np.argsort(mu)[::-1][:n_select]]
```

What the model contributed is specific and worth naming: it predicted *protein-level* properties — does this chimera fold and reach the membrane, how large is its photocurrent — from a library whose structure it could represent. Those are the properties sequence models handle well. It did not predict what light intensity at depth would recruit which circuit, which is not a property a sequence model can represent.

## Designing sensors

The jGCaMP8 series shows where the bottleneck actually sits. Zhang, Rózsa, Liang, Looger and colleagues (*Nature* 615:884–891, 2023) reasoned that the calmodulin–peptide interface limits kinetics and that mutating the interface only trades speed against signal-to-noise. Rather than optimize that interface, they replaced the binding peptide: 29 peptides taken from calmodulin–peptide crystal structures were swapped for GCaMP6s's RS20, two were taken forward (from endothelial nitric oxide synthase and DAPK1), and linker libraries of ~4,000 and ~1,600 variants yielded 23 and 10 variants with both fast kinetics and high signal in purified protein. Crystallizing jGCaMP8.410.80 then guided site-saturation mutagenesis at 16 interface positions and 10 further calmodulin positions. Seven rounds of screening in cultured neurons covered 813 variants, of which 647 (~80%) showed detectable single-action-potential responses. jGCaMP8f reaches a single-spike half-rise of 6.6 ± 1.0 ms, more than threefold faster than jGCaMP7f, with in-vivo half-rise under 5 ms; jGCaMP8s roughly doubles jGCaMP7s's single-spike d′.

Note the ratio: tens of thousands of variants in purified protein, 813 in neurons. Neuronal screening is the throughput limit, and it is the only assay that measures the property the sensor is for. A model trained on purified-protein kinetics predicts the wrong thing; a model trained on neuronal responses has 813 examples. This is why sensor engineering remains structure-guided screening rather than learned design, and it is the gap that a cheaper neuronal assay — not a better model — would close. Voltage indicators and neurotransmitter sensors are harder still, since voltage reporting requires millisecond kinetics at low photon budget and neurotransmitter sensors must discriminate ligands that differ by one functional group.

## Chemogenetics

Chemogenetics is the option when the experiment cannot carry implanted hardware. The receptors, the timescale they impose, the clozapine-N-oxide back-metabolism problem that makes a receptor-free ligand control mandatory in every experiment, and the better agonists that answered it are covered in Ch. 199. The transferable point is that the design object is a receptor-ligand pair and the ligand half is a cheminformatics problem (Track C) rather than a protein-design one, so a circuit tool can be blocked by chemistry after the protein engineering has succeeded. Ligand-gated ion channel systems built from chimeric receptor binding domains and ion pores (Ch. 199) provide faster and ionically defined control at the cost of a larger cassette.

The cassette budget is where all of this collides. A cell-type-specific enhancer, a minimal promoter, a chemogenetic receptor and a fluorescent reporter do not fit in one AAV alongside two ITRs and a polyadenylation signal, which is why most tools ship as enhancer-plus-recombinase paired with a Cre-dependent effector, and why the specificity of the final experiment is the product of two vectors' specificities rather than either one's.
