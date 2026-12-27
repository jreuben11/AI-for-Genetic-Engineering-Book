# Chapter 161 - ADMET and Safety Prediction

- [The endpoints and what each assay measures](#the-endpoints-and-what-each-assay-measures)
  - [Absorption](#absorption)
  - [Distribution](#distribution)
  - [Metabolism](#metabolism)
  - [Excretion](#excretion)
  - [Toxicity](#toxicity)
- [Multi-task QSPR](#multi-task-qspr)
  - [Transfer learning across species and assay formats](#transfer-learning-across-species-and-assay-formats)
- [Benchmark reality](#benchmark-reality)
- [Calibration and the decision](#calibration-and-the-decision)
- [Beyond rule of five](#beyond-rule-of-five)
- [Expert systems and their continuing role](#expert-systems-and-their-continuing-role)
- [What to build](#what-to-build)

ADMET — absorption, distribution, metabolism, excretion, toxicity — is where most drug candidates die, and where computational prediction has the clearest economic argument: the endpoints are measured in assays costing $10$–$10^3$ per compound, there are decades of accumulated data, and a model that defers even a fraction of the measurements pays for itself. It is also where benchmark performance diverges most from deployed performance, because ADMET datasets are small, heterogeneous, and structurally clustered.

## The endpoints and what each assay measures

Knowing what the number is is prerequisite to modelling it.

### Absorption

- **Aqueous solubility (logS)**, reported as kinetic (DMSO stock diluted into buffer, measured by nephelometry — what HTS sees) or thermodynamic (solid in equilibrium with saturated solution, shake-flask). The two differ by up to two log units and correlate poorly; public datasets mix them. ESOL (1128 compounds) and AqSolDB (~10k, aggregated from nine sources with curation flags) are the standard training sets; FreeSolv (642 compounds) is hydration free energy, a different physical quantity with a computable reference.
- **Caco-2 permeability** ($P_{\text{app}}$, cm/s), a monolayer of a colorectal adenocarcinoma line expressing efflux transporters. Measures passive permeability confounded by efflux. **PAMPA** is cell-free and measures passive permeability alone. **MDCK-MDR1** isolates P-gp efflux via the efflux ratio.
- **Human intestinal absorption (HIA)** and **oral bioavailability ($F$)**, clinical-scale endpoints that integrate permeability, solubility, efflux and first-pass metabolism. $F$ is the hardest endpoint in the panel and the one where published $R^2$ figures should be treated with most suspicion.
- **P-glycoprotein substrate/inhibitor**, two different assays, routinely conflated in datasets.

### Distribution

- **Plasma protein binding (PPB)**, reported as fraction unbound $f_u$. Highly skewed: most drugs are 90–99.9% bound, so the informative quantity is $\log(f_u)$, and a model trained on percent bound optimizes the uninformative end.
- **Blood–brain barrier penetration**, either as a classification (BBBP dataset, ~2050 compounds) or as $\log \mathrm{BB}$, or properly as $K_{p,uu}$, the unbound brain-to-plasma ratio, which is the only one that predicts CNS exposure. BBBP's binary labels are derived from heterogeneous literature statements and the dataset is widely known to be noisy.
- **Volume of distribution at steady state ($V_{ss}$)**, a derived PK parameter.

### Metabolism

- **Microsomal and hepatocyte intrinsic clearance (CL$_{\text{int}}$)**, measured as substrate depletion half-life; the standard metabolic-stability readout. Species differences (human, rat, mouse, dog) are large and species-specific models are mandatory.
- **CYP inhibition** for 1A2, 2C9, 2C19, 2D6, 3A4 — large, clean, balanced datasets from PubChem bioassays, and consequently the endpoints where models look best.
- **CYP substrate identification** and **site of metabolism (SoM)**, the latter an atom-level prediction task that fingerprint models cannot express and GNNs can (Ch. 158).

### Excretion

- **Half-life ($t_{1/2}$)** and **total clearance**, both small noisy clinical datasets (hundreds of compounds) that no method predicts well.

### Toxicity

- **hERG** (K$_v$11.1) blockade, the cardiotoxicity flag that kills programmes. Patch-clamp IC₅₀, with a conventional 10 μM safety threshold; datasets mix manual and automated patch clamp, which differ systematically.
- **Hepatotoxicity (DILI)**, clinical-outcome labels derived from drug labels (DILIrank). Label definitions vary across datasets and the positive class conflates idiosyncratic and dose-dependent mechanisms, which have different structural determinants.
- **Ames mutagenicity**, a bacterial reverse-mutation assay with ~7000 compounds. Mechanistically interpretable (DNA-reactive functionality), well predicted, and a genuine success case for expert-rule systems (Derek Nexus) as much as for ML. Under ICH M7, an Ames prediction from two complementary models — one expert-rule, one statistical — plus expert review can substitute for testing of an impurity, which is the one regulatory-grade use of QSAR in the panel.
- **Tox21** (12 nuclear-receptor and stress-response assays, ~8k compounds) and **ToxCast** (~600 assays), the basis of most published toxicity benchmarks. These are *in vitro* pathway assays, not toxicity; a Tox21 AUROC is not a prediction of harm.
- **Carcinogenicity**, **reproductive toxicity**, **skin sensitization**, **acute oral LD₅₀**, each with its own regulatory context and alternative-methods framework.

## Multi-task QSPR

The endpoints share chemistry: solubility, permeability and protein binding all depend on lipophilicity and polar surface area; CYP inhibition across isoforms shares substrate recognition. Multi-task learning is therefore the natural formulation and is the regime where learned representations most clearly beat fingerprints (Ch. 158).

The engineering problem is a sparse, heterogeneous label matrix: compounds measured in 2 of 30 endpoints, mixing regression and classification, with wildly different dataset sizes (CYP3A4 inhibition has $10^4$ labels, half-life has $10^2$).

```python
import jax, jax.numpy as jnp
from flax import linen as nn

class MultiTaskADMET(nn.Module):
    """Shared encoder, per-task heads, masked heterogeneous loss."""
    n_reg: int
    n_clf: int
    hidden: int = 512

    @nn.compact
    def __call__(self, x, train: bool = True):
        h = x
        for _ in range(3):
            h = nn.gelu(nn.Dense(self.hidden)(h))
            h = nn.LayerNorm()(h)
            h = nn.Dropout(0.15, deterministic=not train)(h)
        return nn.Dense(self.n_reg)(h), nn.Dense(self.n_clf)(h)

def hetero_loss(reg_pred, clf_logits, reg_y, reg_m, clf_y, clf_m, task_w):
    """task_w: per-task weights, e.g. 1/sqrt(n_task), normalized."""
    se = jnp.where(reg_m, (reg_pred - reg_y) ** 2, 0.0)
    reg_per = se.sum(0) / jnp.maximum(reg_m.sum(0), 1)

    bce = jnp.where(clf_m, optax.sigmoid_binary_cross_entropy(clf_logits, clf_y), 0.0)
    clf_per = bce.sum(0) / jnp.maximum(clf_m.sum(0), 1)

    per_task = jnp.concatenate([reg_per, clf_per])
    return (per_task * task_w).sum() / task_w.sum()
```

Three practical requirements:

1. **Standardize each regression target** to zero mean and unit variance on the training split, or the loss is dominated by whichever endpoint has the largest units.
2. **Weight tasks sub-linearly in $n$** ($1/\sqrt{n}$ is the common choice) so the 30-compound endpoint contributes something and the 10,000-compound endpoint does not swamp the encoder.
3. **Watch for negative transfer.** Not all endpoint pairs help each other; CYP inhibition and clinical hepatotoxicity share little mechanism. Check per-task performance against single-task baselines and prune the task set when transfer is negative.

### Transfer learning across species and assay formats

The standard pattern: pretrain on the large species or assay (rat microsomal clearance, $10^4$ compounds), fine-tune on the small one (human hepatocyte, $10^3$). Similarly from kinetic to thermodynamic solubility, and from automated to manual patch clamp. The transfer works because the structural determinants are shared and the offset is systematic; it fails where the assay difference is mechanistic rather than calibration (Caco-2 to PAMPA, because efflux is present in one and absent in the other).

## Benchmark reality

ADMET model claims rest almost entirely on the Therapeutics Data Commons (TDC) ADMET group — 22 datasets with prescribed scaffold splits and a public leaderboard. Several 2026 analyses have audited it, and the findings should temper how leaderboard positions are read.

- A critical assessment of the TDC ADMET leaderboard benchmarking procedures found problems with reproducibility and robustness against data leakage (bioRxiv 10.64898/2026.02.26.708193). Leaderboard rank is not a measurement of prospective utility.
- Endpoint-specific selection of representation and hyperparameters for gradient-boosted models — i.e. choosing features per endpoint rather than applying one architecture to all 22 — is competitive with purpose-built architectures under the same protocol (Ark-ADMET, bioRxiv 10.64898/2026.10.28.761652 series). The implication is that much of the apparent architectural spread on the leaderboard is tuning.
- Task-dependent performance of GNNs versus pretrained models is the recurring finding: no single model class wins across the panel, and which wins per endpoint is not predictable from the endpoint's description (bioRxiv 10.64898/2026.10.26.761652).
- Leakage-aware re-evaluation of toxicity prediction shows benchmark performance overstates practical utility when structurally related compounds span the split (ToxLens, arXiv:2608.30472).

Deployment consequences:

- **Use a time split** where dates exist. Internal pharma ADMET models are validated prospectively on the next quarter's measurements, and that validation routinely shows a 0.1–0.2 drop in $R^2$ relative to a retrospective scaffold split.
- **Report error stratified by applicability domain** (Ch. 157), not a single aggregate.
- **Compare to the assay's own reproducibility.** Inter-laboratory variability for logS is ~0.5–0.7 log units and for microsomal clearance similar; a model with RMSE at the assay noise floor is as good as a repeat measurement, and no model can be better.

## Calibration and the decision

An ADMET model's output enters a go/no-go decision at a threshold — hERG IC₅₀ > 10 μM, solubility > 50 μM, clearance below a species-specific cut. The quantity that matters is therefore the probability of being on the right side of the threshold, calibrated, not the point prediction.

A study of calibrated uncertainty quantification across the 22 TDC ADMET datasets asked what is actually resolvable (arXiv:2611.09373) and found the answer is endpoint-dependent: for some endpoints uncertainty can be calibrated usefully, for others the data do not support resolving it at all. Conformal prediction under label shift is the formulation that survives the covariate change between a training library and a project's series (arXiv:2608.17678); the general machinery is Ch. 163.

The practical construction — a calibrated probability of clearing a threshold, which is the number a project team should receive:

```python
import numpy as np
from scipy.stats import norm

def p_clears(mu, sigma, threshold, direction="above"):
    """Calibrated probability of clearing a threshold under a Gaussian predictive.
    sigma must be calibrated (e.g. by conformal scaling on a held-out set)."""
    z = (threshold - mu) / np.maximum(sigma, 1e-6)
    return 1.0 - norm.cdf(z) if direction == "above" else norm.cdf(z)

def conformal_scale(resid_cal, sigma_cal, alpha=0.1):
    """Scalar multiplier making (1-alpha) prediction intervals exactly cover."""
    scores = np.abs(resid_cal) / np.maximum(sigma_cal, 1e-6)
    n = len(scores)
    q = np.quantile(scores, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")
    return q
```

## Beyond rule of five

PROTACs and molecular glues (Ch. 200), macrocycles, peptidomimetics and oligonucleotides (Ch. 204) sit outside the chemical space every public ADMET model was trained on. Molecular weight 800–1200 Da, 15–25 rotatable bonds, high TPSA, and cell permeability that depends on conformational chameleonicity — the ability to shield polar groups by intramolecular hydrogen bonding in a lipid environment — rather than on static descriptors.

What changes:

- **Descriptors fail.** TPSA computed on the 2D graph does not predict permeability for a molecule whose polar surface is conformationally hidden. The relevant quantities are 3D: solvent-accessible polar surface area averaged over a conformer ensemble in a low-dielectric environment, intramolecular hydrogen-bond counts, and the radius of gyration difference between polar and apolar ensembles. This is one of the clearest cases where 3D ensembles are mandatory (Ch. 160).
- **Transfer is weak.** A model trained on rule-of-five space extrapolates badly into bRo5; applicability-domain checks will correctly flag every degrader as out of domain, which is accurate and unhelpful.
- **The data are proprietary and scarce.** Public bRo5 ADMET datasets number in the hundreds. Published approaches therefore use transfer learning from small-molecule models with bRo5 fine-tuning, multi-task formulations that borrow strength across degrader series, and physics-based permeability modelling in place of QSAR.
- **The ternary complex changes the problem.** For a degrader, "ADMET" includes whether the molecule's permeability survives the linker required for cooperative ternary-complex formation, which is a joint optimization against potency rather than a separate filter.

## Expert systems and their continuing role

Knowledge-based alert systems — Derek Nexus, the OECD QSAR Toolbox, Leadscope — encode mechanistic structural alerts curated from toxicology. They are not competitive with ML on aggregate metrics and they are not trying to be. Their properties are different and complementary:

- Each prediction comes with a mechanistic rationale and a cited precedent, which a regulator will accept and a neural network's SHAP plot will not.
- Coverage is explicit: the system says "no alert fired" rather than extrapolating.
- The ICH M7 framework for mutagenic impurities specifies a complementary pair, one expert-rule and one statistical, with expert review of disagreements. This is the template for regulatory use of ADMET prediction generally, and it assumes the two model classes make different errors.

A production ADMET stack therefore runs both and surfaces the disagreements, rather than picking a winner.

## What to build

For a new project with internal data:

1. Multi-task GBDT on count ECFP + RDKit descriptors as the baseline, per endpoint and jointly.
2. Multi-task D-MPNN with descriptor concatenation (Ch. 158) as the learned alternative; expect it to win where endpoints are correlated and to tie elsewhere.
3. Conformal calibration per endpoint on a held-out temporal slice, with the applicability-domain error curve as the deployment contract.
4. Expert alerts for the genotoxicity and reactivity endpoints, run in parallel, never collapsed into the ML score.
5. Retraining on a fixed cadence with the time-split evaluation preserved, so that model drift is observable.

What not to build: a single "ADMET score" that aggregates endpoints into one number. The endpoints trade off against each other and the trade-off is project-specific; collapsing them hides the decision that the project team is paid to make. Multi-objective handling is Ch. 180.
