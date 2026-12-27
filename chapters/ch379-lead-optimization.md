# Chapter 379 - Lead Optimization

- [Matched molecular pairs](#matched-molecular-pairs)
- [Free–Wilson and QSAR in practice](#freewilson-and-qsar-in-practice)
- [Scaffold hopping and bioisosterism](#scaffold-hopping-and-bioisosterism)
- [Property-based design](#property-based-design)
- [The medicinal chemist's actual objective function](#the-medicinal-chemists-actual-objective-function)

Lead optimization is a constrained multi-objective search in which each evaluation costs one to four weeks of synthesis plus assay time, the objective is a dozen correlated properties, and the search space is the analogues a chemist can make. The methods below are the ones that survive contact with that regime.

## Matched molecular pairs

A matched molecular pair is two molecules differing by a single, well-defined structural transformation. The MMP analysis aggregates the property change over all pairs sharing a transformation, giving an empirical distribution of effects for that substitution.

$$\Delta P_T = \{ P(B) - P(A) : (A, B) \text{ differ by transformation } T \}$$

The value is that it converts the chemist's intuition — "adding fluorine ortho to the metabolic soft spot usually improves stability" — into a distribution with a median, a spread, and a sample size. The spread is usually the surprise: most transformations have median effects near zero on potency with a standard deviation of half a log unit or more, meaning the transformation is not additive and context dominates.

Fragmentation follows Hussain and Rea: cut 1–3 acyclic single bonds not in rings, index by the constant part (the context), and pair variable parts.

```python
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import rdMMPA
import numpy as np

def mmp_index(smiles_list, max_cuts=1):
    """Index molecules by (context, fragment) for single-cut MMPs."""
    index = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for core, chains in rdMMPA.FragmentMol(mol, maxCuts=max_cuts,
                                               resultsAsMols=False):
            if core:                       # single cut: core empty, chains has both
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            a, b = parts
            index[a].append((i, b))
            index[b].append((i, a))
    return index

def transformation_effects(smiles_list, prop, index, min_pairs=5):
    """prop: array of a property (e.g. pIC50). Returns per-transformation stats."""
    deltas = defaultdict(list)
    for context, members in index.items():
        for j in range(len(members)):
            for k in range(j + 1, len(members)):
                (i1, f1), (i2, f2) = members[j], members[k]
                if f1 == f2:
                    continue
                d = prop[i2] - prop[i1]
                deltas[(f1, f2)].append(d)
                deltas[(f2, f1)].append(-d)
    out = {}
    for t, ds in deltas.items():
        if len(ds) >= min_pairs:
            ds = np.asarray(ds)
            out[t] = {"n": len(ds), "median": float(np.median(ds)),
                      "sd": float(ds.std(ddof=1)),
                      "q25": float(np.percentile(ds, 25)),
                      "q75": float(np.percentile(ds, 75))}
    return out
```

Report the interquartile range alongside the median. A transformation with median +0.4 log and IQR spanning −0.6 to +1.3 is not a reliable potency improvement; it is a coin flip with a favourable bias.

## Free–Wilson and QSAR in practice

**Free–Wilson** decomposes activity into additive substituent contributions on a fixed scaffold:

$$\mathrm{pIC}_{50} = \mu + \sum_{p} \sum_{s} a_{ps} x_{ps}$$

with $x_{ps}=1$ when substituent $s$ occupies position $p$. It is a linear model on one-hot substituent indicators, fitted by least squares or ridge. Its appeal within a series is that it is interpretable, requires no descriptors, and directly answers "which substituent at R2 is best, averaged over R1". Its limitation is that it cannot extrapolate to unseen substituents and cannot represent interaction between positions — which is exactly what makes activity cliffs.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

def free_wilson(df, position_cols, activity_col="pIC50", alphas=np.logspace(-2, 2, 30)):
    """df: one row per analogue; position_cols hold substituent labels."""
    X = pd.get_dummies(df[position_cols], drop_first=False).astype(float)
    y = df[activity_col].to_numpy(dtype=float)
    model = RidgeCV(alphas=alphas).fit(X, y)
    contrib = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False)
    # Residuals locate the interactions the additive model cannot express.
    resid = pd.Series(y - model.predict(X), index=df.index)
    return {"intercept": float(model.intercept_), "contributions": contrib,
            "residuals": resid, "alpha": float(model.alpha_),
            "r2": float(model.score(X, y))}
```

The residuals are the useful output. A large positive residual identifies a substituent combination that is better than the sum of its parts — a cooperative interaction worth understanding structurally.

**QSAR** on descriptors or fingerprints generalizes beyond a single scaffold at the cost of interpretability. Practical constraints that determine whether a QSAR model helps:

- **Applicability domain.** A model's prediction outside the training chemotype distribution is unreliable, and the single most common failure is applying a model trained on one series to a new scaffold. Report the distance to the training set with every prediction (Ch. 367).
- **Scaffold-based splits.** Random splits on congeneric data inflate performance; the model memorizes the scaffold and predicts the substituent offset. Report scaffold-split performance.
- **Assay consistency.** Merging IC₅₀ values across assays, laboratories and substrate concentrations introduces between-assay variance of the same magnitude as the effects being modelled, which the model then attributes to structure (Ch. 15). The measured reproducibility ceiling on pooled public potency data, and the RMSE below which a reported result is evidence of leakage rather than accuracy, are in Ch. 157.
- **The dynamic-range problem.** Lead optimization operates on a series spanning perhaps 2 log units of potency, where a global model trained on ChEMBL's 8 log units looks excellent by $R^2$ and is uninformative within the series. Evaluate on the within-series variance, not the global variance.

## Scaffold hopping and bioisosterism

**Scaffold hopping** replaces the core while preserving the pharmacophore arrangement. Motivations: escaping IP, fixing a liability intrinsic to the core (metabolic lability, hERG, poor solubility), improving ligand efficiency, and selectivity. Computational approaches: shape and electrostatic similarity (ROCS, with Tanimoto-combo scores), pharmacophore fingerprints, fragment replacement in a bound structure (BROOD, SPARK), and generative models conditioned on a shape, pharmacophore or exit-vector constraint (Ch. 177). Overlay-based shape matching is pre-generative and still competitive here, for the simple reason that the objective of a scaffold hop *is* 3D similarity under a fixed decoration, which is what the overlay scores directly.

**Bioisosteric replacement** substitutes a functional group for one with similar properties. Classical (carboxylic acid → tetrazole, acylsulfonamide, oxadiazolone; amide → oxadiazole, triazole) and non-classical (phenyl → bicyclo[1.1.1]pentane, cubane, or a spiro-fused azetidine). The BCP-for-phenyl replacement is the most consequential recent addition: it reduces lipophilicity, improves solubility and metabolic stability, and removes the planar aromatic that often drives hERG and CYP inhibition, at the cost of difficult synthesis.

Curated and data-mined replacement tables — BIOSTER, SwissBioisostere — formalize the practice. They are reliable and limited in exactly the same way: they contain what has been tried, so a table lookup will never propose the replacement that has not been made. Data-driven bioisostere mining extends them using the MMP machinery above with property filters: find transformations whose median potency effect is near zero and whose median effect on the liability being fixed is favourable. This is a search over the MMP table rather than a model, and it inherits the MMP table's context-dependence — a replacement that is neutral on potency across 200 pairs can still cost a log unit in this series.

## Property-based design

The lipophilicity-related metrics that constrain the series:

$$\mathrm{LE} = \frac{1.37 \cdot \mathrm{pIC}_{50}}{N_{\text{heavy}}}, \qquad
\mathrm{LLE} = \mathrm{pIC}_{50} - \mathrm{cLogP}, \qquad
\mathrm{LELP} = \frac{\mathrm{cLogP}}{\mathrm{LE}}$$

LE is a per-heavy-atom binding free energy — $-\Delta G / N_{\text{heavy}}$ in kcal mol⁻¹, with the 1.37 factor converting $\mathrm{pIC}_{50}$ — so its denominator biases it against large ligands even where the target requires the size, and LE above ~0.3 is the conventional target for a lead. Both LE and LLE inherit cLogP's unreliability.

LLE (ligand-lipophilicity efficiency, also LipE) is the one to track across a campaign. Potency bought by adding lipophilicity does not improve LLE and typically degrades solubility, metabolic stability, promiscuity and hERG simultaneously. Approved oral drugs cluster at LLE ≥ 5; a series whose potency gains come entirely from cLogP has a flat LLE trajectory and is not improving.

```python
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

def efficiency_metrics(smiles: str, pIC50: float):
    mol = Chem.MolFromSmiles(smiles)
    n_heavy = mol.GetNumHeavyAtoms()
    clogp = Crippen.MolLogP(mol)
    le = 1.37 * pIC50 / n_heavy
    return {
        "heavy_atoms": n_heavy,
        "mw": Descriptors.MolWt(mol),
        "clogp": clogp,
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "rotb": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "LE": le,
        "LLE": pIC50 - clogp,
        "LELP": clogp / le if le else np.nan,
    }

def campaign_trajectory(df):
    """Is potency being bought with lipophilicity? Regress LLE on time."""
    import statsmodels.api as sm
    X = sm.add_constant(df["synthesis_week"].to_numpy(dtype=float))
    fit = sm.OLS(df["LLE"].to_numpy(dtype=float), X).fit()
    return {"lle_slope_per_week": float(fit.params[1]), "p": float(fit.pvalues[1])}
```

A programme should be able to show a positive LLE slope. A rising potency curve with a flat LLE curve is a programme adding grease, and the ADME failures arrive in six months.

## The medicinal chemist's actual objective function

The formal MPO scores of Ch. 381 omit several terms that govern real decisions:

- **Synthetic accessibility from the current intermediate.** Not absolute synthesizability but the number of steps from material already in the fridge. A design three steps from a late intermediate beats an equipotent design requiring a new route, and this term dominates cycle time.
- **Information value.** A compound designed to test whether a specific interaction matters is worth making even if its predicted score is mediocre. Optimization-only design produces series that improve monotonically and reveal nothing about why.
- **Series diversification.** Carrying two or three chemically distinct series against the risk that one fails on a property not yet measured.
- **Analogue-ability.** Whether the design sits on a route that permits rapid analogue generation. A single compound at the end of a 14-step linear sequence is a dead end regardless of its properties.
- **IP position.** Freedom to operate and the breadth of the composition-of-matter claim available.
- **Crystallinity and salt form.** An oil that cannot be crystallized is a development problem that is cheaper to avoid than to solve.

Generative design systems optimize the formal objective, which is the correct target for the subset of the problem they address, and produce designs that chemists reject on the terms above. The productive integration constrains generation by route — conditioning on the available building blocks and the established reaction set — rather than filtering afterwards, because post-hoc filtering on synthesizability discards most of what was generated.
