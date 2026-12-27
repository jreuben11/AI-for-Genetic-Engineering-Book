# Chapter 381 - Multiparameter Optimization in Practice

## 1. The objectives conflict structurally, not incidentally

Lipophilicity raises potency against most hydrophobic pockets, raises permeability up to a point, and simultaneously raises metabolic clearance, hERG affinity, promiscuity and plasma protein binding while lowering aqueous solubility. Molecular weight behaves similarly. These are not independent axes that happen to be correlated in a dataset; they are consequences of the same physical property, which is why MPO is unavoidable rather than a matter of better single-objective optimization.

The canonical trade-off table, with the direction of each coupling:

| Increase | Potency | Permeability | Solubility | Clearance | hERG | Promiscuity |
|---|---|---|---|---|---|---|
| cLogP | ↑ | ↑ then ↓ | ↓↓ | ↑↑ | ↑↑ | ↑↑ |
| MW | ↑ | ↓ | ↓ | ↑ | → | ↑ |
| TPSA | → | ↓↓ | ↑ | → | ↓ | ↓ |
| Basic pKₐ | → | ↓ (ionized) | ↑ | → | ↑↑ | ↑ |
| Aromatic rings | ↑ | → | ↓↓ | ↑ | ↑ | ↑ |
| Fsp³ | → | → | ↑ | ↓ | ↓ | ↓ |
| H-bond donors | ↑ | ↓↓ | ↑ | → | ↓ | → |

The permeability entry for cLogP is non-monotonic: passive permeability rises with lipophilicity to roughly cLogP 3–4 and then falls as the compound partitions into membrane and fails to desorb. "Increase lipophilicity to improve permeability" is correct below the maximum and wrong above it, and most optimization problems live above it.

## 2. Desirability functions and their arbitrariness

The standard construction maps each property to a desirability $d_i \in [0,1]$ via a piecewise function, then aggregates:

$$D_{\text{geom}} = \left(\prod_{i=1}^{n} d_i^{w_i}\right)^{1/\sum w_i}, \qquad
D_{\text{arith}} = \frac{\sum_i w_i d_i}{\sum_i w_i}$$

The geometric mean is the right default because it goes to zero if any single desirability does, which matches the reality that a compound failing one criterion badly is not rescued by excelling elsewhere. The arithmetic mean permits exactly that compensation and will rank a highly potent, insoluble compound above a balanced one.

The widely used instance is the CNS MPO score (Wager et al., *ACS Chem Neurosci* 2010), a sum of six desirability functions on cLogP, cLogD, MW, TPSA, HBD and most basic pKₐ, each on [0,1], total [0,6], with ≥4 as the suggested threshold. It is defensible because the transforms were derived from a comparison of marketed CNS drugs against a candidate set, and its limits are those of its derivation set.

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

def hump(x, lo, hi, soft=0.0):
    """Desirability 1 inside [lo, hi], falling linearly to 0 over `soft`."""
    if lo <= x <= hi:
        return 1.0
    if soft <= 0:
        return 0.0
    if x < lo:
        return max(0.0, 1.0 - (lo - x) / soft)
    return max(0.0, 1.0 - (x - hi) / soft)

def ramp_down(x, good, bad):
    """1 at or below `good`, 0 at or above `bad`, linear between."""
    if x <= good:
        return 1.0
    if x >= bad:
        return 0.0
    return (bad - x) / (bad - good)

PROFILE = {
    # property: (extractor, desirability, weight)
    "clogp":  (lambda m: Crippen.MolLogP(m),            lambda v: hump(v, 1.0, 3.5, soft=1.5), 1.0),
    "mw":     (lambda m: Descriptors.MolWt(m),          lambda v: ramp_down(v, 400, 550),      1.0),
    "tpsa":   (lambda m: rdMolDescriptors.CalcTPSA(m),  lambda v: hump(v, 40, 90, soft=30),    1.0),
    "hbd":    (lambda m: rdMolDescriptors.CalcNumHBD(m),lambda v: ramp_down(v, 2, 5),          1.0),
    "rotb":   (lambda m: rdMolDescriptors.CalcNumRotatableBonds(m),
                                                         lambda v: ramp_down(v, 6, 10),        0.5),
    "fsp3":   (lambda m: rdMolDescriptors.CalcFractionCSP3(m),
                                                         lambda v: min(1.0, v / 0.35),         0.5),
}

def mpo_score(smiles, profile=PROFILE, aggregate="geometric"):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    ds, ws, raw = [], [], {}
    for name, (extract, desire, w) in profile.items():
        v = extract(mol)
        raw[name] = v
        ds.append(max(desire(v), 1e-6))     # floor keeps log finite
        ws.append(w)
    ds, ws = np.asarray(ds), np.asarray(ws)
    if aggregate == "geometric":
        score = float(np.exp(np.sum(ws * np.log(ds)) / ws.sum()))
    else:
        score = float(np.sum(ws * ds) / ws.sum())
    return {"score": score, "desirabilities": dict(zip(profile, ds)), "raw": raw}
```

Three sources of arbitrariness, none removable:

1. **The thresholds.** Why cLogP 3.5 and not 3.2? Derived from retrospective analyses of marketed drugs, which are a survivorship-selected set reflecting the chemistry and targets of their era. Oral oncology drugs and antibacterials sit outside conventional drug-like space routinely.
2. **The weights.** Usually set to 1, which asserts that solubility and potency matter equally. Any other choice is a project-specific judgement with no data behind it.
3. **The property set.** Properties absent from the score are implicitly weighted zero. A score without a hERG term treats hERG as irrelevant.

The honest framing is that an MPO score is a compact statement of a project's current priorities, useful for communicating them and for filtering obviously unbalanced designs, and not a measurement of anything. Changing the aggregation from arithmetic to geometric reorders a candidate list substantially, and nothing in the data says which ordering is right.

## 3. Pareto approaches

The alternative to scalarization is to keep the objectives separate and reason about the Pareto front: the set of designs not dominated by any other on all objectives simultaneously.

```python
import numpy as np

def pareto_front(objectives: np.ndarray, maximize=None):
    """objectives: (n_designs, n_objectives). Returns boolean mask of
    non-dominated designs."""
    X = np.asarray(objectives, dtype=float).copy()
    if maximize is not None:
        X[:, ~np.asarray(maximize)] *= -1.0     # convert all to maximize
    n = len(X)
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not nd[i]:
            continue
        dominated = np.all(X >= X[i], axis=1) & np.any(X > X[i], axis=1)
        nd[dominated] = False
    return nd

def hypervolume_2d(points, ref):
    """Dominated hypervolume for two maximized objectives; tracks progress
    of a campaign better than any single scalarized score."""
    p = np.asarray(points, dtype=float)
    p = p[pareto_front(p, maximize=[True, True])]
    p = p[np.argsort(-p[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in p:
        hv += (x - ref[0]) * (y - prev_y)
        prev_y = y
    return hv
```

The Pareto framing has two practical advantages. It makes the trade-off explicit, so a project decides between a potent-but-greasy and a balanced-but-weaker compound as a decision rather than having an aggregation function decide silently. And hypervolume gives a progress metric for the campaign that does not depend on weight choices — a series whose Pareto front is advancing is improving, whichever point is eventually selected.

Its disadvantage is dimensionality: with a dozen objectives nearly everything is non-dominated, because a design need excel on only one axis to escape domination. The usable compromise is to scalarize the properties that have hard thresholds (solubility, hERG margin, genotoxicity — these are constraints, not objectives) and keep two to four genuine trade-offs as Pareto axes.

## 4. Prospective performance versus retrospective fit

The literature is dominated by retrospective analyses showing that drug-like compounds score well on drug-likeness metrics, which is a tautology. What matters is whether optimizing the score prospectively produces better compounds.

The evidence is thin and worth stating as such:

- **Retrospective discrimination is routinely good.** CNS MPO separates marketed CNS drugs from candidates; QED separates approved drugs from random library compounds; Lipinski compliance separates oral drugs from injectables. Each is a separation of two sets that were defined partly by these properties.
- **Prospective validation is rare.** Published case studies where a series was optimized against an MPO score and the resulting compound succeeded are almost all retrospective reconstructions of a programme that succeeded.
- **Known failure modes.** Oral oncology kinase inhibitors, macrolide antibiotics, PROTACs and macrocycles systematically violate conventional drug-likeness, and several are approved. A hard MPO cutoff would have killed them. The bRo5 literature exists because the rules failed on a whole modality.
- **Optimization pressure distorts the score.** A generative model optimizing QED or an MPO score produces molecules with high scores and poor properties, because the score is a low-dimensional summary that is easy to satisfy adversarially. This is reported consistently across generative-chemistry benchmarks and is the main reason to treat these scores as filters rather than objectives.

```python
def retrospective_discrimination(scores_pos, scores_neg):
    """AUC of an MPO score separating two sets. Report alongside the caveat
    that the sets were partly defined by these properties."""
    from sklearn.metrics import roc_auc_score
    import numpy as np
    y = np.r_[np.ones(len(scores_pos)), np.zeros(len(scores_neg))]
    s = np.r_[np.asarray(scores_pos), np.asarray(scores_neg)]
    return float(roc_auc_score(y, s))
```

## 5. Using MPO defensibly

- **Constraints and objectives are different things.** Genotoxicity, hERG margin and minimum solubility are constraints: a design violating them is excluded, not penalized. Potency, selectivity and clearance are objectives. Mixing them into one score lets potency buy a genotoxicity alert.
- **Use geometric aggregation**, so that catastrophic failure on one axis cannot be compensated.
- **Set thresholds from the dose projection** (Ch. 376), not from a literature table. The potency and clearance requirements follow from the target dose and the target engagement requirement; derive them rather than importing them.
- **Track the Pareto front and its hypervolume** as the campaign's progress metric, with the scalarized score used only for communicating priorities.
- **Never optimize the score with a generative model without the constraints as hard filters**, because the model will satisfy the score and nothing else.
- **Re-derive the profile per project.** A CNS programme, an oral oncology programme and an inhaled respiratory programme have different profiles, and inhaled and topical programmes in particular invert several conventional preferences — low permeability and high clearance are desirable when systemic exposure is the liability.
