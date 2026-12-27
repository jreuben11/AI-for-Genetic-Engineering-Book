# Chapter 183 - Forward Reaction Prediction

- [The Molecular Transformer](#the-molecular-transformer)
  - [Uncertainty calibration](#uncertainty-calibration)
- [Template-based forward prediction](#template-based-forward-prediction)
- [Regio- and stereoselectivity](#regio--and-stereoselectivity)
- [Reaction feasibility and the round-trip test](#reaction-feasibility-and-the-round-trip-test)
- [Chemistry LLMs for forward prediction](#chemistry-llms-for-forward-prediction)
- [Evaluation](#evaluation)

Given reactants and conditions, predict the product. Forward prediction is the easier direction — a reaction has one major product and many possible precursor sets — and it is the direction that supplies the feasibility signal every retrosynthesis evaluation needs (Ch. 186).

## The Molecular Transformer

Schwaller et al.'s Molecular Transformer (2019) treats the reaction as translation: tokenize `reactants.agents` as the source sequence, the product as the target, and train a standard encoder–decoder transformer with the tokenizer of Ch. 155. No templates, no atom mapping, no graph machinery.

It works well — top-1 accuracy above 90% on USPTO-MIT with reagents given, and it remains the production baseline for forward prediction seven years on. Three reasons it is hard to beat:

1. **The output space is constrained by the input.** The product is mostly a rearrangement of the reactant atoms, so the decoder is copying with local edits, which is what attention does well.
2. **No template vocabulary.** Any product expressible in SMILES is reachable, including the multi-bond rearrangements no template library contains.
3. **Scale transfers.** Performance improves with corpus size, where in retrosynthesis more leaderboard accuracy on the standard corpus buys no route-finding ability (Ch. 184).

```python
# Forward prediction with the released checkpoint, via the RXN4Chemistry client
# or a local OpenNMT model. The tokenizer must match the training tokenizer exactly.
import re

SMI_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")

def encode_reaction(reactants: list[str], agents: list[str]) -> str:
    """Molecular Transformer input: reactants and agents joined by '.', tokenized."""
    src = ".".join(reactants + agents)
    toks = SMI_RE.findall(src)
    assert "".join(toks) == src
    return " ".join(toks)
```

### Uncertainty calibration

The practically important extension is calibrated confidence. Schwaller et al.'s uncertainty work computes a product-level confidence from the decoder's token likelihoods, normalized so that it behaves as a probability of correctness, and evaluated it across pharmaceutical chemical space on internal reaction data. The finding that matters: **the confidence separates correct from incorrect predictions well enough to be used as a filter**, so the model can abstain. A forward model that says "I do not know" is far more useful in a planning loop than one that always answers, because the downstream use is feasibility assessment and a confident wrong answer validates an impossible route.

```python
import numpy as np

def sequence_confidence(token_logprobs: np.ndarray, length_normalize: bool = True) -> float:
    """Product-level confidence from decoder token log-probabilities.
    Without length normalization, long products are systematically under-confident."""
    total = float(token_logprobs.sum())
    return float(np.exp(total / len(token_logprobs))) if length_normalize else float(np.exp(total))
```

## Template-based forward prediction

The alternative formulation: enumerate candidate products by applying every applicable template, then rank them.

Coley's approach ranks candidates with a graph-convolutional network over the reactant–product pair, scoring which of the enumerated outcomes is the major product. Advantages: every candidate is chemically constructible by a known transformation, and the ranking is interpretable as a competition between mechanisms. Disadvantages: the template library bounds what can be predicted, and the enumeration is expensive for reactions with many applicable templates.

A mechanistic variant predicts the *bond changes* directly — which bonds break and form — rather than the product string. This is a small output space (pairs of atoms with a bond-order delta), it generalizes better in principle because a bond-change pattern is more transferable than a template, and it yields an atom-mapped product for free. The weakness is multi-step mechanisms: a cascade appears as a set of simultaneous bond changes that no single prediction captures well.

## Regio- and stereoselectivity

Predicting the *major* product among constitutional isomers or stereoisomers is the harder problem and the one chemists actually want solved.

**Regioselectivity.** For an electrophilic aromatic substitution, an SNAr, or a C–H functionalization, several sites can react. The determinants are electronic (partial charges, frontier orbital coefficients, Fukui indices) and steric. Approaches:

- **Atom-level classification**: predict a reactivity score per site with a GNN, trained on the recorded major products. Natural formulation, needs atom-level labels, which come from atom mapping (Ch. 182).
- **Quantum descriptors as features**: compute Fukui functions, NMR shifts or partial charges at a semi-empirical level and feed them to the model. Consistently improves regioselectivity prediction, because the descriptors encode exactly the electronic effect that determines it.
- **Transition-state energy differences**: compute barriers for each site. Accurate and expensive (Ch. 192, Ch. 196).

```python
# Condensed Fukui indices from a semi-empirical calculation: the electronic
# descriptor that predicts regioselectivity for electrophilic/nucleophilic attack.
import numpy as np
from tblite.interface import Calculator

def fukui_indices(numbers, positions, charge=0, uhf=0):
    """f+ (nucleophilic attack site) and f- (electrophilic attack site) from
    Mulliken populations of the N, N+1 and N-1 electron systems."""
    def charges(q, u):
        calc = Calculator("GFN2-xTB", numbers, positions, charge=q, uhf=u)
        return np.asarray(calc.singlepoint().get("charges"))

    q_n  = charges(charge, uhf)
    q_p1 = charges(charge - 1, uhf + 1)     # one electron added
    q_m1 = charges(charge + 1, uhf + 1)     # one electron removed
    return {"f_plus": q_n - q_p1, "f_minus": q_m1 - q_n}
```

**Stereoselectivity.** Predicting diastereomeric or enantiomeric ratio requires the energy difference between competing transition states, which is typically 1–3 kcal mol⁻¹ for synthetically useful selectivity (a 95:5 er is 1.7 kcal mol⁻¹ at 298 K). Sequence models predicting a product SMILES either emit a stereodescriptor or do not, with no quantitative selectivity, and the datasets rarely record the minor isomer. Progress has come from narrow, well-measured systems: asymmetric catalysis datasets with measured ee across a substrate and catalyst matrix, modelled with chemistry-derived descriptors (steric parameters such as Sterimol, electronic parameters from DFT) rather than with learned representations — because the data are hundreds of points and the descriptors encode the physics.

$$\Delta\Delta G^\ddagger = -RT \ln\frac{1 + ee}{1 - ee}$$

## Reaction feasibility and the round-trip test

Forward prediction's most important application in this field is not prediction. It is **validating retrosynthesis**: given a proposed reactant set, does the forward model predict the target product?

This is the **round-trip accuracy** that Syntheseus (Ch. 186) uses to measure retrosynthesis *precision*, as opposed to top-$k$ recall. A retrosynthesis model that proposes ten precursor sets for a target is useful in proportion to how many of them actually give the target, and only a forward model can say.

```python
def round_trip_accuracy(retro_model, forward_model, products, k=10, threshold=0.5):
    """Fraction of proposed precursor sets whose forward prediction recovers the target."""
    from rdkit import Chem

    def canon(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else None

    hits, total = 0, 0
    for product in products:
        target = canon(product)
        for precursors in retro_model.predict(product, k=k):
            pred, conf = forward_model.predict(precursors, return_confidence=True)
            total += 1
            if conf >= threshold and canon(pred) == target:
                hits += 1
    return hits / max(total, 1)
```

Two caveats on using round-trip accuracy as ground truth. The forward model has its own error rate, so round-trip accuracy conflates retrosynthesis precision with forward-model recall; and both models are usually trained on the same corpus, so they share biases — a precursor set that is wrong in a way the corpus is systematically wrong about will round-trip successfully. It is a far better precision measure than nothing, and it is not a feasibility oracle.

## Chemistry LLMs for forward prediction

Chemma (Ch. 159) reports yield prediction $R^2$ of 0.83 (Suzuki–Miyaura), 0.79 (Buchwald–Hartwig) and 0.74 (C–H arylation), and — the more striking figure — maintains $R^2 \approx 0.8$ on held-out substrate scopes where a random forest degrades substantially. Its training mix was 1.28 million reaction question–answer pairs from the Open Reaction Database and USPTO-50k.

ChemBART, ReactionT5 and the dual-task models that train forward prediction and retrosynthesis jointly share a motivation worth stating: the two tasks are inverses, so a model trained on both has a consistency constraint available that neither task alone provides. Reported gains are modest and the formulation is sound.

What an LLM adds over the Molecular Transformer for pure forward prediction is unclear from the published comparisons; what it clearly adds is the ability to answer in natural language about conditions, mechanism and alternatives, which is Ch. 189's subject.

## Evaluation

For a forward-prediction claim:

- **Report with and without reagents given.** Predicting the product when the catalyst, base and solvent are supplied is a much easier task than predicting it from reactants alone, and papers report whichever is favourable. The reagent-free setting is the one a planner needs.
- **Report top-1, not top-5.** A reaction has one major product; a model that needs five guesses is not predicting selectivity.
- **Report calibrated confidence** and the accuracy at an abstention threshold.
- **Split by time or patent family.** Random splits put reactions from the same patent on both sides.
- **Evaluate on the selectivity subset separately**: reactions with multiple plausible sites, where the model must choose. Aggregate accuracy is dominated by unambiguous reactions.
- **Report performance by reaction class.** Amide coupling is over-represented and easy; a model's aggregate accuracy is largely a statement about how much amide coupling is in the test set.
