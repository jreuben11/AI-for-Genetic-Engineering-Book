# Chapter 182 - Reaction Representation and Data

- [Reaction SMILES](#reaction-smiles)
- [Atom mapping](#atom-mapping)
- [Templates](#templates)
- [Root-aligned SMILES](#root-aligned-smiles)
- [The datasets](#the-datasets)
  - [USPTO](#uspto)
  - [ORDerly and the Open Reaction Database](#orderly-and-the-open-reaction-database)
  - [Proprietary corpora](#proprietary-corpora)
  - [High-throughput experimentation](#high-throughput-experimentation)
- [Data quality as the binding constraint](#data-quality-as-the-binding-constraint)
- [A curation protocol](#a-curation-protocol)

A reaction is a transformation of one molecular graph into another, and almost every difficulty in computational synthesis traces back to how that transformation is recorded. The data are extracted from patents and papers, atom correspondences are inferred rather than measured, failed experiments are absent, and conditions are recorded as free text. Data quality, not model architecture, is this field's binding constraint.

## Reaction SMILES

The standard format concatenates reactants, agents and products with `>`:

```text
reactants > agents > products
CC(=O)O.NCc1ccccc1>CCN(CC)CC.CN(C)C=O>CC(=O)NCc1ccccc1
```

The middle field holds species that do not contribute atoms to the product — solvents, catalysts, bases, reagents consumed stoichiometrically but not incorporated. The distinction between a reactant and an agent is not well defined in practice: patent extraction routinely puts a base in the reactant field, and the two-field form `reactants>>products` (empty agent field) is common. Any pipeline must normalize this, and the normalization changes what the model sees.

Three further representational facts:

- **Reactions are many-to-many.** One product can come from many reactant sets; one reactant set under different conditions gives different products. Training on a single recorded reactant set per product, and evaluating by whether the model recovers it, misrepresents the task (Ch. 184).
- **Stoichiometry is absent.** `A.B>>C` does not say how many equivalents.
- **Mechanism is absent.** The format records net transformation, not electron flow.

## Atom mapping

An atom map assigns each product atom to the reactant atom it came from, written as `[C:1]` indices:

```text
[CH3:1][C:2](=[O:3])[OH:4].[NH2:5][CH2:6][c:7]1[cH:8][cH:9][cH:10][cH:11][cH:12]1>>[CH3:1][C:2](=[O:3])[NH:5][CH2:6][c:7]1[cH:8][cH:9][cH:10][cH:11][cH:12]1
```

The mapping defines the reaction centre — the atoms whose bonds change — and therefore defines every template-based method. It is also *not measured*: isotopic labelling would measure it and essentially no dataset has it, so maps are computed.

Mapping algorithms: maximum common substructure with chemistry-aware tie-breaking (Indigo, RDKit's `RXNMapper`-independent path), and **RXNMapper**, which extracts maps from the attention weights of a transformer trained on unmapped reaction SMILES. RXNMapper is the current default, is fast, and is accurate for common chemistry while failing on rearrangements, symmetric substrates and reactions where the correspondence is genuinely ambiguous.

```python
from rxnmapper import RXNMapper

mapper = RXNMapper()
results = mapper.get_attention_guided_atom_maps([
    "CC(=O)O.NCc1ccccc1>>CC(=O)NCc1ccccc1",
])
print(results[0]["mapped_rxn"], results[0]["confidence"])
```

The `confidence` field matters: low-confidence maps should be discarded rather than used, and a dataset built without filtering on it contains systematically wrong reaction centres for the hardest reactions — which are the ones a model most needs to learn.

**Atom mapping is a leakage channel.** A mapped product reveals the reaction centre, so a retrosynthesis model given mapped input is being told the answer. Syntheseus (Ch. 186) strips maps from inputs by default for exactly this reason, and published results that did not are not comparable.

```python
from rdkit import Chem

def strip_atom_map(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)
```

## Templates

A reaction template is a SMARTS transformation encoding the bond changes, typically with one or two shells of atom environment around the reaction centre:

```text
[C:1](=[O:2])[OH;D1].[N;H2,H1;!$(N-C=O):3]>>[C:1](=[O:2])[N:3]
```

Templates are extracted automatically from mapped reactions (`rdchiral`'s `extract_template`, the standard implementation), with the environment radius as the one tuning knob: radius 0 is the reaction centre alone, which over-generalizes and proposes impossible reactions; radius 2 is specific, which under-generalizes and fails on anything unseen.

```python
from rdchiral.template_extractor import extract_from_reaction
from rdchiral.main import rdchiralRunText

rxn = {"reactants": "[CH3:1][C:2](=[O:3])[OH:4].[NH2:5][CH3:6]",
       "products":  "[CH3:1][C:2](=[O:3])[NH:5][CH3:6]",
       "_id": 0}
tpl = extract_from_reaction(rxn)["reaction_smarts"]

# Apply the template retrosynthetically to a new product.
precursors = rdchiralRunText(tpl, "CC(=O)NCc1ccccc1")
print(tpl, precursors)
```

`rdchiral` rather than bare RDKit reaction running, because it handles chirality and ring-bond changes correctly where the naive application does not — a template applied with RDKit's `RunReactants` will silently invert stereocentres.

Template statistics govern template-based methods: on USPTO-50K the extracted template set has a long tail, with a few hundred templates covering most reactions and thousands appearing once. A template-classification model has an output layer the size of the template set and cannot propose anything outside it, which is the structural limit of the approach.

## Root-aligned SMILES

For sequence-to-sequence models, the SMILES traversal root is arbitrary, so the product and reactant strings may be written from unrelated starting atoms, forcing the model to learn an implicit alignment. **Root-aligned SMILES** (RSMILES) fixes this: write the product rooted at a chosen atom and each reactant rooted at the corresponding mapped atom, so that the two strings share a prefix structure and the edit between them is local.

The reported effect is substantial on top-1 accuracy, and the mechanism is clear — the model's task becomes a largely local string edit rather than a global re-serialization. It also makes the model's errors more interpretable, since they appear as localized edits.

```python
from rdkit import Chem

def root_aligned(product_smiles: str, reactant_smiles: str, map_num: int):
    """Write both sides rooted at the atom carrying the given map number."""
    def root_at(smi, mn):
        mol = Chem.MolFromSmiles(smi)
        idx = next((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == mn), 0)
        return Chem.MolToSmiles(mol, rootedAtAtom=idx, canonical=True)
    return root_at(product_smiles, map_num), root_at(reactant_smiles, map_num)
```

Note the dependency: root alignment requires atom maps, so a root-aligned model depends on mapping quality, and its advantage over an unaligned model partly measures mapping quality on the dataset.

## The datasets

### USPTO

The foundation of the field, extracted by Lowe from US patent text (1976–2016) by parsing experimental procedures with a rule-based system. Derived subsets:

- **USPTO-50K**: 50,016 reactions across 10 reaction classes, with class labels. The standard single-step retrosynthesis benchmark. Small, clean, class-balanced by construction, and **not representative** — it is a curated slice chosen for tractability, and performance on it does not predict performance on real reaction distributions, for the data-quality reasons below.
- **USPTO-MIT** (~479K) and **USPTO-FULL** (~1M): larger, noisier, used for forward prediction and for scaling studies.
- **USPTO-480K / STEREO** variants with stereochemistry retained.

Known defects, all documented and none fixed in the canonical files: duplicate reactions, reactions whose products are not products (extraction errors), missing reagents, incorrectly assigned agents, unbalanced atom counts, and a complete absence of yield for most entries. Patent chemistry is also systematically biased toward what is patentable and toward the reaction classes pharmaceutical companies file, with amide coupling, Suzuki and SNAr grossly over-represented.

### ORDerly and the Open Reaction Database

The **Open Reaction Database (ORD)** is a structured schema and repository for reaction data with conditions, stoichiometry, yields and provenance, designed to be what reaction SMILES is not: complete. Its limitation is coverage — it holds what has been deposited.

**ORDerly** is a cleaned, ML-ready extraction from ORD with consistent conditions and reagent roles, and is the right starting point for condition and yield modelling (Ch. 187) because it retains the fields USPTO discards.

### Proprietary corpora

**Reaxys** and **CAS SciFinder** are the comprehensive commercial reaction databases, curated from the full literature rather than patents alone, with conditions and yields. **Pistachio** (NextMove Software) is the commercial text-mined patent corpus used in most industrial work; Syntheseus's out-of-distribution evaluation used Pistachio 2023Q2 at 3.4 million preprocessed reactions after removing duplicates, outliers and side products and refining atom mapping (Ch. 186).

The practical consequence of this split: industrial results are reported on Pistachio or Reaxys and academic results on USPTO, and the two are not comparable. The performance gap between them is large and in one direction, and data quality is why.

### High-throughput experimentation

HTE datasets are the only reaction data with reliable negatives and reliable yields, because the experiments were designed rather than reported. The canonical sets — Buchwald–Hartwig amination (Ahneman et al., *Science* 2018), Suzuki–Miyaura coupling (Perera et al., *Science* 2018), and the reductive amination and C–N coupling sets that followed — are small (hundreds to a few thousand reactions) and narrow (one reaction class, a defined substrate matrix), and they are what yield prediction is actually trained on (Ch. 187).

## Data quality as the binding constraint

Three measurements make the case.

**Generalization collapses off the curated benchmark.** Syntheseus re-evaluated eight single-step models on USPTO-50K and on Pistachio. Model rankings largely transferred, but performance degraded substantially: **top-50 accuracy on Pistachio stayed below 55%, against nearly 100% on USPTO-50K** (Maziarz et al., 2023, arXiv:2310.19796). A model that recovers the recorded reactants for essentially every USPTO-50K test reaction in its top 50 recovers them for barely half of a realistic reaction distribution.

**Template-free does not generalize better.** The same evaluation found template-free models no better than template-based ones out of distribution, contradicting the standard argument for the template-free formulation.

**Reaction precedents can substitute for training coverage, partially.** A 2026 study using 2.71 million reactions restricted both training and retrieval to measure how far precedent retrieval compensates for gaps in task-specific training coverage (arXiv:2610.40249). The framing is the correct one: if a model's failure is coverage rather than reasoning, retrieval is the cheaper fix than more training.

**Negative results are absent.** Essentially no public dataset records reactions that were attempted and failed. A model trained only on successes learns what people publish, not what works, and cannot distinguish "this will not work" from "nobody has tried it." HTE datasets are the exception and are the reason yield prediction is possible at all.

## A curation protocol

Before training on any reaction corpus:

1. **Canonicalize and deduplicate** by mapped reaction SMILES after stripping agents, and again by unmapped reaction SMILES. Duplicate rates in USPTO-FULL are in the percent range.
2. **Check atom balance.** Compare heavy-atom counts and element composition across the arrow; reactions that do not balance are extraction errors or have missing reactants. Decide explicitly whether to drop them or to tolerate common cases (loss of a leaving group recorded as absent).
3. **Re-map with a confidence threshold** and discard low-confidence maps.
4. **Separate reactants from agents** by atom-map membership: a species contributing no mapped atom to the product is an agent. This is the only principled rule and it depends on the mapping.
5. **Strip atom maps from model inputs.** Always.
6. **Split by time or by product scaffold**, never randomly. A random split puts the same reaction class, and often near-duplicate reactions from the same patent family, on both sides. Patent-family splitting is stricter still and closer to the deployment condition.
7. **Record provenance** — corpus, version, extraction tool, mapping tool and version, template radius — since every one of these changes the dataset.

```python
from collections import Counter
from rdkit import Chem

def atom_balance(rxn_smiles: str) -> dict:
    """Element-count difference across the arrow, agents excluded."""
    parts = rxn_smiles.split(">")
    reactants, products = parts[0], parts[-1]

    def composition(smis):
        c = Counter()
        for s in smis.split("."):
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None:
                return None
            m = Chem.AddHs(m)
            c.update(a.GetSymbol() for a in m.GetAtoms())
        return c

    cr, cp = composition(reactants), composition(products)
    if cr is None or cp is None:
        return {"parse_error": True}
    diff = {e: cp[e] - cr[e] for e in set(cr) | set(cp) if cp[e] != cr[e]}
    return {"balanced": not diff, "difference": diff}
```
