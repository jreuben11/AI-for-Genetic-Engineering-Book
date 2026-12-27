# Chapter 156 - Chemical Space and Library Design

- [Three kinds of space](#three-kinds-of-space)
- [Synthon-based enumeration](#synthon-based-enumeration)
- [Property and structural filters](#property-and-structural-filters)
  - [Property rules](#property-rules)
  - [Structural alerts](#structural-alerts)
- [Diversity and coverage](#diversity-and-coverage)
- [Navigating the space](#navigating-the-space)
  - [Visualizing](#visualizing)
  - [Chemical-space networks](#chemical-space-networks)
  - [Generative navigation](#generative-navigation)
- [Designing a screening library: the decision sequence](#designing-a-screening-library-the-decision-sequence)
- [Cost model](#cost-model)

Chemical space is the set of possible molecules. For organic molecules up to 500 Da the usual estimate is $10^{33}$ to $10^{60}$, a number produced by combinatorial counting and useful only as a statement that exhaustive enumeration is impossible. The operational question is narrower and answerable: which molecules can be obtained, at what cost, on what timescale, and how do you search the obtainable set.

## Three kinds of space

**Enumerated, in-stock space.** Compounds physically on a shelf, shippable in days. ZINC20's in-stock collection holds ~6 million molecules; vendor screening collections run from $10^5$ to $10^6$. Hit rates are whatever the collection's historical bias delivers, and every group screens substantially overlapping sets.

**Make-on-demand (tangible) space.** Compounds not synthesized but synthesizable to order from in-stock building blocks by validated parallel-chemistry protocols, with a vendor-quoted success rate and lead time. This is where virtual screening now operates. Enamine REAL Space, the largest curated example, contained 113.7 billion products as of its October 2026 update, built from 211,806 in-stock reagents through 161 curated parallel-synthesis reactions implemented as 910 technical reaction variants. Enamine's xREAL extension, announced February 2026 on the Chemspace platform, claims trillions of products from 183,000 building blocks and 172 protocols — reached by allowing longer reaction sequences, which trades synthesis success rate for size.

The vendor-quoted synthesis success rate for REAL is roughly 80%, with delivery in 3–4 weeks for individual compounds. That number is the load-bearing claim of the entire ultra-large screening enterprise: a virtual hit you cannot obtain is not a hit. It also degrades for the harder sub-spaces, and it is quoted per compound, so a 100-compound cherry-pick has an expectation of ~20 failures.

**Virtual, non-tangible space.** GDB-17 enumerates all 166.4 billion molecules up to 17 heavy atoms of C, N, O, S and halogens satisfying simple valence and stability rules. GDB-13 (977 million, up to 13 heavy atoms) is its tractable sibling. These are exhaustive within their constraints and almost entirely unsynthesizable; their use is as a reference distribution for what "chemical space" looks like without medicinal-chemistry bias, and as a source of negatives and of generative-model training data that is deliberately not drug-like.

## Synthon-based enumeration

A make-on-demand space is not stored as products. It is stored as a reaction set plus building-block sets, and products are enumerated on demand. This is the only reason a $10^{11}$-compound space fits in a few hundred megabytes.

The data structure is: for each reaction $R$ with $k$ reactant slots, a list of *synthons* per slot — building-block fragments with an attachment point and the reactive group abstracted away. A product is a tuple $(R, b_1, \dots, b_k)$. The space size is $\sum_R \prod_{j} |S_{R,j}|$, which is why adding one well-populated three-component reaction can add $10^{10}$ compounds.

Two search strategies follow from this structure and are the subject of Ch. 169:

1. **Enumerate then screen.** Materialize products (or a tranche of them), dock or score each. Cost is linear in space size; at $10^{11}$ this is tens of millions of CPU-hours for docking.
2. **Search in synthon space.** Score synthons or partial products, then combine only the promising ones. V-SYNTHES docks minimal fragments representing each synthon in a scaffold context, keeps the top-ranked, and enumerates only their completions — reducing the docked count by three to four orders of magnitude at the cost of assuming that a fragment's score predicts its product's score.

```python
from rdkit import Chem
from rdkit.Chem import AllChem
from itertools import product

# A two-component amide coupling expressed as a reaction SMARTS.
rxn = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OH].[N;H2,H1;!$(N-C=O):3]>>[C:1](=[O:2])[N:3]")

acids  = [Chem.MolFromSmiles(s) for s in ("OC(=O)c1ccccc1", "OC(=O)C1CC1")]
amines = [Chem.MolFromSmiles(s) for s in ("NCc1ccncc1", "NC1CCOCC1")]

def enumerate_products(rxn, *reactant_sets):
    seen = set()
    for combo in product(*reactant_sets):
        for prods in rxn.RunReactants(combo):
            for p in prods:
                try:
                    Chem.SanitizeMol(p)
                except ValueError:
                    continue
                smi = Chem.MolToSmiles(p)
                if smi not in seen:
                    seen.add(smi)
                    yield smi

print(list(enumerate_products(rxn, acids, amines)))
```

`RunReactants` returns a tuple of product tuples because a SMARTS can match multiple ways; deduplicating by canonical SMILES is mandatory. Sanitization failures are common and silent if not caught — a template that produces a pentavalent carbon will return a molecule object that fails on first use.

## Property and structural filters

Filters are applied before scoring because they are cheap and because they encode decades of attrition data. They are also crude, and applying them without knowing their provenance discards useful chemistry.

### Property rules

**Lipinski's rule of five** (MW ≤ 500, cLogP ≤ 5, HBD ≤ 5, HBA ≤ 10) was derived in 1997 from compounds that reached Phase II, as a statement about *oral absorption*, with the explicit caveat that substrates of active transporters are exempt. It is not a drug-likeness rule and it is not a filter on potency. Roughly half of approved oral drugs since 2010 violate at least one criterion, and entire modalities (macrocycles, PROTACs, peptidomimetics) sit outside it by design — see Ch. 161 for beyond-rule-of-five ADMET modelling.

**Veber** adds rotatable bonds ≤ 10 and TPSA ≤ 140 Å², from rat oral bioavailability data. **Ghose**, **Egan** and **Muegge** are similar multi-property boxes fitted to different endpoints.

For fragment screening, the **rule of three** (MW < 300, cLogP ≤ 3, HBD ≤ 3, HBA ≤ 3, rotatable bonds ≤ 3) sets the fragment regime (Ch. 171).

Ligand efficiency metrics — potency normalized by heavy-atom count or offset by cLogP — are triage quantities rather than filters, and belong to the optimization stage (Ch. 379). They enter library design only as a selection criterion on screening output, not as a constraint on what is enumerated.

### Structural alerts

**PAINS** (pan-assay interference compounds) is a set of 480 substructure filters derived by Baell and Holloway from six AlphaScreen HTS campaigns, and it is the alert set most often applied as though it were a verdict. Its assay-specific derivation, the approved drugs it flags, and the reanalyses showing that much of what it flags is not promiscuous are in Ch. 378. At the library-design stage the consequence is narrow: flagging a compound is a reason to route it to a separate pool, not to delete it from the design.

Other alert sets: **BRENK** (105 alerts for unwanted functionality in lead compounds), **NIH/MLSMR** filters, **Glaxo/Dundee** hard filters, and the **REOS** property-plus-substructure scheme. RDKit ships all of the common catalogues:

```python
from rdkit import Chem
from rdkit.Chem import FilterCatalog

params = FilterCatalog.FilterCatalogParams()
for name in (FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS,
             FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK,
             FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH):
    params.AddCatalog(name)
catalog = FilterCatalog.FilterCatalog(params)

def alerts(smiles: str) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    return [m.GetDescription() for m in catalog.GetMatches(mol)]

print(alerts("O=C1C=CC(=O)C=C1"))          # quinone: PAINS + BRENK
print(alerts("CC(=O)Oc1ccccc1C(=O)O"))     # aspirin: clean
```

Record which catalogue flagged what, and do not collapse the flags into a boolean. "Rejected by filters" in a methods section is unreproducible.

## Diversity and coverage

Library design asks for a subset $S$ of a space $X$ under a budget $|S| = k$. The objective depends on the regime.

**Maximum diversity** (for a first screen against an unknown target) maximizes spread. The standard algorithm is MaxMin: greedily add the molecule maximizing the minimum distance to the already-selected set. It is a $1/2$-approximation to the max–min diversity problem and is $O(k|X|)$ with an incremental minimum-distance array.

```python
import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.SimDivFilters import MaxMinPicker

gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in mols]

picker = MaxMinPicker()
idx = picker.LazyBitVectorPick(fps, poolSize=len(fps), pickSize=1000, seed=0)
# LazyBitVectorPick computes distances on demand; feasible to ~10^6 molecules.
```

Above $10^6$, exact MaxMin is infeasible and the alternatives are sphere exclusion (Taylor–Butina: cluster at a Tanimoto threshold, take centroids) and locality-sensitive hashing over fingerprints.

**Coverage** asks a different question: does $S$ represent $X$, in the sense that every region of $X$ has a near neighbour in $S$? Diversity maximizes spread, coverage minimizes the maximum distance from any point of $X$ to $S$; these are different objectives and a MaxMin set over-samples the periphery.

Diversity metrics in common use, all with known defects:

- **Mean pairwise Tanimoto distance**: dominated by the molecular-size distribution, since Tanimoto is size-dependent (Ch. 155).
- **Number of distinct Bemis–Murcko scaffolds**: the standard scaffold count. Sensitive to the scaffold definition; the "generic" framework (all atoms to carbon, all bonds to single) collapses far more than the plain framework, and a one-atom change creates a new scaffold under both.
- **Internal diversity / #Circles**: the number of mutually dissimilar molecules at a threshold, i.e. a packing number. Better behaved than mean distance but threshold-dependent.
- **Fraction of a reference space covered**: project onto a reference partition (GDB tranches, ChEMBL scaffolds) and count occupied cells.

```python
from rdkit.Chem.Scaffolds import MurckoScaffold

def scaffold(smiles: str, generic: bool = False) -> str:
    mol = Chem.MolFromSmiles(smiles)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    return Chem.MolToSmiles(core)
```

The same function defines the scaffold split used throughout molecular ML evaluation (Ch. 157, Ch. 14).

## Navigating the space

### Visualizing

Principal components of descriptors, t-SNE and UMAP over fingerprints are all used and all misleading in the usual ways (Ch. 61 discusses the geometry critiques for single-cell data; they apply identically here). TMAP and the MHFP/MAP4 fingerprints were designed specifically for chemical-space visualization at $10^6$–$10^8$ scale, producing a minimum spanning tree layout rather than a 2D embedding, which preserves neighbourhood structure better at the cost of interpretability of distance.

### Chemical-space networks

Represent molecules as nodes and edges as similarity above a threshold. Activity landscapes are the version annotated with potency, and the structure of the landscape — smooth regions versus cliffs — is the empirical content of the "similar property principle" (Ch. 157).

### Generative navigation

Generative models (Part XX) propose points in space rather than selecting them. The practical constraint is that an unconstrained generator proposes molecules outside any tangible space, which is why synthesizability-aware generation (Ch. 179) and synthon-constrained generation have become the dominant designs.

## Designing a screening library: the decision sequence

1. **Define the modality and target class.** A kinase library, a protein–protein-interaction library and a covalent library have different property envelopes and different filters. Applying rule-of-five to a PROTAC library is a category error.
2. **Choose the source space.** In-stock for speed and cost; make-on-demand for size and novelty; both, in a two-stage design, is the common production choice.
3. **Apply property envelopes and alerts, with provenance.** Keep the flagged compounds in a separate pool rather than deleting them.
4. **Remove what you have already screened** against this target class, and what is in the public domain for it.
5. **Select under the objective.** Diversity for a naive screen; focused selection around a known chemotype for lead expansion; coverage for a library intended to train a model.
6. **Check synthetic feasibility and cost.** For make-on-demand, this means checking the vendor's own availability flags at order time, not at design time — building-block stock changes.
7. **Design the negatives.** A screening library doubles as a model-training set only if the inactives are recorded. Property-matched decoys (the DUD-E construction) introduce a well-documented bias: models trained on DUD-E learn to separate actives from decoys by physicochemical property rather than by binding, and report inflated performance. Use experimentally measured inactives where they exist, and see Ch. 14 for the general treatment.

## Cost model

The economics determine design more than the chemistry does. Rough 2026 figures for planning, which vary by vendor and volume by more than a factor of two:

| Item | Scale | Order of cost |
|---|---|---|
| In-stock compound, cherry-picked | per compound | $50–150 |
| REAL make-on-demand, single compound | per compound, 3–4 weeks | $100–200 |
| REAL make-on-demand, plated library | per compound at $10^3$–$10^4$ | $20–60 |
| Docking one compound (Vina-class, 1 CPU-core-minute) | per compound | $10^{-4}$–$10^{-3}$ |
| Docking $10^9$ compounds | campaign | $10^5$–$10^6$ CPU-hours |
| Biochemical assay, single-point | per compound | $1–10 |
| Dose–response, 10-point | per compound | $20–100 |

The implication: computation is four to six orders of magnitude cheaper than synthesis, so the binding constraint on a campaign is the number of compounds you can make and test, not the number you can score. Every method in Part XIX and Part XX is ultimately a device for improving the hit rate of the ~$10^2$ compounds you will actually synthesize, and should be evaluated on that, not on ranking metrics over the virtual set.
