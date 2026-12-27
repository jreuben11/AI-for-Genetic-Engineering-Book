# Chapter 155 - Molecular Representation

- [The molecular graph and its ambiguities](#the-molecular-graph-and-its-ambiguities)
- [Line notations](#line-notations)
  - [SMILES](#smiles)
  - [SELFIES](#selfies)
  - [InChI and InChIKey](#inchi-and-inchikey)
- [Fingerprints](#fingerprints)
  - [Circular (Morgan / ECFP)](#circular-morgan--ecfp)
  - [Path-based, pharmacophoric and substructure keys](#path-based-pharmacophoric-and-substructure-keys)
  - [Similarity and what it means](#similarity-and-what-it-means)
- [Descriptors](#descriptors)
- [Atom and bond featurization for learned models](#atom-and-bond-featurization-for-learned-models)
- [Tokenization for chemical language models](#tokenization-for-chemical-language-models)
- [What each representation makes learnable](#what-each-representation-makes-learnable)
- [Representation choice as an engineering decision](#representation-choice-as-an-engineering-decision)

A small molecule is a labelled graph embedded in three-dimensional space, subject to quantum mechanics. Every computational representation discards some of that and keeps the rest. The choice of what to discard determines which hypotheses a downstream model can express, and it is the single largest source of silent failure in molecular machine learning: a model cannot learn stereochemistry from a representation that does not encode it, and it cannot be blamed for failing to.

This chapter covers the representations in production use. Graph representations in the abstract — node and edge tensors and adjacency — are Ch. 11, and pooling is Ch. 158; here the concern is chemistry-specific: what a bond order is, what a tautomer does to a canonical string, why a fingerprint collision is usually harmless and occasionally fatal.

## The molecular graph and its ambiguities

The working abstraction is a graph $G = (V, E)$ with atoms as vertices and bonds as edges, decorated with element, formal charge, implicit hydrogen count, bond order, and stereo descriptors. This is a *valence bond* model: it asserts that electrons are localized into two-centre bonds with integer order. That assertion is a fiction maintained for convenience, and the places it breaks are where cheminformatics gets hard.

**Aromaticity.** Benzene has no alternating single and double bonds; it has six equivalent C–C bonds of order ~1.5. Toolkits resolve this either by *Kekulé* representation (alternating orders, with a canonical choice among resonance structures) or by an explicit aromatic bond type. RDKit does both and converts between them, and the conversion is a frequent source of bugs: `Chem.Kekulize` fails on molecules whose aromatic perception cannot be satisfied by any integer assignment, which happens routinely on nitrogen heterocycles where the hydrogen position is underdetermined. Aromaticity *models* differ — RDKit's default, the MDL model, and the Daylight model disagree on cases such as azulene and some charged rings — so a SMILES string round-tripped through two toolkits need not be identical.

**Tautomers.** 2-pyridone and 2-hydroxypyridine are the same compound in solution at equilibrium and two different graphs on disk. Assay records, vendor catalogues and PDB ligands disagree about which tautomer to store. Two consequences: duplicate entries that a naive deduplication misses, and label noise when the same measurement is attached to two graphs. Standardization pipelines pick a canonical tautomer, but no canonical choice is chemically correct for all contexts — the bioactive tautomer is often the minor one.

**Protonation.** A carboxylic acid is ionized at pH 7.4 and neutral in most databases. Descriptors that depend on charge (logP vs logD, TPSA, H-bond donor count) change accordingly. A model trained on neutral forms and applied to a pipeline that protonates at physiological pH is predicting a different quantity.

**Stereochemistry.** Tetrahedral centres and double-bond geometry are encoded as local parity flags. Atropisomerism, helicity and conformationally locked stereochemistry are not expressible in the standard graph model; neither is the relative configuration of an unresolved mixture. A molecule with $n$ unspecified stereocentres is $2^n$ molecules sharing one record.

Minimal standardization, which should precede every dataset build:

```python
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

_norm = rdMolStandardize.Normalizer()
_lfc = rdMolStandardize.LargestFragmentChooser()
_unch = rdMolStandardize.Uncharger()
_te = rdMolStandardize.TautomerEnumerator()

def standardize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = _norm.normalize(mol)          # functional-group normalization (e.g. nitro)
    mol = _lfc.choose(mol)              # strip counterions and solvates
    mol = _unch.uncharge(mol)           # neutralize where chemically sensible
    mol = _te.Canonicalize(mol)         # canonical tautomer (scoring-function based)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return Chem.MolToSmiles(mol)
```

`TautomerEnumerator.Canonicalize` enumerates the tautomer set under a transform catalogue and selects by a heuristic score (aromatic rings, carbonyls, methyl groups). It is deterministic, not correct. Record the standardization version alongside the dataset; a toolkit upgrade silently changes the canonical choice for a subset of compounds and therefore changes your train/test split.

## Line notations

### SMILES

SMILES linearizes the graph by a depth-first traversal, writing ring closures as digit pairs and branches in parentheses. The grammar is small: atoms as element symbols (bracketed when charge, isotope, explicit H count or non-organic-subset element is needed), bonds as `-=#:` with single bonds implicit, `/` and `\` for double-bond geometry, `@`/`@@` for tetrahedral parity.

Canonicalization is an algorithmic choice, not a property of the molecule. RDKit uses a modified Morgan relabelling; OpenEye and ChemAxon use different ones. "Canonical SMILES" means canonical *within one toolkit at one version*. Cross-toolkit deduplication must go through InChI or a shared canonicalizer.

The representational consequence that matters for generative models: SMILES is not surjective onto valid molecules by a wide margin. Most strings over the SMILES alphabet are syntactically or valence-invalid. A character-level autoregressive model must learn ring-closure bookkeeping and valence arithmetic as a side task, and early RNN generators emitted 5–20% invalid strings depending on training budget.

SMILES *randomization* — emitting non-canonical traversals of the same molecule — is the standard augmentation. It measurably improves both generative and predictive models by breaking the model's dependence on canonical traversal order, and it is also the basis of test-time augmentation (predict over $k$ random SMILES, average).

```python
from rdkit import Chem

def randomize(smiles: str, n: int, seed: int = 0) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    out = []
    for i in range(n):
        out.append(Chem.MolToSmiles(mol, canonical=False, doRandom=True,
                                    randomSeed=seed + i))
    return out
```

### SELFIES

SELFIES (SELF-referencing Embedded Strings) is a formal grammar over molecular graphs constructed so that *every* string decodes to a valid molecule. It achieves this with a derivation-tree formalism in which each token selects a branch, and an index-based mechanism for ring closure and branch length that reinterprets out-of-range values modulo the available options rather than failing. Valence overflow is resolved by truncating bond order to the remaining capacity.

The guarantee is real and the cost is real. Because invalid strings are mapped onto valid molecules rather than rejected, the decoder is many-to-one in an uncontrolled way: a random perturbation of a SELFIES string can produce a molecule unrelated to the original, and the "100% validity" figure quoted for SELFIES generative models measures the grammar, not the model. In benchmarks of pretrained encoders, SELFIES-based text transformers — SELFormer, ChemGPT, SimSon — ranked among the weakest models, below the ECFP baseline, in the AGH 25-model frozen-embedding benchmark (Praski et al., 2025). SELFIES remains the right choice where downstream code cannot tolerate invalid output, such as latent-space optimization with a non-chemistry-aware optimizer; it is the wrong default for representation learning.

### InChI and InChIKey

InChI is a layered canonical identifier computed by a single reference implementation (the IUPAC/NIST `libinchi`), with layers for formula, connectivity, hydrogen positions, charge, stereo and isotopes. Because there is one implementation, InChI is the correct cross-toolkit identity key. Standard InChI applies fixed normalizations — mobile-H perception that merges many tautomer pairs, and removal of some stereo detail — which is often what you want for deduplication and is occasionally what destroys a distinction you cared about.

InChIKey is a 27-character hashed form: a 14-character skeleton block (connectivity), a 10-character block (remaining layers), a protonation flag and a version character. It is a hash, so collisions are possible and have been observed in the skeleton block for large structures; for datasets below ~$10^9$ compounds the practical collision rate is negligible. InChI does not handle organometallics, polymers or mixtures well, and will refuse or mangle them.

## Fingerprints

A fingerprint maps a molecule to a fixed-length vector, usually binary or count-valued, by enumerating substructural features and hashing them into bins.

### Circular (Morgan / ECFP)

ECFP is the workhorse. The algorithm is Morgan relabelling with retention: each atom begins with an integer identifier derived from its *invariants* (element, degree, total H count, formal charge, ring membership, and — this is the "FC" variant distinction — whether it is in a ring). For $r$ iterations, each atom's identifier is replaced by a hash of its current identifier together with the sorted multiset of (bond order, neighbour identifier) pairs. Every identifier produced at every iteration is collected; the union over atoms and iterations is the feature set, hashed into $d$ bins.

ECFP4 means diameter 4, i.e. $r=2$ iterations, i.e. substructures reaching two bonds from each centre. ECFP6 ($r=3$) is also common. The naming is a persistent source of confusion: RDKit's `GetMorganFingerprint(mol, radius)` takes the *radius*, so `radius=2` is ECFP4.

FCFP replaces element-based atom invariants with pharmacophoric feature classes (donor, acceptor, aromatic, halogen, basic, acidic), producing a fuzzier fingerprint that generalizes across bioisosteres at the cost of discriminating power.

```python
from rdkit.Chem import rdFingerprintGenerator as rfg
import numpy as np

gen = rfg.GetMorganGenerator(radius=2, fpSize=2048, countSimulation=False)

def ecfp4_counts(mol, size=2048) -> np.ndarray:
    """Count fingerprint folded to `size`. Counts beat bits on most regression tasks."""
    fp = gen.GetCountFingerprint(mol)
    v = np.zeros(size, dtype=np.float32)
    for idx, count in fp.GetNonzeroElements().items():
        v[idx % size] = count
    return v
```

Two practical points. First, **count fingerprints outperform binary ones** on regression tasks often enough that counts should be the default; the AGH benchmark and most pharma-internal comparisons use count ECFP as the baseline. Second, folding to $d$ bins introduces collisions. At $d = 2048$ on drug-like molecules, a few percent of bins are collided; this degrades interpretability (a set bit no longer identifies one substructure) much more than it degrades accuracy. For interpretability, use the unfolded sparse representation and `bitInfo` to recover the atom environments:

```python
ao = rfg.AdditionalOutput()
ao.AllocateBitInfoMap()
gen.GetSparseCountFingerprint(mol, additionalOutput=ao)
# ao.GetBitInfoMap()[bit] -> ((atom_idx, radius), ...)
```

### Path-based, pharmacophoric and substructure keys

- **RDKit fingerprint / Daylight**: enumerates linear paths up to length $n$ and hashes them. Captures connectivity topology rather than local environments; complements ECFP in ensembles.
- **Atom pair**: features are (atom type, atom type, topological distance) triples. Encodes long-range topology explicitly, which ECFP does not at any practical radius. In the AGH benchmark atom pair was statistically indistinguishable from ECFP; topological torsion (four-atom paths) was significantly worse.
- **MACCS keys**: 166 hand-curated SMARTS queries. Low-dimensional, interpretable, chemically coarse. Useful as a cheap diversity descriptor, inadequate as a primary QSAR feature.
- **Pharmacophore fingerprints** (e.g. ErG, 2D/3D pharmacophore triplets): features are tuples of pharmacophoric types at given distances. Designed for scaffold hopping, where ECFP similarity collapses.

### Similarity and what it means

Tanimoto (Jaccard) on binary fingerprints is the field's default similarity. Its behaviour is strongly size-dependent: small molecules have few set bits, so Tanimoto between two small molecules is systematically lower than between two large ones with the same "chemical" relatedness. A fixed threshold (the folklore 0.85 for "similar bioactivity") is therefore not transferable across size regimes or fingerprint types; the 0.85 figure derives from specific 1990s studies on specific fingerprints and does not hold for ECFP4 counts.

For counts, use the generalized (MinMax) Tanimoto $\sum_i \min(a_i,b_i) / \sum_i \max(a_i,b_i)$. For asymmetric queries — "is this fragment contained in that molecule" — Tversky with tuned $\alpha,\beta$ is appropriate.

## Descriptors

Descriptors are scalar functions of the molecule: molecular weight, cLogP, TPSA, rotatable bond count, ring counts, fraction of sp3 carbons, Balaban and Kier–Hall topological indices, charge-distribution and surface-area terms. RDKit exposes ~210 2D descriptors; Mordred computes ~1800 (2D and 3D). They are cheap, interpretable, and collectively weak: most are highly correlated, several are undefined or degenerate for some inputs, and 3D descriptors inherit all the conformer-dependence discussed in Ch. 160.

cLogP deserves specific mention because it appears in every filter and most models. RDKit's `MolLogP` implements Wildman–Crippen atom contributions, a 1999 additive scheme fitted to ~9000 compounds. It is fast and systematically wrong for zwitterions, large macrocycles and anything outside its fitting domain. Vendor predictors (ACD, ChemAxon, Biobyte) disagree with it and with each other by more than one log unit on hard cases. If a pipeline's compound selection hinges on cLogP, know which predictor produced it.

```python
from rdkit.Chem import Descriptors, rdMolDescriptors as rdmd

def core_descriptors(mol) -> dict[str, float]:
    return {
        "mw":        Descriptors.MolWt(mol),
        "clogp":     Descriptors.MolLogP(mol),
        "tpsa":      rdmd.CalcTPSA(mol),
        "hbd":       rdmd.CalcNumHBD(mol),
        "hba":       rdmd.CalcNumHBA(mol),
        "rotb":      rdmd.CalcNumRotatableBonds(mol),
        "arom_rings": rdmd.CalcNumAromaticRings(mol),
        "fsp3":      rdmd.CalcFractionCSP3(mol),
        "heavy":     mol.GetNumHeavyAtoms(),
        "stereo":    rdmd.CalcNumAtomStereoCenters(mol),
    }
```

## Atom and bond featurization for learned models

A GNN consumes per-atom and per-bond feature vectors. The de facto standard, established by Chemprop and copied widely, is one-hot encodings of:

- atom: element (restricted vocabulary plus "other"), degree, formal charge, chiral tag, total H count, hybridization, aromaticity; plus scaled atomic mass as a real value.
- bond: bond type, conjugation, ring membership, stereo configuration.

This is about 133 atom features and 14 bond features in Chemprop's default. The vocabulary restriction matters: an element outside the list collapses into "other" and the model cannot distinguish, say, selenium from tellurium. Check the element histogram of your dataset against the featurizer vocabulary before training.

```python
from rdkit import Chem
import numpy as np

ELEMENTS = ["C","N","O","S","F","Cl","Br","I","P","B","Si","Se","other"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
       Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
       Chem.HybridizationType.SP3D2]

def onehot(x, vocab):
    v = np.zeros(len(vocab), dtype=np.float32)
    v[vocab.index(x) if x in vocab else len(vocab) - 1] = 1.0
    return v

def atom_features(a) -> np.ndarray:
    return np.concatenate([
        onehot(a.GetSymbol(), ELEMENTS),
        onehot(a.GetTotalDegree(), [0,1,2,3,4,5]),
        onehot(a.GetFormalCharge(), [-2,-1,0,1,2]),
        onehot(int(a.GetChiralTag()), [0,1,2,3]),
        onehot(a.GetTotalNumHs(), [0,1,2,3,4]),
        onehot(a.GetHybridization(), HYB + ["other"]),
        np.array([float(a.GetIsAromatic()),
                  float(a.IsInRing()),
                  a.GetMass() * 0.01], dtype=np.float32),
    ])
```

Hydrogens are normally implicit: they appear only as the `GetTotalNumHs` count. For tasks where hydrogen position matters — quantum property prediction, hydrogen-bond geometry, NMR — add explicit hydrogens (`Chem.AddHs`) and accept the roughly doubled graph size.

## Tokenization for chemical language models

Character-level tokenization of SMILES splits multi-character atom symbols (`Cl`, `Br`) and bracketed atoms (`[nH]`, `[C@@H]`) into meaningless pieces. The standard regex tokenizer from the Molecular Transformer handles atoms as units:

```python
import re
SMI_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")

def tokenize(smiles: str) -> list[str]:
    toks = SMI_RE.findall(smiles)
    assert "".join(toks) == smiles, f"tokenization lost characters: {smiles}"
    return toks
```

The assertion is not decorative: silently dropping characters is the most common bug in SMILES pipelines, and it produces a model that trains fine and is subtly wrong.

Byte-pair encoding over SMILES merges frequent substrings into subword units (`c1ccccc1` becomes one or two tokens). This shortens sequences and improves throughput, and it is what MolFormer and ChemBERTa-2 use. The merges are statistical, not chemical: a BPE token can straddle a ring-closure boundary, which makes partial-sequence constraints harder to impose during generation. For constrained or grammar-guided generation, atom-level tokenization is easier to reason about.

## What each representation makes learnable

| Representation | Encodes | Hides |
|---|---|---|
| ECFP4 counts | local substructure multiset to 2 bonds | global topology, long-range relations, 3D, exact stereo (partially) |
| Atom pair | typed atom pairs at all topological distances | ring-system identity, local environment detail |
| MACCS | presence of 166 curated motifs | everything not in the key set |
| SMILES (char/atom tokens) | full 2D graph including stereo flags | 3D; graph structure only implicitly (model must infer ring closures) |
| SELFIES | full 2D graph, always valid | same as SMILES; plus decoder is many-to-one under perturbation |
| InChI | canonical 2D identity with normalizations | conformation; tautomer distinctions merged by mobile-H layer |
| Molecular graph + features | 2D graph, explicit, with chosen featurization | anything outside the feature vocabulary; 3D |
| 3D point cloud / conformer | one geometry | the ensemble; conformer choice becomes a hyperparameter (Ch. 160) |
| Conformer ensemble + Boltzmann weights | thermally accessible geometries | solvent, protein-induced strain |

The empirical bottom line, which Ch. 157 and Ch. 158 develop with numbers: on the public property-prediction benchmarks, count ECFP with a gradient-boosted tree or random forest is a baseline that most learned representations fail to beat under scaffold splits. In the 25-model frozen-embedding benchmark, only one model (CLAMP, itself fingerprint-based) was statistically significantly better than ECFP under a Bayesian Bradley–Terry test with a practical-equivalence region; a handful — R-MAT, MolBERT, ChemBERTa-MTR, CDDD, atom pair, MAT — were practically equivalent, and the majority, including most GNN pretraining schemes, were significantly worse. On 5 of 25 datasets no model beat ECFP at all.

This is not an argument against learned representations. It is an argument that the representation question is open, that the baseline is strong, and that any claim of representational progress must be measured against count ECFP on scaffold splits with a statistical test, not against a weakened baseline on random splits.

## Representation choice as an engineering decision

Decide from the data regime and the inference budget:

- **$n < 10^3$ labels**: fingerprints plus a tree ensemble, or frozen pretrained embeddings plus a linear/RF head. Fine-tuning a transformer here overfits.
- **$10^3$–$10^5$ labels, single endpoint**: fingerprints plus GBDT and a D-MPNN (Ch. 158) are both reasonable; run both, pick by scaffold-split CV.
- **Multi-task with shared chemistry** (ADMET panels, kinase arrays): learned representations earn their keep through parameter sharing; this is where GNNs and chemical LMs show their clearest advantage.
- **Quantum / geometry-determined properties**: 3D is mandatory and the representation question becomes which equivariant architecture (Ch. 193).
- **Generation**: the representation must be decodable. SMILES with randomization augmentation for sequence models; explicit graphs or 3D point clouds for the structure-based generators of Ch. 175.
- **Billion-scale screening**: the fingerprint is the only option that fits the compute budget; see Ch. 169 for how ML-boosted screening exploits this.

Store the representation's provenance with the data: toolkit and version, standardization steps, fingerprint type, radius, size, count-vs-bit, featurizer vocabulary. A benchmark number without that provenance is not reproducible and in practice is not comparable to anyone else's.
