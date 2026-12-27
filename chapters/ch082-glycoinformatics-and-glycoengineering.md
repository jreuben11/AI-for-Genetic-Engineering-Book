# Chapter 82 - Glycoinformatics and Glycoengineering

- [What a glycan is](#what-a-glycan-is)
- [Nomenclature, formats and databases](#nomenclature-formats-and-databases)
- [Where glycans attach, and site prediction](#where-glycans-attach-and-site-prediction)
- [Glycopeptide identification from MS/MS](#glycopeptide-identification-from-msms)
- [Machine learning on glycans](#machine-learning-on-glycans)
- [Glycoengineering of antibodies](#glycoengineering-of-antibodies)

A peptide of length n drawn from 20 amino acids has 20ⁿ possibilities and exactly one way to connect each pair of residues. A glycan built from the ten monosaccharides common in mammals has, at each junction, a choice of which hydroxyl group on the acceptor residue is used (typically positions 2, 3, 4 or 6), a choice of stereochemistry at the new bond (α or β), and no restriction to a linear chain: one residue can carry several others. The structure is a tree, not a string, and the branching factor multiplies into the count. That is why glycomics has no equivalent of a sequencing run, why glycan databases hold hundreds of thousands rather than hundreds of millions of entries, and why glycan structure assignment from mass spectra is usually left at the level of composition.

## What a glycan is

A **monosaccharide** is a small polyhydroxy aldehyde or ketone, usually cyclised into a five- or six-membered ring. The ones that matter here, with the three-letter codes used throughout glycobiology:

| Code | Name | Residue formula | Residue mass (Da) |
|---|---|---|---|
| Glc | glucose | C₆H₁₀O₅ | 162.0528 |
| Gal | galactose | C₆H₁₀O₅ | 162.0528 |
| Man | mannose | C₆H₁₀O₅ | 162.0528 |
| GlcNAc | *N*-acetylglucosamine | C₈H₁₃NO₅ | 203.0794 |
| GalNAc | *N*-acetylgalactosamine | C₈H₁₃NO₅ | 203.0794 |
| Fuc | fucose | C₆H₁₀O₄ | 146.0579 |
| Neu5Ac | *N*-acetylneuraminic acid (sialic acid) | C₁₁H₁₇NO₈ | 291.0954 |

Glc, Gal and Man are *isomers*: identical atoms, identical mass, differing only in the spatial arrangement of hydroxyl groups around the ring. GlcNAc and GalNAc likewise. A mass spectrometer cannot tell them apart, which is why MS-derived compositions are written with the generic classes `Hex` (any hexose) and `HexNAc` (any *N*-acetylhexosamine) rather than with the specific sugars. Residue masses are *anhydro* masses: joining two monosaccharides eliminates one water molecule, so a free glycan's mass is the sum of residue masses plus 18.0106, and the mass a glycan adds to a peptide is the sum of residue masses alone.

A **glycosidic linkage** joins the *anomeric* carbon (C1 for hexoses, C2 for sialic acids) of one residue to a hydroxyl oxygen of another. Two facts specify it. The **anomeric configuration**, α or β, is the stereochemistry at that carbon; it determines the three-dimensional shape of the junction, so α1-4 and β1-4 linkages between the same two glucoses give starch and cellulose respectively, with no chemical relationship between them. The **linkage position** is which hydroxyl on the acceptor was used. `Gal(b1-4)GlcNAc` reads: galactose, β-configured at its C1, bonded to the oxygen on carbon 4 of *N*-acetylglucosamine.

**Branching** follows from the fact that a monosaccharide has several free hydroxyls. A single Man residue can carry one residue at its 3-position and another at its 6-position, each starting an independent branch. The graph is acyclic and has a distinguished root — the *reducing end*, the one residue whose anomeric carbon is free or attached to the protein — so a glycan is a rooted, edge-labelled, node-labelled tree.

Three biological facts constrain the space and make the problem tractable at all. Glycans are not template-encoded: no gene specifies a glycan sequence, so the structure is the output of a competing set of glycosyltransferases and glycosidases acting in the secretory pathway, and the product is a *distribution* over structures rather than one structure. The same protein from the same cell line carries dozens of different glycans at the same site — **microheterogeneity** — so "the glycan at N297" names an ensemble. And biosynthesis proceeds by stepwise extension and trimming of a common precursor, so the observed trees are a small, highly structured subset of the combinatorially possible ones.

## Nomenclature, formats and databases

Five encodings coexist and each exists for a reason.

- **SNFG** (Symbol Nomenclature for Glycans) is the drawing convention: a filled blue square for GlcNAc, a filled green circle for Man, a filled yellow circle for Gal, a red triangle for Fuc, a purple diamond for Neu5Ac, with linkage written on the connecting line. It is now mandatory in the major journals and is what a glycobiologist reads; it carries no machine-parseable semantics.
- **IUPAC-condensed** is the text form used in most tools and papers: `Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc`. Square brackets delimit branches, attached to the residue immediately to their right, and the rightmost residue is the reducing end. It is compact and human-readable, and it is ambiguous in edge cases: substituents, open-chain forms, unknown linkages and repeat units all have more than one accepted spelling.
- **GlycoCT** is an explicit, normalised connection-table format with separate residue, linkage and substituent sections. It is unambiguous and verbose, and it is what databases exchanged before WURCS.
- **WURCS** (Web3 Unique Representation of Carbohydrate Structures) is a canonical linear string designed so that one structure has exactly one representation, which makes it hashable and therefore usable as a database key. It encodes the backbone skeleton code, the modifications, and the linkage table separately.
- **GlyTouCan accessions** (`G00031MO` form) are the stable identifiers. GlyTouCan registers any structure submitted, including partially specified ones, and assigns an accession by WURCS canonicalisation, so a composition, a topology and a fully defined structure all get accessions and can be distinguished (GlyTouCan v3.0, *Nucleic Acids Res.* 2021, 49:D1529). The GlycanML benchmark reports over 240 thousand glycans in GlyTouCan (Xu et al., 2024, arXiv:2405.16206).

**GlyGen** aggregates glycan, glycosylation-site and protein data across sources and is the usual entry point for a protein-centric query; **GlyConnect** holds experimentally observed protein-glycan associations with their sources, and supplied the glycosylation-type labels in GlycanML. **UniCarb-DR** and **GlycoPOST** hold the underlying glycomics mass spectra.

Because the formats are not interconvertible without loss, a glycoinformatics pipeline that mixes sources is doing format translation whether or not it admits to it, and translation failures manifest as silently dropped linkages or collapsed branch isomers.

## Where glycans attach, and site prediction

**N-linked** glycosylation attaches GlcNAc to the side-chain nitrogen of asparagine, and it requires the **sequon** `N-X-S/T` where X is any residue except proline. The oligosaccharyltransferase complex transfers a preassembled 14-residue precursor (Glc₃Man₉GlcNAc₂) onto the sequon co-translationally, and glycosidases and transferases then trim and rebuild it, producing three outcome classes that share the invariant **Man₃GlcNAc₂ core**: *high-mannose* (trimmed but not rebuilt, Man₅₋₉GlcNAc₂), *complex* (trimmed to the core and extended with GlcNAc-Gal-Neu5Ac antennae), and *hybrid* (one arm of each).

The sequon is necessary and far from sufficient. DeepNGlyPred (Pakhrin, Aoki-Kinoshita, Caragea & KC, *Molecules* 2021, doi:10.3390/molecules26237314) notes that roughly one-third to one-half of sequons are buried and inaccessible to the transferase. Prediction therefore means classifying sequons, not finding them. On the N-GlyDE independent test set, DeepNGlyPred — a multilayer perceptron over gapped-dipeptide, PSSM and NetSurfP-2.0 structural features — reaches 88.62% sensitivity, 73.92% specificity and MCC 0.605 when trained on N-GlycositeAtlas, against N-GlyDE's 82.6%/68.9%/0.499, GlycoMine's 70.0%/73.9%/0.43 and **NetNGlyc's 84.4%/41.1%/0.265**. The NetNGlyc specificity figure is the one to note: the long-standing default predictor calls most sequons positive, which is close to no information beyond the regular expression. LMNglyPred and its O-linked counterpart replace the hand-built features with protein-language-model embeddings (Ch. 127) and are the current direction.

**O-linked** glycosylation attaches GalNAc to the hydroxyl of serine or threonine with **no sequence consensus at all**, which makes site prediction genuinely harder than the N-linked case and makes a predictor's reported accuracy strongly dependent on how its negatives were chosen. NetOGlyc and the stacked-generalisation and language-model successors operate here. Separate machinery produces O-GlcNAc (a single intracellular GlcNAc, a signalling modification rather than a secretory one) and O-mannose (abundant on α-dystroglycan), and conflating them in a training set is a label-noise problem of the kind Ch. 15 describes.

Post-translational modifications generally, including open and modification-tolerant search, are Ch. 79; this chapter covers what is specific to the branched case.

## Glycopeptide identification from MS/MS

Bottom-up glycoproteomics digests the glycoprotein and analyses intact glycopeptides, each of which is a peptide carrying one or more glycans. The search space is the product of two spaces: every candidate peptide from the protein database times every candidate glycan. A tryptic human database against a few thousand glycan compositions is several orders of magnitude larger than an ordinary peptide search (Ch. 75), and the fragment spectrum must be explained by two interleaved fragmentation processes.

Two ion families carry the glycan information.

**Oxonium ions** are low-mass charged glycan fragments that appear when the glycosidic bonds break under collisional activation. They are diagnostic of glycosylation but not of a specific structure, because any glycan containing HexNAc produces the HexNAc oxonium ion. The standard set, with monoisotopic singly-protonated m/z: HexNAc 204.0866 and its water-loss and ring-cleavage series 186.0761, 168.0655, 144.0655, 138.0550, 126.0550; Hex 163.0601; Hex-HexNAc 366.1395; dHex 147.0652; Neu5Ac 292.1027 and 274.0921; Neu5Gc 308.0976. Their relative intensities carry some class information — a strong 138.0550/144.0655 ratio distinguishes HexNAc isomers in some workflows — and their total intensity is the standard gate. MSFragger-Glyco searches a spectrum against glycan offsets only if summed oxonium intensity exceeds a threshold, by default 10% of the base peak (Polasky, Yu, Teo & Nesvizhskii, *Nat. Methods* 2020, 17:1125-1132).

**Y ions** are the complementary series: the intact peptide retaining a reducing-end-containing fragment of the glycan. Y0 is the bare peptide, Y1 the peptide plus the innermost GlcNAc, and so on up the tree. The spacing of the Y series gives the glycan composition, and its endpoint gives the peptide mass, which is what lets a search identify the peptide without knowing the glycan in advance.

The two main engines invert each other's search order. **pGlyco3** (Liu et al., *Nat. Methods* 2021, doi:10.1038/s41592-021-01306-0) is glycan-first: it indexes *Y-complementary masses* (precursor mass minus Y-ion mass), which exclude the peptide and can therefore be matched before the peptide is known, removes unreliable glycans, and only then searches the peptide. Glycopeptide-diagnostic ions (default 204.087) filter non-glycopeptide spectra and monosaccharide-diagnostic ions (163.060, 366.139 for Hex) check that a claimed monosaccharide is supported. Glycan, peptide and glycopeptide FDRs are estimated separately, with site-specific glycan localisation carrying its own SSGL-FDR and a recommended probability cutoff of 0.8 or 0.75. Reported searches run 5-40x faster than other glycoproteomic engines, and about 47 minutes against MSFragger's 240 on their mouse N-glycopeptide data. **MSFragger-Glyco** is peptide-first with a localisation-aware open search: glycans enter as mass offsets between the observed precursor and the peptide, from a user-supplied list or fully open, with b/y plus Y plus b/y+HexNAc ions for HCD and shifted c/z ions added for ETD. Reported gains on reanalysed public data: 43,998 glycoPSMs versus 24,099 originally reported on mouse brain N-glycan data (PXD011533), 77,236 versus 34,978 on kidney O-glycan data (PXD009476) with 12 compositions and 143,136 with 300, and 6.6-fold and 3.7-fold increases on serum and T-cell data. Searches took about 1.5 minutes per raw file on six cores. **Byonic** is the commercial peptide-first engine and the long-standing comparator.

The critical limitation is shared and is not an implementation detail. A mass offset identifies a **composition**, not a structure. Hex₅HexNAc₄ is consistent with a biantennary complex glycan, with several branch and linkage isomers of it, and with hybrid structures of the same formula, and every one of them has the same precursor mass and the same Y-series spacings. pGlyco3 stores glycans as canonical structure strings and ships a mouse N-glycan database of 1,234 compositions against 6,662 structures, but the search discriminates compositions. Polasky et al. state plainly that MSFragger-Glyco's mass-offset approach identifies compositions and masses rather than structures, that multiple glycans on one peptide are treated as a single combined mass which limits site localisation, and that glycan FDR is not explicitly controlled, FDR being enforced at the PSM and protein levels instead. Resolving structure needs either exoglycosidase digestion arrays, separation that distinguishes isomers (porous graphitised carbon LC, ion mobility), or MSⁿ on released glycans. A paper reporting "Hex5HexNAc4Fuc1 at N297" has reported a composition; a figure drawing an SNFG cartoon of a specific biantennary structure from that evidence has added an assumption.

```python
# Glycans as trees: IUPAC-condensed parsing, composition, mass, oxonium
# detection and the Y-ion series.
import itertools
import re
import numpy as np

RESIDUE_MASS = {                  # anhydro (in-chain) monoisotopic masses, Da
    "Hex": 162.052824, "HexNAc": 203.079373, "dHex": 146.057909,
    "NeuAc": 291.095417, "NeuGc": 307.090331, "Pen": 132.042259,
}
SYNONYM = {"Glc": "Hex", "Gal": "Hex", "Man": "Hex", "GlcNAc": "HexNAc",
           "GalNAc": "HexNAc", "Fuc": "dHex", "Neu5Ac": "NeuAc",
           "Neu5Gc": "NeuGc", "Xyl": "Pen"}
WATER, PROTON = 18.0105646, 1.00727646

OXONIUM = {                       # singly protonated glycan fragment ions, m/z
    "HexNAc": 204.086649, "HexNAc-H2O": 186.076085, "HexNAc-2H2O": 168.065520,
    "HexNAc-144": 144.065520, "HexNAc-138": 138.054955, "HexNAc-126": 126.054955,
    "Hex": 163.060100, "dHex": 147.065186, "Hex-HexNAc": 366.139473,
    "NeuAc": 292.102681, "NeuAc-H2O": 274.092116, "NeuGc": 308.097596,
    "dHex-HexNAc": 350.144558,
}

class Mono:
    __slots__ = ("name", "kind", "children", "link_to_parent")
    def __init__(self, name):
        self.name, self.kind = name, SYNONYM.get(name, name)
        self.children, self.link_to_parent = [], None
    def __repr__(self):
        return f"{self.name}({self.link_to_parent or 'reducing-end'})"

TOKEN = re.compile(r"\(([ab?][0-9?]-[0-9?])\)|\[|\]|([A-Z][A-Za-z0-9]*)")

def parse_iupac(s):
    """IUPAC-condensed -> tree rooted at the reducing end. The scan runs right
    to left: brackets delimit branches on the residue immediately to their right."""
    toks = []
    for m in TOKEN.finditer(s.replace(" ", "")):
        link, res = m.group(1), m.group(2)
        toks.append(("LINK", link) if link else
                    ("RES", res) if res else ("BRACK", m.group(0)))
    root = parent = pending = None
    stack = []
    for kind, val in reversed(toks):
        if kind == "RES":
            node = Mono(val)
            if parent is None:
                root = node
            else:
                node.link_to_parent = pending
                parent.children.append(node)
            parent, pending = node, None
        elif kind == "LINK":
            pending = val
        elif val == "]":
            stack.append(parent)          # entering a branch of `parent`
        else:
            parent = stack.pop()          # "[": branch closed, restore the trunk
    return root

def walk(node):
    yield node
    for c in node.children:
        yield from walk(c)

def composition(root):
    comp = {}
    for n in walk(root):
        comp[n.kind] = comp.get(n.kind, 0) + 1
    return comp

def glycan_mass(root, free_reducing_end=True):
    """Sum of residue masses; +H2O for a free glycan, +0 as a peptide modification."""
    m = sum(RESIDUE_MASS[n.kind] for n in walk(root))
    return m + (WATER if free_reducing_end else 0.0)

def rooted_subtrees(node):
    """Every connected subtree containing `node` - the glycan fragments that
    stay attached to the peptide and so generate Y ions."""
    per_child = [[None] + rooted_subtrees(c) for c in node.children]
    out = []
    for combo in (itertools.product(*per_child) if per_child else [()]):
        nodes = [node]
        for part in combo:
            if part is not None:
                nodes += part
        out.append(nodes)
    return out

def y_ion_series(root, peptide_mass, charge=1):
    """Y ions keyed by composition. `degeneracy` counts the distinct subtrees
    mapping to each composition: that count is exactly the structural
    information the Y series cannot recover."""
    ions = {"Y0": {"mz": (peptide_mass + charge * PROTON) / charge, "degeneracy": 1}}
    for sub in rooted_subtrees(root):
        comp = {}
        for n in sub:
            comp[n.kind] = comp.get(n.kind, 0) + 1
        label = "Y[" + "".join(f"{k}{v}" for k, v in sorted(comp.items())) + "]"
        dm = sum(RESIDUE_MASS[k] * v for k, v in comp.items())
        if label in ions:
            ions[label]["degeneracy"] += 1
        else:
            ions[label] = {"mz": (peptide_mass + dm + charge * PROTON) / charge,
                           "degeneracy": 1}
    return ions

def detect_oxonium(mz, intensity, tol_ppm=20.0, frac_threshold=0.10):
    """MSFragger-Glyco's gate: summed oxonium intensity above a fraction of the
    base peak marks the spectrum as glycan-bearing (default 10%)."""
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    base = intensity.max() if intensity.size else 1.0
    found, total = {}, 0.0
    for name, target in OXONIUM.items():
        hit = np.abs(mz - target) <= target * tol_ppm * 1e-6
        if hit.any():
            i = int(np.argmax(np.where(hit, intensity, -np.inf)))
            found[name] = (float(mz[i]), float(intensity[i] / base))
            total += intensity[i]
    return {"ions": found, "oxonium_fraction": float(total / base),
            "is_glycopeptide": bool(total / base >= frac_threshold)}

if __name__ == "__main__":
    core = "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc"
    man9 = ("Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)"
            "[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc")
    for s in (core, man9):
        t = parse_iupac(s)
        print(composition(t), "modification mass",
              round(glycan_mass(t, free_reducing_end=False), 4))
    ions = y_ion_series(parse_iupac(core), peptide_mass=1200.6)
    for label, d in sorted(ions.items(), key=lambda kv: kv[1]["mz"]):
        print(f"  {label:18s} {d['mz']:10.4f}  from {d['degeneracy']} subtree(s)")
    r = detect_oxonium([126.055, 138.055, 168.0655, 204.0866, 366.1395, 1201.607],
                       [120., 200., 400., 1000., 300., 150.])
    print("oxonium fraction", round(r["oxonium_fraction"], 3),
          "glycopeptide:", r["is_glycopeptide"])
```

Man₉GlcNAc₂ comes out at 1864.6342 Da as a peptide modification, the canonical value. The trimannosyl core yields six distinct rooted subtrees collapsing to five compositions plus Y0, because the two single-Man fragments are isobaric: the `degeneracy` field counts exactly the structures a Y series cannot distinguish, and it grows combinatorially with antenna count.

## Machine learning on glycans

Glycans are the natural case for relational graph networks, and the benchmark results confirm it rather than merely motivating it. **SweetNet** (Burkholz, Quackenbush & Bojar, *Cell Rep.* 2021, PMID 34133929) represents a glycan as a graph with monosaccharide and linkage nodes and applies graph convolutions, trained for species prediction and immunogenicity. **glycowork** is the Python package that package and its successors ship in, and is the practical interface for motif extraction, biosynthetic-network construction and SNFG drawing.

**GlycanML** (Xu, Geng, Zhang, Yang, Tang & Zhang, 2024, arXiv:2405.16206) is the benchmark that makes the comparison sayable: 11 tasks over glycan taxonomy at eight levels (13,209 glycans from SugarBase, 4 to 1,737 classes), immunogenicity (1,320 glycans, AUPRC), glycosylation type (1,683 glycans from GlyConnect, three-way, Macro-F1) and protein-glycan interaction (564,647 pairs from LectinOracle, Spearman ρ), with splits designed against leakage: taxonomy, immunogenicity and glycosylation-type splits leave out whole motif-frequency clusters, and the interaction split clusters proteins by MMseqs2 at 50% identity so test lectins are unseen (Ch. 14).

The headline results, from Table 2 of that paper:

| Model | Species Macro-F1 | Immunogenicity AUPRC | Glycosylation Macro-F1 | Interaction ρ |
|---|---|---|---|---|
| Shallow CNN (2 layers) | 0.115 | 0.776 | 0.898 | 0.261 |
| Transformer (4 layers) | 0.047 | 0.856 | 0.729 | 0.244 |
| GCN (homogeneous) | 0.080 | 0.688 | 0.914 | 0.233 |
| RGCN (multi-relational) | **0.146** | 0.780 | **0.948** | 0.262 |
| CompGCN (multi-relational) | 0.138 | 0.692 | 0.945 | 0.257 |
| Graphormer (all-atom) | 0.054 | 0.637 | 0.856 | 0.211 |

Three findings matter. Multi-relational GNNs win — RGCN is best on 6 of 11 tasks and first by weighted mean rank — because treating each glycosidic linkage type as a distinct relation is the right inductive bias, and homogeneous GNNs that ignore linkage identity rank 6th, 7th and 8th while the heterogeneous ones rank 1st and 2nd. A two-layer CNN over the tokenised IUPAC string is competitive, ranking in the top three on 5 of 11 tasks, which should temper claims that glycan topology modelling is indispensable. And the all-atom small-molecule encoders that dominate molecular property prediction rank *last*: Graphormer and GraphGPS are built for tens of atoms and a glycan has hundreds. The absolute numbers are also a warning: 0.146 Macro-F1 at species level and ρ = 0.262 on lectin binding are not the numbers of a solved problem, and the taxonomy tasks degrade monotonically from domain (0.63) to species as the class count grows.

Later work pushes on each axis: hierarchical message passing with multi-scale pretraining for all-atom glycan structures (arXiv:2506.01376), higher-order message passing over glycan topology (arXiv:2409.13467), WURCS-based heterogeneous pretraining for structurally ambiguous glycans (bioRxiv 10.64898/2026.11.22.767969), and glycan-aware diffusion for glycoprotein structure prediction (bioRxiv 10.64898/2026.07.16.738959). **LectinOracle** supplies the protein-glycan interaction data used above by pairing an ESM-1b protein representation with a glycan graph representation, which is also the architecture GlycanML uses for that task.

Glycan-protein interaction modelling has a structural problem beyond the representation. Lectin binding sites are shallow and solvent-exposed, affinities for single glycans are weak (millimolar to micromolar), and biological avidity comes from multivalency — many weak sites engaging many glycan copies on a glycocalyx. A model trained on glycan-array fluorescence is predicting an avidity-dominated readout from a monovalent structure, so its numbers do not transfer to a cell-surface setting without an explicit valency model.

```python
# Relational graph convolution over glycan trees, in JAX. One relation per
# glycosidic linkage type and direction, which is the inductive bias GlycanML
# finds decisive.
import jax
import jax.numpy as jnp

def init_rgcn(key, n_rel, d_in, d_out, n_basis=4):
    """Basis decomposition (Schlichtkrull et al. 2018): the n_rel relation
    matrices are combinations of n_basis shared bases, so a rare linkage type
    is not fitted from scratch."""
    k1, k2, k3 = jax.random.split(key, 3)
    s = (2.0 / (d_in + d_out)) ** 0.5
    return {"bases": jax.random.normal(k1, (n_basis, d_in, d_out)) * s,
            "coeff": jax.random.normal(k2, (n_rel, n_basis)) * 0.5,
            "self": jax.random.normal(k3, (d_in, d_out)) * s,
            "bias": jnp.zeros((d_out,))}

def rgcn_layer(params, H, src, dst, rel, n_rel):
    """H (n, d_in) monosaccharide features; src/dst/rel give directed edges.
    Messages W_rel @ h_src are mean-pooled per (destination, relation) pair,
    summed over relations, and added to a self-loop term."""
    W = jnp.einsum("rb,bio->rio", params["coeff"], params["bases"])
    msg = jnp.einsum("eio,ei->eo", W[rel], H[src])
    n = H.shape[0]
    key = dst * n_rel + rel
    counts = jnp.zeros(n * n_rel).at[key].add(1.0)
    msg = msg / jnp.maximum(counts[key], 1.0)[:, None]
    agg = jnp.zeros((n, W.shape[-1])).at[dst].add(msg)
    return jax.nn.relu(agg + H @ params["self"] + params["bias"])

def tree_to_graph(root, mono_vocab, link_vocab):
    """Both directions per glycosidic bond. The tree is directed from the
    reducing end, but a residue's role depends on what sits above it, so
    messages must travel towards the root as well as away from it."""
    nodes = list(walk(root))
    index = {id(n): i for i, n in enumerate(nodes)}
    x = jnp.array([[1.0 if mono_vocab[n.kind] == j else 0.0
                    for j in range(len(mono_vocab))] for n in nodes])
    src, dst, rel, R = [], [], [], len(link_vocab)
    for n in nodes:
        for c in n.children:
            r = link_vocab[c.link_to_parent]
            src += [index[id(c)], index[id(n)]]
            dst += [index[id(n)], index[id(c)]]
            rel += [r, r + R]                     # child->parent, parent->child
    return x, jnp.array(src), jnp.array(dst), jnp.array(rel), 2 * R

def readout(H):
    return jnp.concatenate([H.mean(0), H.max(0)])

if __name__ == "__main__":
    glycans = [
        "Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc",
        "Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]"
        "Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc",
        "Gal(b1-3)GalNAc",
    ]
    trees = [parse_iupac(s) for s in glycans]
    monos = sorted({n.kind for t in trees for n in walk(t)})
    links = sorted({n.link_to_parent for t in trees for n in walk(t)
                    if n.link_to_parent})
    mv = {m: i for i, m in enumerate(monos)}
    lv = {l: i for i, l in enumerate(links)}
    p1 = init_rgcn(jax.random.PRNGKey(0), 2 * len(lv), len(mv), 32)
    p2 = init_rgcn(jax.random.PRNGKey(1), 2 * len(lv), 32, 32)
    for s, t in zip(glycans, trees):
        x, src, dst, rel, R = tree_to_graph(t, mv, lv)
        h = rgcn_layer(p2, rgcn_layer(p1, x, src, dst, rel, R), src, dst, rel, R)
        print(f"{x.shape[0]:2d} residues, {src.shape[0]:2d} directed edges -> "
              f"embedding {readout(h).shape}   {s[:38]}")
```

Edges must be bidirectional. A glycan tree is directed from the reducing end outwards, but whether a terminal Gal is capped by sialic acid changes what the residues beneath it mean, so one-directional message passing starves the core of information from the antennae.

## Glycoengineering of antibodies

Human IgG carries a single conserved N-glycan on each heavy chain at **Asn297** in the CH2 domain of the Fc. It is buried between the two CH2 domains, it holds them apart, and removing it collapses the Fc into a closed conformation that no longer engages Fcγ receptors. It is therefore a structural component, not a decoration, and small changes to it move effector function measurably. Fc engineering as a format decision is Ch. 383, developability Ch. 389.

**Core fucose** — a Fuc α1-6 on the innermost GlcNAc — is the single largest lever. Removing it raises FcγRIIIa affinity and antibody-dependent cell-mediated cytotoxicity (ADCC). Reported magnitudes differ by assay and should be quoted with their source: Ferrara et al. (*PNAS* 2011, PMC3258418) describe the effect as a >50-fold ADCC enhancement, citing Shields et al. (2002) and Shinkawa et al. (2003); the review of Boune, Hu, Epstein & Khawli (*Antibodies* 2020, 9(2):22) states "about 100-fold greater ADCC" for afucosylated anti-HER2 and a 100-fold increase for a nonfucosylated anti-CD20 over non-glycoengineered rituximab. The structural basis is unusual: Ferrara et al. report a 1,218 Å² contact area for the nonfucosylated FcγRIIIa complex against 800-887 Å² in fucosylated structures, the difference arising from a carbohydrate-carbohydrate interaction between the Fc glycan and the receptor's own Asn162 glycan that core fucose sterically blocks. Core fucose is present on over 80% of serum IgG and over 90% of CHO-produced recombinant IgG, so the engineering problem is removal rather than addition.

The other levers, with the same review as source unless noted:

- **Bisecting GlcNAc**, added by GnT-III (MGAT3), raises ADCC 10-30 fold; Hodoniczky et al. reported about 10-fold, and Shinkawa et al. argued that most of the apparent effect is really fucose loss, since bisecting GlcNAc impedes core fucosylation. About 10% of serum IgG carries it; CHO-produced antibodies do not.
- **High-mannose** glycoforms are about 0.1% of serum IgG and can reach 10% of a recombinant product. They are cleared faster in mice and in humans, give higher ADCC and lower C1q binding and complement-dependent cytotoxicity (CDC). The clearance result is not uniform across studies — Millward et al. found no significant murine half-life difference — and one explanation attributes the human half-life change to glycan cleavage rather than to mannose-receptor uptake.
- **Terminal galactose** raises C1q binding and CDC as its content rises, without affecting ADCC.
- **Sialylation** correlates with reduced ADCC and FcγRIIIa binding, and is the basis of the anti-inflammatory activity of intravenous immunoglobulin reported by Kaneko et al. Human serum IgG is about 11-15% sialylated. No fold-change figures are given in that review and the mechanism remains contested.

Production hosts implement these choices at the cell-line level (Ch. 349). **FUT8-knockout CHO** removes the only mammalian enzyme performing core fucosylation and yields fully afucosylated product; it is the Potelligent platform, with up to ten antibodies from it studied in human trials as of 2011, and mogamulizumab reported overall response rates of 39% in relapsed/refractory cutaneous T-cell lymphoma (phase I/II) and 50% in relapsed adult T-cell leukaemia-lymphoma (pivotal phase II) (Matsushita, *Korean J. Hematol.* 2011, 46:148-150). **Lec13** CHO is a fucosylation-deficient mutant used for the same purpose at research scale. **GnT-III overexpression** is the alternative route, producing bisected and incidentally afucosylated glycans. **Glycoengineered *Pichia pastoris*** replaces the fungal hypermannosylation pathway with the human one, and was shown to produce complex terminally sialylated glycoproteins (Hamilton et al., *Science* 2006, PMID 16960007), giving a yeast host with mammalian-type glycans and a much narrower glycoform distribution than CHO.

**Biosimilar comparability** is where glycan analytics becomes regulatory. The glycan profile is a critical quality attribute, it is host- and process-dependent, and it is not specified by the amino-acid sequence, so a biosimilar's glycan distribution is what its process produces rather than what its developer chose. Nupur, Chhabra, Dash & Rathore (*mAbs* 2018, 10:143-158) profiled five rituximab biosimilars against the Ristova reference by HILIC-QTOF-MS of procainamide-labelled glycans and reported, among others, high-mannose at 3.1% versus 0% and afucosylation at 2.4% versus 0.6% for one product, and galactosylation at 26.4% versus 6.9% for another. Given that afucosylation of a few percent is enough to shift ADCC, and that galactosylation shifts CDC, these are differences in a functional attribute, not in an analytical fingerprint. The paper's own description of them moves between "minor differences requiring further characterisation" and "significant differences with respect to glycosylation profile", which is a fair summary of the state of the comparability question: the measurement is routine, the acceptance criteria are not, and no published range states how much glycan drift a given indication tolerates.
