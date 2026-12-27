# Chapter 11 - Representing Structure

- [Coordinates](#coordinates)
- [Distance and contact maps](#distance-and-contact-maps)
- [Internal coordinates](#internal-coordinates)
- [Frames and SE(3) representations](#frames-and-se3-representations)
- [Pairwise representations](#pairwise-representations)
- [Voxels and point clouds](#voxels-and-point-clouds)
- [Molecular graphs](#molecular-graphs)
- [Choosing](#choosing)

Structure is geometry, and geometry has symmetries that a representation either respects or forces the model to learn. A protein's function is unchanged by translating or rotating it; a molecule's energy is unchanged by permuting identical atoms. Choosing a representation is largely choosing which of these invariances are free and which must be paid for in data.

The relevant groups: **E(3)** (rotations, reflections, translations), **SE(3)** (rotations and translations, no reflections — the physical group, since chirality is real and a mirror-image protein is a different molecule), and **permutation** of identical nodes. A representation is *invariant* if the output is unchanged under the group action, *equivariant* if the output transforms correspondingly. Prediction of a scalar (energy, binding affinity, a classification) wants invariance; prediction of geometry (coordinates, forces, a docked pose) wants equivariance.

## Coordinates

The raw representation: $N \times 3$ Cartesian coordinates with per-atom type. Complete, exact, and equivariant to nothing — a translated copy is a different tensor. Operating on coordinates directly requires either explicit data augmentation (costly and only approximate), canonicalization to a reference frame (brittle, and ill-defined for symmetric or disordered structures), or an architecture built to be equivariant.

For proteins, coordinate representation granularity is a real choice:

- **Cα only** — one point per residue, 3 numbers. Enough for fold topology and contact geometry; loses side chains and backbone orientation.
- **Backbone** — N, Cα, C, O. Enough to define residue frames and secondary structure, and the usual output of a structure generator before side-chain packing.
- **All-atom** — needed for anything involving chemistry, interfaces, or packing, which means anything about binding or catalysis. Side-chain placement adds per-residue torsions (χ₁-χ₄) rather than free coordinates, since bond lengths and angles are essentially fixed.

## Distance and contact maps

Replace coordinates with pairwise distances: $D_{ij} = \lVert x_i - x_j \rVert$. This is invariant to SE(3) and to reflection by construction, which is both its appeal and its defect — a distance matrix cannot distinguish a structure from its mirror image, so it loses chirality, which is essential (L-amino acids, D-sugars, drug enantiomers with different pharmacology).

Contact maps binarize distances at a threshold, conventionally 8 Å between Cβ atoms (Cα for glycine). They were the output of the covariation-based generation of structure prediction (Ch. 5) and remain a useful intermediate and a compact structural fingerprint.

Recovering coordinates from distances is classical multidimensional scaling, exact when the matrix is a true Euclidean distance matrix and approximate otherwise; the chirality ambiguity shows up as a sign choice that MDS cannot resolve.

```python
import numpy as np

def distance_matrix(X: np.ndarray) -> np.ndarray:
    """X: (N, 3). Numerically stable pairwise distances."""
    return np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)

def coords_from_distances(D: np.ndarray, dim: int = 3) -> np.ndarray:
    """Classical MDS. Exact for a Euclidean distance matrix up to an
    arbitrary rigid motion AND an arbitrary reflection: chirality is not
    recoverable from distances alone."""
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J                 # double centering
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:dim]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0.0))

def chirality_sign(X: np.ndarray, quad: tuple[int, int, int, int]) -> float:
    """Signed volume of a tetrahedron; the quantity distances discard."""
    i, j, k, l = quad
    return float(np.dot(np.cross(X[j] - X[i], X[k] - X[i]), X[l] - X[i]))
```

Distance **binning** rather than regression is the usual practical choice for predicting maps — AlphaFold2's distogram head predicts a categorical distribution over 64 distance bins, which calibrates uncertainty and handles the multimodality of a distance that could be either a contact or not. The same trick is used for predicted aligned error.

## Internal coordinates

A chain can be specified by bond lengths, bond angles and torsions instead of Cartesian coordinates. Since bond lengths and angles are nearly constant, the degrees of freedom collapse to torsions: φ, ψ, ω per residue for the backbone (Ch. 5) plus χ angles per side chain. This is inherently SE(3)-invariant, compact, and the natural parameterization for sampling (it is what Rosetta's fragment assembly and most MD in torsion space use).

The problem is error accumulation. Reconstructing Cartesian coordinates requires sequential composition of transformations along the chain (the NeRF algorithm), so a small torsion error early in the chain produces a large coordinate displacement at the far end — the lever-arm effect. Torsion-space models therefore predict local geometry well and global geometry badly, which is why end-to-end structure prediction moved to frame-based and coordinate-based outputs with a global loss.

```python
def place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray,
               bond: float, angle: float, torsion: float) -> np.ndarray:
    """NeRF: place atom d given a-b-c and internal coordinates (radians)."""
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.stack([bc, np.cross(n, bc), n], axis=1)      # (3, 3) local frame
    d2 = np.array([-bond * np.cos(angle),
                   bond * np.sin(angle) * np.cos(torsion),
                   bond * np.sin(angle) * np.sin(torsion)])
    return c + m @ d2
```

## Frames and SE(3) representations

The representation that made end-to-end structure prediction work: attach a local rigid frame to each residue, so the structure becomes a set of elements of SE(3) — a rotation $R_i \in SO(3)$ and a translation $t_i \in \mathbb{R}^3$ per residue — rather than a cloud of points. AlphaFold2 calls this the "residue gas": frames are predicted independently and refined, with the chain constraint imposed by loss rather than by construction, which removes the lever-arm problem entirely.

The frame is built from the backbone N, Cα, C atoms by Gram-Schmidt, with Cα as the origin.

```python
import jax.numpy as jnp

def residue_frames(N: jnp.ndarray, CA: jnp.ndarray, C: jnp.ndarray):
    """Gram-Schmidt frames from backbone atoms (AlphaFold2 convention).
    N, CA, C: (..., 3). Returns R: (..., 3, 3), t: (..., 3)."""
    v1 = C - CA
    v2 = N - CA
    e1 = v1 / jnp.linalg.norm(v1, axis=-1, keepdims=True)
    u2 = v2 - (jnp.sum(e1 * v2, axis=-1, keepdims=True)) * e1
    e2 = u2 / jnp.linalg.norm(u2, axis=-1, keepdims=True)
    e3 = jnp.cross(e1, e2)
    R = jnp.stack([e1, e2, e3], axis=-1)        # columns are basis vectors
    return R, CA

def to_local(R: jnp.ndarray, t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Global point -> frame-local coordinates. Invariant under global SE(3)."""
    return jnp.einsum("...ji,...j->...i", R, x - t)

def compose(R1, t1, R2, t2):
    """Frame composition: (R1,t1) o (R2,t2)."""
    return R1 @ R2, jnp.einsum("...ij,...j->...i", R1, t2) + t1

def invert(R, t):
    Rt = jnp.swapaxes(R, -1, -2)
    return Rt, -jnp.einsum("...ij,...j->...i", Rt, t)
```

**Invariant Point Attention** is the mechanism that uses these: queries, keys and values include 3D points expressed in each residue's local frame, projected into the global frame for comparison and back into the local frame of the attending residue. Because every geometric quantity entering the attention logits is a distance between points mapped through frames, the attention is invariant under a global rigid motion while the predicted points are equivariant.

```python
def ipa_geometric_logits(R, t, q_pts, k_pts, gamma, w_c):
    """Distance term of Invariant Point Attention.
    q_pts, k_pts: (N, H, P, 3) points in each residue's LOCAL frame.
    Mapping local -> global makes the squared distance globally invariant."""
    def to_global(pts):
        return jnp.einsum("...ij,nhpj->nhpi", R, pts) + t[:, None, None, :]
    qg, kg = to_global(q_pts), to_global(k_pts)
    d2 = jnp.sum((qg[:, None] - kg[None, :]) ** 2, axis=-1)   # (N, N, H, P)
    return -0.5 * gamma[None, None, :] * w_c * jnp.sum(d2, axis=-1)
```

Rotation parameterization matters for the prediction head. A $3\times3$ matrix is over-parameterized and must be orthogonalized; Euler angles have gimbal lock; unit quaternions are a double cover of SO(3) (so $q$ and $-q$ are the same rotation, which confuses a regression loss); axis-angle and the 6D continuous representation (predict two vectors, Gram-Schmidt them) avoid the discontinuity that makes 3- and 4-parameter representations hard to regress. AlphaFold2 predicts an unnormalized quaternion update with the scalar part fixed to 1, which restricts each update to a small rotation and sidesteps the double cover.

For generative models over structure, the relevant object is a probability distribution on SE(3)^N: diffusion and flow-matching models define noising processes on SO(3) (via the IGSO(3) distribution or geodesic interpolation) and on $\mathbb{R}^3$ separately, which is the construction behind FrameDiff, RFdiffusion and the flow-matching variants in Track B.

## Pairwise representations

Alongside per-node features, maintain an $N \times N \times c$ tensor of edge features. This is the single most important architectural idea in structure prediction: the pair representation holds hypotheses about relative geometry, and updating it with a consistency constraint is what propagates information between distant residues.

The consistency constraint is the **triangle inequality**. If $i$ and $j$ are close and $j$ and $k$ are close, then $i$ and $k$ cannot be far. AlphaFold2's triangular multiplicative updates and triangular self-attention impose exactly this: every update to edge $(i,j)$ draws on edges $(i,k)$ and $(k,j)$ for all $k$. The cost is $O(N^3)$ in time and $O(N^2)$ in memory, which is the dominant resource constraint in structure prediction and the reason inference on long chains and large complexes needs chunked evaluation and recycling rather than a single pass (Ch. 16).

```python
def triangle_multiplicative_outgoing(z, w_a, w_b, w_g, w_out):
    """AlphaFold2 Algorithm 11, outgoing edges.
    z: (N, N, c). Each updated edge (i,j) aggregates over all k.
    This is the term that enforces geometric consistency on the pair tensor."""
    a = jax.nn.sigmoid(z @ w_g) * (z @ w_a)     # (N, N, c)
    b = jax.nn.sigmoid(z @ w_g) * (z @ w_b)
    out = jnp.einsum("ikc,jkc->ijc", a, b)       # O(N^3 c)
    return (jax.nn.sigmoid(z @ w_g) * out) @ w_out
```

For complexes, the pair representation generalizes to inter-chain blocks, and the main failure mode of structure predictors on complexes is a confident but wrong relative orientation — the pair tensor is self-consistent and still wrong, which is why interface confidence (ipTM, PAE at the interface) is reported separately from per-residue confidence and why using pLDDT alone to judge a complex is an error.

## Voxels and point clouds

**Voxel grids** discretize space into a 3D array with channels for atom type or occupancy, which makes 3D CNNs directly applicable. Used for binding-site detection, ligandability prediction and pocket segmentation, and for cryo-EM density (where the data is already a grid). The drawbacks are cubic memory in resolution, the lack of rotational equivariance (a rotated molecule is a different grid, so augmentation or group-convolutional architectures are needed), and the arbitrariness of grid alignment. Cryo-EM map interpretation is the application where voxels are not a choice but the native format.

**Point clouds** — atoms as points with features, no grid and no edges — are handled by architectures that are equivariant by construction: tensor-field networks and e3nn-style models using spherical harmonics and Clebsch-Gordan tensor products for exact E(3) equivariance at higher cost; EGNN and similar models using only invariant quantities (relative distances) to update coordinates, which gives equivariance cheaply at the price of expressivity; and the family of equivariant transformers (Equiformer, and the architectures underlying current machine-learned interatomic potentials) in between. Which trade-off is right depends on whether angular information matters: for molecular energies and forces it does, and higher-order spherical tensors pay for themselves (Track D).

## Molecular graphs

Small molecules are naturally graphs: atoms as nodes, bonds as edges, with node features (element, formal charge, hybridization, aromaticity, ring membership, chirality tag) and edge features (bond order, ring membership, stereochemistry). This is the dominant representation for cheminformatics ML, and RDKit is the standard toolkit (Track C).

```python
from rdkit import Chem
import numpy as np

ATOMS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
       Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
       Chem.HybridizationType.SP3D2]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
         Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]

def onehot(value, choices):
    v = [0] * (len(choices) + 1)
    v[choices.index(value) if value in choices else len(choices)] = 1
    return v

def mol_to_graph(mol: Chem.Mol):
    """Node features, edge index (2, 2E) with both directions, edge features."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    nodes = []
    for a in mol.GetAtoms():
        nodes.append(
            onehot(a.GetSymbol(), ATOMS)
            + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + onehot(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + onehot(a.GetHybridization(), HYB)
            + [float(a.GetIsAromatic()), float(a.IsInRing())]
            + onehot(str(a.GetChiralTag()), ["CHI_TETRAHEDRAL_CW",
                                             "CHI_TETRAHEDRAL_CCW"])
        )
    src, dst, efeat = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = (onehot(b.GetBondType(), BONDS)
             + [float(b.GetIsConjugated()), float(b.IsInRing())]
             + onehot(str(b.GetStereo()), ["STEREOZ", "STEREOE"]))
        src += [i, j]; dst += [j, i]; efeat += [f, f]
    return (np.array(nodes, dtype=np.float32),
            np.array([src, dst], dtype=np.int64),
            np.array(efeat, dtype=np.float32))
```

Two limitations of the 2D graph are structural. It does not represent conformation, so any property depending on 3D shape (binding pose, shape-based similarity, conformer-dependent energies) requires embedding conformers (ETKDG in RDKit) and then a 3D representation. And message-passing GNNs are bounded in expressive power by the 1-Weisfeiler-Lehman test, so they cannot distinguish certain non-isomorphic graphs — in chemistry this bites for ring systems and symmetric substitution patterns, and the standard remedies are substructure counts as extra features, higher-order GNNs, or simply including 3D coordinates.

Stereochemistry deserves explicit care: it is not representable in a plain undirected graph with scalar features, it changes pharmacology, and it is the most common silent error in molecular datasets. SMILES strings, the common serialization, encode it (`@`/`@@`, `/`/`\`) but are not canonical across toolkits, which makes string-level deduplication unreliable — InChI or canonical SMILES from one fixed toolkit version is the dedup key.

## Choosing

| Task | Representation |
|---|---|
| Fold classification, structural search | contact map, or a learned structural alphabet (Foldseek 3Di) |
| Structure prediction | frames + pair representation, distogram output |
| Structure generation | SE(3) frames with a diffusion or flow process |
| Binding-site detection | voxel grid or surface point cloud |
| Energies and forces | equivariant point cloud with angular features |
| Molecular property prediction | 2D graph, plus 3D conformers where shape matters |
| Cryo-EM interpretation | voxel density (no choice) |
| Protein-ligand interaction | all-atom graph or point cloud across both |

The recurring error is adopting a representation that discards a symmetry the task depends on — chirality in distance maps, conformation in 2D graphs, interface orientation confidence in per-residue scores — and then attributing the resulting failure to the model.
