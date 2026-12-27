# Chapter 91 - Natural Product Discovery

- [Why spectral similarity is the dereplication substrate](#why-spectral-similarity-is-the-dereplication-substrate)
  - [The modified cosine](#the-modified-cosine)
  - [Learned alternatives](#learned-alternatives)
- [The molecular network](#the-molecular-network)
  - [Feature-based molecular networking](#feature-based-molecular-networking)
  - [Substructure discovery by topic modelling](#substructure-discovery-by-topic-modelling)
  - [Annotation propagation and how it goes wrong](#annotation-propagation-and-how-it-goes-wrong)
- [From gene cluster to structure](#from-gene-cluster-to-structure)
  - [NRPS monomer prediction](#nrps-monomer-prediction)
  - [PKS oxidation state and tailoring](#pks-oxidation-state-and-tailoring)
  - [RiPPs: the genetics predict the core, not the product](#ripps-the-genetics-predict-the-core-not-the-product)
- [Strain prioritisation](#strain-prioritisation)
- [Linking gene clusters to detected metabolites](#linking-gene-clusters-to-detected-metabolites)
  - [The co-occurrence statistic](#the-co-occurrence-statistic)
- [Metagenomic clusters and the unculturable producer](#metagenomic-clusters-and-the-unculturable-producer)

A crude microbial extract analysed by LC-MS/MS yields thousands of features, and almost every one that can be identified is a compound somebody has already published. The cost of a discovery programme is therefore set not by detection but by *dereplication*: deciding, as early and as cheaply as possible, that a signal corresponds to a known molecule so that the strain, the fraction and the purification effort can be abandoned. The methods below all exist to move that decision earlier in the pipeline, ideally to the point where only genome sequence and an MS/MS file are in hand, before a litre of culture has been extracted.

A *natural product* (equivalently, specialised or secondary metabolite) is a small molecule an organism makes that is not required for growth: antibiotics, siderophores, pigments, toxins. Most bacterial and fungal natural products are assembled by enzymes encoded contiguously in the genome, a *biosynthetic gene cluster* (BGC). Detection of BGCs from sequence, with antiSMASH and the learned detectors, is Ch. 89; what follows starts from a cluster that has already been called. Untargeted LC-MS feature detection, retention-time alignment, spectral library matching, SIRIUS/CSI:FingerID and the MSI reporting levels are Ch. 80; what follows uses them as primitives.

## Why spectral similarity is the dereplication substrate

A library match answers "is this exactly a known compound". The more common situation is that an extract contains an *analogue* of a known compound (the same scaffold with a methyl, a hydroxyl, a chlorine or a different amino-acid residue) which no library contains and which is also not a discovery. Recognising analogue relationships without a reference spectrum requires a similarity measure between two unknown spectra that is tolerant of exactly one structural difference.

Collision-induced dissociation makes this tractable. Two molecules that differ at one position fragment along the same bonds, so their product-ion spectra decompose into two sets: fragments that do not contain the modified position, which appear at *identical* m/z in both spectra, and fragments that do contain it, which appear displaced by *exactly* the precursor mass difference. A similarity score that scores only identical-m/z matches sees the second set as noise and reports two related molecules as unrelated. A score that additionally permits a single alignment offset equal to the precursor mass difference recovers both sets, and the resulting score is high for analogue pairs and low for unrelated pairs.

### The modified cosine

Spectral alignment with a precursor-mass offset originates in the spectral-networks work of Bandeira and co-workers and became the edge weight of microbial molecular networking (Watrous et al., *PNAS* 2012, 109:E1743-E1752, doi:10.1073/pnas.1203689109). Peak intensities are square-root transformed, which compresses the dynamic range so that a handful of base peaks do not determine the score on their own, and each spectrum is normalised to unit length. Candidate peak pairs are generated under both the zero offset and the precursor offset; because a peak may be matchable both ways, and because the same peak must not be counted twice, the matching is constrained to be one-to-one and is resolved greedily from the highest-scoring candidate down.

```python
# Modified cosine with precursor-mass-shift alignment, numpy.
import numpy as np


def _prepare(mz: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by m/z, square-root the intensities, normalise to unit L2 norm."""
    order = np.argsort(mz)
    mz = np.asarray(mz, dtype=np.float64)[order]
    w = np.sqrt(np.clip(np.asarray(intensity, dtype=np.float64)[order], 0.0, None))
    norm = np.linalg.norm(w)
    return mz, (w / norm if norm > 0 else w)


def modified_cosine(spec_a, spec_b, tol=0.02, min_matched=6, allow_shift=True):
    """spec_* = (mz array, intensity array, precursor m/z). Returns (score, n_matched)."""
    mz_a, w_a = _prepare(spec_a[0], spec_a[1])
    mz_b, w_b = _prepare(spec_b[0], spec_b[1])
    shift = float(spec_a[2]) - float(spec_b[2])

    offsets = [0.0]
    if allow_shift and abs(shift) > tol:
        offsets.append(shift)
    blocks = []
    for delta in offsets:
        # peak i of A matches peak j of B when mz_a[i] == mz_b[j] + delta within tol
        d = mz_a[:, None] - (mz_b[None, :] + delta)
        ii, jj = np.nonzero(np.abs(d) <= tol)
        if ii.size:
            blocks.append(np.column_stack([ii, jj, w_a[ii] * w_b[jj]]))
    if not blocks:
        return 0.0, 0

    cand = np.concatenate(blocks, axis=0)
    cand = cand[np.argsort(-cand[:, 2])]          # greedy, highest product first
    used_a = np.zeros(mz_a.size, dtype=bool)
    used_b = np.zeros(mz_b.size, dtype=bool)
    score = 0.0
    matched = 0
    for i, j, product in cand:
        i, j = int(i), int(j)
        if used_a[i] or used_b[j]:
            continue                               # one-to-one assignment
        used_a[i] = used_b[j] = True
        score += product
        matched += 1
    if matched < min_matched:
        return 0.0, matched
    return float(min(score, 1.0)), matched


rng = np.random.default_rng(0)
core = np.array([91.054, 120.081, 147.044, 165.070, 203.118, 261.124])
core_i = np.array([30.0, 100.0, 45.0, 62.0, 18.0, 25.0])
# Analogue: +14.0157 Da (one methyl) on the part of the scaffold carried by the
# three highest fragments; the other three fragments are unchanged.
mod = core.copy()
mod[3:] += 14.0157
parent, analogue = (core, core_i, 350.160), (mod, core_i, 364.176)
print(modified_cosine(parent, analogue, min_matched=3))                    # (1.00, 6)
print(modified_cosine(parent, analogue, min_matched=3, allow_shift=False))  # (0.62, 3)
unrelated = (np.sort(rng.uniform(80, 300, 6)), rng.uniform(10, 100, 6), 364.176)
print(modified_cosine(parent, unrelated, min_matched=3))                   # (0.0, 0)
```

The greedy assignment is a heuristic for a bipartite matching; an exact Hungarian solution changes scores marginally and costs more, which is why no production implementation uses it. Two failure modes are intrinsic. First, the score rewards shared *fragmentation behaviour*, not shared structure, so isomers that happen to fragment alike score near 1 and molecules in the same class with different fragmentation score low. Second, with a permissive tolerance and few peaks, a shifted alignment can be satisfied by coincidence; the minimum-matched-peaks requirement exists for this reason and is the parameter most often set too low.

### Learned alternatives

The modified cosine is a fixed function with no notion of what structural similarity means. Supervised alternatives train on pairs whose structural similarity is known. **MS2DeepScore** (Huber, van der Burg, van der Hooft & Ridder, *J. Cheminform.* 2021, doi:10.1186/s13321-021-00558-4) is a Siamese network: each binned spectrum (10-1000 m/z, up to 10,000 bins, square-root intensities) is embedded through two 500-unit dense layers into a 200-dimensional vector, and the cosine of two embeddings is regressed onto the RDKit Daylight 2048-bit Tanimoto similarity of the two structures under MSE loss. Trained on 102,536 GNPS spectra over 14,062 molecules and tested on 3,601 spectra over 500 held-out molecules, it reports RMSE of about 0.15 on predicted Tanimoto, falling to about 0.11 when Monte-Carlo-dropout interquartile range is used to discard the least certain 75% of scores. The error is worst at the extremes of the Tanimoto range, including the high tail that matters most for dereplication, and the model uses no precursor mass or formula, so it cannot express the one-modification relationship that the modified cosine encodes explicitly. *Spec2Vec* (same group) embeds peaks as words and is cheaper but less accurate on the same task. In practice both are run *alongside* the modified cosine rather than instead of it, because they fail differently.

## The molecular network

The data structure is a graph. Nodes are consensus MS/MS spectra; an edge joins two nodes whose modified cosine exceeds a threshold with at least the required number of matched peaks; connected components are *molecular families*, intended to correspond to groups of structurally related compounds. GNPS (Wang et al., *Nat. Biotechnol.* 2016, 34:828-837, doi:10.1038/nbt.3597) supplies the public community spectral library, the compute and the canonical workflow.

Four parameters determine the topology, and each has a failure direction. The cosine threshold trades family size against family purity. The minimum matched-peak count suppresses coincidental alignments. A top-K cap, retaining an edge only when it is among the K strongest for *both* endpoints, prevents hub nodes, typically spectra of abundant and promiscuously fragmenting compounds, from merging unrelated families. A maximum component size, enforced by raising the threshold within an oversized component until it splits, bounds the damage when the first three fail.

```python
# Molecular-network construction with top-K mutual filtering and family extraction.
import numpy as np
from collections import deque


def build_network(spectra, cosine_min=0.7, min_matched=6, top_k=10, tol=0.02):
    n = len(spectra)
    sim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            score, matched = modified_cosine(spectra[i], spectra[j],
                                             tol=tol, min_matched=min_matched)
            if score >= cosine_min:
                sim[i, j] = sim[j, i] = score

    keep = np.zeros((n, n), dtype=bool)
    for i in range(n):
        nz = np.flatnonzero(sim[i])
        if nz.size:
            strongest = nz[np.argsort(-sim[i, nz])[:top_k]]
            keep[i, strongest] = True
    return sim * (keep & keep.T)                  # mutual top-K


def families(adj, max_size=100):
    """Connected components; components above max_size are reported for threshold escalation."""
    n = adj.shape[0]
    seen = np.zeros(n, dtype=bool)
    out = []
    for s in range(n):
        if seen[s]:
            continue
        comp, q = [], deque([s])
        seen[s] = True
        while q:
            v = q.popleft()
            comp.append(v)
            for u in np.flatnonzero(adj[v]):
                if not seen[u]:
                    seen[u] = True
                    q.append(u)
        out.append(sorted(comp))
    oversized = [c for c in out if len(c) > max_size]
    return out, oversized


def escalate(spectra, adj, component, cosine_min, step=0.05, max_size=100):
    """Re-threshold a single oversized component until it breaks up."""
    thr = cosine_min
    idx = np.array(component)
    while thr < 0.99:
        thr += step
        sub = adj[np.ix_(idx, idx)].copy()
        sub[sub < thr] = 0.0
        parts, over = families(sub, max_size=max_size)
        if not over:
            return thr, [[int(idx[v]) for v in p] for p in parts]
    return thr, [[int(v)] for v in idx]
```

### Feature-based molecular networking

Classical networking clusters raw MS/MS scans with MS-Cluster and then networks the cluster consensuses. Two consequences follow, and both are severe for natural-product work. Co-eluting or sequentially eluting isomers produce near-identical MS/MS spectra, so clustering *collapses* them into one node: the chromatographic dimension that distinguished them is discarded before the graph is built. And because the node's weight derives from spectral counts, the network carries no usable quantification, so abundance cannot be compared across samples.

**Feature-based molecular networking** (Nothias, Petras, Schmid, Dührkop, Rainer et al., *Nat. Methods* 2020, 17:905-908, doi:10.1038/s41592-020-0933-6) networks over an LC-MS *feature table* produced upstream by MZmine, XCMS with CAMERA, OpenMS, MS-DIAL, Progenesis QI or MetaboScape, so that retention time, isotope pattern and, where available, ion mobility separate features before any spectrum is compared, and node weight is the feature's peak area or height. In the paper's *Euphorbia dendroides* case, FBMN with MZmine resolved seven isomers of the m/z 589.31 ion where classical networking gave one or two nodes; in American Gut Project data it resolved two further commendamide isomers at m/z 330.26 plus an N-(hydroxyheptadecanoyl)glycine analogue at m/z 344.28; and in an EDTA-containing molecular family it replaced 13 duplicated nodes with a single representative spectrum. On a serum dilution series the node count fell from 3,367 to 877 while annotated reference compounds rose from 49 to 54, and most FBMN nodes gave dilution-response R² above 0.7, which classical networking cannot report at all.

The practical consequence for dereplication is direct: the quantities needed to decide whether a candidate novel analogue is worth chasing — is it present in only one strain, does it track with bioactivity across fractions, is it an artefact of the medium — are available only once nodes are features.

### Substructure discovery by topic modelling

Networking relates whole spectra. **MS2LDA** (van der Hooft, Wandy, Barrett, Burgess & Rogers, *PNAS* 2016, 113:13738-13743, doi:10.1073/pnas.1608041113) decomposes them. The generative model is latent Dirichlet allocation with spectra as documents and discretised MS2 features (both fragment m/z and *neutral losses*, the precursor-minus-fragment differences) as words; the inferred topics, called Mass2Motifs, are sets of fragments and losses that recur together across spectra, and a characterised motif corresponds to a molecular substructure. Inference is by collapsed Gibbs sampling or variational Bayes. Including neutral losses is what makes the decomposition structural rather than merely spectral: a loss of 162.053 is a hexose wherever it occurs, independent of what it is attached to, so it is a word shared across an otherwise unrelated set of documents.

The original study extracted 300 Mass2Motifs per beer-extract data file and structurally characterised 30-40 per positive-mode file; roughly 70% of spectra contained at least one characterised motif, against library matching at a 90% normalised score reaching 25% of spectra with MassBank and 6% with NIST. Of 45 molecules confirmed by authentic standards, 38 contained a characterised motif and 32 of those were validated. Decomposing MassBank (1,953 spectra) and GNPS (5,670 spectra) into 500 motifs each gave substructure annotations validated at 81.5% and 63.3% respectively at a 0.1 probability threshold. A motif is a statement about a substructure, not a compound: it places a feature in chemical space without naming it, which is exactly the resolution dereplication needs for a triage decision.

### Annotation propagation and how it goes wrong

The operational use of a network is propagation: a node adjacent to a library-annotated node inherits a class or analogue hypothesis. This is also the method's principal error source, and the mechanism is specific. Propagation treats the annotated node as ground truth and the edge as evidence of relatedness, so a single wrong library match at the seed contaminates its entire molecular family, and a single spurious high-cosine edge between two genuinely unrelated families merges their annotations. Because the resulting annotations are then reported per node, one bad seed can appear in a table as dozens of independent annotations, and because downstream readers see the table and not the graph, the dependence is invisible.

Three controls contain it. Propagated annotations are recorded with their seed and their path length, so a claim can be traced. Seeds are restricted to matches that would stand on their own, which in the MSI and Schymanski schemes (Ch. 80) means a reference-standard-backed identification rather than a library cosine. And the propagated result is reported as what it is: a compound class or an analogue relationship, not an identification. A propagated annotation cannot reach Level 2 in either scheme, because the evidence is a similarity to a spectrum of a different molecule. For candidates absent from libraries, in-silico fragmentation (CFM-ID, MetFrag) and the SIRIUS/CSI:FingerID/CANOPUS stack are the route to a defensible class or retrieval ranking, with the accuracy ceilings Ch. 80 reports.

## From gene cluster to structure

The complementary route predicts the molecule from the genome. For the modular assembly-line classes this works because of *collinearity*: a nonribosomal peptide synthetase (NRPS) or modular polyketide synthase (PKS) is a chain of modules, each module incorporates one monomer, and the order of modules along the protein is the order of monomers in the product. Module order is readable from sequence, so monomer order is predictable from sequence.

### NRPS monomer prediction

Within an NRPS module the *adenylation* (A) domain selects the amino acid. Stachelhaus, Mootz & Marahiel (*Chem. Biol.* 1999, 6:493-505) showed that selectivity is largely determined by a small set of substrate-binding-pocket residues — nine variable positions plus an invariant lysine, in gramicidin S synthetase A (GrsA) numbering — extractable by aligning a query A domain to the GrsA-A1 reference and reading off those columns. The resulting string, the Stachelhaus code, is matched against a table of codes with known substrates, exactly when possible and by nearest Hamming neighbour otherwise.

```python
# Signature extraction from a profile alignment to the GrsA-A1 reference, then
# exact / nearest-neighbour code lookup. `positions` are reference-numbered columns.
import numpy as np


def signature(query_aln: str, ref_aln: str, positions: list[int]) -> str:
    """Map reference residue numbers to alignment columns, read the query there."""
    ref_index = {}
    n = 0
    for col, ch in enumerate(ref_aln):
        if ch != "-":
            n += 1
            ref_index[n] = col
    missing = [p for p in positions if p not in ref_index]
    if missing:
        raise ValueError(f"reference positions absent from alignment: {missing}")
    return "".join(query_aln[ref_index[p]] for p in positions)


def assign_monomer(sig: str, table: dict[str, str], max_mismatch: int = 3):
    """Exact match, else nearest code by Hamming distance. Returns (monomer, distance)."""
    if sig in table:
        return table[sig], 0
    best, best_d = None, len(sig) + 1
    for code, monomer in table.items():
        if len(code) != len(sig):
            continue
        d = sum(a != b for a, b in zip(code, sig))
        if d < best_d:
            best, best_d = monomer, d
    if best_d > max_mismatch:
        return None, best_d
    return best, best_d


# Synthetic eight-residue pocket over a 12-column reference, positions 3..10.
ref = "MKLAVGSTCYIH"
positions = [3, 4, 5, 6, 7, 8, 9, 10]
table = {"LAVGSTCY": "L-Phe", "LAVGSTCF": "L-Tyr", "MAVGSTCY": "L-Leu"}
query = "MKLAVGSTCFIH"
sig = signature(query, ref, positions)
print(sig, assign_monomer(sig, table))            # exact hit
print(assign_monomer("LAVGSTAA", table))          # nearest neighbour, distance 2
print(assign_monomer("WWWWWWWW", table))          # (None, 8): refuse rather than guess
```

The nearest-neighbour fallback is where the method breaks. A specificity code is not a function from residues to substrates: Throckmorton, Vinnik, Chowdhury, Cook, Chevrette, Maranas, Pfleger & Thomas (*ACS Chem. Biol.* 2019, 14(9), doi:10.1021/acschembio.9b00532) evolved the EntF A domain and identified 152 new codes conferring L-Ser specificity, establishing that a substrate corresponds to a *functional sequence space* rather than a signature. A query whose code is two mismatches from a catalogued L-Ser code may be L-Ser, or may be anything else in a region of that space nobody has sampled.

Machine learning on the pocket improves the mapping without changing its nature. **PARAS** (Terlouw, Huang, Meijer et al., 2025, bioRxiv 2025.01.08.631717; published *JACS Au* 2026, 6:2315-2336, doi:10.1021/jacsau.5c01636) trains on 3,653 A domains covering 278 substrates — about 3.4× the SANDPUMA/AdenPredictor training set of 1,089 and 6.8× NRPSpredictor2's 534 — and represents each domain by a 34-residue extended signature (residues within 8 Å of the Phe substrate in GrsA-A1), each residue encoded by 15 normalised physicochemical properties, for a 510-dimensional vector. It reports about 88% accuracy under substrate-stratified splitting (about 92% bacterial, 74% fungal) and about 83% under taxonomy-stratified splitting (about 89% bacterial, 48% fungal). On independent benchmarks it reaches about 77% on 151 bacterial domains and about 70% on 130 fungal domains, against about 23% for AdenPredictor and about 13% for NRPSTransformer on the fungal set. ESM-2 embeddings and structural features were tested and did not significantly improve on the physicochemical encoding.

The split-dependence is the figure to read. Dropping from 88% to 83% by changing only how the test set is separated, and from 89% to 48% on fungal domains under taxonomy-stratified splitting, is the signature of homology leakage that Ch. 14 treats in general: an A domain 80% identical to a training domain is not an independent test case, and the realistic accuracy for a cluster from an unsequenced taxon is the taxonomy-stratified number. Li, Bozhüyük, Kalinina & Klakow (bioRxiv 2026.06.15.732251) re-derived the informative positions from 5,366 A domains (4,693 bacterial, 673 fungal) across 430 substrates and recovered only six of the nine Stachelhaus positions in both their bacterial and fungal sets while adding four positions (242, 280, 281, 284) outside both the Stachelhaus and 8 Å definitions, concluding that the conventional residue sets are "neither minimal nor exhaustive" — distance-based selection admits conserved, low-information positions such as 235 and excludes informative ones just past the cutoff.

### PKS oxidation state and tailoring

A modular PKS module extends the chain by two carbons from a malonyl-CoA-derived unit; the *acyltransferase* (AT) domain selects the extender unit and so determines the substituent, while the optional reductive domains determine what happens to the resulting β-keto group. A module with ketoreductase alone (KR) gives a hydroxyl; KR plus dehydratase (DH) gives a double bond; KR, DH plus enoylreductase (ER) gives a fully reduced methylene; none leaves the ketone. Domain complement is readable from sequence by profile HMMs, so the oxidation state at each carbon along the backbone is predictable, and KR subtype further predicts the hydroxyl stereochemistry. *Tailoring* enzymes encoded elsewhere in the cluster (halogenases, O- and C-methyltransferases, glycosyltransferases, cyclases, oxidases) then modify the assembled chain.

**PRISM 4** (Skinnider, Johnston, Gunabalasingam, Merwin, Kieliszek et al., *Nat. Commun.* 2020, 11:6058, doi:10.1038/s41467-020-19986-1) implements this as a combinatorial graph rewriting: 1,772 HMMs detect domains and tailoring enzymes, and a library of 618 virtual tailoring reactions, each tied to a specific enzyme, is applied to a chemical graph built from residue subgraphs, enumerating all plausible target sites when the site is ambiguous. On a curated gold standard of 1,281 BGCs it detected 1,230 (96%) and predicted at least one structure for 1,157 of those (94%), with Tanimoto similarity (ECFP6, 1,024 bits) to the true products significantly above random pairs across families and functional-group content closer to the true products than antiSMASH 5 or NP.searcher by Jensen-Shannon divergence (bootstrap p < 0.001).

What the method yields is a *planar scaffold*: the monomer sequence, the oxidation pattern and a set of possible tailoring outcomes. Three things it does not yield. Stereochemistry beyond what KR subtype and epimerisation domains constrain is largely unpredicted. Cyclisation topology — which thioesterase-mediated macrolactonisation, which heterocyclisation, whether a peptide is linear, cyclic or branched-cyclic — is poorly predicted, and it changes the molecule's mass, fragmentation and bioactivity. And post-assembly tailoring by enzymes outside the cluster, or by enzymes whose activity has no precedent, is invisible. The authors list the constraints plainly: reliance on homology, inability to predict novel enzymatic activities or families, incomplete biosynthetic models, prokaryote-only scope, and sensitivity to fragmented assemblies, which matters for every metagenomic cluster. A predicted scaffold is therefore a *mass and fragmentation hypothesis* to search an MS dataset against, not a structure.

### RiPPs: the genetics predict the core, not the product

Ribosomally synthesised and post-translationally modified peptides (RiPPs) invert the difficulty. A RiPP is made by translating a short precursor peptide, consisting of a leader sequence that recruits the modifying enzymes and a core sequence that becomes the product, then modifying the core and proteolysing off the leader. Because the core is genetically encoded, its amino-acid sequence is read directly from the precursor gene — no specificity prediction is needed. The modifications are the hard part: dehydration, thioether and lanthionine bridge formation, macrocyclisation, heterocyclisation, prenylation, and which residues each enzyme acts on, are predicted poorly, and they are what determine mass, topology and activity.

Detection is the other problem, because RiPP classes share no universally conserved enzyme. Bait-based searches anchored on a known modification enzyme (RODEO, RiPPer) require a query from a known subclass and systematically miss novel classes. **decRiPPter** (Kloosterman, Cimermancic, Elsayed, Du, Hadjithomas, Donia, Fischbach, van Wezel & Medema, *PLoS Biol.* 2020, 18(12):e3001026, doi:10.1371/journal.pbio.3001026) is class-agnostic: an SVM trained on 175 MIBiG precursors scores every predicted protein under 100 residues plus intergenic ORFs on 36 features (composition, physicochemical properties, localised enrichment of modifiable residues), clusters are built from same-strand neighbouring genes, and genes are scored by how widespread their orthologous group is across the genus so that accessory-genome regions are favoured. Over 1,295 *Streptomyces* genomes it scanned about 7.19 × 10⁷ ORFs, produced about 8.17 × 10⁵ candidate precursors and about 7.18 × 10⁵ clusters, which strict filtering and antiSMASH-overlap removal reduced to 893 clusters in 151 families and manual curation to 42 candidate novel RiPP families. One was taken to a molecule: pristinin A3 from *Streptomyces pristinaespiralis* ATCC 25468, about 1.1 mg purified from 2 L of culture, a new lanthipeptide subclass the authors designate class V. Leave-one-class-out AUC for the precursor SVM was 0.955 and it recovered 66.7% of RODEO-identified precursors, but overlap with antiSMASH RiPP calls rose only from 0.8% unfiltered to 14.4% under the strict filter, and the authors state that the approach "inevitably gives rise to a higher number of false positives". No precision figure for the final candidate set is reported, which is the honest position: the denominator is unknown because the true RiPP content of those genomes is unknown.

## Strain prioritisation

Given thousands of sequenced strains and a fixed number of fermentations, the question is which to culture. The prioritisation signal is predicted *novelty*, measured by clustering BGCs into gene cluster families (GCFs) and asking how far each family is from anything with a known product.

GCF clustering itself — BiG-SCAPE/CORASON at genus scale, BiG-SLiCE's feature-vector-plus-BIRCH formulation applied to 1,225,071 BGCs, and the finding that 96.63% of the resulting families are distantly related to anything in MIBiG — is Ch. 89. Three points follow for prioritisation rather than for clustering.

The novelty rate is a statement about the reference set as much as about the clusters. MIBiG 4.0 holds 3,059 curated entries (Zdouc, Blin et al., *Nucleic Acids Res.* 2025, 53(D1):D678-D690, doi:10.1093/nar/gkae1115), assembled from 8,304 edits by 267 contributors. The set against which novelty is judged is orders of magnitude smaller than the set being judged, so a high novelty rate is the expected output of any distance-to-reference metric and says little about any individual cluster.

A prioritisation pipeline therefore needs a *relative* distance rather than an absolute novelty call, and BiG-SLiCE's query mode supplies one: a newly sequenced BGC is placed against precomputed GCF models and the top-N memberships are returned with scores. The usable question is not "is this novel" but "how far is this from the nearest family with a characterised product, and is that distance larger than the distances observed *within* characterised families".

And novelty of the cluster does not imply novelty of the product. Convergent chemistry, unrecognised tailoring, and clusters that make a known compound by a non-homologous route all place a genuinely divergent cluster on a known molecule, which is why cluster-level novelty ranking is a triage filter and not a discovery claim.

## Linking gene clusters to detected metabolites

Novelty prediction from sequence alone cannot say whether a cluster is expressed. *Paired-omics* designs require two coincident observations: a BGC in the genome, and an MS feature in the extract that no known compound explains. Across a panel of strains, a cluster family and a molecular family that appear and disappear together are candidates for being producer and product.

The **Paired Omics Data Platform** (Schorn, Verhoeven, Ridder et al., with Dorrestein, Medema & van der Hooft corresponding, *Nat. Chem. Biol.* 2021, 17(4):363-368, doi:10.1038/s41589-020-00724-z) is the metadata layer for this. It stores no data: a project is identified by its MassIVE or MetaboLights accession, genomes by GenBank or JGI identifiers, and the records are genome-metabolome links (a genome label to an MS data URL) and BGC-MS/MS links (a MIBiG identifier to a spectrum URL and scan number or network node), with minimal method metadata (growth medium, extraction solvent, ionisation mode) under ontologies where available. At publication it held 70 projects from over 45 labs in 10 countries: 4,853 MS samples, over 2,600 genomic sources (1,306 metagenomes, 1,268 genomes, 42 MAGs), over 4,800 genome-metabolome links, and 114 BGC-MS/MS links. The ratio of the last two numbers is the state of the field: linking a dataset to a dataset is routine, linking a cluster to a spectrum is not.

### The co-occurrence statistic

**NPLinker** (Hjörleifsson Eldjárn, Ramsay, van der Hooft, Duncan, Soldatou, Rousu, Daly, Wandy & Rogers, *PLoS Comput. Biol.* 2021, 17(5):e1008920, doi:10.1371/journal.pcbi.1008920) formalises the inference. The raw strain-correlation score over a GCF/MF pair adds 10 for each strain that both carries a cluster in the GCF and produces a molecule in the MF, subtracts 10 for each strain that produces the molecule but carries no cluster, adds 1 for each strain with neither, and adds nothing for a strain carrying a cluster but not producing. The asymmetry is deliberate: a producer with no candidate cluster falsifies the link, while a carrier that does not produce is uninformative, because clusters are frequently silent.

The raw score depends on panel size and on GCF and MF sizes, so it is standardised against a hypergeometric null over strain-set overlaps, giving mean 0 and unit variance per pair.

```python
# Standardised strain-correlation score for GCF/MF co-occurrence across a strain panel.
import numpy as np
from scipy.stats import hypergeom

W_BOTH, W_MF_ONLY, W_NEITHER, W_GCF_ONLY = 10.0, -10.0, 1.0, 0.0


def raw_score(gcf: np.ndarray, mf: np.ndarray) -> float:
    """gcf, mf: boolean presence vectors over the same ordered strain panel."""
    both = int(np.sum(gcf & mf))
    mf_only = int(np.sum(~gcf & mf))
    neither = int(np.sum(~gcf & ~mf))
    gcf_only = int(np.sum(gcf & ~mf))
    return (W_BOTH * both + W_MF_ONLY * mf_only
            + W_NEITHER * neither + W_GCF_ONLY * gcf_only)


def standardised_score(gcf: np.ndarray, mf: np.ndarray) -> tuple[float, float]:
    """Z-score of the raw score under a hypergeometric null, plus the one-sided p-value.

    Null: the GCF's strain set is a uniformly random subset of the panel of the
    same size, so `both` ~ Hypergeometric(N, |MF|, |GCF|). Every cell count is a
    linear function of `both`, so the score is linear in it and its first two
    moments follow from the hypergeometric moments exactly.
    """
    n = gcf.size
    n_gcf, n_mf = int(gcf.sum()), int(mf.sum())
    rv = hypergeom(n, n_mf, n_gcf)
    k = np.arange(max(0, n_gcf + n_mf - n), min(n_gcf, n_mf) + 1)
    # both = k; mf_only = n_mf - k; gcf_only = n_gcf - k; neither = n - n_gcf - n_mf + k
    scores = (W_BOTH * k + W_MF_ONLY * (n_mf - k)
              + W_NEITHER * (n - n_gcf - n_mf + k) + W_GCF_ONLY * (n_gcf - k))
    pmf = rv.pmf(k)
    mean = float(np.dot(pmf, scores))
    var = float(np.dot(pmf, (scores - mean) ** 2))
    obs = raw_score(gcf, mf)
    z = (obs - mean) / np.sqrt(var) if var > 0 else 0.0
    p = float(pmf[scores >= obs].sum())
    return z, p


rng = np.random.default_rng(1)
n_strains = 120                                   # panel size sets the power
gcf = rng.random(n_strains) < 0.15
mf = gcf.copy()
flip = rng.random(n_strains) < 0.10               # silent clusters and missed features
mf[flip] = ~mf[flip]
print(standardised_score(gcf, mf))                # strong link
print(standardised_score(gcf, rng.random(n_strains) < 0.15))   # independent pair
small = slice(0, 7)                               # same association, 7 strains
print(standardised_score(gcf[small], mf[small]))  # z large, p ~ 0.1: no power
```

The last three lines carry the inferential point. The same qualitative association is unfalsifiable on a seven-strain panel, because with seven strains almost any co-occurrence pattern has a non-negligible probability under the null. NPLinker's own datasets illustrate the range: 120 strains with 8 validated links (Crüsemann), 7 strains with 9, and 4 strains with 5 (Leão). The raw score behaved pathologically on the largest panel — mean 14.67 for validated links against 83.51 for all links, the wrong direction — while the standardised score gave 3.67 against −0.006. A complementary feature-based score, IOKR over predicted fingerprints, reaches 12.1% top-1 and 21.2% top-20 with AUC 0.653 against 0.521 for a randomised baseline on 2,966 BGC-spectrum pairs covering 2,069 spectra and 242 MIBiG BGCs, and applies only to BGCs with MIBiG homology — which excludes, by construction, the novel clusters the campaign is for. Combining the two by a sign-weighted square-root function gave the best rank for 10 of 15 validated links. The authors note that correlation scoring cannot separate links sharing an identical strain presence/absence pattern, and that the validated link sets are too small for the statistics to settle anything.

A high-scoring link is a hypothesis with one testable prediction: knock the cluster out and the molecular family should disappear, or express the cluster heterologously and it should appear. Nothing short of that is an assignment, and a table of top-ranked links reported without a knockout is a table of hypotheses.

## Metagenomic clusters and the unculturable producer

A cluster from a metagenome assembly or MAG (Ch. 85, Ch. 86) removes the organism from the experiment. Knockout is unavailable, the strain cannot be cultured to detect the product, and paired-omics co-occurrence across strains is unavailable because there are no strains — only samples whose community composition varies for reasons unrelated to any one cluster. Two things survive: cloning the cluster and expressing it in a host, and searching existing MS data for the mass and fragmentation that the cluster predicts.

The malacidin campaign is the worked example of the first (Hover, Kim, Katz, Charlop-Powers, Owen, Ternei, Maniko, Estrela, Molina, Park, Perlin & Brady, *Nat. Microbiol.* 2018, 3(4):415-422, doi:10.1038/s41564-018-0110-1). Over 2,000 soils were screened by degenerate PCR against NRPS adenylation domains, generating sequence tags analysed with eSNaPD; tags were compared against A domains from known calcium-dependent antibiotic clusters, focusing on the Asp4-incorporating domain. Three-quarters of sequenced soils carried a tag matching a known family member, but only 13% of those tags were at ≥95% identity to a characterised A domain, and a distinct environmental-DNA-specific clade appeared in 19% of metagenomes. One desert soil was taken forward: a cosmid library of about 20 million clones, well-by-well PCR screening to find overlapping cosmids spanning a 72 kb cluster, assembly of three cosmids in yeast by transformation-associated recombination, and expression in *Streptomyces albus* J1074, from which malacidins A and B were purified and characterised by MS and NMR. The throughput asymmetry is the lesson — 2,000 soils to a single molecule — and it is set by the cloning and expression steps, not by the sequence analysis.

The constraints on heterologous expression are the reason. The cluster must be captured intact, which a fragmented metagenome assembly often cannot deliver and which direct cloning from environmental DNA (cosmid or BAC libraries, or CRISPR-based direct capture) addresses at the cost of library-scale screening. The host must supply precursor pools, phosphopantetheinyl transferases and resistance; *S. albus* J1074, *S. coelicolor* derivatives and engineered *Streptomyces* chassis are used because they already do for actinomycete clusters, and the correspondingly poor results for clusters from distant phyla follow directly. And the cluster must be transcribed: native promoters are frequently not recognised, and the standard response is *refactoring* — replacing native promoters and ribosome binding sites with characterised parts, recoding where necessary, and reassembling the cluster synthetically. Promoter and RBS design is Ch. 311, synthetic assembly Ch. 317, and cluster recoding and refactoring Ch. 318.

Silence is the residual. A cluster detected in a genome is frequently not expressed under laboratory conditions, and the standard responses — nutrient and co-culture elicitation, global regulator manipulation, native-promoter replacement — are low-throughput and unreliable in a way that no computational step addresses, because the state being changed is the host's regulatory state rather than any property of the cluster. For a metagenomic cluster the same problem arrives twice: the cluster may be silent in the native community, in which case no metabolite exists to link it to, and silent again in the expression host.

The second surviving option changes what the MS search is for. A predicted planar scaffold fixes a molecular formula and hence a precursor mass, and a predicted monomer sequence constrains the plausible fragment series; both can be searched against public MS/MS repositories rather than against a library of knowns. HypoRiPPAtlas builds this explicitly for RiPPs by generating hypothetical structures from precursor genes and searching MS data against them (HypoRiPPAtlas, *Nat. Commun.* 2023, 14, doi:10.1038/s41467-023-39905-4). The approach inherits every weakness of the structure prediction — a wrong cyclisation gives the wrong mass, an unpredicted tailoring step gives the wrong formula — so it finds the clusters whose chemistry is already well modelled, which correlates with the clusters whose families are already characterised. That correlation is the ceiling on genome-first dereplication, and it is why the spectral and genomic routes are run against each other rather than in sequence.
