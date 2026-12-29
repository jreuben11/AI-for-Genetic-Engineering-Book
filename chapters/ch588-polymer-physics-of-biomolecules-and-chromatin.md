# Chapter 588 - Polymer Physics of Biomolecules and Chromatin

- [Two chains and one length](#two-chains-and-one-length)
- [Self-avoidance and collapse](#self-avoidance-and-collapse)
- [Contact probability](#contact-probability)
- [Gaussian networks and what a contact map determines](#gaussian-networks-and-what-a-contact-map-determines)
- [Dynamics](#dynamics)
- [Physical mechanisms of chromosome folding](#physical-mechanisms-of-chromosome-folding)
  - [Compartments as copolymer segregation](#compartments-as-copolymer-segregation)
  - [Loop extrusion as an active process](#loop-extrusion-as-an-active-process)
  - [Simulation](#simulation)
- [Inverting contact data](#inverting-contact-data)
  - [Reading loops from live imaging](#reading-loops-from-live-imaging)
- [What polymer models add to sequence models](#what-polymer-models-add-to-sequence-models)

DNA, RNA, disordered proteins, cytoskeletal filaments and chromosomes are long chains in thermal motion, and much of their behaviour depends on connectivity and temperature and not on chemistry. Polymer physics supplies laws for that part: how size grows with length, how force stretches a coil, how fast two distant sites meet. For chromatin these laws are the null model against which every claim of specific folding has to be judged. The mechanics of double-stranded DNA as a worm-like chain is developed in Ch. 232 and nucleosome-scale physics in Ch. 235.

## Two chains and one length

The **freely jointed chain (FJC)** is $N$ rigid segments of length $b$ with independent directions. Its end-to-end vector is a random walk, $\langle R^2\rangle=Nb^2$, and under a force $f$ its mean extension is

$$\frac{x}{L}=\coth\!\Big(\frac{fb}{k_BT}\Big)-\frac{k_BT}{fb}.$$

The **worm-like chain (WLC)** is a continuous elastic rod whose tangent correlations decay as $e^{-s/P}$, with $P$ the persistence length. Averaging gives

$$\langle R^2\rangle=2PL\Big[1-\frac PL\big(1-e^{-L/P}\big)\Big],$$

which is a rod for $L\ll P$ and a random walk of Kuhn length $b=2P$ for $L\gg P$. The two models agree on coil size and differ under strong stretching: the approach to full extension goes as $f^{-1}$ in the FJC and $f^{-1/2}$ in the WLC, because a continuous rod has bending modes at all short wavelengths left to pull out. Single-stranded nucleic acid at moderate salt is often fitted with an extensible FJC, and double-stranded DNA requires the WLC.

At low force both reduce to **entropic elasticity**,

$$f=\frac{3k_BT}{Nb^2}\,x .$$

The spring constant is proportional to temperature and inversely proportional to length. Nothing is strained: the force measures the loss of conformations. Rubber elasticity is the same statement for a network, with shear modulus $G\simeq\nu k_BT$ for a density $\nu$ of effective strands, which is the origin of the neo-Hookean energy (Ch. 587).

The force scale $k_BT/P$ is small for stiff chains, 4.1 pN nm divided by 50 nm or about 0.08 pN for DNA. Cellular forces of piconewtons are therefore large to DNA and to chromatin.

## Self-avoidance and collapse

Monomers exclude each other. In good solvent the balance of swelling against entropy gives $R\sim bN^{\nu}$ with $\nu\approx0.588$ in three dimensions, close to Flory's mean-field value of $3/5$. In poor solvent attraction wins and the chain collapses to a globule with $\nu=1/3$. Between them, at the theta point and in a dense melt where excluded volume is screened, $\nu=1/2$.

| Regime | $\nu$ | Typical biological instance |
|---|---|---|
| Rod | 1 | Actin, microtubules, short DNA |
| Good solvent | 0.588 | Dilute long DNA, denatured protein, many disordered regions |
| Theta or melt | 0.5 | Interphase yeast chromatin to a first approximation |
| Globule or crumpled chain | 1/3 | Folded proteins, large RNA approximately, mammalian chromatin at megabase scale |

The exponent for disordered proteins and how SAXS and FRET measure it are covered in Ch. 237, and phase separation of chains in Ch. 238.

## Contact probability

For a Gaussian chain the chance that two monomers separated by contour distance $s$ are within a capture radius is proportional to the inverse of the volume they explore,

$$P(s)\sim\langle R^2(s)\rangle^{-3/2}\sim s^{-3\nu}.$$

This gives $s^{-3/2}$ for the ideal chain and, for a space-filling crumpled chain, $s^{-1}$ when the mean-field estimate is applied with $\nu=1/3$. The relation between the contact and distance exponents is a property of the ensemble and is not general: it fails when the distance distribution at fixed $s$ is not Gaussian, as in a mixture of looped and unlooped cells. That failure is the reason a contact map alone does not determine a structure ensemble.

Interpretation of measured $P(s)$ curves in terms of globule types and extrusion is in Ch. 235.

## Gaussian networks and what a contact map determines

Add harmonic bonds between arbitrary pairs of monomers and the ensemble stays exactly solvable. With $\mathbf K$ the weighted graph Laplacian of all springs and $\mathbf G=\mathbf K^{+}$ its pseudo-inverse,

$$\langle R_{ij}^2\rangle\propto G_{ii}+G_{jj}-2G_{ij},$$

the effective resistance between nodes of the network. A Gaussian capture probe then gives $P_{ij}=(1+\langle R_{ij}^2\rangle/r_c^2)^{-3/2}$. A model of a few thousand loci costs one matrix inversion, against days of molecular dynamics, and is differentiable in every spring constant.

The program computes the effect of a loop and then asks what a population-averaged contact can and cannot reveal.

```python
import numpy as np

def laplacian(N, springs=()):
    K = np.zeros((N, N))
    for i, j, k in [(i, i + 1, 1.0) for i in range(N - 1)] + list(springs):
        K[i, i] += k; K[j, j] += k; K[i, j] -= k; K[j, i] -= k
    return K

def ensemble(N, springs=(), rc=1.0):
    """Mean-square distance (bond variance = 1) and contact probability."""
    G = np.linalg.pinv(laplacian(N, springs), hermitian=True)
    d = np.diag(G)
    R2 = d[:, None] + d[None, :] - 2 * G
    return R2, (1 + R2 / rc**2) ** -1.5

N, a, b = 300, 100, 200
R0, P0 = ensemble(N)
R1, P1 = ensemble(N, [(a, b, 1.0)])
slope = np.log(np.diagonal(P0, 200).mean() / np.diagonal(P0, 16).mean()) / np.log(200 / 16)
print(f"ideal chain: P(s) exponent {slope:.2f}")
for name, i, j in [("anchors", 100, 200), ("inside loop", 110, 190),
                   ("both flanks", 90, 210), ("across one anchor", 90, 110)]:
    print(f"{name:18s} <R2> {R0[i, j]:6.1f} -> {R1[i, j]:5.1f}   contact x{P1[i, j] / P0[i, j]:.1f}")

# population average: the loop is present in 10% of cells
target = 0.1 * P1[a, b] + 0.9 * P0[a, b]
ks = np.logspace(-3, 0, 60)
k = np.interp(target, [ensemble(N, [(a, b, q)])[1][a, b] for q in ks], ks)
Rs = ensemble(N, [(a, b, k)])[0][a, b]
rng = np.random.default_rng(0)
dist = lambda var: np.linalg.norm(rng.normal(size=(200_000, 3)) * np.sqrt(var / 3)[:, None], axis=1)
mix = dist(np.where(rng.random(200_000) < 0.1, R1[a, b], R0[a, b]))
one = dist(np.full(200_000, Rs))
print(f"same contact {target:.3f}: median distance {np.median(mix):.1f} (10% looped) "
      f"vs {np.median(one):.1f} (one weak spring in every cell)")

# dynamics: slowest-mode sum for the vector between two loci of a Rouse chain
w, U = np.linalg.eigh(laplacian(1000)); w, U = w[1:], U[:, 1:]
def tau(s):
    i, j = 500 - s // 2, 500 + s // 2
    c = lambda t: ((U[i] - U[j]) ** 2 / w * np.exp(-w * t)).sum()
    lo, hi = 1e-3, 1e7
    for _ in range(60):
        m = np.sqrt(lo * hi)
        lo, hi = (m, hi) if c(m) > c(0) / np.e else (lo, m)
    return m
print(f"relaxation time exponent: {np.log2(tau(160) / tau(80)):.2f}")
```

The loop pulls in far more than its anchors. Contact between two sites inside it rises 10-fold and between two sites flanking it 13-fold, although no interaction was added between them. In a contact map such enrichments look like features. In a polymer model they are consequences of one bond, which is why loops should be called against a polymer background and not against a distance-matched average alone.

The second result is a warning. A loop present in 10% of cells and a weak attraction present in every cell give the same contact frequency, 0.037, and median distances of 8.3 and 2.5 bond lengths. A Hi-C map cannot tell them apart. Distances in single cells can.

## Dynamics

In the **Rouse model** each bead feels friction $\zeta$, thermal noise and its springs. Relaxation is slow and scale-dependent: the vector between loci $s$ apart relaxes in a time $\tau\sim s^2$, as the program recovers, and a monomer moves subdiffusively with mean-square displacement growing as $t^{1/2}$ until the whole chain relaxes. For other static exponents with local friction, $\tau\sim s^{1+2\nu}$, or $s^{5/3}$ for the crumpled chain. In the **Zimm model** hydrodynamic coupling through solvent gives $\tau\sim s^{3\nu}$, relevant to dilute DNA. In entangled melts a chain reptates along its tube and relaxes more slowly still, slowly enough that a mitotic chromosome decondensing into a territory would not equilibrate during interphase.

Live imaging tests these relations directly. In *Drosophila* embryos, tracking enhancer-promoter pairs separated by 58 kb to 3.3 Mb gave a distance exponent of 0.31 ± 0.07, consistent with a crumpled chain, a two-locus displacement exponent near 1/2, consistent with Rouse dynamics, and a relaxation-time exponent of 0.7 ± 0.2, against 5/3 for the crumpled chain and 2 for the ideal one (Brückner et al., *Science* 2023). Distant loci find each other much faster than static structure and homopolymer dynamics together allow.

One proposed resolution is heterogeneity. A Gaussian network whose springs are fitted to a contact map by maximum entropy, given one friction coefficient, reproduced a fast relaxation that a homopolymer average of the same network loses (Shi et al., arXiv:2501.10004). The lesson for modelling is that agreement with $P(s)$ or mean distance does not validate dynamics, and any argument about encounter times needs its own test.

## Physical mechanisms of chromosome folding

### Compartments as copolymer segregation

Assign monomers types A and B with a weak attraction, usually B-B. A long block copolymer segregates even at attractions far below $k_BT$ per monomer, because contacts add up along a block. The mechanism explains the checkerboard at megabase scale and its dependence on epigenetic state, and it is an equilibrium effect.

### Loop extrusion as an active process

Extrusion by cohesin and condensin consumes ATP and is introduced in Ch. 235. Three features matter at the polymer level.

*It is weak.* Condensin extrudes DNA in vitro at an average of about 0.6 kb/s, slows sharply near 0.4 pN and stalls at 1.2 ± 0.5 pN (Ganji et al., *Science* 2018). The resisting tension in a cell is the entropic and viscous cost of gathering chromatin, so extrusion speed is itself a polymer property.

*It is controlled by a ratio.* With processivity $\lambda$ (loop length reached before release) and separation $d$ between extruders, $\lambda/d\ll1$ gives sparse loops separated by gaps and $\lambda/d\gg1$ gives gapless arrays with axial compaction, as in mitosis (Goloborodko et al., *Biophys. J.* 2016).

*It opposes compartments.* In simulations of extrusion together with block-copolymer attraction, removing extruders abolished topologically associating domains (TADs) and sharpened compartments, prolonging cohesin residence did the reverse, and removing barriers alone weakened TADs and left compartments mostly unchanged, matching the corresponding depletion experiments. Reduced attraction, static loops and a raised effective temperature did not reproduce the pattern, so the mixing depends on extrusion being out of equilibrium (Nuebler et al., *PNAS* 2018).

What averaged maps show as a stable domain is, in single cells, a statistical tendency. Super-resolution tracing found globular domains with sharp boundaries in individual cells, at positions varying from cell to cell and favouring CTCF and cohesin sites. Cohesin depletion erased the average TADs and the positional preference while leaving single-cell domains in place (Bintu et al., *Science* 2018).

### Simulation

A chromosome-scale simulation uses beads of roughly 1 to 50 kb, soft or excluded-volume repulsion, bonds, optional stiffness, type-dependent attraction, confinement and Langevin dynamics. Extrusion is run as a one-dimensional lattice process whose leg positions are updated as moving bonds in the three-dimensional simulation. OpenMM on a GPU is the common engine, wrapped by polychrom for extrusion and copolymer models and by OpenMiChroM for energy-landscape models with type parameters learned from Hi-C.

Four choices determine whether the result means anything.

- **Topology.** Allowing strand passage through a finite repulsive barrier, to mimic topoisomerase II, erases the memory of the starting state. Forbidding it preserves that memory. The choice decides between equilibrium and crumpled statistics.
- **Initial state.** Without passage, a chain begun as a random walk and one begun as a compact mitotic cylinder give different answers for the length of any affordable run.
- **Time mapping.** Bead diffusion must be matched to measured locus displacement. Extrusion speed relative to polymer relaxation, and not either alone, sets the structure.
- **Convergence.** Average over independent runs and check that $P(s)$ is stationary at the largest separation reported, which relaxes last.

## Inverting contact data

Four families of method go from data to a model, and they answer different questions.

| Approach | Output | Main limitation |
|---|---|---|
| Consensus or restraint-based structure | One conformation or a restrained set | An average structure need not resemble any cell |
| Maximum-entropy energy model | Ensemble with minimal pairwise or type energies matching the map | Effective energies absorb active processes |
| Gaussian network or inverse Brownian dynamics | Pairwise interaction strengths | One of many ensembles with the same contacts |
| Mechanistic simulation | Parameters of extrusion and attraction | Only as good as the mechanisms included |

Inverse Brownian dynamics illustrates the second and third rows: applied to a gene locus it needed interactions of 0 to 2 $k_BT$ and many weak contacts, not only the visible peaks, to recover the measured map (Kumari et al., arXiv:2102.09123). An inferred energy is conditional on capture radius, bead size and the conversion from read counts to probability. The last has no absolute scale in Hi-C, and calibration requires imaging or an absolute method.

The heterogeneity shown in the program above is the main ambiguity, and chromatin tracing is the natural remedy. Where tracing exists, fit the distribution of distances and not its mean. Where it does not, report which predictions change between a homogeneous and a mixture model that fit equally well.

### Reading loops from live imaging

Whether two loci are looped at a given moment is a hidden state seen through localization noise and polymer fluctuation. A 505-kb TAD at the *Fbn2* locus in mouse embryonic stem cells was in the fully looped state about 3% of the time, with a median loop lifetime of about 10 to 30 minutes, when inferred with a Bayesian model that included polymer dynamics (Gabriele et al., *Science* 2022).

Thresholding the measured distance is the tempting shortcut and fails quantitatively. In simulations of a 148-kb loop with a true looped fraction of 7.4%, thresholding returned 3.1% at 20 nm localization error and 0.7% at 50 nm, and inferred lifetimes became a function of the frame interval (Jusuf et al., bioRxiv 10.64898/2026.11.10.765665). Any reported loop lifetime should come with the result of the same analysis applied to simulated trajectories at the experimental error and frame rate.

## What polymer models add to sequence models

Networks trained on Hi-C predict contact maps from sequence, alone or with chromatin tracks (Ch. 120). A benchmark of five such models found that they depended heavily on the CTCF track where it was supplied, and that one with correlations above 0.9 in its training cell line lost accuracy sharply in others (Nguyen and Vermeirssen, bioRxiv 10.64898/2026.02.27.708323). Within the distribution of their training data they are generally more accurate at an individual locus than a physical simulation that was not fitted to it. Polymer models answer questions they do not pose.

- **Distributions.** A contact map is a mean over cells. Polymer models give the joint distribution of all distances, including the fraction of cells in which an enhancer and promoter are never close.
- **Time.** Search times, contact durations and response after cohesin loss require dynamics.
- **Unseen physical perturbations.** Changing extruder number, residence time, barrier permeability, chain length or tethering corresponds to moving a parameter. A network has no input for it.
- **Large rearrangements.** Megabase inversions, circularization, synthetic chromosomes and dense insulator arrays lie outside the training distribution, whereas connectivity effects follow from the chain.
- **Null expectations.** The contact enrichment a rearrangement produces through connectivity alone is computed by the polymer model and should be subtracted before a regulatory explanation is offered.

What they do not provide is the map from sequence to parameters: where CTCF binds and how strongly, or which segments are type B. The productive combination takes binding and state from a sequence model and passes them to a mechanistic simulation, so that the predicted effect of an edit decomposes into a change of barrier strength and its physical consequence.

For locus design, such as placing a transgene and enhancer in a landing pad or adding an insulator, the calculation proceeds from predicted occupancies to barrier parameters, an ensemble simulation of wild-type and edited chains, and a comparison of enhancer-promoter distance distributions. Its largest uncertainty is the last step, from proximity to transcription, for which no polymer model supplies a law. Contact is a correlate of activation whose required distance, duration and frequency differ between loci (Ch. 147).
