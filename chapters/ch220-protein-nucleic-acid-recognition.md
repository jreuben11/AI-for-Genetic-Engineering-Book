# Chapter 220 - Protein-Nucleic Acid Recognition

- [Direct and indirect readout](#direct-and-indirect-readout)
- [DNA shape](#dna-shape)
- [Energy models against PWMs](#energy-models-against-pwms)
  - [The measurement platforms](#the-measurement-platforms)
- [Energetics of transcription-factor binding in vivo](#energetics-of-transcription-factor-binding-in-vivo)
- [RNA-binding specificity](#rna-binding-specificity)

A transcription factor locates a site tens of base pairs long in a genome of $10^9$, and does so with an affinity difference of a few kcal/mol between the consensus and a one-mismatch variant. The energetics of that discrimination connect directly to the regulatory predictors of Part XIV: a position weight matrix is an additive energy model, and the ways it departs from the measured binding landscape are the subject of this chapter.

## Direct and indirect readout

**Direct readout** is a contact between a protein side chain and a base edge, almost always in the major groove where the four base pairs present distinguishable patterns of hydrogen-bond donors, acceptors and methyl groups. The minor groove is nearly degenerate between A:T and T:A and between G:C and C:G, which is why sequence-specific major-groove contacts dominate.

**Indirect readout** is recognition of sequence-dependent DNA conformation and deformability rather than base identity. A protein that bends DNA pays an elastic cost that depends on the sequence's intrinsic curvature and flexibility; a narrow minor groove focuses negative electrostatic potential and is read by arginine insertion. The relevant parameters are minor groove width, propeller twist, roll and helical twist.

The split is not clean, and no recognition code assigns a fixed amino acid to a fixed base. Attempts at one fail because the same contact geometry is achieved by different residues in different scaffolds, and because indirect readout contributes a sequence dependence that has no contact at all. Zinc fingers come closest to modularity and still show context dependence between adjacent fingers; the one genuinely programmable nucleic-acid-binding family is PUF, with one helical repeat per RNA base (Ch. 234).

## DNA shape

Shape features are computed, not measured, and the computation has improved. The pentamer-query approach tabulated Monte Carlo-derived shape parameters for all 5-mers; Deep DNAshape replaces the table with a trained model (Li et al., *Nat. Commun.* 2024, 15:1243). It was trained on Monte Carlo data for 2,121 sequences, accounts for up to 7 bp of flanking sequence on each side against 2 bp for the pentamer table, and predicts four core features (minor groove width, propeller twist, roll, helical twist), six inter-base-pair and six intra-base-pair features, electrostatic potential, and per-feature *fluctuation* values.

The fluctuation prediction is the substantive addition: deformability, not just mean geometry. Adding fluctuations lets a Deep DNAshape feature set outperform a 3-mer baseline with fewer degrees of freedom. The accuracy figures appear in the supplement and were not verifiable for this chapter.

Two limits apply to all shape methods. They are trained on Monte Carlo simulations of standard B-DNA, so modified bases, mismatches and non-canonical forms are outside their domain. And the standing critique that DNA shape alone is insufficient to explain binding remains unanswered — shape features improve models, they do not replace sequence features.

## Energy models against PWMs

A position weight matrix asserts that the binding energy is a sum of independent per-position contributions:

$$\Delta G(\mathbf{s}) = \sum_{i=1}^{L} \epsilon_i(s_i)$$

Under a Boltzmann assumption, the frequency of base $b$ at position $i$ in a selected sequence pool relates to $\epsilon_i(b)$ by $f_i(b) \propto e^{-\beta\epsilon_i(b)}$, which is why a PWM derived from log-odds of observed frequencies is an energy model up to a constant. A position-specific affinity matrix (PSAM) states the same thing in relative-affinity rather than log-frequency terms.

The additivity assumption is the thing being tested, and the sharpest current test uses genome-scale in vitro $K_d$ measurements (Shen et al., bioRxiv 10.64898/2026.05.18.725888). Working from ivt FOODIE data, it reports that PWMs and PSAMs deviate systematically from measured affinity landscapes, while adjacent-dinucleotide and deep models give markedly improved agreement with measured $K_d$. The size of the non-pairwise-additive effect is transcription-factor-family-specific, and in-silico mutation screens imply energetic coupling between *distant* positions, not merely adjacent ones. Numeric metrics were not available to verify.

Distant coupling is the result that matters, because adjacent-dinucleotide models — which are the standard fix for additivity failure — cannot represent it. The physical mechanisms available are indirect readout, where a base change at one position alters the DNA conformation at another, and protein conformational coupling, where a contact at one position changes the geometry of a contact elsewhere.

### The measurement platforms

Each in vitro platform reports a different quantity and the differences propagate into any derived energy model.

**Protein binding microarrays** measure fluorescence on a fixed set of all 10-mers (as 8-mers with flanks), giving an unsaturated relative intensity for every $k$-mer, including weak ones. They cover weak sites well and do not report absolute affinity.

**HT-SELEX** enriches a random library over rounds and sequences the survivors, giving a relative enrichment that depends on round number, protein concentration and the washing stringency. Deriving an energy model requires modelling the selection process; treating round-$n$ frequencies as Boltzmann weights is wrong.

**GHT-SELEX** and genomic variants select from genomic rather than random libraries and so report binding in the sequence context that exists. Recent work using it finds unexpectedly high intrinsic specificity and complex binding behaviour for many human transcription factors (bioRxiv 10.1101/2024.11.11.618478), which bears on the longstanding gap between in vitro motifs and in vivo occupancy.

**Direct $K_d$ platforms** such as ivt FOODIE give the absolute quantity an energy model should reproduce, which is why the additivity test above was possible.

```python
"""From a PWM to an energy model and back, with an explicit additivity test.

The conversion is only valid up to an additive constant and a scale set by the
effective temperature of the selection, so absolute energies from a PWM are
not meaningful; differences between sequences are.
"""
import numpy as np

BASES = "ACGT"


def pwm_to_energy(pwm, background=None, kT=0.593):
    """pwm: (L, 4) of probabilities. Returns (L, 4) relative energies in kcal/mol,
    zeroed at the best base per position."""
    p = np.asarray(pwm, float)
    bg = np.full(4, 0.25) if background is None else np.asarray(background, float)
    e = -kT * np.log(np.clip(p, 1e-12, None) / bg)
    return e - e.min(axis=1, keepdims=True)


def score_sequence(seq: str, energy):
    """Additive binding energy of a sequence under the energy model."""
    idx = [BASES.index(c) for c in seq.upper()]
    return float(sum(energy[i, b] for i, b in enumerate(idx)))


def additivity_residual(sequences, measured_dg, kT=0.593):
    """Fit the best additive model to measured energies by least squares, and
    report the residual. A large residual is non-additivity, not noise, when it
    exceeds the measurement error."""
    L = len(sequences[0])
    x = np.zeros((len(sequences), L * 4))
    for n, s in enumerate(sequences):
        for i, c in enumerate(s.upper()):
            x[n, i * 4 + BASES.index(c)] = 1.0
    x = np.hstack([x, np.ones((len(sequences), 1))])
    y = np.asarray(measured_dg, float)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ coef
    return {
        "rmse_additive_kcal_per_mol": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2_additive": float(1.0 - np.var(y - pred) / np.var(y)),
        "energy_matrix": coef[:-1].reshape(L, 4),
        "offset": float(coef[-1]),
        "residuals": (y - pred),
    }


def pairwise_coupling(sequences, residuals, position_a: int, position_b: int):
    """Mean additive-model residual for each base pair combination at two positions.
    Non-zero structure here is energetic coupling that no PWM can express."""
    out = np.zeros((4, 4))
    counts = np.zeros((4, 4))
    for s, r in zip(sequences, residuals):
        i = BASES.index(s[position_a].upper())
        j = BASES.index(s[position_b].upper())
        out[i, j] += r
        counts[i, j] += 1
    with np.errstate(invalid="ignore"):
        return np.where(counts > 0, out / np.maximum(counts, 1), np.nan)
```

`pairwise_coupling` applied to a pair of distant positions is the direct test of the distant-coupling claim: structure in the residual matrix means the additive fit is missing an interaction between those positions.

## Energetics of transcription-factor binding in vivo

The in vitro energy model is the starting point and not the answer, because occupancy in a nucleus depends on more than site affinity.

Competition with nucleosomes sets accessibility, and the free energy of nucleosome invasion is comparable to the free energy of specific binding, so a strong site in closed chromatin is unoccupied (Ch. 235). Cooperative binding with partners changes the effective affinity by an avidity factor (Ch. 215). Concentration varies over orders of magnitude between factors and cell types. And the search process itself — facilitated diffusion combining three-dimensional search with one-dimensional sliding — determines how quickly equilibrium is approached, which matters for transient regulatory events.

This is the structural reason the regulatory predictors of Part XIV outperform motif scanning: they learn the accessibility and cooperativity terms implicitly from data in which they are present, rather than computing them. The energetic model supplies interpretability and the mechanism of a variant's effect; the learned model supplies the occupancy prediction.

Deep models of specificity now combine both framings. DNA conformational-flexibility descriptors improve binding prediction across protein families (bioRxiv 10.1101/2025.07.20.665724), and joint protein-DNA language modelling has been applied to recognition specificity (bioRxiv 10.64898/2026.11.05.763984). A community motif-inference benchmark exists for the inference side of the problem (bioRxiv 10.1101/2025.11.16.688692), which is the appropriate response to a field where every group derives motifs by a different procedure from a different platform.

## RNA-binding specificity

Protein-RNA recognition differs structurally. Single-stranded RNA presents base edges directly rather than through a groove, so stacking and hydrogen bonding to unpaired bases dominate; double-stranded RNA presents an A-form major groove that is too narrow and deep for side-chain insertion, so dsRBDs read the backbone and are largely sequence-agnostic. Affinities for individual RRM or KH domains are typically micromolar, and specificity in vivo comes from multivalency — several domains on one protein engaging a longer element. The recognition modules and the assemblies they build are covered in Ch. 234.
