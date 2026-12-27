# Chapter 79 - Post-Translational Modifications and Proteoforms

- [Open and mass-offset search](#open-and-mass-offset-search)
- [Localisation is a different inferential object](#localisation-is-a-different-inferential-object)
- [Proteoforms, and what bottom-up evidence cannot say](#proteoforms-and-what-bottom-up-evidence-cannot-say)
- [Crosslinking MS](#crosslinking-ms)
- [Top-down proteomics](#top-down-proteomics)
- [Immunopeptidomics and MHC ligand discovery](#immunopeptidomics-and-mhc-ligand-discovery)

A modification enters a mass spectrum as a delta added to one residue mass, which shifts every fragment spanning that residue and leaves the rest unchanged (Ch. 74). Three distinct questions follow, and conflating them is the characteristic error of the field: which peptide produced the spectrum, what the mass difference was, and where on the peptide it sat. Each has its own hypothesis space, its own null, and its own error rate, and a result can be right on the first two and wrong on the third.

## Open and mass-offset search

A conventional search enumerates peptides whose theoretical precursor mass falls within a few ppm of the observed one, with a fixed list of variable modifications (Ch. 75). It cannot find what the list does not contain, and an unanticipated modification does not merely go unidentified — the spectrum is either discarded or matched to the wrong peptide.

**Open search** widens the precursor tolerance to hundreds of daltons and lets the fragment ions do the work. A candidate peptide of mass M is scored against a spectrum of precursor mass M + Δ by matching its unmodified fragment ladder; because the delta sits on one residue, roughly half the fragments of each series still match at their unmodified masses, which is enough signal to identify the backbone. The delta is then recovered as the residual, and localised afterwards by searching for the subset of fragments shifted by Δ. The approach only became practical with fragment-index search, which decouples runtime from the candidate count (Ch. 75): an open search over PXD001468 that took roughly ten hours per run with a conventional engine finished in minutes (Avtonomov et al., *J. Proteome Res.* 2019, 18, 715-720).

What an open search returns is a distribution of delta masses over accepted PSMs, and the analysis problem is to resolve its peaks. Histogram binning is the wrong tool, because the bin width and offset determine whether two modifications 0.03 Da apart appear as one peak or two. Kernel density estimation within each 1 Da region, with the number of mixture components set from the local minima of the second derivative and fitted by expectation-maximisation, resolved 788 peaks with at least 20 supporting PSMs against 526 in the original analysis of the same data, 438 against 184 at 50 PSMs, and 139 against 49 when additionally requiring a full width at half maximum below 0.04 Da — against an expected width near 0.02 Da for a genuine single modification (Avtonomov et al., *J. Proteome Res.* 2019, 18, 715-720). The width criterion matters because a broad peak is not a modification; it is an unresolved mixture, a calibration failure, or a population of mismatched precursor isotopes. PTM-Shepherd automates the same summarisation and adds per-peak diagnostics: which residues the delta localises to, which proteins carry it, and whether its PSMs look like a coherent population (Geiszler et al., *Mol. Cell. Proteomics* 2021).

**Mass-offset search** is the targeted form. Instead of a continuous window, the engine is given a list of permitted offsets and the residues each may occupy, and enumerates candidates at each offset. The candidate space per spectrum is then the number of offsets times the database, rather than the whole database at every delta, which both restores specificity and makes the FDR question tractable.

That question is genuinely different from the closed-search one in two ways. The candidate space grows with the window: a 500 Da window admits every peptide within 500 Da of the precursor, so the number of hypotheses per spectrum rises by three to four orders of magnitude, and a score threshold calibrated for the closed search is far too permissive. More subtly, the decoy distribution depends on the offset. A spectrum matched at Δ ≈ 0 competes against a dense field of near-isobaric candidates and is scored on a complete ladder; a spectrum matched at Δ = 184 competes against a different, sparser field and is scored on a ladder that is partly shifted. Pooling all deltas into one target-decoy calculation therefore mixes populations with different null score distributions, and the 1% that results is 1% of nothing in particular. The remedy is **group-wise FDR**: partition accepted PSMs by delta-mass bin and estimate q-values within each, so the threshold adapts to the bin's own null. The cost is power, since a bin with few decoys cannot resolve a small q-value — the same sparse-decoy problem that limits crosslink FDR below.

## Localisation is a different inferential object

A PSM at 1% FDR says the peptide is right with 99% confidence. It says nothing about which of three serines carries the phosphate. A phosphopeptide with four S/T/Y residues and one phosphate has four positional isomers with identical precursor mass and identical b/y masses on every fragment that does not fall between two candidate sites. The ions that discriminate are exactly those cleaving between adjacent candidate sites: the **site-determining ions**. If none is observed — because the peptide did not fragment there, or the fragment fell outside the scan range, or its intensity was below detection — the site is undetermined no matter how good the identification is.

The **false localisation rate** (FLR) is therefore a separate quantity from the FDR, and it does not follow from it. Among PSMs that are all correct identifications, an arbitrary fraction can carry wrong site assignments, and in practice that fraction is far larger than 1%.

Three generations of scores address this.

- **Ascore** (Beausoleil et al., *Nat. Biotechnol.* 2006, 24, 1285-1292) scores each candidate site by the cumulative binomial probability of matching at least as many site-determining ions by chance, under a null in which peaks are uniformly distributed over the m/z axis. The per-ion chance probability p follows from the peak density retained: keeping the n most intense peaks per fixed m/z window and accepting a match within ±tol gives p = n × 2 × tol / window. The site score is −10 log<sub>10</sub> of that tail probability, and the Ascore is the difference between the best and second-best site, in decibels, so it measures discrimination rather than absolute match quality. The original work filtered motifs at Ascore > 15.
- **ptmRS**, and its predecessor phosphoRS, replace the fixed peak depth with a search over depths and report a site probability per residue rather than a score for the best site (Taus et al., *J. Proteome Res.* 2011). The output practitioners threshold on is that probability, commonly at 0.75 for a "class I" site.
- **PTMProphet** places localisation in the same probabilistic framework as PeptideProphet, combining the localisation probability with the PSM probability so that the reported confidence degrades when the identification itself is shaky (Shteynberg et al., *J. Proteome Res.* 2019).

None of these is calibrated by construction, and a site probability of 0.75 does not mean 25% of such sites are wrong. Calibration requires a localisation decoy, which is a modification placed on a residue that cannot carry it. Phosphorylation on alanine serves: alanine has no known phosphorylation, is common enough to give counts, and its distance distribution from genuine phosphosites resembles that of S/T/Y; leucine is an acceptable alternative, while glycine scores poorly and gives conservative estimates (Ramsbottom et al., *J. Proteome Res.* 2022). The search admits phospho-alanine as a variable modification, and accepted decoy localisations estimate the global FLR after scaling for the relative frequency of the decoy and target residues. The same study advises against thresholding at 1% global FLR with this estimator because it is unstable there, and recommends 5% for general use — which is five times the FDR threshold the same data is filtered at, and the honest statement of how much harder localisation is than identification.

```python
import numpy as np
from math import comb
from pyteomics import mass

PROTON = 1.00727646688
H2O = mass.calculate_mass(formula="H2O")
AA = mass.std_aa_mass
PHOSPHO = 79.96633


def ladder(seq, site, max_charge=2):
    """b/y m/z for the peptidoform carrying one phosphate at 0-based `site`."""
    res = np.array([AA[a] for a in seq], dtype=np.float64)
    res[site] += PHOSPHO
    prefix, suffix = np.cumsum(res)[:-1], np.cumsum(res[::-1])[:-1]
    out = []
    for z in range(1, max_charge + 1):
        out.append((prefix + z * PROTON) / z)
        out.append((suffix + H2O + z * PROTON) / z)
    return np.concatenate(out)


def site_determining(seq, site_a, site_b, tol_da=0.02, **kw):
    """Ions whose m/z differs between the two placements. Everything else is
    shared and carries no information about which site is occupied."""
    la, lb = ladder(seq, site_a, **kw), ladder(seq, site_b, **kw)
    differs = np.abs(la - lb) > tol_da
    return la[differs], lb[differs]


def peak_depth_filter(mz, intensity, depth, window=100.0):
    """Keep the `depth` most intense peaks in each `window`-wide m/z slice."""
    keep = np.zeros(mz.size, bool)
    for lo in np.arange(mz.min(), mz.max() + window, window):
        idx = np.flatnonzero((mz >= lo) & (mz < lo + window))
        if idx.size:
            keep[idx[np.argsort(intensity[idx])[::-1][:depth]]] = True
    return keep


def binomial_site_score(theo, mz, intensity, depth, tol_ppm=20.0, window=100.0):
    """-10 log10 P(at least k of n site-determining ions match by chance).
    p is the fraction of the m/z axis covered by the retained peaks."""
    keep = peak_depth_filter(mz, intensity, depth, window)
    pm = np.sort(mz[keep])
    n = theo.size
    tol = theo * tol_ppm * 1e-6
    lo = np.searchsorted(pm, theo - tol, side="left")
    hi = np.searchsorted(pm, theo + tol, side="right")
    k = int(np.sum(hi > lo))
    p = min(depth * 2.0 * float(np.mean(tol)) / window, 0.99)
    tail = sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k, n + 1))
    return -10.0 * np.log10(max(tail, 1e-300)), k, n


def ascore(seq, site_a, site_b, mz, intensity, depths=range(1, 11)):
    """Best-vs-runner-up score difference, maximised over peak depth, which is
    what makes the score robust to how many noise peaks the spectrum carries."""
    ta, tb = site_determining(seq, site_a, site_b)
    best = (-np.inf, None)
    for d in depths:
        sa, ka, na = binomial_site_score(ta, mz, intensity, d)
        sb, _, _ = binomial_site_score(tb, mz, intensity, d)
        if sa - sb > best[0]:
            best = (sa - sb, {"depth": d, "score_a": sa, "score_b": sb,
                              "matched": ka, "site_determining": na})
    return best


rng = np.random.default_rng(0)
seq = "ASSPYSLGVTK"                      # S2, S3, Y5, S6, T10 are candidates
true_site = 2                            # 0-based: the second serine
true_mz = ladder(seq, true_site)
# Real spectra sample the ladder sparsely: drop two thirds of the true ions.
observed = true_mz[rng.random(true_mz.size) < 0.35]
mz = np.concatenate([observed, rng.uniform(150, 1400, 250)])
intensity = np.concatenate([rng.lognormal(1.0, 0.5, observed.size),
                            rng.lognormal(-1.0, 0.8, 250)])

for alt in (1, 5, 9):
    delta, info = ascore(seq, true_site, alt, mz, intensity)
    print(f"site {true_site+1} vs {alt+1}: Ascore {delta:6.1f} dB  "
          f"depth {info['depth']}  matched {info['matched']}/{info['site_determining']}")

# Remove the ions that separate S2 from S3 and the discrimination collapses,
# although the peptide identification is untouched.
ta, tb = site_determining(seq, true_site, 1)
blind = ~np.any(np.abs(mz[:, None] - ta[None, :]) < 0.02, axis=1)
delta, info = ascore(seq, true_site, 1, mz[blind], intensity[blind])
print(f"without site-determining ions: Ascore {delta:6.1f} dB  "
      f"matched {info['matched']}/{info['site_determining']}")
```

Two properties of the output are worth reading off. The number of site-determining ions depends on which pair of sites is being compared: adjacent serines are separated by a single cleavage and so by four ions at two fragment charges, while sites at opposite ends of the peptide are separated by most of the ladder. Discrimination is therefore structurally easier for distant sites and hardest exactly where ambiguity is most common, between adjacent residues. The absolute decibel scale also depends on the fragment tolerance through p, so each matched ion is worth roughly 32 dB at 20 ppm and an order of magnitude less at the 0.6 Da tolerance the method was defined on; thresholds such as the original Ascore > 15 are therefore instrument-specific and do not transfer to high-accuracy fragment measurement without recalibration.

## Proteoforms, and what bottom-up evidence cannot say

A **proteoform** is a specific molecular form of a protein: one gene product with a particular sequence variant, a particular set of processing events, and a particular combination of modifications at particular sites. A bottom-up experiment measures peptides, and digestion severs every covalent relationship between them. Two peptides from the same protein in the same run are two independent observations whose molecules of origin are unknowable. Finding peptide A phosphorylated and peptide B acetylated establishes that some molecules carried the phosphate and some carried the acetyl group; it establishes nothing about whether any single molecule carried both.

The combinatorics make this more than a technicality. A protein with 10 modifiable sites, each independently occupied or not, has 2<sup>10</sup> = 1024 possible proteoforms; peptide-level measurement provides 10 marginal occupancies and no joint distribution. Observations within a single peptide are the exception — two phosphosites on one tryptic peptide are observed together or not at all — which is why the resolvable unit of co-occurrence is the peptide, not the protein, and why missed cleavages, usually a nuisance, carry real information here. Multi-enzyme digestion extends the resolvable unit by generating overlapping peptides whose co-occurrence constraints can be chained, which is the premise of proteoform-aware DIA designs, but the chain breaks wherever no peptide spans two sites.

Any statement of the form "proteoform X is upregulated" derived from bottom-up data is therefore an inference from marginals, and the gap between marginals and joints is where the biology usually lives: a kinase cascade that phosphorylates two sites cooperatively and one that phosphorylates them independently produce identical peptide-level measurements.

## Crosslinking MS

A chemical crosslinker with two reactive groups and a spacer covalently joins two residues that were within reach of each other in the folded state. After digestion, the crosslinked pair appears as a single precursor whose mass is the sum of the two peptide masses plus the spacer, and whose fragmentation yields two interleaved ion series. Each identified pair is a distance restraint between two positions in sequence space.

**Chemistry.** The workhorses are homobifunctional NHS esters reacting with lysine ε-amines and the protein N terminus: DSS, and its sulfonated water-soluble analogue BS3, with a fully extended spacer of 11.4 Å between the two linked nitrogens (Merkley et al., *Protein Sci.* 2014, 23, 747-759). Zero-length carbodiimide chemistry joins lysines to acidic residues with no spacer at all, and photoactivatable and cysteine-reactive chemistries extend the residue coverage. **MS-cleavable** linkers add a bond in the spacer that breaks at lower collision energy than the peptide backbone, so a low-energy MS2 releases each peptide carrying a characteristic remnant. For DSSO the remnant masses are 54.01056, 85.98264 and 103.99320 Da, giving a signature doublet separation of about 32 Da between the alkene and thiol remnants (and 18.01 Da between two of them, a water loss); for DSBU they are 85.05276 and 111.03203 Da, separated by about 26 Da (Kolbowski et al., *Anal. Chem.* 2022, 94, 7779-7786).

**The search space.** A non-cleavable crosslink search must consider pairs of database peptides, so for n candidate peptides the space is (n² + n)/2 — quadratic where a linear search is linear, which for a proteome-scale database is the difference between feasible and not. An MS-cleavable linker collapses this: the doublet gives the two individual peptide masses, so each is searched linearly, either from an MS3 scan of the released peptide or from the stub-containing fragments in the same MS2.

The received explanation of why MS-cleavable linkers work better is that mass release reduces the search space. Direct comparison says otherwise. Doublets were detectable for at least one peptide in 90-98% of crosslink spectrum matches, but MS3 triggering was correct on both peptides for only 41%; and searching DSSO data as if non-cleavable still yielded 1,866 heteromeric CSMs against 3,064 after post-hoc doublet filtering and 3,308 for BS3, while the cleavable search of the same DSSO data gave 7,316 — a 121% increase over BS3 that doublet filtering alone recovers less than half of. The increase was attributed to the stub-containing fragments, which improve backbone sequence coverage of both peptides. The conclusion is that improved peptide backbone fragmentation, not search-space reduction, is the primary advantage (Kolbowski et al., *Anal. Chem.* 2022, 94, 7779-7786).

```python
import numpy as np

# DSSO remnant masses retained on a peptide after MS-cleavage.
DSSO_STUBS = {"alkene": 54.01056, "thiol": 85.98264, "sulfenic": 103.99320}
PROTON = 1.00727646688


def doublet_pairs(mz, intensity, charge_states=(1, 2, 3), tol_ppm=20.0,
                  separations=(("alkene", "thiol"), ("thiol", "sulfenic"))):
    """Peaks differing by a stub-pair mass difference at a consistent charge:
    the same peptide released with two different remnants."""
    order = np.argsort(mz)
    mz, intensity = np.asarray(mz)[order], np.asarray(intensity)[order]
    hits = []
    for a, b in separations:
        d = DSSO_STUBS[b] - DSSO_STUBS[a]
        for z in charge_states:
            shift = d / z
            tol = mz * tol_ppm * 1e-6 + shift * tol_ppm * 1e-6
            lo = np.searchsorted(mz, mz + shift - tol, side="left")
            hi = np.searchsorted(mz, mz + shift + tol, side="right")
            for i in range(mz.size):
                for j in range(lo[i], hi[i]):
                    if j == i:
                        continue
                    hits.append({"low_mz": mz[i], "high_mz": mz[j], "z": z,
                                 "stubs": (a, b),
                                 "peptide_mass": z * (mz[i] - PROTON) - DSSO_STUBS[a],
                                 "intensity": min(intensity[i], intensity[j])})
    return sorted(hits, key=lambda h: -h["intensity"])


def consistent_with_precursor(hits, precursor_mz, precursor_z, linker=158.00376,
                              tol_da=0.05):
    """Keep doublets whose released peptide mass, paired with a second released
    mass, reconstructs the crosslinked precursor. This is the constraint that
    separates real doublets from coincidental peak pairs."""
    total = precursor_z * (precursor_mz - PROTON) - linker
    masses = np.array([h["peptide_mass"] for h in hits])
    out = []
    for i, h in enumerate(hits):
        partner = total - h["peptide_mass"]
        if np.any(np.abs(masses - partner) < tol_da):
            out.append({**h, "partner_mass": float(partner)})
    return out


rng = np.random.default_rng(1)
m_alpha, m_beta = 1245.6210, 1702.8431          # two linked peptide masses
linker = 158.00376
prec_z = 4
prec_mz = (m_alpha + m_beta + linker + prec_z * PROTON) / prec_z

peaks = []
for m in (m_alpha, m_beta):
    for stub in DSSO_STUBS.values():
        for z in (1, 2):
            peaks.append(((m + stub + z * PROTON) / z, rng.lognormal(2.0, 0.3)))
peaks += [(v, rng.lognormal(-0.5, 0.6)) for v in rng.uniform(200, 1800, 400)]
mz, inten = map(np.array, zip(*peaks))

hits = doublet_pairs(mz, inten)
kept = consistent_with_precursor(hits, prec_mz, prec_z, linker)
print(f"candidate doublets {len(hits)}, precursor-consistent {len(kept)}")
found = sorted({round(h['peptide_mass'], 2) for h in kept})
print(f"released peptide masses recovered: {found}")
print(f"truth: {m_alpha:.2f}, {m_beta:.2f}")
```

**FDR.** A crosslink match is right only if both peptides are right, so the error of the pair is bounded below by the error of the worse identification (Trnka et al., *Mol. Cell. Proteomics* 2014, 13, 420-434). Target-decoy accounting therefore distinguishes three classes: target-target (TT), target-decoy together with decoy-target (TD), and decoy-decoy (DD). DD matches model the pairs in which both peptides are false, and TD those in which one is, so the correction subtracts the double-counting of DD within TD; the exact combination differs between directional crosslinkers, where the A-B and B-A spectra are distinguishable, and non-directional ones, where they are not (Fischer and Rappsilber, *Anal. Chem.* 2017, 89, 3829-3833). Three further properties make the crosslink case harder than the linear one.

- **Error propagates upward through aggregation.** True matches are redundant — several spectra per peptide pair, several peptide pairs per residue pair, several residue pairs per protein pair — while false matches are isolated, so aggregating raises rather than lowers the error rate. At 5% PSM-level FDR the measured rate was 5.8% at peptide-pair level and 8.4% at residue-pair level, so FDR must be controlled at the level the conclusions are drawn at, which is usually residue pairs or protein pairs.
- **Self and heteromeric links have different search spaces.** A link within one protein (or between copies of it) is drawn from a far smaller candidate space than a link between two different proteins, so their nulls differ and their FDRs must be estimated separately (Walzthoeni et al., *Nat. Methods* 2012, 9, 901-903).
- **Decoys can be too sparse to model the tail.** For a small database, the number of decoy matches may be too few to locate a 1% threshold, and the estimate becomes a function of search parameters such as whether contaminant proteins were included (Leitner et al., arXiv:2007.00383).

**Restraints.** The usable output is a distance bound, not a distance. The spacer length bounds the separation of the two linked nitrogens, but the modelled coordinates are usually Cα positions, and the lysine side chain contributes several ångström of reach at each end with a conformational distribution of its own. Mining molecular dynamics trajectories of 766 proteins and 43,511 lysine pairs for the fraction whose Nζ atoms come within 11.4 Å gave a recommended Cα-Cα upper bound of 26-30 Å for DSS and BS3, with the value depending on whether the maximum, median or minimum of each pair's simulated distance distribution is required to satisfy the linker — 22 Å under the strictest criterion and 38 Å under the loosest (Merkley et al., *Protein Sci.* 2014, 23, 747-759). The bound is one-sided and soft: a satisfied restraint is weak evidence, an unsatisfied one is evidence against, and a structure can violate a handful of restraints because of the FDR, local flexibility or an alternative conformational state.

Two uses follow. In integrative modelling, the restraints enter a scoring function alongside cryo-EM densities, SAXS profiles and homology constraints (Ch. 11, Ch. 245), and the output is an ensemble whose spread reflects how little the restraints determine. As validation of a predicted structure (Ch. 11, Ch. 130), the restraint set is a cheap experimental check on a complex or interface the predictor had no co-evolutionary signal for: the fraction of crosslinks satisfied is reported alongside the predictor's own confidence, and a model with high predicted confidence and a large violated fraction is a model of the wrong assembly. The measurement that makes this informative is that crosslinks report the solution ensemble, including flexible regions absent from crystal structures, so some violations are the data being right about something the model is not representing.

## Top-down proteomics

Top-down measures intact proteins, and so measures proteoforms directly rather than inferring them. The precursor mass is the proteoform's mass, modifications included; fragmentation of the whole chain localises them; co-occurrence is not a question, because one molecule produced the spectrum.

**Deconvolution.** An intact protein in electrospray appears as a charge-state envelope, a series of peaks at (M + z·m<sub>p</sub>)/z for a contiguous range of z, each itself an isotope distribution whose monoisotopic peak is undetectable above roughly 20 kDa. The first computational step converts the envelope to a single neutral monoisotopic or average mass, by jointly assigning charges to peaks and fitting an averagine isotope model; THRASH and MS-Deconv are the classical implementations (Kou et al., *Bioinformatics* 2016, 32, 3495-3497). Deconvolution errors are the dominant upstream error source, and their characteristic failures are systematic rather than random: a harmonic error assigns 2z instead of z and reports half the true mass, and a monoisotopic misassignment reports a mass off by an integer number of neutron masses.

```python
import numpy as np

PROTON = 1.00727646688


def deconvolve_envelope(mz, intensity, z_range=(5, 60), tol_ppm=30.0,
                        min_states=3, mass_tol_da=0.5):
    """Charge-state deconvolution: every peak proposes a neutral mass for every
    charge; masses supported by several consistent charge states are real."""
    mz, intensity = np.asarray(mz), np.asarray(intensity)
    props = []
    for z in range(z_range[0], z_range[1] + 1):
        props.append(np.stack([z * (mz - PROTON), np.full(mz.size, z), intensity], 1))
    props = np.concatenate(props)
    props = props[np.argsort(props[:, 0])]

    out, i = [], 0
    while i < props.shape[0]:
        j = i
        while j + 1 < props.shape[0] and props[j + 1, 0] - props[i, 0] < mass_tol_da:
            j += 1
        block = props[i:j + 1]
        states = np.unique(block[:, 1].astype(int))
        if states.size >= min_states and np.ptp(states) == states.size - 1:
            w = block[:, 2]
            out.append({"mass": float(np.average(block[:, 0], weights=w)),
                        "charges": (int(states.min()), int(states.max())),
                        "n_states": int(states.size),
                        "intensity": float(w.sum())})
        i = j + 1
    # A harmonic artefact reports half or double a real mass at half the states.
    masses = np.array([o["mass"] for o in out])
    for o in out:
        o["harmonic_of"] = [float(m) for m in masses
                            if abs(m - 2 * o["mass"]) < 2.0 or abs(m - 0.5 * o["mass"]) < 2.0]
    return sorted(out, key=lambda o: -o["intensity"])


rng = np.random.default_rng(2)
truth = [15_234.56, 15_314.53]                 # unmodified and +80 (phospho)
peaks = []
for M in truth:
    for z in range(12, 26):
        peaks.append(((M + z * PROTON) / z, rng.lognormal(3.0, 0.2) * np.exp(-((z - 18) / 5) ** 2)))
peaks += [(v, rng.lognormal(0.0, 0.5)) for v in rng.uniform(600, 1400, 300)]
mz, inten = map(np.array, zip(*peaks))

for o in deconvolve_envelope(mz, inten)[:4]:
    print(f"mass {o['mass']:10.2f}  charges {o['charges'][0]}-{o['charges'][1]} "
          f"({o['n_states']} states)  harmonic candidates {o['harmonic_of']}")
print(f"truth: {truth}, difference {truth[1] - truth[0]:.2f} Da")
```

**Fragmentation and coverage.** Collisional activation of a whole protein cleaves preferentially at a few labile positions and leaves the interior unsampled, so sequence coverage is the limiting quantity, not sensitivity. Electron-driven methods cleave the backbone more uniformly and preserve labile modifications, and ultraviolet photodissociation at 193 nm deposits enough energy in a single step to cleave multiple backbone bond types across the chain. The gain from combining is real: paired CID and ETD spectra of the same precursor raised mean peptide-bond coverage to 63.7%, against 40.4% for CID alone and 38.1% for ETD alone (Kou et al., *Bioinformatics* 2016, 32, 3495-3497). Even 64% coverage leaves more than a third of the backbone unsampled, which means a modification in an uncovered stretch is detected as a mass shift and localised only to that stretch.

**Search.** Matching a deconvoluted fragment mass list to a sequence database is a spectral-alignment problem rather than a lookup, because the proteoform may differ from the database entry by an unknown number of unknown mass shifts — terminal truncation, signal-peptide removal, modifications. TopPIC filters candidates with a linked-list index from thousands of proteins down to dozens, aligns each, and allows a user-set number of unknown shifts, each capped at 500 Da by default (Kou et al., *Bioinformatics* 2016, 32, 3495-3497). The cost of permitting shifts is steep: on *E. coli* data, 875 identifications at 1% spectrum-level FDR with no shifts, 1,860 with one, 1,914 with two, and runtimes of 405 s, 1,104 s and 31,930 s respectively. Significance comes from a generating-function E-value or a precomputed lookup table, and the trade is accuracy for speed — 133 s against 86,283 s, for 1,914 against 1,955 identifications. ProSight approaches the same problem with precomputed proteoform databases enumerated from annotated modifications, which is faster where the modification is annotated and blind where it is not.

**Limits.** Intact-mass measurement degrades with mass: resolving a 1 Da difference requires resolving power proportional to the mass, and above roughly 30 kDa the isotope envelope is unresolved on most instruments, so the measurement becomes an average mass with correspondingly worse precision. Separation of intact proteins is harder than separation of peptides, because proteins adsorb, aggregate and elute broadly. Dynamic range is worse, since the signal of one protein is divided across many charge states and many proteoforms rather than concentrated. And throughput is low. The consequence is a coverage inversion relative to bottom-up: top-down resolves proteoforms unambiguously for the abundant, small, soluble fraction of a proteome, and bottom-up resolves peptides ambiguously for nearly all of it.

## Immunopeptidomics and MHC ligand discovery

MHC class I molecules present short peptides on the cell surface for inspection by CD8+ T cells. The ligands are generated by the proteasome and trimmed by aminopeptidases, loaded in the endoplasmic reticulum, and presented as 8-11-mers whose length distribution peaks sharply at 9. Class II ligands are longer, 13-25 residues, with a 9-mer binding core that can sit anywhere in the peptide.

Every assumption of a standard proteomics workflow fails here, and the failures compound.

- **There is no protease.** The ligands are recovered by immunoaffinity purification with a pan-HLA antibody and acid elution, not by digestion. A tryptic or semi-tryptic search is therefore wrong, and the search must be fully non-specific, which multiplies the candidate space by roughly the mean protein length and degrades the score separation that target-decoy FDR depends on (Ch. 75).
- **Tryptic decoys are invalid.** A decoy database built by reversing tryptic peptides preserves a property — the basic C terminus — that the targets do not have, so targets and decoys are separable on composition alone and the null is not exchangeable with the targets. The decoy must be drawn to match the target length and composition distribution of the actual ligandome.
- **Tryptic-trained predictors are invalid.** Fragment-intensity and retention-time models trained on tryptic peptides assume the C-terminal basic residue that immunopeptides lack (Ch. 76). The practical consequence is large: rescoring timsTOF immunopeptidomics data with a model fine-tuned on non-tryptic spectra gave an average 2.7-fold increase in unique HLA class I peptides and 1.8-fold for class II, against 2.2-fold and 1.4-fold on Orbitrap data, and 1.5-1.7-fold for AspN and GluC digests (Adams et al., *Nat. Commun.* 2024, 15, 3956).
- **The spectra themselves are harder.** Class I ligands frequently appear at charge 1+, where collisional fragmentation is poor and the ladder is sparse (Beyond HCD, 2026, bioRxiv 10.64898/2026.09.24.754253) — and 1+ precursors are also where intensity prediction is weakest (Ch. 76).

**Binding and presentation prediction** supplies a prior over which peptides of a protein could be presented, which is used both to reduce the search space and to prioritise candidates. NetMHCpan-4.1 encodes the MHC molecule by a **pseudosequence** of 34 residues — the polymorphic positions in contact with the bound peptide — so that one model covers all alleles including those with no training data, and encodes peptide and pseudosequence with BLOSUM62 rows. Peptides of length ≠ 9 are mapped to candidate 9-mer cores by inserting or deleting residues, with a max-pool passing the gradient through the best-scoring core only. It is an ensemble of 50 MLPs (10 seeds × 5 folds) with two output heads: binding affinity trained on in-vitro IC<sub>50</sub> with MSE, and eluted-ligand presentation trained on MS data with BCE, sharing all parameters but the final linear layer (Reynisson et al., *Nucleic Acids Res.* 2020, 48, W449-W454; architecture detail from Borck et al., 2026, bioRxiv 10.64898/2026.10.22.760998). Multi-allelic MS data, in which each peptide could have come from any of the cell's six class I alleles, is handled by NNAlign_MA: warm up on single-allele data, then iteratively assign each multi-allelic peptide to its best-scoring allele and fine-tune (Alvarez et al., *Mol. Cell. Proteomics* 2019, 18, 2459-2477). Training used 13,245,212 data points over 250 class I molecules, with prediction covering more than 11,000; the class II model used 4,086,230 points over 116 molecules. Scores are reported as a %rank against a reference distribution of random natural peptides for that allele, with defaults of 0.5% for strong and 2% for weak class I binders. MHCflurry 2.0 adds an antigen-processing predictor trained on the flanking sequence context of eluted ligands, composed with the binding model (O'Donnell et al., *Cell Syst.* 2020, 11, 42-48).

Eluted-ligand data improves these models because it carries the composition of everything upstream of binding: proteasomal cleavage preference, TAP transport, source-protein abundance. It also carries artefacts of the assay, and because both signals are learned together, they are hard to separate. Retraining NetMHCpan-4.1 from its public data exposed two.

- **Species imbalance between hits and decoys.** Eluted-ligand hits come largely from human immunopeptidomics, while decoys were drawn from SwissProt without matching the source organism: 86-99% of single-allele and multi-allele hits are found in the human proteome against about 12% of their decoys. A model can separate them on residue statistics that distinguish human from non-human protein fragments rather than on anything related to MHC binding.
- **Cysteine depletion.** MS sample preparation alkylates cysteines, so Cys-containing peptides are under-represented among hits. Decoys drawn without controlling for cysteine content teach the model to down-score cysteine-containing peptides in general, which reflects the assay, not presentation.

Correcting both — redrawing decoys from within each hit's own source protein and matching cysteine status, with the architecture, splits, seeds and schedule unchanged — raised per-allele mean Top-K on a regenerated MS-ligand evaluation set from 0.734 to 0.755, and *worsened* median FRANK on a T-cell-validated CD8 epitope set from 0.0025 to 0.0053, plausibly because the CD8 epitopes are mostly viral while source-protein-matched decoys make the training data more human-specific (Borck et al., 2026, bioRxiv 10.64898/2026.10.22.760998). Reporting only the first number would present the change as a straightforward improvement. Two evaluation sets, same models, opposite directions: the decoy-generating process is part of what the model is scored on, and a benchmark built on inference-only releases cannot measure this at all.

```python
import numpy as np

AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AAS)}


def pseudosequence_positions(aligned_alleles, contact_positions, min_minor=0.01):
    """NetMHCpan's pseudosequence is the intersection of two criteria: the
    position contacts the bound peptide, and it varies between alleles. A
    conserved contact carries no information for distinguishing alleles; a
    polymorphic position far from the groove carries none about binding."""
    arr = np.array([list(s) for s in aligned_alleles])
    keep = []
    for p in sorted(contact_positions):
        col = arr[:, p]
        counts = np.array([(col == a).sum() for a in set(col)], float)
        if counts.size > 1 and (counts.min() / counts.sum()) >= min_minor:
            keep.append(p)
    return keep


def encode(seq, positions=None, dim=len(AAS)):
    """One-hot over the 20 residues. NetMHCpan substitutes BLOSUM62 rows here,
    which has the same shape and makes chemically similar residues close."""
    chars = seq if positions is None else [seq[p] for p in positions]
    out = np.zeros((len(chars), dim))
    for i, a in enumerate(chars):
        if a in AA_IDX:
            out[i, AA_IDX[a]] = 1.0
    return out


def peptide_cores(peptide, core_len=9):
    """Length normalisation: shorter peptides get an inserted gap, longer ones
    a deleted window. Training back-propagates through the best core only."""
    L = len(peptide)
    if L == core_len:
        return [(peptide, 0, 0)]
    if L < core_len:
        gap = core_len - L
        return [(peptide[:i] + "X" * gap + peptide[i:], gap, 0)
                for i in range(1, L)]
    dele = L - core_len
    return [(peptide[:i] + peptide[i + dele:], 0, dele)
            for i in range(1, core_len)]


rng = np.random.default_rng(4)
# 40 alleles over a 180-residue alignment; 38 positions line the groove, of
# which only some vary across the alleles represented.
n_pos, n_allele = 180, 40
contact = sorted(rng.choice(n_pos, 38, replace=False))
conserved = set(rng.choice(contact, 8, replace=False))
consensus = "".join(rng.choice(list(AAS), n_pos))
alleles = []
for _ in range(n_allele):
    s = list(consensus)
    for p in contact:
        if p not in conserved and rng.random() < 0.5:
            s[p] = rng.choice(list(AAS))
    alleles.append("".join(s))

pos = pseudosequence_positions(alleles, contact)
pseudo = "".join(alleles[0][p] for p in pos)
print(f"contact positions {len(contact)}, polymorphic contacts {len(pos)}")
print(f"pseudosequence {pseudo}")

pep = "SLYNTVATLY"
cores = peptide_cores(pep)
x_mhc = encode(alleles[0], pos)
x_pep = encode(cores[0][0])
feat = np.concatenate([x_pep.ravel(), x_mhc.ravel(),
                       [cores[0][1], cores[0][2], len(pep)]])
print(f"{len(cores)} candidate 9-mer cores for an {len(pep)}-mer; "
      f"feature vector {feat.size} dims "
      f"({x_pep.shape[0]}x{x_pep.shape[1]} peptide + "
      f"{x_mhc.shape[0]}x{x_mhc.shape[1]} MHC + indel/length)")
```

**Neoantigen prioritisation** composes these predictors into a pipeline: call somatic variants from tumour and normal sequencing (Part V), translate the affected reading frames, enumerate 8-11-mers spanning each variant, type the patient's HLA, score presentation, filter on tumour expression of the source transcript (Ch. 12), and rank. The honest performance picture has three parts.

The ranking metrics are better than they look and worse than they sound. Median FRANK — the fraction of a source protein's peptides scoring above the true epitope — was 0.0022 for NetMHCpan-4.1 on 1,660 validated CD8 epitopes, meaning the true epitope typically ranks in the top 0.2% of its protein. Across a proteome, the top 0.2% is still tens of thousands of peptides. Median positive predictive value on MS eluted-ligand sets was 0.8291, against 0.7940 for the previous version and 0.7256 for MHCflurry — high, but measured against decoys with the artefacts described above.

Presentation is necessary and far from sufficient. The predictors are trained on what MHC presents, not on what T cells respond to; immunogenicity depends on the T-cell receptor repertoire, central and peripheral tolerance, and the tumour microenvironment, none of which the input features encode. A peptide that is confidently presented and ignored by every T cell in the patient is a correct prediction and a useless one.

The clinical readout is therefore the only decisive evaluation, and it exists: personalised RNA vaccines encoding predicted neoantigens have mobilised polyspecific T-cell responses in melanoma (Sahin et al., *Nature* 2017, 547, 222-226) and in pancreatic cancer, a tumour with a low mutational burden where the neoantigen hypothesis was least expected to work (Rojas et al., *Nature* 2023, 618, 144-150). Those results validate the pipeline as a whole, including the parts where a human curated the output, and not the per-peptide accuracy of any predictor in it. Direct immunopeptidomics remains the way to establish that a specific peptide is presented, which is why its identification rate — the thing non-tryptic intensity prediction improves — is the rate-limiting measurement for the field rather than a technical detail of it.
