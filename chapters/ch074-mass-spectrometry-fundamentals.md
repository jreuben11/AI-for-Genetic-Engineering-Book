# Chapter 74 - Mass Spectrometry Fundamentals

- [From proteins to measurable ions](#from-proteins-to-measurable-ions)
  - [Protease specificity and missed cleavages](#protease-specificity-and-missed-cleavages)
  - [The LC-MS/MS cycle](#the-lc-msms-cycle)
- [Fragmentation and the ion series](#fragmentation-and-the-ion-series)
  - [Activation methods](#activation-methods)
- [Instrument classes, resolution and accuracy](#instrument-classes-resolution-and-accuracy)
- [Duty cycle, data-dependent acquisition and its stochasticity](#duty-cycle-data-dependent-acquisition-and-its-stochasticity)
- [Ion mobility as an orthogonal separation](#ion-mobility-as-an-orthogonal-separation)
- [Why data-independent acquisition exists](#why-data-independent-acquisition-exists)
- [What reaches the software](#what-reaches-the-software)

A mass spectrometer measures one quantity: the mass-to-charge ratio of an ion. Everything a proteomics experiment reports — which proteins are present, which residues carry a phosphate, how much of each changed between conditions — is inferred from that single scalar, measured for intact peptide ions and again for the pieces they break into. The inference is underdetermined at every stage, and the chapters that follow (Ch. 75-79) are, in effect, successive attempts to constrain it. The vocabulary and the arithmetic needed for all of them are set out here.

## From proteins to measurable ions

A protein is a linear polymer of amino acid **residues** joined by amide bonds (Ch. 5). Twenty residue types occur in the standard genetic code, each contributing a fixed monoisotopic mass to the chain; a free protein or peptide adds one water molecule (18.010565 Da) to close its two termini. Residue masses span 57.02146 Da (glycine) to 186.07931 Da (tryptophan), and two pairs are problematic: leucine and isoleucine are exactly isobaric (113.08406 Da), and glutamine differs from lysine by 0.03639 Da, which a 10 ppm instrument resolves at m/z 400 but a unit-resolution ion trap does not.

Intact proteins are poor analytes. They carry many charges, fragment into uninformative pieces, and span a dynamic range of roughly ten orders of magnitude in human plasma. The **bottom-up** workflow therefore digests proteins into peptides before analysis, and reconstructs protein-level statements from peptide-level evidence afterwards — a lossy step whose consequences for inference appear in Ch. 75 and for quantification in Ch. 78. **Top-down** proteomics, which measures intact proteoforms, is treated in Ch. 79.

### Protease specificity and missed cleavages

Digestion uses a sequence-specific protease. Trypsin dominates because it cleaves the amide bond C-terminal to lysine (K) and arginine (R), producing peptides of 7-20 residues — well matched to chromatographic separation and to fragmentation — and because the basic C-terminal residue retains a proton during fragmentation, which makes the resulting spectra interpretable. The classical Keil rules suppress cleavage when proline follows the K or R, with two exceptions (cleavage does occur at WKP and MRP). The `expasy_rules['trypsin']` regular expression in pyteomics encodes exactly this: `[KR](?=[^P])|(?<=W)K(?=P)|(?<=M)R(?=P)`.

Digestion is incomplete. A **missed cleavage** is a K or R that the protease failed to cut, so the observed peptide spans two or more fully cleaved units. Search software must therefore enumerate peptides with zero, one or two missed cleavages, which multiplies the candidate set; three or more is rarely worth the cost. A **semi-tryptic** peptide has one tryptic terminus and one that arose from non-specific cleavage in the sample or during handling, and admitting semi-tryptic candidates multiplies the search space by roughly the mean peptide length. Non-tryptic searches — necessary for immunopeptidomics (Ch. 79), where MHC ligands are produced by the proteasome and not by trypsin — remove the constraint entirely. The cost of these choices is quantified in Ch. 75.

Alternative proteases (Lys-C, Glu-C, chymotrypsin, Asp-N) shift the cleavage pattern and are used to cover regions trypsin leaves as peptides too short or too long to detect. They also break the C-terminal-basic-residue assumption that intensity-prediction models were trained under (Ch. 76).

### The LC-MS/MS cycle

The digest is separated by reversed-phase liquid chromatography: peptides adsorb to a hydrophobic stationary phase and elute as the organic fraction of the mobile phase rises, each at a characteristic **retention time** whose reproducibility within an instrument is high and across laboratories is not. Gradient lengths run from a few minutes to several hours; shorter gradients compress more peptides into each unit of acquisition time and therefore worsen every multiplexing problem described below.

The eluent is ionised by electrospray, which transfers peptides into the gas phase as protonated species. The **charge state** z is the number of retained protons, usually 2 or 3 for tryptic peptides, because the N-terminal amine and the C-terminal K or R each take one. The measured quantity is

```
m/z = (M + z * 1.00727646688) / z
```

where M is the neutral monoisotopic mass of the peptide and 1.00727646688 Da is the proton mass (the hydrogen atom mass less one electron). A **monoisotopic** mass is computed from the lightest stable isotope of each element; an **average** mass uses natural-abundance weights and is 0.5-1 Da higher for a tryptic peptide, so the two must never be mixed in a tolerance calculation.

Because carbon is 1.1% <sup>13</sup>C, a peptide ion appears as an **isotope envelope** rather than a single peak: a series of peaks spaced 1.00335 Da apart in neutral mass, hence 1.00335/z in m/z. The spacing is how the instrument assigns charge, and the relative heights, which follow from the elemental composition, are how it confirms the assignment. For peptides above roughly 1800 Da the second isotope exceeds the monoisotopic peak in height, so the monoisotopic mass must be inferred from the envelope shape rather than read off the tallest peak; a mis-assignment here produces a precursor mass off by exactly 1.00335 Da, a recognisable failure mode that open searches (Ch. 75) recover.

```python
import numpy as np
from pyteomics import mass, parser

PROTON = 1.00727646688
H2O = mass.calculate_mass(formula="H2O")      # 18.010565
NEUTRON = 1.00335483507                        # 13C - 12C mass difference
AA = mass.std_aa_mass                          # monoisotopic residue masses

def tryptic_peptides(protein, missed=2, min_len=7, max_len=40):
    """Trypsin cuts after K or R, not before P. 'trypsin' in pyteomics encodes
    the Keil rules, including the WKP and MRP exceptions."""
    peps = parser.cleave(protein, parser.expasy_rules["trypsin"], missed_cleavages=missed)
    return sorted(p for p in peps if min_len <= len(p) <= max_len)

def precursor_mz(seq, charge):
    neutral = sum(AA[a] for a in seq) + H2O
    return (neutral + charge * PROTON) / charge

def isotope_envelope(seq, charge, n_peaks=4):
    """Peaks are spaced NEUTRON/charge apart; relative heights follow from the
    elemental composition of the peptide itself."""
    comp = mass.Composition(sequence=seq)
    mzs = [precursor_mz(seq, charge) + k * NEUTRON / charge for k in range(n_peaks)]
    heights = np.zeros(n_peaks)
    mono = mass.calculate_mass(composition=comp)
    for c, abundance in mass.isotopologues(comp, report_abundance=True,
                                           overall_threshold=1e-4):
        k = int(round(mass.calculate_mass(composition=c) - mono))
        if 0 <= k < n_peaks:
            heights[k] += abundance
    return np.array(mzs), heights / heights.max()

def charge_from_spacing(mzs):
    """The inverse problem the instrument solves in real time: read z off the
    isotope spacing of a detected cluster."""
    return int(round(NEUTRON / np.median(np.diff(np.sort(mzs)))))

prot = "MKVLAAGIVGLNLGGKSAMPLERTIDEAQKFYTDSLASVLR"
for p in tryptic_peptides(prot, missed=1)[:3]:
    mzs, h = isotope_envelope(p, 2)
    print(f"{p:<24} [M+2H]2+ {mzs[0]:10.4f}  envelope {np.round(h, 3)}  "
          f"z={charge_from_spacing(mzs)}")
```

Selected precursors are isolated by a quadrupole mass filter set to a window of typically 0.7-2 Th in data-dependent work, fragmented, and the fragments measured in a second stage — the MS2 or tandem spectrum. The survey scan of intact precursors is MS1.

## Fragmentation and the ion series

Collisional activation deposits internal energy that redistributes along the peptide backbone and breaks the weakest bond, which for an even-electron protonated peptide is the amide C-N bond. Cleaving that bond yields a complementary pair: the N-terminal piece retaining the charge is a **b** ion, the C-terminal piece a **y** ion. Secondary loss of CO from a b ion gives an **a** ion. Electron-driven dissociation instead cleaves the N-Cα bond, giving **c** and **z** ions, and the Cα-C bond gives the rarely observed **a**/**x** pair.

The masses follow directly from the residue sums. Let the peptide have residues r<sub>1</sub>...r<sub>n</sub>. For a fragment of charge z:

```
b_i  = (sum(r_1..r_i)            + z * proton) / z
y_j  = (sum(r_{n-j+1}..r_n) + H2O + z * proton) / z
a_i  = b_i - CO/z                               CO  = 27.994915
c_i  = b_i + NH3/z                              NH3 = 17.026549
x_j  = y_j + (CO - 2H)/z
z_j  = y_j - NH3/z
z•_j = z_j + H/z                                H   = 1.007825
```

with `proton = 1.00727646688` and `H2O = 18.010565`. The b and y series are complementary: b<sub>i</sub> + y<sub>n-i</sub> = M + 2·proton for singly charged fragments, a relation that spectrum-annotation code uses to resolve ambiguous assignments and that de novo algorithms (Ch. 77) exploit to walk a spectrum graph. The practical ETD product is the radical z• ion, not z, so a pipeline configured for z rather than z• mis-assigns every C-terminal fragment by 1.00783 Da.

Post-translational modifications enter as a delta added to the residue mass at a single position, which shifts every fragment spanning that position and leaves the others unchanged. Phosphorylation adds 79.96633 Da, carbamidomethylation of cysteine (from the standard iodoacetamide alkylation step) adds 57.02146 Da and is normally treated as fixed, oxidation of methionine adds 15.99491 Da. The ions that distinguish one site from an adjacent one are the ones falling between them; localisation scoring is treated in Ch. 79.

```python
import numpy as np
from pyteomics import mass

PROTON = 1.00727646688
H2O = mass.calculate_mass(formula="H2O")
NH3 = mass.calculate_mass(formula="NH3")   # 17.026549
CO = mass.calculate_mass(formula="CO")     # 27.994915
H = mass.calculate_mass(formula="H")       # 1.007825
AA = mass.std_aa_mass

N_TERM_OFFSET = {"a": -CO, "b": 0.0, "c": NH3}
C_TERM_OFFSET = {"x": H2O + CO - 2 * H, "y": H2O, "z": H2O - NH3,
                 "z+1": H2O - NH3 + H}      # z+1 is the ETD radical z-dot ion

def fragment_ladder(seq, types=("b", "y"), max_charge=2, mods=None):
    """m/z of every backbone fragment. mods maps a 0-based residue index to a
    monoisotopic delta, e.g. {4: 79.96633} for a phosphate on residue 5."""
    res = np.array([AA[a] for a in seq], dtype=np.float64)
    if mods:
        for i, d in mods.items():
            res[i] += d
    prefix = np.cumsum(res)[:-1]          # residues 1..n-1 from the N terminus
    suffix = np.cumsum(res[::-1])[:-1]    # residues n..2 from the C terminus
    out = {}
    for t in types:
        base = prefix + N_TERM_OFFSET[t] if t in N_TERM_OFFSET else suffix + C_TERM_OFFSET[t]
        for z in range(1, max_charge + 1):
            out[(t, z)] = (base + z * PROTON) / z
    return out

seq = "SAMPLER"
lad = fragment_ladder(seq, types=("b", "y", "c", "z+1"), max_charge=1)
for i in range(len(seq) - 1):
    print(f"b{i+1} {lad[('b',1)][i]:9.4f}   y{i+1} {lad[('y',1)][i]:9.4f}"
          f"   c{i+1} {lad[('c',1)][i]:9.4f}   z{i+1}+1 {lad[('z+1',1)][i]:9.4f}")

for i in range(1, len(seq)):
    assert abs(lad[("b", 1)][i-1]
               - mass.calculate_mass(sequence=seq[:i], ion_type="b", charge=1)) < 1e-6
    assert abs(lad[("y", 1)][i-1]
               - mass.calculate_mass(sequence=seq[len(seq)-i:], ion_type="y",
                                     charge=1)) < 1e-6
print("b/y ladder agrees with pyteomics")
```

### Activation methods

**CID** (collision-induced dissociation) applies a resonant RF excitation inside an ion trap, raising the precursor's kinetic energy over milliseconds. Only the precursor is resonantly excited, so fragments are not re-fragmented, but the low-mass cut-off of the trap discards ions below roughly one third of the precursor m/z — which removes the reporter ions of isobaric labelling (Ch. 78) and the immonium ions diagnostic of some modifications.

**HCD** (higher-energy collisional dissociation, formally beam-type CID) accelerates ions into a collision cell in a single pass. Activation is faster, there is no low-mass cut-off, and y ions dominate over b ions more strongly than under CID. Energy is specified as a **normalised collision energy** (NCE), a percentage scaled by precursor m/z and charge so that peptides of different size receive comparable internal energy; the absolute energy in eV is NCE times a charge- and m/z-dependent factor. NCE is the single most consequential acquisition parameter for fragment-intensity prediction (Ch. 76), because a model trained at NCE 27 systematically mispredicts spectra acquired at NCE 35 — too low and the ladder is truncated at long fragments, too high and internal fragments and side-chain losses take over.

**ETD** (electron-transfer dissociation) transfers an electron from a radical anion to the multiply protonated peptide, which cleaves the N-Cα bond and yields c and z• ions. The reaction rate scales steeply with charge density, so ETD works well for charge states 3+ and above and poorly for 2+, and it is slower than HCD. Its value is that it preserves labile modifications — phosphate and glycan groups survive ETD but are lost in HCD (Ch. 82) — and that it reads the backbone at a different set of bonds, so c/z ladders disambiguate sites that b/y ladders cannot. **EThcD** applies both, giving b, y, c and z ions in one spectrum at the cost of a more complex and more crowded spectrum, and a quadrupling of the theoretical ion list the search engine must score.

## Instrument classes, resolution and accuracy

**Resolving power** is m/Δm, with Δm the peak width at half maximum. **Mass accuracy** is the deviation of a measured m/z from the true value, expressed in parts per million: a 5 ppm error at m/z 500 is 0.0025 Th. The two are distinct — a well-calibrated low-resolution instrument can be accurate on isolated peaks, and a high-resolution instrument that drifts is not — but resolution is what prevents a neighbouring peak from biasing the centroid, so in crowded spectra accuracy depends on it.

- **Quadrupole ion traps** are fast and sensitive, with unit resolution (Δm ≈ 0.5-0.7 Th) and accuracy of hundreds of ppm. They remain the detector of choice for MS2 in high-throughput multiplexed workflows, where speed matters more than fragment mass accuracy.
- **Orbitraps** measure the image current of ions oscillating axially in an electrostatic field; frequency goes as (m/z)<sup>-1/2</sup>, so resolving power falls as (m/z)<sup>-1/2</sup> and rises linearly with transient acquisition time. Resolution is therefore bought with time, and the trade-off sets the duty cycle: an Orbitrap full scan at 240,000 resolving power corresponds to about 2 Hz (Stewart et al., *Anal. Chem.* 2023, 95, 15656-15664), while MS2 scans in routine DDA or DIA methods run at 7,500-15,000.
- **Time-of-flight** analysers measure flight time over a fixed path; resolving power is roughly constant across the mass range and the acquisition rate is set by the flight time itself, giving kHz spectral rates at resolving power in the tens of thousands. The Bruker timsTOF family pairs a TOF with ion mobility (below).
- The **asymmetric track lossless (Astral)** analyser reaches a repetition rate above 200 Hz in DIA with a fixed 3 ms accumulation time, a 60% duty cycle at that rate, resolving power near 100,000 for MS2 and single-shot mass accuracy within about 3 ppm; it detects single ions where an Orbitrap needs more than ten for a detectable MS2 peak (Stewart et al., *Anal. Chem.* 2023, 95, 15656-15664). Acquisition rates of this order shift the bottleneck from the instrument to the search software, which is the premise of Ch. 75.

## Duty cycle, data-dependent acquisition and its stochasticity

An instrument has one quadrupole and one detector chain, so precursors are analysed serially. In **data-dependent acquisition** (DDA), each cycle takes a survey scan, ranks the detected precursor envelopes by intensity, and fragments the top N — typically 10-40 — before repeating. Two mechanisms shape what gets sampled:

- **Dynamic exclusion** puts a precursor m/z on an exclusion list for a fixed duration (commonly 20-60 s, roughly one to three chromatographic peak widths) after it has been selected, so that the top of the list is not re-fragmented for the whole of its elution. Set too short, the cycle wastes scans re-measuring abundant peptides; set too long, it discards genuine re-elutions and the second charge state of the same peptide.
- The **isolation window** admits every ion within its m/z range, not only the targeted precursor. At typical window widths most MS2 spectra are **chimeric**: in a two-hour HeLa DDA run with 1.3 Th windows, more than two thirds of identified MS2 spectra contained more than one precursor (Frejno et al., *Nat. Methods* 2025). Co-isolation is the dominant source of ratio compression in isobaric quantification (Ch. 78) and the reason the DDA search engines of Ch. 75 increasingly report several peptides per spectrum.

The consequence that motivates everything in Ch. 76 is sampling. The number of MS2 scans per gradient is fixed by the duty cycle, the number of detectable precursors exceeds it in a complex digest, and the precursors that lose the competition in one run are not the same as those that lose it in the next: a small retention-time shift or intensity fluctuation changes which peptide was the N-th most intense at the moment the survey scan fired. Identification is therefore reproducible for abundant peptides and close to a coin flip near the detection limit, and a label-free DDA experiment over many runs produces a peptide-by-run matrix with a large block of structurally missing values — missing not at random, but biased towards low abundance. The imputation problem this creates is Ch. 78's.

```python
import numpy as np

RNG = np.random.default_rng(7)
N_PEPTIDES = 60_000
GRADIENT_MIN = 60.0
MS1_CYCLE_S = 1.0          # one survey scan plus its MS2 scans
TOP_N = 5                  # MS2 scans per cycle
PEAK_WIDTH_S = 18.0        # chromatographic FWHM
EXCLUSION_S = 30.0
LOD = 1.0                  # intensity below which a precursor is not triggered

apex = RNG.uniform(0, GRADIENT_MIN * 60, N_PEPTIDES)
abundance = RNG.lognormal(0.0, 2.3, N_PEPTIDES)        # ~5 orders of magnitude
mz = RNG.uniform(400, 1000, N_PEPTIDES)

def elution(t):
    return abundance * np.exp(-0.5 * ((t - apex) / (PEAK_WIDTH_S / 2.355)) ** 2)

def dda_run(jitter_s=3.0, intensity_cv=0.15):
    """Top-N DDA with dynamic exclusion. Run-to-run variation enters only as
    small retention-time jitter and intensity noise; the sampling decisions they
    flip are not small."""
    global apex, abundance
    apex0, ab0 = apex, abundance
    apex = apex0 + RNG.normal(0, jitter_s, N_PEPTIDES)
    abundance = ab0 * RNG.lognormal(0, intensity_cv, N_PEPTIDES)
    excluded_until = np.zeros(N_PEPTIDES)
    sampled = np.zeros(N_PEPTIDES, dtype=bool)
    for t in np.arange(0, GRADIENT_MIN * 60, MS1_CYCLE_S):
        signal = elution(t)
        eligible = (signal > LOD) & (excluded_until <= t)
        if not eligible.any():
            continue
        idx = np.flatnonzero(eligible)
        pick = idx[np.argsort(signal[idx])[::-1][:TOP_N]]   # most intense first
        sampled[pick] = True
        excluded_until[pick] = t + EXCLUSION_S
    apex, abundance = apex0, ab0
    return sampled

runs = np.array([dda_run() for _ in range(4)])
detectable = abundance > LOD
per_run = runs.sum(1)
in_all, in_any = runs.all(0).sum(), runs.any(0).sum()
print(f"detectable peptides          {detectable.sum()}")
print(f"sampled per run              {per_run.mean():.0f} +/- {per_run.std():.0f}")
print(f"sampled in all 4 runs        {in_all}")
print(f"sampled in at least one run  {in_any}")
print(f"missing-value rate over the union  {1 - in_all / in_any:.1%}")

# DIA: fixed windows tile the precursor range, so coverage is deterministic and
# the cost moves to how many precursors share each window.
for width in (25.0, 8.0, 2.0):
    edges = np.arange(400, 1000 + width, width)
    occupancy = np.histogram(mz[detectable], bins=edges)[0]
    cycle_s = (len(edges) - 1) * 0.015 + MS1_CYCLE_S     # ~15 ms per MS2 window
    print(f"window {width:5.1f} Th: {len(edges)-1:3d} windows, "
          f"median {np.median(occupancy):5.0f} detectable precursors/window, "
          f"cycle {cycle_s:.1f} s")
```

The model is deliberately crude — real abundance distributions, exclusion logic and ionisation efficiencies all differ — but the mechanism it isolates is the real one, and the direction of the effect does not depend on the parameters: coverage per run is capped by the duty cycle, and which peptides fill that cap is resolved stochastically.

## Ion mobility as an orthogonal separation

Ion mobility adds a separation dimension between chromatography and mass analysis. Ions are driven through a buffer gas by an electric field and reach a drift velocity set by the balance of field acceleration and collisions, so the mobility K depends on the ion's shape as well as its mass and charge. The field-normalised quantity reported by instruments is the inverse reduced mobility 1/K<sub>0</sub>, in V·s·cm<sup>-2</sup>. The Mason-Schamp relation converts mobility to a **rotationally averaged collision cross section** (CCS, Ω, in Å²):

```
K0 = (3 z e / 16 N) * sqrt(2 pi / (mu k_B T)) * (1 / Omega)
```

with N the gas number density, μ the reduced mass of ion and gas, and T the gas temperature. CCS is an instrument-independent property of the ion: the effective area it presents to the buffer gas, set by its gas-phase conformation. Because peptide conformations are compact and mass-correlated, CCS correlates with m/z within a charge state, and a plot of 1/K<sub>0</sub> against m/z separates tryptic peptides into distinct bands by charge — singly charged contaminants above, 2+ along one line, 3+ below it. This structure is what makes mobility useful rather than merely additional: mobility removes singly charged chemical noise, and it separates co-eluting isobaric species that the quadrupole cannot.

**TIMS** (trapped ion mobility spectrometry) inverts the usual geometry: a gas flow pushes ions against an opposing electric field gradient, trapping each species at the position where the two balance, and lowering the field then releases them in order of decreasing CCS. Because ions accumulate before they elute, and because one TIMS section can fill while another elutes, the method does not discard the ion beam between measurements. **PASEF** (parallel accumulation-serial fragmentation) synchronises quadrupole selection with the mobility elution so that each released mobility slice is isolated and fragmented in turn. Mobility reproducibility is high enough to serve as a scoring dimension: in diaPASEF, precursor and fragment mobilities correlated with the library at r > 0.99, with a median absolute deviation of 0.6% for fragment mobility (Meier et al., *Nat. Methods* 2020, 17, 1229-1236). Mobility prediction from sequence, and the use of predicted CCS in library-based search, are in Ch. 76.

## Why data-independent acquisition exists

DDA converts a small fraction of the ion beam into fragment spectra — generally much less than 1% for DDA, and 1-3% for conventional 32- or 64-window DIA schemes (Meier et al., *Nat. Methods* 2020, 17, 1229-1236) — and it decides which fraction stochastically. **Data-independent acquisition** removes the decision. A DIA cycle steps a fixed set of isolation windows across the precursor range, fragmenting everything in each window regardless of whether a precursor was detected, so every detectable peptide in every run is fragmented in some window at some time. Missing values become a property of the analysis, not of the acquisition.

The cost is that each MS2 spectrum is now the superposition of every precursor in the window. Window width sets the trade: wide windows mean few windows and a short cycle, so chromatographic peaks are well sampled, but each spectrum mixes hundreds of peptides; narrow windows reduce the mixing and lengthen the cycle until peaks are sampled too sparsely to quantify. In a DIA benchmark dataset analysed with CHIMERYS, more than 82% of identified MS2 spectra contained more than one precursor (Frejno et al., *Nat. Methods* 2025). Identification can therefore no longer proceed spectrum-by-spectrum: a DIA spectrum has no single correct answer. The analysis is instead **peptide-centric** — for each candidate peptide, extract the chromatographic traces of its expected fragments from the window that would contain it, and ask whether they co-elute at the expected retention time with the expected relative intensities. That shifts the burden onto knowing what to expect, which is the subject of Ch. 76, and onto an FDR formalism in which the null hypothesis concerns a query rather than a spectrum.

diaPASEF resolves part of the width trade-off by exploiting the mobility-m/z correlation: because peptides of a given charge lie on a line in that plane, isolation windows can be placed along the line rather than tiling m/z uniformly, so the quadrupole tracks the mobility elution and the window covers only the region where precursors actually are. Reported acquisition-time efficiency is 96%, and the four-ramp scheme raised accumulated peptide ion current roughly five-fold over a conventional DIA scan on HeLa digest (Meier et al., *Nat. Methods* 2020, 17, 1229-1236).

## What reaches the software

Vendor formats (Thermo `.raw`, Bruker `.d`, SCIEX `.wiff`) are converted to the open mzML standard, or read natively by tools that link a vendor SDK; `msconvert` (ProteoWizard) is the standard converter. The fields every downstream algorithm depends on are the same in all of them: scan identifier, MS level, retention time, the centroided m/z and intensity arrays, and — for MS2 — the isolation window target and offsets, the selected precursor m/z and charge if the instrument assigned one, the activation type and the collision energy. The precursor charge is an instrument inference from the isotope envelope and is sometimes absent or wrong, which is why search engines re-derive or enumerate it; the isolation window, not the selected ion m/z, is what determines which peptides could have contributed to the spectrum, and a search that uses only the selected m/z discards the chimeric interpretations that Ch. 75's newer engines are built to recover.

Ion-mobility data break the flat scan model: a timsTOF frame is a three-dimensional array over mobility, m/z and intensity, an order of magnitude larger than an equivalent Orbitrap file, and mzML conversion inflates it further. Tools that handle these data at scale read the native directory and index it themselves, typically with a two-level structure keyed on m/z and sorted on retention time — the same zero-copy, tiered-access strategy that sequence formats use for a different key (Ch. 17, Ch. 28).
