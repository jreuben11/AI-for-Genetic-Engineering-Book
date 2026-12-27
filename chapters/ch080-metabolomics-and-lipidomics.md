# Chapter 80 - Metabolomics and Lipidomics

- [A feature is not a compound](#a-feature-is-not-a-compound)
- [Peak detection](#peak-detection)
- [Retention-time alignment and correspondence](#retention-time-alignment-and-correspondence)
- [Annotation of adducts, isotopes and fragments](#annotation-of-adducts-isotopes-and-fragments)
- [Identification and its confidence levels](#identification-and-its-confidence-levels)
- [Computational structure elucidation](#computational-structure-elucidation)
- [Lipidomics](#lipidomics)
- [Isotope tracing](#isotope-tracing)

A single untargeted LC-MS run on an Orbitrap yields tens of thousands of chromatographic features, and only a minority correspond to distinct compounds. Chi, Mitchell, Zheng and Li report a median of 50,771 features in positive-mode and 48,212 in negative-mode Orbitrap studies, of which 18,117 and 11,783 pass basic signal-to-noise and peak-shape filters, and roughly 16,000 group into 5,000-6,000 pre-annotation units averaging about three features each (bioRxiv 2025.02.04.636472, published in *Metabolomics* as "Assessing the metabolomics 'dark matter' by a detectable khipu model"). About 30% of those units match the Human Metabolome Database by neutral mass (31.8% positive, 28.6% negative). Untargeted metabolomics is therefore a feature-detection and feature-grouping problem first, a compound-identification problem second, and the two are routinely conflated when a paper reports "40,000 metabolites".

Definitions used throughout. A *metabolite* is a small molecule (conventionally below about 1,500 Da) that participates in cellular chemistry: sugars, amino acids, organic acids, nucleotides, lipids, cofactors, and the products of their transformation. A *lipid* is a metabolite whose structure is dominated by hydrocarbon chains, making it poorly soluble in water. An *adduct* is the ion actually observed: the neutral molecule M plus or minus a charged species, for example [M+H]⁺ (protonated), [M+Na]⁺, [M-H]⁻, [M+NH₄]⁺. *m/z* is mass-to-charge ratio, the quantity a mass analyser measures. *MS1* is the survey scan of intact precursor ions; *MS/MS* (MS2) is the spectrum of fragments produced by colliding one selected precursor with gas. *Retention time* (RT) is the elution time from the chromatographic column. Instrument classes, acquisition modes and fragment-ion nomenclature are covered in Ch. 74.

## A feature is not a compound

A *feature* is a (m/z, retention time) region with an associated intensity, integrated over the chromatographic peak. One metabolite generates many features, by several independent mechanisms:

- **Isotopologues.** Natural carbon is 1.07% ¹³C, so a compound with n carbons produces an M+1 peak at roughly n × 1.1% of the monoisotopic intensity, an M+2 peak from ¹³C₂ and from ¹⁸O and ³⁴S, and so on.
- **Adducts.** The same neutral mass appears at several m/z depending on what charge carrier attaches. Mobile-phase additives (formate, acetate, ammonium) and alkali contamination multiply this.
- **In-source fragments (ISF).** Fragmentation that occurs in the ion source, before mass selection, places fragment ions in the MS1 scan at the parent's retention time, where they look like independent compounds. The khipu analysis attributes about 8% of positive-mode grouping units and about 1% of all features to ISF, concluding that ISF affect under 10% of LC-MS features (bioRxiv 2025.02.04.636472).
- **Multimers and multiple charge states.** [2M+H]⁺, [M+2H]²⁺.
- **Chromatographic artefacts.** Peak splitting, tailing, and column-bleed or plasticiser contaminants.

Everything downstream inherits this. A differential-abundance test over raw features counts the same compound up to a dozen times, inflating apparent effect counts and corrupting any multiple-testing correction. Grouping features into compound-level units is not cosmetic.

## Peak detection

Two algorithm families dominate. **centWave** (Tautenhahn, Böttcher & Neumann, *BMC Bioinformatics* 2008, 9:504) is the default in XCMS and is two-stage. Stage one builds *regions of interest* (ROIs): every centroid in the first scan seeds an ROI holding a running mean m/z; a centroid in a later scan joins the ROI whose mean lies within μ ppm (default 30 ppm in the paper, 10-25 ppm typical on current Orbitraps), otherwise it seeds a new one. ROIs that stop being extended and hold fewer than p_min centroids are discarded, where p_min follows from the expected peak-width range and the scan spacing. Stage two runs a continuous wavelet transform over each ROI's extracted ion chromatogram using the Mexican-hat wavelet (the normalised second derivative of a Gaussian), locates coefficient maxima at each scale, links them into ridges across scales, and reads peak boundaries by descending the coefficients at the selected scale. Baseline is the mean of the 10%-trimmed extended-ROI intensities and noise their standard deviation, giving SNR = (I_max - BL)/NL. On a 14-compound mixture with 122 required features, centWave recovered 115 against matchedFilter's 114, at slightly higher false-positive count; on dilution series of *Arabidopsis thaliana* seed and leaf extracts its F-score ran up to 14-15% above matchedFilter's.

**ADAP** (the chromatogram builder plus local-minimum resolver used in MZmine 3; Schmid et al., *Nat. Biotechnol.* 2023, 41:447-449) inverts the order: build extended ion chromatograms over the whole run by m/z tolerance, then split them into peaks by wavelet or local-minimum resolution. The practical difference is that chromatogram-first methods handle long, heavily co-eluting traces and ion-mobility dimensions more naturally, while ROI-first methods are cheaper on sparse high-resolution data.

Both assume the chromatographic peak is approximately unimodal with a width inside the configured range. The assumption breaks for isomer pairs that partially co-elute (one peak, two compounds, split or not depending on resolver settings) and for compounds whose peak shape is distorted by column overload. The resolver's minimum-peak-width and signal-threshold parameters determine whether such cases become one feature, two, or none, and no amount of downstream statistics recovers from that decision.

```python
# Real interface: pyOpenMS three-stage untargeted feature detection.
import numpy as np
import pyopenms as oms

exp = oms.MSExperiment()
oms.MzMLFile().load("sample.mzML", exp)
exp.sortSpectra(True)

mtd = oms.MassTraceDetection()
p = mtd.getDefaults()
p.setValue("mass_error_ppm", 10.0)
p.setValue("noise_threshold_int", 1_000.0)
p.setValue("min_trace_length", 3.0)
mtd.setParameters(p)
traces = []
mtd.run(exp, traces, 0)

epd = oms.ElutionPeakDetection()
p = epd.getDefaults()
p.setValue("width_filtering", "fixed")
epd.setParameters(p)
split = []
epd.detectPeaks(traces, split)

ffm = oms.FeatureFindingMetabo()
p = ffm.getDefaults()
p.setValue("isotope_filtering_model", "metabolites (5% RMS)")
p.setValue("remove_single_traces", "true")
p.setValue("report_convex_hulls", "true")
ffm.setParameters(p)
fmap, chroms = oms.FeatureMap(), []
ffm.run(split, fmap, chroms)

table = np.array([(f.getMZ(), f.getRT(), f.getIntensity(), f.getCharge())
                  for f in fmap])
print(table.shape, "features; charge>1:", int((table[:, 3] > 1).sum()))
```

`isotope_filtering_model` already collapses detected isotopologues into one feature with a charge assignment, which is why the pyOpenMS output is closer to compound-level than a bare centWave peak list.

```python
# centWave-style ROI accumulation and Mexican-hat ridge detection, numpy.
import numpy as np

def build_rois(spectra, ppm=20.0, min_points=5, min_intensity=100.0):
    """spectra: list of (mz, intensity) centroid arrays, one per scan, RT order.
    Returns closed ROIs as dicts with mean m/z, scan indices and intensities."""
    open_rois, closed = [], []
    for s, (mz, inten) in enumerate(spectra):
        sel = inten >= min_intensity
        mz, inten = mz[sel], inten[sel]
        order = np.argsort(mz)
        mz, inten = mz[order], inten[order]
        means = np.array([r["mz"] for r in open_rois], dtype=float)
        used = np.zeros(len(open_rois), dtype=bool)
        for m, i in zip(mz, inten):
            matched = False
            if means.size:
                j = int(np.argmin(np.abs(means - m)))
                if not used[j] and abs(means[j] - m) / m * 1e6 <= ppm:
                    r = open_rois[j]
                    r["mzs"].append(m); r["ints"].append(i); r["scans"].append(s)
                    r["mz"] = float(np.mean(r["mzs"]))
                    means[j] = r["mz"]; used[j] = True
                    matched = True
            if not matched:
                open_rois.append({"mz": float(m), "mzs": [m],
                                  "ints": [i], "scans": [s]})
                means = np.append(means, m)
                used = np.append(used, True)
        survivors = []
        for j, r in enumerate(open_rois):
            if used[j]:
                survivors.append(r)
            elif len(r["scans"]) >= min_points:
                closed.append(r)
        open_rois = survivors
    closed += [r for r in open_rois if len(r["scans"]) >= min_points]
    return closed

def cwt(eic, scales):
    """Mexican-hat continuous wavelet transform, edge-padded, same length out."""
    out = np.empty((len(scales), eic.size))
    for k, s in enumerate(scales):
        half = int(np.ceil(4 * s))
        t = np.arange(-half, half + 1) / s
        psi = (1 - t ** 2) * np.exp(-t ** 2 / 2) / (np.sqrt(3 * s) * np.pi ** 0.25)
        out[k] = np.convolve(np.pad(eic, half, mode="edge"), psi, mode="valid")
    return out

def ridge_peaks(eic, scales=(1., 2., 3., 5., 8., 13.), min_span=3, snr_min=10.0):
    W = cwt(eic, list(scales))
    maxima = [np.where((W[k, 1:-1] > W[k, :-2]) & (W[k, 1:-1] >= W[k, 2:])
                       & (W[k, 1:-1] > 0))[0] + 1 for k in range(W.shape[0])]
    ridges = [[(0, i)] for i in maxima[0]]          # (scale index, position)
    for k in range(1, W.shape[0]):
        free = list(maxima[k])
        for ridge in ridges:
            ks, pos = ridge[-1]
            if ks != k - 1 or not free:
                continue
            j = int(np.argmin([abs(f - pos) for f in free]))
            if abs(free[j] - pos) <= max(2, int(scales[k])):
                ridge.append((k, free.pop(j)))
        ridges += [[(k, f)] for f in free]
    trimmed = np.sort(eic)[int(0.05 * eic.size):eic.size - int(0.05 * eic.size)]
    bl, nl = trimmed.mean(), max(trimmed.std(), 1e-12)
    peaks = []
    for ridge in ridges:
        if len(ridge) < min_span:
            continue
        k, pos = max(ridge, key=lambda kp: W[kp[0], kp[1]])
        lo = hi = pos
        while lo > 0 and W[k, lo - 1] > 0:
            lo -= 1
        while hi < eic.size - 1 and W[k, hi + 1] > 0:
            hi += 1
        snr = (eic[lo:hi + 1].max() - bl) / nl
        if snr >= snr_min:
            peaks.append({"apex": pos, "lo": lo, "hi": hi, "scale": scales[k],
                          "area": float(eic[lo:hi + 1].sum()), "snr": float(snr)})
    return peaks
```

The nearest-mean ROI search is O(centroids x open ROIs) per scan; XCMS and pyOpenMS keep the open set in an m/z-ordered index. Genome- and run-scale inner loops of this shape are the case for Rust (Ch. 17).

## Retention-time alignment and correspondence

Retention time drifts between injections by seconds to tens of seconds, from column ageing, temperature, and pressure. Two distinct operations follow, and conflating them is a common error.

**Alignment (retention-time correction)** warps each sample's time axis onto a common one. *OBI-Warp* (Prince & Marcotte, *Anal. Chem.* 2006, doi:10.1021/ac0605344) does this without peak lists: it computes a similarity matrix between the full MS1 profiles of two runs and finds a monotonic path through it by ordered bijective interpolated warping, a dynamic-time-warping variant constrained to be a function (one target time per source time). Because it uses the raw signal, it works when peak detection is unreliable, but it assumes the two runs contain largely the same chemistry, and it fails when a sample class has genuinely different composition. The *loess* alternative (XCMS `adjustRtime` with the PeakGroups method) is peak-list based: find features present in most samples ("well-behaved" peak groups), fit a local regression of observed RT against the group's median RT per sample, and apply the fitted warp. Its assumption is that enough anchor compounds are shared; with fewer than a few hundred, the fit is driven by noise at the edges of the run.

**Correspondence (grouping)** then decides which features in different samples are the same feature. XCMS's density method bins along m/z, estimates a kernel density of retention times within each bin, and calls a group where the density exceeds a threshold with support from enough samples. The parameters `bw` (bandwidth) and `minFraction` set the trade-off directly: a wide bandwidth merges co-eluting isomers into one group; a narrow one splits a single compound whose RT drifted. Grouping then precedes a second alignment pass, and the alignment-correspondence loop is iterated.

**Gap filling** addresses the resulting missingness. After grouping, a feature present in 80 of 100 samples has 20 missing values, and the missingness is informative: the compound may be genuinely absent, or present below the detection threshold, or detected but not called by the resolver. Filling integrates the raw signal in the m/z-RT window of the group for every sample that lacks a value (XCMS `fillChromPeaks`, MZmine's gap filler). This replaces structurally-missing-not-at-random values with measured intensities including noise, which is preferable to imputation for the third case and misleading for the first. Missing-value mechanisms and imputation in quantitative omics are treated in Ch. 78.

## Annotation of adducts, isotopes and fragments

**CAMERA** (Kuhl et al., *Anal. Chem.* 2012, doi:10.1021/ac202450g) groups features into "pseudospectra" by retention time and intensity correlation across samples, then annotates isotope series by mass difference and candidate adducts by solving for consistent neutral masses within each group.

**CliqueMS** (Senan, Aguilar-Mogas, Navarro, Capellades, Noon, Burks, Yanes, Guimerà & Sales-Pardo, *Bioinformatics* 2019, 35:4089-4097) formalises grouping as network inference. Features are nodes; edge weights are cosine similarities between intensity profiles across retention time (chosen over Pearson correlation because peak shapes are non-linear). The model posits that the probability two features share a group is a power of their similarity, and the algorithm seeks the maximum-likelihood partition into fully connected cliques, merging by the Blondel heuristic and refining single-node moves by Kernighan-Lin. Isotopes are called when two features differ by 1.003355 Da within tolerance and the intensity ratio matches expected abundance; remaining features are tested against NIST-derived adduct and fragment mass shifts within 10 ppm, with a parental mass required to be supported by at least two features and scored by log-plausibility from observed adduct frequencies. Reported annotation coverage, with top-ranked annotation in parentheses: standards mixture 64% (55%) versus CAMERA 32%; retina extract positive mode 70% (57%) versus 43%; MTBLS103 HILIC 84% (68%) versus CAMERA 62%, MS-FLO 57%, xMSannotator 46%. In that data 8,489 positive-mode retina features formed 606 cliques, though the authors note a clique in a complex sample may contain features from more than one metabolite.

Ion identity networking in MZmine 3 and the khipu construction of Chi et al. are the same idea with different combinatorics. None of them resolves the case where two compounds co-elute exactly and share an adduct relationship by coincidence, which is why clique counts over-report compounds at the high-intensity end and under-report at the low.

## Identification and its confidence levels

Two reporting schemes are in use and are not the same. The Metabolomics Standards Initiative Chemical Analysis Working Group (Sumner et al., *Metabolomics* 2007, 3:211-221) defines **four** levels: (1) identified compounds, requiring at least two orthogonal data types matched to an authentic standard run under identical conditions in the same laboratory — literature values from elsewhere are explicitly insufficient; (2) putatively annotated compounds, from physicochemical properties or spectral similarity to a library without a reference standard; (3) putatively characterised compound classes; (4) unknowns, reported by retention time, retention index and prominent ions. Schymanski et al. (*Environ. Sci. Technol.* 2014, doi:10.1021/es5002105) define **five** levels for high-resolution MS, adding an explicit distinction between an unequivocal molecular formula and an exact mass alone at the bottom of the scale. Papers citing "Level 2" without naming the scheme are ambiguous; the two schemes' Level 2 differ in what evidence is admissible.

Spectral library matching compares a query MS/MS spectrum against reference spectra by cosine similarity on aligned fragment m/z, usually with intensity weighting and precursor-mass filtering. The public libraries are GNPS (Wang et al., *Nat. Biotechnol.* 2016, doi:10.1038/nbt.3597), MassBank and MassBank of North America, and the commercial ones are NIST and mzCloud. GNPS also supports *molecular networking*: build a graph whose nodes are consensus spectra and whose edges connect pairs above a modified-cosine threshold, so that an unknown adjacent to an annotated node inherits a class hypothesis. The modified cosine allows a precursor mass shift, which is what makes an analogue related to a library compound detectable, and also what makes the method propagate a wrong annotation through a whole cluster.

The coverage ceiling is structural, not algorithmic: a library match requires the compound to have been purchased, run, and deposited. Everything else needs computation from the spectrum.

## Computational structure elucidation

**SIRIUS** (Dührkop et al., *Nat. Methods* 2019, doi:10.1038/s41592-019-0344-8) solves the molecular-formula problem before the structure problem. Candidate formulas within the precursor mass tolerance are ranked by the sum of an isotope-pattern score — the measured MS1 isotope envelope against each candidate's theoretical envelope — and a fragmentation-tree score. The fragmentation tree is built by assigning every fragment peak its possible subformulas as graph nodes, linking a node to another when one formula is a subformula of the other (a plausible neutral loss), and finding the maximum-a-posteriori connected acyclic subgraph that explains each peak at most once, with unexplained peaks charged as noise. This is the Maximum Colorful Subtree problem; SIRIUS computes trees with the Critical Path heuristic and recomputes the top candidates exactly (Dührkop et al., WABI 2018). Formula accuracy is high enough to be treated as solved in practice on clean spectra: MIST-CF, the formula head of the MIST chemical-formula transformer (Goldman et al., *Nat. Mach. Intell.* 2023, doi:10.1038/s42256-023-00708-3), reaches 84% top-1 and 92% top-5 on NPLIB1, and BUDDY (Xing et al., *Nat. Methods* 2023) 78% and 83%, though on the harder MassSpecGym split both drop sharply, to 48%/69% and 59%/71% respectively (Bohde et al., 2025, arXiv:2502.09571, Table 7).

**CSI:FingerID** (Dührkop et al., *PNAS* 2015, doi:10.1073/pnas.1509788112) then predicts a molecular *fingerprint* — a binary vector whose bits indicate presence of defined substructures — from the fragmentation tree and spectrum with kernel support vector machines, and ranks candidate structures retrieved from a database by fingerprint agreement. On CASMI 2016 positive mode it identified 74.0% correctly against a half-million-structure biocompound database; against PubChem under structure-disjoint cross-validation, 39.4% top-1 and 74.8% top-10 (SIRIUS 4, *Nat. Methods* 2019). The gap between those two numbers is the whole story of retrieval: performance is a function of candidate-list size, and the practical candidate list is the set of compounds someone has already drawn.

**CANOPUS** (Dührkop et al., *Nat. Biotechnol.* 2021, doi:10.1038/s41587-020-0740-8) sidesteps structure entirely and predicts ClassyFire compound classes from the fragmentation spectrum, covering 2,497 classes including classes with no MS/MS training data at all, with 99.7% average cross-validated accuracy on reference data (the paper reports per-class Matthews correlation only for the 782 classes with at least 50 positives). It requires neither a spectral library entry nor a database structure, which makes it the right tool for the majority of features and the wrong tool for any claim about a specific molecule.

**De novo generation** attempts the structure directly. *MSNovelist* (Stravs et al., *Nat. Methods* 2022, doi:10.1038/s41592-022-01486-3) decodes a CSI:FingerID fingerprint to SMILES with a formula-guided LSTM. *DiffMS* (Bohde, Manjrekar, Wang, Ji & Coley, ICML 2025, arXiv:2502.09571) replaces the autoregressive decoder with discrete graph diffusion whose node set is fixed by the heavy-atom composition of the inferred formula, so every sample is a valid molecule with the right formula, and pretrains the decoder on 2.8M fingerprint-structure pairs. *MS2Mol*-class language models and flow-matching variants occupy the same design space.

Reported accuracy makes the state of the problem plain. On NPLIB1 (the GNPS subset used to train CANOPUS, split without scaffold control) DiffMS reaches 8.34% top-1 and 15.44% top-10. On MassSpecGym (Bushuiev et al., NeurIPS 2024, arXiv:2410.23326), whose test molecules are at least ten bond edits from any training molecule under the myopic maximum-common-edge-subgraph distance, DiffMS reaches 2.30% top-1 and 4.25% top-10; the SMILES and SELFIES transformer baselines, Spec2Mol, and MIST+MSNovelist all score 0.00% top-1, and random generation also scores 0.00% (arXiv:2502.09571, Table 1). Bushuiev et al. report that every method they tested suffers near-zero structural accuracy.

The subsequent audits are worse. Musielinski, Teh & Dubrawski (arXiv:2612.31335) show that the in-silico augmentation corpora used to raise these numbers reintroduce the structural proximity the benchmark split was built to exclude: in the ICEBERG corpus distributed with FRIGID, 63.8% of MassSpecGym test molecules have a training neighbour within *one* bond edit, and 98.7% have one within ten. Removing exactly those analogues, versus removing the same number of molecules at random, drops mean top-10 recovery from 12.12% to 0.72% across three paired seeds — an 11.40-point difference attributable to analogue recall rather than generalisation. Training on their screened 16.8M-molecule AURIC corpus leaves top-10 recovery below 1% for both a MIST encoder and a discrete-flow fingerprint predictor, while the same decoder given *true* fingerprints recovers 91.82%. Spectrum-to-fingerprint inference, not structure decoding, is the bottleneck. The corrected comparisons of the MassSpecGym in-the-wild audit (arXiv:2606.19624) put top-1 at 3.3% for MIST 4M-aug with MolForge and 9.1% for FRIGID with refinement, with MS-GPT reporting 10.2%.

De novo structure elucidation from MS/MS is not solved. Retrieval against a structure database, ranked by a predicted fingerprint, remains the practical route, and compound-class assignment remains the only defensible output for most features. The leakage pattern here is the one Ch. 14 describes in general form; the specific lesson is that a benchmark's separation rule must extend to any simulated data used for augmentation, because a perfect simulator makes simulated and measured spectra of a close analogue equivalent as training signal.

```python
# Molecular-formula candidates from exact mass, ranked by isotope-pattern fit.
import itertools
import numpy as np

MONO = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048,
        "O": 15.9949146196, "P": 30.97376163, "S": 31.97207100}
VALENCE = {"C": 4, "H": 1, "N": 3, "O": 2, "P": 3, "S": 2}
# (nominal mass offset, relative abundance) per element, IUPAC 2009 values
ISOTOPES = {
    "C": [(0, 0.9893), (1, 0.0107)],
    "H": [(0, 0.999885), (1, 0.000115)],
    "N": [(0, 0.996205), (1, 0.003795)],
    "O": [(0, 0.997570), (1, 0.000380), (2, 0.002050)],
    "P": [(0, 1.0)],
    "S": [(0, 0.9499), (1, 0.0075), (2, 0.0425), (4, 0.0001)],
}
PROTON = 1.007276466

def isotope_envelope(counts, n_peaks=4):
    """Convolve per-element binomial/multinomial isotope distributions."""
    dist = np.zeros(n_peaks); dist[0] = 1.0
    for el, k in counts.items():
        if k == 0:
            continue
        single = np.zeros(n_peaks)
        for off, ab in ISOTOPES[el]:
            if off < n_peaks:
                single[off] = ab
        for _ in range(k):
            dist = np.convolve(dist, single)[:n_peaks]
    s = dist.sum()
    return dist / s if s > 0 else dist

def rdbe(counts):
    """Ring-and-double-bond equivalents; negative or half-integer rejects."""
    return (1 + 0.5 * sum(c * (VALENCE[e] - 2) for e, c in counts.items()))

def candidate_formulas(mz, measured, charge=1, ppm=5.0, max_counts=None):
    """measured: normalised [M, M+1, M+2, M+3] intensities from the MS1 scan."""
    neutral = mz * abs(charge) - charge * PROTON
    tol = neutral * ppm * 1e-6
    caps = max_counts or {"C": 60, "H": 120, "N": 8, "O": 20, "P": 4, "S": 4}
    measured = np.asarray(measured, float)
    measured = measured / measured.sum()
    out = []
    for c in range(caps["C"] + 1):
        if c * MONO["C"] > neutral + tol:
            break
        for n, o, p, s in itertools.product(range(caps["N"] + 1), range(caps["O"] + 1),
                                            range(caps["P"] + 1), range(caps["S"] + 1)):
            core = c * MONO["C"] + n * MONO["N"] + o * MONO["O"] \
                 + p * MONO["P"] + s * MONO["S"]
            if core > neutral + tol:
                continue
            h = int(round((neutral - core) / MONO["H"]))
            if h < 0 or h > caps["H"]:
                continue
            counts = {"C": c, "H": h, "N": n, "O": o, "P": p, "S": s}
            mass = core + h * MONO["H"]
            if abs(mass - neutral) > tol:
                continue
            r = rdbe(counts)
            if r < 0 or abs(r - round(r * 2) / 2) > 1e-9 or h > 2 * c + n + 2:
                continue
            env = isotope_envelope(counts, len(measured))
            cos = float(env @ measured / (np.linalg.norm(env) * np.linalg.norm(measured)))
            out.append((cos, abs(mass - neutral) / neutral * 1e6, counts))
    return sorted(out, key=lambda t: -t[0])

# Glucose, [M+H]+ = 181.0707; measured M+0..M+3 relative to the base peak.
# Both vectors are sum-normalised inside, so the cosine is scale-invariant.
for cos, err_ppm, f in candidate_formulas(181.0707, [1.0, 0.067, 0.013, 0.001])[:3]:
    print(f"{cos:.4f}  {err_ppm:5.2f} ppm  " +
          "".join(f"{e}{n}" for e, n in f.items() if n))
```

The `h > 2 * c + n + 2` test is the degree-of-unsaturation bound; SIRIUS applies a richer set of element-ratio and heuristic filters (the Seven Golden Rules; Kind & Fiehn, *BMC Bioinformatics* 2007, doi:10.1186/1471-2105-8-105) plus the fragmentation-tree score, which is what collapses the candidate list from hundreds to a handful.

## Lipidomics

Lipids dominate feature counts in most biological matrices and have their own nomenclature because their isomer burden is extreme. The LIPID MAPS shorthand (Liebisch, Fahy et al., *J. Lipid Res.* 2020, 61:1539-1555) is a strict hierarchy of structural resolution, and reporting a level the data do not support is the standard error in the field:

| Level | Example | Evidence required |
|---|---|---|
| Species | `PC 34:1` | Intact m/z and adduct; sum of carbons : double-bond equivalents across chains |
| Molecular species | `PC 16:0_18:1` | MS/MS chain-specific fragments; `_` means sn-position unknown; chains ordered by increasing carbon count |
| sn-position | `PC 16:0/18:1` | `/` means sn-positions proven; needs e.g. differential ion mobility |
| Double-bond position | `FA 18:2(9,12)` | Ozonolysis or photochemical derivatisation; geometry unknown |
| Full structure | `PC 16:0/18:1(9Z)` | Position and geometry (Z = cis, E = trans) |
| Complete structure | `FA 18:1(9Z)` as oleate | Stereochemistry, chiral separation, validated assay |

`PC` is phosphatidylcholine, a glycerophospholipid: a glycerol backbone carrying two fatty-acyl chains at positions sn-1 and sn-2 and a phosphocholine head group at sn-3. `PC 34:1` therefore says only that the two chains together contribute 34 carbons and one carbon-carbon double bond — consistent with 16:0_18:1, 16:1_18:0, 14:0_20:1, and more. Collision-induced dissociation of the intact ion yields chain-specific fragments and lifts the annotation to molecular-species level, but the sn-assignment and the double-bond position do not follow from CID, because the fragment masses are the same either way.

Resolving them needs fragmentation chemistry designed for the purpose. **OzID** reacts mass-selected lipid ions with ozone gas; each carbon-carbon double bond gives two primary product ions whose m/z values locate the bond (*Anal. Chem.* 2008, 80:303-311, doi:10.1021/ac7017684). **UVPD** at 193 or 213 nm cleaves bonds homolytically along the chain, producing a ladder of fragments whose gaps read out unsaturation sites. Both are available on commercial instruments and neither is routine, so the overwhelming majority of published lipidomics is species- or molecular-species-level and the isomers are unresolved. When a paper reports "PC 16:0/18:1 increased", check whether it ran a method capable of proving the slash.

The consequence for machine learning is that lipid identity labels are coarser than they look and their coarseness varies by study. Merging lipidomics datasets annotated at different levels is an assay-heterogeneity problem of the kind Ch. 15 treats: `PC 34:1` in one dataset and `PC 16:0_18:1` in another are not the same label, and collapsing the second to the first loses information while expanding the first to the second invents it.

## Isotope tracing

Abundance says what is present; tracing says where it came from. A *tracer* is a substrate enriched in a heavy stable isotope, most often uniformly labelled [U-¹³C₆]glucose or [1,2-¹³C₂]glucose. Cells metabolise it, and the label distributes through the network according to the fluxes. For each measured metabolite, the readout is its *mass isotopomer distribution* (MID): the vector of fractional abundances at M+0, M+1, ..., M+n for a fragment with n traceable carbons. The MID's shape encodes which pathway supplied the carbon — oxidative pentose phosphate versus glycolysis, for instance, give different M+1/M+2 ratios in the same downstream pool.

Two corrections stand between raw peak areas and an interpretable MID.

**Natural abundance.** Every carbon not derived from the tracer is still 1.07% ¹³C, as are the hydrogens, nitrogens, oxygens and sulfurs of the metabolite and of any chemical derivatisation group. The measured distribution is the true tracer distribution convolved with the natural-abundance distribution of the non-tracer atoms, so the correction is a linear deconvolution. **IsoCor 2** (Millard et al., *Bioinformatics* 2019, 35:4484-4487, doi:10.1093/bioinformatics/btz209) and **AccuCor** (Su et al., *Anal. Chem.* 2017) implement it over the full element set including derivatisation, with high-resolution variants that account for the mass analyser partially resolving ¹³C from ¹⁵N or ²H at the same nominal mass.

**Isotopic purity and tracer dilution.** A commercial [U-¹³C₆]glucose is typically 99% ¹³C per position, and unlabelled carbon enters from media components, serum, and intracellular pools that pre-date the label. Steady-state labelling is only reached after the pool turns over, which for central carbon metabolites is minutes and for lipids or protein-bound amino acids is hours to days.

Even a perfectly corrected MID is not a flux. A flux is a rate, and recovering rates from labelling patterns requires a stoichiometric model of the network plus atom-transition mappings for every reaction, fitted by minimising the discrepancy between simulated and measured MIDs under a steady-state assumption (¹³C metabolic flux analysis) or with explicit dynamics (isotopically non-stationary MFA). The model is where the biology lives: an omitted reaction, a wrong atom mapping, or an unmodelled compartment produces a confidently wrong flux with a tight confidence interval. Constraint-based and genome-scale formulations of the underlying models are covered in Ch. 264 and Ch. 445, and the reaction-rule and thermodynamic machinery that links spectra back to pathway feasibility in Ch. 202.

```python
# Natural-abundance correction of a carbon MID, and mean enrichment.
import math
import numpy as np
from scipy.optimize import nnls

P13C = 0.0107

def carbon_correction_matrix(n_carbon, purity=1.0):
    """M[i, j] = P(measured at M+i | j carbons from a tracer of given purity).
    The n-j carbons not supplied by the tracer carry natural 13C; the j that
    are carry 13C with probability `purity`."""
    n = n_carbon
    M = np.zeros((n + 1, n + 1))
    for j in range(n + 1):
        # natural-abundance 13C among the n-j unlabelled positions
        nat = np.zeros(n + 1)
        for k in range(n - j + 1):
            nat[k] = (math.comb(n - j, k) * P13C ** k
                      * (1 - P13C) ** (n - j - k))
        # tracer positions: each is 13C with probability `purity`
        trc = np.zeros(n + 1)
        for k in range(j + 1):
            trc[k] = (math.comb(j, k) * purity ** k
                      * (1 - purity) ** (j - k))
        conv = np.convolve(nat, trc)[:n + 1]
        M[:, j] = conv
    return M

def correct_mid(measured, n_carbon, purity=0.99):
    """measured: raw M+0..M+n areas. Returns a non-negative, normalised MID."""
    M = carbon_correction_matrix(n_carbon, purity)
    y = np.asarray(measured, float)
    y = y / y.sum()
    x, _ = nnls(M, y)
    return x / x.sum() if x.sum() > 0 else x

def mean_enrichment(mid):
    """Average fraction of carbon positions carrying the label."""
    mid = np.asarray(mid, float)
    n = mid.size - 1
    return float((np.arange(n + 1) @ mid) / n)

# Citrate C6 fragment, cells fed [U-13C6]glucose: raw areas M+0..M+6
raw = [0.412, 0.071, 0.238, 0.049, 0.031, 0.018, 0.181]
mid = correct_mid(raw, n_carbon=6, purity=0.99)
print(np.round(mid, 4), "mean enrichment", round(mean_enrichment(mid), 4))
```

`nnls` rather than `lstsq` because the correction matrix is ill-conditioned for large n and an unconstrained solve returns negative fractional abundances, which are not interpretable and propagate into the flux fit. The M+2 and M+6 mass in this example is the signature of acetyl-CoA entering the TCA cycle from labelled pyruvate; distinguishing the routes that produce it is exactly what the model, not the MID, has to do.
