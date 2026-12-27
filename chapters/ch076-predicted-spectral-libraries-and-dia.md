# Chapter 76 - Predicted Spectral Libraries and DIA

- [The library as a function](#the-library-as-a-function)
- [What a fragment-intensity model conditions on](#what-a-fragment-intensity-model-conditions-on)
- [The spectral angle, and why cosine on raw intensities is not it](#the-spectral-angle-and-why-cosine-on-raw-intensities-is-not-it)
- [A sequence-to-intensity model](#a-sequence-to-intensity-model)
- [Retention time: predicting an index, not a time](#retention-time-predicting-an-index-not-a-time)
- [Collision cross section](#collision-cross-section)
- [Library-free DIA](#library-free-dia)
- [Why FDR is harder in DIA than in DDA](#why-fdr-is-harder-in-dia-than-in-dda)
- [diaPASEF: placing windows on the mobility-m/z line](#diapasef-placing-windows-on-the-mobility-mz-line)
- [Where predicted libraries fail](#where-predicted-libraries-fail)

A peptide-centric DIA analysis asks, for each candidate peptide, whether the chromatographic traces of its expected fragments co-elute at the expected retention time with the expected relative intensities (Ch. 74). Every clause of that question requires a quantity the raw data does not supply. The spectral library is the data structure that supplies it, and the question is whether it has to be measured.

## The library as a function

A library entry is keyed on a precursor — a peptidoform (sequence plus modifications at specified positions) and a charge state — and stores three things:

- a vector of relative fragment intensities over a fixed ion layout, conditional on the activation method and energy;
- a retention time, on a scale that transfers between gradients;
- on ion-mobility instruments, a collision cross section, or equivalently the inverse reduced mobility the instrument reports.

An **experimental library** obtains all three by acquiring DDA runs on the same sample matrix, usually fractionated, searching them (Ch. 75), and aggregating the accepted PSMs. The cost is instrument time that produces no biological measurement, and the coverage inherits DDA's stochastic sampling: a peptide the DDA runs never selected has no entry, so the DIA analysis cannot look for it. The library also silently encodes the matrix it was built from, which is why a library from a cell-line digest underperforms on plasma.

A **predicted library** replaces the acquisition with three models applied to an in-silico digest of a FASTA database. Nothing else in the analysis changes: the search engine consumes the same table. The replacement is sound exactly to the extent that the models are accurate on the peptides and conditions at hand, and every failure mode of the approach is a restatement of that condition.

The arithmetic of the in-silico digest is the first constraint. A typical configuration — trypsin without proline suppression, one missed cleavage, lengths 7-35, charges 2+ to 4+, fixed cysteine carbamidomethylation, against the 20,597-protein human reference UP000005640 — defines the hypothesis space before any prediction happens (Wen et al., 2026, bioRxiv 10.64898/2026.03.27.714846), and libraries built this way run to around 10<sup>6</sup> precursors; one Q Exactive benchmark library held 1,854,579 (Yuliantoro et al., 2026, bioRxiv 10.64898/2026.12.18.774881). Admitting variable modifications multiplies this, and admitting non-specific cleavage multiplies it by roughly the mean peptide length. The library size sets both the prediction cost and, more consequentially, the size of the hypothesis space over which false discovery must be controlled.

## What a fragment-intensity model conditions on

**Prosit** (Gessulat et al., *Nat. Methods* 2019) maps a peptide sequence, a precursor charge and a normalised collision energy to relative intensities over a fixed canonical layout: b and y ions at every cleavage position for peptides up to 30 residues, at fragment charges 1 to 3, which is 29 × 2 × 3 = 174 outputs. The network is a GRU encoder-decoder with attention, about 2.5 M parameters, trained with a spectral-angle loss masked to the positions a peptide of the given length actually has (Yang et al., arXiv:2605.01945). Training data came from ProteomeTools, a synthetic-peptide library (Zolg et al., *Nat. Methods* 2017); the widely deployed HCD Prosit 2020 model was trained on about 30 million spectra, 21 million tryptic and 9 million non-tryptic (Adams et al., *Nat. Commun.* 2024, 15, 3956).

**AlphaPeptDeep** (Zeng et al., *Nat. Commun.* 2022) is three models rather than one, and is modification-aware by construction. The MS2 model is an embedding plus positional encoding, four transformer layers at hidden size 256 and two fully connected layers, 3,988,974 parameters, conditioned on sequence, modifications, charge, NCE and instrument type. The retention-time model is a CNN layer followed by two bidirectional LSTM layers at hidden size 128 and two FC layers, 708,224 parameters, conditioned on sequence and modifications only. The CCS model has the same shape, 713,452 parameters, and adds precursor charge.

The modification encoding is what makes the framework extensible. Each modification is represented by the counts of C, H, N, O, S and P in its chemical formula as a 6-dimensional vector, with all other elements passed through a fully connected layer to 2 further dimensions, concatenated into an 8-dimensional descriptor (Zeng et al., *Nat. Commun.* 2022). A modification absent from training is therefore still representable, and transfer learning is cheap: across 21 PTMs the share of PSMs with Pearson correlation ≥ 0.9 rose from 48% for the pretrained model to 87% after fine-tuning on 10 peptides per modification and 93% after 50, with 80% of sequences adding only about 2% more. The authors note the scheme is not expected to handle glycans (Ch. 82).

Conditioning on a variable is not the same as using it. A charge-perturbation probe — predict the same peptide at z = 2 and at z = 3, and measure how often the two predictions agree — found that Prosit, Prosit Transformer and UniSpec changed their predictions for all but 2-4% of peptides, while AlphaPeptDeep produced near-identical predictions for 98.0% of them, despite the charge being correctly wired into the model (Yang et al., arXiv:2605.01945). A model can reach competitive aggregate accuracy by reading charge off sequence correlates and ignoring the scalar, and the deficit appears only where the scalar is the discriminating information.

**Prosit Transformer** replaces the GRU with a transformer encoder-decoder on the same output layout at about 86 M parameters (Ekvall et al., *J. Proteome Res.* 2022, 21, 1359-1364). **Ionara** inverts the output convention: rather than predicting a fixed vector of positions, it takes each candidate fragment as an explicit input described by ion series, charge, cleavage position, fragment length, theoretical m/z and the distribution of modifications on each side of the cleavage, and predicts one intensity per described ion through cross-attention onto the encoded peptide (Yuliantoro et al., 2026, bioRxiv 10.64898/2026.12.18.774881). Because the modification descriptor and the theoretical m/z enter separately, an unseen modification can borrow the descriptor of a chemically related one — an acyl or methyl analogue on the same residue, chosen by smallest mass shift — while keeping the true fragment masses. Over 15 ProteomeTools groups carrying modifications absent from training, this analogue substitution raised group-averaged mean spectral-angle similarity from 0.770 to 0.856.

## The spectral angle, and why cosine on raw intensities is not it

The standard agreement metric treats the two intensity vectors as points on the non-negative orthant of the unit sphere and reports the angle between them. For predicted intensities p and observed intensities t restricted to the set V of ions valid for that peptidoform,

```
SA(p, t) = (k / pi) * arccos( sum_V g(p_i) g(t_i)
                              / ( sqrt(sum_V g(p_i)^2) * sqrt(sum_V g(t_i)^2) ) )
```

with g an intensity transform and k a rescaling convention. The similarity form is 1 − SA. The normalised spectral contrast angle as originally defined uses square-root-transformed, unit-normalised intensities and k = 2 (Toprak et al., *Mol. Cell. Proteomics* 2014, 13, 2056-2071); Prosit and the models that follow it use the same k = 2 convention (Yuliantoro et al., 2026, bioRxiv 10.64898/2026.12.18.774881), while PepSpecBench reports a distance with k = 1 (Yang et al., arXiv:2605.01945). The choice is not cosmetic: intensities are non-negative, so the dot product of the normalised vectors lies in [0, 1] and the angle cannot exceed π/2, which makes 2/π the rescaling that spans the unit interval and 1/π a rescaling that spans only half of it. A reported spectral angle of 0.10 means something different under the two conventions, and cross-paper comparison requires knowing which was used.

Three design choices inside the metric carry most of its behaviour.

- **The restriction to V.** Scoring over a padded fixed-length vector counts agreement on positions that do not exist for a short peptide, which inflates the score with length-dependent bias.
- **The transform g.** Fragment intensities in a tryptic HCD spectrum span two to three orders of magnitude and are dominated by a handful of y ions. On raw intensities the inner product is almost entirely determined by the base peak, so a prediction that places the base peak correctly and every other ion wrongly scores high. The square-root transform compresses the dynamic range so that the mid-intensity ions — the ones that discriminate between candidate peptides, and between modification sites (Ch. 79) — carry weight proportional to their diagnostic value.
- **The arccos.** Without it the metric is a cosine, which saturates: the difference between 0.98 and 0.99 cosine is a factor of roughly 1.4 in angle, and ranking models by cosine compresses exactly the region where they differ.

```python
import numpy as np
from pyteomics import mass

PROTON = 1.00727646688
H2O = mass.calculate_mass(formula="H2O")
AA = mass.std_aa_mass


def ion_layout(seq, max_frag_charge=3):
    """Canonical b/y layout: (cleavage position, series, fragment charge) -> m/z.
    This is the index set V for a peptide of this length."""
    res = np.array([AA[a] for a in seq], dtype=np.float64)
    prefix = np.cumsum(res)[:-1]
    suffix = np.cumsum(res[::-1])[:-1]
    keys, mzs = [], []
    for i in range(len(seq) - 1):
        for series, neutral in (("b", prefix[i]), ("y", suffix[i] + H2O)):
            for z in range(1, max_frag_charge + 1):
                keys.append((i + 1, series, z))
                mzs.append((neutral + z * PROTON) / z)
    return keys, np.asarray(mzs)


def annotate(peak_mz, peak_int, theo_mz, tol_ppm=20.0):
    """Tallest peak within tolerance of each theoretical ion; 0 where none."""
    order = np.argsort(peak_mz)
    pm, pi = np.asarray(peak_mz)[order], np.asarray(peak_int)[order]
    lo = np.searchsorted(pm, theo_mz * (1 - tol_ppm * 1e-6), side="left")
    hi = np.searchsorted(pm, theo_mz * (1 + tol_ppm * 1e-6), side="right")
    out = np.zeros(theo_mz.size)
    for k in range(theo_mz.size):
        if hi[k] > lo[k]:
            out[k] = pi[lo[k]:hi[k]].max()
    return out


def spectral_angle(pred, obs, valid=None, transform="sqrt", k=2.0):
    """Normalised spectral contrast angle, as a similarity in [0, 1].
    transform='sqrt' is the Toprak/Prosit convention; k=2 spans the unit
    interval because non-negative intensities bound the angle by pi/2."""
    p, t = np.asarray(pred, float), np.asarray(obs, float)
    if valid is not None:
        p, t = p[valid], t[valid]
    if transform == "sqrt":
        p, t = np.sqrt(p), np.sqrt(t)
    np_, nt = np.linalg.norm(p), np.linalg.norm(t)
    if np_ == 0.0 or nt == 0.0:
        return 0.0
    cos = float(np.clip(p @ t / (np_ * nt), -1.0, 1.0))
    return 1.0 - (k / np.pi) * np.arccos(cos)


rng = np.random.default_rng(0)
seq = "SAMPLEPEPTIDER"
keys, theo = ion_layout(seq)

# Synthetic observation: one dominant y ion over a decaying ladder, as a
# tryptic HCD spectrum has, with 2+ fragments an order of magnitude weaker.
obs = np.array([
    (10.0 if (series == "y" and z == 1) else 1.0)
    * np.exp(-0.30 * abs(i - 0.6 * (len(seq) - 1))) / z**3
    for (i, series, z) in keys
])
obs *= rng.lognormal(0.0, 0.25, obs.size)
obs /= obs.max()


def cosine(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float)
    return float(p @ t / (np.linalg.norm(p) * np.linalg.norm(t)))


# How much of a raw-intensity match is decided by the largest few ions:
# zero everything but the top k of a perfect prediction and re-score.
for k in (1, 3, 10):
    keep = np.zeros_like(obs)
    top = np.argsort(obs)[::-1][:k]
    keep[top] = obs[top]
    print(f"top {k:2d} ions only ({obs.size} total): "
          f"cosine raw {cosine(keep, obs):.3f}   "
          f"cosine sqrt {cosine(np.sqrt(keep), np.sqrt(obs)):.3f}   "
          f"SA similarity {spectral_angle(keep, obs):.3f}")

# Saturation: degrade a perfect prediction and watch each metric move.
print()
for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
    noisy = (1 - frac) * obs + frac * rng.uniform(0, obs.mean() * 2, obs.size)
    print(f"noise fraction {frac:4.2f}   cosine raw {cosine(noisy, obs):.3f}   "
          f"SA similarity {spectral_angle(noisy, obs):.3f}")
```

The first block quantifies the dominance: of the 78 ions in this layout, three reproduce four fifths of the raw cosine and ten reproduce it to within 2%, so a prediction can be wrong about the entire low- and mid-intensity ladder and still score well on raw intensities. The square-root transform and the arccos both pull that number down. The second block shows the saturation: raw cosine remains above 0.93 at a degradation where spectral-angle similarity has fallen to 0.65, which is why models ranked by cosine appear closer together than they are, and why intensity-prediction losses are computed on transformed intensities.

## A sequence-to-intensity model

The architecture reduces to a sequence encoder, a conditioning path for the scalars, and a head that emits one intensity per layout position. The following is complete and trains, at a scale small enough to run on a laptop; production models differ in width, depth and data, not in form.

```python
import jax
import jax.numpy as jnp
import numpy as np

AAS = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i + 1 for i, a in enumerate(AAS)}       # 0 is the padding token
L_MAX, D, N_HEAD, N_LAYER, N_CHARGE = 20, 64, 4, 2, 4
N_ION = 2 * 2                                     # b/y at fragment charge 1,2
OUT = (L_MAX - 1) * N_ION


def init(key):
    k = iter(jax.random.split(key, 8 * N_LAYER + 8))
    g = lambda *s: jax.random.normal(next(k), s) * (s[-1] ** -0.5)
    layers = [{"wq": g(D, D), "wk": g(D, D), "wv": g(D, D), "wo": g(D, D),
               "w1": g(D, 4 * D), "b1": jnp.zeros(4 * D),
               "w2": g(4 * D, D), "b2": jnp.zeros(D)} for _ in range(N_LAYER)]
    return {"emb": g(len(AAS) + 1, D), "pos": g(L_MAX, D),
            "charge": g(N_CHARGE + 1, D), "nce": g(1, D),
            "layers": layers, "head_w": g(D, N_ION), "head_b": jnp.zeros(N_ION)}


def norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)


def block(p, x, mask):
    h = norm(x)
    q = (h @ p["wq"]).reshape(*h.shape[:-1], N_HEAD, D // N_HEAD)
    kk = (h @ p["wk"]).reshape(*h.shape[:-1], N_HEAD, D // N_HEAD)
    v = (h @ p["wv"]).reshape(*h.shape[:-1], N_HEAD, D // N_HEAD)
    att = jnp.einsum("...qhd,...khd->...hqk", q, kk) / jnp.sqrt(D // N_HEAD)
    att = jnp.where(mask[..., None, None, :], att, -1e9)
    a = jax.nn.softmax(att, -1)
    o = jnp.einsum("...hqk,...khd->...qhd", a, v).reshape(h.shape)
    x = x + o @ p["wo"]
    h = norm(x)
    return x + jax.nn.gelu(h @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def forward(params, tokens, charge, nce):
    """Conditioning enters as a bias added to every residue token, which is how
    Prosit-style models inject charge and collision energy."""
    mask = tokens > 0
    x = params["emb"][tokens] + params["pos"][: tokens.shape[-1]]
    x = x + params["charge"][charge][..., None, :] + nce[..., None, None] * params["nce"]
    for layer in params["layers"]:
        x = block(layer, x, mask)
    x = norm(x)
    # One cleavage site between consecutive residues: pool the flanking pair.
    sites = 0.5 * (x[..., :-1, :] + x[..., 1:, :])
    out = jax.nn.sigmoid(sites @ params["head_w"] + params["head_b"])
    return out.reshape(*tokens.shape[:-1], OUT)


def masked_sa_loss(params, tokens, charge, nce, target, valid):
    pred = forward(params, tokens, charge, nce) * valid
    p, t = jnp.sqrt(pred + 1e-12), jnp.sqrt(target + 1e-12)
    p, t = p * valid, t * valid
    cos = (p * t).sum(-1) / (jnp.linalg.norm(p, axis=-1) * jnp.linalg.norm(t, axis=-1) + 1e-9)
    return jnp.mean(2.0 / jnp.pi * jnp.arccos(jnp.clip(cos, -1.0, 1.0)))


def synth(rng, n):
    """Intensities from a crude position- and residue-dependent rule, so the
    model has something learnable rather than noise."""
    lens = rng.integers(7, L_MAX + 1, n)
    toks = np.zeros((n, L_MAX), dtype=np.int32)
    tgt, val = np.zeros((n, OUT)), np.zeros((n, OUT))
    ch = rng.integers(2, 4, n)
    nce = rng.uniform(0.2, 0.4, n)
    basic = np.array([a in "KRH" for a in AAS], float)
    for i, L in enumerate(lens):
        s = rng.integers(0, len(AAS), L)
        toks[i, :L] = s + 1
        lad = np.zeros((L_MAX - 1, N_ION))
        for j in range(L - 1):
            drive = 1.0 + 1.5 * basic[s[j + 1]] + 0.8 * nce[i]
            lad[j, 0] = np.exp(-0.3 * abs(j - 0.35 * L)) * drive       # b1+
            lad[j, 2] = 3.0 * np.exp(-0.25 * abs(j - 0.65 * L)) * drive  # y1+
            if ch[i] > 2:
                lad[j, 1], lad[j, 3] = 0.25 * lad[j, 0], 0.25 * lad[j, 2]
        v = np.zeros((L_MAX - 1, N_ION))
        v[: L - 1] = 1.0
        lad = lad / max(lad.max(), 1e-9)
        tgt[i], val[i] = lad.ravel(), v.ravel()
    return (jnp.asarray(toks), jnp.asarray(ch), jnp.asarray(nce),
            jnp.asarray(tgt), jnp.asarray(val))


rng = np.random.default_rng(0)
params = init(jax.random.PRNGKey(0))
train = synth(rng, 2048)
test = synth(rng, 256)
grad = jax.jit(jax.value_and_grad(masked_sa_loss))

for step in range(400):
    sel = rng.integers(0, 2048, 128)
    batch = tuple(a[sel] for a in train)
    loss, g = grad(params, *batch)
    params = jax.tree.map(lambda p, d: p - 3e-3 * d, params, g)
    if step % 100 == 0:
        held = masked_sa_loss(params, *test)
        print(f"step {step:4d}  train SA {loss:.4f}  held-out SA {held:.4f}")
```

The loss is the angle itself, averaged over spectra. Reporting the median rather than the mean, as every benchmark does, matters because the distribution is heavily left-skewed: a model with median spectral angle 0.10 still has a tail of spectra it predicts badly, and those are disproportionately the long, highly charged and modified peptides.

## Retention time: predicting an index, not a time

Observed retention time is a property of the chromatographic system, not of the peptide. The same peptide elutes at a different time on a different gradient length, column chemistry, flow rate or instrument, so a model trained to predict seconds would have to encode the method, and a library built against one method would be useless against another.

The **indexed retention time** (iRT) scale removes the method by anchoring on reference peptides. With two anchors b and l,

```
iRT_x = 100 * (RT_x - RT_b) / (RT_l - RT_b)
```

so the scale is defined up to the choice of anchors; the iRT-C18 scale fixes GAGSSEPVTGLDAK at 0 and LFLQFGAQGSPFLK at 100, with nine further synthetic peptides placed on that scale by regression (Escher et al., *Proteomics* 2012, 12, 1111-1121). Transfer to a given gradient is one linear fit, RT = m·iRT + n, from a calibration run; on a 90-min gradient the reported fit was RT = 0.38·iRT + 23.07 with R = 0.998, and iRT-based scheduling of 148 peptides gave a mean deviation of 0.8 min against 2.4 min for in-silico hydrophobicity prediction, allowing a 5.1-min acquisition window against 21.9 min. The empirical iRT of a peptide had a CV of 0.6% across runs where raw retention time had 2.5%.

A predicted library needs no reference peptides at all, because endogenous confidently identified precursors serve as the calibrants. The fit is then made against a scatter that is linear in the middle and curved at both extremes, where early- and late-eluting peptides deviate systematically; pretrained models show exactly this nonlinearity at the ends of the gradient (Wen et al., 2026, bioRxiv 10.64898/2026.03.27.714846). Forcing a straight line through it biases the retention-time deviation feature for the peptides most in need of it. A monotone fit preserves the ordering the model got right, absorbs the curvature, and cannot invert two peptides the model ranked correctly.

```python
import numpy as np


def pava(y, w):
    """Pool-adjacent-violators: the weighted L2 isotonic regression of y."""
    vals, wts, counts = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); counts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), counts.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), counts.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2); counts.append(c1 + c2)
    return np.repeat(np.array(vals), counts)


def calibrate_irt(irt, rt, weight=None):
    """Monotone iRT -> RT calibration from confidently identified precursors.
    Returns a callable that interpolates the isotonic fit and extrapolates
    linearly from the end segments."""
    o = np.argsort(irt)
    x, y = np.asarray(irt, float)[o], np.asarray(rt, float)[o]
    w = np.ones_like(x) if weight is None else np.asarray(weight, float)[o]
    yhat = pava(y, w)
    lo_slope = (yhat[min(9, len(x) - 1)] - yhat[0]) / max(x[min(9, len(x) - 1)] - x[0], 1e-9)
    hi_slope = (yhat[-1] - yhat[max(-10, -len(x))]) / max(x[-1] - x[max(-10, -len(x))], 1e-9)

    def f(q):
        q = np.atleast_1d(np.asarray(q, float))
        out = np.interp(q, x, yhat)
        out = np.where(q < x[0], yhat[0] + lo_slope * (q - x[0]), out)
        return np.where(q > x[-1], yhat[-1] + hi_slope * (q - x[-1]), out)
    return f


rng = np.random.default_rng(1)
irt = np.sort(rng.uniform(-20, 140, 4000))
# Real gradients compress at both ends; a logistic warp reproduces that.
rt_true = 5.0 + 55.0 / (1.0 + np.exp(-(irt - 60.0) / 42.0))
rt_obs = rt_true + rng.normal(0, 0.25, irt.size)

train = rng.random(irt.size) < 0.5
f = calibrate_irt(irt[train], rt_obs[train])
lin = np.polyfit(irt[train], rt_obs[train], 1)

for name, pred in (("linear  ", np.polyval(lin, irt[~train])),
                   ("monotone", f(irt[~train]))):
    err = np.abs(pred - rt_true[~train])
    edge = (irt[~train] < 0) | (irt[~train] > 120)
    print(f"{name}  median |dRT| {np.median(err):5.2f} min   "
          f"95th pct {np.quantile(err, 0.95):5.2f}   edge median {np.median(err[edge]):5.2f}")
```

## Collision cross section

CCS is a conformational property, not a mass property, so it is predicted from sequence and charge rather than derived. A bidirectional LSTM with two layers of 500 units per direction, pooled to a 256-dimensional peptide vector and passed to a small MLP, trained on 559,979 unique modified-sequence-plus-charge CCS values from five organisms, reached a median absolute deviation of 1.4% on 155,004 held-out synthetic ProteomeTools peptides, with Pearson correlation 0.992 and 90% of predictions within ±4.0% (Meier et al., *Nat. Commun.* 2021, 12, 1185; PXD019086). Error rose with charge — 1.2% at 2+, 1.8% at 3+, 2.0% at 4+ — and with absolute CCS, from 1.2% below 400 Å² to 2.2% above 800 Å².

The relevant comparison is not to zero but to measurement reproducibility, which was 0.4% CV between replicates in the same study. Prediction is therefore three to four times worse than measurement, which bounds what the dimension can do as a filter. At ±1.5% CCS with ±1.5 ppm precursor tolerance, roughly two thirds of 2+ and three quarters of 3+ species were unique, against about 10% of 2+ species being unique on mass alone — a two- to three-fold reduction in candidate precursors. Substituting predicted for experimental CCS in a DIA library cost little: 7,685 against 7,766 protein groups, with median mobility deviations of 0.93% and 0.74%.

Mobility also drifts between instruments and acquisition settings in a way retention time does not get credit for being worse at. Fine-tuning an ion-mobility model on the target experiment reduced median absolute prediction error to 0.007-0.010 in 1/K<sub>0</sub> units, still well above the 0.002 median deviation between replicate runs, and the cross-study dispersion was large enough that pooling training data across timsTOF instruments was judged counterproductive (Wen et al., 2026, bioRxiv 10.64898/2026.03.27.714846).

## Library-free DIA

**DIA-NN** (Demichev et al., *Nat. Methods* 2020) made the predicted library the default rather than the fallback. It generates a library from a protein sequence database, aligns retention times on endogenous peptides rather than spikes, and sets mass tolerances automatically. Scoring proceeds in two stages: a linear classifier iteratively selects the best candidate elution peak per precursor, then an ensemble of twelve fully connected networks — five tanh hidden layers, the i-th of width 5(6−i), softmax output — is trained to separate target precursors from decoys on 73 standardised peak scores, with the averaged output used as the discriminant. Training runs for one epoch by default to limit overfitting, and uses all precursors rather than only confident identifications, because restricting to confident ones performed worse. Decoys are made by mutating terminal residues under a fixed substitution mapping. Quantification corrects interference by choosing, among the top six library fragments, the one whose elution profile correlates best with the others, and clipping each remaining fragment's profile against that reference.

Experiment-specific refinement of the prediction models closes part of the remaining gap. Fine-tuning fragment intensity, retention time and ion mobility on detections from one timsTOF DIA run raised precursors accepted at 1% FDR on a held-out run of a different species from 65,118 to 73,389 (+12.70%), with the three attributes contributing +7.75%, +8.02% and +2.92% separately, and 5.39% above DIA-NN's own built-in models; on a 30-run human plasma dataset the refined library detected 13.1% more precursors than an experimental library built from 63 DDA runs and 5.8% more than DIA-NN's (Wen et al., 2026, bioRxiv 10.64898/2026.03.27.714846). Both in-silico libraries beat the DDA library, which is the result that retired experimental library building as the default for plasma.

An alternative is to correct predictions empirically rather than retrain. Six narrow-window gas-phase-fractionated DIA injections of a pooled sample are searched against the predicted library; for each peptide that passes 1% FDR per injection and globally, the measured fragment intensities and peak apex replace the predicted ones, producing a chromatogram library acquired under the same gradient, instrument settings and matrix as the samples. On yeast this gave 37% more detected peptides than the predicted library and 31% more than a combined two-dimensional DDA library, with roughly 11%, 13% and 10% of the gain attributed to narrowed peptide selection, corrected retention times and corrected fragmentation respectively (Searle et al., *Nat. Commun.* 2020, 11, 1548). Note that the first of those three components is data-driven filtering of the hypothesis space rather than better prediction.

## Why FDR is harder in DIA than in DDA

In DDA the null hypothesis is that a spectrum was generated by a peptide other than the one matched, and a decoy peptide of the same length and composition is a reasonable draw from that null (Ch. 75). In DIA the quantity being scored is not a spectrum match but the co-elution of a set of extracted chromatograms, in a window containing hundreds of other precursors. The false signal a decoy must model is therefore not merely a wrong sequence but chromatographic and fragment interference: a decoy precursor's fragment traces, extracted from a multiplexed window, can co-elute by coincidence because some real co-eluting peptide happens to produce ions at those m/z values. A shuffled or terminally mutated sequence inherits the target's composition but not its exposure to interference, and the magnitude of that exposure depends on the window width, the sample complexity and the library size — none of which the decoy sees.

The consequence is measurable by entrapment, in which the search database or library is augmented with sequences that cannot be in the sample and accepted entrapment hits bound the false discovery proportion. With N<sub>T</sub> original-target and N<sub>E</sub> entrapment discoveries at an entrapment-to-target ratio r,

```
FDP_lower = N_E / (N_T + N_E)
FDP_upper = N_E * (1 + 1/r) / (N_T + N_E)
```

The lower bound can only demonstrate that control has failed; the upper bound, and a tighter paired variant available when r = 1 and each target is paired with one entrapment peptide, can demonstrate that it holds (Wen et al., *Nat. Methods* 2025, 22, 1454-1463). Applying this across DIA-NN, Spectronaut and EncyclopeDIA, no tool controlled FDR consistently across datasets, and control was worse at protein level than at precursor or peptide level: protein-level 1% control was judged consistently invalid for EncyclopeDIA and Spectronaut and mostly invalid for DIA-NN in library-free mode, with protein-level FDP of 2.1-2.6% on one human dataset. On single-cell data the failure was severe — DIA-NN's precursor-level lower bound exceeded 2.3% and Spectronaut's 3.8% at nominal 1% — corresponding to discovery inflation of 48.3% at precursor and 44.2% at protein level. The estimated FDP also rose with r, reaching a lower bound of nearly 7% at r = 8 for DIA-NN, which is why an earlier study that raised r only to about 1 and concluded that DIA-NN controlled FDR was reaching a conclusion its estimator could not support.

```python
import numpy as np


def entrapment_bounds(scores_target, scores_entrap, r, q_grid=np.linspace(1e-4, 0.05, 200)):
    """Upper and lower FDP bounds as a function of the score cutoff, expressed
    against the number of accepted original targets."""
    st = np.sort(np.asarray(scores_target))[::-1]
    se = np.sort(np.asarray(scores_entrap))[::-1]
    cuts = np.unique(np.concatenate([st, se]))[::-1]
    nt = np.searchsorted(-st, -cuts, side="right")
    ne = np.searchsorted(-se, -cuts, side="right")
    denom = np.maximum(nt + ne, 1)
    return cuts, nt, ne, ne / denom, ne * (1.0 + 1.0 / r) / denom


rng = np.random.default_rng(3)
# 20000 real precursors score high; interference gives a null both target and
# entrapment peptides draw from, but only the entrapment draws are all null.
n_null = 40000
true_scores = rng.normal(3.2, 0.8, 20000)
null_t = rng.normal(0.0, 1.0, n_null)
null_e = rng.normal(0.0, 1.0, n_null * 1)          # r = 1
cuts, nt, ne, lo, hi = entrapment_bounds(
    np.concatenate([true_scores, null_t]), null_e, r=1.0)

for target_fdp in (0.01, 0.02):
    k = int(np.argmin(np.abs(hi - target_fdp)))
    print(f"upper-bound FDP {hi[k]:.3f} (lower {lo[k]:.3f}) at "
          f"{nt[k]} target and {ne[k]} entrapment acceptances")
```

Two further sources of inflation are specific to how DIA results are assembled. **Match-between-runs**-style propagation, in which a precursor accepted in one run licenses quantification of the same precursor in runs where it did not pass, transfers evidence across runs without transferring the error model, and the q-value attached to the propagated observation is the one earned in the run where it passed. What that does to the quantitative matrix, and to the missing-value structure it is meant to repair, is Ch. 78's. DIA-NN's cross-run handling scores each precursor by its minimum q-value across runs, which by construction takes the most favourable of many draws. **Library size** acts the same way: a library-free search over a non-specific or immunopeptide-scale hypothesis space multiplies the candidate set per window while the decoy count scales with it only in the counting, not in the interference the decoys experience.

Not every refinement makes this worse. Fine-tuned libraries evaluated with the same entrapment estimators gave upper-bound FDP of 0.95-0.97% at a nominal 1% precursor threshold, against 0.83% for pretrained-model libraries and 0.97% for DIA-NN's own, so improving prediction accuracy did not itself inflate precursor-level FDR (Wen et al., 2026, bioRxiv 10.64898/2026.03.27.714846). The protein-level problem is separate, and is the aggregation problem of Ch. 75 compounded by a precursor-level null that is already approximate.

## diaPASEF: placing windows on the mobility-m/z line

On a TIMS-TOF instrument, peptides of a given charge lie on a narrow band in the (1/K<sub>0</sub>, m/z) plane, and the bands for 1+, 2+ and 3+ are nearly disjoint (Ch. 74). A conventional DIA scheme tiles m/z uniformly and accepts everything in the mobility range, so each window admits ions from the whole band structure, including the singly charged chemical noise. diaPASEF synchronises the quadrupole with the mobility ramp, so a window is a rectangle in the plane rather than a strip, and a staircase of rectangles along the 2+/3+ band isolates precursors while excluding most of the plane. Synchro-PASEF takes the limit of this idea by moving the quadrupole continuously during the ramp — 0.9 Th per 110 µs TOF trigger, about 8,000 Th/s — so the window slices diagonally through each precursor's cloud; 97.4% of precursors in the scan area were sliced at least once, and because the slicing position is a deterministic function of precursor mass, the expected split of a candidate's fragments between adjacent scans becomes a verification feature (Skowronek et al., *Mol. Cell. Proteomics* 2023, 22, 100489).

Window placement is an optimisation over a reference library. py_diAID parameterises the staircase by the corners of a trapezoid in the plane and maximises theoretical precursor coverage with `gp_minimize` from scikit-optimize, running about 200 iterations, with the number of scans, the m/z and mobility ranges and the cycle time fixed as user parameters and two mobility windows per scan found optimal (Skowronek et al., *Mol. Cell. Proteomics* 2022, 21, 100279). The gain is largest where the default scheme was worst: a "high speed" method covered 88% of doubly and 71% of triply charged library precursors against 99% and 94% for the optimised design, and 34% of phosphopeptide precursors against 93% and 92% for a phospho-optimised design — phosphopeptides sit off the unmodified band because the phosphate shifts mass without a corresponding conformational change. The downstream effect was 10,510 against 8,199 phosphosites and 19,258 against 13,485 phosphopeptides on a 21-min gradient, while global proteome identifications were essentially unchanged.

```python
import numpy as np


def place_windows(mz, im, n_window, n_im_per_scan=2, margin=0.02, mz_pad=0.5):
    """Equal-occupancy staircase: split the precursor cloud into n_window m/z
    bins of equal count, then set each window's mobility bounds from the local
    mobility distribution. This is the structure py_diAID optimises."""
    edges = np.quantile(mz, np.linspace(0, 1, n_window + 1))
    edges[0] -= mz_pad; edges[-1] += mz_pad
    windows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (mz >= a) & (mz < b)
        if sel.sum() < 2:
            continue
        qs = np.quantile(im[sel], np.linspace(0, 1, n_im_per_scan + 1))
        for lo, hi in zip(qs[:-1], qs[1:]):
            windows.append((a, b, lo - margin, hi + margin))
    return windows


def coverage(mz, im, windows):
    hit = np.zeros(mz.size, bool)
    for a, b, lo, hi in windows:
        hit |= (mz >= a) & (mz < b) & (im >= lo) & (im <= hi)
    return hit.mean()


def occupancy(mz, im, windows):
    """Ions admitted per window: the per-window interference load."""
    return np.array([((mz >= a) & (mz < b) & (im >= lo) & (im <= hi)).sum()
                     for a, b, lo, hi in windows])


rng = np.random.default_rng(5)
# Two charge bands on near-parallel lines, plus singly charged contaminants.
# Precursor m/z is peaked, not uniform, which is what unbalances a uniform tiling.
def band(n, slope, intercept, scatter, centre, spread):
    m = np.clip(rng.normal(centre, spread, n), 400, 1000)
    return m, intercept + slope * m + rng.normal(0, scatter, n)

mz2, im2 = band(30000, 6.5e-4, 0.52, 0.025, 600, 130)       # 2+
mz3, im3 = band(14000, 5.0e-4, 0.42, 0.028, 660, 150)       # 3+
mz1, im1 = band(6000, 9.0e-4, 0.78, 0.030, 550, 160)        # 1+ contaminants
mz = np.concatenate([mz2, mz3]); im = np.concatenate([im2, im3])
charge = np.concatenate([np.full(mz2.size, 2), np.full(mz3.size, 3)])
all_mz = np.concatenate([mz, mz1]); all_im = np.concatenate([im, im1])

N = 32
stair = place_windows(mz, im, n_window=N // 2, n_im_per_scan=2)
uniform = [(a, b, all_im.min(), all_im.max())
           for a, b in zip(np.linspace(400, 1000, N + 1)[:-1],
                           np.linspace(400, 1000, N + 1)[1:])]

for name, w in (("uniform m/z tiling", uniform), ("mobility staircase", stair)):
    load = occupancy(all_mz, all_im, w)          # includes the 1+ contaminants
    nonempty = load[load > 0]
    noise = sum(((mz1 >= a) & (mz1 < b) & (im1 >= lo) & (im1 <= hi)).sum()
                for a, b, lo, hi in w)
    print(f"{name:20s} windows {len(w):3d}  coverage(2+/3+) {coverage(mz, im, w):5.1%}  "
          f"median load {np.median(nonempty):6.0f}  max/median {load.max()/np.median(nonempty):4.1f}  "
          f"1+ admitted {noise:6d}")
for z in (2, 3):
    print(f"  staircase coverage, charge {z}: "
          f"{coverage(mz[charge == z], im[charge == z], stair):.1%}")
```

Equalising occupancy is the objective because the per-window interference load, not the mean, determines where identification fails: a scheme with a good average and one window holding ten times the median leaves the peptides in that window unidentifiable.

## Where predicted libraries fail

**Non-tryptic peptides.** Intensity models trained on tryptic data assume a basic C-terminal residue that retains a proton. Without it the mobile-proton balance changes and the b/y intensity ratio with it. The HCD Prosit 2020 model reached spectral-angle *similarity* ≥ 0.9 on only 2.4% of non-tryptic timsTOF spectra; a model fine-tuned on 277,779 timsTOF spectra from 213,048 peptides, of which 93,227 were non-tryptic, reached 26.3% — an improvement of an order of magnitude that still leaves three quarters of spectra below that bar, and the fine-tuned model's median similarity at convergence was 0.86. Those are the $1 - \mathrm{SA}$ form; the angles quoted elsewhere in this chapter run the other way, so a figure of 0.10 and a figure of 0.90 can both be good (Adams et al., *Nat. Commun.* 2024, 15, 3956). Immunopeptides are the extreme case and are treated in Ch. 79.

**Modifications outside the training set.** A model that cannot represent a modification cannot predict it, and a model that represents it by mass alone predicts the unmodified fragmentation pattern displaced. Compositional embeddings and analogue substitution (above) both help, but the residual is largest exactly where localisation depends on it: distinguishing positional isomers requires accurate prediction of the few site-determining ions, not of the overall pattern (Ch. 79). Combinatorial modification — two phosphates, or a label plus a remnant on the same residue — is worse still, because the training distribution contains almost no examples.

**Collision energy and instrument.** NCE is the single most consequential acquisition parameter for intensity prediction, and a model only responds to it if the training distribution varied it. Sweeping the NCE input at inference, the Prosit family minimised spectral angle at the true value while two other models minimised at values 5 units away; and under a blind shift from NCE 25 to 30, models trained on effectively single-NCE data changed their predictions by essentially nothing (Yang et al., arXiv:2605.01945). The practical remedy is calibration rather than trust: predict each of a few hundred confident PSMs across a grid of energies, take the energy maximising agreement, and fit the offset between reported and optimal energy as a function of precursor mass with a robust regressor (Adams et al., *Nat. Commun.* 2024, 15, 3956). Instrument transfer is the same problem one level up; parameter-efficient adaptation of a shared pretrained model raised mean spectral-angle similarity from 0.670 to 0.884 on Q Exactive, 0.774 to 0.838 on Astral and 0.493 to 0.747 on timsTOF with 8.8% of parameters trainable (Yuliantoro et al., 2026, bioRxiv 10.64898/2026.12.18.774881).

**Peptide-level leakage.** ProteomeTools and MassIVE-KB between them cover a large fraction of the human tryptic peptide space, so a random split over PSMs places peptides sharing a backbone and differing only in modification on both sides. Under a strict backbone-disjoint split, Prosit's median spectral angle on PROSPECT was 0.1376 at a 500k training budget, against 0.1688 at 100k and 0.1958 at 50k; splitting instead so that no 6-mer is shared raised it to 0.2138, where a count-matched low-data control gave 0.2616 — so part but not all of the 6-mer-split penalty is a data-volume effect (Yang et al., arXiv:2605.01945). Backbone-disjoint splitting removes exact overlap and leaves higher-order homology, which is the general situation described in Ch. 14.

**Circular validation.** The identifications a predicted library produces are selected by agreement with the prediction. Using those identifications to evaluate the prediction measures self-consistency. The same circularity appears in the empirical-correction workflow, where the peptides retained in the chromatogram library are those the predicted library detected, and in any benchmark that counts precursors accepted at 1% FDR without an independent check on whether 1% is what was delivered. The non-circular evidence is of three kinds: entrapment with the ratio pushed well above 1, agreement with synthetic peptides of known sequence measured independently, and held-out splits constructed so that no peptide backbone crosses the boundary. A chapter's worth of identification counts establishes which library finds more things; only those three establish whether the things are real.
