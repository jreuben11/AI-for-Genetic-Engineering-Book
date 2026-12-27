# Chapter 77 - De Novo Peptide Sequencing

- [Reading prefix masses off a spectrum](#reading-prefix-masses-off-a-spectrum)
- [Autoregressive transformers](#autoregressive-transformers)
- [Mass-constrained beam search](#mass-constrained-beam-search)
- [Graph and lattice formulations](#graph-and-lattice-formulations)
- [Non-autoregressive decoding and global mass control](#non-autoregressive-decoding-and-global-mass-control)
- [Diffusion with mass conditioning](#diffusion-with-mass-conditioning)
- [Retrieval and semi-supervised training](#retrieval-and-semi-supervised-training)
- [Scale](#scale)
- [Evaluation, and why cross-paper numbers are not comparable](#evaluation-and-why-cross-paper-numbers-are-not-comparable)
- [Where the methods fail, and why the failures are shared](#where-the-methods-fail-and-why-the-failures-are-shared)
- [Practical selection](#practical-selection)

A tandem mass spectrum fixes one number exactly and everything else approximately. The precursor measurement gives the peptide's neutral mass to a few parts per million; the fragment peaks give partial, noisy, often incomplete evidence about where the backbone broke. De novo sequencing is therefore not free-form sequence generation but *constrained* generation: the residue masses of the output must sum to the measured precursor mass, within instrument tolerance, and every architecture in the field is a different answer to the question of where that constraint is imposed — in the input features, in the loss, in the decoder's state space, or as a filter applied after the fact.

Write the constraint explicitly. For a precursor of observed mass-to-charge `m_pre` and charge `z`, the residue-sum mass is

```text
M(c) = z * (m_pre - m_H+) - m_H2O
```

with `m_H+` the proton mass (1.007276 Da) and `m_H2O` = 18.010565 Da, since a peptide is the condensation product of its residues plus one water. A candidate peptide `y` is *mass-feasible* when `|sum_t mu(y_t) - M(c)| <= delta`, where `mu` is the residue mass table and `delta` is typically 10–50 ppm plus one or two isotope spacings of 1.00335 Da to absorb monoisotopic-peak misassignment. Fragmentation evidence enters through prefix masses: cleavage of the amide bond after residue *j* yields a b ion at prefix mass `p_j` and a complementary y ion at `M - p_j`, so that for singly charged ions `b+ + y+ = M + 2 m_H+`. Ion nomenclature and the physics of HCD, CID and ETD fragmentation are covered elsewhere (Ch. 74); what matters here is that each observed peak, read as a b or y ion at charge 1 or 2, implies one of four candidate prefix masses, and that a peptide is a monotone path through those masses.

## Reading prefix masses off a spectrum

The first step of any de novo method, learned or not, is to convert peaks into prefix-mass evidence. The quantity that predicts success better than peptide length, noise level or instrument class is the *missing fragmentation ratio* (MFR): the fraction of cleavage sites with no supporting b or y ion. NovoBench defines it as missing fragmentation sites divided by candidate sites along the peptide (Zhou et al., NeurIPS 2024, arXiv:2406.11906), and every benchmarked model degrades sharply as it rises.

```python
import numpy as np
from pyteomics import mass

PROTON = mass.nist_mass['H+'][0][0]
WATER = 2 * mass.nist_mass['H'][0][0] + mass.nist_mass['O'][0][0]
AA = {a: m for a, m in mass.std_aa_mass.items() if m > 0 and a.isalpha()}


def residue_masses(peptide):
    return np.array([AA[a] for a in peptide])


def theoretical_prefixes(peptide):
    """Cumulative residue masses at each internal cleavage site."""
    return np.cumsum(residue_masses(peptide))[:-1]


def synth_spectrum(peptide, drop_sites=(), rng=None, n_noise=40):
    """b/y ions for a peptide, with some cleavage sites deliberately unobserved."""
    rng = rng or np.random.default_rng(0)
    M = residue_masses(peptide).sum()
    peaks = []
    for j, p in enumerate(theoretical_prefixes(peptide)):
        if j in drop_sites:
            continue
        peaks.append((p + PROTON, rng.uniform(0.2, 1.0)))            # b+
        peaks.append((M - p + WATER + PROTON, rng.uniform(0.3, 1.0)))  # y+
    lo, hi = 150.0, M + WATER
    peaks += [(rng.uniform(lo, hi), rng.uniform(0.01, 0.15)) for _ in range(n_noise)]
    peaks.sort()
    mz = np.array([p[0] for p in peaks])
    inten = np.array([p[1] for p in peaks])
    return mz, inten / inten.max(), M


def candidate_prefixes(mz, precursor_mass, max_charge=2):
    """Every prefix mass implied by reading each peak as a b or y ion."""
    out = []
    for z in range(1, max_charge + 1):
        out.append(z * mz - z * PROTON)                                   # b of charge z
        out.append(precursor_mass + WATER - (z * mz - z * PROTON))        # y of charge z
    return np.concatenate(out)


def missing_fragmentation_ratio(peptide, mz, precursor_mass, tol_ppm=20.0):
    implied = candidate_prefixes(mz, precursor_mass)
    sites = theoretical_prefixes(peptide)
    covered = 0
    for p in sites:
        tol = max(p * tol_ppm * 1e-6, 1e-3)
        covered += np.any(np.abs(implied - p) <= tol)
    return 1.0 - covered / len(sites)


pep = 'SLAVEKPEPTIDER'
mz, inten, M = synth_spectrum(pep, drop_sites=(0, 5))
print(f'{len(mz)} peaks, precursor residue mass {M:.4f}')
print(f'MFR = {missing_fragmentation_ratio(pep, mz, M):.3f}')
```

A site with no b and no y ion is a *gap*: the spectrum constrains only the total mass of the residues inside it, not their identity or order. Gaps are where models are forced to guess, and the guesses are correlated across models because they come from the same missing evidence rather than from any one architecture.

## Autoregressive transformers

Casanovo set the template: treat the peak set as a source sequence and the peptide as a target sequence, and train a transformer encoder–decoder with cross-entropy (Yilmaz et al., *PMLR* 162, 2022). Each peak `(m, I)` is embedded by multi-scale sinusoidal encoding of `m/z` — the same positional trick as in language models, but applied to a physical quantity, so that nearby masses receive nearby representations — summed with a linear projection of intensity. The encoder is non-causal, because peaks have no order; the decoder is causal over residues, cross-attending to the encoded peaks, with precursor mass and charge supplied as an extra token or concatenated encoder state. Casanovo's released model has nine encoder and nine decoder layers, embedding width 512, eight heads, roughly 47M parameters. The second version retrained on 30 million high-confidence PSMs from the MassIVE-KB spectral library and added beam search; average precision on the revised nine-species benchmark rose from 0.83 to 0.95 with that training data, and the fraction of predictions whose theoretical precursor *m/z* fell within 30 ppm of the observed value rose from 70% to 97% (Yilmaz et al., *Nat. Commun.* 15:6427, 2024).

That last figure names the structural problem. A left-to-right decoder with a per-step softmax has no mechanism to enforce the total mass: each token is sampled conditional on its predecessors, and revising an early token shifts the distribution over every later one, so the sequence would have to be regenerated. Beam search widens the candidate list but does not change the normalisation — the model's probability mass is spread over sequences of *any* mass. The standard remedies are all post hoc:

- **Score penalty.** Casanovo adds a fixed penalty to predictions that miss the precursor mass, effectively ranking infeasible answers below feasible ones.
- **Knapsack beam search.** DeepNovo filtered beam extensions by a knapsack over residue masses; InstaNovo keeps only extensions from which the remaining mass is still reachable by some multiset of residues, which guarantees a mass-matching output at a cost of 0.05–0.2% recall against unconstrained beam search with five predictions per spectrum (Eloff et al., 2023, bioRxiv 2023.08.30.555055). InstaNovo itself is a 95M-parameter autoregressive transformer trained on the ProteomeTools synthetic-peptide collection: 28M spectra over 742k peptides in the all-confidence split, 2.6M in the high-confidence split.
- **Complementary-spectrum augmentation.** π-HelixNovo feeds the decoder a second, derived spectrum in which each peak at `m/z` is reflected to `(M_pre - m)/z`, exploiting `b+ + y+ = M + 2 m_H+` so that a missing y ion is partially reconstructed from its surviving b partner (Yang et al., *Brief. Bioinform.* 2024, doi:10.1093/bib/bbae021). This is the mass relation used as an input feature rather than as a decoding constraint.

The knapsack bound is cheap and worth implementing directly. Reachability of a residual mass by `k` or fewer residues is a coin-change feasibility test; a tolerance window makes it a test over a band of mass bins.

```python
import numpy as np

RESIDUES = sorted(AA)
RES_MASS = np.array([AA[a] for a in RESIDUES])
MIN_RES, MAX_RES = RES_MASS.min(), RES_MASS.max()


def reachable_table(max_mass=2500.0, bin_width=0.01, max_len=40, tol=0.02):
    """reach[k, b] = some multiset of <= k residues has mass in bin b (+/- tol)."""
    nbins = int(max_mass / bin_width) + 1
    offsets = np.rint(RES_MASS / bin_width).astype(np.int64)
    reach = np.zeros((max_len + 1, nbins), dtype=bool)
    reach[0, 0] = True
    for k in range(1, max_len + 1):
        nxt = reach[k - 1].copy()
        for o in offsets:
            nxt[o:] |= reach[k - 1][:nbins - o]
        reach[k] = nxt
    # widen each true bin by the tolerance so near-misses count
    w = int(tol / bin_width)
    if w:
        widened = reach.copy()
        for s in range(1, w + 1):
            widened[:, s:] |= reach[:, :-s]
            widened[:, :-s] |= reach[:, s:]
        reach = widened
    return reach, bin_width


def feasible(residual, budget, reach, bin_width, tol=0.02):
    """Can `residual` Da still be spent with at most `budget` residues?"""
    if residual < -tol:
        return False
    if abs(residual) <= tol:
        return True
    if residual < MIN_RES - tol or budget == 0:
        return False
    b = int(round(residual / bin_width))
    return bool(reach[min(budget, reach.shape[0] - 1), b])
```

## Mass-constrained beam search

With the feasibility test in hand, beam search becomes a search over mass-feasible prefixes. The scoring function below is deliberately a real one rather than a placeholder: it reads fragment evidence at the candidate prefix mass, in the manner of the hand-engineered potentials that classical dynamic-programming sequencers and NovoCRF use, so the snippet runs end to end without a trained checkpoint. In production the same loop is driven by a transformer's per-step logits.

```python
import jax
import jax.numpy as jnp

TOL = 0.02  # Da


def build_evidence(mz, inten, precursor_mass, bin_width=0.01, max_mass=2600.0,
                   tol_ppm=20.0):
    """Peak intensity deposited at every prefix mass each peak could imply."""
    nbins = int(max_mass / bin_width) + 1
    ev = np.zeros(nbins)
    for z in (1, 2):
        for arr in (z * mz - z * PROTON,
                    precursor_mass + WATER - (z * mz - z * PROTON)):
            for p, i in zip(arr, inten):
                if 0.0 <= p < max_mass:
                    b = int(round(p / bin_width))
                    half = max(int(p * tol_ppm * 1e-6 / bin_width), 1)
                    lo = max(0, b - half)
                    ev[lo:b + half + 1] = np.maximum(ev[lo:b + half + 1], i / z)
    return jnp.asarray(ev), bin_width


@jax.jit
def extension_scores(evidence, bin_width, prefix_masses, res_mass):
    """log-score of appending each residue to each live prefix."""
    new_mass = prefix_masses[:, None] + res_mass[None, :]
    bins = jnp.round(new_mass / bin_width).astype(jnp.int32)
    bins = jnp.clip(bins, 0, evidence.shape[0] - 1)
    return jnp.log(evidence[bins] + 1e-3)


def beam_search(mz, inten, precursor_mass, beam=20, max_len=30):
    evidence, bw = build_evidence(mz, inten, precursor_mass)
    reach, rbw = reachable_table(max_len=max_len)
    res_mass = jnp.asarray(RES_MASS)
    beams = [([], 0.0, 0.0)]          # tokens, prefix mass, score
    finished = []
    for step in range(max_len):
        masses = jnp.asarray([b[1] for b in beams])
        scores = np.asarray(extension_scores(evidence, bw, masses, res_mass))
        cand = []
        for i, (toks, pm, sc) in enumerate(beams):
            budget = max_len - step - 1
            for j, a in enumerate(RESIDUES):
                nm = pm + RES_MASS[j]
                residual = precursor_mass - nm
                if abs(residual) <= TOL:
                    finished.append((toks + [a], nm, sc + scores[i, j]))
                    continue
                if not feasible(residual, budget, reach, rbw, TOL):
                    continue
                cand.append((toks + [a], nm, sc + scores[i, j]))
        if not cand:
            break
        cand.sort(key=lambda t: -t[2])
        beams = cand[:beam]
    if not finished:
        return None, float('-inf')
    best = max(finished, key=lambda t: t[2] / len(t[0]))
    return ''.join(best[0]), best[2]


seq, score = beam_search(mz, inten, M, beam=30, max_len=len(pep))
print('decoded:', seq, f'score={score:.2f}  truth={pep}')
```

Two properties of this decoder generalise. First, every surviving beam is extensible to a mass-feasible peptide, so the output always matches the precursor; the cost is that the search explores a smaller space, and if the correct residue is pruned early it is gone. Second, length-normalising the final score is unavoidable, because an unnormalised log-probability favours short peptides.

The run above reproduces the field's characteristic error unprompted. With the first cleavage site deliberately unobserved, the decoder returns `ISAVEKPEPTIDER` for `SLAVEKPEPTIDER`: a transposition inside the unsupported N-terminal gap, compounded by the exact isobaricity of isoleucine and leucine. No scoring function can resolve it, because the two candidates predict identical b and y ions. Neither property is a defect of the implementation; both are what "constraint as a filter" buys and costs.

## Graph and lattice formulations

If the hard cases are gaps, the natural move is to make the gap structure explicit. Classical sequencers did exactly that: PEAKS and NovoHMM run dynamic programming along the prefix-mass axis, so decoding is exact and the precursor mass is satisfied by construction, with the scores either hand-tuned or fitted generatively rather than discriminatively.

GraphNovo revives the formulation with learned scores and splits sequencing into two stages: find an optimal path through a spectrum graph whose nodes are candidate prefix masses, then fill in the residues along that path, with segments lacking fragmentation treated as mass tags rather than forced into a residue-by-residue decision (Mao et al., *Nat. Mach. Intell.* 5:1250–1260, 2023). Each node is featurised from the peak's scaled *m/z* plus intensity and rank statistics and embedded to 2,048 dimensions, so mass arithmetic is learned implicitly in a latent space. RNovA keeps the two-stage design, retaining unexplained gaps as mass tags and assigning each fill-in step an action value.

NovoCRF pushes the lattice idea to its conclusion: a conditional random field whose states are prefix-mass bins of 0.001995 Da and whose paths are exactly the peptides within ±0.06 Da of the precursor mass (Qiao, Xin and Shan, 2026, arXiv:2611.05260). Because every edge spans at least one glycine (57.02 Da, 28,575 bins), the forward recursion over roughly 10^6 bins collapses into about 35 sequential block steps for a 2 kDa precursor, each updating all bins in a block in parallel, so the partition function over all mass-feasible peptides is computed *exactly*. Training is then globally normalised: the loss is `log Z(X) - Phi(pi*)`, with no alignment to marginalise. Edge potentials are built from 86 physics-derived features per active bin — matched intensity, ppm proximity and signed error for 23 ion types, isotope-envelope agreement, global position terms — scored by a three-layer MLP into an 8-dimensional evidence vector. The whole model has 1.80M parameters, 18,477 of them in the CRF potentials, trains in about 21 GPU-hours, and runs on CPU at 130 spectra/s. On twelve held-out DDA datasets it reports the highest peptide recall on eleven, by 5.5 to 46.5 points over the best of four transformer models, and the highest recall on all twelve when restricted to peptides absent from every tool's training set; on a public spike-in of peptides carrying non-natural residues it recovers 74.7% of labelled spectra against 64.4% for RNovA, because an unseen modification is searched at its exact mass by adding one lattice edge rather than by retraining.

The lesson is not that CRFs beat transformers. It is that 512 floating-point numbers per peak is an expensive encoding of one scalar whose arithmetic — `b+ + y+ = M + 2 m_H+` — is known exactly, and a model that spends capacity relearning it has less left for the part that is genuinely hard.

## Non-autoregressive decoding and global mass control

Non-autoregressive decoding predicts all positions at once. Two things follow. Each residue sees bidirectional context, which matters because a residue's identity is constrained by its neighbours on both sides; and, more consequentially, the per-position probability table is available *before* any sequence is committed, so a global constraint can be optimised over it.

π-PrimeNovo is the first non-autoregressive transformer for the task (Zhang et al., 2024, bioRxiv 2024.05.17.594647). The backbone emits a position-by-vocabulary logit matrix trained with a connectionist temporal classification (CTC) loss, whose blank token and collapse rule — delete repeats, then delete blanks — decouple output length from peptide length. A Precise Mass Control (PMC) unit then decodes under the precursor constraint by reformulating generation as a knapsack problem: maximise `sum_t log P(y_t | S)` subject to `L <= sum_{a in Gamma(y)} w(a) <= U`, where `Gamma` is the CTC-collapsed sequence and `[L, U]` brackets the precursor mass. The dynamic program fills a table whose cell `d[tau, l]` holds the most probable `tau`-token output whose collapsed mass falls in bin `l`, with three recursion cases corresponding to the three ways the next token can leave the collapsed mass unchanged or increase it. Sequential complexity is `O(N_a * t * (U/e)^2)` for decoding precision `e`; because each cell depends only on the previous time step, the update parallelises along the mass axis, and the CUDA kernel exploits the fact that for a fixed residue only a narrow band of source bins can contribute. Reported effects: +2% peptide recall from autoregressive to non-autoregressive, a further +7% from PMC, 64% average peptide recall on the nine-species benchmark against 54% for the best prior model, and 13.5× faster inference than Casanovo V2 without beam search, rising to 69× when PMC is omitted. Amino-acid precision on residues within 0.05 Da of another residue improves by more than 10 points on average and more than 18 points on lysine and oxidised methionine — a direct consequence of the mass constraint discriminating between near-isobaric options that local scoring cannot.

The honest qualification is that CTC's normalisation is still per-position: it sums to one over sequences of up to 40 residues *of any mass*, and PMC enforces the precursor only at decoding, keeping one path per (bin, position) and maximising the score of a single alignment rather than the sequence's CTC probability, so its answer need not be the most probable sequence within tolerance (Qiao et al., arXiv:2611.05260). Global mass control is weaker than global normalisation over mass-feasible peptides.

A faithful implementation of the mass-control step needs the CTC collapse state, because `A blank A` collapses to `AA` while `A A` collapses to `A`. Carrying the previous *emitted symbol* as part of the state makes the recursion exact.

```python
import jax
import jax.numpy as jnp

BLANK = len(RESIDUES)        # index of the CTC blank
NEG = -1e9


def ctc_logprobs(peptide, T, rng, leak=0.30):
    """A synthetic non-autoregressive output table: correct symbols interleaved
    with blanks, with probability mass leaked to mass-breaking alternatives."""
    V1 = len(RESIDUES) + 1
    logits = rng.normal(0.0, 0.4, size=(T, V1))
    pos = 0
    for t in range(T):
        if t % 2 == 1 and pos < len(peptide):
            a = RESIDUES.index(peptide[pos]); pos += 1
            logits[t, a] += 4.0
            wrong = (a + 7) % len(RESIDUES)      # a mass-breaking alternative
            logits[t, wrong] += 4.0 - leak
        else:
            logits[t, BLANK] += 4.0
    return np.asarray(jax.nn.log_softmax(jnp.asarray(logits), axis=-1))


def greedy_collapse(logprobs):
    out, last, seq = np.argmax(logprobs, axis=1), None, []
    for s in out:
        if s != BLANK and s != last:
            seq.append(RESIDUES[s])
        last = s
    return ''.join(seq)


def mass_control_decode(logprobs, precursor_mass, bin_width=0.1, tol=0.1):
    """Knapsack DP over (collapsed mass bin, last emitted symbol).

    logprobs: (T, V+1) log-probabilities; column V is the CTC blank.
    Returns the highest-scoring output whose CTC-collapsed residue mass lies
    within `tol` of `precursor_mass`, or None if no such output exists.
    """
    T, V1 = logprobs.shape
    nbins = int((precursor_mass + tol) / bin_width) + 2
    offs = np.concatenate([np.rint(RES_MASS / bin_width).astype(np.int32),
                           np.zeros(1, np.int32)])          # blank adds no mass
    idx = jnp.arange(V1)
    # mask[a, l] = 0 when emitting a after l starts a NEW collapsed symbol
    mask = jnp.where((idx[:, None] != idx[None, :]) & (idx[:, None] != BLANK),
                     0.0, NEG)
    lp = jnp.asarray(logprobs)
    joffs = jnp.asarray(offs)

    @jax.jit
    def step(dp, lp_t):
        # (a) new symbol: best predecessor with last != a, shifted by residue mass
        scored = dp[None, :, :] + mask[:, None, :]
        pm, pa = jnp.max(scored, axis=2), jnp.argmax(scored, axis=2)   # (V1, nbins)
        gather = jnp.arange(nbins)[None, :] - joffs[:, None]
        g = jnp.clip(gather, 0, nbins - 1)
        new_score = jnp.where(gather >= 0, jnp.take_along_axis(pm, g, axis=1), NEG)
        new_prev = jnp.take_along_axis(pa, g, axis=1)
        # (b) repeat of the last symbol (no mass added); a blank follows anything
        rep_score = dp.T.at[BLANK].set(jnp.max(dp, axis=1))
        rep_prev = jnp.broadcast_to(idx[:, None], (V1, nbins))
        rep_prev = rep_prev.at[BLANK].set(jnp.argmax(dp, axis=1))
        took_new = new_score > rep_score
        best = jnp.where(took_new, new_score, rep_score) + lp_t[:, None]
        prev = jnp.where(took_new, new_prev, rep_prev)
        return best.T, took_new.T.astype(jnp.int8), prev.T.astype(jnp.int16)

    dp = jnp.full((nbins, V1), NEG).at[0, BLANK].set(0.0)
    trail = []
    for t in range(T):
        dp, took_new, prev = step(dp, lp[t])
        trail.append((np.asarray(took_new), np.asarray(prev)))

    lo = max(int((precursor_mass - tol) / bin_width), 0)
    hi = min(int((precursor_mass + tol) / bin_width) + 1, nbins)
    window = np.asarray(dp)[lo:hi]
    if window.size == 0 or window.max() <= NEG / 2:
        return None, float('-inf')
    flat = int(np.argmax(window))
    b, sym = lo + flat // V1, flat % V1
    best_score = float(window.max())

    emitted = []
    for t in range(T - 1, -1, -1):
        emitted.append(sym)
        took_new, prev = trail[t]
        nxt = int(prev[b, sym])
        if took_new[b, sym]:
            b -= int(offs[sym])
        sym = nxt
    seq, last = [], None
    for s in reversed(emitted):
        if s != BLANK and s != last:
            seq.append(RESIDUES[s])
        last = s
    return ''.join(seq), best_score


rng = np.random.default_rng(1)
lp = ctc_logprobs(pep, T=2 * len(pep) + 2, rng=rng)
greedy = greedy_collapse(lp)
seq, sc = mass_control_decode(lp, M)
print(f'greedy      : {greedy}  mass error '
      f'{residue_masses(greedy).sum() - M:+.3f} Da')
print(f'mass-control: {seq}  mass error '
      f'{residue_masses(seq).sum() - M:+.3f} Da  score {sc:.2f}')
print(f'truth       : {pep}')
```

On the synthetic table above, greedy collapse returns a peptide more than 100 Da from the precursor, while the same logits decoded under the mass constraint return a feasible sequence that also recovers more of the true residues. The recursion is the point: it is a two-dimensional max-plus pass over (collapsed mass, last emitted symbol), and no autoregressive decoder can run it, because the quantity being maximised is a property of the whole sequence. Two implementation details are load-bearing. The state must carry the previously *emitted* symbol, not the previous residue, because `A blank A` collapses to `AA` while `A A` collapses to `A`; and the back-pointer must record both which of the two cases was taken and the predecessor symbol, since the bin decrement depends on the former.

## Diffusion with mass conditioning

Two uses of diffusion appear, and they are not equivalent.

InstaNovo+ is a *refiner*: a 170M-parameter multinomial diffusion model over discrete residue sequences, sharing InstaNovo's peak encoder, that denoises a fixed-length sequence over 20 timesteps (Eloff et al., bioRxiv 2023.08.30.555055). Starting from the autoregressive prediction at `t = 15` and refining to `t = 0` works better than starting from noise; if the refined sequence misses the precursor mass, the pipeline falls back to the autoregressive answer. On eight application datasets it averaged 51.5% peptide accuracy (±21.1% s.d.) against 48.3% (±19.4%) for InstaNovo alone. The mass constraint is still a post-filter.

DiffuNovo makes diffusion the backbone and the mass constraint differentiable (Chen, Zhou and Xia, *AAAI* 2026, arXiv:2602.20209). A spectrum encoder, a non-autoregressive peptide decoder operating in a continuous latent space, and a *peptide mass regressor* are trained jointly; the regressor predicts the expected residue-sum mass from a noisy latent `z_t` as `sum_i sum_a p(a | z_t^i) * m(a)`, a soft composition read directly off the per-position distribution. Sampling factorises by Bayes' rule, `p(y | s, m_exp) ∝ p(y | s) * p(m_exp | y)`, and the second term is applied as a gradient step on the latent at every denoising timestep, `Delta z_t = grad_{z_t} ||m_pred(z_t) - m_exp||^2`. Under the NovoBench protocol this gives 0.572 peptide precision on nine-species and 0.485 on HC-PT, highest PTM precision of the compared methods (0.822 on nine-species), and a mean absolute precursor-mass error of 2.251 Da against 8.583 for Casanovo and 21.388 for π-HelixNovo. Removing the regressor drops the plausible-prediction rate on HC-PT from 0.843 to 0.703 and raises mass MAE from 4.350 to 14.555.

Note what those mass-error figures say about the field: a model whose predictions average 8–21 Da from the measured precursor is producing peptides that are not chemically consistent with the data it was given, and that error is invisible in peptide precision, because precision is computed only over predictions, with infeasible ones scored as wrong rather than as diagnostics of the decoder.

## Retrieval and semi-supervised training

Two orthogonal ways to add information without adding parameters.

**Retrieval.** ReNovo trains a transformer normally, then runs it over the training set and stores, for every decoding step, the decoder's hidden state paired with the ground-truth next residue (Chen et al., *ICLR* 2025). At inference each step's hidden state retrieves its *k* nearest neighbours by Euclidean distance; their residues are weighted by a temperature-scaled softmax over negative distance and combined with the decoder's own logits through a residual connection. The datastore is built only from training data — about 8.4M pairs and 17 GB for nine-species — so no external sequence database is consulted and the setting stays genuinely de novo. Reported gains average 13.3% in peptide precision and 20.4% in peptide AUC over the prior best, with about 4.1% at the amino-acid level, at 1.5–2× inference time. Enlarging the nine-species datastore to roughly 22.6M pairs raised peptide precision to 0.696. SearchNovo takes the related route of retrieving similar spectra and their peptides from a reference set to guide generation.

**Semi-supervision.** Every model above is trained on peptide–spectrum matches that passed target–decoy FDR control, which means the training distribution is conditioned on what a database search could identify, while inference faces the whole acquisition stream. SemiNovo names the excluded population *dark spectra* and builds DarkSpec: 4.5M unlabelled spectra retained from a pool of 44,963,379 MS/MS spectra across 653 runs in 43 PRIDE projects, filtered for malformed precursors and fragment-poor spectra (fewer than 20 valid peaks) and deduplicated by SimHash signatures over fragment patterns so that recurring acquisitions do not dominate the objective (Liu et al., 2026, arXiv:2611.21079). Pseudo-labels come from an EMA teacher decoding under a stepwise mass constraint: at each step the admissible vocabulary is restricted to residues leaving a residual mass that is either within tolerance or at least the lightest residue mass, and the accepted target is the longest prefix whose *cumulative path confidence* `C_t = prod_i q_i` stays above a threshold `tau = 0.9`. Truncating at the first unreliable step is the point — token-wise confidence cannot certify a path, because an early residue error changes every subsequent decoder state and every prefix-mass decision. A head-wise gate on decoder self-attention attenuates updates driven by the precursor query, which the paper shows absorbs attention that should go to fragment evidence.

Under the NovoBench protocol SemiNovo's supervised backbone alone reaches 0.582 peptide precision on nine-species (Casanovo 0.481), and adding DarkSpec raises it to 0.635; HC-PT goes 0.490 → 0.514, seven-species 0.255 → 0.280. Amino-acid precision barely moves (0.800 → 0.799 on nine-species), which is the informative part: semi-supervision does not make every residue easier, it removes the last local error that was preventing a nearly correct sequence from being an exact match. The transfer is domain-dependent — on seven-species, peptide precision rose while PTM precision fell from 0.495 to 0.382.

## Scale

MassNet is the field's ImageNet attempt: approximately 30 TB of raw DDA files, 27,643 runs from 648 projects, more than 1.5 billion MS/MS spectra, searched with FragPipe v21.1 and Sage v0.14.6 at 1% FDR to yield 558 million PSMs across 35 species (14 animals, 5 plants, 16 microbes); the human subset holds 286 million PSMs over roughly 891,000 unique peptides and 19,966 proteins, 98% of reviewed human UniProt entries (A et al., 2025, bioRxiv 2025.06.20.660691). The engineering contribution is the Mass Spectrometry Data Tensor (MSDT): spectra encoded as two-dimensional *m/z* × intensity tensors in Apache Parquet, so that batch loading goes through an ordinary DataLoader instead of parsing mzML or MGF per file.

XuanjiNovo, trained on 100 million PSMs sampled from MassNet, is a non-autoregressive transformer following π-PrimeNovo, with sequence-level self-refinement, a precise mass control module, and a curriculum in which the model initially predicts only part of the peptide with the remaining labels given as context, the difficulty increasing as validation performance improves. On a 15-species benchmark (325 files on Q Exactive HF, Exploris 480 and Orbitrap Astral) it reports peptide recall 0.45 on human Astral data against 0.32 for π-PrimeNovo and 0.26 for InstaNovo, 0.68 on mouse, and 0.79–0.80 on *B. thetaiotaomicron* and *Z. mays*. Scaling from 30M to 100M training PSMs raised held-out amino-acid accuracy from 0.75 to 0.82 and peptide recall from ~0.54 to ~0.68.

The failure case is as instructive as the scaling curve. On the nine-species benchmark XuanjiNovo-100M *underperformed* existing models on most species, because that benchmark was acquired on earlier Q Exactive instruments while MassNet is Q Exactive HF and newer; fine-tuning on 30M MassIVE-KB PSMs recovered it, raising *S. cerevisiae* and *B. subtilis* recall by 64.6% and 60.2%, and reaching 0.60 on human against ContraNovo's 0.62. A hundred million spectra do not confer instrument-independence; they confer excellence on the instrument distribution they came from.

## Evaluation, and why cross-paper numbers are not comparable

NovoBench exists because they are not. Before it, DeepNovo and PointNovo reported on the seven-species dataset, InstaNovo on data it collected itself, and PointNovo and Casanovo used *different versions of the nine-species dataset under the same name* — MassIVE identifiers MSV000090982 and MSV000081382 (Zhou et al., arXiv:2406.11906). NovoBench fixes three datasets (seven-species, nine-species, HC-PT), a shared preprocessing path, a modified-residue vocabulary, and a metric set, and retrains the integrated models under identical settings. Its headline table is a reset: on nine-species, DeepNovo 0.428 peptide precision, PointNovo 0.480, Casanovo 0.481, AdaNovo 0.505, π-HelixNovo 0.517, InstaNovo 0.532 — a spread of ten points across methods whose papers each claimed a decisive margin.

The metrics to report:

- **Amino-acid-level precision and recall.** A predicted residue matches a reference residue when their masses differ by less than 0.1 Da *and* their prefix masses differ by less than 0.5 Da — the prefix condition is what makes the match positional rather than compositional.
- **Peptide-level precision**, requiring every residue to match, and **peptide-level AUC** over the precision–coverage curve, since every model emits a confidence and the operating point is a choice. Peptide precision alone rewards a model that is confidently wrong on the spectra it reports.
- **PTM-level precision and recall**, because models routinely do worse on modified residues than on canonical ones, and the three PTMs present in the nine-species data (methionine oxidation, asparagine and glutamine deamidation) are the easy cases.
- **Robustness curves** against MFR, noise-to-signal ratio and peptide length. NovoBench reports that precision falls monotonically with MFR for every model, and that NSR has a non-monotone effect — low-NSR spectra are also fragment-poor, so performance rises before it falls.

The matching rule and the two levels it induces are worth implementing once, because the gap between them is the field's most persistent source of misreading.

```python
import numpy as np


def match_residues(pred, true, mass_tol=0.1, prefix_tol=0.5):
    """NovoBench-style residue matching: equal mass AND equal prefix mass."""
    pm, tm = residue_masses(pred), residue_masses(true)
    pp = np.concatenate([[0.0], np.cumsum(pm)])
    tp = np.concatenate([[0.0], np.cumsum(tm)])
    hits, j = 0, 0
    for i in range(len(pm)):
        while j < len(tm) and tp[j] < pp[i] - prefix_tol:
            j += 1
        k = j
        while k < len(tm) and tp[k] <= pp[i] + prefix_tol:
            if abs(pm[i] - tm[k]) < mass_tol:
                hits += 1
                break
            k += 1
    return hits


def novobench_metrics(predictions, references, confidences):
    """AA precision/recall, peptide precision, and the precision-coverage AUC."""
    n_pred_aa = sum(len(p) for p in predictions)
    n_true_aa = sum(len(t) for t in references)
    matched = [match_residues(p, t) for p, t in zip(predictions, references)]
    exact = np.array([p == t for p, t in zip(predictions, references)], float)
    order = np.argsort(-np.asarray(confidences))
    cum = np.cumsum(exact[order])
    k = np.arange(1, len(order) + 1)
    precision, coverage = cum / k, k / len(order)
    return {
        'aa_precision': sum(matched) / n_pred_aa,
        'aa_recall': sum(matched) / n_true_aa,
        'peptide_precision': exact.mean(),
        'pc_auc': float(np.trapezoid(precision, coverage)),
    }


refs = ['SLAVEKPEPTIDER', 'GGQLASTR', 'MFLNDEIK', 'VHLTPEEK']
preds = ['ISAVEKPEPTIDER', 'NQLASTR', 'MFLNDEIK', 'VHLTPEEK']   # transposition, GG->N
conf = [0.71, 0.55, 0.98, 0.93]
for k, v in novobench_metrics(preds, refs, conf).items():
    print(f'{k:18s} {v:.3f}')
```

Two wrong peptides out of four give amino-acid precision 0.919 and peptide precision 0.500. A one-residue error destroys a peptide-level match while barely moving the residue-level figure, which is why residue-level gains of a point can accompany peptide-level gains of five, and why a paper reporting only one of the two levels is reporting the one that flatters it.

Beyond harmonisation, the field's recurring methodological failure is peptide-level leakage between training and test splits (Ch. 14). Splitting by species is not splitting by peptide: conserved tryptic peptides recur across proteomes, and a model trained on MassIVE-KB or ProteomeTools has seen a large share of the human tryptic peptide space before any held-out human run. NovoCRF therefore reports recall split by whether the labelled sequence appears in each tool's training set, and argues that recall on unseen peptides is the figure that matters; it is the split on which its margin is largest and most uniform. Report the split, or the number measures memorisation of a peptide inventory rather than reading of a spectrum.

## Where the methods fail, and why the failures are shared

A systematic error analysis of eight models — AdaNovo, Casanovo, ContraNovo, InstaNovo, InstaNovo+, NovoB, PepNet, π-HelixNovo — on three public datasets, with Spectralis, MS2Rescore and InstaNovo+ as post-processors, reaches conclusions that no single-model paper does (van Puyenbroeck et al., 2025, bioRxiv 2025.08.19.671052):

- **Missing complementary ions dominate everything else.** An idealised ensemble, counted correct if *any* of the eight models is correct, reaches 92% when every cleavage site has at least one b or y ion, 85% with one missing complementary pair, 70% with two and 50% with three. The effect of peptide length is much weaker.
- **The ceiling is low and the models are correlated.** Best single model 52.0% accuracy, ensemble 67.9%. Casanovo failed to place the database-search answer among its top ten candidates for 41.6% of spectra, and those spectra have lower explained intensity, more missing ion series and lower cosine similarity to MS2PIP predictions.
- **Localised errors are mostly chemistry, not modelling.** Among closely competing candidate pairs, 92.0% differ by at most three substitutions or transpositions; 52.7% of localised differences are isobaric variants (GG vs N, AG vs Q, D vs deamidated N, E vs deamidated Q), 36.7% are reorderings within a short tag, and in 68.3% of two-residue transpositions no diagnostic fragment ion distinguishes the options at all. Oxidised methionine against phenylalanine (0.033 Da apart) is the near-isobaric analogue. These errors concentrate at the C-terminus, where most autoregressive models begin decoding.
- **Post-processing adds little.** Spectralis rewrote 27.3–43.4% of candidate PSMs and InstaNovo+ 7.62–37.7%, including many that were already correct; neither improved on Casanovo's own candidate ranking. MS2Rescore with orthogonal features (retention time, ion mobility, precursor delta mass, peak-matching statistics) was the only post-processor that helped, and mainly on the spectra where the correct answer was absent from the de novo candidate list.
- **There is no target–decoy equivalent.** Database search controls error with decoys; de novo sequencing has no accepted spectrum-level confidence estimate, and global score thresholds mislead because models assign high scores to confidently wrong predictions. Winnow (Bittremieux and coworkers, 2025, arXiv:2509.24952) and score-gap-based estimators are attempts; none is standard.

The practical consequence is that a single full-length high-confidence sequence per spectrum is the wrong output contract for ambiguous spectra. Where fragment evidence does not distinguish two orderings of a tag, the defensible output is a partial sequence with the ambiguous region annotated as a mass tag — the representation GraphNovo and RNovA already produce internally and then discard. Downstream consumers of de novo output in genetic engineering contexts — antibody and nanobody sequence assembly, metaproteomic taxonomic assignment by least common ancestor, neoantigen discovery (Ch. 79) — are already built to handle partial sequences, and are actively harmed by overconfident full-length ones.

## Practical selection

For a new dataset, the decision reduces to a few facts about it. If the instrument and sample type resemble MassIVE-KB or ProteomeTools, a large pretrained autoregressive model with knapsack beam search is the strongest zero-shot option. If throughput matters — metaproteomics, whole-repository reprocessing — a non-autoregressive model with mass control is one to two orders of magnitude faster at equal or better recall, which is the difference between months and days on repository-scale data. If the spectra come from an instrument class outside the training distribution, expect the pretrained advantage to invert, and budget for fine-tuning on 10^6–10^7 in-domain PSMs; XuanjiNovo's nine-species regression is the cautionary case. If unexpected modifications are in scope, a lattice model that searches an unseen delta mass by adding an edge avoids retraining entirely. And in every case, hold out by peptide rather than by species or by run (Ch. 14), score coverage against precision rather than precision alone, and treat precursor-mass error on the predictions as a first-class diagnostic.
