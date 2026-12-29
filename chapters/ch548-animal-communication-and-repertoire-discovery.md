# Chapter 548 - Animal Communication and Repertoire Discovery

- [What a call type is](#what-a-call-type-is)
- [Unsupervised discovery](#unsupervised-discovery)
- [Sequence structure](#sequence-structure)
- [Sperm whales: what was shown](#sperm-whales-what-was-shown)
- [Names, combinations and models that generate](#names-combinations-and-models-that-generate)
- [Playback as the test](#playback-as-the-test)
- [The evidential standard](#the-evidential-standard)

Machine learning can now find structure in animal vocalizations faster than anyone can test what the structure does. Clustering returns call types, sequence models return dependencies, and generative models return convincing imitations, all from recordings alone. None of these is evidence that a receiver perceives the structure or that it changes what the receiver does. Communication is defined by its effect on receivers, so the distance between a pattern in a corpus and a claim about communication is an experiment.

## What a call type is

A repertoire is usually reported as a count of call types, and the count is partly a product of the method. Three decisions precede any clustering: how silence divides sound into units, whether a run of units is one call or several, and whether two acoustically identical calls given in different contexts are one type or two.

The literature has no settled answer to any of them. A review of 220 studies covering 197 mammal species (Grijseels and Malkemper, 2026, bioRxiv 10.64898/2026.10.06.756971) found a median of 10 acoustic features per analysis with a range of 2 to 217, and frequent failure to say whether a measured contour was the fundamental or the peak frequency. Discriminant function analysis was the most used method, in 58.6% of the studies that ran a quantitative analysis. It reports how well predefined categories can be told apart, which is a different question from whether the categories exist. Four studies had released their full raw audio.

Sampling adds a second dependency. Rare calls are missed in small samples, so observed repertoire size grows with effort in the way species richness does, and comparisons between species recorded for different lengths of time measure effort as well as biology. The coupon-collector and coverage corrections are the same ones used for richness (Ch. 101).

## Unsupervised discovery

The working pipeline is short: segment, compute a spectrogram per unit, embed, cluster. Sainburg, Thielk and Gentner (*PLoS Comput. Biol.* 2020, 16:e1008228) established the common form, projecting spectrograms with UMAP and clustering with HDBSCAN across many species. On hand-labelled songbird data the clusters agreed closely with human syllable labels, with a V-measure of up to 0.938 for Cassin's vireo. Variational autoencoders do the same job with an explicit generative model and a latent space that supports comparison between groups (Goffinet et al., *eLife* 2021, 10:e67855). Embeddings from pretrained classifiers (Ch. 547) replace the spectrogram when recordings are noisy.

The more informative result of that study was the species for which clustering failed. Songbird syllables formed discrete clusters; mouse ultrasonic vocalizations formed one continuous cloud, despite a long literature that sorts them into named types. The authors describe a continuum from unclustered to highly clustered, and caution that their cross-species comparison is not well controlled because segmentation and recording differed.

Any partitioning algorithm will return types from a continuum, so the test for discreteness has to come first and has to be able to fail.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors


def hopkins(X, m=200, rng=None):
    """Near 0.5 for data with no cluster structure relative to a Gaussian of the
    same covariance; approaches 1 when points sit in clumps."""
    rng = rng or np.random.default_rng(0)
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    idx = rng.choice(len(X), m, replace=False)
    w = nn.kneighbors(X[idx])[0][:, 1]                     # skip self
    ref = rng.multivariate_normal(X.mean(0), np.cov(X.T), m)
    u = nn.kneighbors(ref, n_neighbors=1)[0][:, 0]
    d = X.shape[1]
    return (u ** d).sum() / ((u ** d).sum() + (w ** d).sum())


def split_half_stability(X, k, trials=20, rng=None):
    """Fit k types on two disjoint halves; ask whether they label the same
    held-out calls the same way."""
    rng = rng or np.random.default_rng(0)
    out = []
    for t in range(trials):
        a, b, test = np.array_split(rng.permutation(len(X)), 3)
        la = KMeans(k, n_init=5, random_state=t).fit(X[a]).predict(X[test])
        lb = KMeans(k, n_init=5, random_state=t).fit(X[b]).predict(X[test])
        out.append(adjusted_rand_score(la, lb))
    return float(np.mean(out))


rng = np.random.default_rng(0)
centres = rng.normal(0, 4, (5, 3))
discrete = centres[rng.integers(0, 5, 1500)] + rng.normal(0, 0.6, (1500, 3))
graded = rng.multivariate_normal(np.zeros(3), np.diag([6.0, 5.0, 4.0]), 1500)
for name, X in [("discrete", discrete), ("graded", graded)]:
    print(name, "hopkins %.2f" % hopkins(X), "stability",
          {k: round(split_half_stability(X, k), 2) for k in (3, 5, 8)})
```

A stable partition is necessary and insufficient. Two-dimensional UMAP coordinates should not be clustered as though distances between clusters were meaningful, because the method preserves local neighbourhoods and can separate a continuum into islands. The clustering should be repeated across recording sessions and individuals, since the strongest cluster structure in many corpora is who was calling and which microphone recorded it.

Whether types matter to the animals is an empirical question about perception. Swamp sparrows perceive a continuum of note duration categorically, with matching categorical responses in single forebrain neurons (Prather et al., *Nat. Neurosci.* 2009). A boundary of that kind has to be measured in the receiver, by habituation or by neural response (Ch. 557).

## Sequence structure

Given a sequence of unit labels, the first question is whether order carries information beyond unit frequency. Transition entropy, bigram association scores and the length at which mutual information decays are the standard descriptors; the difficulty is the null. Calls within a bout are not independent, bouts within an individual are not independent, and comparing every pair of call types multiplies tests. Work revising collocation analysis for animal calls identifies exactly these omissions in earlier practice, and proposes block bootstrapping at the highest level of the hierarchy with a correction for the number of pairs (2026, bioRxiv 10.64898/2026.03.20.713138).

```python
def bigram_counts(bouts, n):
    C = np.zeros((n, n))
    for b in bouts:
        np.add.at(C, (b[:-1], b[1:]), 1)
    return C


def association(bouts, n, rng, shuffles=60):
    """Log ratio of observed bigrams to within-bout shuffles, which preserve
    bout length and composition and destroy only order."""
    null = np.zeros((n, n))
    for _ in range(shuffles):
        null += bigram_counts([rng.permutation(b) for b in bouts], n)
    return np.log((bigram_counts(bouts, n) + 0.5) / (null / shuffles + 0.5))


def bootstrap_by_animal(bouts_by_animal, n, B=200, seed=0):
    """Resample animals, not calls; Bonferroni-widened interval per bigram."""
    rng = np.random.default_rng(seed)
    ids = list(bouts_by_animal)
    reps = np.stack([
        association([b for i in rng.choice(ids, len(ids))
                     for b in bouts_by_animal[i]], n, rng, 10)
        for _ in range(B)])
    alpha = max(0.05 / n ** 2, 1.0 / B)
    return (np.quantile(reps, alpha / 2, 0), np.quantile(reps, 1 - alpha / 2, 0))


def simulate_animals(n_animals, n, rng, quirky=False):
    """All animals share a 0->1 preference; optionally one prolific animal
    contributes most of the data and has a private 2->3 habit."""
    data = {}
    for i in range(n_animals):
        P = np.full((n, n), 1.0 / n)
        P[0] = 0.1 / (n - 1); P[0, 1] = 0.9
        n_bouts = 12
        if quirky and i == 0:
            P[2] = 0.05 / (n - 1); P[2, 3] = 0.95
            n_bouts = 120
        bouts = []
        for _ in range(n_bouts):
            s = [rng.integers(n)]
            for _ in range(14):
                s.append(rng.choice(n, p=P[s[-1]] / P[s[-1]].sum()))
            bouts.append(np.array(s))
        data[i] = bouts
    return data


data = simulate_animals(10, 5, rng, quirky=True)
pooled = association([b for v in data.values() for b in v], 5, rng)
lo, hi = bootstrap_by_animal(data, 5)
for pair in [(0, 1), (2, 3)]:
    print(pair, "pooled %.2f" % pooled[pair],
          "animal bootstrap [%.2f, %.2f]" % (lo[pair], hi[pair]))
```

The pooled statistic reports both associations as strong. Resampling animals keeps the shared one and returns an interval reaching zero for the habit of a single prolific individual, which is what an unbalanced corpus usually contains.

Songbird syntax shows how much model is needed. Bengalese finch song is not a first-order Markov chain over syllables: the same syllable occurs in contexts with different continuations, and models that let several hidden states emit one syllable fit it compactly (Jin and Kozhevnikov, *PLoS Comput. Biol.* 2011, 7:e1001108). That is a statement about generation. It fits a motor programme with branch points, and song syntax of this kind has no known compositional meaning.

Zipfian statistics deserve particular suspicion. A Zipf slope near −1 has been offered as a signature of language-like communication; Kershenbaum et al. (*Methods Ecol. Evol.* 2021) state that the coefficient "is not a measure of information complexity in communication". Random typing with a space bar produces it.

```python
def zipf_slope(tokens):
    _, c = np.unique(tokens, return_counts=True)
    c = np.sort(c)[::-1][:200]
    return np.polyfit(np.log(np.arange(1, len(c) + 1)), np.log(c), 1)[0]


letters = rng.choice(list("abcde "), 400_000, p=[.3, .2, .15, .1, .05, .2])
print("Zipf slope of random typing: %.2f" % zipf_slope("".join(letters).split()))
```

Arnon et al. (*Science* 2025, 387:649) applied a segmentation cue known from infant speech, dips in transitional probability, to eight years of humpback whale recordings and found that the resulting subsequences follow a Zipfian distribution. The paper's interpretation is about transmission: culturally learned systems converge on learnable statistics. Ellen Garland, the co-author who studies whale song, stated the limit to *Scientific American*: "Whale song is not a language."

## Sperm whales: what was shown

Sperm whale codas, short patterned click sequences exchanged in social groups, are the most contested current case, and the published papers are more careful than the coverage.

Sharma et al. (*Nat. Commun.* 2024, 15:3617) analysed 8,719 codas from the Eastern Caribbean clan, with 3,948 from tagged whales in temporal order. They recast the existing 21 coda types as combinations of 18 rhythms and 5 tempos, and described two context-sensitive features: rubato, a smooth drift in duration across successive codas, and ornamentation, an extra final click found in about 4% of codas. Permutation tests support both as non-random, and chorusing whales matched each other's rubato. At least 143 combinations of these features are in frequent use. The paper calls this a combinatorial coding system and gives its limits plainly: "Our study investigates the basic structural elements, and not the semantics, of the sperm whale communication system." No playback was performed.

The phrase "phonetic alphabet", which carried the result into the press, names an inventory of distinguishable signals. An inventory sets an upper bound on information per coda. It says nothing about the information used.

Beguš et al. (*Open Mind* 2025, 9:1849) reported a further dimension, spectral rather than temporal. Codas divide into those whose clicks have one resonance peak below 10 kHz and those with two, which the authors name *a*- and *i*-coda vowels by analogy with formants. The distribution was discrete, with about 78% of codas containing no mismatched click, and patterns recurred across whales. Artifact is the central concern, since click spectra depend on the animal's orientation, depth and the position of the tag. The authors restricted the analysis to tag recordings of the tagged whale, compared 17 codas recorded on two tags at once, and tested correlations with movement; depth correlated at *r* = 0.59 with spectral peak, which they address by showing that patterns occur across depths. They state that "no referential meaning relationship has yet been established for sperm whale codas" and that the patterns may not be used referentially at all.

Outside assessment is divided. Speaking to *Science News* in November 2025, Luke Rendell, who has studied sperm whales for more than 30 years, called the vowel comparison "completely nonsense" and argued that recording artifacts had not been sufficiently excluded and that no evidence shows animals responding to the pattern. Stephanie King suggested arousal as a likelier explanation. Denise Herzing objected to the word and thought the pattern worth exploring. The supported statement is that codas carry more reliably distinguishable acoustic variation than click timing alone, in one well-studied clan, with function unknown.

## Names, combinations and models that generate

Three other prominent claims sit at different points on the evidence scale.

**Elephant names.** Pardo et al. (*Nat. Ecol. Evol.* 2024) trained a random forest on rumbles from a set of 469 with 101 callers and 117 receivers. It identified the intended receiver for 27.5% of calls, against 8.0% with permuted features. In playback to 17 elephants, subjects approached faster and vocalized sooner in response to a call originally addressed to them than to a control from the same caller addressed to another. This is a corpus claim followed by the right experiment, and the paper's title says "name-like calls". The unresolved part is whether different callers use the same label. The classifier could not transfer across callers (1.1% correct, no better than chance), and the authors rate the evidence for convergence as weak. A shared conventional name is the property that would make the human comparison strong, and it is the one not shown.

**Bonobo compositionality.** Berthet, Surbeck and Townsend (*Science* 2025, 388:104) coded some 300 contextual features for 700 recordings, placed calls and call pairs in a distributional-semantic space, and identified four compositional pairings, three of them nontrivial in the sense that one element modifies the other. Meaning here is inferred from the circumstances of production. No receiver was tested, and whether context vectors capture meaning is the assumption on which the claim depends. Outside researchers quoted at publication ranged from calling it a good first step to doubting that it bears on compositionality.

**Generative models.** DolphinGemma, announced by Google with the Wild Dolphin Project in April 2025, is a model of roughly 400 million parameters that tokenizes audio and predicts the next token over recordings of Atlantic spotted dolphins. The announcement reports no quantitative evaluation and says its aim is to help uncover "potential meanings"; it does not claim comprehension. Next-token loss measures the regularity of a corpus, and a model can reach low loss on recorder noise, individual voice and stereotyped motor patterns. Fluent generation is not evidence of understanding by the model or of meaning in the signal.

## Playback as the test

A playback experiment turns a pattern into a claim about receivers by changing one thing and measuring behaviour. The strongest design manipulates the hypothesized structure while holding the parts constant.

Suzuki, Wheatcroft and Griesser (*Nat. Commun.* 2016, 7:10986) is the reference example. Japanese tits combine ABC notes, which elicit scanning for predators, with D notes, which elicit approach. In 21 birds, ABC–D elicited both behaviours. In a second experiment, 34 birds heard either ABC–D or the artificially reversed D–ABC, with notes and inter-note intervals unchanged. Reversal sharply reduced scanning and nearly abolished approach. The response therefore depends on order. The authors call it compositional syntax; Bolhuis and colleagues disputed that this meets the linguistic definition, and the tit group replied (*PLoS Biol.* 2018, 16:e2006532). That argument is about what to call an effect that both sides can inspect, which is a far better position than arguing about whether an effect exists.

Designs fail in recurring ways.

- **Pseudoreplication.** If one recording represents each treatment, the experiment tests two recordings, however many animals hear them (Kroodsma et al., *Anim. Behav.* 2001, 61:1029). Each treatment needs many exemplars from different callers, and exemplar has to be a unit of analysis.
- **Novelty.** Animals respond to unfamiliar sounds. A reversed or synthesized call needs a control that is equally strange and lacks only the hypothesized property.
- **Confounded acoustics.** Treatments must match in amplitude, duration and recording quality, or be shown not to explain the response.
- **Unblinded scoring.** Head turns and vigilance are judged by people who should not know which stimulus was played.

```python
def exemplar_permutation(resp, treat, exemplar, n_perm=5000, seed=0):
    """Treatment difference tested by permuting labels over exemplars, the unit
    to which treatment was assigned, versus the naive test over trials."""
    rng = np.random.default_rng(seed)
    ex, inv = np.unique(exemplar, return_inverse=True)
    means = np.bincount(inv, resp) / np.bincount(inv)
    label = np.array([treat[inv == j][0] for j in range(len(ex))])

    def p_value(x, t):
        obs = abs(x[t == 1].mean() - x[t == 0].mean())
        null = np.array([(lambda s: abs(x[s == 1].mean() - x[s == 0].mean()))(
            rng.permutation(t)) for _ in range(n_perm)])
        return (1 + (null >= obs).sum()) / (1 + n_perm)

    return p_value(means, label), p_value(resp, treat)


false_ex = false_tr = 0
for s in range(40):                       # no treatment effect in any run
    r = np.random.default_rng(s)
    exemplar = np.repeat(np.arange(8), 15)
    treat = (exemplar % 2 == 0).astype(int)
    resp = r.normal(0, 0.8, 8)[exemplar] + r.normal(0, 1, 120)
    pe, pt = exemplar_permutation(resp, treat, exemplar, 400, s)
    false_ex += pe < 0.05; false_tr += pt < 0.05
print("false positives of 40: exemplar-level", false_ex, "| trial-level", false_tr)
```

Interactive playback extends the method to exchanges. Zebra finches respond to passive playback more slowly and less often than to a live partner; a system that detected calls and answered in real time raised response rates toward live levels by the second day and reproduced the pattern of effects seen between live pairs, though it replied about 175 ms late and was tested on 11 birds per condition (2026, bioRxiv 10.64898/2026.02.12.705387). Closed-loop systems make turn-taking rules testable by ablation. In the wild they also place a synthetic agent in a social network, where disturbance, false alarms and the introduction of novel variants into a culturally transmitted system are real costs that need ethical review before fieldwork.

## The evidential standard

Claims about animal communication can be ordered by the evidence each requires.

| Claim | Minimum evidence |
|---|---|
| Signals are non-randomly structured | Null model respecting bouts and individuals; replication across recorders |
| The structure is discrete | A test that can return "graded"; stability across samples |
| Receivers perceive it | Discrimination in playback or habituation, with multiple exemplars |
| It carries information about X | X predicts the signal on held-out individuals and sites |
| Receivers use that information | Playback elicits the X-appropriate response in the absence of X |
| Elements combine compositionally | Meaning of parts established separately; manipulation of the combination alone changes the response predictably |
| It is language-like | A named property, tested as above, with the properties not shown listed beside it |

Most machine-learning results sit in the first two rows. Decoding context or caller identity reaches the fourth, provided the split is by individual and session (Ch. 14), because a classifier trained on random splits learns the day. The elephant study reaches the fifth for one property. The tits reach the sixth on the authors' reading.

Yovel and Rechavi (*Curr. Biol.* 2023) identify the obstacle that more data does not remove. Context is hard to establish from outside, a trained response is not a natural one, and most animal signalling concerns a narrow set of situations such as alarm and courtship, which leaves limited content to translate. The word "translate" already assumes an answer to the empirical question. What these methods can deliver is a prioritized list of structures worth playing back, and that is a substantial contribution when the experiment follows.
