# Chapter 550 - Individual Identification and Re-Identification

- [What serves as a mark](#what-serves-as-a-mark)
- [Matching features and matching embeddings](#matching-features-and-matching-embeddings)
- [Benchmarks that measure the wrong thing](#benchmarks-that-measure-the-wrong-thing)
- [The open set](#the-open-set)
- [How errors become bias](#how-errors-become-bias)
- [Estimating with imperfect identities](#estimating-with-imperfect-identities)
- [Spatial models and what identity adds](#spatial-models-and-what-identity-adds)

Recognizing an animal seen before converts a pile of sightings into capture histories, and capture histories support estimates of abundance, survival and movement that counts cannot. Metric learning has made recognition from photographs fast across many species. It has also changed who makes the mistakes. An identification error does not add noise to a population estimate. It biases the estimate in a direction set by the type of error, and small error rates produce large biases.

## What serves as a mark

A usable natural mark varies between individuals, stays constant over the study and is visible in the images collected. Coat patterns on tigers, leopards, zebras and giraffes, fluke and dorsal fin outlines in cetaceans, spot patterns on whale sharks and salamanders, and facial scales in sea turtles all qualify. Uniform coats do not, and faces, body shape or gait carry weaker and less stable signal.

Three properties of marks limit any algorithm.

- **Laterality.** The two flanks of a striped or spotted animal carry different patterns. A left-side photograph and a right-side photograph of one animal share no pattern to match, so surveys with single cameras produce two partial histories per animal that cannot be joined without a simultaneous pair.
- **Change.** Fins acquire nicks, juveniles change pattern as they grow, and scars appear. Matching accuracy measured within a season overstates accuracy across years.
- **Distinctiveness.** Some animals are poorly marked. If they are dropped from the catalogue, the estimate refers to the marked fraction and must be scaled by an independent estimate of that fraction.

## Matching features and matching embeddings

Two families of method compete, and they fail in different ways.

**Local matching** detects keypoints, describes the texture around each and counts geometrically consistent correspondences between two images. HotSpotter (Crall et al., WACV 2013) set the pattern. The match can be inspected, needs no training on the species and works well where identity lies in surface texture. Its cost grows with the number of pairs.

**Metric learning** maps an image to a vector so that images of one individual lie close together, and identification becomes nearest-neighbour search over a gallery. ArcFace is the dominant loss. It treats each training individual as a class with a prototype on the unit sphere and requires the angle to the correct prototype to beat the others by a margin.

```python
import numpy as np
import jax
import jax.numpy as jnp


def arcface_loss(params, X, ids, margin=0.3, scale=16.0):
    """Additive angular margin loss: the target angle is enlarged by `margin`
    before the softmax, which forces compact, separated identities."""
    W, protos = params
    z = X @ W
    z = z / jnp.linalg.norm(z, axis=1, keepdims=True)
    c = protos / jnp.linalg.norm(protos, axis=1, keepdims=True)
    cos = jnp.clip(z @ c.T, -1 + 1e-6, 1 - 1e-6)
    hot = jax.nn.one_hot(ids, protos.shape[0])
    logits = scale * jnp.cos(jnp.arccos(cos) + margin * hot)
    return -jnp.mean(jnp.sum(hot * jax.nn.log_softmax(logits), axis=1))


def train(X, ids, n_ids, dim=16, steps=400, lr=0.05, seed=0):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    params = [jax.random.normal(k1, (X.shape[1], dim)) * 0.1,
              jax.random.normal(k2, (n_ids, dim))]
    grad = jax.jit(jax.grad(arcface_loss))
    vel = [jnp.zeros_like(p) for p in params]
    for _ in range(steps):
        g = grad(params, X, ids)
        vel = [0.9 * v - lr * gi for v, gi in zip(vel, g)]
        params = [p + v for p, v in zip(params, vel)]
    return params[0]


def embed(W, X):
    z = np.asarray(X @ W)
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def make_animals(n, rng, d_sig=12, d_nuis=20):
    return rng.normal(0, 1, (n, d_sig)), d_nuis


def photograph(animals, d_nuis, ids, rng, noise=0.45, nuisance=2.0):
    """Identity signal plus higher-variance background and lighting."""
    sig = animals[ids] + rng.normal(0, noise, (len(ids), animals.shape[1]))
    return np.c_[sig, rng.normal(0, nuisance, (len(ids), d_nuis))].astype("float32")


rng = np.random.default_rng(0)
train_pop, dn = make_animals(150, rng)
tr_ids = np.repeat(np.arange(150), 8)
W = train(photograph(train_pop, dn, tr_ids, rng), jnp.asarray(tr_ids), 150)

new_pop, _ = make_animals(200, rng)                 # individuals never trained on
gal = photograph(new_pop, dn, np.arange(200), rng)
qid = rng.integers(0, 200, 1000)
qry = photograph(new_pop, dn, qid, rng)
unit = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
raw = (unit(qry) @ unit(gal).T).argmax(1) == qid
emb = (embed(W, qry) @ embed(W, gal).T).argmax(1) == qid
print("top-1 on unseen individuals: raw %.2f, learned %.2f" % (raw.mean(), emb.mean()))
```

Generalization to unseen individuals, shown in the last line, is what makes metric learning useful in the field, since catalogues grow. Multi-species training extends this to unseen species. MegaDescriptor, a family of Swin transformers trained with ArcFace on 29 public datasets, outperformed CLIP and DINOv2 features on all 29 in its authors' closed-set evaluation (Čermák et al., arXiv:2311.09118). A cetacean model trained on 50,796 images from 39 catalogues reached a mean average precision of 0.869 across 24 species, with ten catalogues above 0.95 and two external catalogues of unseen animals performing like others of their species (Patton et al., *Methods Ecol. Evol.* 2023, 14:2611).

Learned embeddings have not displaced local matching. On the same 29 datasets, HardSpotter, which needs no identity labels and accepts keypoint matches only above a statistical chance level, averaged 84.5% top-1 against 80.1% for MegaDescriptor, 65.3% for HotSpotter and 84.8% for a supervised fusion of local and global scores (arXiv:2611.36112). It led on patterned species and trailed on faces, where identity is in shape. A practical system retrieves a shortlist by embedding and re-ranks by local correspondence, which also gives the reviewer something to look at.

## Benchmarks that measure the wrong thing

Re-identification scores are easy to inflate because photographs arrive in bursts. Two frames taken seconds apart share pose, light, water colour and background, and a random split puts one in the gallery and the other in the query set.

The size of the effect was measured directly on sea turtles photographed over twelve years. With 7,774 images of 400 loggerheads, a neural network scored 83.2% on a random split and 47.6% on a time-aware split, and the authors conclude that random splits can overestimate performance by more than 100% (Adam et al., arXiv:2211.10307, first release). The time-aware figure is the one relevant to a project that will compare this year's photographs with last year's. Splitting by encounter is the minimum (Ch. 14).

Background is the second leak, since resident animals are photographed in the same places. A diagnostic study on 31 jaguars inpaints the animal out of each image and compares retrieval on the remaining background with retrieval on the animal alone (arXiv:2604.09690). For 3 of 14 frozen models the background did as well as the jaguar. A model pretrained on wildlife identities had the lowest ratio, 0.52, which is still substantial reliance. A second test mirrors the image. A model that considers an animal and its mirror image nearly identical is not reading an asymmetric coat, and in deployment it will match left flanks to right ones.

## The open set

Closed-set accuracy asks which of the known animals a photograph shows. Surveys ask first whether the animal is known at all. Every photograph then has four outcomes: a correct match, a correct "new", a **false non-match**, in which a known animal is recorded as new, and a **false match**, in which it is assigned to another animal.

A single similarity threshold trades the two errors, and the trade shifts as the catalogue grows, because each additional gallery animal is another chance for an impostor to exceed the threshold. If one impostor comparison passes with probability *α*, the chance that a new animal is falsely matched somewhere in a gallery of *G* is 1 − (1 − *α*)<sup>*G*</sup>.

```python
def open_set(W, G, rng, thresholds, n=1500):
    pop, dn = make_animals(2 * G, rng)
    gallery = embed(W, photograph(pop, dn, np.arange(G), rng))
    known = rng.integers(0, G, n); novel = rng.integers(G, 2 * G, n)
    Sk = embed(W, photograph(pop, dn, known, rng)) @ gallery.T
    Sn = embed(W, photograph(pop, dn, novel, rng)) @ gallery.T
    for th in thresholds:
        print(f"  gallery {G:4d} thr {th:.2f} | known->new {(Sk.max(1) < th).mean():.2f}"
              f" | known->wrong {((Sk.max(1) >= th) & (Sk.argmax(1) != known)).mean():.2f}"
              f" | new->matched {(Sn.max(1) >= th).mean():.2f}")


for G in (50, 800):
    open_set(W, G, rng, [0.7, 0.85])
```

A threshold tuned on a pilot catalogue is therefore wrong for the mature one, in the direction of false matches. It should be recalibrated as the gallery grows, on pairs from different encounters. Clustering all images jointly avoids fixing an order of arrival, though its threshold transfers no better: a salamander pipeline whose clustering agreed with verified identities at an adjusted Rand index of 0.958 on the population it was tuned for fell to 0.885 and 0.768 on two European ones (arXiv:2611.01601).

## How errors become bias

In capture–recapture, a false non-match creates a "ghost": an extra individual, seen once. It adds an animal to the count and removes a recapture, and both push abundance up. A false match merges two histories, which removes an animal and invents a recapture, and both push abundance down.

The closed-population logic is visible in the two-sample estimator N = n₁n₂/m, where *m* is the number of recaptures. If a fraction *ε* of recaptures are missed, m falls to m(1 − ε) and N rises by 1/(1 − ε). With more occasions each animal has more chances to be split, and the inflation grows.

Human identification has the same problem, and its size is known. Eight observers sorted photographs of 16 captive snow leopards of known identity into individuals. They misclassified 12.5% of capture occasions, splitting errors outnumbered merging errors by about three to one (0.111 against 0.037), and the resulting abundance estimates were too high by about one third on average, with specialists little better than others (Johansson et al., *Sci. Rep.* 2020, 10:6393).

For automated systems, Patton et al. (*Conserv. Biol.* 2025, 10.1111/cobi.14436) propagated measured error rates from 39 cetacean datasets through simulated studies. False negatives predicted estimation error strongly: each 2-point rise in the false negative rate added about 5 points of relative bias in abundance, so keeping bias near 10% requires a false negative rate of no more than about 4%. Mean average precision is a poor guide to whether that is met, since it averages over queries and says nothing about the decision to call an animal new.

```python
from scipy.optimize import minimize
from scipy.stats import binom


def survey(N, T, p, miss, merge, rng):
    """Detection counts per *recorded* identity. miss: a recapture is filed as
    a new animal; merge: a first capture is filed under an existing one."""
    first, counts = {}, []
    for _ in range(T):
        for i in np.flatnonzero(rng.random(N) < p):
            if i in first:
                if rng.random() < miss:
                    counts.append(1)                       # ghost
                else:
                    counts[first[i]] += 1
            elif counts and rng.random() < merge:
                first[i] = rng.integers(len(counts))
                counts[first[i]] += 1
            else:
                first[i] = len(counts); counts.append(1)
    return np.minimum(np.array(counts), T)


def abundance(counts, T, k_min=1):
    """Constant-p closed model conditioned on >= k_min detections.
    k_min=1 is the standard estimator; k_min=2 ignores singletons, where
    ghosts live, at a cost in precision."""
    c = counts[counts >= k_min]
    seen = lambda q: binom.sf(k_min - 1, T, q)

    def nll(x):
        q = 1 / (1 + np.exp(-x[0]))
        return -(binom.logpmf(c, T, q) - np.log(seen(q))).sum()

    q = 1 / (1 + np.exp(-minimize(nll, [-1.0], method="Nelder-Mead").x[0]))
    return len(c) / seen(q)


rng = np.random.default_rng(1)
print("true N = 100, 8 occasions, p = 0.25")
for miss, merge in [(0, 0), (0.05, 0), (0.15, 0), (0, 0.10)]:
    est = np.array([[abundance(c, 8, 1), abundance(c, 8, 2)] for c in
                    (survey(100, 8, 0.25, miss, merge, rng) for _ in range(60))])
    print(f"miss {miss:.2f} merge {merge:.2f} | standard {est[:, 0].mean():5.0f} "
          f"(sd {est[:, 0].std():3.0f}) | singletons dropped "
          f"{est[:, 1].mean():5.0f} (sd {est[:, 1].std():3.0f})")
```

A 5% miss rate already moves the standard estimate by more than its sampling error. Dropping singletons repairs that case and makes the merging case worse, so the choice of estimator presumes knowledge of which error dominates.

## Estimating with imperfect identities

Four responses exist, and they combine.

**Model the errors.** Link et al. (*Biometrics* 2010, 66:178) treat recorded histories as a known linear function of unobserved true ones and sample the latent histories. Identification of the error rate rests on assumptions about how errors occur, for example that a ghost is never seen twice, and these hold for genetic marks better than for photographs.

**Condition on repeat detections.** Ghosts are nearly always singletons. A spatial capture–recapture model fitted only to animals detected at least twice removes most of the bias and gives up precision (Kodi et al., *Methods Ecol. Evol.* 2024, 15:1060). In the authors' simulations the standard model was biased upward when ghosts were 10% of recorded animals and by 43–71% when they were 30%. They recommend the conditioned estimator when ghosts may exceed roughly 10%.

**Review where it counts.** The cheapest reduction in false non-matches is to inspect the top candidates before declaring an animal new. For 21 of the 26 best-performing cetacean datasets, ten suggested matches brought the false negative rate to 4%; for most of the poorly performing ones more than fifty were needed (Patton et al., 2025). Checking a single suggestion was worse than either full automation or deeper review for one dolphin dataset, 6.5% against 2.0% and 1.1%.

**Audit the catalogue.** Existing human catalogues contain ghosts, and an algorithm evaluated against one is penalized for being right. A machine-assisted audit of a fire salamander catalogue reduced 1,431 recorded individuals to 1,094, nearly all by joining split identities (arXiv:2611.01601). For the critically endangered Kapitia skink, abundance estimated from machine-assisted identifications was consistently lower than from human observers alone, because the observers had been splitting (Jordan et al., *Ecol. Solut. Evid.* 2025). Better identification can therefore make a population appear to decline between reports. A change in identification method is a change in the observation process, and the earlier data have to be reprocessed before a trend is drawn.

The mirror image of that case is a system that merges. Overestimates from ghosts and underestimates from false matches partly cancel in the total, which can make a pilot comparison look excellent while individual histories, and therefore survival and movement, are wrong. Error rates of both types should be reported separately, with the gallery size at which they were measured.

## Spatial models and what identity adds

Counting identified animals is only half of a density estimate, since the area they were drawn from is unknown. Spatial capture–recapture models each animal as having an activity centre and detection probability declining with distance from it, so the pattern of recaptures across cameras determines the effective area. An identification error in this setting misplaces an animal as well as miscounting it: a false match between two animals at opposite ends of a grid implies enormous movement, inflates the spatial scale parameter and lowers density.

That sensitivity is useful. Implausible movements, such as one animal at two distant cameras within an hour, flag false matches that no image score would, and embeddings can be fused with space and time as a prior on whether two photographs could show the same animal. The prior has to be used for flagging rather than silently for matching when movement itself is the quantity to be estimated.

Identity supports questions beyond abundance: survival from resighting histories, association networks, reproductive success where young are photographed with a parent, and longitudinal phenotypes for wild pedigrees (Ch. 101). Every one of these is conditional on the error structure described above. A social network inherits each false match as an edge.
