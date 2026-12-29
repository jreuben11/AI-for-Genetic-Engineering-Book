# Chapter 551 - Pose Estimation and Markerless Tracking

- [How keypoints are estimated](#how-keypoints-are-estimated)
- [Designing the training set](#designing-the-training-set)
- [Knowing when the tracker is wrong](#knowing-when-the-tracker-is-wrong)
- [Several animals and the persistence of identity errors](#several-animals-and-the-persistence-of-identity-errors)
- [Three dimensions](#three-dimensions)
- [What tracking error does downstream](#what-tracking-error-does-downstream)

Markerless pose estimation turns video into the coordinates of named body parts, frame by frame, without attaching anything to the animal. A competent model for one camera, one species and one arena can be trained in an afternoon. The difficulty has moved to what the coordinates are used for. Every behavioural label, velocity, joint angle and neural regression downstream inherits the tracker's errors, and those errors are sparse, correlated in time and concentrated in the moments of greatest interest.

## How keypoints are estimated

The standard model is a convolutional or transformer backbone that emits one heatmap per keypoint, with the coordinate read from the peak and refined by an offset field. Pretraining on natural images is what makes small training sets workable. DeepLabCut (Mathis et al., *Nat. Neurosci.* 2018, 21:1281) demonstrated that about 200 labelled frames were enough to approach human labelling accuracy on test frames from the same experiment, which moved the method from specialist computer vision into ordinary laboratories.

With several animals in view, keypoints must also be assigned to individuals. **Top-down** models detect each animal, crop it and estimate one pose per crop. **Bottom-up** models find all keypoints in the frame and group them, usually with part affinity fields that predict the direction from one joint to the next. SLEAP (Pereira et al., *Nat. Methods* 2022, 19:486) compared the two over seven datasets of flies, bees, mice and gerbils. Top-down was generally more accurate and faster for a few animals; its cost rises linearly with the number of animals, so bottom-up scales better in crowds. Accuracy reached half its peak with 20 labelled frames and 90% with 200. On a single-fly benchmark SLEAP and DeepLabCut scored the same mean average precision, 0.927 and 0.928, which is typical: between maintained toolkits, data matter more than architecture.

Pretrained animal models reduce labelling further. SuperAnimal (Ye et al., *Nat. Commun.* 2024, 15:5165) merges datasets with inconsistent keypoint definitions by masking the loss for keypoints a dataset never defined, which prevents an unlabelled paw from being learned as an absent paw. Zero-shot, it scored 84.6 mAP on the AnimalPose benchmark against 86.9 for full supervision. Fine-tuned on 10 frames of a mouse open-field set it reached the error that ImageNet initialization needed about 100 frames to match. Coverage is quadrupeds in side view and laboratory mice from above. For a cricket, a cuttlefish or a bird in flight, labelling remains the starting point.

## Designing the training set

Frames in a video are nearly duplicates of their neighbours, so the information in a labelled set depends on its diversity. Selecting frames by clustering image content, or by the current model's uncertainty, beats uniform sampling. Rare postures have to be sought deliberately, because rearing, falls and close contact occupy a small fraction of the time and most of the hypotheses.

The most consequential decision is how to hold data out. Random held-out frames come from the same videos as the training frames and measure interpolation. The Lightning Pose study (Biderman et al., *Nat. Methods* 2024, 21:1316) separated the two. Error on held-out frames from training animals levelled off at about 200 labelled frames, which looks like a reason to stop. Error on new animals was still falling steeply. The authors conclude that matching in-distribution accuracy on new subjects takes many more labels. A project should therefore split by animal and session, plot both curves and stop on the second (Ch. 14, Ch. 476).

```python
import numpy as np


def diverse_frames(F, k, iters=25, seed=0):
    """k-means on frame descriptors (n, d); returns the frame nearest each
    centre, so near-duplicate frames compete for one label."""
    rng = np.random.default_rng(seed)
    C = F[[rng.integers(len(F))]]
    for _ in range(k - 1):                               # k-means++ seeding
        d2 = ((F[:, None] - C[None]) ** 2).sum(-1).min(1)
        C = np.vstack([C, F[rng.choice(len(F), p=d2 / d2.sum())]])
    for _ in range(iters):
        a = ((F[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([F[a == j].mean(0) if (a == j).any() else C[j]
                      for j in range(k)])
    return np.unique(((F[:, None] - C[None]) ** 2).sum(-1).argmin(0))


rng = np.random.default_rng(0)
# 3000 frames: 96% resting, grooming, walking; 4% split over rare postures.
state = rng.choice(6, 3000, p=[.60, .24, .12, .02, .01, .01])
F = rng.normal(0, 1, (6, 8))[state] * 3 + rng.normal(0, 0.6, (3000, 8))
pick_u = rng.choice(3000, 40, replace=False)
pick_d = diverse_frames(F, 40)
print("rare-posture frames in 40: uniform", (state[pick_u] >= 3).sum(),
      "| diverse", (state[pick_d] >= 3).sum())
```

Keypoint definitions deserve the same care. A nose tip or a claw is a point. "Mid-back" on a mouse is a convention, and two annotators place it differently by an amount the model will learn as noise. Inter-annotator error on the same frames is the floor for any reported test error, and a model that appears to beat it has learned one annotator. Image quality sets a second floor. In an evaluation on 1 cm crickets in a metre-wide arena, a consumer webcam sufficed, and shadows accounted for most low-confidence detections, so better lighting would have helped more than a better camera (2026, bioRxiv 10.64898/2026.10.15.759451).

## Knowing when the tracker is wrong

Deep networks place a confident peak on the wrong body part. In the Lightning Pose analysis of mice running on a wheel with mirrors, swaps between left and right paws mostly kept confidence above the conventional 0.9 cut-off. Across keypoints, confidence correlated with error on new animals at *r* = −0.54. Two geometric checks did far better: violation of multi-view consistency at 0.88, and distance from the low-dimensional subspace of plausible poses at 0.91. A frame-to-frame jump penalty reached only 0.26, because a tracker that settles on the wrong paw moves smoothly.

The same quantities can train the network. Applied as losses on unlabelled video, they lowered error most when labels were scarce. Outliers also fell with labelling alone: from 116,000 of 800,000 keypoints with 75 labelled frames to 39,000 with 631.

Combining an ensemble with a smoother uses disagreement as the measure of uncertainty. Where several independently trained networks agree, the observation is trusted; where they scatter, the smoother relies on dynamics. This replaces a hand-chosen confidence threshold with a variance per frame.

```python
import jax
import jax.numpy as jnp


@jax.jit
def ensemble_smoother(preds, q):
    """RTS smoother for one coordinate. preds (T, M) from M networks; the
    observation variance at t is the ensemble variance. Constant-velocity
    state with acceleration noise q."""
    y, R = preds.mean(1), preds.var(1) + 1e-2
    A = jnp.array([[1.0, 1.0], [0.0, 1.0]])
    Q = q * jnp.array([[1 / 3, 1 / 2], [1 / 2, 1.0]])
    H = jnp.array([1.0, 0.0])

    def fwd(carry, obs):
        m, P = carry
        yt, rt = obs
        mp, Pp = A @ m, A @ P @ A.T + Q
        S = Pp[0, 0] + rt
        K = Pp @ H / S
        m, P = mp + K * (yt - mp[0]), Pp - jnp.outer(K, H @ Pp)
        return (m, P), (m, P, mp, Pp)

    init = (jnp.array([y[0], 0.0]), jnp.eye(2) * 100.0)
    _, (mf, Pf, mp, Pp) = jax.lax.scan(fwd, init, (y, R))

    def bwd(ms, inp):
        m, P, mpn, Ppn = inp
        ms = m + P @ A.T @ jnp.linalg.solve(Ppn, ms - mpn)
        return ms, ms

    _, s = jax.lax.scan(bwd, mf[-1], (mf[:-1], Pf[:-1], mp[1:], Pp[1:]),
                        reverse=True)
    return jnp.concatenate([s[:, 0], mf[-1:, 0]])


T, M = 1500, 5
t = np.arange(T)
truth = 40 * np.sin(t / 25) + 12 * np.sin(t / 7)
preds = truth[:, None] + rng.normal(0, 0.8, (T, M))
for s in rng.choice(T - 12, 25, replace=False):          # occlusions: networks
    preds[s:s + 12] += rng.normal(0, 18, (1, M))         # latch on different parts
rmse = lambda x: float(np.sqrt(np.mean((np.asarray(x) - truth) ** 2)))
print("rmse: one network %.2f | ensemble mean %.2f | smoothed %.2f" % (
    rmse(preds[:, 0]), rmse(preds.mean(1)),
    rmse(ensemble_smoother(jnp.asarray(preds), 1.0))))
```

The method fails where the ensemble agrees on a mistake, as networks trained on the same mislabelled frames will.

## Several animals and the persistence of identity errors

Keypoint error and identity error behave differently over time. A misplaced paw is wrong for some frames and then right again. A swapped identity, once made, is wrong until something corrects it, and from then on every measurement of animal A is a measurement of animal B.

Swaps are rare per frame and still matter. SLEAP's motion-based tracker produced 0.91 switches per 100,000 frames in flies and 22.7 in mice. At 30 frames per second, a mouse recording of one day is 2.6 million frames. Error at that rate gives several hundred switches, and they fall during contact, which is the subject of a social experiment.

Linking detections by motion alone solves a local assignment problem at each frame and has no way to revisit it. Appearance supplies independent evidence. Where animals look different, a classifier or an embedding can recover identity after each separation. Multi-animal DeepLabCut stitched short tracks by network flow and reported 63% fewer switches than local tracking, with a further 26% reduction on marmosets when identity was predicted from appearance (Lauer et al., *Nat. Methods* 2022, 19:496). A recent approach accepts that switches will happen and corrects them afterwards, by accumulating appearance evidence per track and swapping labels when two tracks drift toward each other's identity. On five-minute recordings of four marked mice it held an identity F1 of 95% where motion-only tracking had decayed to 71%, and on a harder five-animal set, 71% against 38% (2026, bioRxiv 10.64898/2026.11.08.765193). The animals carried shaved patterns, so the result does not extend to unmarked littermates.

```python
from scipy.optimize import linear_sum_assignment


def link(pos):
    """Frame-to-frame Hungarian linking. pos (T, N, 2) in arbitrary order per
    frame; returns the detection index held by each track."""
    T, N, _ = pos.shape
    ids = np.empty((T, N), int); ids[0] = np.arange(N)
    prev, vel = pos[0], np.zeros((N, 2))
    for k in range(1, T):
        cost = np.linalg.norm((prev + vel)[:, None] - pos[k][None], axis=-1)
        ids[k] = linear_sum_assignment(cost)[1]
        new = pos[k][ids[k]]
        vel, prev = 0.5 * vel + 0.5 * (new - prev), new
    return ids


def correct_by_evidence(ids, app, tau=0.03, margin=0.4):
    """app (T, N, K): appearance log-likelihood of each detection under each of
    K known animals. Keep a leaky average per track and relabel when another
    assignment explains the accumulated evidence better."""
    T, N = ids.shape
    who, E, out = np.arange(N), np.zeros((N, N)), np.empty((T, N), int)
    for k in range(T):
        E = (1 - tau) * E + tau * app[k][ids[k]]         # track x animal
        r, c = linear_sum_assignment(-E)
        if E[r, c].sum() > E[r, who].sum() + margin:
            who = c.copy()
        out[k, who] = ids[k]
    return out


def arena(T, N, rng):
    """Random walks attracted to the group centre, so encounters are frequent."""
    x, v, X = rng.normal(0, 25, (N, 2)), np.zeros((N, 2)), []
    for _ in range(T):
        v = 0.9 * v - 0.0008 * (x - x.mean(0)) + rng.normal(0, 0.4, (N, 2))
        x = x + v; X.append(x.copy())
    return np.array(X)


T, N = 6000, 4
X = arena(T, N, rng)
perm = np.array([rng.permutation(N) for _ in range(T)])
det = np.take_along_axis(X, perm[..., None], 1) + rng.normal(0, 0.3, (T, N, 2))
sim = np.eye(N)[perm]                                    # true animal per detection
app = 0.6 * sim + rng.normal(0, 1.0, (T, N, N))          # weak per-frame evidence
first = perm[0]
raw = np.take_along_axis(perm, link(det), 1)
fixed = np.take_along_axis(perm, correct_by_evidence(
    link(det)[:, np.argsort(first)], app), 1)
acc = lambda a, ref: [(a[i:i + 1500] == ref).mean().round(2) for i in range(0, T, 1500)]
print("identity accuracy by quarter: motion", [float(v) for v in acc(raw, first)],
      "| with evidence", [float(v) for v in acc(fixed, np.arange(N))])
```

Average accuracy over a benchmark clip conceals this pattern. Identity accuracy should be reported against elapsed time, at the recording length the experiment will use. For long recordings of identical animals, an implanted transponder or a dye mark is often cheaper than the validation needed to trust a vision-only identity.

## Three dimensions

A single camera measures a projection, so a joint angle estimated from it changes when the animal turns. Two or more calibrated cameras recover depth by triangulation, and extra views supply redundancy that identifies bad detections.

Each view contributes two linear equations in the homogeneous 3D point, solved by least squares. A gross error in one view drags the solution, so practical pipelines such as Anipose (Karashchuk et al., *Cell Rep.* 2021, 36:109730) search over subsets of views and add constraints on temporal smoothness and limb length.

```python
from itertools import combinations


def triangulate(P, uv, w=None):
    """Weighted linear triangulation. P (V, 3, 4) projection matrices, uv (V, 2)."""
    w = np.ones(len(P)) if w is None else w
    A = np.concatenate([[wi * (u * Pi[2] - Pi[0]), wi * (v * Pi[2] - Pi[1])]
                        for Pi, (u, v), wi in zip(P, uv, w)])
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3]


def reproject(P, X):
    h = P @ np.r_[X, 1.0]
    return h[:, :2] / h[:, 2:]


def robust_triangulate(P, uv, tol=6.0):
    """Best-supported pair of views, then a refit on all views that agree."""
    best = (-1, np.inf, None)
    for pair in combinations(range(len(P)), 2):
        X = triangulate(P[list(pair)], uv[list(pair)])
        err = np.linalg.norm(reproject(P, X) - uv, axis=1)
        ok = err < tol
        if (ok.sum(), -err[ok].sum()) > (best[0], -best[1]):
            best = (ok.sum(), err[ok].sum(), ok)
    ok = best[2]
    return triangulate(P[ok], uv[ok]), int(ok.sum())


def ring_camera(angle, f=900.0, dist=600.0, height=250.0):
    c = np.array([dist * np.cos(angle), dist * np.sin(angle), height])
    z = -c / np.linalg.norm(c)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    K = np.array([[f, 0, 640], [0, f, 480], [0, 0, 1.0]])
    return K @ np.c_[R, -R @ c]


P = np.stack([ring_camera(a) for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)])
plain, robust = [], []
for _ in range(400):
    X = rng.uniform(-80, 80, 3)
    uv = reproject(P, X) + rng.normal(0, 1.5, (5, 2))
    if rng.random() < 0.3:                               # one view finds the wrong limb
        uv[rng.integers(5)] += rng.normal(0, 60, 2)
    plain.append(np.linalg.norm(triangulate(P, uv) - X))
    robust.append(np.linalg.norm(robust_triangulate(P, uv)[0] - X))
print("3D error (mm) median/95th: least squares %.1f/%.1f | robust %.1f/%.1f" % (
    *np.quantile(plain, [.5, .95]), *np.quantile(robust, [.5, .95])))
```

Learned alternatives fuse views earlier. DANNCE projects image features into a shared 3D volume and predicts there, which handles occlusion well and needs large training sets. Lightning Pose 3D passes patches from all views through one transformer, trains with a reprojection loss and reports lower error than DANNCE fine-tuned on a few hundred labels in fly and chickadee recordings, while DANNCE remained better on a rat dataset with more than 30,000 labelled frames (2026, bioRxiv 10.64898/2026.04.20.719731). It does not yet handle several indistinguishable animals.

Calibration drifts when cameras are bumped or refocused. Reprojection error over a session is the cheapest monitor, since a slow rise there precedes every other symptom.

## What tracking error does downstream

Independent noise on position has a systematic effect on anything computed from differences. Distance travelled is a sum of positive terms, so jitter adds and never cancels, and a motionless animal appears to walk.

```python
fps, sigma = 30, 1.0                                     # px noise per coordinate
still = rng.normal(0, sigma, (fps * 60, 2))
step = np.linalg.norm(np.diff(still, axis=0), axis=1)
print("motionless animal: %.0f px of apparent travel per minute" % step.sum(),
      "(expected %.0f)" % (sigma * np.sqrt(np.pi) * len(step)))
```

If the noise is larger in one group, because a mutant is smaller, darker or more often occluded, the artefact becomes a genotype effect (Ch. 552). Filtering reduces it at the cost of blurring fast movements, and the filter has to be identical across groups and fixed before unblinding.

Correlated errors are worse because they resemble behaviour. A paw swap looks like a stride. High-frequency jitter above about 8 Hz, seen across several trackers, was enough to make a behavioural segmentation model invent syllables shorter than 100 ms (Ch. 552). Improving the tracker can change conclusions: in 65 sessions of mouse pupil video, replacing standard keypoints with semi-supervised and ensemble-smoothed ones raised trial-to-trial consistency from 0.35 to 0.74 and the variance in pupil diameter decodable from neural activity from an *R*² of 0.27 to 0.35 (Biderman et al., 2024). The neural data had not changed. The earlier figure had been a statement about the camera (Ch. 297).

A tracking result is therefore reported with four things: error on held-out animals in units of body length, split by keypoint; the fraction of frames interpolated or dropped, by group; identity accuracy over time where there is more than one animal; and a check that the final behavioural effect survives a perturbation of the coordinates at the size of that error.
