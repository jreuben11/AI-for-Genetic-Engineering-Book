# Chapter 549 - Camera Traps and Wildlife Detection

- [Detection before classification](#detection-before-classification)
- [Setting the empty-frame threshold](#setting-the-empty-frame-threshold)
- [Places the model has not seen](#places-the-model-has-not-seen)
- [When classifier error matters downstream](#when-classifier-error-matters-downstream)
- [From detections to density](#from-detections-to-density)
- [Automating the last measurements](#automating-the-last-measurements)

A camera trap is a passive infrared sensor wired to a camera. It fires when something warmer or cooler than the background crosses a detection zone, so its output is a sample of events filtered by body size, speed, temperature contrast and distance before any image exists. Computer vision has largely removed the cost of finding animals in the resulting images and has greatly reduced the cost of naming them. It has not changed what the trigger missed, and the density estimators that use the images depend heavily on exactly that.

## Detection before classification

Most camera-trap frames contain no animal. Vegetation moving in the sun fires the sensor, and in one Ontario programme only 12,530 of 193,226 images held wildlife or people (Martin and DeWitt, 2025, Ontario Ministry of Natural Resources Technical Report TR-66). The remaining distribution is long-tailed: at a typical camera in the StreamTrap benchmark the two commonest classes account for about 71% of images, while the two rarest average about 49 images (arXiv:2603.20509).

The architecture that copes with both facts is a two-stage pipeline. A class-agnostic detector finds animals, people and vehicles; a classifier then names the crop. MegaDetector (Beery, Morris and Yang, arXiv:1907.06772) is the standard first stage. Detection generalizes better than classification because "animal against background" is a concept shared across continents, whereas a species label depends on which confusable species are present. Cropping also removes the background, which for a fixed camera is the strongest shortcut available. On a very large long-tailed dataset, adding the detection stage raised macro-average F1 by about 25% over whole-image classification (Gadot et al., *IET Comput. Vis.* 2024, 10.1049/cvi2.12318).

SpeciesNet, from the same group, is the current general-purpose second stage: an EfficientNetV2-M trained on more than 65 million images with over 2,000 output labels, including higher taxa and non-animal classes. Two design features matter more than the backbone. A geofence demotes species that do not occur in the stated country, and a taxonomic rollup moves an uncertain prediction to the first ancestor with adequate confidence, so the system can answer "Felidae" instead of guessing. An analyst has to decide in advance how such partial labels enter the ecological model, because discarding them removes the hard images, which are disproportionately the small, distant and nocturnal ones.

## Setting the empty-frame threshold

The detector's threshold trades review hours against missed animals, and the useful unit for the decision is the event. A passing animal usually triggers a burst, so a miss in one frame is recovered if any neighbouring frame is kept.

The Ontario evaluation quantifies this for MegaDetector v5a. A threshold of 0.005 removed 38% of images at a cost of 1.4% of occupied ones. Raising it to 0.67 missed 1,742 wildlife images when frames were judged separately, but only 104 (0.8%) when each detection rescued its event, while removing 83% of the workload. Performance was uneven: one camera had an area under the ROC curve of 0.58, and images labelled "unknown mammal" were missed 32% of the time. An average miss rate therefore hides both sites and species for which the pipeline is unusable.

```python
import numpy as np


def group_events(camera, t_sec, gap=60):
    """Event id per image: a new event starts on a new camera or after `gap` s."""
    order = np.lexsort((t_sec, camera))
    c, t = camera[order], t_sec[order]
    new = np.r_[True, (c[1:] != c[:-1]) | (np.diff(t) > gap)]
    ev = np.empty(len(c), int)
    ev[order] = np.cumsum(new) - 1
    return ev


def threshold_table(conf, occupied, event, grid):
    """Workload removed and occupied images lost, by frame and by event."""
    ev_max = np.full(event.max() + 1, -np.inf)
    np.maximum.at(ev_max, event, conf)
    rows = []
    for th in grid:
        keep_f, keep_e = conf >= th, ev_max[event] >= th
        rows.append((th, 1 - keep_f.mean(), (occupied & ~keep_f).sum() / occupied.sum(),
                     1 - keep_e.mean(), (occupied & ~keep_e).sum() / occupied.sum()))
    return np.array(rows)


def audit_discards(n_discarded, n_checked, n_found, draws=20_000, seed=0):
    """Animals lost in the discarded pile, from a random sample of it."""
    r = np.random.default_rng(seed)
    rate = r.beta(n_found + 0.5, n_checked - n_found + 0.5, draws)
    return np.quantile(rate * n_discarded, [0.5, 0.025, 0.975]).round()


rng = np.random.default_rng(0)
n_ev = 4000
occ_ev = rng.random(n_ev) < 0.12
size = rng.integers(3, 9, n_ev)
event_true = np.repeat(np.arange(n_ev), size)
occupied = occ_ev[event_true]
hard = np.repeat(rng.normal(0, 0.8, n_ev), size)          # shared per event
logit = np.where(occupied, 1.8, -3.2) + hard + rng.normal(0, 1.4, len(hard))
conf = 1 / (1 + np.exp(-logit))
t = np.repeat(np.cumsum(rng.integers(300, 4000, n_ev)), size) + \
    np.concatenate([np.arange(s) * 2 for s in size])
ev = group_events(np.zeros(len(t), int), t)
print("  thr  frame:removed lost  event:removed lost")
for r in threshold_table(conf, occupied, ev, [0.1, 0.3, 0.6]):
    print("%5.2f        %.2f %.3f        %.2f %.3f" % tuple(r))
print("animals in discards:", audit_discards(20_000, 500, 1))
```

The audit function is the part most often omitted. A threshold chosen on one dataset does not carry its error rate to another, so every deployment needs a random sample of what it threw away, stratified by camera. A sample of 500 with one animal found still allows a loss of well over a hundred in 20,000 frames.

## Places the model has not seen

Beery, Van Horn and Perona (ECCV 2018) established the central result with images from twenty cameras: models that do well at locations they were trained on generalize poorly to new ones, and classification suffers more than detection. The background at a fixed camera is constant, species occur at characteristic cameras, and a network trained on both learns the correlation. A random split over images measures recall of locations. The split must be by location, and preferably by region and year as well (Ch. 14, Ch. 476).

The effect persists in recent models. A comparison across African savannas trained on Serengeti images found that a supervised BEiTv2 classifier fell from 83.6% accuracy at home to 28.1% in the Kgalagadi and 45.2% in Kruger, while nearest-neighbour retrieval over frozen DINOv2 features held at 77.4% and 75.0%. The Kgalagadi test set held 146 images, so those figures are imprecise (2026, bioRxiv 10.64898/2026.06.24.734283). The ordering agrees with experience elsewhere: features from a general model travel, and a decision boundary fitted at one site does not.

Time shifts the distribution as well as place. StreamTrap follows 546 cameras in 30-day intervals and asks a model to predict the next interval after adapting to the previous ones. The zero-shot baseline, BioCLIP 2 given the list of species expected at the site, exceeded 90% balanced accuracy at 161 cameras and fell between 50% and 80% at 162, with no reliable way to tell which in advance. Naive accumulated fine-tuning on a 20-camera subset made matters worse, from 75.8% to 53.2%, because a month of images from one camera is dominated by two species. Low-rank adaptation with a class-balanced softmax reversed that, reaching 82.2%. Deciding when adaptation would help was close to guesswork. Fine-tuning on local data is therefore a step that needs its own held-out interval, and it can do harm.

Some of the shift can be corrected without retraining. If only class frequencies differ between training and deployment, the posterior can be reweighted by the new prior, which expectation–maximization estimates from unlabelled deployment images.

```python
def adapt_prior(P, train_prior, iters=200):
    """Saerens EM: deployment class prior from unlabelled posteriors P (n, K),
    assuming p(image | class) is unchanged between training and deployment."""
    prior = train_prior.copy()
    for _ in range(iters):
        Q = P * (prior / train_prior)
        Q /= Q.sum(1, keepdims=True)
        prior = Q.mean(0)
    return prior, Q


K, train_prior = 5, np.full(5, 0.2)
site_prior = np.array([0.70, 0.20, 0.07, 0.02, 0.01])
y = rng.choice(K, 6000, p=site_prior)
z = rng.normal(0, 1, (6000, K)); z[np.arange(6000), y] += 1.6
lik = np.exp(1.6 * z)                                    # calibrated by design
P = lik * train_prior; P /= P.sum(1, keepdims=True)
prior, Q = adapt_prior(P, train_prior)
print("site prior est", prior.round(2),
      "| accuracy %.2f -> %.2f" % ((P.argmax(1) == y).mean(), (Q.argmax(1) == y).mean()),
      "| recall of rarest %.2f -> %.2f" % ((P.argmax(1) == 4)[y == 4].mean(),
                                           (Q.argmax(1) == 4)[y == 4].mean()))
```

The last figure is the caveat. Prior adaptation raises accuracy by predicting common species more often, and rare species, usually the reason for the survey, lose recall. For those the adapted posterior should set review priority rather than the final label.

## When classifier error matters downstream

Label accuracy is an intermediate quantity. The question is whether errors change the ecological result, and the evidence is that they often do not, with consistent exceptions.

Pantazis et al. (arXiv:2408.14348) degraded training data for models applied to a Kenyan and a Nepali survey and recomputed the ecology. Network architecture and depth made no difference to the metrics. Species richness and activity patterns tolerated about 10% label noise, and activity patterns tolerated halving the training set. Occupancy responses for common species survived severe degradation, while those for uncommon or visually similar species did not, and one, the nilgai, was never recovered correctly. A 2026 comparison in Washington, Glacier National Park and the Maya Biosphere Reserve reported that fully automated labels and expert labels led to matching conclusions in roughly 85–90% of cases on occupancy and its covariates, again with divergence concentrated in rare and easily confused species (*J. Appl. Ecol.* 2026, 10.1111/1365-2664.70370; figures from the institutional release).

The mechanism is asymmetry in counts. A 2% error from impala into bushbuck is invisible to the impala estimate and can outnumber the real bushbuck. Precision for a rare class depends on the abundance of the classes it is confused with, so it has to be measured at each site rather than quoted from a paper.

Human review is therefore best aimed at classes and sites. All predictions of rare and target species are checked, because they are few; common species are checked by random sample to estimate an error rate; site–visit combinations that would change an occupancy history are checked first. Selecting images by expected information about the ecological parameters formalizes this, and in the camera-trap experiments of ACORN (Haucke et al., arXiv:2609.25657) needed a median of 50 reviews where highest-score-first needed 125 to reach the same occupancy agreement. A reviewer shown a suggested species may also be anchored by it, so part of the audit has to be done blind.

## From detections to density

Encounter rate is not abundance. A camera records more events if there are more animals, if they move faster, or if its detection zone is larger, and all three vary with species, season and vegetation. Individual recognition, where coats allow it, turns the problem into capture–recapture (Ch. 550). For everything else the estimators model how animals meet a sector-shaped zone of radius *r* and angle *θ*.

**Random encounter model** (Rowcliffe et al., *J. Appl. Ecol.* 2008, 45:1228) treats animals as particles in an ideal gas and corrects the encounter rate for speed:

D = (Y / H) · π / (v r (2 + θ))

with *Y* encounters in *H* camera-days and *v* the mean distance travelled per day, including rest. Speed has to come from elsewhere, usually telemetry or in-frame speed and an activity level.

**Random encounter and staying time** (Nakashima et al., *J. Appl. Ecol.* 2018, 55:735) replaces speed with time spent in the zone. If *T* is mean staying time and *s* the zone's area, then D = Y T / (s H). Faster animals produce more encounters and proportionally shorter ones, so speed cancels.

**Camera-trap distance sampling** (Howe et al., *Methods Ecol. Evol.* 2017, 8:1558) counts animals at fixed snapshot moments and models the fall in detection with distance, which relaxes perfect detection within the zone at the price of measuring distances.

Calenge (*Peer Community J.* 2026, 6:e45) shows that under perfect detection and ideal-gas movement these estimators are algebraically related: time in front of the camera is encounters multiplied by staying time, and distance sampling counts the same time in snapshot-sized pieces. They differ in which assumption they put at risk.

```python
def simulate(D, v, days, grid=14, r=0.01, theta=0.7, box=2.0, dt=10 / 86400,
             turn=0.1, p_trigger=1.0, seed=0):
    """D animals per km^2 in correlated random walks on a torus, seen by a
    grid x grid array of randomly oriented sector cameras (r, box in km, v in
    km/day). Returns encounters, summed time in view (days) and camera-days."""
    rng = np.random.default_rng(seed)
    n, step = int(D * box ** 2), box / grid
    pos, head = rng.uniform(0, box, (n, 2)), rng.uniform(0, 2 * np.pi, n)
    face = rng.uniform(-np.pi, np.pi, (grid, grid))
    at = np.full(n, -1)                       # camera each animal stands before
    seen = np.zeros(n, bool)
    Y, time_in = 0, 0.0
    for _ in range(int(days / dt)):
        head += rng.normal(0, turn, n)
        pos = (pos + v * dt * np.c_[np.cos(head), np.sin(head)]) % box
        cell = np.rint(pos / step).astype(int)      # nearest camera on the grid
        dx, dy = (pos - cell * step).T
        i, j = (cell % grid).T
        off = np.arctan2(dy, dx) - face[i, j]
        off = np.abs((off + np.pi) % (2 * np.pi) - np.pi)
        now = np.where((dx * dx + dy * dy < r * r) & (off < theta / 2),
                       i * grid + j, -1)
        entry = (now >= 0) & (now != at)
        seen = np.where(entry, rng.random(n) < p_trigger, seen & (now >= 0))
        Y += (entry & seen).sum()
        time_in += seen.sum() * dt
        at = now
    return Y, time_in, grid * grid * days


def rem(Y, H, v, r, theta):
    return Y / H * np.pi / (v * r * (2 + theta))


def rest(time_in, H, r, theta):
    return time_in / (H * r * r * theta / 2)


for label, v, p in [("slow", 4.0, 1.0), ("fast", 8.0, 1.0), ("fast, 60% triggered", 8.0, 0.6)]:
    Y, T, H = simulate(D=30, v=v, days=10, p_trigger=p, seed=2)
    print(f"{label:20s} events/day {Y / H:.2f} | REM {rem(Y, H, v, .01, .7):.0f} | "
          f"REM with v=4 {rem(Y, H, 4.0, .01, .7):.0f} | "
          f"REST {rest(T, H, .01, .7):.0f} | truth 30")
```

Doubling speed doubles the raw rate at constant density, REM recovers the truth only when given the right speed, and REST does not need it. Missed triggers bias both downward in proportion.

Field evidence matches the simulation. Palencia et al. (*J. Appl. Ecol.* 2021, 58:1583) applied all three methods to six ungulate and fox populations. Estimates were strongly correlated between methods, and the random encounter model did not differ from independent line-transect or drive counts. The other two fell significantly below a wild boar drive count, which the authors trace partly to cameras that stalled after the first photographs and so lost time in view. Mean coefficients of variation were 0.28 to 0.42, dominated by variation between cameras, and roughly 100 cameras would be needed for a coefficient below 0.20 with the random encounter model. At the other extreme, five unmarked estimators applied to an enclosed Guam population of about 116 brown treesnakes all performed poorly, with lure attraction identified as one source of bias (Amburgey et al., *Ecol. Appl.* 2021, 31:e02410).

Those estimators need random placement relative to movement. Cameras on trails record far more animals and break the encounter model, so designs optimized for images are unsuited to density.

## Automating the last measurements

Distance sampling needs animal-to-camera distances, and monocular depth estimation can supply them. In a test on 220 videos of chimpanzees in Taï National Park, a depth transformer calibrated with reference footage gave a density of 0.36 per km² against 0.46 from manual distances, and an alternative depth model gave 0.23 (Raynes et al., arXiv:2601.22917). Every configuration overestimated distance, which inflates the fitted detection function and so lowers density. The detector also missed 37% of the animals that human annotators found in dense forest. The manual estimate's own interval was wide enough to contain the best automated one, so this supports feasibility and does not show equivalence.

The example is typical of the field's present state. Each component is good enough to use, errors are directional rather than random, and they compound in the final estimate. A pipeline should therefore be validated as a whole, on a population whose density is known by another method, and its uncertainty should come from resampling cameras, since the camera is the unit of replication however many million images it produced.
