# Chapter 525 - Learned Registration

- [Architecture and training](#architecture-and-training)
  - [Diffeomorphic layers](#diffeomorphic-layers)
  - [Architectures](#architectures)
- [Losses and what they teach](#losses-and-what-they-teach)
  - [Contrast-agnostic training](#contrast-agnostic-training)
  - [An experiment on amortization](#an-experiment-on-amortization)
- [Keypoints and correspondence](#keypoints-and-correspondence)
- [Foundation models for registration](#foundation-models-for-registration)
- [Implicit neural fields](#implicit-neural-fields)
- [When learning beats optimization](#when-learning-beats-optimization)
  - [Choosing between them](#choosing-between-them)
- [Consequences for anatomical measurement](#consequences-for-anatomical-measurement)

A classical registration solves an optimization problem from scratch for every pair. A learned method trains a network once to predict the solution, then applies it in a single forward pass. This is amortized optimization: the objective may be the same as in Ch. 522, and what changes is where the computation is spent and what the answer depends on. A classical result depends on the pair and the settings. A learned result also depends on the training distribution, which is the source of both its speed and its characteristic failures.

## Architecture and training

The template established by VoxelMorph (Balakrishnan et al., *IEEE Trans. Med. Imaging* 2019) has three parts: a U-Net that takes the fixed and moving images as two channels, an output field of displacements or velocities, and a differentiable resampler that warps the moving image so that a similarity loss can be back-propagated.

$$
\hat\theta = \arg\min_\theta \; \mathbb{E}_{(F, M)} \Bigl[ \mathcal{D}\bigl(F,\, M \circ \phi_\theta(F, M)\bigr) + \lambda R(\phi_\theta) \Bigr]
$$

No ground-truth deformations are needed, because the loss is the classical objective averaged over a training set.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 64
axis = torch.linspace(-1, 1, N)
GRID = torch.stack(torch.meshgrid(axis, axis, indexing="ij"))[None]          # (y, x) in [-1, 1]


def sample(img, u):
    """img(x + u(x)) for a displacement u of shape (B, 2, N, N) in normalized units."""
    where = (GRID + u).permute(0, 2, 3, 1).flip(-1)                          # grid_sample wants (x, y)
    return F.grid_sample(img, where, align_corners=True, padding_mode="border")


def exp(v, squarings=5):
    """Diffeomorphic layer: scaling and squaring, differentiable throughout."""
    u = v / 2**squarings
    for _ in range(squarings):
        u = u + sample(u, u)
    return u


class RegNet(nn.Module):
    """U-Net from a fixed-moving pair to a half-resolution velocity field."""

    def __init__(self, c=24):
        super().__init__()
        conv = lambda i, o, s=1: nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.LeakyReLU(0.2))
        self.down = nn.ModuleList([conv(2, c, 2), conv(c, 2 * c, 2), conv(2 * c, 2 * c, 2),
                                   conv(2 * c, 2 * c, 2)])
        self.up = nn.ModuleList([conv(4 * c, 2 * c), conv(4 * c, 2 * c), conv(3 * c, 2 * c)])
        self.out = nn.Conv2d(2 * c, 2, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1e-4)                           # start at the identity map
        nn.init.zeros_(self.out.bias)

    def forward(self, fixed, moving):
        h, skips = torch.cat([fixed, moving], 1), []
        for layer in self.down:
            h = layer(h)
            skips.append(h)
        for layer, skip in zip(self.up, skips[-2::-1]):
            h = layer(torch.cat([F.interpolate(h, scale_factor=2), skip], 1))
        return F.interpolate(self.out(h), scale_factor=2, mode="bilinear")


def smoothness(v):
    dy, dx = v[:, :, 1:] - v[:, :, :-1], v[..., 1:] - v[..., :-1]
    return (dy.pow(2).mean() + dx.pow(2).mean()) * N**2 / 4


def soft_dice(p, q):
    return (2 * (p * q).sum((2, 3)) / (p + q).sum((2, 3)))[:, 1:].mean()
```

### Diffeomorphic layers

Predicting a velocity and integrating it by scaling and squaring makes the output an approximate diffeomorphism (Ch. 524), at the cost of a few extra resampling operations. The guarantee is subject to the same discretization limits: a fixed number of squarings can be too few for an unusually large prediction, and upsampling a half-resolution field can introduce folds. An unconstrained displacement network with an ordinary smoothness penalty already gives positive Jacobians at 99.4 to 99.9% of voxels in the VoxelMorph experiments. Training on the segmentation loss alone raised folding to between 10 and 13%.

An alternative is to penalize the failure of the two directions to invert one another. GradICON penalizes the Jacobian of the round trip,

$$
R = \lVert \nabla\bigl( \phi_{AB} \circ \phi_{BA} \bigr) - I \rVert_F^2,
$$

which constrains the pair of maps without preferring small deformations. Tian et al. attribute to this weaker prior their ability to train one network over lung, knee, brain and abdomen with a single set of hyperparameters (arXiv:2403.05780).

### Architectures

Transformer encoders extend the receptive field and reduced error in their original comparisons, as with TransMorph on inter-patient brain MRI (Chen et al., *Med. Image Anal.* 2022). Subsequent evidence credits registration-specific structure over the choice of backbone. The leading entries of the LUMIR challenge share separate encoders for the two images, coarse-to-fine prediction and progressive warping between levels (Chen et al., arXiv:2505.24160). These are the multi-resolution schedule of classical registration, built into the network. A single-pass U-Net has to find large displacements in one step and is the weakest design when motion is large.

## Losses and what they teach

| Loss | Requires | Learns | Characteristic failure |
|---|---|---|---|
| Image similarity plus smoothness | Unlabelled pairs | To approximate the classical optimizer | Fails on a contrast it was not trained on |
| Overlap of label maps | Segmentations at training time | To align labelled structures, whatever the contrast | Correspondence inside and between labels is unconstrained |
| Distance to simulated deformations | Synthetic warps | The deformation model of the simulator | Biased toward simulated motion |
| Keypoint distance | Landmarks or a detector | Alignment at salient points | Interpolation elsewhere |

The network needs label maps only during training. At test time it receives two images, so label supervision is a way of transferring anatomical knowledge into a registration of unlabelled scans.

### Contrast-agnostic training

Images generated from label maps with randomly drawn intensities force a network to ignore contrast, and a label-overlap loss avoids comparing intensities at all. SynthMorph trained this way without any acquired images (Hoffmann et al., *IEEE Trans. Med. Imaging* 2022). The version trained on brain label maps exceeded all classical baselines by at least 2.4 Dice points in every within- and cross-contrast test. The version trained on random shapes, never having seen anatomy, matched the best classical method on every dataset except T1-to-T1, where it was slightly worse.

### An experiment on amortization

The code below creates subjects by deforming a labelled template with known velocities, so the true map between any two is available. One network is trained on image similarity at a fixed contrast, and another on label overlap with random contrasts.

```python
def template():
    """One-hot labels: background, body and three internal structures."""
    y, x = GRID[0]
    ellipse = lambda cy, cx, ry, rx: ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 < 1
    lab = ellipse(0, 0, .75, .65).long()
    inner = ellipse(-.2, .22, .3, .14), ellipse(-.2, -.25, .22, .16), ellipse(.35, 0, .14, .3)
    for k, region in enumerate(inner, 2):
        lab[region] = k
    return F.one_hot(lab, 5).permute(2, 0, 1)[None].float()


def subjects(batch, contrast=None, amplitude=0.09):
    """Deform the template by exp(v) and paint each label with one grey level.
    contrast=None draws five separated levels in random order for every subject."""
    z = amplitude * torch.randn(batch, 2, 5, 5)
    v = F.interpolate(z, (N, N), mode="bicubic", align_corners=True)
    v = v * (1 - GRID[:, :1] ** 4) * (1 - GRID[:, 1:] ** 4)
    seg = sample(template().expand(batch, -1, -1, -1), exp(v))
    grey = (torch.rand(batch, 5).argsort(1) / 4 + 0.1 * torch.randn(batch, 5) if contrast is None
            else torch.tensor(contrast).expand(batch, 5))
    img = (seg * grey[:, :, None, None]).sum(1, keepdim=True)
    return img + 0.03 * torch.randn_like(img), seg, v


def train(contrast, use_labels, smooth, steps, lr):
    torch.manual_seed(0)
    net = RegNet()
    opt = torch.optim.Adam(net.parameters())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps)
    for _ in range(steps):
        fixed, fixed_seg, _ = subjects(12, contrast)
        moving, moving_seg, _ = subjects(12, contrast)
        v = net(fixed, moving)
        u = exp(v)
        data = (1 - soft_dice(fixed_seg, sample(moving_seg, u)) if use_labels
                else 20 * F.mse_loss(sample(moving, u), fixed))
        opt.zero_grad()
        (data + smooth * smoothness(v)).backward()
        opt.step()
        sched.step()
    return net.eval()


def optimize(fixed, moving, start, steps, lr=0.01):
    """Instance optimization: refine a velocity for these pairs on a coarse lattice."""
    c = torch.zeros(len(fixed), 2, 16, 16, requires_grad=True)
    velocity = lambda: start + F.interpolate(c, (N, N), mode="bicubic", align_corners=True)
    opt = torch.optim.Adam([c], lr)
    for _ in range(steps):
        v = velocity()
        loss = 20 * F.mse_loss(sample(moving, exp(v)), fixed) + 0.02 * smoothness(v)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return velocity().detach()
```

Both are compared with instance optimization, in which the same objective is minimized for the test pair, starting from zero or from the network's output.

```python
def score(v, fixed_seg, moving_seg, vf, vm):
    """Dice, and mean error in pixels against the known map exp(-vm) o exp(vf)."""
    u, w = exp(v), exp(vf)
    body = 1 - fixed_seg[:, :1]
    miss = (u - w - sample(exp(-vm), w)).norm(dim=1, keepdim=True) * (N - 1) / 2
    return f"{float(soft_dice(fixed_seg, sample(moving_seg, u))):.2f} / {float((miss * body).sum() / body.sum()):.1f}"


T1, T2 = [0.0, 0.6, 0.1, 0.9, 0.35], [0.0, 0.5, 1.0, 0.2, 0.7]
image_net = train(T1, use_labels=False, smooth=0.02, steps=800, lr=3e-3)
label_net = train(None, use_labels=True, smooth=0.004, steps=2000, lr=2e-3)

tests = {"as trained": (T1, T1, 0.09), "larger warps": (T1, T1, 0.15),
         "new contrast": (T2, T2, 0.09), "mixed": (T1, T2, 0.09)}
table = {}
torch.manual_seed(1)
for contrast_f, contrast_m, amplitude in tests.values():
    f, fs, vf = subjects(48, contrast_f, amplitude)
    m, ms, vm = subjects(48, contrast_m, amplitude)
    zero = torch.zeros(48, 2, N, N)
    with torch.no_grad():
        a, b = image_net(f, m), label_net(f, m)
    fields = {"no registration": zero, "optimization, 200 steps": optimize(f, m, zero, 200),
              "image-loss network": a, "  + 30 steps": optimize(f, m, a, 30),
              "label-loss network": b, "  + 30 steps ": optimize(f, m, b, 30)}
    for name, v in fields.items():
        table.setdefault(name, []).append(score(v, fs, ms, vf, vm))
print(f"{'Dice / error (px)':24s}" + "".join(f"{t:>14s}" for t in tests))
for name, row in table.items():
    print(f"{name:24s}" + "".join(f"{c:>14s}" for c in row))
```

```text
Dice / error (px)           as trained  larger warps  new contrast         mixed
no registration             0.58 / 4.1    0.40 / 6.4    0.59 / 4.0    0.58 / 4.1
optimization, 200 steps     0.89 / 3.2    0.78 / 5.2    0.90 / 2.8    0.22 / 5.1
image-loss network          0.90 / 2.8    0.77 / 4.5    0.78 / 3.1    0.45 / 5.0
  + 30 steps                0.93 / 2.6    0.88 / 4.1    0.91 / 2.7    0.22 / 5.6
label-loss network          0.80 / 5.1    0.56 / 6.3    0.84 / 4.9    0.86 / 5.1
  + 30 steps                0.93 / 4.1    0.79 / 5.6    0.92 / 3.9    0.54 / 5.3
```

Each entry is label overlap, then mean displacement error over the body on a 64-pixel grid. Four behaviours that recur at full scale are visible.

1. **Amortization works in distribution.** One pass of the image network matches 200 optimizer steps on overlap and has lower displacement error, because training on many pairs gives it a better path past local minima.
2. **It degrades off distribution.** Under a changed contrast the network loses 0.12 in overlap while the optimizer, which only ever sees the pair in hand, loses nothing. Larger deformations hurt both.
3. **The combination is best** wherever the image loss is valid. Thirty steps from the image network's output beat both parents. Under mixed contrasts squared error is the wrong loss, and refinement destroys a good starting point.
4. **Label supervision buys overlap and not correspondence.** The label network is the only one to survive mixed contrasts, with overlap of 0.86. On contrasts of either kind its displacement error exceeds that of no registration at all. Moving a boundary onto a boundary leaves free where each point goes along the boundary and inside the region, and this network, weakly regularized, uses that freedom.

The fourth point decides whether a learned method may be used for morphometry. A network that scores well on overlap can produce Jacobian maps and vertex correspondences that contain little information about the subject (Ch. 529).

## Keypoints and correspondence

Dense prediction networks inherit the small capture range of convolution. Detecting corresponding points and solving for the transformation in closed form avoids it:

$$
\hat A = Q \tilde P^{\mathsf T} \bigl( \tilde P \tilde P^{\mathsf T} \bigr)^{-1}
$$

where $\tilde P$ and $Q$ are the matched points in homogeneous and ordinary coordinates. The solution is differentiable, so KeyMorph learns the points end to end, without annotations, from the quality of the resulting alignment (Wang et al., *Med. Image Anal.* 2023). Accuracy was nearly flat over initial rotations up to 180 degrees, where both dense networks and ANTs failed. The same points support an affine or a thin-plate-spline map, and they can be displayed to show what drove an alignment.

Learned correspondence is accordingly well matched to the initialization stage, where Ch. 522 identified the total failures. For landmark-based phenotypes the detected points may themselves be the measurement, subject to the caveats on automated landmarks in Ch. 516.

## Foundation models for registration

A registration foundation model is one network trained across organs and modalities and applied without retraining. uniGradICON was trained on four datasets of lung, knee, brain and abdomen (arXiv:2403.05780). Its own evaluation shows the pattern:

- On data from the training distributions it was close to networks specialized for each task, with Dice of 76.2 against 78.7 for brain and 68.9 against 70.1 for knee.
- With the abdomen withheld from training, abdominal Dice fell from 48.3 to 34.1, still above 25.2 for SyN. Instance optimization raised it to 45.3.
- For CT-to-MR abdomen, a pairing absent from training, zero-shot Dice was 50.0 and instance optimization brought it to 66.8, below the challenge's leading specialized entries.

Zero-shot output is a good initialization and an incomplete answer. The authors reach the same conclusion for unseen regions. No published model of this kind covers mouse embryos, zebrafish or skulls as training domains with comparable depth, so applications to those specimens are out of distribution until tested.

## Implicit neural fields

A coordinate network represents the deformation of one pair as a function $u_\theta(x)$, queried at any point and differentiated analytically (Wolterink et al., MIDL 2022). There is no training set. It is instance optimization with a different parametrization, and it competes with splines and dense grids instead of with VoxelMorph.

Liu et al. isolated the effect of the parametrization (arXiv:2608.16146). On brain MRI, optimizing B-spline control points directly matched or slightly exceeded predicting them with a neural field, so the spline had supplied most of the benefit. On lung CT, where motion is large and coherent, the smooth neural field was more robust than single-scale splines. Multi-resolution splines were best on both. Representation capacity did not explain the ranking: single-scale splines could fit the reference lung field when given it directly, and still failed to find it. The implicit prior and the optimization path have to match the deformation.

## When learning beats optimization

Learn2Reg is a recurring challenge with hidden test labels. Results are specific to the task named.

| Evidence | Finding |
|---|---|
| Learn2Reg 2020 to 2021, six tasks (Hering et al., *IEEE Trans. Med. Imaging* 2023) | No single approach was best. All three top-ranked methods combined learning with optimization. Label supervision mainly helped inter-subject tasks. A conventional method, corrField, was best on lung CT and on ultrasound to MRI |
| Learn2Reg 2024 (Hansen et al., *MELBA* 2025) | Learning led on LUMIR, with several thousand T1 brain scans. A conventional method, NiftyReg, was best on pre-operative to intra-operative brain (ReMIND2Reg), and an optimization-based entry won on microscopy (COMULISglobe) |
| LUMIR, inter-subject T1 brain MRI (Chen et al., arXiv:2505.24160) | Best network Dice 0.785; tuned greedy optimizer 0.752; VoxelMorph 0.714; ANTs SyN 0.703 |
| Learn2Breath 2026, lung CT with a shift from one cohort to another (Liu et al., arXiv:2612.28421) | A GPU implementation of classical multi-resolution B-splines, using intensities alone, placed second of 16 teams |

The controlled comparison by Jena et al. explains much of the pattern (NeurIPS 2024). Without labels, networks were no better than well-tuned classical methods on OASIS brain MRI, and the overlap achieved by any intensity method tracked the mutual information between intensities and labels, which no architecture can raise. With labels, networks were clearly better in distribution, and the advantage did not carry over to four other brain datasets. The same study found that classical baselines had been under-reported, with ANTs reaching 0.787 when rerun against 0.68 to 0.75 in earlier papers.

Generalization to new contrast is disputed. The LUMIR organizers report zero-shot performance on other contrasts and on macaque brains, conditional on consistent preprocessing. An independent re-evaluation of a leading network found parity with optimization on T1 and macaque, and large losses on T2 (Dice 0.552 against 0.796 for a greedy optimizer), at high resolution and under a different labelling protocol (Jena et al., arXiv:2512.15505). The two groups used different preprocessing, which is itself the sensitivity in question.

Speed no longer separates the approaches. With both on a GPU, Learn2Reg found virtually no difference in computation time, and GPU optimizers finish a brain pair in seconds (Ch. 524).

### Choosing between them

Learning is favoured when many scans of the same type will be registered, when labels encode a correspondence that intensities do not, and when the test data match the training data. Optimization is favoured for small or unusual cohorts, new contrasts, non-human species, and any deformation larger than the training range. The default for a mixed programme is a network for initialization followed by instance optimization with a loss valid for the pair at hand.

## Consequences for anatomical measurement

- **Shrinkage toward the training population:** A network trained on wild-type anatomy has learned which deformations are common. A mutant outside that range is under-registered, and its measured difference is reduced exactly where the effect is largest. Residual error after registration should be compared between genotypes.
- **Confounding by training labels:** If labels came from an automated segmenter, the network reproduces that segmenter's biases, and evaluating it with the same labels is circular. Liu et al. raised OASIS validation Dice from 0.80 to 0.94 by giving an optimizer the reference labels, and topped the public leaderboard with a field they present as an example of circular validation.
- **Reproducibility:** The weights are part of the method. A cohort processed with two versions of a network has a batch effect, as it would with two scanners (Ch. 529).
- **Silent failure:** A network always returns a plausible smooth field. An optimizer that fails leaves a high residual, and the same residual has to be computed and checked for a network.

A minimal acceptance test before a learned method is used on a cohort is its error on landmarks in specimens from that cohort, including the most extreme phenotypes, against a classical baseline tuned with equal effort.
