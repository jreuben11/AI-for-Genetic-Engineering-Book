# Chapter 139 - Flow Matching and Alternative Formulations

- [Flow matching as a reformulation of diffusion](#flow-matching-as-a-reformulation-of-diffusion)
- [Riemannian flow matching on SE(3)](#riemannian-flow-matching-on-se3)
- [Scaling: Proteina](#scaling-proteina)
- [Discrete generative models over sequence](#discrete-generative-models-over-sequence)
- [Choosing a formulation](#choosing-a-formulation)

## Flow matching as a reformulation of diffusion

Diffusion learns to reverse a fixed noising process by score matching. Flow matching learns a velocity field that transports a simple prior to the data distribution along a prescribed probability path. Given a conditional path $p_t(x \mid x_1)$ interpolating from noise at $t=0$ to a data point $x_1$ at $t=1$, the training objective regresses the model's velocity onto the conditional velocity:

$$\mathcal{L} = \mathbb{E}_{t, x_1, x \sim p_t(\cdot \mid x_1)} \left\| v_\theta(x, t) - u_t(x \mid x_1) \right\|^2$$

Sampling integrates $\dot{x} = v_\theta(x, t)$ from $t=0$ to $t=1$. The practical advantages over DDPM are that the path is chosen rather than derived from a noise schedule, straight-line paths admit far fewer integration steps, and the formulation extends to non-Euclidean domains by replacing the straight line with a geodesic.

The last point is why flow matching displaced diffusion for protein backbones. A backbone is a set of SE(3) frames, and the manifold structure is not optional: rotations live on SO(3) and interpolation must follow geodesics there.

## Riemannian flow matching on SE(3)

FoldFlow (Bose et al., ICLR 2024, arXiv:2310.02391) is a family of SE(3) flow matching models for protein backbone generation. Three variants illustrate the design space: base Riemannian flow matching on SE(3) with geodesic paths; a stochastic variant adding noise to the transport; and an optimal-transport variant that pairs noise samples with data samples to straighten the paths and reduce the integration steps required. FrameFlow (Yim et al., 2023) established the formulation that RFdiffusion2 adopts — Gaussian probability paths for $\mathbb{R}^3$ translations and Riemannian flow matching on SE(3) frames (Ch. 138), which trains stably from random initialisation without self-conditioning or auxiliary losses, both of which RFdiffusion's DDPM formulation required.

```python
import numpy as np

def so3_log(R):
    """Matrix logarithm on SO(3): rotation matrix -> axis-angle vector."""
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    if theta < 1e-6:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return theta / (2 * np.sin(theta)) * w

def so3_exp(w):
    theta = np.linalg.norm(w)
    if theta < 1e-8:
        return np.eye(3)
    k = w / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def se3_geodesic(R0, x0, R1, x1, t):
    """Point at parameter t on the geodesic from (R0,x0) to (R1,x1).
    Rotations interpolate on SO(3); translations interpolate linearly."""
    R_t = R0 @ so3_exp(t * so3_log(R0.T @ R1))
    return R_t, (1 - t) * x0 + t * x1

def se3_conditional_velocity(Rt, xt, R1, x1, t):
    """The regression target u_t(x | x_1): the tangent vector pointing along the
    geodesic toward the data point, in the frame's own tangent space."""
    w = so3_log(Rt.T @ R1) / max(1.0 - t, 1e-3)      # angular velocity, body frame
    v = (x1 - xt) / max(1.0 - t, 1e-3)               # linear velocity
    return w, v
```

Dividing by $(1-t)$ is the source of the numerical trouble in these models: the conditional velocity diverges as $t \to 1$, so the schedule must be truncated or the velocity reparameterised, and the standard fix is to predict $\hat{x}_1$ and derive the velocity from it.

**Few-step generation.** SE(3)-MeanFlow (arXiv:2607.27431) learns an averaged velocity field over intervals rather than the instantaneous field, so sampling takes a handful of steps instead of hundreds while staying on the Lie group. This matters directly for campaign cost (Ch. 136), where generation of $10^4$-$10^5$ backbones is routine.

## Scaling: Proteina

Proteina (Geffner et al., ICLR 2025, arXiv:2503.00710) tests whether scale behaves for protein backbone generation the way it does for images and text. Its architecture is a deliberately **non-equivariant** transformer over C$\alpha$ coordinates with optional AlphaFold-inspired triangle layers, up to five times the parameter count of previous models, trained by flow matching on D21M — over 20 million synthetic structures built by clustering and augmenting existing databases, with about 69.7% carrying CATH fold-class labels.

Dropping equivariance is the notable choice. SE(3)-equivariant architectures guarantee that the model's output transforms correctly under global rotation, which halves the function class the model must learn (the same argument as reverse-complement equivariance in Ch. 118). Proteina instead relies on data augmentation and scale, trading a guaranteed symmetry for an architecture that scales better — the same trade AlphaFold3's diffusion head makes against AlphaFold2's invariant point attention. It generates designable, diverse backbones up to 800 residues, beyond the ~400-residue degradation point of RFdiffusion (Ch. 137).

Two contributions beyond scale. **Hierarchical fold-class conditioning** on the three CATH levels — Class (secondary-structure content), Architecture (overall shape), Topology (detailed fold) — gives graded control from "mostly $\alpha$" down to a specific fold, which is more useful than a binary conditioned/unconditioned switch. And **autoguidance** steers generation using a deliberately degraded copy of the model: the difference between the good and bad models' velocity fields points away from low-quality structures, which requires no classifier and no labels. Classifier-free guidance for backbones is introduced alongside it.

Proteina also proposes distributional metrics — FPSD, fJSD, fS — for comparing generated structure sets against reference sets, addressing a real gap: designability and novelty are per-design properties, and a generator that produces designable but distributionally narrow output scores well on both while being useless for a campaign (Ch. 136).

## Discrete generative models over sequence

Protein and DNA sequences are discrete, so continuous diffusion over relaxed one-hot vectors or embeddings is a mismatch. Three formulations address it directly.

**Linear flow matching on the simplex fails.** Interpolating linearly between a noise point and a one-hot vertex shrinks the support: for $k$ categories and $t > 1/k$, the model posterior $p(x_1 \mid x)$ covers at most $k-1$ vertices, which produces discontinuous vector fields and unstable training. This is a concrete pathology, not a tuning problem.

**Dirichlet flow matching** (Stark et al., arXiv:2402.05841) fixes it by choosing conditional paths that keep full support:

$$p_t(x \mid x_1 = e_i) = \mathrm{Dir}(x; \alpha = \mathbf{1} + t \cdot e_i)$$

At $t = 0$ this is the uniform Dirichlet prior over the simplex; as $t$ grows, mass concentrates toward vertex $e_i$ while the support remains the entire simplex at all times. The velocity field has the form $C(x_i, t)(e_i - x)$, with $C$ fixed by matching probability flux. Training uses cross-entropy on a denoiser predicting $p(x_1 \mid x)$ rather than regressing the velocity directly — which is both better conditioned and gives exactly the quantity needed for guidance.

Guidance follows from a linear relationship between the marginal flow and the score. Classifier-free guidance mixes conditional and unconditional flows with a factor $\gamma$; classifier guidance uses gradients from a noisy classifier, with both requiring projection of slightly negative probabilities back onto the simplex by normalisation. Distilled Dirichlet flow matching trains a student to reproduce a multi-step teacher's noise-to-data mapping in one forward pass, giving $O(L)$ speedups over autoregressive generation and 100-1000$\times$ over iterative sampling.

Reported results on DNA design, which is where this formulation is principally used (Ch. 150):

| Task | Metric | Dirichlet FM | Linear FM | Autoregressive | DDSM |
|---|---|---|---|---|---|
| Promoter design (1024 bp) | MSE $\downarrow$ | 0.0269 | 0.0281 | 0.0333 | 0.0334 |
| Enhancer, melanoma | FBD $\downarrow$ | 5.3 | 19.6 | 36.0 | - |
| Enhancer, fly brain | FBD $\downarrow$ | 15.2 | ~15 | 25.2 | - |

Distilled Dirichlet FM reaches MSE 0.0278 on promoter design with a single network evaluation against 100+ for diffusion models, and guided generation drives target class probabilities toward ~100% while keeping FBD low.

**Score-entropy discrete diffusion (SEDD)** (Lou et al., ICML 2024) takes the other route: define the forward process as a continuous-time Markov chain over the discrete state space and learn the ratios of the reverse rates, trained by a score-entropy loss that is the discrete analogue of score matching. No relaxation to a continuous space is involved. SEDD underlies tunable-activity regulatory DNA design (Ch. 150) and the discrete-diffusion formulations used for protein sequence generation.

**Masked generative models.** ESM3's all-rates masking objective (Ch. 131) is a discrete diffusion model in which the forward process is masking and the reverse process is iterative unmasking. Recognising the equivalence is useful: the sampling-schedule literature from diffusion — how many steps, how many tokens per step, what temperature schedule — transfers directly to masked generative protein models.

## Choosing a formulation

| Requirement | Formulation |
|---|---|
| Backbone generation, best-validated | DDPM over frames (RFdiffusion, Ch. 137) |
| Atom-level motifs, stable training from scratch | Riemannian flow matching (RFdiffusion2, Ch. 138) |
| Long chains, fold-class control, scale | Non-equivariant flow matching (Proteina) |
| Few-step sampling at campaign scale | MeanFlow / distilled flows |
| Discrete sequence with guidance | Dirichlet flow matching, SEDD |
| Arbitrary partial conditioning over modalities | Masked generative (ESM3, Ch. 131) |

The convergence worth noting: diffusion, flow matching and masked generative modelling are the same algorithm family viewed through different noising processes, and a result about sampling schedules, guidance or distillation in one of them usually transfers to the others. Treating them as competing paradigms is a misreading; the real choices are the state space (frames, atoms, simplex, tokens), the path (geodesic, Dirichlet, masking), and the step budget.
