# Appendix A - Mathematical Background

- [Probability and information theory](#probability-and-information-theory)
  - [Densities, exponential families, and natural parameters](#densities-exponential-families-and-natural-parameters)
  - [Divergences](#divergences)
  - [Entropy and mutual information](#entropy-and-mutual-information)
  - [Concentration](#concentration)
  - [Fisher information, the score, and natural gradient](#fisher-information-the-score-and-natural-gradient)
  - [Multiple testing and the false discovery rate](#multiple-testing-and-the-false-discovery-rate)
  - [Count and compositional data](#count-and-compositional-data)
- [Optimization](#optimization)
  - [Convexity and rates](#convexity-and-rates)
  - [Constrained optimization and duality](#constrained-optimization-and-duality)
  - [Discrete selection and submodularity](#discrete-selection-and-submodularity)
  - [Gaussian processes and Bayesian optimization](#gaussian-processes-and-bayesian-optimization)
  - [Expectation-maximization](#expectation-maximization)
- [Geometric deep learning on SE(3)](#geometric-deep-learning-on-se3)
  - [Groups, equivariance, and why it is the right constraint](#groups-equivariance-and-why-it-is-the-right-constraint)
  - [SO(3), SE(3), and their algebras](#so3-se3-and-their-algebras)
  - [Haar measure and the isotropic Gaussian on SO(3)](#haar-measure-and-the-isotropic-gaussian-on-so3)
  - [Irreducible representations and tensor-product networks](#irreducible-representations-and-tensor-product-networks)
  - [Riemannian essentials](#riemannian-essentials)
- [Diffusion and flow matching](#diffusion-and-flow-matching)
  - [Forward process and the reverse-time SDE](#forward-process-and-the-reverse-time-sde)
  - [Denoising score matching](#denoising-score-matching)
  - [Guidance](#guidance)
  - [Flow matching](#flow-matching)
  - [Discrete state spaces](#discrete-state-spaces)
- [Coalescent theory](#coalescent-theory)
  - [Kingman's coalescent](#kingmans-coalescent)
  - [Mutations and the site-frequency spectrum](#mutations-and-the-site-frequency-spectrum)
  - [Variable population size, structure, and recombination](#variable-population-size-structure-and-recombination)
- [Statistical mechanics and free-energy estimators](#statistical-mechanics-and-free-energy-estimators)
  - [Ensembles and free energy](#ensembles-and-free-energy)
  - [Perturbation, integration, and the two-sided estimators](#perturbation-integration-and-the-two-sided-estimators)
  - [Fluctuation theorems](#fluctuation-theorems)
  - [Enhanced sampling](#enhanced-sampling)
  - [Change of variables and generative sampling](#change-of-variables-and-generative-sampling)
- [Markov state model theory](#markov-state-model-theory)
  - [Transfer operator and timescales](#transfer-operator-and-timescales)
  - [The variational principle and TICA](#the-variational-principle-and-tica)
  - [Coarse-graining and kinetics](#coarse-graining-and-kinetics)

Notation is shared across the book: $x$ for a state or sample, $\theta$ for model parameters, $p_\theta$ for a parametric density, $\beta = 1/k_\mathrm{B}T$ for inverse temperature, $\mathbb{E}_p[\cdot]$ for expectation under $p$. Vectors are column vectors. $\|\cdot\|$ without a subscript is the Euclidean norm.

## Probability and information theory

### Densities, exponential families, and natural parameters

A probability measure $P$ on $\mathcal{X}$ has density $p = \mathrm{d}P/\mathrm{d}\mu$ with respect to a base measure $\mu$ — Lebesgue on $\mathbb{R}^d$, counting measure on a discrete alphabet. The distinction matters in two places in this book: differential entropy is not invariant under reparameterization because the base measure is not, and a change of variables in a normalizing flow or a Boltzmann generator carries a Jacobian determinant for the same reason.

An **exponential family** writes

$$p_\eta(x) = h(x)\exp\!\big(\langle \eta, T(x)\rangle - A(\eta)\big), \qquad A(\eta) = \log \int h(x)\, e^{\langle \eta, T(x)\rangle}\,\mathrm{d}\mu(x)$$

with natural parameter $\eta$, sufficient statistic $T$, and log-partition function $A$. $A$ is convex, and its derivatives generate cumulants:

$$\nabla_\eta A(\eta) = \mathbb{E}_{p_\eta}[T(x)], \qquad \nabla^2_\eta A(\eta) = \operatorname{Cov}_{p_\eta}[T(x)]$$

Two consequences are used repeatedly. First, maximum likelihood in an exponential family is moment matching: the gradient of the log-likelihood is $T(x_{\text{obs}}) - \mathbb{E}_{p_\eta}[T]$, zero exactly when model and empirical sufficient statistics agree. This is the structure of Potts-model fitting for MSA couplings (Ch. 128) and of contrastive-divergence training for energy-based models. Second, the covariance of $T$ is the Fisher information in natural coordinates, which is why fitting such models is ill-conditioned whenever sufficient statistics are strongly correlated — adjacent columns in an alignment, for instance.

The Boltzmann distribution $p(x) \propto e^{-\beta U(x)}$ is an exponential family in $\beta$ with $T = -U$ and $A(\beta) = \log Z(\beta)$, which is the identity underlying thermodynamic integration below.

### Divergences

For densities $p, q$ with respect to a common base measure, the **Kullback-Leibler divergence** is

$$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\!\left[\log \frac{p(x)}{q(x)}\right] \ge 0$$

with equality iff $p = q$ $\mu$-almost everywhere. Non-negativity (Gibbs' inequality) follows from Jensen applied to $-\log$. KL is not symmetric and not a metric. The asymmetry has a concrete modelling consequence: $D_{\mathrm{KL}}(p_{\text{data}}\|p_\theta)$, the maximum-likelihood objective, penalizes assigning low model density where data exist, and so produces mass-covering fits; $D_{\mathrm{KL}}(p_\theta\|p_{\text{data}})$, the variational objective, penalizes putting mass where the target has none, and so produces mode-seeking fits. A generative protein model trained by likelihood will cover the sequence space of a family at the cost of generating implausible intermediates; one trained by a reverse-KL objective will concentrate.

The chain rule $D_{\mathrm{KL}}(p(x,y)\|q(x,y)) = D_{\mathrm{KL}}(p(x)\|q(x)) + \mathbb{E}_{p(x)}D_{\mathrm{KL}}(p(y|x)\|q(y|x))$ gives the decomposition used to derive both the diffusion ELBO and the variational bound on transfer-operator eigenvalues.

The **evidence lower bound** follows from one application: for latent-variable $p_\theta(x) = \int p_\theta(x,z)\,\mathrm{d}z$ and any $q(z|x)$,

$$\log p_\theta(x) = \underbrace{\mathbb{E}_{q}\!\left[\log \frac{p_\theta(x,z)}{q(z|x)}\right]}_{\text{ELBO}} + D_{\mathrm{KL}}\big(q(z|x)\,\|\,p_\theta(z|x)\big)$$

so the bound is tight exactly when the variational posterior is the true posterior, and the gap is the posterior approximation error — not a modelling error of $p_\theta$.

KL belongs to the **$f$-divergence** family $D_f(p\|q) = \mathbb{E}_q[f(p/q)]$ for convex $f$ with $f(1)=0$: $f(t) = t\log t$ gives KL, $f(t) = \tfrac12|t-1|$ total variation, $f(t)=(\sqrt t - 1)^2$ squared Hellinger. **Pinsker's inequality** $\|p-q\|_{\mathrm{TV}} \le \sqrt{\tfrac12 D_{\mathrm{KL}}(p\|q)}$ converts a KL bound into a bound on any bounded test statistic, which is how a trained model's likelihood gap bounds its worst-case error on a downstream classification.

The **Wasserstein-2** distance, $W_2^2(p,q) = \inf_{\gamma \in \Pi(p,q)} \mathbb{E}_\gamma\|x-y\|^2$ over couplings, is finite between distributions with disjoint support, unlike KL, and metrizes weak convergence. It is the geometry in which flow matching constructs its paths.

### Entropy and mutual information

Shannon entropy $H(X) = -\sum_x p(x)\log p(x)$; conditional entropy $H(X|Y) = H(X,Y)-H(Y)$; **mutual information**

$$I(X;Y) = D_{\mathrm{KL}}\big(p(x,y)\,\|\,p(x)p(y)\big) = H(X) - H(X|Y)$$

The **data processing inequality** states that for a Markov chain $X \to Y \to Z$, $I(X;Z) \le I(X;Y)$: no deterministic or stochastic post-processing of $Y$ creates information about $X$. A learned embedding cannot carry more information about a label than the input did, which bounds what representation learning can achieve and is the formal reason a benchmark's ceiling is set by its inputs, not its models.

For a DNA sequence logo, the information content at alignment column $j$ is

$$\mathrm{IC}_j = \log_2 4 - H_j = 2 + \sum_{b \in \{A,C,G,T\}} f_{jb}\log_2 f_{jb} \ \text{bits}$$

Estimated from $n$ sequences this is biased upward by approximately $3/(2n\ln 2)$ bits for a four-letter alphabet; the small-sample correction matters whenever a motif is built from tens rather than thousands of sites.

Estimating $I$ from samples in continuous spaces is hard. Variational lower bounds — of which InfoNCE is the one in common use — are bounded above by $\log K$ for $K$ contrastive samples, so a reported "mutual information" from a contrastive objective with a batch of 256 cannot exceed 8 bits regardless of the data. $k$-nearest-neighbour estimators of the Kraskov class have no such ceiling but degrade with dimension.

### Concentration

For independent $X_i \in [a_i,b_i]$ with $S = \sum X_i$, **Hoeffding's inequality** gives $\Pr(|S - \mathbb{E}S| \ge t) \le 2\exp\!\big(-2t^2/\sum (b_i-a_i)^2\big)$. For bounded variables with small variance $\sigma^2$, **Bernstein's inequality** $\Pr(|S-\mathbb{E}S| \ge t) \le 2\exp\!\big(-\tfrac{t^2/2}{\sigma^2 + Mt/3}\big)$ is much tighter; in the regime where benchmark accuracies live, variance-dependent bounds are the ones worth computing. **McDiarmid's inequality** extends Hoeffding to any function of independent variables with bounded coordinate differences, and is the route to generalization bounds for a held-out score.

These bounds assume independence. Biological test sets violate it: homologous sequences, cells from one donor, compounds from one series. The effective sample size is the number of independent clusters, not the number of rows, and a confidence interval computed on rows is too narrow by roughly $\sqrt{n_{\text{rows}}/n_{\text{clusters}}}$ (Ch. 14).

### Fisher information, the score, and natural gradient

The score is $s_\theta(x) = \nabla_\theta \log p_\theta(x)$, with $\mathbb{E}_{p_\theta}[s_\theta] = 0$. The **Fisher information matrix** is $\mathcal{I}(\theta) = \mathbb{E}_{p_\theta}[s_\theta s_\theta^\top] = -\mathbb{E}_{p_\theta}[\nabla^2_\theta \log p_\theta]$. The **Cramér-Rao bound** gives $\operatorname{Cov}(\hat\theta) \succeq \mathcal{I}(\theta)^{-1}$ for unbiased $\hat\theta$. Locally, $D_{\mathrm{KL}}(p_\theta\|p_{\theta+\delta}) = \tfrac12 \delta^\top \mathcal{I}(\theta)\delta + O(\|\delta\|^3)$, so Fisher information is the metric tensor of the statistical manifold and $\mathcal{I}^{-1}\nabla_\theta \mathcal{L}$ is the steepest-descent direction in distribution space rather than parameter space.

Distinct from this is the **Stein score** $\nabla_x \log p(x)$, a gradient in data space, which is the object diffusion models learn. The two are unrelated except by name.

### Multiple testing and the false discovery rate

With $m$ hypotheses and $p$-values $p_{(1)} \le \dots \le p_{(m)}$, the Benjamini-Hochberg procedure rejects $H_{(1)},\dots,H_{(k)}$ for $k = \max\{i : p_{(i)} \le i\alpha/m\}$, controlling FDR at $\alpha \pi_0$ under independence or positive regression dependence, where $\pi_0$ is the true null proportion. Storey's estimator $\hat\pi_0(\lambda) = \#\{p_i > \lambda\}/(m(1-\lambda))$ recovers the lost power by estimating $\pi_0$ directly. Both assume the $p$-values are valid; in differential expression the usual failure is not the correction but the test (Ch. 58).

### Count and compositional data

Sequencing produces counts under a fixed total, so two structures recur. Counts are modelled as **negative binomial**, which arises as a Gamma-Poisson mixture: with $\lambda \sim \mathrm{Gamma}(r, (1-\pi)/\pi)$ and $y|\lambda \sim \mathrm{Poisson}(\lambda)$, the marginal is $\mathrm{NB}(r,\pi)$ with $\operatorname{Var}(y) = \mu + \mu^2/r$. The quadratic term is the biological overdispersion; $r \to \infty$ recovers Poisson, the pure-shot-noise case. Dispersion is the parameter that carries all biological variability in a standard differential-expression model, which is why estimating it from few replicates dominates the error.

Compositions — a vector of proportions on the simplex $\mathbb{S}^{D}$ — have no meaningful Euclidean geometry: the components sum to a constant, so they are necessarily negatively correlated and any correlation computed on them is spurious to an unknown degree. The Aitchison geometry works in log-ratio coordinates. The **centred log-ratio** is

$$\mathrm{clr}(x) = \Big(\log \tfrac{x_1}{g(x)},\dots,\log\tfrac{x_D}{g(x)}\Big), \qquad g(x) = \Big(\textstyle\prod_i x_i\Big)^{1/D}$$

which is isometric to the simplex with the Aitchison metric but maps onto a hyperplane, so the covariance of clr-transformed data is singular by construction. The **isometric log-ratio** uses an orthonormal basis of that hyperplane and gives $D-1$ unconstrained coordinates, at the cost of coordinates that are contrasts between groups of parts rather than single parts. Zeros require a replacement strategy before any log-ratio, and the choice is not innocuous (Ch. 12).

## Optimization

### Convexity and rates

$f$ is $L$-smooth if $\nabla f$ is $L$-Lipschitz, and $\mu$-strongly convex if $f - \tfrac\mu2\|\cdot\|^2$ is convex. Gradient descent with step $1/L$ attains $f(x_k) - f^\star = O(1/k)$ on convex $L$-smooth $f$, $O(1/k^2)$ with Nesterov acceleration, and linear rate $(1-\mu/L)^k$ under strong convexity, where $\kappa = L/\mu$ is the condition number. None of these rates applies to the non-convex objectives of this book, but the conditioning intuition transfers: ill-conditioning, not non-convexity, is what makes most biological models slow to fit.

For stochastic gradients with variance $\sigma^2$, SGD with step $\eta$ converges to a neighbourhood of radius $O(\eta\sigma^2/\mu)$, not to the optimum — the reason a decaying schedule is necessary rather than cosmetic. Adam rescales coordinates by a running second-moment estimate, which fixes per-coordinate scale mismatch (ubiquitous when inputs mix one-hot sequence, continuous coordinates and assay covariates) but does not fix curvature coupling between coordinates. AdamW's decoupling of weight decay from the adaptive denominator matters because $\ell_2$ added to the loss is scaled by $1/\sqrt{\hat v}$ and so penalizes rarely updated parameters least — the opposite of the intent.

### Constrained optimization and duality

For $\min f(x)$ subject to $g_i(x)\le 0$, $h_j(x)=0$, the Lagrangian is $\mathcal{L}(x,\lambda,\nu)=f(x)+\sum\lambda_i g_i(x)+\sum \nu_j h_j(x)$ with $\lambda \ge 0$, and the dual function $d(\lambda,\nu) = \inf_x \mathcal{L}$ is concave regardless of $f$. Weak duality $d \le f^\star$ always holds; strong duality holds for convex problems under Slater's condition. The **KKT conditions** — stationarity, primal and dual feasibility, and complementary slackness $\lambda_i g_i(x)=0$ — are necessary at an optimum under constraint qualification and sufficient in the convex case.

Flux balance analysis is the linear program $\max c^\top v$ subject to $Sv = 0$, $l \le v \le u$ (Ch. 264). Its dual variables are shadow prices: the dual of the mass-balance constraint on a metabolite is the marginal change in objective flux per unit of that metabolite supplied, and the dual of a bound is non-zero only when the bound is active. Complementary slackness is what makes a flux-variability analysis interpretable — a reaction with a non-zero reduced cost is one whose bound is limiting.

### Discrete selection and submodularity

A set function $F:2^V\to\mathbb{R}$ is submodular if $F(A\cup\{v\})-F(A) \ge F(B\cup\{v\})-F(B)$ for $A\subseteq B$: diminishing returns. For monotone submodular $F$ with $F(\emptyset)=0$, greedy selection of $k$ elements achieves $F(S_{\text{greedy}}) \ge (1-1/e)F(S^\star) \approx 0.632\,F(S^\star)$, and no polynomial algorithm does better in general under standard assumptions. Facility-location and entropy objectives are submodular, which licenses greedy batch experimental design (Ch. 455). The library-diversity algorithm of Ch. 156 is MaxMin over max-min dispersion, which is a $1/2$-approximation and not an instance of this bound. Mutual-information objectives are not submodular in general, and greedy carries no guarantee for them.

### Gaussian processes and Bayesian optimization

With prior $f \sim \mathcal{GP}(m, k)$ and Gaussian noise $\sigma_n^2$, the posterior at $X_\star$ given observations $y$ at $X$ is Gaussian with

$$\mu_\star = m_\star + K_{\star X}\big(K_{XX}+\sigma_n^2 I\big)^{-1}(y - m), \qquad \Sigma_\star = K_{\star\star} - K_{\star X}\big(K_{XX}+\sigma_n^2 I\big)^{-1}K_{X\star}$$

at $O(n^3)$ for the factorization. Two acquisition functions have closed forms. With $\gamma = (\mu(x) - f^+ - \xi)/\sigma(x)$ for incumbent $f^+$,

$$\mathrm{EI}(x) = \sigma(x)\big[\gamma\,\Phi(\gamma) + \phi(\gamma)\big], \qquad \mathrm{UCB}(x) = \mu(x) + \sqrt{\beta_t}\,\sigma(x)$$

GP-UCB attains sublinear cumulative regret with $\beta_t$ growing logarithmically, with the rate controlled by the maximum information gain $\gamma_T$ of the kernel. Thompson sampling — draw $\tilde f$ from the posterior, maximize it — parallelizes without modification, which is why it suits batch wet-lab designs where EI requires an explicit penalization to avoid selecting $k$ near-identical points (Ch. 454).

The kernel encodes the assumed geometry of sequence space, and over sequences there is no canonical choice. A GP with a Hamming or substitution-matrix kernel over a protein library is a strong assumption about the fitness landscape (Ch. 135), and the regret guarantees hold with respect to that assumption, not with respect to the protein.

### Expectation-maximization

For latent $z$, EM alternates $q^{(t)}(z) = p_\theta^{(t)}(z|x)$ and $\theta^{(t+1)} = \arg\max_\theta \mathbb{E}_{q^{(t)}}[\log p_\theta(x,z)]$. Each step increases the ELBO and hence the likelihood, by the decomposition above: the E-step closes the KL gap exactly, the M-step raises the bound. EM is the estimator behind mixture deconvolution, HMM fitting by Baum-Welch (Ch. 97's demographic inference, Ch. 46's phasing) and the reversible MSM estimators below.

## Geometric deep learning on SE(3)

### Groups, equivariance, and why it is the right constraint

For a group $G$ acting on input space $\mathcal{X}$ by $\rho_{\mathcal{X}}(g)$ and on output space $\mathcal{Y}$ by $\rho_{\mathcal{Y}}(g)$, a map $f$ is **equivariant** if $f(\rho_{\mathcal{X}}(g)x) = \rho_{\mathcal{Y}}(g) f(x)$ for all $g$, and **invariant** if $\rho_{\mathcal{Y}} = \mathrm{id}$. A predicted energy is invariant; predicted forces, dipoles and coordinate updates are equivariant. Imposing equivariance by construction rather than learning it from augmented data reduces the hypothesis class by the group's dimension and eliminates a source of error that augmentation only ever reduces asymptotically — for molecular potentials, the difference shows up as a systematic violation of conservation when forces come from a non-equivariant head rather than from the gradient of an invariant energy (Ch. 193).

### SO(3), SE(3), and their algebras

$SO(3) = \{R \in \mathbb{R}^{3\times3} : R^\top R = I, \det R = 1\}$ is a compact 3-dimensional Lie group. $SE(3) = SO(3) \ltimes \mathbb{R}^3$ acts on points as $x \mapsto Rx + t$. Its Lie algebra $\mathfrak{so}(3)$ is the skew-symmetric matrices, with the hat map

$$\omega = (\omega_1,\omega_2,\omega_3)^\top \ \longmapsto\ [\omega]_\times = \begin{pmatrix} 0 & -\omega_3 & \omega_2\\ \omega_3 & 0 & -\omega_1 \\ -\omega_2 & \omega_1 & 0\end{pmatrix}$$

The exponential map has the closed form (**Rodrigues' formula**), with $\theta = \|\omega\|$ and $K = [\omega]_\times/\theta$:

$$\exp([\omega]_\times) = I + \sin\theta\, K + (1-\cos\theta)\,K^2$$

and the logarithm inverts it via $\theta = \arccos\!\big((\operatorname{tr}R - 1)/2\big)$, $[\omega]_\times = \tfrac{\theta}{2\sin\theta}(R - R^\top)$, singular at $\theta = 0$ and $\theta = \pi$. The geodesic distance is $d(R_1,R_2) = \|\log(R_1^\top R_2)\|$, which equals the rotation angle relating them. Unit quaternions double-cover $SO(3)$ ($q$ and $-q$ give the same rotation), avoid gimbal lock, and are the parameterization of choice for interpolation; rotation matrices are preferred for network outputs because projecting a predicted $3\times3$ matrix to $SO(3)$ by SVD is differentiable and well-conditioned, whereas normalizing a quaternion is sign-ambiguous.

A protein residue frame is an element of $SE(3)$: a translation for $\mathrm{C}\alpha$ and a rotation built from the $\mathrm{N}$-$\mathrm{C}\alpha$-$\mathrm{C}$ atoms by Gram-Schmidt (Ch. 11). A backbone is a point on $SE(3)^N$, and the product metric $d^2 = \|t_1-t_2\|^2/\sigma_t^2 + \|\log(R_1^\top R_2)\|^2/\sigma_r^2$ requires a choice of length scale relating the two factors — there is no canonical bi-invariant metric on $SE(3)$, and the relative weighting of translation and rotation noise is a modelling decision that every frame-based generative model must make explicitly.

### Haar measure and the isotropic Gaussian on SO(3)

$SO(3)$ is compact, so it carries a unique bi-invariant probability measure (**Haar measure**), under which the rotation angle $\theta$ has density $\tfrac{1-\cos\theta}{\pi}$ on $[0,\pi]$ — uniform rotations are not uniform in angle, and sampling an axis-angle pair with uniform $\theta$ is a common and silent error.

The heat kernel on $SO(3)$, the analogue of the Gaussian, is $\mathcal{IG}_{SO(3)}$, with density in the angle

$$f_\sigma(\theta) = \frac{1-\cos\theta}{\pi}\sum_{\ell=0}^{\infty}(2\ell+1)\,e^{-\ell(\ell+1)\sigma^2/2}\,\frac{\sin\!\big((\ell+\tfrac12)\theta\big)}{\sin(\theta/2)}$$

and a uniformly random axis. This is the perturbation kernel for diffusion on rotations (Ch. 137). In practice it is tabulated: the series converges slowly for small $\sigma$, and implementations precompute a CDF over $\theta$ on a grid of $\sigma$ and sample by inversion, taking the score $\partial_\theta \log f_\sigma$ from the same table.

```python
import numpy as np

def igso3_angle_density(theta, sigma, lmax=500):
    """Density of the rotation angle under IGSO(3) with scale sigma. Returns an
    unnormalised-in-theta density whose integral over [0, pi] is 1 to series accuracy."""
    l = np.arange(lmax + 1)[:, None]
    th = np.atleast_1d(theta)[None, :]
    # (sin((l+1/2)t)/sin(t/2)) is the SO(3) character; limit 2l+1 as t -> 0
    with np.errstate(invalid="ignore", divide="ignore"):
        chi = np.where(np.abs(th) < 1e-8, 2 * l + 1,
                       np.sin((l + 0.5) * th) / np.sin(th / 2))
    series = np.sum((2 * l + 1) * np.exp(-l * (l + 1) * sigma**2 / 2) * chi, axis=0)
    return (1 - np.cos(th[0])) / np.pi * series

def sample_igso3(sigma, n, rng=np.random.default_rng(), grid=4096):
    """Inverse-CDF sampling of the angle, uniform axis, assembled by Rodrigues."""
    th = np.linspace(1e-6, np.pi, grid)
    pdf = igso3_angle_density(th, sigma)
    cdf = np.cumsum(pdf); cdf /= cdf[-1]
    angles = np.interp(rng.random(n), cdf, th)
    axes = rng.normal(size=(n, 3)); axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
    K = K - np.transpose(K, (0, 2, 1))
    a = angles[:, None, None]
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
```

### Irreducible representations and tensor-product networks

Every representation of $SO(3)$ decomposes into irreducibles indexed by degree $\ell = 0,1,2,\dots$ of dimension $2\ell+1$: $\ell=0$ scalars, $\ell=1$ vectors, $\ell=2$ the traceless symmetric tensors. A feature of degree $\ell$ transforms by the Wigner $D$-matrix $D^\ell(g)$. The **spherical harmonics** $Y^\ell_m$ provide the standard basis, and $Y^\ell(\hat r)$ projects a unit direction into degree $\ell$.

Two degree-$\ell$ features combine equivariantly through the **Clebsch-Gordan** decomposition $\ell_1 \otimes \ell_2 = \bigoplus_{\ell=|\ell_1-\ell_2|}^{\ell_1+\ell_2} \ell$, giving the tensor-product layer

$$(u \otimes_{\mathrm{CG}} v)^{\ell}_{m} = \sum_{m_1,m_2} C^{\ell m}_{\ell_1 m_1\,\ell_2 m_2}\, u^{\ell_1}_{m_1} v^{\ell_2}_{m_2}$$

with learnable weights per output path. A message in such a network is $\sum_{j} W(\|r_{ij}\|)\,\big(Y^{\ell}(\hat r_{ij}) \otimes_{\mathrm{CG}} h_j\big)$: radial dependence in learned scalar functions of distance, angular dependence in the harmonics. Cost grows steeply with $\ell_{\max}$, and the practical ceiling in production potentials is $\ell_{\max} \in \{1,2,3\}$ (Ch. 193, Ch. 194).

Three cheaper designs recur. **Invariant message passing** uses only distances and angles as scalar inputs, which is equivariant by construction but provably cannot distinguish certain geometries from distances alone. **Frame-based attention**, as in AlphaFold2's invariant point attention, maps coordinates into each residue's local frame, operates on the resulting invariants, and maps updates back out (Ch. 129). **Vector features** — geometric vector perceptrons and vector neurons — carry $\ell\le1$ features only, with linear maps that act on the channel index and never mix the spatial index, giving equivariance without Clebsch-Gordan machinery at the cost of expressivity above $\ell=1$.

Expressivity is bounded: message-passing networks on geometric graphs are limited by a geometric analogue of the Weisfeiler-Leman test, and there exist pairs of distinct point clouds no such network separates at any depth with $\ell_{\max}$ fixed. Reported failures of potentials on near-degenerate geometries are sometimes this, not undertrained weights.

### Riemannian essentials

For a manifold $\mathcal{M}$ with metric $g$, the exponential map $\exp_x : T_x\mathcal{M}\to\mathcal{M}$ follows the geodesic from $x$ with initial velocity $v$ for unit time, and $\log_x$ inverts it locally. Geodesic interpolation between $x_0$ and $x_1$ is $\gamma(t) = \exp_{x_0}(t\log_{x_0}(x_1))$. The manifolds this book needs are three: $\mathbb{R}^3$ with $\exp_x(v)=x+v$; $SO(3)$ with the maps above; and the flat torus $\mathbb{T}^n = (\mathbb{R}/2\pi\mathbb{Z})^n$ for dihedral angles, where $\exp$ is addition mod $2\pi$ and the Gaussian is replaced by the wrapped normal $\sum_{k\in\mathbb{Z}}\mathcal{N}(\theta; \mu + 2\pi k, \sigma^2)$. Torsion-space generative models and the von Mises distributions used for rotamer sampling live on $\mathbb{T}^n$, and treating an angle as a real number is correct only when $\sigma \ll \pi$.

## Diffusion and flow matching

### Forward process and the reverse-time SDE

Take a forward Itô SDE on $\mathbb{R}^d$ transporting data to noise,

$$\mathrm{d}x = f(x,t)\,\mathrm{d}t + g(t)\,\mathrm{d}w, \qquad t \in [0,T]$$

The variance-preserving (VP) choice $f = -\tfrac12\beta(t)x$, $g=\sqrt{\beta(t)}$ gives the Gaussian perturbation kernel

$$p_{t|0}(x_t|x_0) = \mathcal{N}\big(x_t;\ \alpha_t x_0,\ \sigma_t^2 I\big), \qquad \alpha_t = e^{-\frac12\int_0^t\beta(s)\mathrm{d}s},\ \ \sigma_t^2 = 1-\alpha_t^2$$

The variance-exploding (VE) choice $f=0$, $g = \sqrt{\mathrm{d}\sigma^2(t)/\mathrm{d}t}$ gives $\mathcal{N}(x_0, \sigma^2(t)I)$. Anderson's time-reversal gives the reverse-time SDE

$$\mathrm{d}x = \big[f(x,t) - g(t)^2 \nabla_x \log p_t(x)\big]\mathrm{d}t + g(t)\,\mathrm{d}\bar w$$

and the associated deterministic **probability-flow ODE**, which has the same marginals $p_t$ for all $t$:

$$\frac{\mathrm{d}x}{\mathrm{d}t} = f(x,t) - \tfrac12 g(t)^2 \nabla_x \log p_t(x)$$

The ODE form is what makes exact likelihoods available by the instantaneous change-of-variables formula, and what makes deterministic samplers possible. Everything in generative diffusion therefore reduces to estimating the score $\nabla_x\log p_t(x)$.

### Denoising score matching

The score of the marginal is not directly accessible, but the score of the known perturbation kernel is. **Vincent's identity** states that

$$\mathbb{E}_{p_t(x_t)}\big\|s_\theta(x_t,t) - \nabla_{x_t}\log p_t(x_t)\big\|^2 = \mathbb{E}_{p_0(x_0)}\mathbb{E}_{p_{t|0}(x_t|x_0)}\big\|s_\theta(x_t,t) - \nabla_{x_t}\log p_{t|0}(x_t|x_0)\big\|^2 + C$$

with $C$ independent of $\theta$. The proof expands both squares; the cross terms agree because $\nabla_{x_t} p_t(x_t) = \int p_0(x_0)\nabla_{x_t}p_{t|0}(x_t|x_0)\,\mathrm{d}x_0$, which exchanges the gradient with the integral over $x_0$. For the Gaussian kernel, $\nabla_{x_t}\log p_{t|0} = -(x_t - \alpha_t x_0)/\sigma_t^2 = -\epsilon/\sigma_t$, so the objective becomes noise prediction:

$$\mathcal{L}(\theta) = \mathbb{E}_{t,x_0,\epsilon}\Big[\lambda(t)\,\big\|\epsilon_\theta(\alpha_t x_0 + \sigma_t\epsilon,\ t) - \epsilon\big\|^2\Big], \qquad \epsilon\sim\mathcal{N}(0,I)$$

with $s_\theta = -\epsilon_\theta/\sigma_t$. The weighting $\lambda(t)$ is what distinguishes objectives: $\lambda(t)=g(t)^2$ makes $\mathcal{L}$ an upper bound on the negative log-likelihood (the ELBO weighting); $\lambda(t)=1$, standard in DDPM, upweights high-noise levels relative to the bound and empirically produces better samples. There is no single correct choice, and quoting sample quality and likelihood from differently weighted runs is not comparing like with like.

Equivalent parameterizations predict $x_0$ directly ($\hat x_0 = (x_t - \sigma_t\epsilon_\theta)/\alpha_t$, numerically unstable as $\alpha_t\to 0$) or the velocity $v = \alpha_t\epsilon - \sigma_t x_0$, which is well-conditioned at both ends and is the usual choice for models trained to high noise.

### Guidance

Conditional sampling needs $\nabla_x\log p_t(x|y) = \nabla_x\log p_t(x) + \nabla_x\log p_t(y|x)$. **Classifier guidance** estimates the second term with a classifier trained on noisy inputs. **Classifier-free guidance** trains one network on both conditional and unconditional objectives, dropping $y$ at some rate, and samples with

$$\tilde\epsilon_\theta(x_t,t,y) = (1+w)\,\epsilon_\theta(x_t,t,y) - w\,\epsilon_\theta(x_t,t,\varnothing)$$

For $w>0$ this samples from a distribution proportional to $p_t(x)p_t(y|x)^{1+w}$, which is sharper than the true conditional — guidance strength trades sample fidelity against diversity, and at high $w$ the samples are no longer draws from the conditional distribution at all. In design settings this appears as a drop in sequence or structure diversity at fixed in-silico success rate (Ch. 143).

### Flow matching

Continuous normalizing flows define $\mathrm{d}x/\mathrm{d}t = v_\theta(x,t)$ with the marginals satisfying the continuity equation $\partial_t p_t + \nabla\cdot(p_t v_t) = 0$. Training by likelihood requires simulating the ODE. **Flow matching** avoids this by regressing on a vector field known in closed form.

Fix a probability path $p_t$ with $p_0 = \mathcal{N}(0,I)$ and $p_1 = p_{\text{data}}$, built as a mixture of conditional paths $p_t(x) = \int p_t(x|x_1)q(x_1)\mathrm{d}x_1$, where each $p_t(\cdot|x_1)$ is generated by a known conditional field $u_t(x|x_1)$. The objectives

$$\mathcal{L}_{\mathrm{FM}} = \mathbb{E}_{t,p_t(x)}\|v_\theta(x,t) - u_t(x)\|^2, \qquad \mathcal{L}_{\mathrm{CFM}} = \mathbb{E}_{t,q(x_1),p_t(x|x_1)}\|v_\theta(x,t)-u_t(x|x_1)\|^2$$

have the same gradient in $\theta$, because the marginal field is the conditional field averaged over the posterior, $u_t(x) = \mathbb{E}_{q(x_1|x)}[u_t(x|x_1)]$, and a least-squares regression onto a random target has the same minimizer as regression onto its conditional mean. The second objective is computable: it requires only sampling $t$, a data point, and a point on the conditional path.

The optimal-transport path between $\mathcal{N}(0,I)$ and a data point takes the straight line $x_t = (1-t)x_0 + t x_1$ with constant conditional velocity $u_t(x|x_0,x_1) = x_1 - x_0$, which is the rectified-flow construction. Diffusion with the VP schedule is recovered as a different choice of conditional path, so the two formalisms are instances of one construction, differing in path geometry and in whether sampling uses the SDE or the ODE. The practical consequence is straighter trajectories and fewer integration steps at equal quality (Ch. 139).

**Riemannian flow matching** replaces the straight line with the geodesic $x_t = \exp_{x_0}(t\log_{x_0}(x_1))$ and the velocity with its tangent, which is what makes flow matching directly applicable to frames in $SE(3)$ and torsions on $\mathbb{T}^n$ without the tabulated heat kernels that diffusion on $SO(3)$ requires.

### Discrete state spaces

Sequence generation needs diffusion on a categorical alphabet. Two constructions are in use. **D3PM** defines a forward Markov chain with transition matrices $Q_t$ over the alphabet — uniform, absorbing-mask, or similarity-structured (a BLOSUM-like $Q$ for amino acids) — and learns the reverse chain against an ELBO. The absorbing-mask case, where each token independently becomes `[MASK]` with increasing probability, reduces to a masked language model trained at all masking rates, and its reverse process is iterative unmasking. **Continuous-time Markov chains** replace $Q_t$ with a rate matrix and learn the reverse rates, giving a cleaner continuous-time formulation and exact likelihoods. The choice of $Q$ is a prior on which substitutions are "near", and using a uniform $Q$ on amino acids asserts that every substitution is equally disruptive.

## Coalescent theory

### Kingman's coalescent

Run a neutral Wright-Fisher population of $2N$ haploid copies backwards. With $k \ll \sqrt{2N}$ lineages, the probability that a given pair coalesces per generation is $1/(2N)$, and multiple mergers in one generation have probability $O(N^{-2})$. Measuring time in units of $2N$ generations, the waiting time while $k$ lineages persist is

$$T_k \sim \mathrm{Exp}\!\left(\binom{k}{2}\right), \qquad \mathbb{E}[T_k] = \frac{2}{k(k-1)}$$

and the pair that merges is uniform among the $\binom k2$. The resulting genealogy is **Kingman's $n$-coalescent**. Summing gives, in coalescent units,

$$\mathbb{E}[T_{\mathrm{MRCA}}] = \sum_{k=2}^{n}\frac{2}{k(k-1)} = 2\Big(1-\frac1n\Big), \qquad \mathbb{E}[T_{\mathrm{total}}] = \sum_{k=2}^n k\,\mathbb{E}[T_k] = 2\sum_{i=1}^{n-1}\frac1i$$

Two facts dominate study design. $\mathbb{E}[T_{\mathrm{MRCA}}] \to 2$ (that is, $4N$ generations) as $n$ grows, so sampling more individuals barely deepens the tree; but $\mathbb{E}[T_{\mathrm{total}}]$ grows like $2\ln n$, so more samples do add branch length, and nearly all of it is in the recent, terminal branches. Rare variants are therefore informative about recent demography and common variants about ancient demography, which is the structural reason sample size and allele-frequency spectrum cannot be traded off freely (Ch. 97).

### Mutations and the site-frequency spectrum

Under the infinite-sites model with mutation rate $\mu$ per sequence per generation and $\theta = 4N\mu$, mutations fall on the genealogy as a Poisson process at rate $\theta/2$ per unit branch length. For the number of segregating sites,

$$\mathbb{E}[S] = \frac{\theta}{2}\,\mathbb{E}[T_{\mathrm{total}}] = \theta\sum_{i=1}^{n-1}\frac1i = \theta a_n$$

giving **Watterson's estimator** $\hat\theta_W = S/a_n$. The mean number of pairwise differences $\pi$ estimates the same quantity, $\mathbb{E}[\pi]=\theta$, because $\mathbb{E}[T_2]=1$. The expected count of variants at derived frequency $i/n$ is

$$\mathbb{E}[\xi_i] = \frac{\theta}{i}, \qquad i = 1,\dots,n-1$$

a result that follows from the expected total length of branches subtending exactly $i$ leaves. The folded spectrum, used when the ancestral allele is unknown, is $\eta_i = \xi_i + \xi_{n-i}$ for $i<n/2$.

$\hat\theta_W$ weights all frequencies equally while $\pi$ weights intermediate frequencies; **Tajima's $D \propto \pi - \hat\theta_W$**, normalized by its standard deviation under the null, therefore tests the shape of the spectrum rather than its scale. Negative $D$ indicates an excess of rare variants, produced by population growth or by a recent selective sweep; positive $D$ indicates an excess of intermediate frequencies, produced by population structure or balancing selection. Demography acts genome-wide and selection locally, which is the only reliable way to separate the two, and a single-locus $D$ distinguishes nothing.

### Variable population size, structure, and recombination

A deterministic size history $N(t)$ is absorbed by a time change: with $\tau(t) = \int_0^t \mathrm{d}s/(2N(s))$, the genealogy in $\tau$ is a standard coalescent. Expansions compress recent coalescence (long terminal branches, excess rare variants) and bottlenecks concentrate it (star-like topology). Inference methods built on this are HMMs over the coalescence time of one or a few pairs of haplotypes along the genome, discretized into time intervals; their resolution is bounded by the number of pairwise coalescent events available in each interval, which is why such methods are uninformative about the very recent past from a single diploid, and about the deep past from many (Ch. 97).

With migration, the structured coalescent adds backward migration rates to the lineage state, and lineages can only coalesce when co-located. A single unmodelled population split is indistinguishable in a panmictic model from an ancient bottleneck, which is the identifiability problem behind simulation-based rather than likelihood-based inference in this field (Ch. 98).

Recombination replaces the single tree with an **ancestral recombination graph**: lineages coalesce at rate $\binom k2$ and split at rate $\rho/2$ per lineage, with $\rho = 4Nr$. The full ARG likelihood is intractable, and the sequentially Markov approximations (SMC and SMC′) treat the sequence of local trees along the genome as a Markov chain, which is what makes modern inference and the succinct tree-sequence encoding possible.

Each statement above assumes neutrality, constant mutation rate, no selection at linked sites and random sampling. Background selection reduces local effective population size and mimics a bottleneck in exactly the direction that demographic inference will absorb into $N(t)$; the standard neutral null is the weakest assumption in population-genomic practice, not the mutation model.

## Statistical mechanics and free-energy estimators

### Ensembles and free energy

In the canonical ensemble at inverse temperature $\beta = 1/k_\mathrm{B}T$,

$$p(x) = \frac{e^{-\beta U(x)}}{Z}, \qquad Z = \int e^{-\beta U(x)}\mathrm{d}x, \qquad A = -\beta^{-1}\ln Z$$

with $A$ the Helmholtz free energy. $k_\mathrm{B}T$ at 298.15 K is 0.5925 kcal/mol, so a tenfold change in an equilibrium constant is $\beta^{-1}\ln 10 = 1.36$ kcal/mol: the scale against which every computed binding free energy should be read (Ch. 215, Ch. 222).

Only free-energy *differences* are observable, and they are differences of logarithms of integrals that no simulation evaluates directly. Every method below is a way of estimating $\Delta A = -\beta^{-1}\ln(Z_1/Z_0)$ from samples.

For a coordinate $\xi(x)$, the **potential of mean force** is $W(\xi) = -\beta^{-1}\ln p(\xi) + \text{const}$, where $p(\xi)$ is the marginal density. $W$ is not $U$ restricted to $\xi$: it contains the entropy of all orthogonal degrees of freedom, which is why a PMF computed along a poorly chosen coordinate can be smooth while the true barrier is large and lies in a direction the coordinate does not resolve.

### Perturbation, integration, and the two-sided estimators

**Zwanzig's free-energy perturbation** follows from inserting $e^{-\beta U_0}e^{+\beta U_0}$:

$$\Delta A = -\beta^{-1}\ln\big\langle e^{-\beta\Delta U}\big\rangle_0, \qquad \Delta U = U_1 - U_0$$

The average is dominated by the low-$\Delta U$ tail of the state-0 ensemble — configurations typical of state 1 and rare in state 0. The estimator is consistent but its variance diverges when the ensembles overlap poorly, and it is biased downward at finite sample size in a way that looks like convergence: the running average flattens because the rare configurations that would correct it have not been sampled. One-sided FEP that appears converged is the most common silent failure in alchemical work.

**Thermodynamic integration** parameterizes a path $U_\lambda$ and uses $\partial A/\partial\lambda = \langle \partial U_\lambda/\partial\lambda\rangle_\lambda$, so

$$\Delta A = \int_0^1 \Big\langle \frac{\partial U_\lambda}{\partial\lambda}\Big\rangle_\lambda \mathrm{d}\lambda$$

estimated by quadrature over discrete windows. The integrand diverges for linear scaling of Lennard-Jones interactions as particles appear, which is why soft-core potentials exist; the remaining error is quadrature error, controlled by window spacing in regions of high curvature.

**Bennett's acceptance ratio** uses samples from both end states and is the minimum-variance estimator among those using the two sets of energy differences. With forward work $w^F_i$ measured on $n_F$ samples from state 0, reverse work $w^R_j$ on $n_R$ samples from state 1, $f(z) = 1/(1+e^{z})$ the Fermi function, and $M = \ln(n_F/n_R)$, $\Delta A$ solves

$$\sum_{i=1}^{n_F} f\!\big(\beta(w^F_i - \Delta A) + M\big) \;=\; \sum_{j=1}^{n_R} f\!\big(\beta(w^R_j + \Delta A) - M\big)$$

For equilibrium perturbations $w^F = U_1-U_0$ evaluated on state-0 samples and $w^R = U_0-U_1$ on state-1 samples; for driven non-equilibrium transitions they are the dissipated works, and the same equation applies by the Crooks fluctuation theorem.

**MBAR** generalizes to $K$ states, using every sample in every state's energy function, and is the maximum-likelihood estimator of the free energies given all the data. The dimensionless free energies $f_k = \beta A_k$ solve the self-consistent system

$$f_k = -\ln \sum_{j=1}^{K}\sum_{n=1}^{N_j} \frac{e^{-u_k(x_{jn})}}{\sum_{m=1}^{K} N_m\, e^{f_m - u_m(x_{jn})}}$$

determined up to an additive constant, with $u_k = \beta U_k$. BAR is the $K=2$ case. MBAR also yields an asymptotic covariance matrix for the estimates and an overlap matrix whose off-diagonal entries diagnose which neighbouring windows actually exchange configurations — the single most informative convergence diagnostic in an alchemical calculation (Ch. 222).

```python
import numpy as np

def mbar(u_kn, N_k, tol=1e-10, max_iter=2000):
    """Self-consistent MBAR. u_kn[k, n] = reduced potential of sample n in state k,
    samples concatenated in the same order as N_k. Returns f_k with f_0 = 0."""
    u_kn = np.asarray(u_kn, float); N_k = np.asarray(N_k, float)
    f = np.zeros(len(N_k))
    for _ in range(max_iter):
        log_den = np.logaddexp.reduce(np.log(N_k)[:, None] + f[:, None] - u_kn, axis=0)
        f_new = -np.logaddexp.reduce(-u_kn - log_den, axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            return f_new
        f = f_new
    raise RuntimeError("MBAR did not converge")

def bar(w_f, w_r, beta=1.0, lo=-200.0, hi=200.0, tol=1e-10):
    """Bennett acceptance ratio by bisection on the implicit equation."""
    n_f, n_r = len(w_f), len(w_r); M = np.log(n_f / n_r)
    fermi = lambda z: 1.0 / (1.0 + np.exp(np.clip(z, -700, 700)))
    g = lambda dA: (fermi(beta * (w_f - dA) + M).sum()
                    - fermi(beta * (w_r + dA) - M).sum())
    a, b, ga = lo, hi, g(lo)
    while b - a > tol:
        m = 0.5 * (a + b); gm = g(m)
        if ga * gm <= 0: b = m
        else: a, ga = m, gm
    return 0.5 * (a + b)
```

### Fluctuation theorems

**Jarzynski's equality** states that for transitions driven at any rate from an equilibrium start,

$$\big\langle e^{-\beta W}\big\rangle = e^{-\beta\Delta A}$$

where $W$ is the total work. Jensen's inequality then gives $\langle W\rangle \ge \Delta A$, the second law, with equality only in the quasi-static limit. The equality holds for arbitrarily fast switching, but its estimator has the same tail problem as FEP, worsened by dissipation: the dominant contributions come from the rare trajectories with least dissipated work.

**Crooks' fluctuation theorem** sharpens it to a statement about distributions,

$$\frac{P_F(W)}{P_R(-W)} = e^{\beta(W - \Delta A)}$$

so the forward and reverse work histograms cross at $W=\Delta A$. This provides both a two-sided estimator (BAR, which is its maximum-likelihood solution) and a falsifiable diagnostic: histograms that do not cross, or that cross in two places, indicate insufficient sampling or a hysteretic path, and no amount of further averaging in one direction will fix it.

### Enhanced sampling

**Umbrella sampling** adds a bias $V_i(\xi) = \tfrac12 k(\xi - \xi_i)^2$ per window and recovers the unbiased PMF by reweighting; WHAM and MBAR both solve the resulting estimation problem, MBAR without histogram binning. **Replica exchange** runs replicas at different temperatures or Hamiltonians and swaps configurations with Metropolis probability $\min\{1, e^{\Delta\beta\Delta U}\}$, requiring energy-distribution overlap between neighbours, so the replica count scales as $\sqrt{N_{\text{atoms}}}$ for temperature exchange. **Metadynamics** deposits history-dependent Gaussians along collective variables; in the well-tempered variant the bias converges to $-\tfrac{\gamma-1}{\gamma}W(\xi)$ with bias factor $\gamma$, which makes the free energy recoverable and the asymptotic behaviour controlled.

All three require a collective variable or a temperature ladder chosen in advance. The free energy they return is exact only in the coordinate chosen; orthogonal slow degrees of freedom are not accelerated and their relaxation sets the true convergence time (Ch. 191).

### Change of variables and generative sampling

A diffeomorphism $x = T_\theta(z)$ with base density $q(z)$ induces

$$p_\theta(x) = q\big(T_\theta^{-1}(x)\big)\,\Big|\det \frac{\partial T_\theta^{-1}}{\partial x}\Big|$$

A **Boltzmann generator** trains $T_\theta$ so that $p_\theta \approx p \propto e^{-\beta U}$, and then assigns each sample the importance weight $w(x) = e^{-\beta U(x)}/p_\theta(x)$. Reweighted averages are asymptotically unbiased for the Boltzmann ensemble whatever the quality of $T_\theta$, provided $p_\theta$ covers the support of $p$ — the estimator's variance, reported as effective sample size, is what degrades when the model misses a basin, and a Boltzmann generator that has never visited a metastable state gives a confidently wrong ensemble average with no diagnostic signal in its own loss (Ch. 212).

## Markov state model theory

### Transfer operator and timescales

For a reversible, ergodic dynamics with stationary density $\pi$, the **propagator** at lag time $\tau$ acts on densities as $p_{t+\tau}(y) = \int p_t(x)\,p(y\,|\,x;\tau)\,\mathrm{d}x$. Its spectral decomposition on the $\pi$-weighted space has eigenvalues $1 = \lambda_1 > \lambda_2 \ge \dots$ and eigenfunctions $\psi_i$, with

$$t_i = -\frac{\tau}{\ln \lambda_i}$$

the **implied timescale** of process $i$. $\lambda_1$ corresponds to the stationary distribution; the remaining slow eigenfunctions each describe a transition between metastable sets, and their sign structure identifies which sets. A spectral gap after $m$ eigenvalues means the dynamics is well described by $m$ metastable states on timescales longer than $t_{m+1}$.

Discretizing the state space into $n$ sets and estimating a transition count matrix $C(\tau)$ gives $\hat T(\tau)$ by row normalization, or by a reversibility-constrained maximum likelihood that enforces detailed balance $\pi_i T_{ij} = \pi_j T_{ji}$. Enforcing reversibility is not cosmetic: it guarantees real eigenvalues and a well-defined stationary distribution, both of which the raw count estimator can violate from finite data.

Two properties follow from the construction and both are testable. Implied timescales must be independent of $\tau$ once $\tau$ exceeds the time to equilibrate within states; the standard protocol plots $t_i(\tau)$ and reads off the smallest usable lag from where the curves flatten. And the model must satisfy Chapman-Kolmogorov, $T(k\tau) = T(\tau)^k$, tested by comparing predicted and directly estimated state-to-state probabilities at multiples of the lag. Discretization error enters as a systematic *underestimate* of the slow timescales, because any clustering that splits a metastable basin or merges across a barrier adds apparent fast relaxation; timescales from an MSM are lower bounds (Ch. 207).

### The variational principle and TICA

For any function $f$, the Rayleigh quotient under the propagator is bounded by the true eigenvalue:

$$\hat\lambda[f] = \frac{\langle f, \mathcal{T}(\tau) f\rangle_\pi}{\langle f, f\rangle_\pi} \le \lambda_2 \quad \text{for } f \perp_\pi \mathbb{1}$$

This **variational approach to conformational dynamics** turns the search for slow coordinates into a maximization: expand $f$ in a basis, maximize the quotient, and the result approaches the slow eigenfunctions from below. With a linear basis of molecular features, the solution is the generalized eigenproblem

$$C(\tau)\,u = \lambda\,C(0)\,u$$

where $C(\tau)$ is the time-lagged covariance — **time-lagged independent component analysis**. TICA is therefore not a heuristic preprocessing step but the exact variational solution within the span of the chosen features, which is why TICA coordinates discretize better than PCA coordinates: PCA maximizes variance, TICA maximizes autocorrelation, and it is slowness that defines a metastable state.

The **VAMP** scores extend this to non-reversible dynamics by replacing eigenvalues with singular values of the Koopman operator, giving a cross-validatable model-selection criterion over featurizations, lag times and cluster counts. VAMPnets replace the fixed basis with a neural network trained on the same score, learning the featurization and the discretization jointly (Ch. 207).

### Coarse-graining and kinetics

**PCCA+** assigns fuzzy memberships to $m$ metastable sets from the sign structure of the first $m$ eigenvectors, yielding an interpretable coarse model; a hidden-Markov formulation estimates the coarse model directly and is better behaved when the metastable sets are not cleanly separated by the discretization.

From $\hat T$, kinetics follow in closed form. **Mean first passage times** to a target set $B$ solve the linear system

$$m_i = 0 \ (i \in B), \qquad m_i = \tau + \sum_j T_{ij} m_j \ (i \notin B)$$

The **committor** $q^+_i$ — the probability of reaching $B$ before $A$ from state $i$ — solves the discrete Dirichlet problem $q^+_i = \sum_j T_{ij}q^+_j$ with $q^+|_A = 0$, $q^+|_B=1$, and is the natural reaction coordinate: the $q^+ = 1/2$ isocommittor surface is the transition state ensemble, by definition rather than by assumption. Transition path theory decomposes the reactive flux $f_{ij} = \pi_i T_{ij} (q^+_j - q^+_i)^+$ into pathways, which is how an MSM answers "by what route" rather than only "how fast".

```python
import numpy as np

def implied_timescales(T, tau, k=5):
    """Slowest k implied timescales from a row-stochastic transition matrix."""
    lam = np.linalg.eigvals(T)
    lam = np.sort(lam[np.isreal(lam)].real)[::-1]
    lam = lam[(lam > 0) & (lam < 1.0 - 1e-12)]
    return -tau / np.log(lam[:k])

def committor(T, A, B):
    """Forward committor q+ with boundary conditions q+|A = 0, q+|B = 1."""
    n = T.shape[0]
    interior = np.setdiff1d(np.arange(n), np.concatenate([A, B]))
    M = np.eye(len(interior)) - T[np.ix_(interior, interior)]
    rhs = T[np.ix_(interior, B)].sum(axis=1)
    q = np.zeros(n); q[B] = 1.0
    q[interior] = np.linalg.solve(M, rhs)
    return q
```
