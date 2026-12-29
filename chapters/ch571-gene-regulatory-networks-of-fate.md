# Chapter 571 - Gene Regulatory Networks of Fate

- [Why developing cells are the hard case](#why-developing-cells-are-the-hard-case)
- [Enhancer-driven regulons](#enhancer-driven-regulons)
- [Two inflation routes](#two-inflation-routes)
- [Boolean and threshold models](#boolean-and-threshold-models)
- [Motifs that make decisions](#motifs-that-make-decisions)
- [Fitting kinetics to time series](#fitting-kinetics-to-time-series)
- [Good fits, wrong mutants](#good-fits-wrong-mutants)
- [Validation against perturbation](#validation-against-perturbation)
- [Choosing a formalism](#choosing-a-formalism)

A regulatory network that explains fate has to do more than list which factors bind which genes. It has to say why one signal sends a progenitor to one identity and a slightly longer pulse sends it to another, why the choice persists after the signal is gone, and what happens when a component is removed. General network inference and its benchmarks are covered in Ch. 255 and Ch. 441. The developmental case adds three problems: the cells are never at steady state, the interesting regulation happens in the shortest-lived states, and the quantity to be predicted, a change of fate, is a jump between branches of a nonlinear system and not a shift in mean expression.

## Why developing cells are the hard case

Regression-based inference treats each cell as an independent draw from a stationary distribution. In a differentiating population the dominant axis of covariance is progress through the programme, so any two genes that rise together along it are correlated whether or not one regulates the other. Conditioning on pseudotime removes the shared trend and also removes most of the signal, because regulators and their targets change on similar timescales. The few cells caught in transition carry the information about the switch, and they are the cells an atlas samples most thinly and annotates least reliably (Ch. 567).

The limits are formal as well as practical. Weinreb et al. (PNAS, 2018, bioRxiv 10.1101/170118) wrote the density of cells $c(x,t)$ in expression space as a population balance,

$$\frac{\partial c}{\partial t} + \nabla\cdot(c\,v) = R(x)\,c ,$$

with $v$ the net velocity and $R$ the rate of entry and exit by division, death and migration. A snapshot fixes $c$ and nothing else. Four things remain free: the values of $R$, the split of net velocity into drift and noise, any added flow $u$ with $\nabla\cdot(c\,u)=0$, and every unmeasured variable. The third means that no snapshot can distinguish a population that oscillates from one that does not. Choosing a potential, $v=-\nabla F$, restores uniqueness by forcing the Jacobian to be symmetric, $\partial v_i/\partial x_j = \partial v_j/\partial x_i$. Mutual inhibition satisfies that condition. Negative feedback violates it, so a potential-based method cannot represent the motif at all. Their estimator accordingly recovered fate bias on a simulated bistable switch at $r>0.98$ and failed on a simulated oscillator.

Sampling at several time points lifts part of this degeneracy for restricted model classes (Ch. 572). Measuring $R$ separately, from clone sizes or division rates, lifts another part. Neither helps with hidden variables, and in development the hidden variables are often signals, which come from other cells and leave no transcript of their own in the cell being profiled.

## Enhancer-driven regulons

Multi-omic methods narrow the candidate edges before fitting. A transcription factor may regulate a gene only if its motif lies in accessible chromatin near that gene in the relevant cell type. SCENIC+ (Bravo González-Blas et al., Nature Methods, 2023, 10.1038/s41592-023-01938-4) scans a curated and clustered collection of more than 30,000 motifs, links enhancers to target genes by gradient-boosted regression, and returns regulons that consist of a factor, its enhancers and its genes. CellOracle (Kamimoto et al., Nature, 2023, PMC9946838) builds a base network from promoter motifs or single-cell accessibility and then fits a regularised linear model of expression within each cluster, which gives signed, state-specific coefficients. Dictys (Wang et al., Nature Methods, 2023, 10.1038/s41592-023-01971-3) takes binding evidence from footprints and models log expression as an Ornstein-Uhlenbeck process, so feedback loops are allowed, then repeats the fit in moving windows of about 1,000 cells to obtain a network that changes along a trajectory.

| Method | Binding evidence | Expression model | What changes with state |
|---|---|---|---|
| SCENIC+ | motifs in accessible enhancers | gradient-boosted regression | regulon activity per cell |
| CellOracle | motifs in promoters or co-accessible peaks | regularised linear, per cluster | signed coefficients per cluster |
| Dictys | footprints within a subpopulation | linear stochastic process at stationarity | network per moving window |

All three fit a stationary model. The Dictys preprint says so directly: the method "does not consider nonlinearity, non-steady-state, or mechanistic models" and "assumes steady states" (bioRxiv 10.1101/2022.09.14.508036). A network that varies from window to window is therefore a sequence of equilibrium fits. It describes rewiring and cannot by itself generate the transition from one window to the next.

Binding evidence is also weaker than it looks as a guard against false edges. CellOracle reached AUROC 0.66 to 0.85 with a promoter-based prior and 0.73 to 0.91 with a single-cell accessibility prior against 1,298 ChIP-seq datasets for 80 factors, but binding measured by ChIP-seq is itself only a permissive condition for regulation. geneRNIB (Nourisa et al., bioRxiv 10.1101/2025.02.25.640181) scored 12 methods on 11 datasets with 11 metrics grounded partly in perturbation. GRNBoost2, which uses expression alone, ranked first on 10 of the 11 datasets, plain Pearson correlation was among the leaders, motif and accessibility priors lowered context-specific performance, and permuting the signs and weights of edges barely changed the scores.

## Two inflation routes

Published accuracy on developmental networks needs checking for two artefacts before it is believed.

The first is node degree. A gold-standard network has a few factors with hundreds of targets and many with a handful, and randomly drawn negatives rarely involve the hubs. Stock et al. (bioRxiv 10.64898/2025.12.19.695616) showed that sorting candidate edges by the out-degree of the regulator, with no training and no expression data, gives AUROC 0.84 to 0.86 on standard BEELINE splits, against 0.81 to 0.90 for published graph-neural-network methods. When negatives are drawn to match degree, all of them fall to between 0.50 and 0.52. This is the network version of the constructed-negative problem in Ch. 14.

The second is search over structures. Mahaboob Ali et al. (bioRxiv 10.64898/2026.11.28.769847) searched about 13,000 candidate network structures for each of 12 gene modules in a CD4+ T cell perturbation atlas. The best structure beat ridge regression in 11 modules. The same search on permuted data also beat ridge in 11 of 12, at a median of 88% of the real score. With structure selection nested inside cross-validation, the searched networks scored 0.166 below a linear map. The remedy costs one extra run: repeat the entire search on permuted labels and report the real score as an excess over that null.

## Boolean and threshold models

When the components are known and the kinetics are not, logic is the appropriate resolution. A Boolean model asks which genes are on, which combinations of regulators switch each one, and which states are stable. The formalism, update schemes and attractor algorithms are in Ch. 262. Three developmental studies show what the approach needs from data.

**Rules from state transitions.** Moignard et al. (Nature Biotechnology, 2015, PMC4374163) profiled 3,934 single cells spanning the emergence of blood in the mouse embryo, discretised the expression of 33 transcription factors, and linked two observed states when they differ in exactly one gene. Rules consistent with the resulting graph were found by a satisfiability solver. For the 20-factor core network there were 39 candidate rules, about two per gene, which combine into 46,656 distinct models. Conserved upstream motifs supported 27 of the 39. The predicted regulation of Erg by Sox and Hox factors and the predicted effect of enforced Sox7 expression were then confirmed experimentally. The ambiguity is the instructive part: thousands of cells left tens of thousands of models, and the paper reported them as a set.

**Consensus over all consistent models.** Dunn et al. (Science, 2014, PMC4257066) encoded 23 experimental observations about pluripotency as constraints, found the smallest network able to satisfy them (12 components, 16 interactions, 3 inputs), and made a prediction only where every consistent model agreed. After refinement against failures, accuracy on compound perturbations was 70%. Abstaining where models disagree converts non-identifiability from a hidden flaw into a reported quantity.

**Timing as a test.** Peter, Faure and Davidson (PNAS, 2012, PMC3478651) assembled about 50 regulatory genes of the pre-gastrular sea urchin endomesoderm into vector equations over four spatial domains, stepped hourly from 6 to 30 h. The computed spatial and temporal expression matched observation with a small list of exceptions larger than 3 h, and the model reproduced the outcome of several perturbations, including transplanting micromeres to an ectopic site. The network had been built from perturbation data in the same system, so the comparison shows that the assembled parts suffice to generate the observed programme. It is not a held-out prediction.

## Motifs that make decisions

Differential-equation models become necessary when the question concerns dose, timing or memory. The standard decision motif is a pair of factors that repress each other, often with autoactivation:

$$\dot x = \frac{a\,x^n}{K^n + x^n} + \frac{b\,K^n}{K^n + y^n} - k x, \qquad \dot y = \frac{a\,y^n}{K^n + y^n} + \frac{b\,K^n}{K^n + x^n} - k y .$$

With $n>1$ and weak decay there are two asymmetric stable states, and for strong autoactivation a third, central, one. The bistable range gives commitment, since the state persists once the biasing input is removed, and hysteresis, since the input needed to induce a state exceeds the input needed to keep it. The bifurcation types that separate these regimes are treated in Ch. 265 and their developmental interpretation in Ch. 572.

The vertebrate neural tube has the best-tested example. Balaskas et al. (Cell, 2012, PMC3267043) modelled Pax6, Olig2 and Nkx2.2 under Sonic hedgehog (Shh) signalling. In its sensitivity analysis the strengths of cross-repression had a significant influence on the output while most parameters did not, and the authors conclude that the graded response is a property of the circuit and is unlikely to come from differential sensitivity of the genes to Shh. The model predicted hysteresis, and explants confirmed that Nkx2.2 persists at signalling levels too low to induce it. It also accounted for the mutant phenotype: without Pax6 and Olig2, Nkx2.2 expands although the signalling gradient is unchanged.

The PU.1-GATA1 switch shows the opposite outcome for an equally familiar motif. Mutual antagonism between the two factors was the textbook explanation for the myeloid versus megakaryocyte-erythroid choice. Hoppe et al. (Nature, 2016, 10.1038/nature18320) followed both proteins with live reporters through the decision and found the dynamics incompatible with stochastic switching between them as its initiating event. Strasser et al. (Nature Communications, 2018, PMC6043612) placed the decision generations before marker onset in the same genealogies, with PU.1 changing only long afterwards, whereas a simulated toggle switch would have shown it changing at the decision. The motif exists, and it executes or locks in a choice made upstream. A static snapshot shows the same two exclusive populations either way.

## Fitting kinetics to time series

A fitted ODE model of a developmental network usually constrains its topology better than its parameters. The gap gene network of *Drosophila* is the most thoroughly examined case. Ashyraliyev, Jaeger and Blom (BMC Systems Biology, 2008, PMC2586632) obtained 64 parameter sets that fit quantitative expression data about equally well. No parameter could be determined individually with reasonable accuracy, because errors in one are compensated by others, yet the signs of most interactions agreed across the ensemble. Practical consequences are to report the ensemble, to quote joint and not independent confidence intervals, and to state predictions as the range over members. The general theory of sloppy and unidentifiable parameters is in Ch. 253 and Ch. 283, and its developmental form in Ch. 583.

The mechanism read off a fit can depend on what the model leaves out. Fitted with constant maternal input, the gap gene system has point attractors in the anterior and a one-dimensional attracting manifold in the posterior, separated by a bifurcation at 53% of egg length (Manu et al., PLoS Computational Biology, 2009, PMC2646127). Fitted with the measured decay of the maternal gradients, the posterior becomes a single stable spiral, and the domain shifts there are transients of a damped oscillator (Verd et al., PLoS Biology, 2018, PMC5832388). Both models reproduce the expression data. They describe different mechanisms, and the decisive evidence was the time course of an input and not of the network.

## Good fits, wrong mutants

The following experiment measures how far a fit to wild-type data transfers to a mutant when the model structure is exactly right. Data are generated from the neural tube equations of Balaskas et al. at five signal doses and five times with noise of 0.15, the true parameters are used as the starting point so that optimisation is not the obstacle, and the fitted model predicts final Nkx2.2 in an Olig2 deletion it has never seen.

```python
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)
# alpha beta gamma | k1 k2 k3 | N-|P O-|P N-|O O-|N P-|N | h1..h5
TRUE = jnp.array([3, 5, 5, 1, 1, 1, 1, 1, 1, 1, 1, 6, 2, 5, 1, 1.0])
DOSES = jnp.array([0.1, 0.5, 1.0, 2.0, 5.0])
WT, D_PAX6, D_OLIG2 = jnp.array([[1, 1, 1], [0, 1, 1], [1, 0, 1.0]])
SIGMA = 0.15

def rhs(y, dose, th, mask):
    p, o, n = y
    a, b, c, k1, k2, k3, n_p, o_p, n_o, o_n, p_n, h1, h2, h3, h4, h5 = th
    s = dose / (1 + dose)
    dp = a / (1 + (n / n_p) ** h1 + (o / o_p) ** h2) - k1 * p
    do = b * s / (1 + (n / n_o) ** h3) - k2 * o
    dn = c * s / (1 + (o / o_n) ** h4 + (p / p_n) ** h5) - k3 * n
    return mask * jnp.array([dp, do, dn])

def simulate(th, dose, mask, dt=0.05, n_steps=320):
    """RK4 from a Pax6-high progenitor; samples at t = 1, 2, 4, 8, 16."""
    def step(y, _):
        f = lambda z: rhs(jnp.maximum(z, 1e-9), dose, th, mask)
        k1 = f(y); k2 = f(y + dt / 2 * k1); k3 = f(y + dt / 2 * k2); k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y, y
    y0 = mask * jnp.array([2.0, 0.05, 0.05])
    return jax.lax.scan(step, y0, None, length=n_steps)[1][jnp.array([20, 40, 80, 160, 320]) - 1]

over_dose = jax.vmap(simulate, in_axes=(None, 0, None))
predict = jax.jit(lambda q, masks: jax.vmap(lambda m: over_dose(jnp.exp(q), DOSES, m))(masks))
q_true = jnp.log(TRUE)

def fit(data, masks):
    """MAP fit in log parameters, started at the truth: optimisation is not the obstacle."""
    res = jax.jit(lambda q: jnp.concatenate(
        [((predict(q, masks) - data) / SIGMA).ravel(), (q - q_true) / 1.5]))
    return jnp.asarray(least_squares(res, q_true, jac=jax.jit(jax.jacfwd(res)), max_nfev=40).x)

target = jnp.stack([D_OLIG2])
print("truth        ", np.round(predict(q_true, target)[0, :, -1, 2], 1))
for label, masks in {"wild type": jnp.stack([WT]), "+ dPax6": jnp.stack([WT, D_PAX6])}.items():
    clean = predict(q_true, masks)
    for seed in range(5):
        noise = np.random.default_rng(seed).standard_normal(clean.shape)
        q = fit(clean + SIGMA * noise, masks)
        rmse = float(jnp.sqrt(jnp.mean((predict(q, masks) - clean) ** 2)))
        print(f"{label:9s} rmse {rmse:.3f}", np.round(predict(q, target)[0, :, -1, 2], 1))
```

The noise-free Olig2 mutant switches Nkx2.2 on between doses 1 and 2: `[0.1 0.4 0.7 3.3 4.2]`. Fitted to wild type with five noise draws, the model matches the clean training curves to a root-mean-square error of 0.058 to 0.069, less than half the measurement noise, in every case. Its predicted mutant switches between 0.5 and 1 in two fits and between 2 and 5 in one, and it fails to switch at any tested dose in the other two. Adding a Pax6 deletion to the training set reduces the training error to 0.041 to 0.051 and makes the switch appear in all five, at the correct interval in one, one interval low in one, and one interval high in three.

The cause is the bistability itself. Olig2 deletion leaves Pax6 and Nkx2.2 repressing each other, so at intermediate dose the mutant sits near a fold where the Pax6-high state disappears. Wild-type trajectories pass far from that fold and constrain its position poorly, and a small shift moves one dose from one branch to the other. Three rules follow. Goodness of fit on wild type is not evidence about mutants. Linearised error bars are misleading near a fold, because the predictive distribution has two modes. The most informative next experiment is the one that locates the fold: a dose series in the mutant, or a sustain-versus-induce test in the wild type.

## Validation against perturbation

Perturbation is the only evidence that separates a causal edge from a correlational regulon, and the simulated perturbation has to be scored on the outcome that matters. CellOracle propagates a knockout through its linear network for a few steps and reports a two-dimensional shift of each cell's identity. Applied to zebrafish gastrulation it recovered the known loss of notochord after *noto* deletion, and predicted an expansion of prechordal plate that experiments confirmed. A systematic run over 232 factors nominated *lhx1a*, also confirmed. The output is a direction of drift in an embedding of wild-type states. It cannot represent a state absent from the wild-type atlas, and a linear propagation has no fold to cross. The same paper reports a miss: the reported depletion of erythroid progenitors after Spi1 loss was not detected, probably because it arises through proliferation, which the method does not model.

Three data types test a fate network properly.

- **Whole-embryo mutant series.** Saunders et al. (Nature, 2023, PMC10665197) profiled 1,812 individually barcoded zebrafish embryos over 19 time points and 23 genetic perturbations, 3.2 million cells in total, with at least eight embryos per condition. Cell-type abundance therefore has a measured between-embryo variance, which is the null against which a predicted shift in composition is judged (Ch. 570).
- **Time-resolved knockouts.** RENGE (Ishikawa et al., Communications Biology, 2023, PMC10754834) models expression after CRISPR knockout at successive times as $A + A^2 + \dots$ acting on the perturbed gene, so that early changes identify direct targets and later ones the indirect. A single late time point merges the two.
- **Ordered live reporters.** The PU.1-GATA1 result required protein levels in the same cells before and after the decision. No quantity of dissociated single-cell data would have settled it.

Forecasting expression is an inadequate substitute. scTimeBench (Osakwe, Huang and Li, bioRxiv 10.64898/2026.03.16.712069) tested nine methods on eight developmental datasets from four species and found that accurate prediction of the expression distribution at a held-out time did not imply correct lineage relations. Most methods recovered lineages no better than a correlation baseline. Splits and baselines for such claims are set out in Ch. 584.

## Choosing a formalism

| Question | Minimum formalism | Minimum data | Failure to report |
|---|---|---|---|
| Which factors characterise a state? | regulon scoring | multi-omic atlas | degree-matched null |
| Which combinations are stable? | Boolean model | discretised states plus known mutants | number of consistent models |
| What dose or duration switches fate? | ODE with explicit signal | time by dose series | parameter ensemble |
| What does a new mutant do? | ODE or Boolean ensemble | at least one related perturbation | predictions where members disagree |
| Which factor initiates the decision? | any, plus ordering evidence | live reporters with lineage | time of decision relative to change |

Each step down the table demands more from the data than the one above, and an atlas alone reaches only the first row. A motif drawn from an atlas is a hypothesis about the third row and below. Dose series, time-resolved perturbation and live measurement close the gap; a larger model fitted to the same snapshots does not.
