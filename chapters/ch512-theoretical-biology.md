# Chapter 512 - Theoretical Biology

- [Fitness landscapes](#fitness-landscapes)
- [Information theory of regulation and development](#information-theory-of-regulation-and-development)
- [Thermodynamic limits](#thermodynamic-limits)
- [Evolvability and robustness](#evolvability-and-robustness)
- [What a general principle would look like](#what-a-general-principle-would-look-like)

Every model in this book is fitted. Physics has laws from which systems are derived; biology has data from which systems are learned, and the field's recurring embarrassment is that its most successful models say nothing about why biology is the way it is. Theoretical biology is the attempt to supply constraints that hold independently of any particular organism, and its relevance here is that a constraint is worth more than a benchmark: a constraint tells you what is impossible, which a model fitted to observed data cannot.

## Fitness landscapes

The fitness landscape — a map from genotype through phenotype to reproductive value — is the field's central theoretical object, and its usefulness is limited by one quantity: how navigable it is. A landscape with a single peak is navigable by hill-climbing; a maximally rugged one is not navigable at all, and evolution's demonstrated success implies real landscapes are neither.

The analytical results concern **accessibility**: whether paths of monotonically increasing fitness connect a starting genotype to a peak. For random landscapes the fraction of accessible paths vanishes rapidly with sequence length, while structured landscapes retain accessible paths, and the structural features responsible are identifiable (arXiv:2311.17432). The NK model remains the tractable interpolation between the two regimes, and its landscape properties continue to yield analytical results (arXiv:2508.12464). Recent synthesis treats evolution explicitly as landscape navigation and sets out which measures of navigability are meaningful (arXiv:2604.17036).

**Epistasis** — the dependence of a mutation's effect on its background — is what makes the landscape rugged, and the theoretical development that matters for prediction is the distinction between idiosyncratic and global epistasis. Global epistasis, in which a mutation's effect depends on the background's fitness through a smooth function rather than on which specific mutations are present, is empirically common and is *helpful*: it makes landscapes predictable from low-order measurements despite high-order interactions (arXiv:2210.03677). Sign epistasis, where a mutation switches between deleterious and beneficial, creates evolutionary detours and is the form that obstructs navigation (arXiv:2604.22611). How trade-offs interact with genotype-phenotype map architecture to shape navigability and epistasis is being worked out directly (arXiv:2609.02961), and specific architectures with extreme constraint — the overlapping genes found across the tree of life, where one sequence encodes two proteins in staggered frames — give landscapes whose structure can be derived rather than only measured (arXiv:2604.00602).

The practical consequence for this book is the reason the Walsh/Fourier expansion appears in protein fitness modelling at all: if epistasis were dense and idiosyncratic, a landscape over $L$ positions would require $\sim 20^L$ measurements, and if it is sparse and largely global, a low-order expansion with a monotone link captures most of it. Which of these holds for a given protein is an empirical question that determines whether a campaign is feasible, and it is answerable from a modest number of measurements before the campaign begins.

```python
import numpy as np
from itertools import combinations

def walsh_coefficients(genotypes_binary, fitness, max_order=2):
    """Epistasis decomposition on a binary (two-state-per-site) landscape.
    Coefficients by order quantify how much of the variance is additive, pairwise
    and higher. A landscape dominated by low orders is learnable from few
    measurements; one dominated by high orders is not."""
    X = np.asarray(genotypes_binary) * 2 - 1       # map {0,1} -> {-1,+1}
    n, L = X.shape
    cols, labels = [np.ones(n)], [()]
    for order in range(1, max_order + 1):
        for idx in combinations(range(L), order):
            cols.append(np.prod(X[:, idx], axis=1))
            labels.append(idx)
    A = np.stack(cols, axis=1)
    beta, *_ = np.linalg.lstsq(A, np.asarray(fitness), rcond=None)
    by_order = {}
    for lab, b in zip(labels, beta):
        by_order.setdefault(len(lab), []).append(b ** 2)
    total = sum(sum(v) for k, v in by_order.items() if k > 0) or 1.0
    return {"beta": dict(zip(labels, beta)),
            "variance_fraction": {k: sum(v) / total
                                  for k, v in by_order.items() if k > 0}}

def global_epistasis_fit(background_fitness, observed_fitness):
    """Test for global epistasis: is a mutation's measured effect a smooth
    function of the background's fitness? If so, a nonlinear link over an
    additive model predicts the landscape despite high-order interaction."""
    x = np.asarray(background_fitness); y = np.asarray(observed_fitness)
    lin = np.polyfit(x, y, 1); cub = np.polyfit(x, y, 3)
    r2 = lambda p: 1 - ((y - np.polyval(p, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"r2_linear": r2(lin), "r2_cubic": r2(cub),
            "nonlinearity_gain": r2(cub) - r2(lin)}

def path_accessibility(landscape, start, peak, neighbours):
    """Fraction of shortest mutational paths along which fitness increases
    monotonically. Near zero means the peak is unreachable by selection alone,
    whatever the fitness difference between start and peak."""
    paths, accessible = 0, 0
    stack = [(start, [landscape[start]])]
    while stack:
        node, trace = stack.pop()
        if node == peak:
            paths += 1
            accessible += all(b > a for a, b in zip(trace, trace[1:]))
            continue
        for nxt in neighbours(node, peak):
            stack.append((nxt, trace + [landscape[nxt]]))
    return accessible / max(1, paths)
```

## Information theory of regulation and development

Gene regulation is a communication channel: a transcription factor concentration is the input, an expression level the output, and molecular noise the channel noise. Positional information in development is the same framing applied to space — a morphogen gradient carries a limited number of bits about position, and the number of distinguishable cell fates cannot exceed what the gradient's information capacity supports. This is the clearest instance in biology of a quantity that is bounded independently of mechanism, and the bound has been measured in developmental systems and found to be close to saturated, which is a strong statement about what development is optimized for.

Applying it to regulatory sequence rather than to concentration is the current frontier, and the obstacle is that the long-term evolution of cis-regulatory sequence resists the clean channel formulation: decades of transcription-factor-DNA interaction data have not produced a theory of how regulatory sequence evolves (arXiv:2601.21480), which matters because the sequence-to-expression models of Track A are fitted in the absence of one.

## Thermodynamic limits

The physical bounds are the most law-like statements biology has.

**Landauer's bound** sets the minimum free-energy cost of erasing a bit at $k_BT \ln 2$, about 0.017 kcal/mol at 300 K — which is far below the cost of any biological computation, so biology is nowhere near this limit and the bound is not binding.

**Kinetic proofreading** is the binding one, and it is a genuine trade-off rather than a limit: discrimination beyond what equilibrium binding affinities permit requires dissipation, and the error rate falls with the free energy spent. Translation fidelity, DNA replication fidelity and immune receptor discrimination all sit on this curve, and their observed error rates are therefore statements about how much energy the cell is willing to spend on accuracy.

**Sensing bounds.** The Berg-Purcell limit bounds the precision with which a cell can measure a ligand concentration given diffusion and receptor number and integration time, and it is approached by real chemotactic systems. Recent extensions address information *storage* rather than acquisition: when noise cannot be suppressed by the energy landscape, active repair dissipates free energy throughout storage, which bounds how densely information can be stored and maintained (arXiv:2611.35518) — directly relevant to the physical limits on genome size and fidelity.

**Nonequilibrium adaptation.** Applying nonequilibrium results to organisms in varying environments decomposes fitness into components with thermodynamic interpretations (arXiv:2506.19018), and the question of why cellular chemistry operates at the temperatures it does has been posed as an optimization over reaction-network fitness functions (arXiv:2512.04725). These are the beginnings of a theory in which an organism's operating point is derived rather than observed.

## Evolvability and robustness

Robustness is insensitivity of phenotype to perturbation; evolvability is the capacity to generate heritable phenotypic variation. They appear contradictory and are not: robustness permits the accumulation of cryptic genetic variation that is neutral in one environment and available in another, so neutral networks in genotype space are the mechanism by which a robust system explores. The learning-theory framing — that evolution improves its own evolvability by effectively learning the structure of the landscape through correlated variation — makes the claim precise enough to test (arXiv:1612.05955).

The design-relevant finding sits in Ch. 510: a developmental encoding that expands reachable phenotypes reduces locality, so the encoding that makes a system evolvable makes it hard to search deliberately. Evolution does not need locality because it has population size and time; a design campaign has neither, which is the structural reason directed evolution and rational design fail differently.

At the molecular scale, what controls protein evolvability reduces to the epistatic structure above: which paths are open, and how background dependence shapes them (arXiv:2507.23481). This connects theory to practice directly, since a protein engineering campaign's trajectory is a walk on the same landscape the theory describes.

## What a general principle would look like

Biology has few statements of the form physics has. The candidates and their status:

**Natural selection** is a general principle and is not predictive without the landscape, which must be measured.

**The central dogma** is a description of information flow with documented exceptions (Ch. 1), closer to a strong regularity than a law.

**Conservation and allometric scaling laws** — metabolic rate against body mass, and related relations — are the best empirical candidates for quantitative laws, and the mechanistic derivations behind them remain contested.

**Thermodynamic bounds** are genuine laws, imported from physics, and bind only where the biological system operates near them, which is a minority of cases.

The structural reason biology resists general principles is that its systems are historical: a bacterium's regulatory network is what it is because of a specific evolutionary trajectory, not because that configuration is uniquely determined by any principle. A general principle in biology would have to be a statement about the *space* of possible organisms rather than about any organism — a constraint on which phenotypes are reachable, which trade-offs are unavoidable, which architectures are stable. The information-theoretic and thermodynamic results above are the only existing statements of that type, and the fitness landscape programme is the attempt to make the reachability question answerable.

The relevance to the rest of this book is practical rather than philosophical. A fitted model interpolates within the distribution of organisms evolution happens to have produced. A constraint says what no organism can do. Only the second supports a claim about a designed system that evolution has not sampled, which is what every design chapter in this book is attempting — and it is the reason the generalization problem of Ch. 513 is a theoretical problem and not only a data problem.
