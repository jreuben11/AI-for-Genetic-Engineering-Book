# Chapter 581 - Reprogramming and Fate Conversion

- [What the benchmark found](#what-the-benchmark-found)
- [Replacing centrality with influence](#replacing-centrality-with-influence)
- [Using the delivered factors as labels](#using-the-delivered-factors-as-labels)
- [Partial reprogramming as a control problem](#partial-reprogramming-as-a-control-problem)
- [What to conclude from a predicted cocktail](#what-to-conclude-from-a-predicted-cocktail)

Forced expression of a small set of transcription factors can move a cell from one identity to another, and the sets that work were found experimentally: a candidate pool narrowed by testing combinations against a reporter, in the manner of Takahashi and Yamanaka (*Cell* 2006). That procedure does not scale. It requires a candidate list, which restricts targets to well-studied cell types whose key regulators are already known; it requires a reporter and a validated assay of identity, which not every target has; and with roughly 2,000 transcription factors and hundreds of cell types the combinatorial space is beyond guess-and-check.

Computational prediction is the obvious response, and the honest summary of its state is that the methods are easy to run, their published rankings look plausible, and the one systematic benchmark of them found they barely beat differential expression. This chapter covers why, what replaced the failing component, and what the remaining gap looks like when reprogramming is treated as a control problem rather than a ranking problem.

Network inference itself is Ch. 441, fate and differentiation as a modelling problem is Ch. 442, and trajectory inference from single-cell data is Part VII. This chapter cites those and covers the prediction of interventions.

## What the benchmark found

Su, Ly and Cahan built CompForce, a platform that standardizes the existing transcriptomic prediction tools behind a common interface, and used it to benchmark them against gold standards (2026, bioRxiv 10.64898/2026.06.10.731467). The gold standards are the part that makes the result interpretable: for 19 curated cell-identity transitions, positive standards are transcription factors appearing in reported cocktails, and negative standards are factors that were tested experimentally and shown to be unnecessary while not appearing in the corresponding positive set. A negative standard of that construction is far more informative than a random factor, because it was a plausible candidate that failed.

Three findings follow. Methods that use network structure did not reliably beat a pure differential-expression ranking on either synthetic or literature-curated data; the authors' implementation of Mogrify tended to recover fewer positive gold-standard factors than differential expression, and CellNet, which performed relatively well among the prediction methods, improved only marginally over non-network methods and, like the others, predicted a substantial share of negative gold standards. More seriously, all methods struggled to recover full gold-standard cocktails even among their top 20 or 30 ranked factors. A method that ranks two of four needed factors highly has not solved the problem, because the cocktail is what gets transfected.

The diagnosis was specific rather than general. Network-based methods rank factors by centrality, so the authors tested centrality directly. Adding 10%, 20%, 50% and 75% noise to curated networks from DoRothEA, TRRUST and RegNetwork by randomly adding and removing edges perturbed every centrality metric tested, with no metric standing out as robust. Comparing centrality ranks of driver factors — those in the positive gold standards — against non-drivers and other factors, no single metric separated them. Random forests trained on centrality metrics and ranks from both source and target networks still failed to separate drivers from non-drivers on precision, recall and balanced accuracy, and classifiers using only expression-based features were not outperformed by classifiers combining expression with centrality. Ranking features by Gini importance put log-fold change and adjusted p-value above the centrality metrics. Out-degree landed mid-tier, which argues directly against the common assumption that a factor with more targets is a better reprogramming candidate; among centrality metrics, those measuring global influence ranked above local ones, with reach-3 — the count of unique targets within a factor's 3-neighbourhood — highest.

## Replacing centrality with influence

IMCell changes two things. It abandons local centrality for the influence maximization problem, which asks for the smallest seed set whose activation maximizes spread through a network, and it returns optimized factor sets rather than ranked lists.

The extension beyond standard polarity-related influence maximization has three parts. Spread is maximized over a specified target gene set corresponding to a genetic programme rather than over all nodes, so a user can name the genes to activate and repress instead of asking for the full transcriptomic difference between two cell types, which dilutes the signal across multiple programmes. Both positive and negative influence are maximized at once, activating a target programme while repressing off-target programmes, rather than solving the positive or negative problem separately. And nodes can optionally be weighted by expression.

On synthetic data where predicted sets were simulated as overexpression and the resulting cells scored by a classifier and by Euclidean distance to the wild-type target population, IMCell and its variants outperformed the existing tools, with higher target classification scores, lower off-target scores and lower distance to the target population, compared at matched set size — IMCell returning 1–3 factors per set and the other methods' top-$k$ taken with $k$ equal to the IMCell set size. Among the variants, the base version, the one in which repressive edges take precedence when several edges fire, and the expression-weighted version performed best, while the variant restricted to activating edges did not, which locates the gain in the treatment of repression. IMCell also outperformed CellNet and the Mogrify implementation at matched levels of added network noise, so the advantage is not an artefact of a clean network. All methods found reprogramming transitions — terminal state back to progenitor — harder than differentiation, with the authors noting this is partly a property of their modularly constructed synthetic networks.

Extended to a dynamic setting by using Epoch to decompose a static network into temporal subnetworks and running sequential rounds, IMCell produces a series of factor sets corresponding to a stepwise protocol, and simulated stepwise overexpression guided trajectories through intermediate states. The benefit over a single-step jump was modest in target classification score and more pronounced for the more complex consecutive-bifurcating trajectories, which is the expected shape: stepwise nudging helps where the direct jump crosses more of the landscape.

```python
# Influence maximization over a signed regulatory network, as a stand-in for
# centrality-based ranking. The object returned is a *set*, because the question
# a bench scientist has is which factors to transfect together, and a ranked list
# answers a different question: a top-k list can be redundant (factors sharing
# targets), or antagonistic (one repressing another's programme), and neither
# shows up in a per-factor score.
import jax
import jax.numpy as jnp


def cascade_spread(key, seeds, sign, prob, activate_mask, repress_mask,
                   rounds=4, repressor_wins=True):
    """One random cascade. A node activated at round t gets one chance to fire
    each outgoing edge at round t+1; an edge fires with probability prob[i, j]
    and transmits the activated state with the edge's sign.

    repressor_wins resolves the case where several edges reach the same node in
    the same round: the repressive one decides. That choice is what separates
    the useful variants from the activation-only one, since a factor whose net
    effect is to switch off a programme is invisible to a positive-only model.

    Returns the number of target genes left in their intended state: activated
    where activate_mask, repressed where repress_mask."""
    n = sign.shape[0]
    on = seeds.astype(jnp.int8)   # +1 activated, -1 repressed, 0 untouched
    frontier = seeds

    def one_round(carry, k):
        on, frontier = carry
        fired = jax.random.uniform(k, sign.shape) < prob
        # Edges out of the current frontier that fired, carrying the sender's
        # state multiplied by the edge sign.
        sender_state = jnp.where(frontier, 1, 0)[:, None]
        signal = fired * (sender_state * sign)
        got_repress = jnp.any(signal < 0, axis=0)
        got_activate = jnp.any(signal > 0, axis=0)
        if repressor_wins:
            new = jnp.where(got_repress, -1, jnp.where(got_activate, 1, 0))
        else:
            new = jnp.where(got_activate, 1, jnp.where(got_repress, -1, 0))
        # A node's state is set once; later signals do not overwrite it.
        update = (on == 0) & (new != 0)
        on = jnp.where(update, new.astype(jnp.int8), on)
        return (on, update), None

    (on, _), _ = jax.lax.scan(
        one_round, (on, frontier), jax.random.split(key, rounds)
    )
    correct = (activate_mask & (on > 0)) | (repress_mask & (on < 0))
    return jnp.sum(correct)


def expected_spread(key, seed_idx, n, sign, prob, activate_mask, repress_mask,
                    n_mc=64, rounds=4):
    """Monte Carlo estimate of the spread of a candidate seed set."""
    seeds = jnp.zeros(n, dtype=bool).at[seed_idx].set(True)
    keys = jax.random.split(key, n_mc)
    spreads = jax.vmap(
        lambda k: cascade_spread(k, seeds, sign, prob, activate_mask, repress_mask,
                                 rounds)
    )(keys)
    return jnp.mean(spreads)


def imcell(key, candidates, n, sign, prob, activate_mask, repress_mask,
           max_set=4, min_marginal=1.0, n_mc=64, rounds=4):
    """Greedy set construction: add the candidate with the largest marginal
    spread, stop when the set is full or the marginal gain falls below
    min_marginal. The stopping rule is why the output is a set of 1-3 factors
    rather than a list of 20 -- a factor whose addition buys nothing is not a
    prediction, and including it to fill a quota is how redundant cocktails get
    proposed."""
    chosen, history, base = [], [], 0.0
    for _ in range(max_set):
        best_gain, best_j = -jnp.inf, None
        for j in candidates:
            if int(j) in chosen:
                continue
            key, sub = jax.random.split(key)
            s = expected_spread(sub, jnp.array(chosen + [int(j)]), n, sign, prob,
                                activate_mask, repress_mask, n_mc, rounds)
            gain = s - base
            if gain > best_gain:
                best_gain, best_j, best_total = gain, int(j), s
        if best_j is None or best_gain < min_marginal:
            break
        chosen.append(best_j)
        history.append((best_j, float(best_gain), float(best_total)))
        base = best_total
    return chosen, history
```

## Using the delivered factors as labels

FateDriver attacks a different gap: every reprogramming experiment contains a small piece of gene-level ground truth that the ranking methods leave unused — the identity of the factors actually delivered to induce the transition (Sung et al., 2026, bioRxiv 10.64898/2026.10.27.762150). Treating them as labels raises two difficulties. There are only three or four known positives per system, and the remaining genes are untested rather than confirmed negatives, so treating them as negatives would penalize exactly the uncharacterized regulators the method is meant to find. The task is therefore posed as positive-unlabelled-aware ranking over three tiers — delivered factors highest, their annotated targets intermediate, everything else unlabelled — rather than binary classification. And relevance depends on both endpoints of a transition, not on the target state alone.

The architecture is a dual-view graph network: a cell encoder running graph convolutions over a nearest-neighbour graph whose edges are kept only in the forward pseudotime direction, a gene encoder that aggregates expression-weighted cell embeddings with learned per-gene embeddings and refines them over the NicheNet regulatory graph, an expression decoder anchoring the embeddings to the data, and a scoring head combining cross-attention over source, target and transition representations with a similarity term and a transition-prior term. Because initial gene representations are built independently of the prior network, genes absent from it are still scored — the network-based baselines returned partial rankings of 185 to 2,453 genes out of a common 3,000-gene evaluation set, so a large part of the transcriptome was simply unrankable by them.

Against CEFCON, TENET, Fatecode, SwitchTFI and a supervision-matched multilayer perceptron, recovery of externally curated reprogramming enhancers and barriers gave AUROCs of 0.93 and 0.87 in two OSKM datasets and 0.74 in a GMT cardiac dataset — highest in two of three. TENET scored 0.90 on the dataset where FateDriver scored 0.87, but its ranking contained only three reference genes among 387 ranked, against ten in FateDriver's complete ranking, which is the kind of comparison that coverage changes. On recovery of protein targets of small-molecule cocktails reported to induce the same endpoints, FateDriver reached 0.78 (95% CI 0.72–0.84) and 0.72 (0.65–0.80) in the OSKM datasets against CEFCON's 0.66 and 0.59, and 0.57 (0.47–0.66) in the cardiac dataset against CEFCON's 0.72 (0.63–0.80).

The control that matters most is the supervision-matched baseline. The multilayer perceptron received the same data, pseudotime and labels but no graph representations, and its top-100 genes showed the strongest co-expression with the delivered factors in all three datasets — correlations of 0.87, 0.96 and 0.60 — while recovering fewer reference genes, with AUROCs of 0.69, 0.62 and 0.67. Proximity to the delivered factors' expression pattern is therefore not sufficient to identify curated regulators, and a method can look like it is learning the right thing by that measure while doing worse at the task.

Conditioning on the source state changed the answer, which is the methodological point. Two transcriptionally distinct mouse embryonic fibroblast states connected to a common iPSC endpoint gave top-100 rankings sharing only 18 genes. The shared set contained all four OSKM factors and the senescence-associated barriers Cdkn1a, Cdkn2a and Serpine1 — the factors and barriers common to any route. The source-specific sets moved in opposite directions: 79 of 82 genes specific to the earlier source increased along pseudotime toward iPSC, while 75 of 82 specific to the later source decreased, with median inferred regulon activity rising for the first group's transcription factors and falling for the second's, and pathway enrichment splitting into pluripotency signalling for one and focal adhesion, TGF-β signalling and ECM-receptor interaction for the other. A method that ranks regulators by association with the target state cannot produce this distinction.

The stated limitations bound what the AUROCs mean. No predicted regulator or source population was experimentally validated; perturbation experiments and lineage tracing are named as what is needed. The external gene sets are incomplete and biased toward well-studied genes, so recovery measures agreement with existing knowledge rather than accuracy on uncharacterized genes — which is the general problem with benchmarking any method whose purpose is discovery. For the cardiac dataset too few experimentally supported regulators were present in the gene space, so the reference set was cardiomyocyte-identity genes, which report cell identity rather than causal regulation, and the 0.74 figure should be read accordingly. The method needs a defined source, a defined target and a set of delivered factors, so it does not apply to transitions with no delivered factors such as development or disease progression. Rankings depend on an inferred pseudotime ordering. And no ablation was run, so the contribution of individual components is unmeasured.

## Partial reprogramming as a control problem

Everything above predicts which factors to deliver. Del Vecchio's analysis of the same system asks at what level, and reaches a result that reframes the efficiency problem (arXiv:2601.20135).

Start from the dynamics. The pluripotency network of Oct4, Sox2 and Nanog is multistable, and overexpression adds a constant production term $u_i$ to one coordinate. Varying $u_i$ changes the number and stability of equilibria, and for large enough $u_i$ the network becomes monostable at an equilibrium with high Nanog and high Oct4 that is not the pluripotent state. For the parameter configuration analysed, no value of $u_i$ exists that switches the state from the low-Oct4 somatic equilibrium to the intermediate-Oct4 pluripotent one. The general statement is sharper: for a monotone network such as this one, a constant input can provably reprogram the state to the maximal state in the component-wise partial order, but not necessarily to any other state. Indiscriminate overexpression is not a weak version of the right intervention; for a non-maximal target it can be the wrong class of intervention.

High-gain feedback, adding $G \cdot (x_i^* - x_i)$, drives the steady state close to $x_i^*$ regardless of the network's contribution, which is bounded because Hill functions saturate; if $x_i^*$ lies in the basin of attraction of the pluripotent state, removing the input leaves the cell there. The biomolecular implementation encodes Oct4 and a microRNA targeting it on the same DNA, so that the feedback gain and the feedforward rejection of DNA copy-number variation both scale with integration copy number, and the set point is tuned by weakening microRNA–mRNA base pairing.

The experiment is where the control framing earns its keep. Preliminary work tracked single-colony Oct4 trajectories across a 19-day protocol and found that successfully reprogrammed colonies maintain a defined Oct4 level throughout, with a narrow distribution compared with the broad distribution the conventional inducible-promoter system produces. Four controller variants with different microRNA binding strengths were delivered lentivirally at high multiplicity alongside constitutive Sox2, Klf4 and c-Myc; measured endogenous Oct4 mRNA confirmed the microRNA attenuates the network's own contribution. The variant whose Oct4 distribution overlapped the target distribution best outperformed conventional overexpression by about two-fold and the other variants by orders of magnitude.

The gap that remains is the useful number. About 30% of cells that maintained the desired Oct4 level became bona fide colonies, so the expected efficiency given control is around 30%, while the best variant achieved under 1%. The explanation is that the Oct4 distribution drifts downward over the protocol despite the controller, because cells expressing higher Oct4 divide less often, so the population composition shifts even when each cell is regulated. Closing that gap needs population-level control — linking low Oct4 to apoptosis, or equalizing growth rate across the population — rather than better regulation of the single cell. The controller is also one of the few examples of a biomolecular control architecture tested inside a realistic biological process rather than in a laboratory cell line under controlled conditions.

## What to conclude from a predicted cocktail

A predicted factor set is a hypothesis about which genes to manipulate, and the evidence standards of Ch. 471 apply without modification. Three qualifications are specific to this problem.

Recovery of curated factors is agreement with the literature, not accuracy. Every benchmark above scores against gene sets assembled from published cocktails, which are biased toward well-studied genes and incomplete by construction, so a method that ranks an uncharacterized true regulator highly is penalized and a method that reproduces the textbook is rewarded. Negative gold standards built from factors that were tested and failed partly correct this, and are worth more than their count suggests.

A ranked list is not a cocktail. The benchmark's finding that no method recovers a full gold-standard set within its top 20 or 30 is the operative result for anyone choosing what to transfect, and it is not addressed by a better per-factor score. Methods that return sets expose redundancy, synergy and antagonism between factors; methods that return rankings cannot, because factor influence is evaluated one factor at a time.

Which factors to deliver and at what level are different questions with different answers. The Oct4 result shows a 30-fold gap between the efficiency achievable with correct factors at a controlled level and the efficiency achieved with correct factors delivered conventionally, so a prediction method evaluated on whether its factors appear in a working cocktail is silent about most of the variance in outcome. Whether any computational approach could exceed a large-scale genetic screen is, as the CompForce authors put it, still unclear, and the honest position is that prediction narrows a screen rather than replacing it.
