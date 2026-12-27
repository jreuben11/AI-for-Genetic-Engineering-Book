# Chapter 377 - Hit Finding Strategies Compared

- [The strategies](#the-strategies)
- [Measured hit rates, with their denominators](#measured-hit-rates-with-their-denominators)
- [The axes that actually differentiate the methods](#the-axes-that-actually-differentiate-the-methods)
- [The expansion of accessible chemistry](#the-expansion-of-accessible-chemistry)
- [Choosing](#choosing)
- [Reading reported hit rates](#reading-reported-hit-rates)

## The strategies

**High-throughput screening.** Physical testing of a curated compound collection, typically 10⁵–2×10⁶ compounds, in a miniaturized biochemical or cellular assay. Requires the compounds to exist on plates.

**DNA-encoded libraries.** 10⁸–10¹² compounds synthesized combinatorially on DNA barcodes, selected by affinity against immobilized target, with enriched barcodes read by sequencing. The library is a single tube; the screen is one affinity selection.

**Fragment screening.** 10³–10⁴ fragments of 150–300 Da at high concentration (0.1–1 mM), detected by biophysical methods — X-ray crystallography, SPR, NMR (ligand-observed STD/WaterLOGSY or protein-observed ¹H-¹⁵N HSQC), thermal shift, native MS. The hits are weak by construction and are grown or linked.

**Ultra-large virtual screening.** Docking 10⁸–10¹¹ make-on-demand molecules, then synthesizing and testing 10¹–10³ top-ranked compounds. The library is virtual; only the selected compounds are made.

**Generative design.** Sampling molecules conditioned on a target structure or activity model, then synthesizing and testing. The candidate set is unbounded in principle and bounded in practice by synthesizability and by the scoring function.

## Measured hit rates, with their denominators

Hit rates across methods are not comparable unless the denominator and the hit definition are stated. The convention differs in a way that systematically favours virtual methods: HTS hit rate is hits per compound *screened*; virtual-screening hit rate is hits per compound *purchased and tested* after computational triage. These differ by the selection ratio, which is 10⁵ or more.

**HTS.** Primary hit rates of 0.01–1% are typical for biochemical assays against conventional targets, falling to 0.001–0.1% for protein–protein interfaces and rising to several percent for well-precedented families such as kinases where the collection is enriched. Confirmed hit rates after triage are usually 10–30% of primary hits, so a 10⁶-compound screen yielding 0.1% primary hits produces ~1,000 primary and ~200 confirmed hits.

**Ultra-large docking.** The Lyu et al. (*Nature* 566:224–229, 2019) campaigns are the reference, because both the denominator and the hit definition are explicit:

- *AmpC β-lactamase*: 99 million make-on-demand lead-like molecules docked; 51 selected, 44 successfully synthesized and tested; 5 inhibited, i.e. **11%**, with K_i from 1.3 μM to 400 μM. Optimization of the best hit reached 77 nM.
- *D4 dopamine receptor*: >138 million molecules docked; 589 selected, 549 synthesized and tested; 122 displaced >50% of radioligand at 10 μM, i.e. **22%**. Of 81 compounds taken to dose–response, 30 new chemotypes were sub-micromolar; the best functional agonist had an EC₅₀ of 0.18 nM.

Two features of that dataset deserve emphasis. First, hit rate tracked docking score rather than library size: 22–26% in the top-scoring bins, 12% near −54 kcal/mol, zero by about −43 kcal/mol. The screen is therefore usefully read as a calibrated ranking rather than as a classifier. Second, the AmpC primary hits were micromolar to sub-millimolar. An 11% hit rate at 400 μM and an 0.1% hit rate at 1 μM are different claims, and the comparison with HTS requires matching the potency threshold.

**DEL.** Hit rates are not reported in the same units, because selection output is enrichment rather than activity. The relevant figures are: fraction of enriched barcodes that yield active off-DNA resynthesized compounds (commonly 10–50%, strongly target-dependent), and the number of distinct chemotypes recovered (typically several to dozens). DELs excel at targets with a clean immobilization and a real binding site, and fail on targets where immobilization perturbs the site or where the chemistry compatible with DNA (amide couplings, SNAr, Suzuki, reductive amination, click) cannot reach the required pharmacophore.

**Fragment screening.** Hit rates of 1–10% by crystallography at high fragment concentration — far higher than HTS, because the potency bar is 0.1–10 mM. The high hit rate is the point: a target with a fragment hit rate below ~0.5% across a diverse library is probably not ligandable, making fragment screening the most informative druggability assay available. The ligand-efficiency argument for why that follows is Ch. 365.

## The axes that actually differentiate the methods

Hit rate is the least informative comparison. The decision-relevant axes:

| | HTS | DEL | Fragment | Ultra-large VS | Generative |
|---|---|---|---|---|---|
| Needs target structure | no | no | yes (for growth) | yes | helpful |
| Needs immobilized protein | no | yes | no | no | no |
| Needs functional assay | yes | no | no | no (but for validation) | no |
| Chemotype diversity | collection-limited | high within reaction constraints | very high per atom | library-limited | unbounded, scoring-limited |
| Potency of primary hits | μM–nM | μM | mM–μM | μM | μM |
| IP position | crowded | novel-ish | novel | **depends on supplier catalogue** | novel |
| Cost per campaign | $$$ (assay development + collection) | $$ | $$ | $ | $ |
| Time to first hit | weeks | weeks | weeks | days–weeks | days–weeks |
| Allosteric/cryptic sites | found by accident | found | found well | only if modelled | only if modelled |

Two entries carry disproportionate weight in real decisions.

**IP position for ultra-large virtual screening.** The make-on-demand libraries — Enamine REAL, WuXi GalaXi, Otava CHEMriya — are available to everyone. A compound found by docking Enamine REAL is a compound any competitor can find and, more importantly, may already be in a competitor's docking output. Composition-of-matter protection requires moving off the catalogue, which the published campaigns do at the optimization stage.

**Allosteric and cryptic site discovery.** HTS and DEL find sites nobody specified, because they are functional or affinity selections over the whole protein. Docking and generative design find the site they were pointed at. A programme that docks into the orthosteric pocket will not discover the allosteric pocket, and this is the main argument for retaining an unbiased physical screen alongside computational methods.

## The expansion of accessible chemistry

The structural change reshaping this stage is the growth of enumerable make-on-demand space. Enamine REAL passed 10⁹ compounds and the combined tangible space across vendors is now in the tens of billions; ZINC-22 organizes a comparable space for docking, and Enamine's REAL Space Navigator and similar tools support similarity search without enumeration. Projections of fully enumerable reaction-based space reach 10¹⁴–10²⁰.

Three consequences:

1. **Screening is now a ranking problem, not a selection problem.** With 10⁹ candidates and a budget of 100 syntheses, the task is to produce a ranking whose top 100 is enriched, and absolute score calibration is nearly irrelevant.
2. **Exhaustive docking stops scaling.** Docking 10⁹ compounds is feasible on a large cluster (the VirtualFlow and Orion-type deployments demonstrate 10⁹-scale campaigns); 10¹² is not. The response is active learning: dock a random subset, train a surrogate on docking scores, use the surrogate to triage the remainder, dock only the surrogate's top fraction. Deep Docking, MolPAL and Active Learning Glide all implement this, with reported recall of 80–90% of the top 0.1% of docking hits at 1–2% of the docking cost.
3. **The scoring function becomes the bottleneck.** Enrichment at the top of a 10⁹ ranking is determined by score accuracy in the regime that matters, and docking scores are poorly calibrated there. Rescoring the top 10⁴–10⁵ with a more expensive method (MM/GBSA, then FEP on the top 10²) is the standard remedy and is where most of the campaign's compute goes.

```python
"""Active-learning triage of an ultra-large library.
Surrogate learns the expensive score; acquisition is greedy on predicted score
with an exploration term. Oracle = docking; replace with FEP for the top tier."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def active_screen(fps, oracle, n_init=50_000, n_rounds=5, batch=50_000,
                  top_k=1_000, beta=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(fps)
    labelled = rng.choice(n, size=n_init, replace=False)
    scores = {int(i): float(oracle(int(i))) for i in labelled}

    for _ in range(n_rounds):
        idx = np.fromiter(scores.keys(), dtype=int)
        y = np.fromiter(scores.values(), dtype=float)
        # per-tree predictions give a cheap uncertainty estimate
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                      n_jobs=-1, random_state=0).fit(fps[idx], y)
        unseen = np.setdiff1d(np.arange(n), idx, assume_unique=False)
        preds = np.stack([t.predict(fps[unseen]) for t in model.estimators_])
        mu, sigma = preds.mean(0), preds.std(0)
        # docking scores are negative-is-better
        acq = -mu + beta * sigma
        pick = unseen[np.argsort(acq)[-batch:]]
        for i in pick:
            scores[int(i)] = float(oracle(int(i)))

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    return [i for i, _ in ranked[:top_k]], len(scores)
```

The `beta * sigma` term is what keeps the surrogate from collapsing onto the chemotype it saw first. With `beta = 0` the procedure is pure exploitation and recall of the true top-0.1% drops sharply, because the surrogate never samples regions the initial random draw underrepresented.

## Choosing

A defensible default by target class:

- **Enzyme with a defined active site and a structure** — ultra-large docking first (cheap, fast, high hit rate), fragment screening in parallel as a druggability check, HTS only if both fail.
- **GPCR with an active-state structure** — ultra-large docking; the D4 result and subsequent campaigns against MT1, sigma-2, 5-HT₂A and others establish this as the highest-yield method for aminergic receptors.
- **Protein–protein interface** — fragment screening to find hot spots, then growth; DEL as the orthogonal arm. Docking performs poorly on flat interfaces.
- **No structure, no immobilization** — HTS or a cell-based phenotypic screen, with structure determination as a parallel objective.
- **Target with precedented chemistry in-house** — similarity and scaffold search against internal data beats everything, and is systematically under-reported because it does not produce a paper.

Running two orthogonal methods is almost always correct, because the failure modes are disjoint: a docking screen that returns only aggregators and a DEL selection that returns only DNA-binders fail differently and are caught by each other.

## Reading reported hit rates

Questions to ask of any hit-rate claim:

1. **Denominator.** Compounds screened, or compounds tested after computational selection?
2. **Hit definition.** What activity threshold, in what assay, at what concentration? An 11% hit rate at 400 μM and a 1% hit rate at 100 nM are not comparable.
3. **Confirmation.** Primary hits, or orthogonally confirmed with dose–response and a counter-screen for aggregation (Ch. 378)?
4. **Target.** A hit rate on carbonic anhydrase or a kinase says nothing about a transcription factor.
5. **Selection.** Was the target chosen because it was tractable? Published virtual-screening campaigns are heavily enriched for targets with high-resolution structures and well-behaved pockets.
6. **Prospective or retrospective.** Retrospective enrichment on DUD-E and similar benchmarks is inflated by decoy-selection artefacts — property-matched decoys that are trivially separable on physicochemistry — and does not predict prospective hit rate.
