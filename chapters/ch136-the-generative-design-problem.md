# Chapter 136 - The Generative Design Problem

- [Specifying a functional objective](#specifying-a-functional-objective)
- [Design-then-filter](#design-then-filter)
- [In-silico versus wet-lab success](#in-silico-versus-wet-lab-success)
- [The filtering stack and its circularity](#the-filtering-stack-and-its-circularity)
- [Diversity](#diversity)
- [Cost](#cost)

## Specifying a functional objective

Protein function is not a property a generative model can be asked for directly. What a model can be conditioned on is a proxy, and the design problem is largely the problem of choosing a proxy that function follows from. Five specification types cover current practice.

**Geometric.** A set of atoms at prescribed relative positions: a catalytic triad's functional-group atoms, a metal coordination sphere, a helix to be presented on a scaffold. The design task is to build a protein that holds those atoms in that arrangement. This is the most precise specification available and the one the strongest methods consume (Ch. 137, Ch. 138).

**Interface.** A target structure and a surface patch on it. The task is to generate a protein whose surface is shape- and chemistry-complementary to that patch (Ch. 142).

**Functional annotation.** A keyword, EC number or family token. Cheap to specify, weak as a constraint — it names a class, not a reaction (Ch. 131).

**Oracle objective.** A differentiable or queryable model whose output is to be maximised: predicted binding affinity, predicted activity, predicted accessibility. Flexible and the most prone to reward hacking (Ch. 143).

**Natural-language.** A prose description of the desired structure or function (arXiv:2610.13917), with the model mapping text to design constraints. This removes the need for a task-specific input representation per design problem, at the cost of a specification whose precision is bounded by the text.

The practical hierarchy is that geometric specifications produce the highest wet-lab success rates and require the most prior knowledge, since someone must know which atoms in which arrangement produce the chemistry. Oracle objectives require the least prior knowledge and produce the most failures.

## Design-then-filter

Essentially every current pipeline has the same three-stage shape.

1. **Generate** many candidate backbones or sequences from a generative model conditioned on the specification.
2. **Design sequence** for each backbone with an inverse folding model (Ch. 132).
3. **Filter** by refolding each designed sequence with a structure predictor and keeping those that fold back to the intended backbone.

The filter is doing most of the work. Generators produce backbones that are frequently not designable — no sequence folds to them — and inverse folding produces sequences that frequently do not fold to the intended backbone. The filter's pass rate is typically a few percent, so the pipeline is a rejection sampler whose acceptance probability sets the compute cost.

The standard in-silico success criterion, established by RFdiffusion (Watson et al., *Nature* 2023) and used with minor variations throughout, is: a single-sequence AlphaFold2 prediction with predicted aligned error below 5, within 2 Å backbone RMSD of the design model globally, and within 1 Å on any scaffolded motif. For active-site scaffolding the criterion is tightened to catalytic-residue heavy-atom RMSD below 1.5 Å after backbone alignment, plus absence of ligand clashes under 1.5 Å (RFdiffusion2, bioRxiv 2025.04.09.648075).

```python
# The self-consistency filter. scRMSD and pLDDT/pAE thresholds are the entire
# in-silico gate for most campaigns; the exact thresholds decide the pass rate.
import numpy as np

def kabsch_rmsd(P, Q, idx=None):
    if idx is not None:
        P, Q = P[idx], Q[idx]
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))

def passes(design_bb, pred, motif_idx=None,
           pae_cut=5.0, global_rmsd_cut=2.0, motif_rmsd_cut=1.0):
    """design_bb, pred['coords']: (L, 3) CA coordinates. Motif RMSD is computed after
    global backbone alignment, not after aligning on the motif itself."""
    g = kabsch_rmsd(pred["coords"], design_bb)
    m = kabsch_rmsd(pred["coords"], design_bb, idx=motif_idx) if motif_idx is not None else 0.0
    return {"pae": float(pred["pae"].mean()), "scrmsd": g, "motif_rmsd": m,
            "pass": pred["pae"].mean() < pae_cut and g < global_rmsd_cut
                    and m < motif_rmsd_cut}
```

Aligning globally and then measuring motif RMSD is deliberate. Aligning on the motif and measuring motif RMSD asks only whether the motif's internal geometry is right; aligning globally asks whether the motif sits in the right place within a correctly-folded protein, which is the design requirement.

## In-silico versus wet-lab success

The two numbers differ by an order of magnitude or more, and conflating them is the commonest misreading of this literature. Representative measured values:

| Campaign | In-silico | Wet-lab |
|---|---|---|
| RFdiffusion unconditional monomers | high | 9 of 18 solubly expressed |
| RFdiffusion fold-conditioned TIM barrels | 42.5% | $\geq$8 of 11 soluble, thermostable, model-consistent |
| RFdiffusion symmetric oligomers | - | $\geq$87 of 608 correct oligomeric state (95% CI); 126 at 99% |
| RFdiffusion binders, 5 targets $\times$ 95 designs | - | 19% binding by single-point BLI at 10 µM |
| RFdiffusion Ni$^{2+}$ C4 designs | - | 37 of 44 correct state; 18 of 36 bound Ni$^{2+}$ by ITC |
| RFdiffusion2 active-site scaffolding | 41 of 41 | 4 of 96 retroaldolases active; 11 of 96 zinc hydrolases |
| ProteinMPNN on AF hallucinated backbones | - | 73 of 96 soluble, 50 of 96 correct oligomer |
| BoltzGen GyrA in-cell growth inhibition | - | 352 of 1,808 (19.5%) substantial inhibition |
| ESM3 esmGFP | - | 1 functional from ~200 across two rounds |

Three regularities. Binding is easier than catalysis: binder campaigns achieve ~19% wet-lab hit rates while enzyme campaigns achieve a few percent of designs with *any* detectable activity. Expression and folding are largely solved for well-formed backbones, and the remaining attrition is functional. And the gap between in-silico and wet-lab success is largest exactly where the in-silico criterion is furthest from the functional requirement — 41 of 41 active sites scaffolded to sub-1.5 Å geometry yields 4 of 96 active retroaldolases, because holding the atoms in place is necessary and far from sufficient for catalysis (Ch. 141).

## The filtering stack and its circularity

A full campaign applies filters in increasing order of cost:

1. Self-consistency refolding (ESMFold for throughput, AlphaFold2 for the shortlist).
2. Confidence metrics: pLDDT, pAE, ipTM for interfaces (Ch. 129).
3. Interface metrics: buried surface area, shape complementarity, hydrogen-bond satisfaction, unsatisfied buried polars.
4. Predicted binding affinity (Boltz-2's affinity module, bioRxiv 2025.06.14.659707; Ch. 130).
5. Developability and liability screens (Ch. 133).
6. Novelty and hazard screening against sequence and structure databases (Ch. 134).
7. Physics: minimisation, MD stability, free-energy calculation on the final few.

The circularity problem is that stages 1-4 are models trained on the PDB, and so are the generators. RFdiffusion is fine-tuned from RoseTTAFold; the filter is AlphaFold2; both learned from the same structures. A design that satisfies the filter has satisfied a model that shares the generator's inductive biases and blind spots, which inflates the pass rate relative to any physical criterion and means the filter cannot detect errors the two models make in common. The same failure in DNA design, where the shared resource is ENCODE rather than the PDB, is Ch. 154.

Three mitigations are available and all are partial.

**Architectural independence.** Filter with a predictor whose architecture and training differ from the generator's — ESMFold (single-sequence pLM trunk) against RFdiffusion (RoseTTAFold-derived), or a co-folding model from a different lineage (Ch. 130). Model-disagreement estimates across co-folding models (arXiv:2609.15552) show these error modes are genuinely partially independent.

**Physics.** Molecular dynamics stability and free-energy calculations (Ch. 206, Ch. 222) share no training data with any of the learned models. They are expensive and apply only to the shortlist, which is the right place for them.

**Experiment.** The only non-circular filter. The design of a campaign should be read as the allocation of a fixed number of wet-lab slots, and the role of the in-silico stack is to improve the hit rate within those slots — not to replace them.

## Diversity

A set of designs that all pass the filter and are all near-identical is one design tested many times. Campaign design therefore requires an explicit diversity objective, measured by pairwise TM-score or RMSD within the set, by clustering at a structural threshold, or by the Vendi score, which BoltzGen (bioRxiv 2025.11.20.689494) uses to compare design diversity against RFdiffusion and RFdiffusionAA across 110 targets at matched refolding quality.

Diversity matters because the filters are correlated with each other and partially wrong. If the failure mode is shared across a structurally homogeneous design set, all of them fail together; a diverse set hedges against a filter being wrong in one region of design space. In practice this means generating from many distinct backbones at low sampling temperature rather than many sequences from one backbone at high temperature (Ch. 132).

## Cost

A pipeline's cost is dominated by whichever stage has the lowest pass rate upstream of the most expensive stage. For a 200-residue BoltzGen design the reported per-design times are ~6 s generation, ~1 s inverse folding, ~36 s refolding, ~17 s affinity prediction, ~2 s analysis — so refolding dominates, and any filter applied before refolding that removes candidates cheaply pays for itself. RFdiffusion's 200-step default can be cut to ~50-75 steps with retained success rates, and reducing injected noise raises success at the cost of diversity; RFdiffusion3 (Butcher et al., bioRxiv 2025.09.18.676967) reports one-tenth the computational cost of its predecessors. Reinforcement post-training of all-atom generators is expensive precisely because long denoising trajectories must be rolled out, which is what search-augmented post-training methods attack (arXiv:2612.33788).

The structural consequence is that campaign design is a compute-allocation problem: generate broadly and filter cheaply first, or generate narrowly with a better-conditioned model and filter expensively. The second is currently winning, because conditioning has improved faster than filtering.
