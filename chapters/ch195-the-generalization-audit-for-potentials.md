# Chapter 195 - The Generalization Audit for Potentials

- [Error is not one number](#error-is-not-one-number)
- [The reference database is not ground truth](#the-reference-database-is-not-ground-truth)
- [Where foundation potentials fail](#where-foundation-potentials-fail)
- [Fine-tuning can make things worse](#fine-tuning-can-make-things-worse)
- [Scaling laws](#scaling-laws)
- [Uncertainty and active rejection](#uncertainty-and-active-rejection)
- [The audit](#the-audit)

A foundation potential is sold on transferability, and the claim is tested by held-out energy and force errors on data drawn from the same distribution as training. That measurement answers a question nobody has: whether the model is accurate where it has already been. The question that matters is whether it is accurate on the geometries, compositions, and temperatures of the intended simulation, and whether it will say so when it is not.

## Error is not one number

Zirconia under tensile deformation is a clean test case because one physical process traverses five coordination regimes — bulk, slab, particle, neck, atomically thin wire. Benchmarking 26 pretrained MLIPs zero-shot on a geometry-stratified ZrO₂ dataset (Zanineli, Focassio and Schleder, arXiv:2608.06662) gave a mean aligned energy RMSE of about 20 meV atom⁻¹ and force RMSE of about 400 meV Å⁻¹ across all models, with the best (ORB-v3) at 6 meV atom⁻¹ and 197.3 meV Å⁻¹ — still above the force accuracy needed for quantitatively reliable dynamics. Disaggregated by geometry, bulk configurations were described best and necks worst, with wires and slabs substantially degraded. The pretraining corpora (Materials Project, Alexandria) are overwhelmingly periodic crystals, so under-coordinated and non-equilibrium environments are extrapolation.

The aggregate number concealed all of this. Reporting error by geometry class, composition class, and coordination number is the minimum, and doing so requires a stratified test set that deliberately contains the regimes the simulation will visit.

Comparing models fairly first requires removing the per-element energy conventions, which otherwise dominate:

```python
import numpy as np

def align_element_references(E_ref, E_pred, counts):
    """Fit per-element energy shifts on the TRAINING split only, then apply them
    to validation and test. counts: [n_structures, n_elements] atom counts.
    Without this, model comparison measures bookkeeping conventions, not the PES."""
    resid = E_ref - E_pred                       # total energies, same units
    shifts, *_ = np.linalg.lstsq(counts, resid, rcond=None)
    return shifts                                # [n_elements], energy per atom

def stratified_errors(E_ref, E_pred, F_ref, F_pred, counts, shifts, labels):
    """Per-class energy and force RMSE after reference alignment."""
    E_adj = E_pred + counts @ shifts
    natoms = counts.sum(axis=1)
    out = {}
    for cls in sorted(set(labels)):
        m = np.array([l == cls for l in labels])
        e = np.sqrt(np.mean(((E_adj[m] - E_ref[m]) / natoms[m]) ** 2)) * 1000
        f = np.sqrt(np.mean(np.concatenate(
            [(a - b).ravel() ** 2 for a, b in zip(F_pred[m], F_ref[m])]))) * 1000
        out[cls] = {"E_meV_per_atom": e, "F_meV_per_A": f, "n": int(m.sum())}
    return out
```

Fitting the shifts on the test split leaks; fitting them on train and applying them unchanged separates a systematic offset from configuration-dependent error, which is the comparison worth making.

## The reference database is not ground truth

Leaderboards rank by formation-energy MAE against one DFT database as though that database were exact. Independent high-throughput databases using the same functional disagree, because they differ in pseudopotentials, convergence settings, corrections, and elemental references. Hart and Pursley (arXiv:2610.30641) benchmarked fourteen uMLIPs on 1.45 million ordered intermetallics against AFLOW, which none had trained on, and measured that disagreement directly: for half the structures AFLOW, Alexandria, and OQMD differ by less than 6–8 meV atom⁻¹, but a minority differ by far more, raising the average to 16–30 meV atom⁻¹.

That disagreement is a floor on any model's measurable error. Re-referenced, the best uMLIP agreed with AFLOW as closely as Alexandria did, and the next four sat only 2–7 meV atom⁻¹ above the floor — so the leaderboard's ordering at the top is largely within the noise of the reference itself. Three apparent model failures in the same study — poorly correlated shear moduli, thousands of "bad" DFT references, and the leader's apparent margin — shrank or disappeared once the right control was applied.

Two methodological consequences. A low formation-energy MAE can come from sharing the reference database's per-element conventions, which is bookkeeping rather than a better surface. And because a per-element shift cancels exactly at fixed composition, the *ordering* a model predicts among competing structures at one composition is a property of its potential-energy surface and nothing else — which makes relative ordering the metric to trust.

## Where foundation potentials fail

Documented failure classes, each from a study that looked for it rather than averaging over it:

- **Under-coordinated and low-dimensional geometries**: necks, wires, nanoparticles (arXiv:2608.06662). The pretraining distribution does not contain them.
- **Disordered and amorphous phases**: disordered carbons, pure and O/H-containing, used precisely because out-of-domain reliability is otherwise hard to establish (arXiv:2610.26701); metallic glasses (arXiv:2611.34156); melt-quench workflows for amorphous structure generation, which have their own characteristic failures and patches (arXiv:2606.16385).
- **Multicomponent compositions** generated by compositional design, benchmarked on 7,599 systems to locate where the errors originate (arXiv:2610.09837).
- **Catalytic surfaces** beyond the training adsorbate–surface distribution (HetCat26, arXiv:2609.30621).
- **Molecular crystals of unusual chemistry**, such as high-energy materials in crystal structure prediction (arXiv:2609.07477).
- **2D allotropes**, where specialized MLIPs had already shown limited transferability (arXiv:2611.39533).
- **Charged and open-shell systems**, where neutral-ground-state assumptions break (Ch. 194).
- **Unphysical diatomics**, where the repulsive wall or the dissociation limit was never trained (Ch. 194).

**Benchmarks do not find these; they are found by looking.** MLIP Detective (arXiv:2609.08399) makes the search itself automatic, actively hunting configurations where models disagree or behave unphysically rather than scoring a fixed set — the right posture when the failure modes outside a predefined benchmark are the ones that end simulations.

## Fine-tuning can make things worse

Fine-tuning on target-domain data improves target-domain error and can degrade everything else. In the ZrO₂ study, fine-tuning on bulk configurations alone kept bulk error low while deteriorating slab, neck, and wire predictions, and wire-only fine-tuning improved wires while *increasing* energy error on several other geometries. Mixed-geometry fine-tuning across all five classes reduced cross-geometry variability, taking MACE force RMSE from roughly 100 to 70 meV Å⁻¹.

The sharper result is that better energies and forces do not imply better physics. The same study found zero-shot models gave the closest agreement with DFT phonon dispersions — ORB-v3 at 0.540 THz RMSE — and that fine-tuning *increased* that error to 3.067 THz, with from-scratch training at 10.446 THz, even though the fine-tuned models had lower force errors on the geometry-diverse test set. Phonons probe the curvature of the surface near equilibrium, and a fit that improves forces over a broad geometry range can flatten or distort that curvature. Surface energies moved the other way: adaptation improved them substantially over zero-shot (MACE fine-tuned to about 3.08% mean relative error; ORB trained from scratch to about 1.39%). And a 20 ps NVE trajectory on a neck structure distinguished models that static metrics ranked similarly — fine-tuned trajectories stayed bounded, zero-shot MACE showed a minor rearrangement, and from-scratch ORB ruptured.

So the model ranking and the right adaptation strategy both depend on which observable is being asked for, and there is no single best checkpoint for a system.

Delta-learning — fitting only the correction from the foundation model to the target level — is a simpler adaptation that keeps the pretrained surface intact by construction, and has been revisited in this light (arXiv:2612.23782). Retention-constrained fine-tuning, which penalizes drift from the pretrained predictions on near-equilibrium configurations, is the same idea applied inside the loss (arXiv:2610.35653).

## Scaling laws

Power-law returns from more data and more parameters hold within the ranges that have been measured (Ch. 194), and that is a narrower statement than it appears. MLIP corpora are heterogeneous and expensive, and equal numbers of structures do not carry equal information — a million relaxation frames from a crystal database and a million configurations sampling an amorphous phase are not interchangeable training budget. Whether the fitted exponents transfer across corpora and domains is open (arXiv:2611.15603), which means a scaling curve measured on a materials corpus is not a prediction of returns for a molecular one.

## Uncertainty and active rejection

Since the model cannot be trusted everywhere, it has to report where it is not trustworthy, and the signal has to be cheap enough to evaluate at every MD step.

Options, in rough order of cost:

- **Latent-space distance or extrapolation grade.** A scalar computed from the model's own internal representation, measuring how far the current environment is from the training manifold. GRACE foundation potentials carry such a grade internally (arXiv:2609.40060), which makes it free at inference.
- **Linear-algebraic indicators.** For a linear model (ACE, MTP), the leverage score of the current environment against the design matrix is exact and cheap, and is the basis of D-optimality active learning.
- **Evidential regression.** A second output head parameterizing a distribution over the prediction; tangent-plane formulations give better-calibrated atomistic uncertainties (arXiv:2605.12353), and kernel-based adaptive schemes (AdaptNTK, arXiv:2609.00488) use the model's neural tangent kernel.
- **Ensembles.** Several independently initialized models; the force disagreement is the most reliable indicator available and costs the ensemble size in inference.

**Active rejection** uses that signal during the simulation rather than afterwards: when uncertainty exceeds a threshold, the step is rejected, the configuration is referred to the reference method, and the model is updated or the trajectory is terminated. Applied to uMLIPs, this has been shown to let a model trained at a cheaper level operate reliably by catching the configurations where it would have been wrong (arXiv:2607.09456).

```python
import numpy as np
from ase.md.langevin import Langevin
from ase import units

class RejectionMonitor:
    """Ensemble force disagreement as an online trust signal. Attach to an MD run;
    it halts and records configurations the committee disagrees on."""

    def __init__(self, atoms, calcs, threshold=0.15, stride=10):
        self.atoms, self.calcs = atoms, calcs     # threshold in eV/A
        self.threshold, self.stride = threshold, stride
        self.flagged, self.step = [], 0

    def __call__(self):
        self.step += 1
        if self.step % self.stride:
            return
        forces = []
        for c in self.calcs:
            a = self.atoms.copy()
            a.calc = c
            forces.append(a.get_forces())
        forces = np.stack(forces)
        # Per-atom spread of the force vectors across the committee.
        spread = np.linalg.norm(forces.std(axis=0), axis=-1).max()
        if spread > self.threshold:
            self.flagged.append((self.step, spread, self.atoms.copy()))
            raise RuntimeError(
                f"step {self.step}: force disagreement {spread:.3f} eV/A "
                f"exceeds {self.threshold}; refer to reference method"
            )

dyn = Langevin(atoms, 0.5 * units.fs, temperature_K=300, friction=0.01)
monitor = RejectionMonitor(atoms, ensemble_calcs, threshold=0.15)
dyn.attach(monitor, interval=1)
dyn.run(200_000)
```

The threshold is set on a validation trajectory where the reference is available, by finding the disagreement at which the true force error crosses the tolerance — not guessed. A monitor with an unset threshold reports nothing useful.

Two cautions. Uncertainty estimates are themselves trained objects and are miscalibrated out of distribution in the same way the energy is, which is the circularity at the heart of the problem: the model is least able to tell you it is wrong exactly where it is most wrong. And held-out error has been shown to stop predicting simulation behaviour at current accuracies (arXiv:2610.00585), which motivates reference-free certification — checking physical consistency of the trajectory itself rather than comparing to labels.

## The audit

Before a potential is used for a result, in order:

1. **State the reference level** and confirm it can answer the question (Ch. 192).
2. **Confirm conservativity** if the trajectory's energy matters (Ch. 194).
3. **Pair-curve scan** over every element pair, compressed well inside equilibrium (Ch. 193).
4. **Stratified error** by geometry, composition, and coordination, after reference alignment, on a test set that includes the regimes the simulation will visit.
5. **Compare the error to the reference's own spread** where two independent databases exist; an error below that floor is not measurable.
6. **Property-level checks spanning the equilibrium distance**: elastic constants and phonons near equilibrium, surface or defect energies further out, and a short NVE trajectory of the actual system of interest. These rank models differently, and that is the information.
7. **Attach an uncertainty signal** and set its threshold against reference data.
8. **Re-run the property checks after any fine-tuning**, because adaptation that improves forces can destroy curvature.
9. **Simulate hotter and longer than production** and watch for drift, dissociation, and collapse.

A result that rests on steps 1–3 alone is a result about the benchmark. Finite-temperature behaviour in particular is not implied by a ground-state fit, and reconstructing the effective finite-temperature surface is becoming its own line of work (arXiv:2612.14588).
