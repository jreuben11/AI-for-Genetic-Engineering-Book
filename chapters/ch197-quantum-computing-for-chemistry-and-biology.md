# Chapter 197 - Quantum Computing for Chemistry and Biology

- [Mapping electrons to qubits](#mapping-electrons-to-qubits)
- [Variational algorithms, and why they stalled](#variational-algorithms-and-why-they-stalled)
- [Phase estimation and the fault-tolerant path](#phase-estimation-and-the-fault-tolerant-path)
- [The state-preparation bottleneck](#the-state-preparation-bottleneck)
- [What error correction costs](#what-error-correction-costs)
- [Molecules of biological size](#molecules-of-biological-size)
- [Quantum machine learning](#quantum-machine-learning)
- [A realistic assessment](#a-realistic-assessment)

Electronic structure is the textbook application for a quantum computer: the obstacle to exact classical solution is the exponential dimension of the many-electron Hilbert space, and a quantum register represents that space with a linear number of qubits. The argument is sound and has been known since Feynman. What has changed, and what this chapter is about, is that the field has moved from asking whether it is possible to asking whether it is worthwhile — and the honest current answer, for molecules of biological interest, is that classical methods are still cheaper almost everywhere.

## Mapping electrons to qubits

In second quantization the molecular Hamiltonian is

$$\hat{H} = \sum_{pq} h_{pq}\, a_p^\dagger a_q + \tfrac{1}{2}\sum_{pqrs} h_{pqrs}\, a_p^\dagger a_q^\dagger a_r a_s$$

over $N$ spin orbitals, with the one- and two-electron integrals computed classically at a chosen basis (Ch. 192). A fermion-to-qubit mapping turns the creation and annihilation operators into Pauli strings:

- **Jordan–Wigner**: one qubit per spin orbital, occupation stored locally, but a parity string of length up to $N$ attached to each operator, so operator weight is $O(N)$.
- **Bravyi–Kitaev**: weight $O(\log N)$, at the cost of a less readable encoding.
- **Parity** and various tapered encodings exploit particle-number and spin symmetries to remove two or more qubits outright.

Qubit count is therefore roughly twice the number of *active spatial orbitals*, which immediately frames the problem: the hard part of a biological system is choosing an active space that captures the chemistry (Ch. 192), and that choice is classical work that no quantum algorithm removes.

The Hamiltonian has $O(N^4)$ terms, and the constant matters for every algorithm that measures them.

```python
import numpy as np
from pyscf import gto, scf, mcscf
from openfermion import jordan_wigner, get_fermion_operator, count_qubits
from openfermionpyscf import run_pyscf

def active_space_cost(atom, basis, ncas, nelecas):
    """Qubit count, Pauli-term count and the 1-norm lambda that sets qubitization
    cost, for one active space. Run this before claiming a molecule is 'ready'."""
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    cas = mcscf.CASCI(mf, ncas, nelecas)
    h1, ecore = cas.get_h1eff()
    h2 = cas.get_h2eff().reshape(ncas, ncas, ncas, ncas)

    from openfermion import InteractionOperator
    # Spin-orbital integrals in physicist ordering.
    n_so = 2 * ncas
    one = np.zeros((n_so, n_so))
    two = np.zeros((n_so,) * 4)
    for p in range(ncas):
        for q in range(ncas):
            one[2 * p, 2 * q] = one[2 * p + 1, 2 * q + 1] = h1[p, q]
    for p in range(ncas):
        for q in range(ncas):
            for r in range(ncas):
                for s in range(ncas):
                    v = 0.5 * h2[p, s, q, r]
                    for sa in (0, 1):
                        for sb in (0, 1):
                            two[2 * p + sa, 2 * q + sb, 2 * r + sb, 2 * s + sa] = v

    ham = InteractionOperator(ecore, one, two)
    qop = jordan_wigner(get_fermion_operator(ham))
    coeffs = np.array([abs(c) for c in qop.terms.values()])
    return {
        "qubits": count_qubits(qop),
        "pauli_terms": len(qop.terms),
        "lambda_1norm": float(coeffs.sum()),      # sets QPE query count ~ lambda/eps
        "shots_for_1mHa": int((coeffs.sum() / 1.6e-3) ** 2),   # naive VQE estimate
    }
```

The `lambda_1norm` and `shots_for_1mHa` outputs are the two numbers that decide whether an algorithm is practical, and both are usually omitted from announcements.

## Variational algorithms, and why they stalled

The variational quantum eigensolver prepares a parameterized state $|\psi(\boldsymbol\theta)\rangle$ on hardware, measures $\langle \hat{H}\rangle$, and optimizes classically. It was designed for noisy intermediate-scale devices because the circuits are shallow and errors are partly absorbed into the variational parameters.

Three obstacles, all now well characterized:

- **Measurement cost.** Estimating the energy to precision $\epsilon$ requires $O(\lambda^2/\epsilon^2)$ shots, where $\lambda$ is the 1-norm above. For chemical accuracy on anything beyond a handful of orbitals, the shot count is astronomical even with grouping, shadow tomography, and optimal allocation. The `shots_for_1mHa` number above makes this concrete on any molecule of interest.
- **Barren plateaus.** For sufficiently expressive random ansätze the gradient variance decays exponentially in the number of qubits, so the optimization landscape is flat. Chemistry-motivated ansätze (UCCSD, ADAPT-VQE) partly avoid this by being structured rather than random — and the structure comes from classical chemical intuition.
- **Noise.** Without error correction, circuit depth is bounded by the coherence time, and a UCCSD circuit on a chemically interesting active space exceeds it by orders of magnitude.

No VQE experiment has produced a chemistry result beyond classical reach, and the consensus has moved: variational methods are a useful testbed and a source of state-preparation subroutines, not a path to advantage.

## Phase estimation and the fault-tolerant path

Quantum phase estimation extracts an eigenvalue of $e^{-i\hat{H}t}$ from a prepared eigenstate-overlapping input, with cost that scales polynomially in $N$ and as $1/\epsilon$ rather than $1/\epsilon^2$. It needs deep coherent circuits, so it needs error correction.

The algorithmic progress of the last several years is in how the Hamiltonian is *encoded*:

- **Trotterization** approximates $e^{-i\hat Ht}$ by a product of exponentials of the individual terms, with error controlled by the step size.
- **Qubitization** and linear combination of unitaries build a block encoding whose query complexity is $O(\lambda/\epsilon)$, which makes reducing $\lambda$ the primary target.
- **Double and tensor hypercontraction** factorize the two-electron integral tensor so the block encoding touches a far smaller object, cutting $\lambda$ and the gate count per query by orders of magnitude. **Sum-of-squares** and mixed sparse/factorized encodings (arXiv:2611.05603) are current refinements, and Givens-rotation circuits with angles held in quantum registers are the dominant remaining cost in these constructions (arXiv:2610.37847).

The resulting estimates have fallen dramatically — this is the field's real progress, and it has come from algorithms rather than hardware. The nitrogenase FeMo cofactor, the canonical target, went from an early estimate implying years of runtime to concrete modern figures: a recent compilation of the sum-of-squares block encoding onto superconducting cat qubits puts ground-state energy estimation for FeMoco-54 at 6,808 qubits in 23.6 hours (arXiv:2610.37840). Formal verification has reached these circuits too — a 76-orbital, 113-electron fixed-point FeMoco Hamiltonian with a Lean 4-certified 1 mHa RMS error bound (arXiv:2612.41007) — and cost reductions continue through subspace methods such as contextual subspaces (arXiv:2612.35351).

## The state-preparation bottleneck

Phase estimation returns the ground-state energy with probability equal to the squared overlap of the prepared state with the true ground state. If that overlap is $|\langle\psi_0|\psi_{\text{trial}}\rangle|^2 = s$, the algorithm must be repeated $O(1/s)$ times. For strongly correlated systems the Hartree–Fock overlap decays exponentially with system size, which is the same reason the system is hard classically.

This is the substantive argument against exponential quantum advantage in ground-state chemistry (Lee et al., arXiv:2208.02199, "Is there evidence for exponential quantum advantage in quantum chemistry?"): preparing a state with non-negligible overlap appears to be as hard as the classical problem, so the quantum speedup is over the *energy-estimation* step, not over the whole task. A polynomial speedup over a good classical method is still valuable; an exponential one has not been demonstrated for molecular ground states.

Consequently, state preparation is now a large fraction of the research effort, and classical methods supply the trial states: compiling classically optimized matrix product states into circuits (arXiv:2610.33834), spin-adapted preparation (arXiv:2611.30014), and symmetry projectors for $U(1)$ particle number and $SU(2)$ total spin as resource-efficient fault-tolerant primitives (arXiv:2601.08533). The pattern is that a quantum advantage in chemistry depends on a classical calculation good enough to start it.

## What error correction costs

A logical qubit at the error rates needed for these circuits requires on the order of $10^3$–$10^4$ physical qubits in the surface code at physical error rates near $10^{-3}$, and the non-Clifford gates — Toffoli or T — dominate the runtime because they require magic-state distillation. Resource estimates are therefore quoted in Toffoli or T counts and logical qubits, and translated to physical qubits and wall-clock time only under an assumed architecture and error rate. The translation is where estimates diverge, and improvements in codes change it: a denser planar surface code on a hex grid with up to 4.5× the encoding rate of a rotated surface code patch (arXiv:2605.30455) rescales every downstream figure.

Reading a resource estimate requires knowing which of these are assumed: the physical error rate, the code and its rate, the cycle time, the distillation factory's footprint, and whether the quoted qubit count includes it.

## Molecules of biological size

Three recent studies frame the state of the art better than any general claim.

**Warfarin hydroxylation by CYP2C9** (arXiv:2612.26986) is the clearest biological case study, and its result is a classical one. Large-scale coupled-cluster calculations — correlating 255 electrons in 834 orbitals in cc-pVDZ, with the protein as MM point charges — gave an electronic activation barrier of 20.17 kcal mol⁻¹, close to the activation free energies inferred from experimental kinetics. DMRG across 100 active orbitals confirmed substantial multiconfigurational character and showed that correlation *outside* the active space matters; combining both approaches gave barriers largely insensitive to active-space size. Classically optimized 100-qubit circuits reached squared overlaps above 91% with correlated reference states using fewer than 6,000 T gates. The authors' own framing is the right one: this establishes a stringent classical benchmark that a quantum calculation would have to beat.

**Glutathione reactivity** has been given a fault-tolerant resource estimate (arXiv:2612.16840) for a reaction that matters directly to covalent drug design (Ch. 171) — an example of the field moving from model systems to quantities a medicinal chemist would use.

**The price comparison** is the most useful single result. Koh, Gratsea, Zhang and Otten (arXiv:2611.34889) examined 26 benchmark instances — FeMoco, iron–sulfur clusters, cytochrome P450, ruthenium catalysts — with two selected-configuration-interaction solvers (SHCI and TrimCI), compared classical workloads against fault-tolerant resource estimates, and computed the break-even hourly price of a whole QPU. At an optimistic US\$7,000 per whole-QPU hour, against mid-range CPU clusters, classical computation remains cheaper for six of seven systems. FeMoco alone is sensitive to the classical method and the extrapolation strategy, which is to say the one system usually cited as the flagship application is the one where the classical reference is least settled.

And the classical baseline keeps moving: a new record variational energy certificate for the 76-orbital FeMoCo model was obtained via an AI-discovered orbital basis (arXiv:2612.39749). A quantum advantage argued against a stale classical number is not an advantage.

## Quantum machine learning

Claims of quantum advantage for machine learning on *classical* data should be treated with more scepticism still. Several early proposals were dequantized — classical algorithms with matching asymptotic scaling were found once the same data-access assumptions were granted — and quantum kernel methods face the same measurement-cost and trainability problems as VQE. No quantum machine-learning result on chemical or biological data has demonstrated an advantage over a classical model on the same task.

The exception worth watching is quantum data: using a quantum computer to generate high-accuracy labels for strongly correlated systems that classical reference methods handle poorly, then training a classical potential on them. Hybrid workflows along these lines have been proposed for precursor design (arXiv:2612.40116), and the logic is sound — the quantum computer substitutes for the reference method (Ch. 192), not for the learned model.

## A realistic assessment

- Chemistry on quantum computers is a fault-tolerant-era application. NISQ-era variational chemistry did not produce a result beyond classical reach and is not expected to.
- Resource estimates have fallen by many orders of magnitude, almost entirely through algorithmic improvement in Hamiltonian encoding. That progress is real and is the strongest reason for optimism.
- The exponential-advantage claim for molecular ground states is not established, because preparing a high-overlap initial state is itself hard. A polynomial advantage remains plausible and useful.
- The classical competition — selected CI, DMRG, AFQMC, coupled cluster with modern factorizations — is improving at the same time and currently wins on cost for nearly every benchmarked system of biological relevance.
- Near-term value for the subjects of this book is indirect: better reference data for learned potentials (Ch. 193, Ch. 194), and the classical-algorithm improvements that quantum resource estimation has forced.
- Industry engagement is real and is mostly benchmarking: randomized expectation-value algorithms have been evaluated by a consortium of pharmaceutical and industrial groups (arXiv:2610.16379), which is the appropriate posture — establishing what would have to be true, rather than claiming it is.

A broader survey of where quantum computing could contribute to simulation, and what stands in the way, is given by Scientific applications of quantum computing: challenges and opportunities (arXiv:2608.16568), and the sceptical counterpart is Quantum Advantage in Computational Chemistry? (arXiv:2508.20972). Both are worth reading before committing a research programme in either direction.
