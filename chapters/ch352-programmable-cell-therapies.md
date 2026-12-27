# Chapter 352 - Programmable Cell Therapies

- [The specificity problem](#the-specificity-problem)
- [Logic gates over antigens](#logic-gates-over-antigens)
- [Beyond killing: payload delivery](#beyond-killing-payload-delivery)
- [Safety switches](#safety-switches)
- [Manufacturing constraints shape the circuit](#manufacturing-constraints-shape-the-circuit)
- [What is in clinical use versus what is demonstrated](#what-is-in-clinical-use-versus-what-is-demonstrated)

## The specificity problem

A CAR directs a T cell to kill anything bearing its antigen. Tumour antigens are rarely tumour-specific — most are overexpressed self-antigens — so a single-input CAR has a therapeutic window set by the difference in antigen density between tumour and healthy tissue. On-target off-tumour toxicity is the direct consequence, and it is the reason CAR therapy has succeeded in B-cell malignancies, where ablating the healthy B-cell compartment along with the tumour is survivable, and has struggled in solid tumours, where the shared antigen is on an essential tissue.

Circuit engineering addresses this by making killing conditional on a *combination* of inputs rather than on one.

## Logic gates over antigens

| Logic | Implementation | What it buys | Failure mode |
|---|---|---|---|
| A AND B | synNotch(A) drives expression of CAR(B) | kills only cells bearing both | leaky CAR expression without A (Ch. 350); the priming is remembered, so a cell primed by A kills a B-only cell later |
| A AND B (same synapse) | split costimulation: CAR(A) gives CD3ζ only, chimeric costimulatory receptor(B) gives CD28/4-1BB | both signals needed at the same synapse; no memory of priming | partial activity from the CD3ζ-only receptor alone |
| A AND NOT C | CAR(A) plus inhibitory CAR (iCAR) against C bearing PD-1 or CTLA-4 domains | spares healthy tissue bearing C | iCAR inhibition is incomplete and local; requires C on all healthy tissue to be protected |
| A OR B | two CARs, or a tandem CAR with two binders | covers antigen-heterogeneous tumours; resists antigen escape | widens the off-tumour surface |
| Density threshold | low-affinity binder; spatial regulation of signalling (Ch. 351) | discriminates high from low antigen density | narrower window; sensitive to receptor expression level |

The AND gate's priming memory is the design subtlety that matters most. A synNotch(A)→CAR(B) circuit primes when the T cell contacts an A⁺ cell, and the resulting CAR persists for as long as the protein does — so the cell retains killing capacity for B⁺A⁻ cells for hours to days after leaving the A⁺ environment. For a circuit intended to confine killing to a tissue where A is present, that persistence is the leak. Mitigations: a degron on the CAR so it decays quickly when priming stops (Ch. 333), or the split-costimulation architecture, which requires simultaneity rather than sequence.

```python
import numpy as np
from scipy.integrate import solve_ivp

def and_gate_spatial_leak(residence_time_h, car_half_life_h,
                          synnotch_leak_fraction=0.05, t_end_h=120):
    """How long an A-primed cell retains killing capacity after leaving A+ tissue.

    Returns the fraction of peak CAR remaining over time and the window during
    which the cell can kill B+ A- cells.
    """
    k_deg = np.log(2) / (car_half_life_h * 3600)
    k_syn = 1.0

    def rhs(t, y):
        car = y[0]
        in_tissue = (t / 3600.0) < residence_time_h
        syn = k_syn * (1.0 if in_tissue else synnotch_leak_fraction)
        return [syn - k_deg * car]

    sol = solve_ivp(rhs, (0, t_end_h * 3600), [0.0], method="LSODA",
                    rtol=1e-9, atol=1e-14,
                    t_eval=np.linspace(0, t_end_h * 3600, 1000))
    car = sol.y[0]
    t_h = sol.t / 3600.0
    peak = car.max()
    kill_threshold = 0.3 * peak
    after_exit = t_h >= residence_time_h
    above = car[after_exit] >= kill_threshold
    window = float(t_h[after_exit][above][-1] - residence_time_h) if above.any() else 0.0
    return dict(peak_car=float(peak), off_tissue_kill_window_h=window,
                steady_leak_fraction=float(car[-1] / peak))

for hl in (2, 8, 24):
    print(f"CAR half-life {hl:2d} h ->", and_gate_spatial_leak(24, hl))
```

The `off_tissue_kill_window_h` output is what a degron buys: shortening the CAR's half-life from a day to a couple of hours collapses the window in which the circuit's AND logic is violated, at the cost of requiring continuous priming to maintain killing capacity.

## Beyond killing: payload delivery

A synNotch-driven output need not be a CAR. Locally induced payloads make the T cell a delivery vehicle whose cargo is released only in the target tissue:

- **Cytokines** (IL-2, IL-12, IL-15, IL-18) to remodel the tumour microenvironment. IL-12 is the clearest case for local rather than systemic delivery, since systemic IL-12 is toxic at therapeutic doses.
- **Bispecific T-cell engagers** secreted locally, recruiting unmodified T cells.
- **Checkpoint-blocking antibodies** secreted into the tumour rather than administered systemically.
- **Chemokine receptors** to improve trafficking into solid tumour.

The design requirement in each case is that the payload's local concentration be therapeutic and its systemic concentration not be toxic, which depends on secretion rate, tissue retention and clearance — pharmacokinetic quantities that the circuit design controls only indirectly through expression level.

Synthetic paracrine signalling extends this to spatial coordination among engineered cells in vivo: a bio-orthogonal paracrine system allows a potent response to be confined spatially, in the way the immune system confines inflammation (bioRxiv 10.64898/2026.06.26.734902). This is the therapeutic form of the multicellular logic of Ch. 353.

## Safety switches

Every engineered cell therapy needs a way to stop it. The options, with their response times and completeness:

| Switch | Mechanism | Time to effect | Completeness |
|---|---|---|---|
| iCasp9 / inducible caspase-9 | rimiducid-induced dimerization triggers apoptosis | hours | high, but not absolute; a surviving fraction remains |
| Truncated EGFR (EGFRt) / CD20 tag | antibody-mediated depletion (cetuximab, rituximab) | days | depends on effector function in the patient |
| Degron on the CAR | small-molecule-controlled CAR degradation | hours | reversible: a pause rather than a stop (Ch. 333) |
| Transcriptional off-switch on the CAR | small molecule represses CAR expression | hours to days | reversible; limited by existing CAR protein |
| mRNA-delivered CAR | transient expression by construction | days | no switch needed; requires repeat dosing |
| Dual switch (kill plus degron) | layered | both timescales | the architecture used in practice |

The design distinction that matters clinically: an *off* switch pauses the therapy and a *kill* switch ends it. Cytokine release syndrome calls for a pause, because the cells are working and the response needs damping; an off-target toxicity that does not resolve calls for a kill. A circuit with only one of the two forces the wrong response to one of these situations.

Reversibility has a second value: a degron-controlled CAR can be held off during manufacturing and early expansion, reducing tonic signalling-driven exhaustion before infusion (Ch. 351), then switched on.

## Manufacturing constraints shape the circuit

The circuit a therapy can use is bounded by what can be delivered to and expressed in a primary T cell under clinical manufacturing conditions.

| Constraint | Limit | Circuit consequence |
|---|---|---|
| Lentiviral payload capacity | roughly 8–9 kb of transfer genome; packaging efficiency falls with size | a synNotch plus a CAR plus a safety switch plus regulatory elements approaches the ceiling; promoters and insulators compete with payload |
| Copy-number heterogeneity | transduction gives a distribution of integrations | circuit stoichiometry varies cell to cell; dosage-invariant architectures help (Ch. 349) |
| Integration site heterogeneity | semi-random lentiviral integration | expression varies; silencing varies; a genotoxicity risk |
| Manufacturing duration | days of expansion | the construct must be stable and non-silencing over that time, under no selection (Ch. 349) |
| Primary cell transfection efficiency | lower than cell lines; electroporation is toxic | non-viral delivery (transposons, nuclease-mediated knock-in) trades efficiency for site control |
| Release testing | identity, potency, sterility, replication-competent virus | every additional component adds a characterization burden |
| Cost of goods | autologous manufacturing per patient | complexity has a direct per-dose cost |

Payload capacity is the hard ceiling, and it is why most clinical circuits are one or two components rather than the multi-layer architectures that work in cell lines. Site-specific knock-in — inserting the CAR into the *TRAC* locus with a nuclease and a homology template — addresses copy number, integration site and expression regulation simultaneously, at the cost of lower efficiency and a more complex process, and it places the construct under endogenous *TRAC* regulation, which supplies the activation-dependent downregulation that a constitutive promoter does not (Ch. 351).

## What is in clinical use versus what is demonstrated

**In patients.** Single-input CARs with a costimulatory domain; iCasp9 and EGFRt safety switches; *TRAC*-locus knock-in; mRNA-delivered transient CARs.

**In clinical trials.** Logic-gated designs including synNotch-primed CARs — "prime-and-kill" synNotch-CAR T cells for glioblastoma have been studied with post-infusion single-cell transcriptomics (bioRxiv 10.64898/2026.03.26.713760) — and locally secreted payloads.

**Demonstrated preclinically.** Three-input logic; density discrimination by spatial signalling regulation; autonomous feedback on receptor activity (Ch. 351); in vivo spatiotemporal reprogramming of solid tumours to supply a synthetic antigen for targeting (bioRxiv 10.64898/2026.12.10.773015), which inverts the problem by writing the antigen rather than finding one.

**Not demonstrated.** Circuits with more than a few layers in primary cells; reliable prediction of in vivo circuit behaviour from in vitro characterization; durable function in solid tumours.

The gap between the second and fourth rows is where the field's effort sits, and the binding constraints are the ones in the manufacturing table rather than the circuit designs themselves.
