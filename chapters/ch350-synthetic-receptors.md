# Chapter 350 - Synthetic Receptors

- [The design problem](#the-design-problem)
- [synNotch](#synnotch)
- [Soluble-ligand platforms](#soluble-ligand-platforms)
- [Phosphorylation-driven receptors](#phosphorylation-driven-receptors)
- [Protease-activity receptors](#protease-activity-receptors)
- [Comparing the platforms](#comparing-the-platforms)
- [Choosing a platform](#choosing-a-platform)

## The design problem

A synthetic receptor converts an extracellular binding event into an intracellular output, with specificity set by a swappable recognition domain and output set by a swappable effector. The requirements that make this hard: the resting state must be silent (low ligand-independent activity), activation must be ligand-dependent rather than overexpression-dependent, the mechanism must not depend on an endogenous pathway that varies between cell types, and the receptor must tolerate recognition-domain swapping without re-engineering.

No platform satisfies all four. The platforms differ in which they sacrifice.

## synNotch

The Notch receptor's native mechanism is mechanical: ligand binding followed by pulling force exposes a juxtamembrane cleavage site (S2) to ADAM metalloproteases, then γ-secretase cleaves within the transmembrane domain (S3), releasing the intracellular domain, which travels to the nucleus. synNotch replaces Notch's extracellular recognition domain with an antibody fragment, nanobody or other binder, and its intracellular domain with an orthogonal transcription factor (Gal4-VP64, tTA, or a dCas9 fusion).

| Property | Assessment |
|---|---|
| Modularity of input | high: nanobodies, scFvs and designed binders all work |
| Modularity of output | high: any orthogonal TF |
| Ligand requirement | the ligand must be **surface-bound**; soluble ligand does not activate, because force is required |
| Basal activity | significant and the main engineering problem; ligand-independent cleavage scales with expression |
| Orthogonality to host | uses endogenous ADAM and γ-secretase; otherwise orthogonal |
| Signal character | digital-like, irreversible per receptor; integrates over contact time |

The surface-bound requirement is a feature for cell–cell contact sensing and a limitation everywhere else, and it is the reason the soluble-ligand platforms below exist. The force dependence has been exploited as a measurement: synNotch receptors adapted to visualize immunoreceptor force transmission and downstream signalling in vivo (bioRxiv 10.64898/2026.06.26.734558) use the receptor's mechanosensitivity as the readout rather than as a constraint.

Basal activity is quantitatively the dominant problem in applications where the output is consequential. In synNotch-driven CAR circuits, ligand-independent CAR expression — leakiness — degrades the specificity the circuit was built to provide, and rational control of basal CAR expression has been shown to improve discrimination in inducible T-cell circuits (bioRxiv 10.64898/2026.08.28.747722). The mitigations are reducing receptor expression (which also reduces sensitivity), tuning the juxtamembrane region to raise the force threshold, and adding degradation control on the output (Ch. 351).

## Soluble-ligand platforms

**MESA (Modular Extracellular Sensor Architecture).** Two transmembrane chains, each with a binder for a different epitope of the same soluble ligand. One chain carries a protease; the other carries a protease cleavage site and a tethered transcription factor. Ligand binding dimerizes the chains, bringing protease and substrate together, releasing the TF. The mechanism is induced proximity, so soluble ligands work.

Design constraints: the two binders must bind non-overlapping epitopes, so the platform needs a ligand with two accessible epitopes or a pair of binders characterized for simultaneous binding; chain stoichiometry must be controlled, since excess of either chain raises background; and the protease must be orthogonal to the host (TEV and relatives, Ch. 333).

**GEMS (Generalized Extracellular Molecule Sensor).** Built on the erythropoietin receptor scaffold: a binder replaces the EPO-binding domain, and ligand-induced dimerization activates the receptor's associated JAK, which phosphorylates STAT, driving a STAT-responsive promoter. Sensitivity is high because it uses a natural amplifying cascade.

The cost is orthogonality: the output runs through endogenous JAK/STAT, so the receptor is coupled to endogenous cytokine signalling and its behaviour depends on the cell type's JAK/STAT state. Variants route the output through different endogenous pathways (MAPK, PI3K) to give a choice of downstream coupling, which trades one dependency for another.

**Synthetic GPCRs.** Chimeric G-protein-coupled receptors with engineered ligand specificity, coupling to designed G-protein chimeras, give programmable sensing with high amplification (bioRxiv 10.1101/2024.04.15.589622). Same trade: the amplification comes from the endogenous cascade, so the output is not orthogonal.

**Engineered cytokine receptors as biosensors.** Converting natural cytokine receptors into orthogonal synthetic biosensors (bioRxiv 10.1101/2024.03.23.586421) is the same architectural move with the specificity engineered at the receptor rather than at the binder.

**Receptors for soluble cell-to-cell communication.** Modular synthetic receptors that respond robustly to soluble ligands and activate cellular functions (bioRxiv 10.1101/2024.09.17.613377) target the gap synNotch leaves, which is the capability on which multicellular circuits depend (Ch. 353).

## Phosphorylation-driven receptors

The approach that addresses orthogonality directly. A receptor whose output is a phosphorylation event, using a phosphotransfer module imported from bacteria, is orthogonal to mammalian signalling by construction — mammalian cells have no cognate kinase, phosphatase or response regulator for a bacterial two-component system, so the module runs in parallel to everything endogenous (Ch. 333, Ch. 342).

**Phos-SynR** implements this: ligand binding drives association of two receptor chains, and the engineered bacterial phosphotransfer module converts that association into phosphorylation of a response regulator, which drives transcription. The module is designed to minimize crosstalk with endogenous mammalian signalling, which is the design objective the GEMS-class platforms concede.

The broader programme of engineering synthetic phosphorylation signalling networks in human cells (bioRxiv 10.1101/2023.09.11.557100) builds artificial networks from such modules, and engineered covalent modification cycles give robust and tunable signal processing on the same principle (bioRxiv 10.1101/2021.03.30.437779). The attraction beyond orthogonality is speed: phosphorylation operates on the timescale of seconds to minutes, against the tens of minutes of a transcriptional output.

## Protease-activity receptors

**ProNotch** converts extracellular protease activity, rather than ligand binding, into programmable transcriptional outputs (bioRxiv 10.64898/2026.06.01.728985). The input is therefore an enzymatic activity in the environment — relevant because protease activity marks tumour microenvironments, inflammation and tissue remodelling, and because an activity is a different kind of signal from a concentration: it integrates over time and reports a functional state rather than the presence of a molecule.

## Comparing the platforms

| Platform | Ligand type | Mechanism | Orthogonal output? | Amplification | Basal activity | Speed |
|---|---|---|---|---|---|---|
| synNotch | surface-bound | force → proteolysis | yes (orthogonal TF) | low | significant | tens of minutes to hours |
| MESA | soluble | induced proximity → proteolysis | yes (orthogonal TF) | low | moderate, stoichiometry-dependent | tens of minutes |
| GEMS | soluble | dimerization → JAK/STAT | no | high | low | minutes to tens of minutes |
| Synthetic GPCR | soluble | conformational → G protein | no | very high | low | seconds to minutes |
| Phos-SynR | soluble | association → bacterial phosphotransfer | yes | moderate | low by design | seconds to minutes |
| ProNotch | protease activity | cleavage → release | yes | low | design-dependent | tens of minutes |

The trade that structures the table: **amplification and orthogonality are in tension**. Platforms that use an endogenous cascade get the cascade's gain for free and inherit its context dependence; platforms that are orthogonal must supply their own gain, and a proteolytic release step has a gain of one. Phosphorylation-driven platforms sit between, because a kinase is catalytic — one activated kinase phosphorylates many substrate molecules — which is why they are the direction of current work.

```python
import numpy as np
from scipy.integrate import solve_ivp

def receptor_response(platform, ligand_nM, t_end_min=240,
                      receptor_nM=50.0, basal_fraction=0.02):
    """Compare platform architectures on gain, speed and basal activity.

    Proteolytic release: stoichiometric, one TF per receptor.
    Catalytic (kinase or cascade): one activated receptor modifies many substrates.
    """
    specs = dict(
        synnotch=dict(gain=1.0, k_act=0.02, basal=0.08, catalytic=False),
        mesa=dict(gain=1.0, k_act=0.05, basal=0.05, catalytic=False),
        gems=dict(gain=50.0, k_act=0.5, basal=0.01, catalytic=True),
        phos_synr=dict(gain=15.0, k_act=0.8, basal=0.01, catalytic=True),
    )[platform]
    L = ligand_nM * 1e-9
    Kd = 10e-9

    def rhs(t, y):
        active, output = y
        occupancy = L / (Kd + L)
        d_active = specs["k_act"] * (occupancy + specs["basal"]) * \
                   (receptor_nM * 1e-9 - active) - 0.01 * active
        d_output = specs["gain"] * active - 0.005 * output
        return [d_active, d_output]

    sol = solve_ivp(rhs, (0, t_end_min * 60), [0.0, 0.0],
                    method="LSODA", rtol=1e-9, atol=1e-18,
                    t_eval=np.linspace(0, t_end_min * 60, 500))
    y = sol.y[1]
    final = y[-1]
    t_half = sol.t[np.argmax(y >= 0.5 * final)] / 60 if final > 0 else None
    # basal: same simulation with no ligand
    sol0 = solve_ivp(rhs, (0, t_end_min * 60), [0.0, 0.0], method="LSODA",
                     rtol=1e-9, atol=1e-18)
    return dict(platform=platform, output=float(final),
                t_half_min=float(t_half) if t_half else None,
                signal_to_basal=float(final / max(sol0.y[1, -1], 1e-18)))
```

The `signal_to_basal` figure is the quantity that determines whether a receptor can gate a consequential output such as a CAR, and it is where synNotch's architecture is weakest and where the engineering effort of Ch. 351 is directed.

## Choosing a platform

1. **Is the ligand surface-bound or soluble?** This eliminates roughly half the options immediately.
2. **Does the application tolerate coupling to endogenous signalling?** For a research tool in one cell line, usually yes; for a therapy that must behave identically across patients and tissue states, no.
3. **How much gain is required?** A low-abundance antigen with a stoichiometric receptor gives a signal too small to drive a transcriptional output.
4. **What basal activity is tolerable?** A reporter tolerates a few percent; a cytotoxic output does not.
5. **What response time is required?** A transcriptional output takes hours to accumulate to a measurable level; a post-translational one responds in minutes (Ch. 333 for the per-layer delays behind both).

The answers rarely point at one platform, which is why realized therapeutic circuits combine them — a contact-dependent synNotch priming step feeding a CAR, which itself signals through endogenous T-cell machinery (Ch. 352).
