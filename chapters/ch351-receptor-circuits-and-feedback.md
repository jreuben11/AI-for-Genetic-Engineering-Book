# Chapter 351 - Receptor Circuits and Feedback

- [The missing regulation](#the-missing-regulation)
- [Negative feedback on receptor expression](#negative-feedback-on-receptor-expression)
- [Feedback architectures and what each delivers](#feedback-architectures-and-what-each-delivers)
- [Antigen-density discrimination](#antigen-density-discrimination)
- [Modelling as a design tool](#modelling-as-a-design-tool)
- [The open problem](#the-open-problem)

## The missing regulation

Natural receptors are regulated. A T-cell receptor engaging antigen triggers ubiquitination and internalization of itself, upregulation of inhibitory receptors (PD-1, CTLA-4), induction of SOCS proteins that damp the downstream cascade, and eventually activation-induced cell death. The result is a response that rises, peaks and resolves.

Engineered receptors have none of this. A CAR is a fusion of a binder to CD3ζ and a costimulatory domain, expressed from a constitutive promoter; synNotch is a fusion to an orthogonal TF, likewise constitutive. Neither is downregulated by its own activity, neither induces inhibitory partners, and neither resolves. The consequences:

| Absent regulation | Clinical or experimental consequence |
|---|---|
| Receptor downregulation on activation | sustained signalling; T-cell exhaustion; cytokine release |
| Ligand-independent (tonic) signalling control | chronic low-level activation drives differentiation and exhaustion before any antigen is seen |
| Adaptation to antigen level | no discrimination between high and low antigen density |
| Resolution of the response | no off switch once the antigen is cleared |

Tonic signalling deserves emphasis because it is an engineering artefact rather than a biological property: CARs with scFvs prone to self-association cluster in the absence of antigen and signal, and the resulting chronic activation is a major determinant of persistence and efficacy. The remedies are binder engineering to reduce self-association, lowering expression, and the feedback architectures below.

## Negative feedback on receptor expression

The direct fix: make receptor activation drive repression of the receptor's own expression. The circuit is an autonomous negative feedback loop whose setpoint is set by the loop's gain.

The realization using orthogonal microRNA (bioRxiv 10.64898/2026.05.22.727153): a synNotch receptor with an anti-eGFP nanobody (LaG17), a Notch transmembrane domain and a Gal4-VP64 effector, expressed in HeLa receiver cells, with membrane-tethered eGFP on K562 sender cells or plate-bound eGFP as the antigen. Activation drives Gal4-UAS expression of a tBFP reporter together with a synthetic microRNA, miR-FF3, embedded in a miR-30 backbone in the reporter's 3′ UTR. Mature miR-FF3 binds complementary target sites placed in the synNotch 3′ UTR.

Measured behaviour:

- With four tandem target sites, precursor miR-FF3 gave 2.8-fold repression of synNotch expression and 4.7-fold repression of tBFP signalling relative to zero target sites.
- Repression scaled with target-site number: one site gave 1.5-fold synNotch repression and 2.0-fold tBFP repression.
- Receptor activation raised mature miR-FF3 about 68.9-fold, and the induced miRNA reduced a reporter bearing target sites 3.0-fold.
- In the closed loop, synNotch repression peaked around 48 h; tBFP peaked around 48 h and then declined, with no significant difference between feedback and open-loop cells at 48 h but significantly lower tBFP in feedback cells at 96 h.
- An ODE model reproduced the transient, self-limiting response qualitatively, with 96.7% of parameter sets sampled over a twofold range giving a feedback ratio in the effective range (0.1–0.9).

Two caveats belong with those numbers. The work does not report a reduction in *basal*, ligand-independent synNotch activity — the fold changes are from precursor-transfection or ligand-activated conditions and should not be read as tonic-signalling reductions. And the antigen is an engineered eGFP ligand in HeLa cells, not a tumour antigen in primary T cells. The result establishes that an orthogonal miRNA loop produces tunable, antigen-responsive self-limiting receptor activity as a proof of principle, and the translation to a therapeutic cell type and antigen is a separate demonstration.

Why microRNA rather than a protein repressor: the loop acts post-transcriptionally on the receptor's own mRNA, so it is independent of the receptor's promoter and can be retrofitted to an existing construct by adding 3′ UTR target sites; the repression strength is set by the number of sites, giving a design dial; and the regulator is a short RNA, so the burden is small (Ch. 332).

## Feedback architectures and what each delivers

```python
import numpy as np
from scipy.integrate import solve_ivp

def receptor_feedback(topology, antigen_schedule, t_end_h=168,
                      k_syn=1.0, k_deg_r=0.05, k_act=0.5, k_deg_s=0.1,
                      k_fb=2.0, K_fb=1.0, n_fb=1.0, basal=0.05):
    """Compare feedback topologies on a receptor circuit.

    topology: 'open', 'mirna' (feedback on receptor mRNA),
              'degron' (feedback on receptor protein stability),
              'ifl' (incoherent feedforward on the output)
    antigen_schedule: callable t_hours -> antigen level in [0, 1]
    """
    def rhs(t, y):
        R, S, F = y                     # receptor, signal output, feedback species
        a = antigen_schedule(t / 3600.0)
        activation = k_act * R * (a + basal)

        if topology == "mirna":
            syn = k_syn / (1.0 + (F / K_fb) ** n_fb)
            dR = syn - k_deg_r * R
        elif topology == "degron":
            dR = k_syn - (k_deg_r * (1.0 + k_fb * F / (K_fb + F))) * R
        else:
            dR = k_syn - k_deg_r * R

        dS = activation - k_deg_s * S
        if topology == "ifl":
            dS = activation / (1.0 + (F / K_fb) ** n_fb) - k_deg_s * S
        dF = (k_fb * activation - 0.2 * F) if topology != "open" else -F
        return [dR, dS, dF]

    sol = solve_ivp(rhs, (0, t_end_h * 3600), [k_syn / k_deg_r, 0.0, 0.0],
                    method="LSODA", rtol=1e-9, atol=1e-14,
                    t_eval=np.linspace(0, t_end_h * 3600, 1000))
    S = sol.y[1]
    t_h = sol.t / 3600.0
    peak = float(S.max())
    final = float(S[-1])
    return dict(topology=topology, peak=peak, final=final,
                resolution_ratio=final / max(peak, 1e-12),
                time_to_peak_h=float(t_h[int(np.argmax(S))]))

pulse = lambda t: 1.0 if 24 <= t < 72 else 0.0
for topo in ("open", "mirna", "degron", "ifl"):
    print(receptor_feedback(topo, pulse))
```

The `resolution_ratio` is the metric that distinguishes the topologies: an open loop stays at its peak while antigen persists and decays only with the output's own half-life; a feedback loop on receptor expression produces a transient that resolves while antigen is still present, which is the behaviour the measurement above reports.

| Topology | Acts on | What it delivers | Cost |
|---|---|---|---|
| miRNA on receptor mRNA | receptor synthesis | self-limiting response; tunable by site number | slow (mRNA and protein turnover set the timescale) |
| Degron on receptor protein | receptor degradation | faster resolution | requires a degradation system (Ch. 333) |
| Incoherent feedforward on output | the output directly | adaptation; fold-change detection (Ch. 330) | does not reduce receptor-level signalling or exhaustion |
| Inhibitory receptor co-induction | downstream cascade | mimics natural resolution | couples to endogenous inhibitory pathways |
| Activation-induced promoter driving a safety switch | the whole cell | terminal; a kill switch, not regulation (Ch. 352) | irreversible |

## Antigen-density discrimination

A related failure of unregulated receptors: a CAR kills any cell expressing enough antigen to cross its threshold, and many tumour antigens are also present at lower density on healthy tissue. Discrimination by *density* rather than by presence requires a nonlinear response — an ultrasensitive or thresholded input–output relation.

Routes to it:

- **Low-affinity binders.** Reducing the binder's affinity raises the antigen density needed for sufficient receptor occupancy, shifting the threshold without changing the mechanism. The simplest route and the most used.
- **Cooperative receptor clustering.** A receptor requiring multivalent engagement responds nonlinearly to density.
- **Spatial regulation of signalling.** Controlling where the signalling domains sit relative to the immunological synapse makes activity depend on the geometry of engagement rather than on occupancy alone, enabling logic-gated activity (bioRxiv 10.64898/2026.05.22.726983).
- **Two-receptor AND logic.** Requiring two antigens (Ch. 352), which is discrimination by combination rather than by density.
- **Feedback-generated thresholds.** A negative feedback loop with sufficient gain creates a threshold below which the response is suppressed.

## Modelling as a design tool

Because receptor circuits have many parameters and few are independently measurable, sensitivity analysis is the practical way to decide what to engineer. Mathematical modelling and sensitivity analysis of synNotch-CAR T cells has been used to identify engineering targets for dynamic tunability (bioRxiv 10.64898/2026.03.31.715708), which is the same model-guided-tuning logic as Ch. 334 applied to a therapeutic circuit, with the difference that the cost of an unnecessary build cycle is far higher.

What such an analysis reliably identifies, and what it does not: it identifies which parameters the output is most sensitive to, which localizes engineering effort; it does not predict absolute behaviour, because the parameters are known only within broad ranges, and because the in vivo context — antigen density distribution, T-cell differentiation state, tumour microenvironment — supplies conditions the model does not contain.

## The open problem

Every architecture above regulates the *receptor*. None restores the full natural programme: graded antigen-density response, resolution after clearance, memory formation, and protection against exhaustion. Those are properties of an integrated cellular programme rather than of a receptor, and the engineering question is whether a synthetic circuit should attempt to reconstruct them or should instead couple into the endogenous programmes that already implement them — which reintroduces exactly the context dependence that orthogonality was meant to remove (Ch. 350). Ch. 352 takes up where that choice currently lands in therapeutic design.
