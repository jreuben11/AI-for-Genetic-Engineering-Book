# Chapter 313 - Burden, Load, and Resource Competition

- [Three distinct couplings](#three-distinct-couplings)
- [The isocost line](#the-isocost-line)
- [A host-aware model](#a-host-aware-model)
- [Winner-take-all](#winner-take-all)
- [Growth feedback](#growth-feedback)
- [Burden biosensors and load-aware design](#burden-biosensors-and-load-aware-design)
- [What a design tool would need](#what-a-design-tool-would-need)

## Three distinct couplings

"Context dependence" in a living host decomposes into three mechanisms with different signatures and different remedies.

**Resource competition** — construct genes and host genes draw on the same finite pools of RNA polymerase, ribosomes, tRNAs, amino acids and ATP. Signature: expressing gene A reduces expression of unrelated gene B, symmetrically and without any designed connection. Remedy: reduce total demand, or use orthogonal machinery (Ch. 342), or add feedback that regulates demand.

**Retroactivity** — a downstream module's binding sites sequester an upstream module's output species, changing the upstream dynamics (Ch. 308). Signature: fan-out dependence; the driving module slows as more downstream sites are added, with the steady state unchanged. Remedy: insulating amplifiers with high gain and strong negative feedback (Ch. 308).

**Growth feedback** — expression burden slows growth, growth rate sets dilution of every species, so circuit state feeds back on its own effective degradation rate. Signature: bistability, hysteresis or oscillation appearing in a circuit with no designed feedback; circuit behaviour depending on medium and growth phase. Remedy: lower the burden, or design so that the circuit's operating point is insensitive to $\mu$.

Only the first two are usually modelled by design tools. The third is the one that produces qualitative, rather than quantitative, surprises.

## The isocost line

The simplest useful resource model treats translation as allocation of a fixed ribosome pool. Let gene $i$ have transcript abundance $m_i$ and ribosome affinity $\kappa_i$. With total ribosomes $R_T$ and free ribosomes $R$,

$$R_T = R + \sum_i \frac{R\, m_i}{\kappa_i} \;\Longrightarrow\; R = \frac{R_T}{1 + \sum_i m_i/\kappa_i},$$

and gene $i$'s synthesis rate is $\beta_i = k_i R\, m_i / \kappa_i$. Define the demand $J = \sum_i m_i/\kappa_i$. Then for any two construct genes,

$$\frac{\beta_1}{\beta_1^{\text{iso}}} + \frac{\beta_2}{\beta_2^{\text{iso}}} \approx 1$$

where $\beta_i^{\text{iso}}$ is gene $i$'s rate when expressed alone at maximal demand. This is the **isocost line**: within a fixed resource budget, the achievable expression of two construct genes lies on a line, not in a quadrant. It is measurable directly — co-express two reporters at varying induction and plot one against the other — and the measured curve is the host's resource constraint expressed in units of the experimenter's own reporters.

The consequence for logic circuits: a gate's ON level depends on how many other gates in the circuit are simultaneously ON, so the transfer function propagated by a compiler (Ch. 310) is the transfer function in the circuit's *least loaded* state. The OFF-state leak, by contrast, is nearly load-independent. Dynamic range therefore shrinks as circuit depth and width grow, which is the resource-level explanation for why multi-layer circuits degrade faster than part-level characterization predicts.

## A host-aware model

The standard mechanistic formulation couples a coarse-grained host — ribosomes, energy, a housekeeping proteome fraction, a transport/metabolism fraction — to the construct, with growth rate emerging as total translation flux rather than being imposed. The following is a compact, runnable version with the structure of the Weisse-class host-aware models (Weisse et al., *PNAS* 2015; see also arXiv:2004.00995 for burden prediction with host-circuit models): four host species plus an arbitrary construct, energy balance, and growth rate computed from translational flux.

```python
import jax, jax.numpy as jnp
from jax import jit
import diffrax

# Host parameters (coarse-grained; units are internal and self-consistent)
P = dict(
    s0=1.0e4,        # external substrate
    vt=726.0, Kt=1.0e3,          # transport
    vm=5800.0, Km=1.0e3, ns=0.5, # metabolism, nutrient efficiency
    gmax=1260.0, Kgamma=7.0,     # max elongation rate, energy threshold
    M=1.0e8,                     # total cell mass (amino acids)
    kb=1.0, ku=1.0,              # ribosome binding / unbinding
    dm=0.1,                      # mRNA degradation
    wr=930.0, we=4.14, wq=949.0, # max transcription rates r/e/q
    thetar=426.9, thetanr=4.38,  # transcription energy thresholds
    Kq=1.52e5, hq=4.0,           # q-sector autoinhibition
)

def host_rhs(t, y, args):
    (si, a, mr, mt, mm, mq, mc,
     cr, ct, cm, cq, cc,
     r, et, em, q, pc) = y
    p, wc, nc = args                      # construct: strength, length

    # elongation and growth rate
    gamma = p["gmax"] * a / (p["Kgamma"] + a)
    ttrate = (cq + cr + ct + cm + cc) * gamma
    lam = ttrate / p["M"]

    # fluxes
    nucat = em * p["vm"] * si / (p["Km"] + si)
    import_flux = et * p["vt"] * p["s0"] / (p["Kt"] + p["s0"])

    # transcription (energy-dependent, q autoinhibited)
    def w(wmax, theta):
        return wmax * a / (theta + a)
    wq_eff = w(p["wq"], p["thetanr"]) / (1.0 + (q / p["Kq"]) ** p["hq"])

    nr, nx = 7459.0, 300.0                # ribosome / other protein lengths
    def ribo(c, m, n):
        return (p["kb"] * r * m - p["ku"] * c - gamma / n * c - lam * c)

    d_si = import_flux - nucat - lam * si
    d_a = p["ns"] * nucat - ttrate - lam * a

    d_mr = w(p["wr"], p["thetar"]) - (p["dm"] + lam) * mr + gamma / nr * cr - p["kb"] * r * mr + p["ku"] * cr
    d_mt = w(p["we"], p["thetanr"]) - (p["dm"] + lam) * mt + gamma / nx * ct - p["kb"] * r * mt + p["ku"] * ct
    d_mm = w(p["we"], p["thetanr"]) - (p["dm"] + lam) * mm + gamma / nx * cm - p["kb"] * r * mm + p["ku"] * cm
    d_mq = wq_eff - (p["dm"] + lam) * mq + gamma / nx * cq - p["kb"] * r * mq + p["ku"] * cq
    d_mc = w(wc, p["thetanr"]) - (p["dm"] + lam) * mc + gamma / nc * cc - p["kb"] * r * mc + p["ku"] * cc

    d_cr, d_ct, d_cm, d_cq, d_cc = (ribo(cr, mr, nr), ribo(ct, mt, nx),
                                    ribo(cm, mm, nx), ribo(cq, mq, nx),
                                    ribo(cc, mc, nc))

    d_r = (gamma / nr * cr - lam * r - p["kb"] * r * (mr + mt + mm + mq + mc)
           + p["ku"] * (cr + ct + cm + cq + cc)
           + gamma / nr * cr + gamma / nx * (ct + cm + cq) + gamma / nc * cc)
    d_et = gamma / nx * ct - lam * et
    d_em = gamma / nx * cm - lam * em
    d_q = gamma / nx * cq - lam * q
    d_pc = gamma / nc * cc - lam * pc

    return jnp.array([d_si, d_a, d_mr, d_mt, d_mm, d_mq, d_mc,
                      d_cr, d_ct, d_cm, d_cq, d_cc,
                      d_r, d_et, d_em, d_q, d_pc])

def steady_state(wc, nc=300.0, t_end=1e5):
    y0 = jnp.array([1e3, 1e3] + [1.0] * 5 + [1.0] * 5 + [10.0, 1.0, 1.0, 1.0, 0.0])
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(host_rhs), diffrax.Kvaerno5(),
        t0=0.0, t1=t_end, dt0=1e-3, y0=y0, args=(P, wc, nc),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-6),
        max_steps=10**7,
        saveat=diffrax.SaveAt(t1=True))
    y = sol.ys[0]
    gamma = P["gmax"] * y[1] / (P["Kgamma"] + y[1])
    lam = (y[8] + y[7] + y[9] + y[10] + y[11]) * gamma / P["M"]
    return dict(growth_rate=float(lam), construct_protein=float(y[16]),
                free_ribosomes=float(y[12]), housekeeping=float(y[15]))

for wc in [0.0, 10.0, 100.0, 300.0, 1000.0]:
    s = steady_state(wc)
    print(f"w_c={wc:7.1f}  mu={s['growth_rate']:.4f}  "
          f"p_c={s['construct_protein']:.3e}  R_free={s['free_ribosomes']:.2f}")
```

Two behaviours fall out of this model that no part-level model produces. Construct protein yield is **non-monotonic** in construct promoter strength: past an optimum, increasing transcription lowers protein output, because the growth-rate collapse reduces ribosome supply faster than the added transcript increases demand share. And the *host*'s housekeeping sector contracts as construct demand rises, which is the mechanistic content of "burden".

## Winner-take-all

In circuits containing positive feedback, resource competition is not merely a quantitative perturbation. Consider two mutually non-interacting self-activating modules sharing a ribosome pool. Each module's gain depends on free ribosomes; free ribosomes fall as either module activates. The system acquires an effective mutual inhibition that no one designed, and for sufficient gain the symmetric state is unstable: one module captures the resource pool and the other is suppressed. This **winner-take-all** behaviour is the strongest form of modularity failure, because the circuit's logic is wrong rather than merely mistuned. Reported mitigations include splitting ribosome pools (arXiv:2009.00539), distributing modules across cell populations so that competition becomes inter-cellular rather than intra-cellular (Ch. 353), and closing CRISPRi-mediated negative feedback loops around each module so that each module's demand is self-limiting (bioRxiv 10.1101/2025.05.15.654351).

## Growth feedback

Growth rate enters every species' balance as a dilution term $-\mu x$. When $\mu$ is itself a decreasing function of circuit expression, a circuit with no designed feedback has an implicit negative feedback loop of gain $\partial \mu / \partial x$. For a self-activating gene this can create bistability where the isolated circuit has none; for a toggle switch it shifts the separatrix, so the switch's memory depends on the medium; for an oscillator it can suppress oscillation entirely or add a slow envelope. The qualitative character of the circuit therefore depends on a parameter the designer never specified.

The practical diagnostic: measure the circuit's behaviour at several growth rates set independently of the circuit (growth-phase dependence characterized in bioRxiv 10.64898/2026.10.09.752898) (chemostat dilution rate, carbon source quality, or temperature) and check whether the behaviour is a function of the induction level alone or of induction and $\mu$ jointly. A circuit whose behaviour collapses onto one curve as a function of induction is growth-robust; one that does not is reporting growth rate, not logic.

## Burden biosensors and load-aware design

Burden can be measured in the cell that carries it by reading a host stress reporter. The established construction places a fluorescent reporter under a host promoter that responds to heterologous expression stress — promoters in the σ32 heat-shock and the Cpx envelope-stress regulons are the ones used in practice — integrated at a fixed chromosomal locus so the sensor itself contributes negligible load. The sensor converts an otherwise invisible quantity into a time-resolved signal, which supports:

- **Screening at design time.** Build a panel of construct variants, measure burden, and select the variant achieving the specification at the lowest burden rather than the highest output.
- **Dynamic regulation.** Close a feedback loop from the burden sensor onto the construct's inducible promoter so that expression self-limits before growth collapses. This trades peak output for sustained output and, because evolutionary escape is driven by fitness cost, for genetic stability (Ch. 356).
- **Troubleshooting.** Distinguish "the circuit is mistuned" from "the host is dying", which look alike in an endpoint reporter measurement.

A load-aware objective for part selection, replacing the pure logic score of Ch. 310:

```python
def load_aware_score(logic_score, burden_proxy, growth_ratio,
                     alpha=1.0, beta=2.0, mu_floor=0.7):
    """Combine logic separation with measured burden.

    burden_proxy  : stress-reporter output, normalized to an empty-vector control
    growth_ratio  : mu(circuit) / mu(empty vector)
    """
    import math
    if growth_ratio < mu_floor:
        return 0.0                       # hard constraint: host must grow
    return (math.log(max(logic_score, 1e-12))
            - alpha * math.log(max(burden_proxy, 1.0))
            + beta * math.log(growth_ratio))
```

The hard floor on growth ratio matters more than the weighting: a circuit that halves the growth rate will be lost to mutation within the time it takes to characterize it, so no logic score compensates. Published burden-aware design in practice selects first on $\mu$, then optimizes logic within the surviving set.

## What a design tool would need

To predict composite behaviour under load, a user constraints file would have to carry, per gate: the transcriptional and translational demand it imposes in each state (not just its transfer function), its retroactivity coefficient at the characterized operator copy number, and the host's resource-supply curve $\mu(J)$ in the same units. None of these is present in current UCFs, and the first is measurable with existing methods — co-express a calibrated reporter and read its suppression — so the gap is one of convention rather than of capability. Ch. 334 treats the measurement programme this implies.
