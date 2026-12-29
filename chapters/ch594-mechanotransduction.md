# Chapter 594 - Mechanotransduction

- [Elements that respond to force](#elements-that-respond-to-force)
- [The molecular clutch](#the-molecular-clutch)
- [From adhesion to nucleus](#from-adhesion-to-nucleus)
  - [Compartment models](#compartment-models)
  - [Force on the nucleus](#force-on-the-nucleus)
- [Measuring force on a molecule](#measuring-force-on-a-molecule)
- [Causation and the nuclear readout](#causation-and-the-nuclear-readout)
- [Coupling to gene-regulatory models](#coupling-to-gene-regulatory-models)
- [Engineering force-gated receptors](#engineering-force-gated-receptors)

Mechanotransduction converts force into a biochemical state and then into a change of expression. Three processes are chained: force reaches a molecule, the molecule changes conformation, and the changed molecule alters signalling or transport. Each link can be measured, and evidence for one is routinely reported as evidence for the whole. The single-molecule energetics of force-dependent unfolding, channel gating and catch bonds are treated in Ch. 239 and their measurement in Ch. 591. What follows concerns the cell: how load is transmitted, how it is modelled, and what a nuclear readout can establish.

## Elements that respond to force

| Element | Load | Response | Quantity with a source |
|---|---|---|---|
| Talin and vinculin | Actin flow against integrin | Talin rod domains unfold and expose vinculin sites | About 2.5 pN mean tension across vinculin in stable focal adhesions (Grashoff et al., *Nature* 2010) |
| PIEZO1 | Membrane tension | Cation entry | Half-activation at 1.4 to 4.7 mN/m, depending on patch configuration and resting tension (Lewis and Grandl, *eLife* 2015) |
| Cadherin-catenin complex | Junctional actomyosin | α-catenin opens, recruits vinculin | Ch. 239 |
| Lamina and LINC complex | Cytoskeletal pull on the nucleus | Envelope tension, chromatin strain, lamin turnover | Lamin-A protein scales as tissue stiffness to the power 0.7 across tissues (Swift et al., *Science* 2013) |
| Nuclear pore complex | Envelope tension | Increased permeability | Direction of cargo shift depends on molecular weight and transport affinity (Andreu et al., *Nat. Cell Biol.* 2022) |

The PIEZO1 entry shows why a "threshold" needs its preparation attached. In one study and one cell line the half-activation tension was 1.4 mN/m after a pressure step that removed resting tension, 2.7 mN/m in cell-attached patches and 4.7 mN/m in excised inside-out patches. An independent study reported 5.1 mN/m in cell-attached patches and found that membrane blebs, which lack cortical cytoskeleton, activated at lower pressure (Cox et al., *Nat. Commun.* 2016). The channel is one protein; its operating point is set by membrane and cortex.

## The molecular clutch

Myosin pulls actin filaments rearward. Clutches made of talin and other adaptors connect the moving filament to integrins and the substrate. When clutches are engaged, retrograde flow slows and traction rises; when they fail, flow resumes. The motor-clutch model (Chan and Odde, *Science* 2008) makes this quantitative with a small set of parameters. Clutch $i$ is a spring of stiffness $\kappa_c$ that binds at rate $k_{on}$ and unbinds at the Bell rate

$$k_{off}^{*}=k_{off}\,e^{F_i/F_b},$$

the substrate is a spring $\kappa_s$ in series, and the filament velocity falls linearly with load from $v_u$ to zero at the total motor stall force $n_mF_m$.

Two regimes appear. On a stiff substrate, load on each clutch builds faster than new clutches can bind, so clutches fail one after another and the filament slips. On a soft substrate, load builds slowly, many clutches engage, and all fail together in a load-and-fail cycle. Mean traction peaks at the stiffness where the cycle time matches the time needed to bind the ensemble. The optimum moves to higher stiffness when clutches are strengthened and to lower stiffness when motors are strengthened, and it is more sensitive to clutch than to motor parameters (Bangasser et al., *Biophys. J.* 2013).

```python
import numpy as np


def motor_clutch(k_sub, rng, t_end=60.0, talin=False, n_m=50, f_m=2.0, v_u=120.0, n_c=50,
                 k_on=0.3, k_off=0.1, f_b=2.0, k_c=0.8, f_unfold=5.0, n_max=150, dt=2e-3):
    """Mean traction (pN) and retrograde flow (nm/s) for substrate stiffness k_sub (pN/nm).

    Base values are those tabulated by Bangasser et al. (2013). With talin=True an
    engaged clutch loaded beyond f_unfold recruits further clutches, standing in for
    unfolding followed by vinculin binding; a rupture below it removes them again.
    """
    x_c = np.zeros(n_max)                       # filament-side extension of each clutch, nm
    bound = np.zeros(n_max, bool)
    n = float(n_c)
    f_total, traction, flow = 0.0, 0.0, 0.0
    steps = int(t_end / dt)
    for step in range(steps):
        v = max(v_u * (1.0 - f_total / (n_m * f_m)), 0.0)
        x_c[bound] += v * dt
        nb = bound.sum()                        # force balance: k_sub*x_s = sum k_c*(x_c - x_s)
        x_s = k_c * x_c[bound].sum() / (k_sub + nb * k_c)
        f = np.where(bound, k_c * (x_c - x_s), 0.0)
        f_total = k_sub * x_s
        u = rng.random(n_max)
        off = bound & (u < 1.0 - np.exp(-dt * k_off * np.exp(np.minimum(f / f_b, 30.0))))
        on = ~bound & (np.arange(n_max) < int(n)) & (u < 1.0 - np.exp(-dt * k_on))
        if talin:                               # reinforcement and its loss, bounded by n_max
            n += 0.4 * np.count_nonzero(off & (f > f_unfold))
            n -= 0.4 * np.count_nonzero(off & (f <= f_unfold)) * (n > n_c)
            n = min(max(n, n_c), n_max)
        bound = (bound & ~off) | on
        x_c[on] = x_s                           # a new clutch binds unstrained
        x_c[~bound] = 0.0
        if step > steps // 4:
            traction += f_total
            flow += v
    m = steps - steps // 4 - 1
    return traction / m, flow / m


stiffness = np.logspace(-1.5, 2, 8)
for talin in (False, True):
    res = [motor_clutch(k, np.random.default_rng(3), talin=talin) for k in stiffness]
    print("talin reinforcement" if talin else "clutch only        ",
          " ".join(f"{r[0]:5.1f}" for r in res), "pN")
print("substrate stiffness", " ".join(f"{k:5.2f}" for k in stiffness), "pN/nm")
```

```text
clutch only          35.4  41.1  33.7  18.2  13.6  12.5  12.1  11.8 pN
talin reinforcement  33.6  42.3  54.6  81.6  83.2  80.8  82.5  81.1 pN
substrate stiffness  0.03  0.10  0.32  1.00  3.16 10.00 31.62 100.00 pN/nm
```

The first row peaks near 0.1 pN/nm and declines; with reinforcement it rises to a plateau. The reinforcement rule is a caricature with an arbitrary gain, so only the change of shape is meaningful. The biphasic curve of the bare clutch is seldom seen in cells. Elosegui-Artola et al. (*Nat. Cell Biol.* 2016) explain why: above a rigidity threshold talin unfolds before integrin releases, vinculin binds, and the adhesion is reinforced, so traction keeps rising. Traction of control and talin-depleted cells diverged above 5 kPa under their standard fibronectin coating, and the biphasic curve reappeared when talin was depleted. The threshold is a property of the preparation. It moved from 2 to 11 kPa as fibronectin coating rose from 1 to 100 µg/ml, and up again with partial myosin inhibition. A substrate stiffness is therefore not a dose of force: coating density and contractility decide what force it produces.

The spring constant $\kappa_s$ of the model is in pN/nm and the gel modulus is in kPa. Converting them requires an adhesion size, $\kappa_s\sim Ea$ for contact radius $a$ up to a geometric factor. Fits that leave that factor free absorb much of the discrepancy between model and data.

## From adhesion to nucleus

YAP and TAZ accumulate in the nucleus of spread, contractile cells and drive proliferation programmes through TEAD. MRTF is held in the cytoplasm by monomeric actin and released when actin polymerizes, activating SRF. Both report the state of the actin cytoskeleton, by different routes: MRTF responds to the monomer pool, YAP to stress fibres and Hippo kinases.

### Compartment models

Most published models are ordinary differential equations for a chain FAK, RhoA, ROCK and mDia, myosin and cofilin, F-actin, YAP. Substrate stiffness $E$ enters once, as a saturating activation of FAK. In Sun et al. (*Biophys. J.* 2016, arXiv:1604.03532) that term is a Hill function with coefficient 2 and half-saturation 25 kPa for cells on two-dimensional gels and 45 kPa for a mammary line in three dimensions. Of its rate constants, more than half are marked as estimated. The stiffness response of the whole network is set by one phenomenological function, and the biology downstream reshapes a curve whose midpoint was put in by hand.

Spatial versions add shape. Scott et al. (*PNAS* 2021) solve the network on cell geometries and conclude that cell and nuclear shape are major determinants of the YAP/TAZ response and that high stiffness alone is not enough to produce nuclear translocation. A later variant found the outcome sensitive to whether FAK activation is placed at the membrane or in the cytosol (Eroumé et al., *Biophys. J.* 2021).

A reduced model makes the identifiability problem plain. Take active adhesion signalling $a$, stress fibres $s$ and nuclear YAP fraction $y$:

$$\dot a=k_1\frac{E^2}{C^2+E^2}(1-a)-k_2a,\quad \dot s=k_3a(1-s)-k_4s,\quad \dot y=(k_5+k_6s)(1-y)-k_7y .$$

At steady state $y$ depends on $C$, on the gain $k_1/k_2$, and on ratios of the rest. A dose-response over stiffness cannot separate a cell that senses stiffness less well (larger $C$) from one with weaker adhesion signalling (smaller $k_1/k_2$).

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
NAMES = ["C", "k1/k2", "k3/k4", "k5/k7", "k6/k7"]


def yap_steady(log_theta, stiffness, contractility=1.0):
    """Nuclear YAP fraction; contractility scales stress-fibre assembly (blebbistatin < 1)."""
    c, g1, g3, g5, g6 = jnp.exp(log_theta)
    x = g1 * stiffness**2 / (c**2 + stiffness**2)
    a = x / (1.0 + x)
    s = contractility * g3 * a / (1.0 + contractility * g3 * a)
    z = g5 + g6 * s
    return z / (1.0 + z)


theta = jnp.log(jnp.array([25.0, 4.0, 2.0, 0.1, 2.0]))
gels = jnp.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0])
sigma = 0.03                                    # s.d. of a mean N/(N+C) ratio across replicates

designs = {
    "stiffness series": lambda p: yap_steady(p, gels),
    "+ graded blebbistatin": lambda p: jnp.concatenate(
        [yap_steady(p, gels, m) for m in (1.0, 0.3, 0.1)]),
}
for name, f in designs.items():
    jac = jax.jacobian(f)(theta) / sigma
    # A weak prior (s.d. 3 log units) keeps the covariance finite along flat directions.
    cov = jnp.linalg.inv(jac.T @ jac + jnp.eye(5) / 9.0)
    print(f"{name:22s}", "  ".join(f"{n}: x/{jnp.exp(s):.1f}" for n, s in zip(NAMES, jnp.sqrt(jnp.diag(cov)))))
```

```text
stiffness series       C: x/4.1  k1/k2: x/15.6  k3/k4: x/15.1  k5/k7: x/1.3  k6/k7: x/2.8
+ graded blebbistatin  C: x/3.0  k1/k2: x/15.5  k3/k4: x/1.9  k5/k7: x/1.1  k6/k7: x/1.2
```

The printed factors are one-standard-deviation multiplicative uncertainties under a prior of about 20-fold, so 15 means that the data taught almost nothing. Perturbing contractility fixes every parameter downstream of it and leaves the sensing pair $C$ and $k_1/k_2$ confounded. Separating those needs a direct readout of adhesion signalling, such as phosphorylated FAK. The general treatment is in Ch. 583.

### Force on the nucleus

The nucleus is loaded directly through the LINC complex. In magnetic twisting experiments on CHO cells, a 0.3 Hz oscillating stress of 15 to 17.5 Pa applied to integrin-bound beads stretched a labelled transgene locus and raised transcription of its *DHFR* reporter within 15 s. Loss of SUN1 and SUN2, lamins, emerin, HP1 or BAF abolished the response, loss of the lamin B receptor did not, and the authors state that chromatin decondensation cannot be excluded as a contributor (Tajik et al., *Nat. Mater.* 2016). That is a strong design, and it concerns one multicopy transgene.

Transport is a second route. Force on the nucleus increases nuclear pore permeability to passive diffusion and to facilitated import, with stronger dependence on cargo size for the passive route. The result is a zone of molecular weight and import affinity in which nuclear concentration rises with force. Changing the nuclear localization signal of twist1 altered its mechanosensitivity as predicted (Andreu et al., *Nat. Cell Biol.* 2022). A cargo can therefore be mechanosensitive with no force-sensing domain and no upstream signal. In consequence nuclear accumulation of a protein on stiff substrates is weak evidence that a specific pathway sensed stiffness, and a size- and affinity-matched inert cargo is the appropriate control.

## Measuring force on a molecule

A FRET tension sensor places an extensible peptide between two fluorophores inside a load-bearing protein. Tension lowers FRET, and an in vitro calibration by single-molecule force spectroscopy converts efficiency to force. Interpretation requires controls. A headless or tailless construct that cannot bear load sets the zero, a sensor at the terminus reports environment effects on the fluorophores, and intermolecular FRET in dense adhesions must be excluded. The value obtained is an average over loaded and unloaded copies in the diffraction-limited spot: a mean of 2.5 pN is compatible with every molecule carrying 2.5 pN and with a minority carrying several times that while the rest carry none.

The sensor is also a mechanical element. Comparing three vinculin sensors with different compliance, LaCroix et al. (*eLife* 2018) found that extension was conserved across sensors and force was not. If vinculin loading is controlled by extension, the force read out depends on the stiffness of the inserted spring, and forces from different sensors cannot be compared directly.

## Causation and the nuclear readout

The usual evidence for a mechanosensitive gene or cell state is a difference between soft and stiff hydrogels with YAP nuclear on the stiff one. Three observations limit what that supports.

**Stiffness is rarely the only change.** Raising crosslinker density changes pore size, ligand tethering, swelling and stress relaxation. Whether tethering matters independently has been tested by varying it up to 50-fold at constant stiffness, with no effect on osteogenic or adipogenic differentiation (Wen et al., *Nat. Mater.* 2014). Ligand density does matter for YAP: in stem cells the stiffness response of YAP disappeared at low and at high ligand density (Lee et al., *Biomaterials* 2019).

**Dimensionality reverses the sign.** Mesenchymal stem cells on gels showed more nuclear YAP/TAZ with increasing stiffness between about 1 and 20 kPa. Encapsulated in degradable gels, they showed the opposite trend, following spreading (Caliari et al., *Biomaterials* 2016).

**Correlated readouts can be separated.** Inhibiting actin branching reduced spreading and lowered force on talin, with little change in average traction and no significant change in YAP activation. The authors conclude that spreading acts on YAP indirectly and that molecular force in the adhesion is not the direct regulator (bioRxiv 2025.05.09.653153; reported from the abstract, not checked against the full text). An adhesion force reading is therefore not a proxy for YAP activity, or the reverse.

A causal claim needs an intervention on force that leaves chemistry and shape alone, or a manipulation of the mediator that breaks the link.

| Design | What it isolates | What remains open |
|---|---|---|
| Static stiffness series | Association at steady state | Ligand, porosity, spreading, selection over days |
| Gel softened in place | Timing within the same cells | Release of degradation products; loss of spreading |
| Magnetic or AFM load | Force at fixed substrate | Local, brief, few cells |
| Micropatterned area | Spreading at fixed stiffness | Shape and contractility covary |
| LINC disruption (DN-KASH) | Force transmission to the nucleus | Nuclear position and shape also change |
| Myosin inhibition | Contractility | Broad effects on division and trafficking |
| Synthetic force-gated receptor | A defined force threshold at one bond | Threshold is a rupture calibration |

Timing is the cheapest strong evidence. On polyacrylamide gels that soften in situ, adhesions beneath the nucleus disassembled within minutes and YAP/TAZ left the nucleus once stiffness fell below about 2 kPa (bioRxiv 2025.06.04.656127; the timing and threshold are from the abstract and were not checked against the full text). A response that requires hours is compatible with mechanics acting through proliferation or secreted factors.

Mediation analysis across single cells is weaker than it appears. YAP localization, spreading, nuclear height, density and cycle phase are all caused by contractility and by one another, so regressing expression on YAP with spreading as a covariate conditions on a node with several parents and children. The estimate is interpretable only if the graph is assumed, and hydrogel data alone do not determine the graph.

## Coupling to gene-regulatory models

Expression models trained on perturbation data (Ch. 571) have no mechanical input. Three ways to supply one exist, in increasing order of commitment. A mechanical covariate such as substrate stiffness or measured spreading can be added as a condition, which interpolates within the measured range and predicts nothing outside it. A mechanosensitive factor activity, YAP-TEAD or SRF target scores, can serve as a latent state driven by a compartment model as above. Or a mechanical simulation can supply stress or strain to each cell, which drives the regulatory model and receives active stress back (Ch. 575). The third is the only one that can represent feedback, and it imports every uncertain modulus of the mechanical model. In each case the interface is a function from stress or shape to factor activity, and it has been measured for very few factors. An unbiased inventory is becoming possible: proximity labelling in the nucleus combined with adjustable actomyosin contractility and mass spectrometry nominates proteins whose nuclear localization changes with load (bioRxiv 2025.09.17.676718; described from the abstract only).

## Engineering force-gated receptors

The Notch negative regulatory region unfolds under a pull of about 4 to 12 pN and exposes a protease site. Synthetic Notch receptors inherit this, so they are mechanical switches as well as ligand sensors: a soluble ligand that binds without pulling does not activate them. Fusing the regulatory region to an antibody fragment that clamps it closed raised the threshold above about 54 pN, and interface mutations filled in the range to give 14 variants with graded thresholds. Fibroblasts carrying them differentiated into muscle-like cells only above the set tension, and an incoherent feedforward circuit gave a band-pass response (Sloas et al., *Nat. Biotechnol.* 2023).

These receptors turn a correlational readout into an interventional one, because the transcriptional consequence of a defined tension at a defined bond can be chosen freely. Design has to respect the chain of bonds in series: the ligand-receptor bond, the ligand's anchor and the receptor's transmembrane anchorage must all outlast the domain that is meant to unfold. Thresholds are assigned by rupture of tension-gauge tethers, which depends on loading rate and duration, so a threshold in piconewtons is an effective value for the time over which cells pull.
