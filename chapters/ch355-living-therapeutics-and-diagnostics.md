# Chapter 355 - Living Therapeutics and Diagnostics

- [What a living device is](#what-a-living-device-is)
- [Chassis for living therapeutics](#chassis-for-living-therapeutics)
- [Sensing in vivo](#sensing-in-vivo)
- [Tumour-targeting strains](#tumour-targeting-strains)
- [Gut-resident recorders](#gut-resident-recorders)
- [The clinical and regulatory path](#the-clinical-and-regulatory-path)

## What a living device is

An engineered organism administered as a therapy or a diagnostic. The properties that distinguish it from a drug: it replicates, so dose is not fixed; it senses its environment and responds, so its activity is conditional; it persists or is cleared on its own schedule; and it can transfer genetic material to the resident microbiota.

Each property is simultaneously the reason to use a living device and a regulatory and safety problem.

| Property | Capability it enables | Problem it creates |
|---|---|---|
| Replication | a small administered dose becomes a sustained local source | dose is not controlled by the prescriber |
| Sensing | the therapy acts only where and when needed | sensor failure modes are unlike drug failure modes |
| Local production | high local concentration without systemic exposure | local concentration is not measurable in a patient |
| Colonization | sustained effect from a single dose | the organism must eventually be removable |
| Horizontal transfer | none | engineered genes may enter the resident microbiota (Ch. 360) |

## Chassis for living therapeutics

| Organism | Niche | Why chosen | Constraints |
|---|---|---|---|
| *E. coli* Nissle 1917 | gut | long safety record as a probiotic; genetically tractable | transient colonization; immunogenic in inflamed gut |
| *Lactococcus lactis* | gut, mucosa | GRAS status; secretion machinery; first engineered therapeutic bacterium in trials | poor part library; no colonization |
| *Bacteroides thetaiotaomicron* | distal gut | genuine long-term colonizer; abundant in humans | anaerobic handling; distinct promoter architecture; sparse parts (Ch. 312) |
| *Salmonella typhimurium* (attenuated) | solid tumours | accumulates in hypoxic tumour cores | virulence attenuation must be complete and stable |
| *Staphylococcus epidermidis* | skin | resident commensal; immune priming | limited engineering tools |
| Engineered yeast (*S. cerevisiae*, *S. boulardii*) | gut | eukaryotic secretion and glycosylation; resistant to bacteriophage | larger; does not colonize |

The colonization/tractability trade-off is the defining chassis problem. *E. coli* Nissle is easy to engineer and does not colonize durably, so a sustained effect requires repeat dosing. *B. thetaiotaomicron* colonizes for months to years and has a part library an order of magnitude smaller. Engineering effort has gone into building that library precisely because durable colonization cannot be engineered into a non-colonizer.

## Sensing in vivo

The sensor determines where and when the therapy acts, and the available sensors are the limiting factor.

| Signal | Sensor | Specificity |
|---|---|---|
| Hypoxia | FNR, NarK promoters | marks tumour cores and the gut lumen; not tumour-specific |
| Inflammation (tetrathionate, thiosulfate) | TtrRS, ThsSR two-component systems | reliable marker of gut inflammation |
| Nitric oxide | NorR, NsrR | inflammation |
| Lactate | LldR | tumour metabolism; also exercise and the gut |
| Bile acids, mucus glycans | cognate regulators | gut location |
| Quorum signals of a pathogen | the pathogen's own receptor | high specificity; requires the pathogen to be signalling |
| Specific metabolites | mined regulators (Ch. 337) | varies |
| Temperature | TlpA, RNA thermometers | externally controllable by focused ultrasound |
| Externally supplied inducer | arabinose, IPTG, tetracycline | controlled by the prescriber, not by the disease |

The pattern: the sensors with the best specificity report the *consequences* of disease (inflammation markers, hypoxia) rather than disease identity, so the therapy acts where the environment is abnormal. The sensors with prescriber control (inducer, temperature) sacrifice autonomy and gain controllability, which for a first-generation product is usually the right trade — an externally induced therapeutic has a dose–response the regulator can evaluate.

## Tumour-targeting strains

Attenuated *Salmonella* and other facultative anaerobes accumulate in solid tumours at ratios reported in the range of $10^3$–$10^5$-fold relative to normal tissue, because the hypoxic, necrotic, immune-excluded tumour core is a niche. Engineered payloads: cytotoxins, immunomodulatory cytokines, checkpoint blockers, prodrug-converting enzymes, and tumour-antigen delivery for vaccination.

Circuit design for this setting is driven by one dynamic: bacterial growth in the tumour is unstable, with lysis releasing both payload and endotoxin. Synchronized lysis circuits use quorum sensing to couple population density to a lysis gene, so the population grows, reaches a threshold, lyses to release payload, and regrows from survivors — producing periodic payload delivery from a self-limiting population. The design controls both payload release and the maximum population size, which is also the toxicity control.

```python
import numpy as np
from scipy.integrate import solve_ivp

def synchronized_lysis(t_end_h=120, mu=0.4, K=1e9, k_ahl=1.0,
                       k_ahl_deg=0.3, lysis_threshold=1.0, k_lysis=5.0,
                       payload_per_cell=1e-9, k_payload_clear=0.5):
    """Quorum-coupled lysis: population grows, lyses at threshold, regrows.

    Returns payload pulse train and peak population.
    """
    def rhs(t, y):
        N, A, P = y
        lysis = k_lysis / (1.0 + np.exp(-10.0 * (A - lysis_threshold)))
        dN = mu * N * (1 - N / K) - lysis * N
        dA = k_ahl * N / K - k_ahl_deg * A
        dP = payload_per_cell * lysis * N - k_payload_clear * P
        return [dN, dA, dP]

    sol = solve_ivp(rhs, (0, t_end_h * 3600), [1e5, 0.0, 0.0],
                    method="LSODA", rtol=1e-9, atol=1e-12,
                    t_eval=np.linspace(0, t_end_h * 3600, 3000))
    N, P = sol.y[0], sol.y[2]
    t_h = sol.t / 3600
    peaks = [i for i in range(1, len(P) - 1) if P[i] > P[i-1] and P[i] > P[i+1]
             and P[i] > 0.2 * P.max()]
    periods = np.diff(t_h[peaks]) if len(peaks) > 1 else np.array([])
    return dict(peak_population=float(N.max()),
                mean_population=float(N.mean()),
                n_payload_pulses=len(peaks),
                mean_period_h=float(periods.mean()) if len(periods) else None,
                peak_payload=float(P.max()))

print(synchronized_lysis())
```

The `peak_population` output is the safety-relevant quantity: a lysis circuit that fires at a lower AHL threshold caps the population lower, trading payload per pulse for a smaller maximum bacterial burden. This is the clearest case in the chapter of a circuit parameter mapping directly onto a clinical risk.

## Gut-resident recorders

A living diagnostic records an exposure in the gut and is read out from stool. The architecture is a sensor driving a memory element (Ch. 329): a recombinase or a bistable switch captures a transient exposure to an inflammation marker, a dietary compound or a xenobiotic, and the switch state is read later by plating, PCR or sequencing.

This is the application where engineered bacteria do something no other technology does: a transient, localized, intermittent signal inside a living gut is not otherwise measurable. Demonstrated recorders detect tetrathionate (inflammation) and have been read out from mouse and, in at least one case, human stool.

Design requirements specific to recording:

- **Memory must be stable without selection** for the transit time, which is days (Ch. 329).
- **The sensor's threshold must match physiological concentrations**, which are usually unknown in vivo and must be calibrated in the animal.
- **The readout must be quantitative**, which means the fraction of switched cells rather than the presence of switched cells, and therefore a sequencing or plating assay with a defined denominator.
- **The strain must survive transit** in sufficient numbers to be recovered.

## The clinical and regulatory path

A living therapeutic is regulated as a biological product, and the requirements that differ most from a small molecule:

| Requirement | Specific difficulty |
|---|---|
| Characterization of the product | the product is a living organism; identity includes the whole genome, verified for the engineered construct and for absence of unintended changes |
| Dose definition | colony-forming units administered, not the quantity present at the target; replication means the administered dose does not determine exposure |
| Genetic stability | the construct must be shown stable over the manufacturing process and the in vivo residence time (Ch. 356); this is a release and a clinical requirement |
| Shedding and environmental release | the organism will be shed; environmental fate must be addressed (Ch. 360) |
| Horizontal gene transfer | transfer of engineered sequence, especially antibiotic resistance markers, to the resident microbiota must be assessed; this is why markerless strains and auxotrophic selection are strongly preferred |
| Removability | a means of clearing the organism (antibiotic sensitivity retained, auxotrophy, an induced kill switch) must exist and be demonstrated |
| Potency assay | the assay must measure the engineered function, not viability, and must be quantitative |
| Containment | escape frequency is a measured quantity with a specified bound (Ch. 359) |

The genetic-stability requirement has the deepest design consequence. A construct imposing a fitness cost is lost on a timescale set by that cost and the number of generations (Ch. 356), and in the gut an organism undergoes many generations. A therapeutic circuit must therefore either impose a near-zero cost, be coupled to an essential function so that losing it is lethal, or be administered repeatedly so that loss does not accumulate. Design for evolutionary robustness is not an optional refinement in this setting; it is a release criterion.

**Where it stands.** Engineered *L. lactis* secreting IL-10 and other payloads has been through early clinical trials, with contained-release designs using thymidine auxotrophy. Engineered *E. coli* Nissle strains for metabolic disorders — degrading phenylalanine in phenylketonuria, consuming ammonia in urea-cycle disorders — have reached clinical trials, and these are the clearest near-term cases because the therapeutic action is enzymatic conversion in the gut lumen rather than a circuit-controlled response. Tumour-targeting strains with payload circuits are preclinical and in early trials. Gut recorders are preclinical with human-sample demonstrations.

The pattern across these: the programmes that have advanced furthest use the organism as a *localized production or conversion system* with simple or no circuit logic, and the programmes with sophisticated circuits are preclinical. That ordering reflects where the risk sits — a constitutive enzyme has one failure mode and a multi-input circuit has many — and it is the practical argument for keeping first-generation living therapeutics circuit-simple.
