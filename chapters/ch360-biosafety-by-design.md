# Chapter 360 - Biosafety by Design

- [Designing safety in rather than bolting it on](#designing-safety-in-rather-than-bolting-it-on)
- [The design decisions that determine the hazard](#the-design-decisions-that-determine-the-hazard)
- [Horizontal gene transfer](#horizontal-gene-transfer)
- [Environmental release modelling](#environmental-release-modelling)
- [Design review as a process](#design-review-as-a-process)
- [What this chapter does not cover](#what-this-chapter-does-not-cover)
- [The connection to the rest of this Part](#the-connection-to-the-rest-of-this-part)

## Designing safety in rather than bolting it on

Ch. 359 treats containment as a mechanism with a measurable escape frequency. This chapter is about the design decisions upstream of that: choices made while the system is being specified that determine what failure modes exist at all.

The organizing distinction:

**Intrinsic safeguards** are properties of the engineered system that make the hazardous outcome impossible or unlikely regardless of operator behaviour. A strain that cannot grow without a synthetic amino acid is intrinsically contained; a strain whose engineered pathway produces a non-hazardous product has no hazard to contain.

**Extrinsic safeguards** are properties of the surrounding process: containment level, waste inactivation, access control, personnel training, order screening. They are independent of the construct and they fail by procedural failure.

Neither substitutes for the other, and the useful design question is which failure modes each covers.

## The design decisions that determine the hazard

| Decision | Safer choice | What it eliminates |
|---|---|---|
| Chassis | a non-pathogenic, non-colonizing, well-characterized host | pathogenicity; environmental persistence |
| Host range of any vector | narrow-host-range origin and transfer functions | spread to unintended organisms |
| Selection marker | auxotrophic complementation or a non-antibiotic marker | antibiotic-resistance transfer to the microbiota (Ch. 355) |
| Mobility of the construct | chromosomal integration, no *oriT*, no mobilization functions | conjugative transfer |
| Dependence on supplied nutrients | obligate dependence on a synthetic or uncommon compound | growth outside the intended setting |
| Product identity | a product with no toxicity or ecological activity | the hazard itself |
| Pathway intermediates | avoid intermediates that are themselves hazardous | hazard during the process, not only in the product |
| Genetic stability | low burden, no repeats, IS-free host | loss of the safeguards along with the function (Ch. 356) |
| Reversibility | retained antibiotic sensitivity; an induced kill switch | inability to clear a deployed organism |

The marker choice is the clearest case of a decision that is free at design time and expensive afterwards. An antibiotic-resistance marker in a strain intended for the gut creates a horizontal-transfer hazard that no downstream containment addresses, and replacing it with auxotrophic complementation costs nothing but a different cloning strategy. Markerless strains are the standard for anything intended for release or administration, and retrofitting is a full rebuild.

## Horizontal gene transfer

The route by which an engineered sequence leaves the organism it was put into. Three mechanisms, with different design responses:

**Conjugation.** Plasmid transfer requiring an origin of transfer (*oriT*) and mobilization functions, either on the plasmid or supplied in trans by a resident conjugative element. Design response: omit *oriT*; use a non-mobilizable origin; integrate into the chromosome. Note that chromosomal integration does not eliminate conjugation — integrative conjugative elements and Hfr-type transfer move chromosomal DNA — but it reduces the frequency by orders of magnitude.

**Transformation.** Uptake of free DNA by naturally competent organisms, of which there are many in soil and the oral cavity. Design response: none that prevents uptake; the response is to ensure the taken-up sequence is not functional in a recipient, which is semantic or chemical containment (Ch. 342, Ch. 347).

**Transduction.** Phage-mediated transfer. Design response: a prophage-free host (Ch. 312); avoid sequences resembling phage packaging signals.

The quantitative design question is not whether transfer occurs — it does — but what the transferred sequence does in a recipient. A sequence that confers no advantage is not maintained; a sequence conferring antibiotic resistance is. This is why marker choice dominates the horizontal-transfer risk assessment.

```python
import numpy as np

def hgt_risk(construct, recipient_pool_size=1e12, transfer_rate_per_cell=1e-9,
             fitness_effect_in_recipient=0.0, generations=1000):
    """Expected number of recipients stably maintaining the construct.

    A transferred sequence with no fitness benefit is lost; one with a
    benefit is enriched. The maintained count is what matters.
    """
    transfers = recipient_pool_size * transfer_rate_per_cell
    if fitness_effect_in_recipient <= 0:
        # neutral or deleterious: lost at a rate set by its cost plus drift
        s = max(-fitness_effect_in_recipient, 1e-4)
        maintained = transfers * np.exp(-s * generations)
    else:
        maintained = transfers * min(
            recipient_pool_size,
            np.exp(fitness_effect_in_recipient * generations))
    return dict(initial_transfers=float(transfers),
                maintained_after=float(maintained),
                verdict=("enriched: the sequence spreads"
                         if fitness_effect_in_recipient > 0
                         else "lost: no selection to maintain it"))

print("antibiotic marker  :", hgt_risk(None, fitness_effect_in_recipient=0.05))
print("auxotrophic marker :", hgt_risk(None, fitness_effect_in_recipient=-0.02))
```

## Environmental release modelling

For a deliberate release — an agricultural inoculant, a bioremediation strain, an engineered insect or plant — the quantities that determine the outcome are ecological rather than molecular.

| Quantity | What it determines | How it is estimated |
|---|---|---|
| Survival and persistence in the target environment | how long the organism is present | microcosm and field studies; it is usually shorter than expected for a laboratory strain |
| Competitive fitness relative to residents | whether it establishes or is outcompeted | competition assays; the engineered burden usually makes it lose |
| Dispersal distance and mechanism | the spatial extent of the release | tracer studies; for microbes, wind, water and animal vectors |
| Horizontal transfer rate in situ | whether the construct outlives the organism | in-microcosm transfer assays with resident communities |
| Effect on the resident community | ecological consequence beyond the organism itself | community sequencing before and after |
| Reversibility | whether the release can be undone | usually not; this is the asymmetry that dominates the risk |

The irreversibility asymmetry is the structural feature of environmental release and the reason its risk assessment is different in kind from a contained process. A contaminated fermenter is autoclaved; a released organism that establishes is permanent. Design responses that address it directly: engineered dependence on an applied compound, so withdrawing the compound ends the release; a daisy-chain or self-exhausting drive architecture for gene-drive applications, so the modification spreads for a bounded number of generations and then stops; and a deliberately high fitness cost, so the organism is outcompeted once selection is removed, trading efficacy for self-limitation.

## Design review as a process

The engineering practice that makes the above operational:

1. **Hazard identification at specification time**, before any construct exists. What is the product, what is the chassis, what happens if the organism escapes, what happens if the construct transfers, what happens if the circuit misfires? This is cheapest at the point where alternatives are still free.
2. **Choose the least hazardous route that meets the specification.** A pathway to a non-toxic analogue, a non-colonizing chassis, an inducible rather than constitutive design.
3. **Design the safeguards into the construct**, so they are part of the build rather than added afterward, and so their fitness cost is accounted for in the design budget (Ch. 313, Ch. 356).
4. **Specify the safety measurements as release criteria**: escape frequency with its detection limit, horizontal-transfer challenge, genetic stability over the deployment duration.
5. **Independent review** proportionate to the hazard, with institutional biosafety review for work in the regulated categories.
6. **Re-review on modification**, because a construct's hazard profile changes with its payload and its chassis.

Step 4 is the one that connects this chapter to measurement: a safeguard that has not been measured is a design intention, and the measurements are the ones Ch. 359 specifies.

## What this chapter does not cover

Three things belong to governance rather than to design, and Part LXIII is their canonical treatment: the frameworks that decide which research requires oversight and at what level; synthesis order screening and the know-your-customer regime, including what it catches and the gaps in its coverage (Ch. 500); and the policy questions around dual-use research of concern, publication norms, and gain-of-function work.

This chapter also does not describe how to defeat any safeguard. The containment material here and in Ch. 359 is written as how the safeguards work, what their measured performance is, and where they fail as engineering — because a designer who does not know a mechanism's failure modes cannot design against them. Specific routes to defeating screening or to constructing hazardous agents are not within its scope, and the escape-route analyses cited (the Lon protease result, for instance) are reported because their authors published them as design guidance, which is what they are: the reason the final strains combined multiple redesigned enzymes was that the single-enzyme designs' escape route had been identified and closed.

## The connection to the rest of this Part

The chapters of Part XLIV describe one mechanism from four angles. Evolutionary instability (Ch. 356) says that costly functions are lost under selection. Continuous evolution (Ch. 357) and evolution as a design tool (Ch. 358) use that mechanism deliberately. Biocontainment (Ch. 359) is defeated by it, since every safeguard is a costly function. And biosafety by design is the response: choose designs whose safeguards are cheap, coupled to essential functions, or unnecessary because the hazard was designed out — because a safeguard that imposes a cost is a safeguard with an expiry date, and the date is set by the deployment's number of generations.
