# Chapter 461 - Biofoundries

- [The equipment and what each contributes](#the-equipment-and-what-each-contributes)
- [The throughput envelope](#the-throughput-envelope)
- [Standardized protocols and why they are hard](#standardized-protocols-and-why-they-are-hard)
- [LIMS and provenance](#lims-and-provenance)
- [Cloud labs](#cloud-labs)
- [Designing a loop around the envelope](#designing-a-loop-around-the-envelope)

A biofoundry is a facility that executes design-build-test-learn cycles with automated equipment under software control. It is the physical substrate for everything in Part LVII: the methods of that Part assume an oracle that returns measurements, and a biofoundry is what that oracle is made of. Its throughput envelope is the hard constraint on every closed loop built on top of it.

## The equipment and what each contributes

**Liquid handling.** Pipetting robots are the core. Throughput is set by tip changes and travel, not by dispensing: a 96-channel head transferring a full plate in one operation is two orders of magnitude faster than an 8-channel head doing the same transfer column by column, and a protocol's design should minimize distinct transfers rather than volume moved.

**Acoustic dispensing.** Contactless transfer of nanolitre droplets by focused ultrasound (Echo-class instruments). Two consequences matter. Volumes fall from microlitres to nanolitres, cutting reagent cost — the dominant cost in most assembly and screening protocols — by two to three orders of magnitude. And there are no tips, so there is no tip cost and no carryover. The constraint is fluid compatibility: the instrument calibrates per fluid class, and a solution outside its calibrated classes transfers inaccurately or not at all.

**Thermocyclers, plate readers, incubators, shakers, centrifuges, sealers and peelers.** Individually unremarkable; collectively the integration problem, because each has a different control interface and a different physical footprint.

**Integration.** A robotic arm or a track moves plates between instruments under a scheduler. This is where a foundry differs from a collection of automated instruments, and it is the component that most often limits actual throughput — a scheduler that serializes a step every instrument could do in parallel loses most of the facility's capacity.

**Analytics.** Plate readers (absorbance, fluorescence, luminescence) are cheap and fast; flow cytometry gives single-cell resolution at moderate throughput; mass spectrometry (LC-MS, RapidFire, MALDI) gives chemical specificity at the cost of per-sample time; next-generation sequencing gives the highest information per sample with a turnaround of a day or more.

## The throughput envelope

The number that governs a closed loop's design is the cycle time, and it is set by biology, not by robotics.

```python
def dbtl_cycle_time(assembly_h=24, transformation_h=16, colony_growth_h=16,
                    verification_h=24, culture_h=48, assay_h=4,
                    analysis_h=2, parallelism=1.0, failure_retry_frac=0.2):
    """Wall-clock per DBTL round. Growth and verification dominate; adding
    robots does not shorten them."""
    serial = (assembly_h + transformation_h + colony_growth_h
              + verification_h + culture_h + assay_h + analysis_h)
    return {"serial_hours": serial,
            "days": serial / 24.0,
            "with_retries_days": serial * (1 + failure_retry_frac) / 24.0,
            "note": "Parallelism raises designs per round, not days per round."}

def designs_per_round(liquid_handler_plates_per_day=40, wells_per_plate=96,
                      steps_per_design=12, days_build=3, qc_fraction=0.25):
    """Capacity, in designs, of a build campaign."""
    transfers = liquid_handler_plates_per_day * wells_per_plate * days_build
    gross = transfers // steps_per_design
    return {"designs": int(gross * (1 - qc_fraction)),
            "qc_wells": int(gross * qc_fraction)}
```

A microbial DBTL round is roughly one to three weeks regardless of automation, because transformation, colony growth, verification and culture are biological processes with fixed durations. Automation increases *designs per round*, not rounds per year. This asymmetry is why the budget-allocation results of Ch. 460 favour few large rounds for microbial systems — the alternative is not available.

Mammalian systems are slower by a factor of two to four. Cell-free systems are faster by a factor of ten and are used as a biofoundry's fast lane precisely for that reason (Ch. 451).

## Standardized protocols and why they are hard

A protocol executed in two facilities should give the same result, and frequently does not. The sources of divergence are mundane and consequential: plate type and lot, incubator humidity and position effects, shaking amplitude, reagent lot, water quality, and the operator-equivalent details a human protocol leaves implicit. Cross-site reproducibility studies in synthetic biology have repeatedly found that the same construct measured in different labs gives results differing by amounts comparable to the effects being studied, and that the fix is *calibration to an absolute standard* rather than tighter protocol specification — fluorescence calibrated to fluorescein equivalents and cell counts to a bead standard, so that each site reports in absolute units rather than instrument units.

This matters directly for any model trained on foundry data: a model fitted across sites without calibration is fitting site identity, which is the heterogeneity problem of Ch. 15 with a physical cause.

**Protocol representation.** Autoprotocol, the Opentrons Python API, PyLabRobot and SiLA2 each express a protocol as a program rather than a document. The advantage is that an executable protocol is diffable, versionable, testable and generable (Ch. 469); the limitation is that each is tied to an instrument ecosystem, so portability remains partial.

```python
from opentrons import protocol_api

metadata = {"apiLevel": "2.16", "protocolName": "Golden Gate assembly, 96 reactions"}

def run(ctx: protocol_api.ProtocolContext):
    """Executable protocol: versionable, diffable, and the unit an agent emits.

    The transfer pattern is chosen to minimise tip changes, which dominate
    wall-clock time: one tip per source part across all destinations, rather
    than one tip per reaction.
    """
    tips = [ctx.load_labware("opentrons_96_filtertiprack_20ul", s) for s in (10, 11)]
    parts = ctx.load_labware("opentrons_24_tuberack_nest_1.5ml_snapcap", 4)
    plate = ctx.load_labware("biorad_96_wellplate_200ul_pcr", 1)
    mix = ctx.load_labware("opentrons_24_tuberack_nest_1.5ml_snapcap", 5)
    p20 = ctx.load_instrument("p20_single_gen2", "right", tip_racks=tips)
    tc = ctx.load_module("thermocyclerModuleV2")

    # Master mix first, one tip for the whole plate.
    p20.distribute(8.0, mix["A1"], [w.bottom(1) for w in plate.wells()],
                   new_tip="once", disposal_volume=2.0)

    # One tip per part, visiting every destination that part appears in.
    layout = {"A1": ["A1", "A2", "B1"], "A2": ["A1", "B2"], "A3": ["A2", "B1", "B2"]}
    for src, dests in layout.items():
        p20.pick_up_tip()
        for d in dests:
            p20.aspirate(1.0, parts[src]); p20.dispense(1.0, plate[d].bottom(1))
            p20.mix(2, 5.0, plate[d].bottom(1))
        p20.drop_tip()

    tc.close_lid()
    tc.set_lid_temperature(105)
    tc.execute_profile(steps=[{"temperature": 37, "hold_time_minutes": 5},
                              {"temperature": 16, "hold_time_minutes": 5}], repetitions=30)
    tc.set_block_temperature(60, hold_time_minutes=5)
    tc.set_block_temperature(4)
    tc.open_lid()
```

## LIMS and provenance

A laboratory information management system records what was done to what. For a closed loop it is not administrative overhead but the data layer: a model trained on foundry output needs, per measurement, the design that was built, the plate and well, the reagent lots, the instrument, the operator or run id, and the timestamp. Without those, batch effects cannot be modelled and cross-run comparison is uninterpretable.

The minimum useful schema:

```python
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class Measurement:
    """The record a model needs. Omitting the batch fields is the most common
    and most expensive data-engineering error in a biofoundry."""
    design_id: str                       # links to the design specification
    construct_hash: str                  # hash of the verified sequence, not the intent
    plate_barcode: str
    well: str                            # position effects are real and modellable
    run_id: str                          # batch unit for mixed-effects models
    instrument_id: str
    reagent_lots: dict[str, str] = field(default_factory=dict)
    assay: str = ""
    value: float = 0.0
    units: str = ""                      # absolute units, calibrated, not RFU
    replicate_group: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    verified: bool = False               # sequence-confirmed, not merely built
```

`construct_hash` versus `design_id` is the distinction that catches the field's most common silent error: the design that was intended and the construct that was built differ often enough — assembly errors, point mutations, partial inserts — that a model trained on intent rather than on sequence-verified reality is fitting noise. In the p-coumaric acid campaign of Ch. 448, of 440 screened strains per library, sequencing confirmed 189 correct in one library and 30 in the other, representing 91 and 24 unique designs. A pipeline keyed on intended design would have trained on 2.1 and 1.25 times more rows than it had distinct verified designs, with the duplication concentrated in whichever designs happened to assemble.

## Cloud labs

Commercial facilities execute protocols submitted remotely. The model is attractive — no capital cost, no maintenance, protocol-as-API — and its history is instructive: several high-profile cloud-lab ventures have closed, and the ones that persist tend to serve specific standardized workflows rather than arbitrary protocols. The binding difficulty is that arbitrary biology requires troubleshooting, and troubleshooting requires someone at the bench who can see the plate.

For a computational group, the practical use of a cloud lab is a well-defined, standardized, high-volume workflow: a library build, a plate-based assay, a sequencing submission. Novel method development remains a local activity.

## Designing a loop around the envelope

Three consequences of the above for anyone building a closed loop.

**Measure the assay before trusting the loop.** The replicate variance and the position effect of the facility's own assay set the information content of every round (Ch. 460). Running a null campaign — the same design in every well — is a day's work and is the cheapest derisking available.

**Key everything on verified sequence.** Build the pipeline so that no measurement enters the training set without sequence confirmation, and record construction attrition, which is the input to the realistic design-space size (Ch. 448).

**Plan rounds, not iterations.** The cycle time is biological. A loop designed for twenty rounds will not run twenty rounds; design for three to six, and spend the extra budget on designs per round.
