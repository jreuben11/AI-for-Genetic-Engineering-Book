# Chapter 469 - Protocol Generation and Execution

- [Representation languages](#representation-languages)
- [Generation from natural language](#generation-from-natural-language)
- [Protocol-understanding benchmarks](#protocol-understanding-benchmarks)
- [Error detection and recovery](#error-detection-and-recovery)
- [Provenance capture](#provenance-capture)
- [Cross-site reproducibility](#cross-site-reproducibility)

A protocol is the interface between an experimental intention and a physical action. Generating one from natural language, representing it so a machine can execute it, detecting errors in it, and reproducing it across sites are four distinct problems, and the field's progress on them is uneven: representation is largely solved, generation is partly solved, error detection is poorly solved, and cross-site reproducibility is a measurement problem that no representation fixes.

## Representation languages

**Autoprotocol** is a JSON-based language specifying instructions over a defined set of operations (pipette, incubate, spin, measure) against addressable containers. It was built for cloud execution, so it is instrument-agnostic by design and correspondingly restrictive — an operation not in the vocabulary cannot be expressed.

**The Opentrons Python API** is the opposite trade: a general-purpose language with a library, so anything expressible in Python is expressible, and portability is limited to Opentrons hardware. **PyLabRobot** generalizes that model across vendors with a common abstraction over liquid handlers and plate readers, which is the most promising route to portability because it keeps the expressiveness of a general language.

**SiLA 2** standardizes instrument *interfaces* rather than protocols — a device exposes typed, discoverable commands over gRPC — so it solves the driver-integration problem beneath the protocol layer.

**SBOL** (Ch. in Track F) describes genetic designs rather than procedures, and the pairing of an SBOL design with an executable protocol is the complete specification of a build.

```python
from dataclasses import dataclass, field

@dataclass
class ProtocolStep:
    """Vendor-neutral intermediate representation.

    Generation targets this; compilation targets a vendor API. Separating the
    two means a generated protocol can be validated once and executed anywhere,
    and that validation errors are reported against the scientific intent
    rather than against vendor-specific syntax.
    """
    kind: str                              # transfer | incubate | mix | measure | seal
    params: dict
    requires: tuple[str, ...] = ()         # step ids this depends on
    step_id: str = ""
    time_critical_s: float | None = None   # max delay before the next step
    notes: str = ""

def compile_to_opentrons(steps: list[ProtocolStep]) -> str:
    """Emit an Opentrons protocol from the neutral IR."""
    lines = ["from opentrons import protocol_api",
             "metadata = {'apiLevel': '2.16'}", "", "def run(ctx):"]
    for s in steps:
        if s.kind == "transfer":
            lines.append(f"    pipette.transfer({s.params['volume_ul']}, "
                         f"{s.params['src']}, {s.params['dst']}, new_tip='{s.params.get('tip','once')}')")
        elif s.kind == "incubate":
            lines.append(f"    ctx.delay(minutes={s.params['minutes']})"
                         f"  # {s.params.get('temperature_c', 'ambient')} C")
        elif s.kind == "mix":
            lines.append(f"    pipette.mix({s.params['repetitions']}, "
                         f"{s.params['volume_ul']}, {s.params['well']})")
        elif s.kind == "measure":
            lines.append(f"    reader.read(mode='{s.params['mode']}', "
                         f"wavelength={s.params.get('wavelength_nm')})")
    return "\n".join(lines)
```

## Generation from natural language

An agent converting "assemble these six parts by Golden Gate and transform into competent cells" into an executable protocol must supply everything the sentence omits: volumes, molar ratios, enzyme and buffer, thermocycling profile, recovery time, plating density. Those omissions are where protocol generation succeeds or fails, because each is a decision with a conventional answer that appears in protocols the model has read, and a context-dependent correct answer that does not.

What generation does reliably: produce a protocol that is syntactically valid, uses plausible parameters drawn from published protocols, and executes. What it does unreliably: adapt parameters to the specific construct sizes, part concentrations, or instrument constraints at hand; respect a stated deviation from convention; and get the arithmetic right — molar ratio calculations from concentration and length are a recurring error source and are exactly checkable.

```python
def golden_gate_molar_setup(parts: list[dict], vector: dict, total_ul: float = 15.0,
                            insert_vector_ratio: float = 2.0, vector_fmol: float = 20.0):
    """Compute transfer volumes from concentrations and lengths.

    parts/vector: {'name', 'ng_per_ul', 'length_bp'}
    The arithmetic an agent most often gets wrong: fmol from ng requires the
    length, and a ratio specified in molar terms is not a ratio of volumes.
    660 g/mol per bp for double-stranded DNA.
    """
    def fmol_per_ul(x):
        return x["ng_per_ul"] * 1e6 / (x["length_bp"] * 660.0)   # ng->fmol
    v_vec = vector_fmol / fmol_per_ul(vector)
    rows = [{"name": vector["name"], "volume_ul": round(v_vec, 2),
             "fmol": vector_fmol}]
    target_fmol = vector_fmol * insert_vector_ratio
    for p in parts:
        v = target_fmol / fmol_per_ul(p)
        rows.append({"name": p["name"], "volume_ul": round(v, 2), "fmol": target_fmol})
    dna_ul = sum(r["volume_ul"] for r in rows)
    if dna_ul > total_ul - 3.0:                     # leave room for enzyme + buffer
        raise ValueError(f"DNA volume {dna_ul:.1f} uL exceeds budget; dilute parts")
    rows.append({"name": "T4 ligase buffer 10x", "volume_ul": round(total_ul / 10, 2)})
    rows.append({"name": "BsaI-HFv2 + T4 ligase", "volume_ul": 1.0})
    rows.append({"name": "nuclease-free water",
                 "volume_ul": round(total_ul - dna_ul - total_ul / 10 - 1.0, 2)})
    return rows
```

Giving an agent this function rather than asking it to do the arithmetic is the general pattern that works: move every exactly-computable quantity into a tool and leave the agent the choices.

## Protocol-understanding benchmarks

Benchmarks in this area test comprehension rather than generation: given a protocol, answer questions about it — what is the total volume, what happens if a step is omitted, which step is time-critical, what is the control. BioProt-class and protocol-reasoning subsets of broader biology benchmarks (Ch. 467's LAB-Bench includes protocol items) measure this.

Comprehension is a prerequisite for generation and for error detection, and current performance is better on explicit questions (total volume, step count) than on inferential ones (which step is the likely failure point, what the omitted control would be). The inferential questions are the ones that correspond to laboratory competence.

## Error detection and recovery

The weakest component. Three categories of error, with very different detectability.

**Specification errors** — the protocol as written cannot work: volumes exceeding capacity, a transfer from an empty well, an incompatible buffer, an impossible schedule. Fully detectable by static validation and simulation (Ch. 464), and this check should be mandatory before any execution.

**Execution errors** — the protocol was correct and the instrument did something else: a failed dispense, a crashed tip, a missed plate transfer. Detectable only with instrumented feedback — liquid-level sensing, gravimetric verification, plate imaging — which most facilities lack. In its absence these errors enter the dataset as real measurements.

**Biological errors** — everything executed and the biology did not cooperate: contamination, poor transformation, a culture that did not grow, a reagent that degraded. Detectable only through controls, and the design of controls is the part of protocol generation agents handle least well.

```python
def control_audit(protocol_steps, assay_kind: str) -> list[str]:
    """Check that the controls an assay requires are present.

    The commonest serious omission in a generated protocol is a missing
    control, and it is checkable against a per-assay requirement list.
    """
    required = {
        "transformation": ["no-DNA negative", "known-plasmid positive",
                           "uncut-vector background"],
        "qpcr": ["no-template control", "no-RT control", "reference gene"],
        "enzyme_assay": ["no-enzyme blank", "heat-killed enzyme",
                         "known-substrate positive"],
        "growth_screen": ["non-targeting guide / empty vector",
                          "wild-type parent", "blank medium"],
        "plate_reader": ["media-only blank", "calibration standard"],
    }[assay_kind]
    present = {s.notes.lower() + " " + str(s.params.get("sample", "")).lower()
               for s in protocol_steps}
    joined = " ".join(present)
    return [r for r in required if not any(tok in joined for tok in r.lower().split("/")[0].split())]

def recovery_policy(failure, state):
    """Explicit recovery rules. An agent improvising recovery mid-run is the
    least auditable thing in an automated laboratory."""
    rules = {
        "dispense_error": "repeat the dispense once; if it fails again, abort the plate "
                          "and flag the well as missing rather than measured",
        "instrument_offline": "hold the plate at 4 C if the protocol allows; otherwise abort",
        "deadline_exceeded": "abort and mark affected wells invalid; do not measure",
        "low_od": "do not proceed to assay; flag for re-culture",
        "contamination_flag": "abort, discard, and quarantine the reagent lot",
    }
    return rules.get(failure["kind"], "abort and escalate to a human")
```

The rule for `dispense_error` encodes the principle that matters: a well whose execution is in doubt must be recorded as *missing*, not as measured. A pipeline that measures it anyway contributes a wrong label to the training set, and the error is invisible thereafter.

## Provenance capture

For each executed protocol the record must support reconstruction: the protocol version (a hash of the compiled artefact, not a filename), the instrument and firmware, reagent lots, the plate barcodes and well map, timestamps per step, every deviation and every recovery action taken, and the raw instrument output alongside the parsed values. This is the schema of Ch. 461 extended with execution-level detail, and it is what makes an anomalous result investigable rather than merely anomalous.

## Cross-site reproducibility

The hardest problem and the one a representation language does not solve. The same protocol, executed faithfully at two sites, gives different results, for the reasons in Ch. 461: plate lots, humidity, shaking, water, reagent lots and instrument calibration.

The response that works is calibration to absolute standards rather than tighter specification. Interlaboratory studies in synthetic biology established that reporting fluorescence in calibrated units — fluorescein equivalents per particle, with a bead standard for cell count — reduces between-site variation dramatically compared with reporting instrument units, even with no change to the protocol. The implication for any dataset assembled across sites or across time is that uncalibrated measurements should be modelled with a site or run effect (Ch. 15), and calibrated ones can be pooled.

```python
def calibrate_fluorescence(raw_rfu, fluorescein_series, bead_counts, od):
    """Convert instrument units to absolute, poolable units.

    fluorescein_series: (concentration_uM, measured_rfu) calibration points
    Returns molecules of equivalent fluorescein per cell, which is comparable
    across instruments, sites and years — instrument RFU is not.
    """
    import numpy as np
    x = np.array([c for c, _ in fluorescein_series])
    y = np.array([r for _, r in fluorescein_series])
    slope = np.polyfit(y, x, 1)[0]                       # uM fluorescein per RFU
    uM = raw_rfu * slope
    cells_per_od = float(np.mean(bead_counts))           # from the bead standard
    return {"MEFL_per_cell": float(uM * 6.022e17 / (cells_per_od * od)),
            "uM_fluorescein_equivalent": float(uM)}
```
