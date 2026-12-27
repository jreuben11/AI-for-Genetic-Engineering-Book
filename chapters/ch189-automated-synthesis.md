# Chapter 189 - Automated Synthesis

- [Hardware](#hardware)
  - [Flow chemistry](#flow-chemistry)
  - [Modular batch platforms](#modular-batch-platforms)
  - [Cloud laboratories](#cloud-laboratories)
- [Literature to protocol](#literature-to-protocol)
- [Agentic laboratory control](#agentic-laboratory-control)
  - [What the survey data show](#what-the-survey-data-show)
- [Self-correction and quality control](#self-correction-and-quality-control)
- [What is verifiably automated](#what-is-verifiably-automated)
- [Reading a claim](#reading-a-claim)

Automated synthesis closes the design–make–test loop (Ch. 9) on the make side. The hardware works, the optimization loop works, and the claims made for the language-model layer on top run well ahead of what the papers demonstrate. This chapter separates the three.

## Hardware

### Flow chemistry

A continuous-flow reactor is pumps, a mixing tee, a heated or irradiated coil, a back-pressure regulator and an inline detector. Its properties make it the natural automation substrate: steady state means a measurement is a clean function of the conditions; residence time is set by flow rate, so time becomes a continuous variable; heat and mass transfer are excellent in small channels, so exotherms and hazardous intermediates are manageable; and reagent consumption per experiment is microlitres.

This is what makes self-optimizing flow (Ch. 187) work, and its limits are mechanical: solids precipitate and block channels, slow reactions need impractical coil volumes, and the inline analytical method must resolve the product.

### Modular batch platforms

**The Chemputer** (Cronin, Glasgow) is a modular batch system — reactors, filters, separators, rotary evaporators and chromatography modules connected by a valve-and-pump backbone — driven by **XDL** (chemical description language), a hardware-independent representation of a synthesis procedure. XDL's contribution is conceptual as much as practical: a procedure written as a sequence of typed operations (`Add`, `Stir`, `HeatChill`, `Filter`, `Evaporate`) with explicit parameters is executable, diffable, version-controllable and portable between compatible platforms. A literature procedure translated into XDL has been made precise, which the prose never was.

```text
<Synthesis>
  <Hardware><Component id="reactor" type="reactor"/></Hardware>
  <Reagents>
    <Reagent name="aryl bromide solution" role="substrate"/>
    <Reagent name="boronic acid solution" role="substrate"/>
    <Reagent name="potassium carbonate solution" role="reagent"/>
  </Reagents>
  <Procedure>
    <Add vessel="reactor" reagent="aryl bromide solution" volume="5 mL"/>
    <Add vessel="reactor" reagent="boronic acid solution" volume="5 mL"/>
    <Add vessel="reactor" reagent="potassium carbonate solution" volume="2 mL"/>
    <HeatChill vessel="reactor" temp="80 C" time="4 h" stir="True"/>
    <Filter vessel="reactor" filter_vessel="filter"/>
    <Evaporate vessel="rotavap" temp="40 C" pressure="100 mbar" time="30 min"/>
  </Procedure>
</Synthesis>
```

The parameters a prose procedure leaves out — stirring rate, addition rate, exactly how long "overnight" is — are the parameters that make a reaction reproducible, and the format forces them to be stated.

**Building-block assembly.** Burke's automated synthesis machine iterates one reaction — Suzuki coupling of MIDA-boronate building blocks — with a standardized deprotection and catch-and-release purification between couplings, so arbitrary polyene and heteroaryl targets are assembled from a bifunctional-block library by repeating a single cycle. The trade is the one peptide and oligonucleotide synthesizers made decades earlier: restrict the chemistry to one highly reliable coupling and make the machine general over targets within that restriction. It is the only approach that has made small-molecule synthesis routinely machine-executable, and its scope is correspondingly narrow.

**Mobile robots.** Burger et al. (*Nature* 2020, Cooper group, Liverpool) took the opposite architecture: rather than automating instruments, automate the researcher. A free-roaming KUKA mobile robot moved between stations for solid dispensing, liquid handling and capping, photolysis and headspace gas chromatography, running **688 experiments over eight days** autonomously, with batched Bayesian optimization choosing each next experiment. The target was photocatalyst mixtures for hydrogen production from water over a ten-variable space; the best mixtures were **six times more active** than the starting formulations, and the search also identified which components helped and which hurt.

The design insight is that a mobile robot using human-scale instruments inherits the whole existing instrument base, where a bespoke integrated platform does not.

### Cloud laboratories

Emerald Cloud Lab and similar services expose a remote laboratory through a programmatic API — experiments are submitted as code and results return as data. For an experiment that fits the available operations, this removes the hardware problem entirely and makes the remaining problem software.

## Literature to protocol

A published procedure is prose: "the reaction mixture was stirred at room temperature overnight, then quenched with saturated aqueous ammonium chloride and extracted with ethyl acetate (3 × 20 mL)." Converting that to an executable protocol requires resolving the ambiguities (what temperature, how long, what concentration) and the omissions (stirring rate, addition rate, workup details).

Approaches: rule-based parsing with chemistry-aware grammars; sequence labelling into action sequences; and LLM-based translation into XDL or a comparable format, which handles the variety of prose better and introduces hallucination risk. The structural difficulty is that the information needed is often absent from the text, so any translation invents it; the honest output is a protocol with the invented parameters flagged.

The related extraction problem — getting structured reactions and conditions out of figures and tables rather than prose — is Ch. 187 (MinerU.Chem, RxnExBench), and it is where most of the data actually is.

## Agentic laboratory control

**Coscientist** (Boiko, Gomes et al., *Nature* 2023) is the reference system and the right one to examine closely, because its reported capabilities and its demonstrated capabilities differ in ways worth knowing.

*Architecture*: a GPT-4 "Planner" with an action space of four commands — `GOOGLE`, `PYTHON`, `DOCUMENTATION`, `EXPERIMENT` — plus a web-search module (an LLM), a code-execution module running in an isolated Docker container with no LLM, a documentation searcher using embedding-based vector search over hardware manuals, and an automation module. Hardware interfaces: an Opentrons OT-2 liquid handler via its Python API, Emerald Cloud Lab via Symbolic Lab Language, and a UV-Vis plate reader.

*What it did on real hardware*: **Suzuki–Miyaura and Sonogashira couplings** on the OT-2's heater–shaker, with GC-MS confirming the target products (a biphenyl signal at 9.53 min for the Suzuki; a signal at 12.92 min with a matching molecular ion for the Sonogashira). An HPLC run of a caffeine standard at Emerald Cloud Lab from generated Symbolic Lab Language code. Plate-pattern drawing, and identification of food dyes by UV-Vis.

*What the paper states about the limits*, which is the part usually omitted from summaries of it:

- **Plates were moved by hand.** The setup was not fully automated.
- **The first generated protocol used an incorrect method name**, corrected only after the agent consulted the documentation.
- **The dye-identification task succeeded only after a guiding prompt** about how colours absorb light.
- **The optimization demonstrations used existing datasets as lookup tables** — a Suzuki flow dataset and Doyle's Buchwald–Hartwig dataset — not new hardware runs.
- **Without web grounding, synthesis planning was poor**; with it, ibuprofen reached only the minimum acceptable score, and the synthesis-quality ratings were subjective.
- **The caffeine HPLC run injected an air bubble with the sample**, which the authors cite as an argument for automated quality control.
- **It is unclear whether GPT-4's training data included the optimization datasets.**
- Data, code and prompts were withheld pending US regulation, on dual-use grounds, with a simplified implementation released.

So: a language model that, given hardware APIs and documentation search, generated and executed two palladium-catalysed couplings in a plate and confirmed them by GC-MS, with human plate transfers and one documentation-corrected error. That is a genuine demonstration and a long way from autonomous chemistry.

**ChemCrow** is the tool-augmented sibling without the hardware: an LLM with retrosynthesis, property-prediction, safety-check and reaction tools, where the chemistry comes from the tools and the model does orchestration and natural language. The same evaluation principle applies as to SynAsk (Ch. 159): evaluate the tools, not the wrapper.

### What the survey data show

Dral, Nawaz and Ullah's 2026 meta-analysis (arXiv:2608.18508) surveys agentic systems for *computational* chemistry — atomistic simulation, explicitly excluding robotic synthesis — but its numbers are the best available quantification of the agentic-chemistry trend and its reproducibility.

Growth: **4 systems in 2024, 12 in 2025, a further 33 by 8 August 2026** (49 total), approaching 4.6 new systems per month.

Autonomy, scored strictly on what each paper *demonstrates* in its body rather than what it aspires to, on a five-level scale (single calculation, in-silico experiment, paper-level, campaign-level, agenda-level): **24 of 49 demonstrate experiment-scale** autonomy — planning, sequencing and analysing a set of calculations. Four claim paper-level. **None reports campaign-level or agenda-level autonomy.**

Reliability by autonomy level: one system reported 99.6% success on low-autonomy single computational tasks, against **70.9% and 45.6% at higher autonomy levels**. Success rate falls as delegation rises, which is the expected and important shape.

Reproducibility: **22 of 49 state no license**, 6 repositories have no license file, **only 4 can be run online without installation**, and many cannot be run as published because of missing modules or hard-coded paths.

Their final observation is the one to weigh before building: the general-purpose coding agents that enabled the explosion of specialized chemistry agents are improving faster than the specialized agents, which may commoditize them. The same argument appears in retrosynthesis as "the Bitter Lesson in Retrosynthesis" (Ch. 185).

## Self-correction and quality control

An autonomous platform must detect its own failures, and this is where most of the engineering is.

- **Inline analytics.** HPLC, GC, IR, NMR, MS in the loop, so the platform sees what it made. Without this, an autonomous run produces a plate of unknowns.
- **Conversion and purity, not just presence.** A detector finding the product does not say how much. Yield requires calibration with a standard.
- **Fault detection.** Blocked lines, failed dispenses, empty reagent bottles, temperature excursions. Most autonomous-run failures are mechanical.
- **Automated quality control on the sample itself** — which is the lesson Coscientist's authors drew from the injected air bubble.
- **Re-planning on failure.** A platform that retries with modified conditions when a reaction fails is doing something qualitatively beyond executing a protocol, and is what "self-correcting" should mean.

## What is verifiably automated

An honest division as of late 2026:

**Automated, reliably:**
- Condition optimization for a chosen reaction in flow or in plates, with Bayesian optimization and inline analytics. Tens of experiments, hours to days, no human in the loop.
- Iterative assembly from a restricted building-block set with one reliable coupling (Burke-type platforms).
- Parallel screening: plate-based arrays of substrates, ligands and conditions.
- Peptide, oligonucleotide and glycan synthesis — solved decades ago by the same restrict-the-chemistry strategy.
- Execution of a specified protocol on compatible hardware, from XDL or an equivalent.

**Partly automated, with human intervention:**
- Multi-step synthesis of an arbitrary small molecule. Each step may be automatable; the transitions — workup, purification, solvent swap, solids handling — are where human hands enter.
- Translation of a literature procedure to an executable protocol, where the missing parameters must be supplied.
- Agentic planning and execution, as Coscientist demonstrates: generated protocols that work after documentation lookup and a corrected error, with plates moved by hand.

**Not automated:**
- Deciding what to make, in the sense of scientific judgement rather than optimization within a specified space.
- Purification of an arbitrary mixture. Chromatography method development remains the bottleneck of autonomous organic synthesis and is rarely mentioned in the papers.
- Diagnosing why a reaction failed, as opposed to detecting that it did.
- Campaign- or agenda-level autonomy, which no surveyed system reports.

## Reading a claim

- **What ran on hardware, and what ran on a lookup table?** Coscientist's optimization demonstrations used existing datasets; its hardware demonstrations were two couplings. Both facts are in the paper and only one tends to survive summarization.
- **Was there a human in the loop, and where?** Plate transfers, reagent loading, workup, purification, error correction.
- **What is the success rate, at what autonomy level?** The survey's 99.6% / 70.9% / 45.6% gradient is the shape to expect, and an aggregate figure across levels means nothing.
- **Was the output characterized?** Product identity by MS or NMR, yield against a standard, purity. A GC-MS peak at the expected retention time is identification, not quantification.
- **Is the system runnable?** 22 of 49 surveyed systems state no license and only 4 run without installation; a demonstration nobody else can execute is a claim, not a result.
- **What chemistry does it cover?** Suzuki couplings in a plate are the field's `MNIST`. A platform that has only done those has not been tested on the chemistry that is hard.
