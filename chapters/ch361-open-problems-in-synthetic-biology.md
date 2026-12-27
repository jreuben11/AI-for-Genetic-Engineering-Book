# Chapter 361 - Open Problems in Synthetic Biology

- [The composition problem](#the-composition-problem)
- [Context dependence](#context-dependence)
- [The predictability gap](#the-predictability-gap)
- [Scale: from circuit to organism](#scale-from-circuit-to-organism)
- [What would have to change for this to be engineering](#what-would-have-to-change-for-this-to-be-engineering)
- [The three that may not yield](#the-three-that-may-not-yield)
- [What has been settled](#what-has-been-settled)

## The composition problem

The field's defining unsolved problem, stated precisely in Ch. 308: given measured transfer functions $f_A$ and $f_B$, the composite is not $f_B \circ f_A$. The deviation decomposes into sequence context, resource competition, retroactivity, growth feedback and host context (Ch. 334), each with a known mechanism and an isolating experiment.

What would constitute a solution. Not a proof that composition holds — it does not — but a *predictive correction*: a part datasheet carrying enough information that a compiler can predict the composite within the measurement floor of ~1.5-fold (Ch. 309). The information required is enumerable:

| Required quantity | Measurable today? | In any datasheet? |
|---|---|---|
| Transfer function in calibrated units | yes | yes |
| Transcriptional and translational demand per state | yes, by reporter suppression | no |
| Retroactivity coefficient at known operator copy number | yes | no |
| Host resource-supply curve $\mu(J)$ | yes | no |
| Degradation rate with the intended tag, in the intended host | yes | no |
| mRNA half-life | yes | no |
| Transcription–translation delay | yes | no |
| Order and orientation dependence on the construct | yes | no |
| Fitness cost relative to an empty vector | yes | no |

Every row in that table is measurable with existing methods, and none is conventionally reported. The composition problem is therefore not primarily a scientific problem. It is a convention problem: nobody has agreed on what a part datasheet must carry, so the data a compiler would need are not collected even where they would be cheap. The partial exceptions — Cello's user constraints files carrying toxicity tables and library-specific input-composition functions (Ch. 310) — exist because one group needed them for one compiler, which is the pattern that a convention would generalize.

## Context dependence

Related but distinct: even with the data above, a part's parameters are measured in one context and used in another. The direction that would resolve this is to report *context-invariant* parameters with the context dependence factored into a host model — which is the explicit objective of host-aware identification of biopart parameters from combinatorial libraries (Ch. 334) and of characterization under automatic feedback control that holds the host state fixed.

Whether such invariant parameters exist is an open empirical question. The optimistic position is that a part has intrinsic rate constants and the context acts through a small number of host variables (free ribosomes, free polymerase, growth rate, supercoiling state), so a few host variables suffice. The pessimistic position is that sequence context is irreducible, because the physical object being characterized — a promoter in a particular 5′ sequence environment — is a different object in a different environment. The evidence from insulation (Ch. 311) favours the optimistic position: ribozyme insulators substantially reduce promoter-to-RBS context coupling, which would be impossible if the coupling were irreducible, and they do not eliminate it, which is why the question is open.

## The predictability gap

The quantitative statement of where design stands:

| Domain | Predictive status | Best documented figure |
|---|---|---|
| Combinational transcriptional logic | truth table usually correct; quantitative response not | 45 of 60 circuits correct in all output states; 412 states measured with 92% matching prediction (Ch. 310) |
| Part-level expression within one library | good by learned models | $R^2 = 0.927$ on 27,654 held-out RBS variants in one library and host (Ch. 311) |
| Dynamics (oscillators, pulses, feedback) | no predictive framework; tuned empirically | none; parameters required are absent from datasheets (Ch. 330) |
| Mammalian circuits | qualitative | silencing and copy-number heterogeneity dominate (Ch. 349) |
| Multi-gene pathway flux | model-guided ratio search narrows, does not determine | requires re-balancing in the host (Ch. 336) |
| Evolutionary persistence | mechanism understood, not routinely measured | the propagation measurement is rarely done (Ch. 356) |

The asymmetry between rows two and three is the field's characteristic shape: part-level prediction *within a characterized library* is now good, and system-level prediction is not. Scaling the first does not produce the second, because the obstacles are the composition terms rather than part-level accuracy.

## Scale: from circuit to organism

The capability gaps, by what each would unblock:

**Circuit depth and width.** Published bacterial circuits reach 3–5 layers (Ch. 328) and roughly a dozen gates, the latter set by the size of an orthogonal repressor library (Ch. 310), with leak accumulation, burden and time bounding the rest. CRISPRi removes the part-supply bound and introduces a shared-protein bound and near-unity cooperativity, so it trades one limit for two. What would change this: gates with high cooperativity and low burden that are orthogonal by design rather than by mining — which points at designed protein switches (Ch. 333) and at protein design as the part-supply solution.

**Genome scale.** All sixteen Sc2.0 chromosomes exist; six plus one arm are in one strain, about a third of the haploid genome, and consolidating all sixteen is the stated next challenge (Ch. 319). Syn61 established that megabase recoding works and costs about 1.6× in growth rate (Ch. 318, Ch. 345). What would change this: a solution to combinatorial debugging, since fitness defects compound across combined regions and the debugging effort scales with the product rather than the sum.

**Cell scale.** The smallest autonomous self-reproducing cell has 473 genes, 149 of unknown function, and divides irregularly (Ch. 340). The most complete constructed cell runs a full cycle for five generations with ~30% of daughters inheriting the complete genome, and cannot make ribosomes (Ch. 339); four of its steps still depend on external addition (Ch. 341). What would change this: segregation, encoded high-yield division, and ribosome synthesis — three independent multi-year problems (Ch. 341).

**Organism scale.** Mammalian circuit engineering is bounded by delivery capacity, copy-number heterogeneity and silencing rather than by circuit design (Ch. 349, Ch. 352). What would change this: site-specific single-copy integration at scale, and promoters that do not silence in the relevant cell types and differentiation states.

## What would have to change for this to be engineering

Mature engineering disciplines share features that synthetic biology lacks, and the list is diagnostic rather than aspirational.

**Datasheets that support composition.** As above. The nearest analogue is the electronic component datasheet, which carries not only the nominal transfer characteristic but the input and output impedances, the loading behaviour, the temperature coefficients and the tolerances — exactly the information the table above says is missing. A part characterized only by its own transfer function is characterized as if it were isolated, which is the assumption that fails.

**Tolerances and worst-case design.** Electronic design assumes every component is off-nominal and verifies the circuit at the corners. Synthetic biology characterizes nominal behaviour and builds. Worst-case design would mean designing a circuit to meet its specification at the measurement floor of 1.5-fold cross-laboratory variation (Ch. 309), with every part simultaneously at its worst corner — which most published circuits would not survive.

**Interfaces that genuinely insulate.** An engineering interface hides its implementation. A ribozyme insulator partially does this for the promoter–RBS junction; nothing does it for resource demand, because resource coupling is global and no local insulator reaches it. This may be the deepest difference: a circuit in a cell is a circuit sharing one power supply with everything else, with no regulation, which is a configuration electronic engineering avoids rather than solves.

**Reporting conventions that make results reusable.** The current convention — fold change between two inducer concentrations in arbitrary units from a plate reader at one time point in a transiently transfected line — is insufficient for anyone to reuse the result (Ch. 314, Ch. 349). Calibrated units, single-cell distributions, growth-rate ratios, verified sequences and stability without selection are each cheap and each rare.

**Failure analysis as a norm.** The debugging loop of Ch. 314 is performed and not published, so the field's accumulated knowledge of why circuits fail is mostly unwritten. The Cello paper's enumeration of its own failure causes — toxicity, roadblocking, signal mismatch, a misbehaving sensor, a misbehaving gate, recombination-driven instability — is unusual, and it is the most reusable part of that work.

**Design for persistence.** A circuit's deliverable is the integral of its function over the time it survives, and evolutionary robustness is designed for, measured and reported almost nowhere (Ch. 356). No other engineering discipline ships components that select against their own function.

## The three that may not yield

A distinction worth holding: between problems that are hard and problems that may be structural.

**Resource coupling may be irreducible in a living host.** Every engineered function draws on the same finite pool, and the only demonstrated route to removing the coupling is physical separation — a synthetic cell with nothing else in it (Ch. 341) or a cell-free reaction (Ch. 335). If so, circuit engineering in living hosts has a ceiling set by the host's spare capacity, and the engineering question becomes how to design within it rather than how to remove it.

**Growth feedback may make qualitative behaviour condition-dependent in principle.** Growth rate sets every species' dilution and is itself an output of the circuit, so a circuit's phase portrait is a function of its own operating point. Circuits whose specification is a steady state can be designed around this; circuits whose specification is a dynamic behaviour may not have a condition-independent realization in a growing cell.

**Evolution has no engineering analogue.** Bridges do not mutate. A discipline whose components are under continuous selection against their function has no precedent to borrow from, and the responses available — low cost, essential coupling, bounded generations — are mitigations rather than solutions.

## What has been settled

Against that, the capabilities that were open questions and are now routine, which is the more informative half of the assessment:

- DNA of arbitrary sequence can be written at the megabase scale and booted in a cell (Ch. 318, Ch. 321).
- A genetic code can be rewritten genome-wide, and the resulting blank codons support new chemistry (Ch. 345).
- Combinational logic compiles from a specification to a working construct more often than not, in a curated library and host (Ch. 310).
- A molecular integrator with a structural robustness argument exists and works (Ch. 331).
- Cells can be programmed to compute on their environment and act conditionally, including in patients (Ch. 352).
- Containment can be engineered to escape frequencies below $10^{-11}$ per c.f.u., with escape routes identified and closed (Ch. 359).
- Genome architecture itself is an engineerable and searchable variable (Ch. 320).

The pattern across that list: each was achieved by building the thing and measuring it, and in several cases the measurement was what identified the mechanism that had to be fixed. That is the field's working method, and the argument of this chapter is that the method's next return comes from measuring and reporting the quantities that composition requires, which nobody has agreed to collect.
