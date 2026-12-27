# Chapter 321 - Genome Writing Beyond Yeast

- [The record](#the-record)
- [Genome transplantation](#genome-transplantation)
- [Viral genome synthesis and the dual-use boundary](#viral-genome-synthesis-and-the-dual-use-boundary)
- [Mammalian synthetic chromosomes](#mammalian-synthetic-chromosomes)
- [The Synthetic Human Genome programme](#the-synthetic-human-genome-programme)
- [What a writing project needs that a reading project does not](#what-a-writing-project-needs-that-a-reading-project-does-not)
- [The open questions](#the-open-questions)

## The record

| Year | Genome | Size | Method | What it established |
|---|---|---|---|---|
| 2002 | Poliovirus cDNA | ~7.5 kb | oligo assembly | a viral genome can be built from sequence alone |
| 2003 | φX174 bacteriophage | 5.4 kb | oligo assembly, 14 days | speed and accuracy of assembly from pooled oligos |
| 2008 | *Mycoplasma genitalium* | 582 kb | hierarchical assembly in yeast | bacterial-genome-scale assembly; the strain grew very slowly |
| 2010 | *M. mycoides* JCVI-syn1.0 | ~1.08 Mb | yeast assembly + transplantation | a chemically synthesized genome can boot a cell |
| 2016 | JCVI-syn3.0 | 531 kb | design–build–test minimization | the minimal gene set question made experimental (Ch. 340) |
| 2019 | *E. coli* Syn61 | 4 Mb | REXER/GENESIS + conjugative assembly | genome-scale recoding; 18,214 codons changed |
| 2011–2026 | Sc2.0 chromosomes | up to ~1 Mb each | SwAP-In stepwise replacement | eukaryotic chromosome synthesis (Ch. 319) |

Three distinct capabilities are mixed in that table and should be separated. *Assembly* of a megabase of DNA is solved for bacterial-size genomes, by hierarchical yeast recombination. *Booting* — getting a synthesized genome to run a cell — is solved only for Mycoplasma-class organisms with transplantation, and for organisms where the synthetic genome replaces the native one piecewise *in vivo*. *Design* — knowing what sequence to write — remains the binding constraint everywhere.

## Genome transplantation

The JCVI route separates writing from booting: assemble the genome in yeast as a centromeric plasmid, isolate it intact, and transplant it into a recipient cell whose own genome is then destroyed by restriction. The recipient's cytoplasm, ribosomes and membrane supply the machinery until the transplanted genome's products replace them.

Requirements that limit its generality:

- **Methylation state must match.** The recipient's restriction systems destroy unmethylated donor DNA; the genome must be methylated *in vitro* or the recipient's restriction system knocked out.
- **No cell wall.** Mycoplasmas have none, which is why they were chosen. For walled bacteria, intact-genome uptake has no established route.
- **Donor–recipient compatibility.** Transplantation works between closely related species where the recipient's machinery can read the donor's genome; cross-genus transplantation has not been demonstrated.
- **Intact handling of megabase DNA.** Shear forces break megabase molecules; agarose-plug handling is mandatory and sets the practical size ceiling.

For organisms with a cell wall the alternative is *in vivo* replacement, which is what Syn61 used: build 100-kb sections, replace the native sequence section by section with CRISPR–Cas9 and λ-Red (REXER), chain the replacements (GENESIS), and combine recoded sections between strains by conjugation. This never requires the whole synthetic genome to exist as one molecule, trading the booting problem for many rounds of selection, and it is the method that has actually delivered a multi-megabase recoded bacterium.

## Viral genome synthesis and the dual-use boundary

Viral genomes are short enough to assemble directly from oligos, which is why they were first and why synthesis of agents of concern is the sharpest dual-use issue in the field. The technical facts: assembly of a few-kilobase genome from commercial oligos is within the capability of a competent molecular biology laboratory, synthesis providers screen orders against sequences of concern, and screening operates on sequence similarity to listed agents, so it is defeated by divergence and does not apply to oligos below provider-specific length thresholds or to in-house synthesis.

This chapter covers how genomes are written. It does not cover construction of pathogens, and the safeguards — order screening, the know-your-customer regime, benchtop-synthesizer controls, and the research-oversight frameworks — are treated as mechanisms with measurable gaps in Ch. 500, Ch. 503 and Part LXIII, which is the canonical governance chapter set.

## Mammalian synthetic chromosomes

The mammalian analogue of a neochromosome is a human artificial chromosome: an episomally maintained construct with a functional centromere, telomeres and origins. Two construction routes:

**Bottom-up (de novo HAC).** Transfect a large alpha-satellite higher-order repeat array with a selectable marker; in a minority of cells it assembles chromatin, recruits CENP-A, and establishes a functional centromere. Yield is low and establishment is stochastic.

**Top-down.** Truncate a natural chromosome by telomere-directed breakage, removing arms until only the centromere and a minimal scaffold remain, then add payload by site-specific recombination into an installed landing pad.

The hard constraints:

- **Centromere identity is epigenetic.** CENP-A chromatin, not alpha-satellite sequence, defines a functional centromere. Sequence is neither sufficient (most transfected arrays fail to establish) nor strictly necessary (neocentromeres form at non-satellite loci). A designed centromere therefore has a probabilistic rather than a determined outcome, which is qualitatively unlike a yeast point centromere.
- **Alpha-satellite arrays are the worst assembly substrate available.** Megabase-scale, near-identical higher-order repeats — exactly the structure that defeats homology-based assembly (Ch. 317) and that required the T2T programme to resolve in the reference genome (Ch. 29).
- **Maintenance is unreliable.** Mitotic loss rates per division are low but non-zero; over the many divisions of an expansion or a differentiation protocol, a measurable fraction of cells lose the HAC, and selection is not available in a therapeutic context.
- **Payload silencing.** The same epigenetic silencing that afflicts integrated transgenes (Ch. 349) applies to HAC payloads.

## The Synthetic Human Genome programme

SynHG is a £10 million Wellcome-funded programme announced on 26 June 2025 (Wellcome, "Researchers take first steps to creating synthetic human genomes"), led by Jason Chin at the Generative Biology Institute (Ellison Institute of Technology and University of Oxford), with collaborators at Cambridge, Kent, Manchester, Oxford and Imperial College London. The stated near-term objective is foundational tools over five years, with a full synthetic human chromosome targeted within five to ten years; a full human genome is expected to take decades. An accompanying social-science and ethics programme, Care-full Synthesis, led by Joy Zhang at the University of Kent's Centre for Global Science and Epistemic Justice, runs alongside the technical work and spans Europe, Asia-Pacific, Africa and the Americas, covering societal perceptions of large-scale genome synthesis, inclusion of diverse perspectives, responsible knowledge sharing, and policy requirements.

Reading the target technically: a human chromosome is 50–250 Mb, so the programme's chromosome objective is one to two orders of magnitude beyond Syn61 and roughly two orders beyond a single Sc2.0 chromosome. The limiting capabilities are the ones above — assembling and maintaining megabase repeat arrays, establishing a centromere reliably, and preventing payload silencing — plus a design problem that has no yeast analogue: most of a human chromosome is non-coding sequence whose function is unknown, so there is no principled basis for deciding what to change, and "write it as it is" forfeits the point of writing it.

The coupling the programme makes explicit is that a social-science programme is funded alongside the technical one from the start. Whether that is adequate is a governance question (Part LXIII); that it is structurally different from how Sc2.0 and the minimal-cell programmes proceeded is a fact about the programme.

## What a writing project needs that a reading project does not

| Requirement | Reading (sequencing) | Writing |
|---|---|---|
| Error tolerance | errors are correctable by coverage | every error is in the product |
| Repeats | resolvable with long reads (Ch. 30) | must be constructed; identity defeats assembly |
| Unknown function | can be annotated later | must be decided now |
| Validation | agreement with a reference | organism must live, and live well |
| Failure mode | a gap in the assembly | a dead or sick cell with an unlocalized cause |
| Iteration cost | re-sequence | rebuild, re-transplant, re-debug |

The asymmetry in the last row drives everything about how writing projects are organized: because the iteration is expensive, the design must be reversible at feature granularity and instrumented for localization (PCRtags, markers, d-BUGS-style pooled exchange), and the project must be structured as a debugging programme rather than as a construction programme. Sc2.0's structure reflects that; so does Syn61's sectionwise assembly, where any section can be reverted independently.

## The open questions

1. **Booting a eukaryotic cell from a synthetic genome.** Yeast's sixteen chromosomes exist synthetically; one cell carrying all of them does not (Ch. 319). Nothing in the mammalian line is close to this.
2. **A designed centromere with deterministic establishment.** Without it, mammalian chromosome engineering remains a screening exercise.
3. **A design rationale for non-coding sequence.** Writing requires deciding, and for most of a mammalian genome there is nothing on which to base the decision.
4. **Cost per verified megabase.** Chemical synthesis cost per base has flattened while verification dominates (Ch. 315); genome-scale writing is priced by the error rate, so enzymatic synthesis's error profile (Ch. 316) is the variable that would change project feasibility rather than any price-per-base improvement.
