# Chapter 402 - Reading the In-Silico Vaccine Literature

- [The genre](#the-genre)
- [What in-silico immune simulation does and does not evidence](#what-in-silico-immune-simulation-does-and-does-not-evidence)
- [A representative instance](#a-representative-instance)
- [What the computation does establish](#what-the-computation-does-establish)
- [The experimental steps that must follow](#the-experimental-steps-that-must-follow)
- [How to read, and how to write, in this area](#how-to-read-and-how-to-write-in-this-area)

## The genre

A large and fast-growing body of papers follows one template. Select a pathogen or a tumour antigen; predict B-cell, CTL and HTL epitopes with IEDB-hosted tools; filter on antigenicity (VaxiJen), allergenicity (AllerTOP) and toxicity (ToxinPred); concatenate the epitopes with AAY, GPGPG and KK linkers; fuse an adjuvant domain; predict the construct's structure; dock it to TLR4; run molecular dynamics; run C-ImmSim; codon-optimize and clone in silico into pET-28a; report predicted antibody titres and conclude that the construct is a promising vaccine candidate.

The template is reproduced across essentially every human and veterinary pathogen, and across many tumour antigens. It is cheap to execute — a few days of compute and no laboratory — and it is publishable. The volume is large enough that for most pathogens of interest one can find several such constructs, designed independently, with non-overlapping epitope sets, each reported as promising.

The genre is not fraudulent and the individual computations are not wrong. The problem is what the conclusion claims relative to what the computations establish.

## What in-silico immune simulation does and does not evidence

**C-ImmSim** is an agent-based model of the immune system: a lattice of simulated cells (B, T, dendritic, macrophage), with interaction rules and parameters for proliferation, differentiation, affinity maturation and cytokine production. Given an antigen input, it produces time courses of antibody titres, lymphocyte populations and cytokine levels over simulated days.

What it computes: the behaviour of that model under that parameterization with that antigen description. The model's parameters were fitted to general immunological behaviour, not to the construct under study; the antigen enters as a sequence with predicted epitopes and nothing about its expression, folding, conformation, dose, formulation or adjuvant pharmacology.

Therefore a C-ImmSim output showing rising IgG titres across three simulated doses demonstrates that the model produces rising titres when given an antigen with predicted epitopes — which it does for any such input, including a construct of randomly chosen binders. The simulation has no mechanism by which a poorly designed construct would produce a flat curve. **A result that cannot come out negative is not evidence.** The appropriate control, essentially never run, is to simulate a scrambled or decoy construct alongside and show a difference.

The same reasoning applies to the other standard steps:

- **Docking the construct to TLR4.** Protein–protein docking scoring functions are parameterized and benchmarked on complexes with evolved interfaces. A linker-joined epitope concatemer with no evolved interface, docked to a receptor it was not selected to bind, is outside the validated regime. The reported "binding energy" is a score, and the units in which it is reported are frequently inconsistent within a single paper.
- **Molecular dynamics of the docked complex.** A 100 ns trajectory reporting RMSD plateauing around 0.3–0.6 nm, RMSF peaking at loops, and a stable radius of gyration is what a well-equilibrated simulation of almost any protein complex looks like. It establishes that the starting structure did not fall apart in 100 ns, not that the complex exists.
- **Normal mode analysis.** Deformability and eigenvalue plots are properties of the elastic network built from the structure. They do not discriminate between constructs.
- **Ramachandran statistics and ERRAT/Verify3D.** Properties of the model's stereochemistry, which refinement is specifically designed to fix. They measure refinement, not correctness.
- **VaxiJen on an epitope or a construct.** Outside its training distribution of whole proteins (Ch. 399).
- **In-silico cloning into pET-28a.** Demonstrates that a sequence can be written into a plasmid map.

## A representative instance

A 2026 immunoinformatics study designing a multi-epitope vaccine against *Plasmodium vivax* (Front. Drug Discov., DOI 10.3389/fddsv.2026.1924905) is a fair example of the genre at its more careful end, because its limitations section is honest about what is missing. Its own reported figures are instructive:

- **Population coverage ranged from 28.94% to 64.37% depending on region**, which the authors correctly attribute to HLA polymorphism and concede leaves allele-restricted presentation as a key open factor. This is far below the 90%+ figures usually headlined in this literature, and it is the more realistic number.
- **A CTL epitope with 54.55% conservancy was retained**, leaving strain-level variation at variable sites as an acknowledged risk.
- **Full-length proteins with instability indices above 40 were not excluded** at initial screening.
- **No wet-lab validation**, named by the authors as the primary limitation, with recombinant expression, in vitro binding assays and animal studies recommended as the next steps.

The paper also contains the kind of internal inconsistency that a reader should check for routinely in this genre: Ramachandran percentages that differ between the text and the figure caption, a cited figure number that does not match the figure containing the simulation, a titre printed with a transposed digit, and a docking "binding affinity" reported as −3,546.67 alongside −44.92 kcal/mol without stated units. None of these invalidates the work; all of them indicate that the numbers were transcribed from tool outputs without being reasoned about, which is the genre's characteristic failure.

## What the computation does establish

Separating the defensible from the overclaimed, for a standard construct paper:

| Claim | Status |
|---|---|
| These peptides are predicted to bind these HLA alleles | supported, with the thresholds' arbitrariness noted |
| The epitopes are conserved across the sampled sequences | supported, with sampling bias noted |
| No epitope matches a human protein above the FAO/WHO criteria | supported; it is a sequence search |
| Population coverage is X% under independence assumptions | supported as an upper bound, conditional on every binder being presented and recognized |
| The construct has no junctional binders | supported if the scan was performed; usually it was not (Ch. 400) |
| The construct is antigenic | not supported by VaxiJen applied to a construct |
| The construct binds TLR4 | not supported by docking alone |
| The construct is stable | not supported by a 100 ns MD trajectory |
| The construct will elicit the simulated titres | not supported by the simulation |
| The construct is immunogenic | not addressed |
| The construct protects | not addressed |

The first five rows are a real contribution. A designed, conserved, non-self, population-covering epitope set with no junctional liabilities is a legitimate starting point, and producing one is faster and more systematic than selecting antigens by hand.

## The experimental steps that must follow

Before a construct is a candidate rather than a design:

1. **Expression and purification.** Recombinant expression, solubility assessment, purification, and identity confirmation. This is the step at which linker-joined epitope concatemers most often fail outright, and it takes weeks.
2. **Structural characterization** where the construct is intended to fold — circular dichroism at minimum, and for a conformation-dependent antigen, binding of conformation-specific monoclonal antibodies.
3. **Presentation confirmation.** Immunopeptidomics on antigen-presenting cells pulsed with the construct, or on cells expressing it, showing that the designed epitopes appear in the MHC eluate. This directly tests the prediction that the rest of the design rests on, and it is almost never done.
4. **In vitro immunogenicity.** PBMC stimulation with the construct or its peptides from HLA-matched donors, read out by ELISPOT or intracellular cytokine staining. The first measurement of whether anything is recognized.
5. **Animal immunogenicity.** Antibody titres in an appropriate species, reported as *neutralizing* titre where neutralization is the mechanism; T-cell responses by ELISPOT; and ideally HLA-transgenic mice where human epitope restriction is the point.
6. **Challenge protection**, where a model exists. The only experiment that tests the claim the papers make.
7. **Safety.** Autoimmunity assessment, reactogenicity, and in the specific case of coronavirus and RSV antigens, the absence of antibody-dependent enhancement and vaccine-associated enhanced disease — the formalin-inactivated RSV vaccine trials of the 1960s, in which vaccinated children experienced enhanced disease on natural infection, is the reason this is a specific requirement rather than a general caution.

Steps 1 and 4 together cost on the order of a few months and would resolve most of what the computational pipeline leaves open. Step 3 is the one that would most improve the field's prediction models, because it generates exactly the data those models lack.

## How to read, and how to write, in this area

**As a reader**, the discriminating questions are: was anything expressed; was presentation confirmed; was recognition measured in any system; is the population coverage stratified and are its assumptions stated; were junctions scanned; are the numbers internally consistent; and is there a negative control for any computational step that produced a positive-looking result.

**As an author**, the honest framing is available and costs nothing: state that the work produces a prioritized, conserved, population-covering epitope set and a construct design for experimental evaluation, report the coverage by region rather than globally, omit the steps that cannot come out negative, and name the specific experiments required. A paper that does this is more useful than one claiming a promising candidate, because the next group can act on it.

The broader methodological point generalizes past vaccines. A computational pipeline whose every step produces a favourable-looking output, with no step capable of failing, has generated a description rather than a prediction. The test to apply to any such pipeline is: **which of these computations could have come out badly, and what would that have looked like?** Where the answer is none, the pipeline has no evidential content, however many tools it ran.
