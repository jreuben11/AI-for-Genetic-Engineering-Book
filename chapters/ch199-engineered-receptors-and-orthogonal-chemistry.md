# Chapter 199 - Engineered Receptors and Orthogonal Chemistry

- [Chemogenetics](#chemogenetics)
- [Bump-and-hole](#bump-and-hole)
- [Bioorthogonal chemistry](#bioorthogonal-chemistry)
- [Genetic code expansion](#genetic-code-expansion)
- [Computational design with an expanded alphabet](#computational-design-with-an-expanded-alphabet)

Chapter 198 controlled gene expression with small molecules. This chapter covers the complementary move: changing the protein so that it responds to a molecule nothing else in the cell responds to, and changing the chemistry so that a reaction proceeds in a cell without touching anything native. Both are orthogonality engineering, and both fail in the same way — the "inert" ligand turns out not to be inert, and the "bioorthogonal" reaction turns out to have a biological partner.

## Chemogenetics

A chemogenetic receptor is an engineered receptor activated by a synthetic ligand and insensitive to its native one, so expressing it in a defined cell population makes that population addressable by systemic drug administration. The control is pharmacokinetic, so its onset and offset follow the ligand's distribution and clearance — minutes to hours for a G-protein-coupled receptor — which is the resolution given up in exchange for needing no implanted hardware and for addressing every expressing cell at once.

**DREADDs** (designer receptors exclusively activated by designer drugs) are muscarinic acetylcholine receptors mutated to lose acetylcholine responsiveness while gaining responsiveness to clozapine-N-oxide:

| Receptor | Coupling | Effect in neurons |
|---|---|---|
| hM3Dq | G_q | depolarizing, increases firing |
| hM4Di | G_i | hyperpolarizing, suppresses firing and release |
| rM3Ds | G_s | raises cAMP |
| KORD | G_i (κ-opioid-derived) | inhibitory, orthogonal ligand (salvinorin B) |

The ligand is the weak point, and the lesson generalizes. Clozapine-N-oxide was assumed inert and is not: it back-metabolizes to clozapine, which crosses the blood–brain barrier, has high affinity for the DREADD, and has extensive endogenous pharmacology of its own, so the "designer drug" at effective doses is partly an antipsychotic (Gomez et al. 2017, Science 357:503). Every DREADD experiment therefore needs a CNO-only control in animals not expressing the receptor — which much of the earlier literature lacks. The field's response was better agonists: compound 21, deschloroclozapine (Nagai et al. 2020, Nat. Neurosci. 23:1157), and related ligands with higher potency and less off-target activity, with deschloroclozapine the common current choice.

**PSAM/PSEM** systems take the same approach with ligand-gated ion channels: a chimera of an engineered nicotinic receptor ligand-binding domain with a glycine-receptor or serotonin-receptor pore, activated by a pharmacologically selective effector molecule. Because the output is a conductance rather than a G-protein cascade, the kinetics are much faster.

The design problem in both cases is a pair, not a receptor: the mutant pocket and the ligand are optimized together, and the criteria are affinity for the mutant, loss of affinity for the wild type, loss of ligand activity at every native receptor, and brain penetrance where required.

## Bump-and-hole

The sharpest version of orthogonality by mutation: enlarge the ligand with a steric "bump" that no wild-type protein tolerates, and enlarge one protein's pocket with a matching "hole".

The canonical application is the analogue-sensitive kinase approach. Mutating a single bulky "gatekeeper" residue in the ATP pocket to glycine or alanine creates a cavity that accepts N6-substituted ATP analogues and bulky inhibitors (1NM-PP1, 3MB-PP1) that no wild-type kinase binds. The result is selective, acute, reversible inhibition of one kinase among 500 — something no medicinal chemistry programme has achieved for most kinases (Ch. 172).

The approach generalizes wherever a pocket can be enlarged without losing function: methyltransferases with bulky SAM analogues, GTPases, bromodomains, and the AID2 degron system (Ch. 198), where the OsTIR1(F74G) hole plus the 5-Ph-IAA bump is exactly this design and is what fixed the first generation's leakiness and high ligand requirement.

Two limitations. The gatekeeper mutation often costs catalytic activity or destabilizes the protein, and some kinases are intolerant. And the bumped ligand still has to be a usable molecule — cell-permeable, stable, and inactive against everything else, which is a medicinal-chemistry problem each time.

## Bioorthogonal chemistry

A bioorthogonal reaction proceeds in a living system between two abiotic partners, with no cross-reactivity against the thousands of nucleophiles, electrophiles, and redox-active species present. The practical criteria are a second-order rate constant fast enough at the achievable micromolar concentrations, non-toxic partners, aqueous compatibility, and no interference with the biology being measured.

| Reaction | Partners | Rate ($\mathrm{M^{-1}s^{-1}}$) | Use |
|---|---|---|---|
| Staudinger ligation | azide + phosphine | ~$10^{-3}$ | historical; too slow, phosphine oxidizes |
| CuAAC | azide + terminal alkyne | $10$–$10^2$ | fast and cheap; Cu(I) is cytotoxic, so lysates and fixed cells |
| SPAAC | azide + strained cyclooctyne (DBCO, BCN) | $10^{-2}$–$1$ | copper-free, live cells; cyclooctynes react slowly with thiols |
| IEDDA | tetrazine + TCO or norbornene | $1$–$10^6$ | fastest available; the choice for low-concentration live-cell work |
| Photoclick | tetrazole + alkene, UV-triggered | fast on demand | spatiotemporal control |

The rate span is the whole story: a reaction at $10^{-2}\ \mathrm{M^{-1}s^{-1}}$ needs millimolar reagent and hours, while tetrazine–TCO at $10^4$–$10^6$ completes in seconds at nanomolar, which is what makes *in vivo* pretargeted imaging and labelling of low-abundance proteins possible at all. The cost is stability: the fastest tetrazines and trans-cyclooctenes are the least stable, TCO isomerizes to the unreactive cis form on encountering thiols, and the tradeoff between rate and stability is the design axis. Tuning encodable tetrazine amino acids against this tradeoff is active work (bioRxiv 10.1101/2025.05.20.655094).

Getting the handle onto the biomolecule is the other half:

- **Metabolic labelling** feeds an azide- or alkyne-tagged metabolite that native enzymes install: Ac₄ManNAz into sialic acids, azidohomoalanine or homopropargylglycine in place of methionine, EdU into DNA. Cheap and global, but the labelling is promiscuous across every molecule of that class and the analogue perturbs the pathway it enters.
- **Enzymatic tagging** uses a transferase with a permissive substrate pocket — sortase, lipoic acid ligase, formylglycine-generating enzyme — to install a handle at a recognition sequence. Site-specific, requires the tag.
- **Genetic code expansion** installs the handle as a residue at a chosen codon, which is site-specific with no appended sequence.

## Genetic code expansion

An orthogonal aminoacyl-tRNA synthetase and tRNA pair that charges a noncanonical amino acid onto a suppressor tRNA reading a reassigned codon — usually the amber stop — puts arbitrary chemistry at a defined position. The pyrrolysyl-tRNA synthetase/tRNA^Pyl pair from methanogenic archaea is the workhorse in eukaryotes, because it is orthogonal in both bacteria and mammalian cells and its pocket tolerates a wide range of lysine derivatives; engineered *Methanocaldococcus jannaschii* tyrosyl pairs cover tyrosine analogues in bacteria.

What gets encoded, by purpose:

- **Bioorthogonal handles**: azido-lysine, propargyl-lysine, BCN-lysine, TCO*-lysine, tetrazine-bearing residues. The last two give the fast IEDDA chemistry above with no metabolic step.
- **Photo-crosslinkers**: p-benzoyl-phenylalanine, p-azido-phenylalanine, diazirine-lysine — for capturing interactions at the residue that contacts the partner.
- **Post-translational mimics**: phosphoserine, acetyl-lysine, methyl-lysine, giving homogeneous, stoichiometric modification where enzymatic installation gives a mixture.
- **Covalent warheads**: electrophilic residues that make a protein bind its partner covalently, bringing covalent-drug logic (Ch. 171) to biologics (bioRxiv 10.64898/2026.05.15.725538).
- **Spectroscopic probes**, including encoded fluorophore–quencher pairs for reporting conformational dynamics (bioRxiv 10.64898/2026.06.26.734876).

The limiting factor is efficiency, particularly in mammalian cells, where the suppressor tRNA competes with release factor 1. The fixes are structural: releasing the codon entirely by genomic recoding (the *E. coli* strain with all amber codons reassigned, and Syn61 with three sense codons freed), engineering eRF1 variants that compete less (bioRxiv 10.1101/2025.09.10.675417), mining orthogonal pairs from metagenomic libraries rather than from the few known archaeal sources (bioRxiv 10.1101/2025.10.30.685624), and continuous hypermutation to evolve synthetases — including synthetases that *make* the ncAA, removing the need to feed it (bioRxiv 10.64898/2026.03.11.711232).

The frontier is moving past side chains. Encoding backbone-modified monomers — β-amino acids, α-hydroxy acids, N-methyl amino acids — requires ribosomal acceptance as well as charging, and is being approached both by expanding what the translation apparatus will polymerize across sequence contexts (bioRxiv 10.64898/2026.04.16.718949) and by reprogramming a protein ligase as an alternative charging route (bioRxiv 10.64898/2026.07.07.736966).

## Computational design with an expanded alphabet

Structure prediction and design models (Part XVI) are trained on the canonical twenty, which excludes them from this entire design space. Two directions have opened it:

- **RareFold** (bioRxiv 10.1101/2025.05.19.654846) extends structure prediction and design to noncanonical residues, so a designed binder containing an ncAA can be modelled rather than guessed.
- **CheMoDesign** (bioRxiv 10.64898/2026.10.08.757794) establishes experimentally validated de novo design in an expanded chemical space, making the alphabet itself a design variable.

The modelling problem is the obvious one: an ncAA has no statistics in the PDB, so its rotamer preferences, backbone propensities, and interaction geometry have to come from physics or from a small amount of data. This is where a foundation potential (Ch. 194) is directly useful — it has seen the chemistry even if the structure database has not — and where the generalization audit of Ch. 195 applies, since an encoded tetrazine or strained alkyne is exactly the unusual chemistry that a potential trained on drug-like molecules may not cover.

Choosing the pair computationally is a related and more tractable task: predicting whether a given synthetase pocket will charge a given ncAA is a binding and selectivity problem of the kind Ch. 172 treats, with the complication that charging requires catalysis rather than binding, so an affinity prediction is necessary and not sufficient.

Applications of this machinery — site-specific conjugation, proximity labelling, expanded-chemistry enzymes and therapeutics — are taken up in Ch. 348. Proximity-proteomics platforms built on engineered pyrrolysyl synthetases for multi-probe labelling (bioRxiv 10.64898/2026.09.22.753581) are the current form of that work, and the same orthogonal translation machinery can make a bacterium's activity conditional on a signal from a plant host (bioRxiv 10.64898/2026.05.29.728790), which is Ch. 198's control problem solved at the level of translation rather than transcription.
