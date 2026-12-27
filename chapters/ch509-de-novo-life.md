# Chapter 509 - De Novo Life

- [Bottom-up construction](#bottom-up-construction)
- [Synthetic genomes at eukaryotic scale](#synthetic-genomes-at-eukaryotic-scale)
- [Expanded genetic codes](#expanded-genetic-codes)
- [Xenobiology and orthogonality](#xenobiology-and-orthogonality)
- [Mirror life](#mirror-life)
- [What the frontier actually tests](#what-the-frontier-actually-tests)

Two programmes approach life from opposite directions. Top-down minimization strips a natural genome to its essential set (Ch. 340); bottom-up construction assembles a self-replicating system from defined components. They are converging, and the convergence is where the computational questions become sharp: at both limits the system is small enough that its behaviour should be predictable, and the gap between "should be" and "is" is the measurement.

## Bottom-up construction

The bottom-up target is a chemically defined compartment that grows, replicates its information and divides, with every component known. A complete cell cycle has now been demonstrated for a synthetic cell undergoing growth and replication from defined components (bioRxiv 10.64898/2026.07.01.735724), which moves the field past the long-standing position where synthetic cells could do one of these processes but not the cycle. Work on how life-like behaviour emerges from simple assemblies continues alongside it — vesicle-surface-templated catalytic polymers driving differential growth in minimal-cell variants (arXiv:2608.18425) addresses the origins-of-life question rather than the engineering one, and the two literatures share methods while answering different questions.

What a defined system buys computationally is the removal of the parameter problem that defeats whole-cell simulation (Ch. 508): if every component is known and added deliberately, the species list is complete and the rate constants are measurable rather than inferred. The minimal cell is the only system for which a mechanistic model can be both complete and parameterized, which is why JCVI-syn3A rather than *E. coli* carries the 4D whole-cell result (Ch. 280).

## Synthetic genomes at eukaryotic scale

The Sc2.0 project — a *Saccharomyces cerevisiae* genome rebuilt chromosome by chromosome with introns removed, tRNA genes relocated to a neo-chromosome, repeats deleted and TAG stop codons swapped to TAA (Ch. 318) — is the reference effort, and its difficulties are the informative part. Functional characterization of the essential neo-chromosome III reveals both the opportunities and the obstacles facing further minimization in the proposed Sc3.0 (bioRxiv 10.64898/2026.04.20.719597): essential genes sit inside deletion-refractory regions, and pervasive synthetic lethal interactions mean that individually dispensable genes are not jointly dispensable. This is the composition problem of Ch. 308 and Ch. 361 at genome scale, and it is the reason minimization cannot be solved by ranking genes individually by essentiality.

SCRaMbLE — the inducible recombination system built into Sc2.0 by placing loxPsym sites after non-essential genes — turns a synthetic genome into a combinatorial generator, and the genotypes it produces are informative about interactions that no designed experiment would have proposed; one such screen identified a role for ribosomal proteins in genetic code expansion (bioRxiv 10.1101/2025.08.31.673356). Combinatorial minimization of cell-cycle control in yeast applies the same logic to a regulatory subsystem chosen for its redundancy (bioRxiv 10.64898/2026.07.24.740655).

Scale continues to rise. Megabase-scale genome expansion to construct genomic chimeras — melding functions from different organisms into one genome — is now being attempted (bioRxiv 10.64898/2026.11.04.764350), and the design problem it poses is the one this book is about: which segments to transfer, what regulatory context they need in the recipient, and whether the host's resource allocation (Ch. 251) can carry them.

## Expanded genetic codes

Genomically recoded organisms free codons for reassignment (Ch. 345), and orthogonal translation machinery assigns them to non-canonical monomers (Ch. 346). Two directions are live.

**Beyond α-L-amino acids.** Expanding the code to backbone structures other than the canonical one, across diverse sequence contexts, is the outstanding challenge, because the ribosome's constraints on monomer geometry are stricter than its constraints on side chains (bioRxiv 10.64898/2026.04.16.718949). Success here changes what a designed polymer can be, which makes the design problem a chemistry problem rather than a sequence problem.

**Sense-to-sense reassignment.** Reassigning a sense codon rather than a stop codon is harder because every existing occurrence of that codon must be dealt with, and natural variants of the code include such reassignments, so the space is known to be navigable. Experimental validation by cell-free translation and native-host proteomics is how these are now confirmed (bioRxiv 10.64898/2026.11.10.764470).

Formal treatment has begun to appear where the structure warrants it: the code's non-injectivity — many nucleotide sequences encoding one protein — has been formalized in a proof assistant (arXiv:2610.36343), which is the kind of object that matters when a recoding scheme must be shown correct across a whole genome rather than tested at a few sites.

## Xenobiology and orthogonality

Xenobiology replaces the chemistry rather than the code: xeno nucleic acid backbones that natural polymerases cannot process, unnatural base pairs that expand the alphabet, and orthogonal replication systems insulated from the host. The engineering objective is a genetic firewall (Ch. 359): an organism whose information cannot be read by, or acquired from, the natural biosphere. This is the only biocontainment approach that addresses horizontal transfer rather than viability, and it is why xenobiology appears in both the frontiers and the risk chapters.

Orthogonality is also a circuit-engineering requirement (Ch. 342): parallel information channels inside one cell that do not cross-talk with host regulation. Compact CRISPR-based regulators supply orthogonal transcription factors in effectively unlimited numbers (bioRxiv 10.64898/2026.10.26.761838), which addresses the part-availability constraint while leaving the context-dependence constraint untouched.

Decoding non-standard nucleotides is the measurement problem these create: a genome containing unnatural base pairs cannot be read by standard sequencing, and nanopore approaches are the proposed route (arXiv:2409.09314). An engineered chemistry that cannot be verified by sequencing is an engineered chemistry whose designs cannot be checked.

## Mirror life

The clearest case of a design-stage hazard identified prospectively, and now the clearest case of such a hazard entering policy. A mirror organism — built from D-amino acids and L-sugars, the enantiomers of the biological standard — would be invisible to the immune recognition, enzymatic degradation and phage predation systems that all natural life is subject to, because those systems are stereospecific. The analysis holds that such an organism, if viable and released, could proliferate without the ecological controls that bound every existing organism, and that no post-hoc countermeasure is available.

Two features make this the reference example for this book's governance chapters. The hazard was identified by reasoning from known biochemistry rather than from an incident, before any mirror organism existed and while the synthesis required remains far out of reach. And the response was anticipatory: creating mirror organisms is named in the first listed outcome of the U.S. policy for stopping high-risk life sciences research (Ch. 503), making it one of the few prohibited outcomes with no experimental precedent. It is the counterexample to the claim that biological governance can only be reactive, and the reason that argument now has a worked instance.

## What the frontier actually tests

Each of these programmes is an experiment on whether biology is engineerable in the sense the field claims.

A minimal cell that can be adapted by laboratory evolution to a new temperature (bioRxiv 10.64898/2026.06.03.730023) shows that a genomically minimal organism retains evolvability without the regulatory and stress-response systems normally credited with it, which is a result about what those systems are for. Reconstituting a heterologous cytoskeletal component in a minimal bacterium and recovering a distinct motility mechanism (bioRxiv 10.64898/2026.06.16.731841) shows that a minimal chassis is a usable test bed for mechanism rather than only a demonstration of minimality.

And the Sc3.0 obstacle — essential genes in deletion-refractory regions, synthetic lethality between individually dispensable genes — is the honest summary of where the limit sits. A genome is not a parts list, and the quantity that would make it designable, a model of which combinations of deletions are jointly viable, is a prediction problem with combinatorial scope and almost no training data. The synthetic-genome programmes are generating that data, which is their largest contribution to the computational side of the field.
