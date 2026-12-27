# Chapter 153 - Genome-Scale Generation

- [What a genome requires](#what-a-genome-requires)
- [The phage result](#the-phage-result)
- [Minimal genomes and whole-genome synthesis](#minimal-genomes-and-whole-genome-synthesis)
- [What generation would need to achieve](#what-generation-would-need-to-achieve)

## What a genome requires

Generating a sequence of $10^5$-$10^7$ bp that constitutes a viable replicon is a different problem from generating a regulatory element. A genome must encode a complete set of essential functions — replication, transcription, translation, energy metabolism, membrane — with each gene correctly framed, each expressed at a workable level, and the whole compatible with a host or self-sufficient. Global statistics being right is necessary and nowhere near sufficient.

The measured progression of generative models against this standard is unusually clean.

**Evo 1** generated twenty ~650 kb sequences with coding density near natural genomes and operon-like strand clustering, but across ~13 Mb of output produced 18 tRNAs against the 35 in the ~580 kb *Mycoplasma genitalium* genome, and no detectable rRNAs — the authors' own description being a "blurry image" of a genome (Ch. 119).

**Evo 2** prompted with 10.5 kb of *M. genitalium* generated ~600 kb in which nearly 70% of called genes had significant Pfam hits, against 18% for Evo 1. Prompted with 10.5 kb of *S. cerevisiae* chromosome III it generated 330 kb containing tRNAs, promoters and intron-containing genes, with gene and tRNA density below native. It also generated 250 human-like 16 kb mitochondrial genomes with the expected gene complement.

A 70% Pfam-hit rate measures whether generated genes resemble known families. It does not measure whether the gene set is complete, whether the genes are expressed, or whether the ensemble replicates. None of these genomes has been synthesised and booted.

## The phage result

The first generated genome shown to be functional is a bacteriophage, and the details of how it was constrained are as important as the outcome.

**Models and fine-tuning** (bioRxiv 2025.09.12.675911). Both Evo 1 (7B, 131K context) and Evo 2 (7B, 8K context) were supervised-fine-tuned on about 15,000 *Microviridae* genome sequences. Generation was prompted with the first 4-9 nucleotides of the $\Phi$X174 consensus start at sampling temperatures 0.7-0.9. The base models did not recall $\Phi$X174 at any prompt length, which is the memorisation control this claim requires (Ch. 122).

**Target.** $\Phi$X174, a lytic *Microviridae* phage of ~5.4 kb and 11 genes infecting *E. coli* C. The choice is deliberate: small enough to synthesise as one construct, well characterised, with a host restricted to a laboratory strain, and with overlapping reading frames that make the sequence constraint unusually tight.

**In-silico filtering**, in stages:

| Filter | Criterion |
|---|---|
| Quality | Nucleotide-only, 4-6 kb, 30-65% GC, no homopolymer > 10 bp |
| Gene content | $\geq$ 7 predicted protein hits to $\Phi$X174 proteins, via a custom predictor built for overlapping ORFs |
| Tropism | Encoded spike protein $\geq$ 60% identical to the $\Phi$X174 spike |
| Diversification (optional) | Average amino-acid identity < 95% to natural proteins; 10 or 12 genes, or synteny with 10 or 12 $\Phi$X174 genes |

After tropism filtering, 100% of Evo 1 and 53.8% of Evo 2 generations remained; after diversification, 10.4% and 17.2%. The tropism filter is simultaneously a functional filter and a containment measure — requiring $\geq$ 60% spike identity to $\Phi$X174 selects for designs that infect *E. coli* C and against designs with altered host range.

**Results.** 302 candidates were curated from ~300 screened designs; 285 were synthesised and assembled, with 17 failing high-complexity DNA synthesis (Ch. 145). Sixteen transformations inhibited growth of *E. coli* C. None of the 285 assemblies inhibited *E. coli* K-12.

**Divergence of the functional set.** Genome lengths were 99-105% of $\Phi$X174. Against their nearest *Microviridae* training genome, the 16 had 67-392 novel mutations and 93.0-98.8% nucleotide identity. Evo-$\Phi$2147 was the most divergent at 392 mutations and 93.0% ANI, below the 95% ANI level that typically delimits a species; Evo-$\Phi$36 shares 96.9% identity with $\Phi$X174. Mutations in 13 genomes could not be traced to any known natural sequence. Nine of the viable genomes had no acquired mutations relative to their synthesised sequences; seven had SNVs or deletions.

**Biosafety.** Experiments used the biosafety level appropriate to bacteriophages and non-pathogenic hosts with additional precautions. The authors note that data exclusions in the underlying model's training — the deliberate removal of eukaryote-infecting viruses from OpenGenome (Ch. 119) — prevent Evo 2 from designing eukaryotic viruses including human pathogens.

**Reading the result.** A generated genome works, at 93.0-98.8% identity to a natural template, from a model fine-tuned on 15,000 genomes of that family, prompted with the template's own start, and filtered to require seven of eleven proteins to match the template's and the spike to be $\geq$ 60% identical. This is interpolation within a well-sampled viral family under heavy specification, not de novo genome design — which the 16-of-285 functional rate independently indicates, since interpolation that close to a working template failing 94% of the time implies the model is not representing genome viability. The 9-of-16 with no acquired mutations is the control establishing that the designed sequences themselves, not repair or adaptation, are what function. It remains the first generated genome to work, and the methodology — fine-tune on the family, prompt with a template, filter on gene content and tropism, synthesise hundreds — is the template for the field (Ch. 499 on the dual-use implications).

## Minimal genomes and whole-genome synthesis

The other route to writing genomes is reduction and resynthesis rather than generation.

**Minimal genomes.** JCVI-syn3.0 (Hutchison et al., *Science* 2016), at 531 kb and 473 genes, is the smallest autonomously replicating genome, reached by iterative design-build-test reduction of *M. mycoides*. Of its 473 genes, 149 were of unknown function at publication — which is the point for this chapter: a genome was reduced to near-minimal without the reducers knowing what a third of the retained genes do, so a generative model trained on genomes cannot be expected to represent essentiality either.

**Yeast Sc2.0** (Zhao et al., *Cell* 2023, and companion papers) resynthesised all 16 *S. cerevisiae* chromosomes with designed changes: removal of transposons and introns, relocation of tRNA genes to a separate neochromosome, PCRTags for distinguishing synthetic from native DNA, and loxPsym sites enabling SCRaMbLE-induced rearrangement. The scale is $\sim$12 Mb and the work took over a decade, which bounds how quickly any generated eukaryotic genome could be tested.

**Recoded genomes.** *E. coli* Syn61 (Fredens et al., *Nature* 2019; Robertson et al., *Science* 2021) compresses the genetic code by removing codons genome-wide, freeing codons for non-canonical amino acids and conferring resistance to phages that depend on the removed tRNAs — a case where the design objective was achieved by systematic substitution rather than by generation (Ch. 345).

The synthesis constraint is binding in all of these. Assembling $10^5$-$10^7$ bp requires hierarchical assembly of synthesised fragments, and every fragment is subject to the constraints of Ch. 145: repeats defeat assembly, extreme GC windows fail synthesis, and 17 of 285 phage genomes failed high-complexity synthesis outright at only 5.4 kb. A generated genome with the statistical properties of a natural genome will contain repeats, because natural genomes do.

## What generation would need to achieve

For a generated genome to be a design rather than an interpolation:

**Represent essentiality.** The model must know which functions a genome needs, not merely what genome sequence looks like. Evo 1 and Evo 2 predict gene essentiality by premature-stop likelihood ratio at AUROC 0.81-0.86 for individual genes (Ch. 119), which is a different and easier task than ensuring a generated gene set is complete.

**Represent expression balance.** Stoichiometry of ribosomal proteins, polymerase subunits and metabolic enzymes must be approximately right, which requires modelling regulatory elements jointly with coding sequence at genome scale.

**Represent replication and segregation.** Origins, terminators, partitioning systems — architectural features whose placement relative to each other matters.

**Survive synthesis.** The sequence must be assemblable, which is a constraint no current generative objective includes.

The last is the one most easily added and least often considered: a synthesis-feasibility filter (Ch. 145) applied during generation rather than after it would remove a failure mode that cost 17 of 302 candidates in the phage campaign before any biology was tested.
