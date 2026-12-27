# Chapter 87 - Functional Annotation of Communities

- [Gene calling on fragments](#gene-calling-on-fragments)
- [Homology transfer, and why orthology is the conservative version](#homology-transfer-and-why-orthology-is-the-conservative-version)
- [From genes to pathways](#from-genes-to-pathways)
- [The unannotated fraction](#the-unannotated-fraction)
- [Metatranscriptomics](#metatranscriptomics)
- [Metaproteomics](#metaproteomics)

Annotating a community metagenome means answering, for several million predicted protein sequences, what each one does. Two things are true of the answer at once: the pipeline is almost entirely homology transfer from a reference database, and roughly a third of the sequences have no homologue informative enough to transfer from. The annotated fraction gets reported, the unannotated fraction gets dropped from the analysis, and the resulting functional profile is a profile of the characterised subset of the community's biology, presented as the community's biology.

## Gene calling on fragments

Prokaryotic gene calling is tractable because prokaryotic genomes are 85-90% coding, genes are uninterrupted, and codon usage is strongly biased. Prodigal scores candidate open reading frames with a GC-frame-plot coding model and a ribosome-binding-site motif model, then selects a maximum-scoring, non-overlapping gene path by dynamic programming over start/stop nodes (Hyatt et al., *BMC Bioinformatics* 2010). Both models are learned per genome from the sequence itself, which requires enough sequence to learn from.

A metagenome supplies the wrong input in two ways. Contigs are short, so there is not enough sequence per organism to train a model; and each contig may come from any organism in the community, so there is no single model to train. MetaProdigal addresses this by precomputing training profiles across a set of reference genomes spanning the observed range of GC content and codon usage, and scoring each input sequence against all of them, keeping the best-scoring bin (Hyatt et al., *Bioinformatics* 2012). Pyrodigal exposes the same algorithm as a Python extension with the Prodigal scoring code compiled in, which is what makes gene calling scriptable inside an annotation pipeline rather than a subprocess over FASTA files (Larralde, *JOSS* 2022, doi:10.21105/joss.04296).

Two artefacts follow from calling genes on fragments, and both inflate counts.

**Truncation.** A gene crossing a contig boundary is called as a partial gene with one or both ends open. Its translation is a fragment, so its best database hit is weaker, its domain complement is incomplete, and it fails coverage filters that would have accepted the full-length protein. Partial genes are not noise — they are real genes — but they are systematically harder to annotate, so they are enriched in the unannotated fraction for a purely mechanical reason that is easily mistaken for biological novelty.

**Splitting.** One gene split across two contigs is called as two partial genes. A count of "genes encoding function X" over a fragmented assembly counts fragments, and the inflation scales with assembly fragmentation, which varies by sample. Comparing gene counts across samples of differing assembly quality compares assembly quality. This is why the OMG corpus strips edge elements from every contig before use (Ch. 88), and why per-sample normalisation to total called genes does not fix the problem: the bias is not a constant factor across functions, because short genes are proportionally more often split than long ones.

For error-prone reads or assemblies, frameshifts break the ORF itself. FragGeneScan models sequencing-error-induced insertions and deletions inside the gene-finding HMM, so a gene with an internal frameshift is called as one gene rather than two fragments (Rho, Tang & Ye, *Nucleic Acids Res.* 2010). It is the right tool for raw nanopore reads and for read-level calling; on polished assemblies it mainly costs specificity.

```python
import pyrodigal

# Metagenomic mode: pre-trained profiles, no per-sequence training. Edge genes are
# kept but flagged, which is the distinction a count has to respect.
gene_finder = pyrodigal.GeneFinder(meta=True, closed=False)

contigs = {
    # A synthetic contig that truncates mid-gene at both ends. Real inputs do this
    # constantly; the point is that the caller reports it and the pipeline must read it.
    "k141_0001": (
        "GTGAAACGTATTGCCGTTCTGGGTGCAGGTACCATGGGCTCTGGTATTGCACAGGCATTTGCA"
        "GCAAAAGGTTTTGAAGTTGTTCTGCGTGATATTAAACCGGAAGCAATTGCAAAAGCACTGGCA"
        "GGTATTGAAGGCAATCTGGAACGTCTGGTTGCAAAAGGTAAAATGACCGCAGAAGATCGTGAA"
        "GCAACCCTGGCACGTATTACCCCGACCACCGATCTGGCAGCACTGGCAGATGCAGATCTGGTT"
        "ATTGAAGCAGCAACCGAAAATCTGGCACTGAAACAGGAAATTTTTGCAAAACTGGATGCAATT"
        "TGTAAACCGGAAGCAATTCTGGCAACCAATACCTCTTCTCTGTCTATTACCGAAATTGCATCT"
    ),
}

n_full = n_partial = 0
for contig_id, seq in contigs.items():
    genes = gene_finder.find_genes(seq)
    for i, gene in enumerate(genes, start=1):
        edges = [side for side, flag in (("begin", gene.partial_begin),
                                        ("end", gene.partial_end)) if flag]
        n_partial += bool(edges)
        n_full += not edges
        aa = len(gene.translate().rstrip("*"))   # partial genes may carry no stop codon
        print(
            f"{contig_id}_{i}\tstrand={gene.strand:+d}\t{gene.begin}-{gene.end}\t"
            f"partial={'+'.join(edges) or 'no'}\tlen_aa={aa}\tconf={gene.confidence():.1f}"
        )

print(f"complete genes: {n_full}   edge-truncated genes: {n_partial}")
# A gene-count comparison across samples should use n_full, or model n_partial
# explicitly; using the total compares assembly contiguity.
```

## Homology transfer, and why orthology is the conservative version

Given a predicted protein, the standard annotation is the function of its closest characterised relative. The naive implementation is best-BLAST-hit transfer, and it is wrong in a well-understood way: the closest sequence relative is not necessarily the closest functional relative. Gene duplication produces paralogues that diverge in function while remaining each other's top hits; a query whose nearest neighbour in the database is a paralogue of the gene that actually corresponds to it receives the paralogue's annotation. Bit score ranks similarity, not orthology, and the two differ exactly where gene families have expanded.

eggNOG-mapper restricts transfer to orthologues (Cantalapiedra et al., *Mol. Biol. Evol.* 2021, 38:5825). Queries are searched against precomputed eggNOG orthologous groups, the orthology relationship between query and group members is resolved against the eggNOG phylogenies, and functional terms are transferred only from one-to-one or one-to-many orthologues at the taxonomic level where the group is defined. Fewer sequences get annotated than under best-hit transfer, and the annotations that result are less often wrong in the specific way paralogy causes. The level at which the orthologous group is assigned also controls specificity: a group defined at the bacterial root transfers a general term, a group defined within a genus transfers a specific one, and reporting the taxonomic scope alongside the term is the difference between an interpretable annotation and a term with no error bar.

Three annotation vocabularies dominate community work, and they answer different questions.

**KEGG Orthology.** A KO identifier is a functional orthologue group tied to a position in a metabolic map. KOs are organised into modules (short functional units, typically a pathway segment or a complex) and pathways (maps), and this hierarchy is what makes KO annotation usable for metabolic reconstruction rather than just description.

**Pfam and InterPro.** A Pfam entry is a profile HMM over a domain family, matched with HMMER (Ch. 21). Domain annotation is the most reliable layer because it is the one with explicit statistical models of family membership and because domains, not whole proteins, are the units of recombination in multi-domain proteins. InterPro integrates Pfam with the other signature databases and maps signatures to GO terms. A domain hit says what structural and evolutionary family a region belongs to, which is weaker and much more reliable than a statement about catalytic activity.

**CAZy.** Carbohydrate-active enzymes are classified into sequence-based families — glycoside hydrolases, glycosyltransferases, polysaccharide lyases, carbohydrate esterases, auxiliary activities, carbohydrate-binding modules — on the explicit principle that family membership reflects fold and mechanism, not substrate. dbCAN3 annotates against three layers: HMMER against the dbCAN family HMMs, HMMER against about 26,041 subfamily HMMs covering 426 families, and DIAMOND against CAZy sequences, plus CGC-Finder for CAZyme gene clusters (Zheng et al., *Nucleic Acids Res.* 2023, 51(W1):W115-W121).

CAZy is the clearest illustration of the general problem, because its own structure admits it. GH5 contains proteins carrying 28 distinct EC numbers. Assigning a sequence to GH5 is a reliable family assignment and tells you almost nothing about which glycosidic bond it cleaves. dbCAN3's substrate predictors exist because the family label is insufficient: assignment through best-matching subfamily plus EC plus a curated mapping table achieves 81% coverage at 81% weighted precision and 60% weighted recall, while clustering-level assignment by BLASTing CAZyme gene clusters against 654 experimentally characterised polysaccharide utilisation loci reaches 88% coverage at 91% weighted precision, and majority voting over the CAZymes in a cluster covers only 37%. The genomic context, not the sequence, carries the substrate signal.

Annotating a *family* and annotating a *function* are different claims, and metagenomic pipelines routinely report the first as the second. "This community encodes 412 GH13 genes" is a measurement. "This community degrades starch" is an inference from it that requires the GH13s to be α-amylases rather than the other activities in the family, to be expressed, to be secreted or surface-anchored, and to encounter substrate.

```bash
# Gene calling, then the three annotation layers, over one assembly.
pyrodigal -p meta -i assembly.fa -a proteins.faa -f gff -o genes.gff

emapper.py -i proteins.faa -o sample --itype proteins -m diamond \
    --tax_scope auto --target_orthologs one2one --go_evidence non-electronic \
    --dbmem --cpu 32          # one2one is the conservative transfer setting

hmmsearch --cut_ga --domtblout pfam.domtbl Pfam-A.hmm proteins.faa

run_dbcan proteins.faa protein --out_dir dbcan_out --dia_cpu 32 --hmm_cpu 32
```

## From genes to pathways

A KEGG module is a boolean expression over KO identifiers. Juxtaposition and `+` mean AND, a comma means OR, a leading `-` marks an optional component, and parentheses group. `K00844 (K01810,K06859) K00850` is three steps where the middle one has two alternative enzymes. Module completeness is the fraction of required steps satisfied by the KOs observed, and computing it correctly requires evaluating the expression rather than counting matched KOs: a module whose four alternatives for one step are all present and whose other four steps are absent has one step of five, not four KOs of eight.

```python
"""KEGG module completeness over the DEFINITION boolean expression.

Grammar (KEGG module DEFINITION):
    definition := complex (' ' complex)*       # space = AND (sequential steps)
    complex    := alt ('+' alt)*               # '+'   = AND (one complex, one step)
    alt        := unit (',' unit)*             # ','   = OR
    unit       := KO | '-'KO | '(' definition ')'
A unit prefixed with '-' is optional and does not count toward the step total.
"""
import re
from dataclasses import dataclass


@dataclass
class Node:
    op: str                 # "and" (steps), "all" (complex), "or", "ko"
    children: tuple = ()
    ko: str = ""
    optional: bool = False


TOKEN = re.compile(r"\s+|[(),+]|-?[KM]\d{5}")


def tokenize(text):
    toks = []
    for tok in TOKEN.findall(text):
        if tok.isspace():
            if toks and toks[-1] != " ":   # collapse whitespace runs to one separator
                toks.append(" ")
        else:
            toks.append(tok)
    return toks


class Parser:
    def __init__(self, tokens):
        self.toks = tokens
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self):
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def parse_definition(self):
        steps = [self.parse_complex()]
        while self.peek() is not None and self.peek().isspace():
            self.take()
            if self.peek() in (None, ")", ","):
                break
            steps.append(self.parse_complex())
        return steps[0] if len(steps) == 1 else Node("and", tuple(steps))

    def parse_complex(self):
        parts = [self.parse_alt()]
        while self.peek() == "+":
            self.take()
            parts.append(self.parse_alt())
        return parts[0] if len(parts) == 1 else Node("all", tuple(parts))

    def parse_alt(self):
        opts = [self.parse_unit()]
        while self.peek() == ",":
            self.take()
            opts.append(self.parse_unit())
        return opts[0] if len(opts) == 1 else Node("or", tuple(opts))

    def parse_unit(self):
        tok = self.take()
        if tok == "(":
            inner = self.parse_definition()
            assert self.take() == ")"
            return inner
        optional = tok.startswith("-")
        return Node("ko", ko=tok.lstrip("-"), optional=optional)


def parse_module(definition):
    return Parser(tokenize(definition)).parse_definition()


def score(node, present):
    """Return (satisfied, required): fractional steps met and steps demanded.

    An OR takes the best branch. An AND over steps sums. A complex is all-or-nothing
    within one step. Optional units contribute to neither numerator nor denominator.
    """
    if node.op == "ko":
        if node.optional:
            return 0.0, 0.0
        return float(node.ko in present), 1.0
    if node.op == "or":
        scored = [score(c, present) for c in node.children]
        # Prefer the branch with the highest fraction met; break ties on fewer steps.
        best = max(scored, key=lambda sr: (sr[0] / sr[1] if sr[1] else 1.0, -sr[1]))
        return best
    if node.op == "all":
        scored = [(s, r) for s, r in (score(c, present) for c in node.children) if r > 0]
        if not scored:
            return 0.0, 0.0
        met = all(s == r for s, r in scored)
        return float(met), 1.0            # a complex is one step, present or not
    sats = reqs = 0.0
    for child in node.children:
        s, r = score(child, present)
        sats += s
        reqs += r
    return sats, reqs


def module_completeness(definition, present):
    sats, reqs = score(parse_module(definition), present)
    return sats / reqs if reqs else 0.0


# M00002, glycolysis core (fructose-6P => pyruvate), abridged to the steps that matter here.
M00002 = ("K00850,K16370,K21071,K00918 K01623,K01624,K11645,K16305,K16306 "
          "K00134,K00150 K00927 K01834,K15633,K15634,K15635 K01689 "
          "K00873,K12406")

observed = {"K00850", "K01623", "K00134", "K00927", "K15633", "K01689"}
print(f"M00002 completeness: {module_completeness(M00002, observed):.3f}")   # 0.857 = 6/7

# Four alternatives for one step all present, four other steps absent: 1/5, not 4/8.
toy = "K00001,K00002,K00003,K00004 K00010 K00011 K00012 K00013"
print(f"toy completeness:    {module_completeness(toy, {'K00001','K00002','K00003','K00004'}):.3f}")
# toy completeness:    0.200
```

Completeness over a community metagenome is less interpretable than completeness over a MAG, because the KOs come from different organisms. A module reported 100% complete at community level may have no single organism carrying all of its steps, which is a real phenomenon — metabolic handoff between community members — and also exactly what a false positive looks like. Per-MAG module completeness answers a different and usually better-posed question. Gapfilling makes the ambiguity explicit: a module missing one step can be completed by positing that the step is carried by an unannotated gene, which is plausible given a 30% unannotated fraction and unfalsifiable from the data.

The inferential chain from gene presence to pathway activity has four links, each of which fails routinely: the gene is present in the assembly; the annotation is correct; the gene is transcribed and translated under the sampled conditions; and the enzyme's substrate is available. Metagenomic data supports the first and part of the second.

HUMAnN 3 operationalises the community/organism distinction directly, reporting every gene family and pathway abundance both as a community total and stratified by the species contributing it (Beghini et al., *eLife* 2021, 10:e65088). Reads are first mapped at nucleotide level with bowtie2 against the pangenomes of species detected by MetaPhlAn, then unmapped reads go to a translated search against UniRef90 with DIAMOND, which is the rate-limiting step; pathways are called over MetaCyc. Community-level EC accuracy across 30 CAMI metagenomes was 0.93 ± 0.03 Bray-Curtis similarity against 0.70 ± 0.04 for HUMAnN 2, and within-species EC accuracy for species at ≥1× mean coverage was 0.81 ± 0.16 against 0.51 ± 0.15. Two of the reported operating figures are worth carrying: only 12.5% of UniRef90 clusters have an EC annotation, and bypassing the translated search explains 70.9 ± 9.6% of reads at roughly 9× speed-up, which is a reasonable trade only for communities whose species are well covered by reference pangenomes.

## The unannotated fraction

The honest centre of community annotation is how much of it fails. Two large studies measure it from opposite directions and agree on the magnitude.

Vanni et al. predicted 415,971,742 genes from 1,749 metagenomes and 28,941 bacterial and archaeal genomes, clustered them, and partitioned the resulting clusters into known (Pfam domains of known function), known without Pfam (no Pfam domain but homology to characterised proteins), genomic unknown (found in reference genomes or carrying domains of unknown function) and environmental unknown (seen only in environmental samples) (*eLife* 2022, 11:e67667). On average 30% of genes fall in the unknown fraction: 29% for human metagenomes, 35% for marine, with genomic unknowns at 21% in both biomes and environmental unknowns at 12% in marine. By amino acid rather than by gene the unknown share is 22% in metagenomes and 15% in genomes, over 90,128,659,316 amino acids analysed. Archaeal reference genomes are worse annotated than bacterial: 64% of archaeal genes in the known space against 75% of bacterial, with genomic unknowns around 30% in Archaea against 20% in Bacteria.

Pavlopoulos et al. approached the same space by clustering 8,364,611,943 non-redundant predicted proteins from 26,931 environmental datasets together with 94,672,003 proteins from 102,491 reference genomes (*Nature* 2023, 622:594-602, doi:10.1038/s41586-023-06583-7). Of the environmental proteins, 1,171,974,849 — 14% — had no hits to Pfam or to the reference genomes. Clustering those at a minimum of 100 members produced 106,198 novel metagenome protein families with no similarity to reference genomes or Pfam, against 92,909 clusters from reference genomes alone; checked again against RefSeq and Pfam-B, 93,352 of the 106,198 (about 87.9%) still had no hit. 7,253 of the clusters carry no taxonomic information at all.

The number has not come down with database growth, because the unannotated fraction is not a backlog. It consists of families that are large, conserved, taxonomically restricted and uncharacterised, and adding more sequences of the same kind to the reference databases does not characterise them. Pretraining a language model on this space (Ch. 88) does not characterise it either; it learns to represent it.

Structure is the one route in that does not require a characterised sequence homologue. Predicted structures exist at metagenome scale — the ESM Metagenomic Atlas covers 617 million sequences, 99% of MGnify90 (Lin et al., *Science* 2023, doi:10.1126/science.ade2574) — and structure-based search with Foldseek finds remote homologues below the sequence-detectable threshold (Ch. 81). Pavlopoulos et al. applied this to their novel families: 62.3% of the high-confidence structural predictions resembled a SCOPe domain or a PDB assembly, and 162 folds or domain-domain orientations from 223 families were judged novel. A structural match to a characterised fold supplies a mechanistic hypothesis — a Rossmann fold, a TIM barrel, a P-loop NTPase — which is weaker than an orthology assignment and stronger than nothing, and it is in principle testable. The fold also does not specify the substrate, so structure-based annotation inherits the family-versus-function distinction that CAZy makes explicit.

## Metatranscriptomics

Sequencing community RNA adds the transcription link that metagenomics cannot supply. The practical obstacles are substantial: prokaryotic mRNA is unpolyadenylated, so no poly-A selection is available, and 80-95% of a prokaryotic RNA library is rRNA. Subtractive hybridisation against rRNA probes is the standard depletion, and it is taxonomically biased — probe sets are designed against reference rRNA sequences, so taxa diverged from the probes deplete worse and are over-represented in the residual rRNA and under-represented in the mRNA. Residual rRNA carryover differs between samples, so library composition differs before any biology is considered.

The natural activity measure is the RNA/DNA ratio: transcript abundance for a gene divided by its abundance in the matched metagenome, a per-copy expression level. Three confounders break the interpretation as activity.

**Transcript half-life varies by orders of magnitude.** Across 44 bacterial families in a coastal Adriatic metatranscriptome, mRNA half-lives ranged from 9 to 400 minutes with a median of 28, and sixteen families showed no measurable decay; Enterobacteriaceae sat at 29.5 minutes and Bacillaceae at 147.5 (Steiner et al., *Environ. Microbiol.* 2019, doi:10.1111/1462-2920.14737). Across COG subcategories within five bacterial classes half-lives ranged from 9 to 134 minutes, median 24, with defence mechanisms and cell motility shortest and information storage and processing longest. Standing transcript abundance is the product of synthesis rate and half-life, and a five-fold difference in half-life between two functional categories is a five-fold difference in standing abundance at equal synthesis.

**Growth rate sets global transcript load.** A fast-growing cell has more RNA per genome copy than a slow-growing one, across all genes. A taxon whose RNA/DNA ratio is elevated community-wide may be growing faster, not expressing a particular function more.

**rRNA carryover biases the denominator of library-size normalisation.** Total-count normalisation over a library whose non-mRNA fraction varies between samples transfers that variation into every gene.

Differential expression across samples compounds a compositional problem with a reference problem. Community composition differs between samples, so a gene's RNA count changes when its host's abundance changes with no regulatory change whatsoever, and community members differ in abundance by orders of magnitude. Zhang et al. compared six linear models on 11 synthetic paired metatranscriptome/metagenome datasets of 100 samples each (*Bioinformatics* 2021, 37(Suppl 1):i34-i41). Naive community-level total-sum scaling with no copy-number adjustment had false positive rates of 0.110 and 0.082 against a 0.05 target and a true positive rate of 0 for strong within-species differential expression; within-taxon scaling alone was barely better at 0.110 and 0.085 with a TPR of 0.091. The four models that adjust for gene copy number held false positive rates near 0.05. The preferred model when paired metagenomic data is available uses the feature's DNA abundance as a covariate — residual expression — rather than the RNA/DNA ratio itself, which the authors note is unstable when the denominator is small; where paired DNA is unavailable, within-taxon scaling plus the species' total RNA as a copy-number proxy is the fallback, and it requires gene-to-taxon assignments. In 800 IBD gut samples from 109 subjects, the residual-expression model found 16 significantly up-regulated *Escherichia coli* pilin-related proteins in dysbiotic samples at FDR q < 0.25, of which only two were significant under the copy-number-proxy model while the ratio model trended in the opposite direction for most pilins. The choice of normalisation determines the result.

## Metaproteomics

Protein-level evidence is the only layer that establishes the gene product exists. It pays for that with a search problem that is quantitatively different from single-organism proteomics (Ch. 75 covers database search and FDR; the metagenomic case changes the numbers, not the statistics).

The protein database is derived from the metagenome, so its size scales with community diversity. Gut catalogues illustrate the range: MetaHIT holds 3,299,822 sequences, the IGC 9,868,476, the HMP 5,140,472, and UHGP about 170.6 million (Miura & Okuda, *Comput. Struct. Biotechnol. J.* 2023). Two consequences follow.

**FDR estimation degrades with database size.** Target-decoy estimation assumes decoy matches arise by chance at a rate that tracks the target false-match rate. As the database grows, decoy hits accumulate roughly in proportion to database size while correct target hits saturate, so the score threshold for a fixed FDR moves up and accepted PSMs fall. A matched-metagenome database of 41,081,954 sequences yielded 255,442 peptides where the 81,680,329-sequence IGC yielded 208,495 — roughly 20% fewer from the larger database — with the IGC search taking 1,834 hours on 10 cores and producing 1.78 TB against 310 hours on two cores and 830 GB. Bigger databases identify less. Attempts to reduce the effective search space by two-step or sectioned searching trade the problem for another: on a SIHUMI dataset with a 1,442,786-sequence archaeal entrapment set, a conventional search gave 50,651 PSMs at FDR < 0.01 with about 1% false archaeal identifications, while a two-step method gave a comparable 50,246 PSMs at about 11% false archaeal identifications, and sectioning into 30 segments gave 47,232 PSMs at about 1.5%. The two-step gain was mostly a broken FDR estimate.

**Protein inference is harder than in single-organism work.** A peptide shared between two proteins of one organism is a protein-grouping problem; a peptide shared between orthologues in two community members is both a protein-grouping and a taxonomic-assignment problem, and conserved proteins yield mostly shared peptides. A community member absent from the database can still produce apparent matches through peptides it shares with a present relative, which is a false identification that FDR control does not catch because the match is not a random one. Peptide-centric analysis — assigning taxonomy and function to peptides directly rather than inferring proteins first, as Unipept does — avoids the inference step at the cost of the protein-level readout.

The matched-metagenome database is the right default where sequencing budget allows it, because it is smaller and more accurate than a reference catalogue for the same sample, and because its errors are the sample's own gene-calling errors rather than a reference's taxonomic gaps. It also inherits every bias described above: proteins from genes that failed to assemble, failed to be called, or were called as edge-truncated fragments are absent from the search space, so they cannot be identified regardless of how abundant their products are.
