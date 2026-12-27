# Chapter 31 - Scaffolding, Gap Filling, and Curation

- [AGP: the record of what was done](#agp-the-record-of-what-was-done)
- [Long-read scaffolding: ntLink](#long-read-scaffolding-ntlink)
- [Hi-C scaffolding: YaHS](#hi-c-scaffolding-yahs)
- [Reference-guided scaffolding: RagTag](#reference-guided-scaffolding-ragtag)
- [Gap closure](#gap-closure)
- [Manual curation](#manual-curation)
- [The pipeline behind a published diploid reference](#the-pipeline-behind-a-published-diploid-reference)

An assembler emits contigs: contiguous sequence it believes it read. Scaffolding orders and orients those contigs into longer objects using evidence that constrains adjacency without supplying the intervening sequence, and records the unknown spans as runs of N. The output is therefore a claim about structure that is weaker than the claim a contig makes about sequence, and conflating the two is the most common way published assembly statistics mislead (Ch. 32). Gap filling attempts to convert scaffold gaps back into sequence. Curation is the human step that neither of the previous two can replace, and which every reference-grade diploid assembly published to date has required.

## AGP: the record of what was done

Scaffolding tools do not primarily produce FASTA. They produce an AGP file describing how components are laid out in objects, from which FASTA is generated. Keeping the AGP, not just the FASTA, is what makes a scaffolding decision auditable and reversible.

| Col | Component row (type `A D F G O P W`) | Gap row (type `N U`) |
|---|---|---|
| 1-5 | object, object_beg, object_end, part_number, component_type | same |
| 6 | component_id | gap_length (`U` gaps must be 100) |
| 7 | component_beg | gap_type: `scaffold`, `contig`, `centromere`, `short_arm`, `heterochromatin`, `telomere`, `repeat`, `contamination` |
| 8 | component_end | linkage: `yes` / `no` |
| 9 | orientation: `+ - ? 0 na` | linkage_evidence: `na`, `paired-ends`, `align_genus`, `align_xgenus`, `align_trnscpt`, `within_clone`, `clone_contig`, `map`, `pcr`, `proximity_ligation`, `strobe`, `unspecified` |

The distinction between `N` and `U` is the one that carries information: `N` means the gap length is estimated from evidence, `U` means it is unknown and a placeholder 100 bp is used. A scaffold full of `U` gaps with `linkage_evidence proximity_ligation` is a Hi-C ordering with no length information whatever, which is the correct and honest representation of what Hi-C provides. Multiple evidence types are combined with `;`, as in `paired-ends;align_xgenus`.

Applying an AGP is a tight loop over a genome-sized sequence set, and getting the coordinate conventions wrong (1-based inclusive on both object and component, reverse-complement applied to the component slice before placement) silently corrupts every downstream coordinate:

```rust
use std::collections::HashMap;

#[derive(Debug)]
pub enum Part {
    Component { id: String, beg: usize, end: usize, reverse: bool },
    Gap { len: usize },
}

#[derive(Debug)]
pub struct AgpError(pub String);

/// Parse one AGP line into a Part, skipping comments/blank lines (Ok(None)).
pub fn parse_agp_line(line: &str) -> Result<Option<(String, Part)>, AgpError> {
    if line.is_empty() || line.starts_with('#') { return Ok(None); }
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() < 9 { return Err(AgpError(format!("expected 9 fields: {line}"))); }
    let object = f[0].to_string();
    let part = match f[4] {
        "N" | "U" => Part::Gap {
            len: f[5].parse().map_err(|_| AgpError(format!("bad gap_length: {}", f[5])))?,
        },
        "A" | "D" | "F" | "G" | "O" | "P" | "W" => {
            let beg: usize = f[6].parse().map_err(|_| AgpError("bad component_beg".into()))?;
            let end: usize = f[7].parse().map_err(|_| AgpError("bad component_end".into()))?;
            if beg == 0 || end < beg {
                return Err(AgpError(format!("bad component span {beg}-{end}")));
            }
            Part::Component {
                id: f[5].to_string(),
                beg,
                end,
                // '?', '0' and 'na' are treated as '+' per the AGP 2.1 spec.
                reverse: matches!(f[8], "-" | "minus"),
            }
        }
        other => return Err(AgpError(format!("unknown component_type {other}"))),
    };
    Ok(Some((object, part)))
}

#[inline]
fn revcomp_into(src: &[u8], dst: &mut Vec<u8>) {
    dst.reserve(src.len());
    for &b in src.iter().rev() {
        dst.push(match b {
            b'A' => b'T', b'C' => b'G', b'G' => b'C', b'T' => b'A',
            b'a' => b't', b'c' => b'g', b'g' => b'c', b't' => b'a',
            b'N' | b'n' => b,
            _ => b'N', // IUPAC ambiguity codes are not complemented
        });
    }
}

/// Build one object's sequence from its ordered parts.
pub fn build_object(
    parts: &[Part],
    contigs: &HashMap<String, Vec<u8>>,
) -> Result<Vec<u8>, AgpError> {
    let mut out = Vec::new();
    for p in parts {
        match p {
            Part::Gap { len } => out.extend(std::iter::repeat(b'N').take(*len)),
            Part::Component { id, beg, end, reverse } => {
                let src = contigs.get(id)
                    .ok_or_else(|| AgpError(format!("component {id} not in FASTA")))?;
                if *end > src.len() {
                    return Err(AgpError(format!(
                        "{id}: component_end {end} exceeds length {}", src.len())));
                }
                let slice = &src[beg - 1..*end];   // AGP is 1-based inclusive
                if *reverse { revcomp_into(slice, &mut out); } else { out.extend_from_slice(slice); }
            }
        }
    }
    Ok(out)
}
```

## Long-read scaffolding: ntLink

ntLink (Coombe, Warren, Wong, Nikolic & Birol, *Current Protocols*, 2023) scaffolds with long reads rather than with contigs or contact data. It computes ordered minimizer sketches (Ch. 23) of both the assembly and the reads, maps reads to contigs through shared minimizers without base-level alignment, treats each read spanning two contigs as evidence for a join, builds a graph whose nodes are oriented contigs and whose edges are supported joins, and traverses it with `abyss-scaffold`.

```bash
# single pass, k/w tuned for ONT (larger w = sparser sketch = faster, less sensitive)
ntLink scaffold target=asm.fa reads=ont.fq.gz k=32 w=250 t=24

# iterative, with liftover between rounds to avoid re-mapping from scratch
ntLink_rounds run_rounds_gaps target=asm.fa reads=ont.fq.gz k=24 w=250 rounds=5 t=24
```

`overlap=True` (the default) adds a step that detects and trims sequence overlapping across a join, which matters because long-read evidence frequently supports adjacency between contigs whose ends genuinely overlap, and naively inserting a gap there creates a duplication. `gap_fill` requires `overlap=True` and fills gaps with raw read sequence.

Two failure modes. Gap sequence from raw ONT reads carries that technology's error profile, so a gap-filled scaffold is locally at read accuracy rather than consensus accuracy and must be polished (Ch. 33); `soft_mask` fills with lowercase so the filled spans remain identifiable. More seriously, ntLink does not detect misassemblies: a chimeric contig is scaffolded as a unit and its error is propagated into a longer object with better-looking statistics. Scaffolding without error correction monotonically increases N50 and can monotonically increase error.

## Hi-C scaffolding: YaHS

YaHS (Zhou, McCarthy & Durbin, *Bioinformatics*, 2023) is the current default for proximity-ligation scaffolding. Hi-C reads are pre-mapped to contigs (Arima, Omni-C or HiC-Pro pipelines), duplicates marked, and the alignments supplied as BAM or BED.

The algorithm splits each contig into chunks at a chosen resolution and counts contacts per chunk pair. Cells within one contig are *intra-cells* and give the empirical contact-frequency-versus-separation curve; cells between contigs are *inter-cells*. For a candidate contig pair, inter-cell frequencies are normalized by expected values estimated from the medians of intra-cells at the same separation, and combined into a weighted sum. All four relative orientations are scored and the best is kept. Contigs become nodes, candidate joins become weighted edges, and the graph is simplified by filtering weak edges, trimming tips and blunt ends, resolving repeats, bubbles and ambiguous orientations, and removing transitive edges. Scaffolds are read off contiguous paths. Restriction-site counts, if given, normalize frequencies first, since contact counts scale with cut-site density rather than with proximity alone.

Two error-correction steps bracket the scaffolding: contigs can be broken at positions lacking Hi-C coverage before scaffolding, and scaffolds can be broken at joins lacking support after. Scaffolding then runs hierarchically, at increasing chunk size, each round taking the previous round's scaffolds as input.

```bash
# Arima 2-enzyme; drop contigs under 1 kb; default resolution ladder
yahs -e GATC,GANTC -l 1000 -o HG002.hap1 hap1.fa hic_to_hap1.bam

# Prepare for manual review in Juicebox
juicer pre -a -o out_JBAT hic_to_hap1.bin HG002.hap1_scaffolds_final.agp hap1.fa.fai \
  > out_JBAT.log 2>&1
java -Xmx32G -jar juicer_tools.jar pre out_JBAT.txt out_JBAT.hic \
  <(cat out_JBAT.log | grep PRE_C_SIZE | awk '{print $2" "$3}')
# ... edit in Juicebox, then apply the review back to sequence
juicer post -o out_JBAT out_JBAT.review.assembly out_JBAT.liftover.agp hap1.fa
```

| Input | Tool | N50 (L50) | N90 (L90) | Misassemblies | Source |
|---|---|---|---|---|---|
| Simulated T2T-CHM13 contigs (5,483 contigs, N50 715 kb), error-free | YaHS | 132.6 Mb (9) | 36.5 Mb (23) | 40 reloc / 21 inv / 0 transloc | Zhou et al. 2023 |
| same | SALSA2 | 43.9 Mb (22) | 3.3 Mb (103) | 262 / 55 / 0 | same |
| same | pin_hic | 51.5 Mb (19) | 8.5 Mb (68) | 171 / 115 / 0 | same |
| Real PacBio CHM13 (GCA_000983455.2; 4,961 contigs, 2.94 Gb, N50 10.5 Mb) | YaHS | 147.7 Mb (8) | 39.4 Mb (22) | 2,627 (QUAST-LG total) | same |
| same | SALSA2 | 102.7 Mb (11) | 8.1 Mb (42) | 2,835 | same |
| same | pin_hic | 87.9 Mb (12) | 14.6 Mb (38) | 2,799 | same |

With 30 errors injected from 25 erroneous contigs, YaHS corrected 28 and SALSA2 14, with no false-positive breaks from either; pin_hic does not correct errors explicitly. On the simulated error-free input YaHS placed over 92% of sequence into 25 major scaffolds above 35 Mb.

Note what the real-CHM13 row shows: YaHS has the best contiguity *and* roughly 2,600 misassemblies by QUAST-LG, barely fewer than its competitors. Hi-C scaffolding at chromosome scale is accurate; Hi-C scaffolding at the 100 kb scale is not, and the total misassembly count is dominated by short-range order and orientation errors that contact decay cannot constrain.

The hard precondition is that **input contigs must come from a single haplotype**. Supplying a diploid or dual assembly to a Hi-C scaffolder produces chimeric scaffolds that alternate haplotypes, because Hi-C contacts link homologous loci as readily as adjacent ones. Scaffold each haplotype separately, after phasing (Ch. 30).

## Reference-guided scaffolding: RagTag

RagTag (Alonge et al.) orders and orients query contigs by whole-genome alignment to a reference. It never modifies query sequence: it reorders, reorients and joins with N runs.

```bash
# order/orient against a reference, infer gap sizes from the alignment
ragtag.py scaffold ref.fa query.fa -t 24 -r -g 100 -m 100000 -u -o ragtag_out

# homology-based misassembly correction (breaks the query where alignments disagree)
ragtag.py correct ref.fa query.fa -t 24 -o ragtag_correct

# patch gaps in a target with sequence from another assembly of the same sample
ragtag.py patch target.fa donor.fa -t 24 -o ragtag_patch
```

The confidence scores are the part worth reading. `-i` is grouping confidence: 0.5 means the query aligns equally well to two reference sequences. `-a` is location confidence and `-s` orientation confidence, where 1 means every alignment is on the reverse strand. Default aligner parameters are `-x asm5` for minimap2 and `--maxmatch -l 100 -c 500` for nucmer. Without `-r`, every gap is written as exactly 100 bp, which is a placeholder and should be recorded as a `U` gap, not an estimate.

The failure mode is categorical rather than statistical: reference-guided scaffolding *imposes the reference's structure on the query*. A genuine inversion, translocation or large indel in the sample is either broken by `correct` (which treats disagreement with the reference as a query misassembly) or flattened by `scaffold` into reference order. For a sample expected to differ structurally from the reference (any cancer genome, any wild accession, any non-reference population, anything with a known rearrangement), reference-guided scaffolding destroys exactly the signal of interest. It is appropriate for closely related, structurally conserved material and for generating a coordinate system for annotation transfer (Ch. 37), and `ragtag.py patch` is useful for closing gaps from a second assembly of the *same* sample. A "chromosome-level assembly" produced by RagTag against a reference is a statement about the reference, not about the sample.

## Gap closure

Three distinct strategies, in increasing order of reliability.

**Fill from raw reads.** `ntLink ... gap_fill` and similar tools extract read sequence spanning the gap. Fast, applicable wherever a read spans, and produces sequence at read accuracy that must be polished.

**Fill from a second assembly.** `ragtag.py patch` and `quartet GapFiller` with assembled contigs as donors. Higher accuracy because the donor sequence is already consensus. Requires that the donor assembled what the target did not, which is common when two assemblers with different graph formalisms are run on the same data (Ch. 30): Verkko and hifiasm (UL) fail in partly non-overlapping places.

**Resolve the graph.** Go back to the assembly graph and find the path manually. This is what the T2T-CHM13 and T2T-HG002 efforts did for the hardest gaps, and it is the only approach that resolves a gap whose span no read crosses and no other assembly contains.

quarTeT (Lin et al., *Horticulture Research*, 2023) packages gap filling together with the verification steps it needs. `GapFiller` extracts the flanking sequence either side of each gap as anchors, aligns the anchors to the supplied contigs or ultra-long reads, and when an anchor pair aligns to the same donor sequence in a consistent relative position, inserts the intervening donor sequence; with several candidates it takes the one with highest homology to both anchors. It never modifies existing sequence, and it aligns only the small flanking regions, which is what makes it fast.

```bash
# close gaps using contigs from a second assembler, then ultra-long reads
quartet GapFiller -d draft.scaffolds.fa -g verkko.contigs.fa ont_ul.100k.fasta \
  -f 5000 -l 1000 -i 40 -m 1000000 -t 24 -p HG002

# telomere census: which chromosome ends actually carry the repeat
quartet TeloExplorer -i HG002.gapfilled.fa -c animal -m 100 -p HG002

# centromere candidates from tandem repeat structure plus TE content
quartet CentroMiner -i HG002.gapfilled.fa --TE te_anno.gff3 -t 24 -p HG002
```

`TeloExplorer -c animal` searches TTAGGG, `-c plant` searches TTTAGGG, and `-c other` (default) takes tidk's suggested motif from the data. It reports the monomer and repeat count per chromosome end, which is the direct test of the "telomere-to-telomere" claim: a T2T assembly must show the telomeric repeat array at both ends of every chromosome, and an assembly that reports it at 38 of 46 ends is not T2T regardless of its gap count. `CentroMiner` identifies tandem repeat monomers, selects likely centromeric ones by period and copy number, clusters them, aligns representatives back to the chromosomes, extends continuous matching regions into candidates, and scores by total match length and retrotransposon content. Its own documentation states that manual candidate selection is strongly recommended, which is an accurate assessment: the method identifies tandem arrays, and whether an array is *the* centromere is a question about kinetochore assembly that sequence alone does not answer (Ch. 2).

## Manual curation

Curation is not quality control applied after the fact. It is a sequence of edits (break, join, reorder, reorient, remove) applied by a human reading orthogonal evidence tracks, and it is the step that converts a good automated assembly into a reference.

Howe et al. (*GigaScience*, 2021) quantified it over 111 assemblies totalling 174 Gb from the VGP and Darwin Tree of Life projects. The average assembly received **221 interventions per Gb**: 67 breaks, 105 joins and 49 false-duplication removals. Mean assembly length fell 2% (curation adds no new sequence), mean scaffold N50 rose 40%, and mean scaffold count fell 29%. Scaffold N50 improvement varied enormously by starting assembly, improving several hundred fold for fragmented inputs and *halving* for over-scaffolded ones, which is the clearest available evidence that automated scaffolding produces both too few and too many joins. On average 96% of sequence was assigned to chromosome level. Effort was roughly 3 days per 1 Gb at roughly 100 kb resolution. For the starfish *Asterias rubens* specifically: 75 breaks, 216 joins, 1 duplicate removal, 97% of sequence assigned to 22 chromosomes.

| Error class | What it is | Diagnostic signature | Fix |
|---|---|---|---|
| Misjoin | Two unrelated sequences joined | Hi-C contact map discontinuity at the join; clipped long-read alignments | break |
| Missed join | Adjacent sequence left in separate scaffolds | Strong off-diagonal Hi-C contact block between scaffold ends | join |
| False duplication | Haplotypic sequence retained as two copies | ~half-depth read coverage over both copies; self-alignment at high identity | remove one copy (`purge_dups`) |
| Collapse | Repeat under-represented | elevated read coverage; depth above the diploid mode | needs new sequence, not an edit |
| Contamination | Vector, adapter, lab or natural contaminant; organelle | anomalous GC/coverage in BlobToolKit; megaBLAST hit | remove, or submit organelles separately |
| Sex chromosome misassignment | Sex-linked scaffolds treated as autosomal | ~half autosomal coverage in the heterogametic sex; marker genes | relabel |
| Order/orientation error | Correct components, wrong arrangement | Hi-C map inconsistent with the proposed path | reorder / reorient |

The point of the diagnostic column is that the signatures are mutually distinguishable: a collapse raises coverage, a false duplication halves it, a misjoin leaves coverage alone and breaks the contact map. Curation is therefore a *joint* reading of coverage and contact data, which is why single-evidence tools misfire. Hi-C-only error correction cannot see a collapse, and coverage-only methods cannot see a misjoin between two correctly assembled sequences.

Tooling: Hi-C maps are viewed in HiGlass or PretextView, read coverage plots flag collapses and clipped-read joins, gEVAL combines data types in one browser, and Juicebox with YaHS's `juicer pre -a` / `juicer post` round trip applies edits through the AGP so the result stays reproducible. Every change is logged and the corrected assembly regenerated automatically rather than hand-edited, which is the practice that makes curation auditable.

Contamination screening deserves a specific note because it is both mechanical and easy to omit. Verkko's `--screen-human-contaminants` (rDNA, mitochondria, EBV) exists because those three sequences otherwise form high-coverage tangles that distort the coverage estimates used for every downstream graph decision. EBV appears because lymphoblastoid cell lines, the source of most human reference samples including HG002, are EBV-transformed.

## The pipeline behind a published diploid reference

T2T-HG002 v1.1 (Hansen, Dwarshuis et al. 2025) is the worked example, and its shape is typical. An initial Verkko assembly from roughly 170x HiFi and 209x ONT-UL with parental Illumina phasing; Strand-seq and Hi-C to scaffold across the rDNA arrays; gaps closed by patching from alternate assemblies or by resolving the assembly graph by hand; three rounds of partly crowdsourced curation making 38,037 small corrections and 210 larger consensus patches totalling 14,182,804 bp. Merqury QV went from 63.1 (v0.7) to 68.9 (v1.1), or 76.2 using 21-mers. 99.35% of the 6.0 Gb diploid assembly has no detectable error; 3,172 low-confidence regions cover 38.8 Mb, of which about 86.3% is rDNA arrays flagged in their entirety.

Two readings of that history. First, the automated portion produced an assembly roughly 1.5 orders of magnitude less accurate than the curated result, and the curation was not a polish pass but 38,247 discrete decisions. Second, the residual uncertainty is concentrated and identified rather than distributed: naming 38.8 Mb as low-confidence is more useful than a genome-wide QV, and the published benchmark intervals exclude it.

A reproducible version of the automatable part, for the common case of a phased assembly that needs per-haplotype scaffolding and gap closure (Ch. 18):

```nextflow
#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

params.hifi      = null
params.ont_ul    = null
params.hic_r1    = null
params.hic_r2    = null
params.pat_yak   = null
params.mat_yak   = null
params.enzyme    = 'GATC,GANTC'
params.outdir    = 'results'

process HIFIASM_UL_TRIO {
    cpus 48
    memory '512 GB'
    publishDir "${params.outdir}/assembly", mode: 'copy'

    input:
    path hifi
    path ul
    path pat
    path mat

    output:
    tuple val('hap1'), path('asm.dip.hap1.p_ctg.fa'), emit: hap1
    tuple val('hap2'), path('asm.dip.hap2.p_ctg.fa'), emit: hap2
    path 'asm.*.gfa',                                 emit: graphs

    script:
    """
    seqkit seq -m 100000 ${ul} > ul.100k.fa
    hifiasm -o asm -t ${task.cpus} \\
        -1 ${pat} -2 ${mat} --ul ul.100k.fa ${hifi}
    for h in hap1 hap2; do
        awk '/^S/{print ">"\$2"\\n"\$3}' asm.dip.\$h.p_ctg.gfa \\
            | fold -w 60 > asm.dip.\$h.p_ctg.fa
    done
    """
}

process HIC_MAP {
    cpus 32
    tag { hap }

    input:
    tuple val(hap), path(asm)
    path r1
    path r2

    output:
    tuple val(hap), path(asm), path("${hap}.hic.bam"), path("${asm}.fai")

    script:
    """
    samtools faidx ${asm}
    bwa index ${asm}
    bwa mem -5SP -t ${task.cpus} ${asm} ${r1} ${r2} \\
      | samtools view -@4 -bh -F 2316 - \\
      | samtools sort -n -@8 -o named.bam -
    bammarkduplicates2 I=named.bam O=${hap}.hic.bam index=0
    """
}

process YAHS {
    cpus 8
    tag { hap }
    publishDir "${params.outdir}/scaffolds", mode: 'copy'

    input:
    tuple val(hap), path(asm), path(bam), path(fai)

    output:
    tuple val(hap), path("${hap}_scaffolds_final.fa"), path("${hap}_scaffolds_final.agp")

    script:
    """
    yahs -e ${params.enzyme} -l 1000 -o ${hap} ${asm} ${bam}
    """
}

process QUARTET_GAPFILL {
    cpus 24
    tag { hap }
    publishDir "${params.outdir}/gapfilled", mode: 'copy'

    input:
    tuple val(hap), path(scaffolds), path(agp)
    path donor

    output:
    tuple val(hap), path("${hap}.genome.fill.fasta")

    script:
    """
    quartet GapFiller -d ${scaffolds} -g ${donor} \\
        -f 5000 -l 1000 -i 40 -t ${task.cpus} -p ${hap} --overwrite
    """
}

process TELO_CENSUS {
    tag { hap }
    publishDir "${params.outdir}/qc", mode: 'copy'

    input:
    tuple val(hap), path(fasta)

    output:
    path "${hap}.telo.info"

    script:
    """
    quartet TeloExplorer -i ${fasta} -c animal -m 100 -p ${hap} --noplot
    """
}

workflow {
    asm = HIFIASM_UL_TRIO(
        file(params.hifi), file(params.ont_ul),
        file(params.pat_yak), file(params.mat_yak))

    haps = asm.hap1.mix(asm.hap2)
    mapped = HIC_MAP(haps, file(params.hic_r1), file(params.hic_r2))
    scaf   = YAHS(mapped)
    filled = QUARTET_GAPFILL(scaf, file(params.ont_ul))
    TELO_CENSUS(filled)
}
```

`-F 2316` drops unmapped, mate-unmapped, secondary and supplementary alignments, and `-5SP` puts bwa-mem into the mode appropriate for Hi-C read pairs (no pairing heuristics, mark shorter split hits as secondary). Name-sorting before duplicate marking is required because Hi-C duplicates are defined on the pair, not on a coordinate.

What this pipeline does not do is curate, and no pipeline does. The outputs to inspect before claiming anything about the result are the Hi-C contact map of each scaffolded haplotype, the coverage track from realigning HiFi and ONT reads to it, the telomere census, and the assembly graph that produced the contigs. Scaffolding statistics computed without those are statements about an ordering, not about a genome.
