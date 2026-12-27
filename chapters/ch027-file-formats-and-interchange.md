# Chapter 27 - File Formats and Interchange

- [FASTA and FASTQ](#fasta-and-fastq)
- [SAM, BAM, and BGZF](#sam-bam-and-bgzf)
  - [BGZF](#bgzf)
  - [Indexes](#indexes)
- [CRAM](#cram)
  - [The actual container structure](#the-actual-container-structure)
  - [What the structure buys and what it costs](#what-the-structure-buys-and-what-it-costs)
- [VCF and BCF](#vcf-and-bcf)
- [GFA](#gfa)
- [Interval formats and the off-by-one](#interval-formats-and-the-off-by-one)
- [Matrix formats for single-cell and multi-omic data](#matrix-formats-for-single-cell-and-multi-omic-data)
- [Choosing, and the cost of choosing wrongly](#choosing-and-the-cost-of-choosing-wrongly)
- [htslib and noodles](#htslib-and-noodles)

A genomics file format is a decision about which access pattern is cheap. FASTQ makes sequential streaming cheap and random access impossible. BAM makes coordinate-range queries cheap and column projection impossible. CRAM makes column projection cheap and requires a reference to exist. Choosing wrongly costs orders of magnitude, and the cost is usually paid years later by someone else.

## FASTA and FASTQ

FASTA is a header line beginning `>`, followed by sequence on one or more lines. FASTQ is a header beginning `@`, one sequence line, a `+` line, and one quality line of the same length as the sequence.

The "one line" in FASTQ is convention, not specification. Nothing in the format forbids wrapping, and the quality line may begin with `@`, which makes naive four-line parsing unsafe in principle. In practice every producer emits unwrapped FASTQ and every consumer assumes it, so the four-line assumption is safe for sequencing output and unsafe for anything hand-constructed.

Quality is Phred, offset by 33 (`!` = Q0). The historical Solexa/Illumina-1.3 offset of 64 is dead but still appears in archived data, and the only reliable discriminator is the observed character range: any character below `;` implies offset 33.

Random access requires an index. `samtools faidx` writes a `.fai` with five tab-separated columns per sequence: name, length, byte offset of the first base, bases per line, bytes per line. The last two are what make the index work, because they let an offset within the sequence be converted to a byte offset arithmetically. A FASTA with inconsistent line lengths cannot be `.fai`-indexed at all. For compressed FASTA, the file must be BGZF-compressed, as described under SAM, BAM and BGZF below, with an additional `.gzi` mapping uncompressed to compressed offsets; plain `gzip` output cannot be indexed.

```rust
use std::{env, fs::File, io::{self, BufReader}};
use noodles::fastq;

/// Streaming FASTQ QC: one reusable record buffer, no per-record allocation.
fn main() -> io::Result<()> {
    let src = env::args().nth(1).expect("usage: fqscan <in.fastq>");
    let mut reader = fastq::io::Reader::new(BufReader::with_capacity(1 << 20, File::open(src)?));

    let mut record = fastq::Record::default();
    let mut n_reads = 0u64;
    let mut n_bases = 0u64;
    let mut qhist = [0u64; 94];          // Phred histogram over the Sanger range
    let mut len_sum_sq = 0u128;
    let mut lengths: Vec<u32> = Vec::new();

    while reader.read_record(&mut record)? != 0 {
        let seq = record.sequence();
        let qs = record.quality_scores();
        if seq.len() != qs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("length mismatch in record {:?}", record.name()),
            ));
        }
        n_reads += 1;
        n_bases += seq.len() as u64;
        len_sum_sq += (seq.len() as u128).pow(2);
        lengths.push(seq.len() as u32);
        for &q in qs {
            let p = q.saturating_sub(b'!');
            qhist[(p as usize).min(93)] += 1;
        }
    }

    // Error-probability-weighted mean quality. Averaging Phred scores directly
    // understates the error rate because Q is logarithmic in p.
    let total: u64 = qhist.iter().sum();
    let p_mean: f64 = qhist
        .iter()
        .enumerate()
        .map(|(q, &n)| (n as f64) * 10f64.powf(-(q as f64) / 10.0))
        .sum::<f64>()
        / total.max(1) as f64;
    let q_mean = -10.0 * p_mean.log10();

    // N50 of the read-length distribution.
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    let half = n_bases / 2;
    let mut acc = 0u64;
    let mut n50 = 0u32;
    for l in &lengths {
        acc += *l as u64;
        if acc >= half {
            n50 = *l;
            break;
        }
    }

    println!("reads\t{n_reads}");
    println!("bases\t{n_bases}");
    println!("mean_len\t{:.1}", n_bases as f64 / n_reads.max(1) as f64);
    // Length-weighted mean: the mean length of the read a base sits in.
    println!("weighted_mean_len\t{:.1}", len_sum_sq as f64 / n_bases.max(1) as f64);
    println!("read_n50\t{n50}");
    println!("mean_q\t{q_mean:.2}");
    Ok(())
}
```

`read_record` fills a caller-owned `Record` whose `Vec` buffers are reused across iterations, so a run over $10^9$ reads performs a bounded number of allocations rather than $4 \times 10^9$. The `records()` iterator that `noodles` also provides yields owned `Record` values and allocates per record; the difference is roughly a factor of two in throughput on short reads and is the single most common performance mistake in Rust bioinformatics code.

## SAM, BAM, and BGZF

SAM is tab-separated text: eleven mandatory fields (QNAME, FLAG, RNAME, POS, MAPQ, CIGAR, RNEXT, PNEXT, TLEN, SEQ, QUAL) plus typed `TAG:TYPE:VALUE` auxiliary fields. POS is 1-based inclusive.

BAM is the binary encoding of the same model, wrapped in BGZF. A BAM record is:

| Field | Type | Notes |
|---|---|---|
| `block_size` | int32 | bytes in the rest of the record |
| `refID` | int32 | index into the header's reference list, $-1$ for unmapped |
| `pos` | int32 | 0-based, $-1$ for unplaced |
| `l_read_name` | uint8 | includes the NUL terminator |
| `mapq` | uint8 | |
| `bin` | uint16 | index bin, derivable from pos and reference span |
| `n_cigar_op` | uint16 | |
| `flag` | uint16 | |
| `l_seq` | int32 | |
| `next_refID` | int32 | |
| `next_pos` | int32 | |
| `tlen` | int32 | |
| `read_name` | char[`l_read_name`] | NUL-terminated |
| `cigar` | uint32[`n_cigar_op`] | `op_len << 4 \| op`, ops `MIDNSHP=X` as 0..8 |
| `seq` | uint8[(`l_seq`+1)/2] | 4 bits per base, high nibble first, over `=ACMGRSVTWYHKDBN` |
| `qual` | char[`l_seq`] | Phred, *not* offset by 33; 0xFF means absent |
| `aux` | bytes | typed fields to the end of the record |

Three consequences of this layout are load-bearing.

The 4-bit sequence encoding packs two bases per byte over a 16-symbol alphabet, which accommodates IUPAC ambiguity codes and the `=` match-to-reference symbol. Decoding a base requires a nibble extract and a table lookup, and reverse-complementing requires decoding, so tools that scan sequence do not get to work on the packed form directly.

`n_cigar_op` is 16 bits, so a CIGAR with more than 65535 operations is unrepresentable. Long reads against a repetitive reference routinely exceed this. The spec's workaround places the real CIGAR in a `CG:B,I` auxiliary array and writes `<l_seq>S<ref_span>N` as the record's CIGAR, which is correct but means a reader that ignores `CG` silently mis-parses such records.

Quality in BAM is raw Phred, in SAM it is Phred+33. Round-tripping between the two formats with code that forgets the offset produces a file that looks valid and is wrong by 33 everywhere.

### BGZF

BGZF is a sequence of standard gzip members, each with an `FEXTRA` field carrying the `BC` subfield whose two-byte payload is `BSIZE`, the total block size minus one. Each block's uncompressed payload is at most 65536 bytes. Because every member is independently inflatable and self-delimiting, a BGZF file can be decompressed from any block boundary and can be concatenated without re-compression. A file ends with a specific 28-byte empty block, so truncation is detectable.

A *virtual offset* is a 64-bit value packing the byte offset of the block in the file in the high 48 bits and the byte offset within the inflated block in the low 16 bits:

$$ \mathrm{voffset} = (\mathrm{coffset} \ll 16) \;|\; \mathrm{uoffset}. $$

This is the addressing unit of every htslib index. The 48-bit compressed offset caps a BGZF file at 256 TiB, which is not a practical limit; the 16-bit uncompressed offset is exactly the block payload size, which is why the payload cap is 65536 and not larger.

### Indexes

BAI uses the UCSC binning scheme: a six-level hierarchy with the finest bin spanning $2^{14}$ bp and the coarsest $2^{29}$ bp, bin numbers allocated as 0 (whole reference), 1-8, 9-72, 73-584, 585-4680, 4681-37448. The levels hold 1, 8, 64, 512, 4096 and 32768 bins respectively. A record is placed in the smallest bin containing its reference span; a range query visits every bin at every level that overlaps the range, which for a whole-reference query is all 37449 of them and for a narrow query is six. Each bin stores a list of virtual-offset chunks, plus a linear index of the first record overlapping each 16 kbp window to prune chunks that begin before the query.

BAI's $2^{29}$ ceiling fails on references longer than 512 Mbp, which includes several plant and amphibian chromosomes. CSI generalises the same scheme with configurable `min_shift` and `depth`, removing the ceiling, and is the format `samtools index -c` produces. Tabix is CSI applied to BGZF-compressed tab-delimited text with a column specification for sequence, start and end.

```rust
use std::{env, fs::File, io};
use noodles::{
    bam,
    sam::alignment::record::{cigar::op::Kind, data::field::{Tag, Value}},
};

/// Zero-copy BAM scan: `bam::Record` is a borrowed view over the uncompressed
/// BGZF block, so CIGAR, sequence and auxiliary data are parsed on demand and
/// nothing per-record is heap-allocated after the first read.
fn main() -> io::Result<()> {
    let src = env::args().nth(1).expect("usage: bamscan <in.bam>");
    let mut reader = bam::io::Reader::new(File::open(src)?);
    let header = reader.read_header()?;
    let n_refs = header.reference_sequences().len();

    let mut record = bam::Record::default();
    let (mut mapped, mut unmapped, mut dup, mut secondary) = (0u64, 0u64, 0u64, 0u64);
    let mut aligned_bases = 0u64;
    let mut clipped_bases = 0u64;
    let mut edit_distance = 0u64;
    let mut mapq_hist = [0u64; 256];

    while reader.read_record(&mut record)? != 0 {
        let flags = record.flags();
        if flags.is_duplicate() {
            dup += 1;
        }
        if flags.is_secondary() || flags.is_supplementary() {
            secondary += 1;
            continue;
        }
        if flags.is_unmapped() {
            unmapped += 1;
            continue;
        }
        mapped += 1;
        mapq_hist[record.mapping_quality().map(u8::from).unwrap_or(255) as usize] += 1;

        for op in record.cigar().iter() {
            let op = op?;
            match op.kind() {
                Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                    aligned_bases += op.len() as u64
                }
                Kind::SoftClip | Kind::HardClip => clipped_bases += op.len() as u64,
                _ => {}
            }
        }

        if let Some(value) = record.data().get(&Tag::EDIT_DISTANCE).transpose()? {
            edit_distance += match value {
                Value::UInt8(n) => u64::from(n),
                Value::UInt16(n) => u64::from(n),
                Value::UInt32(n) => u64::from(n),
                Value::Int8(n) => n.max(0) as u64,
                Value::Int16(n) => n.max(0) as u64,
                Value::Int32(n) => n.max(0) as u64,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "NM is not an integer",
                    ))
                }
            };
        }
    }

    println!("reference_sequences\t{n_refs}");
    println!("primary_mapped\t{mapped}");
    println!("unmapped\t{unmapped}");
    println!("secondary_or_supplementary\t{secondary}");
    println!("duplicate\t{dup}");
    println!("mapq0_fraction\t{:.4}", mapq_hist[0] as f64 / mapped.max(1) as f64);
    println!("soft_or_hard_clipped_bases\t{clipped_bases}");
    println!(
        "gap_compressed_identity\t{:.5}",
        1.0 - edit_distance as f64 / aligned_bases.max(1) as f64
    );
    Ok(())
}
```

`bam::Record` holds the raw record bytes; `cigar()`, `sequence()`, `data()` return views that parse lazily from those bytes. A scan that touches only FLAG and MAPQ never decodes sequence or auxiliary data at all. The contrast is `read_record_buf`, which materialises a `RecordBuf` with owned, decoded fields: correct and convenient, several times slower, and the right choice only when the record must outlive the next read.

## CRAM

CRAM separates a record into independently compressed *data series* (read names, flags, positions, quality strings, each CIGAR component, each tag) and codes aligned bases as differences from a reference. A base that matches the reference costs nothing beyond its position's contribution to the substitution series.

### The actual container structure

A CRAM file is a 26-byte file definition, a CRAM header container, zero or more data containers, and an EOF container.

| Data type | Name | Value |
|---|---|---|
| byte[4] | format magic number | `CRAM` (0x43 0x52 0x41 0x4D) |
| unsigned byte | major format number | 3 |
| unsigned byte | minor format number | 0 or 1 |
| byte[20] | file id | file name or SHA1 checksum |

A container header is:

| Data type | Name |
|---|---|
| int32 | length |
| itf8 | reference sequence id |
| itf8 | starting position on the reference |
| itf8 | alignment span |
| itf8 | number of records |
| ltf8 | record counter |
| ltf8 | bases |
| itf8 | number of blocks |
| array&lt;itf8&gt; | landmarks |
| int | crc32 |
| byte[ ] | blocks |

`itf8` and `ltf8` are variable-length integer encodings whose leading bits give the byte count, so small values cost one byte. The `landmarks` array holds the byte offsets of each slice within the container, which is what makes slice-level random access possible without scanning. Within a container the first block is the compression header; slices follow, each a slice header block, a core data block, and zero or more external data blocks.

Every block, whatever its role, has the same frame:

| Data type | Name | Notes |
|---|---|---|
| byte | method | compression method |
| byte | block content type id | content type |
| itf8 | block content id | links external blocks to data series; 0 for non-external blocks |
| itf8 | size in bytes | after compression |
| itf8 | raw size in bytes | before compression |
| byte[ ] | block data | payload |
| byte[4] | CRC32 | over the preceding block bytes |

For method 0 (raw) the compressed and raw sizes must be equal, and a block whose raw size is zero is treated as empty.

| Block content type | ID |
|---|---|
| FILE_HEADER | 0 |
| COMPRESSION_HEADER | 1 |
| SLICE_HEADER | 2 |
| (reserved) | 3 |
| EXTERNAL_DATA | 4 |
| CORE_DATA | 5 |

| Compression method | ID | Introduced |
|---|---|---|
| raw | 0 | |
| gzip | 1 | |
| bzip2 | 2 | v2.0 |
| lzma | 3 | v3.0 |
| rans4x8 | 4 | v3.0 |
| rans4x16 | 5 | v3.1 |
| adaptive arithmetic coder | 6 | v3.1 |
| fqzcomp | 7 | v3.1 |
| name tokeniser | 8 | v3.1 |

The compression header block (content type 1) carries three maps. The **preservation map** holds `RN` (read names included), `AP` (alignment positions stored as deltas), `RR` (reference required), the mandatory `SM` (substitution matrix, `byte[5]`) and the mandatory `TD` (tag id dictionary, `array<byte>`). The **data series encoding map** has two-byte keys: `BF` (bit flags), `CF` (CRAM flags), `RI` (reference id), `RL` (read length), `AP`, `RG`, `RN`, `MF`, `NS`, `NP`, `TS`, `NF`, `TL`, `FN`, `FC`, `FP`, `DL`, `BB`, `QQ`, `BS`, `IN`, `RS`, `PD`, `HC`, `SC`, `MQ`, `BA`, `QS`. The legacy `TC` and `TN` keys are skipped. The **tag encoding map** keys are ITF8 integers formed as `(char1 << 16) + (char2 << 8) + type`.

The slice header block (content type 2) is never compressed:

| Data type | Name |
|---|---|
| itf8 | reference sequence id |
| itf8 | alignment start |
| itf8 | alignment span |
| itf8 | number of records |
| ltf8 | record counter |
| itf8 | number of blocks |
| itf8[ ] | block content ids |
| itf8 | embedded reference bases block content id, or $-1$ |
| byte[16] | reference md5 |
| byte[ ] | optional tags |

The core data block (content type 5) is a most-significant-bit-first bit stream holding the records' non-external fields. External data blocks (content type 4) are byte streams, each with a positive content id matching an `EXTERNAL` encoding's parameter. One slice has one core block and as many external blocks as there are externally encoded series.

Encodings are chosen per series by the writer:

| Codec | ID |
|---|---|
| NULL | 0 |
| EXTERNAL | 1 |
| GOLOMB (deprecated) | 2 |
| HUFFMAN | 3 |
| BYTE_ARRAY_LEN | 4 |
| BYTE_ARRAY_STOP | 5 |
| BETA | 6 |
| SUBEXP | 7 |
| GOLOMB_RICE (deprecated) | 8 |
| GAMMA | 9 |

`EXTERNAL` takes one parameter, the itf8 content id of the external block, and stores bytes as-is and integers as ITF8. The EOF container is an empty container with reference sequence id $-1$ and alignment start 4542278, 38 bytes in total.

### What the structure buys and what it costs

Series separation makes column projection possible. `samtools flagstat` on an NA12878 CRAM took 7 min 5 s against 22 min 52 s for the equivalent BAM, because only the flag series needs decoding (Bonfield, 2022). Compression improves because each series is homogeneous: positions are near-monotonic, flags take few values, read names share long prefixes.

CRAM 3.1's codecs exploit exactly that homogeneity. The improved rANS adds PACK (bit-packing small alphabets), RLE and STRIPE (de-interleaving 16/32-bit integers) transforms; `fqzcomp` models quality with up to 16 bits of context; the name tokeniser (`tok3`) splits read names into fields and delta-codes them. On the first million NovaSeq records, quality values compressed to 9.17 MB with rANS32x16-AVX512 O0 PACK+RLE at 627 MB/s encode and 1302 MB/s decode, 8.12 MB with the order-1 arithmetic coder PACK+RLE at 156/115 MB/s, and 7.21 MB with `fqzcomp -s1` at 21.4/26.7 MB/s. On ten blocks of 100 000 name-sorted NovaSeq read names, `tok3 -19` gave 0.88 MB against bzip2's 2.52 MB. Against CRAM 3.0 at the equivalent profile, CRAM 3.1 is 7% to 16% smaller on HiSeq data and 16% smaller on NovaSeq at the `normal` profile, with CRAM 3.1 files 3.1 to 3.5 times smaller than BAM on NovaSeq. PacBio CLR data changes little across CRAM versions: its quality values are high-entropy and dominate the file.

The costs are structural.

**The reference is part of the file's meaning.** Each slice records the MD5 of the reference region it was encoded against. Lose that exact reference, down to the byte, and aligned bases cannot be reconstructed. `samtools` resolves references through `REF_PATH`/`REF_CACHE` against the EBI's MD5-keyed service, which means decoding a CRAM can silently require network access. Writing with `--output-fmt-option embed_ref=1` puts the referenced bases in the slice (that is what the embedded-reference content id in the slice header is for) at a size cost, and is the right choice for archival.

**Unmapped and unplaced reads do not benefit.** Reads with no reference position are stored as literal sequence. A file of mostly unmapped reads compresses in CRAM about as well as in BAM.

**Lossy modes are irreversible.** CRAM supports quality binning and read-name discarding. Both are defensible and both are one-way, so the decision has to be made with the downstream analysis in hand.

**Decode is slower than BAM.** Bonfield reports that all CRAMs except the LZMA ones encode faster than their BAM equivalents, but BAM remains quicker to decode, measured on 12 threads of an Intel Xeon E5-2660 at 2.20 GHz with SAMtools 1.13 and scalar rANS. CRAM's advantage appears when the query touches few series; it reverses when every field of every record is needed.

## VCF and BCF

VCF is tab-separated text with a `##`-prefixed header declaring `INFO`, `FORMAT`, `FILTER`, `contig` and `ALT` definitions with their types and cardinalities, then eight fixed columns (CHROM, POS, ID, REF, ALT, QUAL, FILTER, INFO) plus FORMAT and one column per sample. POS is 1-based; indels are represented with a shared preceding base, which is the source of the field's most persistent normalisation problem: the same indel has many valid representations, and `bcftools norm -f ref.fa -m -any` (left-align, split multiallelics) is a prerequisite for any comparison between callsets.

BCF2 is the binary form: a typed-value encoding where each atom's type byte carries a 4-bit type code (missing, int8, int16, int32, float, char) and a 4-bit count, with count 15 signalling an explicit following length. Strings in `INFO`, `FORMAT` and `FILTER` are replaced by integer keys into a header dictionary, so a repeated tag costs one small integer per record instead of its name. BCF is BGZF-framed and CSI-indexable.

The scaling failure is the project VCF. A joint callsite matrix over $N$ samples and $M$ sites stores $N \times M$ genotype entries whether or not they are informative, and both $N$ and $M$ grow with cohort size: more samples means more sites, so the file grows quadratically. At $N = 10^5$ whole genomes the pVCF is petabyte-scale and unusable even though almost every entry is homozygous reference.

Every production response is the same idea applied differently: do not store the reference entries.

| Approach | Representation | Query model |
|---|---|---|
| gVCF per sample | Reference blocks with banded confidence, variant records | Joint-genotype on demand |
| Hail MatrixTable | Partitioned, column-oriented entries on object storage | Distributed relational algebra |
| Hail VDS | Reference blocks plus a sparse variant matrix, kept separate | Densify only the requested interval |
| Genomic Variant Store | Sharded relational tables (BigQuery) | SQL over sample/site shards |
| `savvy`, sparse-genotype VCF | Sparse encoding of non-reference entries | Direct read, VCF-compatible API |

The pattern is that reference-block representations preserve the distinction between "homozygous reference with evidence" and "no data", which a dense pVCF collapses into the same `0/0` or `./.` and which is exactly the distinction a burden test needs.

## GFA

GFA describes a sequence graph as lines keyed by type. GFA 1.0: `H` header, `S` segment (an id and a sequence), `L` link (two oriented segment ends and a CIGAR overlap), `C` containment, `P` path (an ordered list of oriented segments plus overlap CIGARs). GFA 1.1 adds `W`, a walk, which expresses a haplotype traversal as an ordered oriented segment list with a sample, haplotype index and coordinate range, and is both more compact and more semantically precise than encoding haplotypes as `P` lines. GFA 2.0 is a separate model with `E` edges, `G` gaps, `U` unordered and `O` ordered groups, with explicit positional edges rather than end-to-end links; it is specified but much less used.

`rGFA` is a convention rather than a dialect: segments carry `SN` (stable sequence name), `SO` (offset on that sequence) and `SR` (rank, 0 for the reference backbone), which gives every node a coordinate in a linear reference frame. This is what lets a graph-based callset be projected back to GRCh38 coordinates, and is the mechanism behind `vg`'s and `minigraph`'s reference-relative output (Ch. 36).

What GFA does not provide: any index, so a range query requires a full parse and an external structure; any canonical node ordering, so two tools' graphs of the same genome are not diffable; any phasing beyond what `W` lines express; and any statement of allele frequency, which is why pangenome resources ship GFA plus a separate `GBZ` or `VCF` for variation.

## Interval formats and the off-by-one

BED is 0-based, half-open: `chr1 0 100` is the first 100 bases. GFF3, GTF, SAM and VCF are 1-based, inclusive: `chr1 1 100` is the same 100 bases. Converting a BED start to a GFF start adds one; converting an end does not. This is the most frequent systematic error in the field, and it is silent, because an interval set shifted by one base produces plausible output.

BED's first three columns are mandatory; columns 4-12 are name, score, strand, thickStart, thickEnd, itemRgb, blockCount, blockSizes, blockStarts. BED12 `blockStarts` are relative to `chromStart`, not absolute, which is a second off-by-N trap. `bedtools` requires sorted input for its streaming (`-sorted`) algorithms and will produce wrong answers rather than an error on unsorted input with a `-g` genome file that disagrees with the sort order.

GFF3 is nine columns, the ninth a `;`-separated attribute list with URL-escaped values. Hierarchy is expressed through `ID` and `Parent` attributes, which form a DAG, not a tree: one exon may have multiple transcript parents. GTF (GFF2.5) instead uses positional `gene_id` and `transcript_id` attributes and a fixed two-level hierarchy, which is why GTF cannot express the polycistronic and trans-spliced structures GFF3 can, and why Ensembl and GENCODE ship both.

bigBed and bigWig are indexed binary forms of BED and of a dense signal track: an R-tree over genomic position plus zoom levels holding pre-summarised statistics at successive resolutions. The zoom levels are what make a genome browser's whole-chromosome view cheap, and are why a bigWig is the right format for coverage tracks and a BEDGraph is not.

## Matrix formats for single-cell and multi-omic data

A count matrix is cells $\times$ features, overwhelmingly sparse (typically 90-95% zeros for scRNA-seq), with per-cell and per-feature metadata and arbitrary derived matrices (normalised counts, embeddings, neighbour graphs).

**HDF5** is a self-describing container of n-dimensional arrays and groups with attributes, chunked and optionally filtered (gzip, szip, Blosc). `h5ad` is the AnnData on-disk layout within HDF5: `X` for the main matrix, `obs` and `var` as dataframe groups, `obsm`/`varm` for per-cell and per-feature arrays, `layers` for alternative matrices, `obsp`/`varp` for pairwise graphs, `uns` for unstructured metadata. Sparse matrices are stored as a group with `data`, `indices`, `indptr` and a `shape` attribute, plus `encoding-type` (`csr_matrix` or `csc_matrix`) and `encoding-version` attributes that make the format self-describing without reference to the writing library's version. 10x Genomics' own HDF5 layout is different and simpler (`matrix/data`, `matrix/indices`, `matrix/indptr`, `matrix/shape`, `matrix/features/*`), and the two are not interchangeable without conversion.

HDF5's limitation is concurrency and object storage. A single HDF5 file is a single object with internal B-trees; parallel writers need MPI-IO, and a range-GET-based read over S3 pays for the pointer chasing that a local file system amortises in page cache.

**Zarr** stores each chunk as a separate object with a JSON metadata document per array, which makes it natively parallel and natively object-store-friendly. Zarr v3 adds *sharding*: a storage transformer that packs many logical chunks into one object with an index footer, which resolves the tension between small chunks (good for random access) and few objects (good for object-store cost and listing performance). AnnData gained Zarr v3 support in the 0.12 release, with the same encoding-type/encoding-version discipline as `h5ad`.

The chunk-size decision dominates performance and is usually made wrongly. A $10^6 \times 3\times10^4$ matrix chunked at $(1000, 1000)$ has $3\times10^4$ chunks; selecting one gene requires reading 1000 chunks; selecting one cell requires reading 30. Cell-major access (training a model minibatch by minibatch) wants row-chunked storage; gene-major access (differential expression per gene) wants column-chunked storage; both wants two copies or a shard layout that makes the wrong direction merely slow rather than catastrophic. `annbatch` and the out-of-core AnnData readers exist precisely to make the minibatch pattern tolerable over object storage.

**TileDB-SOMA** takes a third position: a sparse multidimensional array database with a write-ahead fragment model, so appending cells does not rewrite the matrix. CELLxGENE's hosted census uses it, and the trade is a dependency on a database engine rather than a file format readable with a JSON parser and a decompressor.

## Choosing, and the cost of choosing wrongly

| Format | Model | Random access | Compression | Typical cost of a bad choice |
|---|---|---|---|---|
| FASTQ(.gz) | ordered reads | none (BGZF+`.gzi` only by byte) | gzip ~3-4x | full rescan for any subset query |
| BAM | aligned records, row-major | coordinate range via BAI/CSI | BGZF per block | every field decoded for every query |
| CRAM 3.1 | aligned records, column-major by series | container/slice + index | 3.1-3.5x smaller than BAM on NovaSeq | undecodable without the exact reference |
| VCF/BCF | site $\times$ sample matrix | coordinate range via tabix/CSI | BGZF, dictionary-coded in BCF | $O(NM)$ growth; pVCF becomes unusable |
| gVCF/VDS/MatrixTable | reference blocks + sparse variants | interval, then densify | sparse | joint calling cost moves to query time |
| GFA | sequence graph | none | text | full parse per query; no canonical ordering |
| BED/bigBed | intervals | R-tree in bigBed | text / binary | 0-based vs 1-based errors |
| HDF5 (`h5ad`) | labelled n-d arrays | chunk-level | per-chunk filters | poor parallel and object-store behaviour |
| Zarr v3 (sharded) | labelled n-d arrays, one object per chunk/shard | chunk-level, parallel | per-chunk codecs | wrong chunk axis makes one access pattern unusable |

Two rules follow from the table. Keep the raw signal or raw reads for anything that may be recalled with a better model (Ch. 25); keep aligned data in CRAM with an embedded or guaranteed-archived reference; keep cohort genotypes in a reference-block representation from the start, because converting a pVCF to a VDS requires reading the pVCF.

## htslib and noodles

`htslib` is the reference implementation and the de facto specification: where the written spec and htslib's behaviour differ, htslib wins, because every producer was tested against it. It is C, with a thread pool for BGZF (de)compression, a plugin layer for S3/GCS/htsget access, and a global reference cache. Its costs are the usual C ones: `hts_open` returns a pointer whose error state must be checked, `bam1_t` is a mutable buffer the caller recycles, and the reference-resolution path mutates process-global state.

`noodles` is a pure-Rust implementation of the same formats with no C dependency. Its design choice, visible in both programs above, is to expose borrowed record views (`bam::Record`, `fastq::Record` with reusable buffers) alongside owned ones (`RecordBuf`), and to make the reader generic over `io::Read`/`BufRead` rather than owning a file handle, so a BAM reader composes with any byte source including an in-memory buffer or an HTTP range reader. Format writers refuse to emit structurally invalid files, which catches at compile or write time a class of errors htslib accepts.

Where `noodles` is not yet the default: CRAM write support lags htslib's codec coverage, the htsget and refget clients are thinner, and htslib's threaded BGZF decoder remains the throughput reference. The practical arrangement in 2026 is `noodles` for new pipeline components where a Rust inner loop matters (Ch. 17), `htslib` through `pysam` or `rust-htslib` where codec completeness or exact bug-for-bug compatibility matters.
