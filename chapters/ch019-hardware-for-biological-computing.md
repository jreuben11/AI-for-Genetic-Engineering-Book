# Chapter 19 - Hardware for Biological Computing

- [Why specialized hardware appears here](#why-specialized-hardware-appears-here)
- [GPU](#gpu)
- [Pre-alignment filtering](#pre-alignment-filtering)
- [ASIC accelerators](#asic-accelerators)
- [Processing in and near memory](#processing-in-and-near-memory)
- [In-storage processing](#in-storage-processing)
- [Basecalling on device](#basecalling-on-device)
- [Programmable vector extensions](#programmable-vector-extensions)
- [Hardware for the ML side](#hardware-for-the-ml-side)
- [Co-design, honestly](#co-design-honestly)

## Why specialized hardware appears here

Sequencing output has grown faster than single-thread CPU performance for over a decade, so the gap between data produced and data analysed is widening by construction. The workloads that dominate genome analysis are also badly matched to general-purpose cores: approximate string matching over billions of short queries, index lookups with no locality, graph traversal, and dynamic programming over narrow bands. These are memory-bound — the arithmetic is trivial, the data movement is not — so adding cores or FLOPS buys little, and the architectural response is to move computation closer to the data or to build a datapath shaped like the algorithm.

A caution before the figures. Nearly every academic accelerator in this literature is evaluated by synthesis plus simulation (Synopsys Design Compiler or Yosys/OpenROAD for area and power, Ramulator or MQSim for memory and storage), not by a fabricated chip. The speedups are real as modelled and are not measured silicon. Baselines also differ in scope: end-to-end pipeline numbers that include I/O are not comparable with kernel-level numbers, and comparisons that count only hardware compute units exclude host-side work. Read the baseline before reading the multiplier.

## GPU

The deployed path. GPUs suit the parts of the pipeline with regular parallelism and arithmetic intensity: neural basecalling (Ch. 25), deep variant calling (Ch. 39), and batched alignment.

**NVIDIA Parabricks** reimplements the standard germline and somatic pipelines (BWA-MEM, GATK HaplotypeCaller, DeepVariant, Mutect2) on GPU, producing output designed to match the CPU tools' results. **Dorado** basecalls nanopore signal on GPU and is the reason basecalling is no longer the pipeline's wall; its three model tiers (fast/HAC/SUP) trade accuracy against throughput, and the choice propagates into downstream genotyping accuracy (Ch. 25). GPU alignment libraries — GASAL2, AGAThA, and the GPU paths inside minimap2 derivatives — accelerate the DP kernels.

GPUs are a poor fit for FM-index backward search (Ch. 17): each step is a dependent, irregular memory access, so the warp stalls and occupancy collapses. This is the structural reason index-based read mapping has resisted GPU acceleration while DP-based alignment has not.

**Illumina DRAGEN** is the commercially dominant counterexample to "FPGAs are research": an FPGA-based platform implementing mapping, alignment, variant calling and compression in hardware, deployed clinically at scale, and competitive on accuracy rather than merely on speed. Its pair-HMM engine and the DRAGEN-GATK filter set are Ch. 38; the benchmarking protocol that would settle the accuracy comparison is Ch. 47.

## Pre-alignment filtering

The highest-leverage algorithmic idea in this area, and the one implementable without special hardware. Seed-and-extend mapping generates many candidate locations per read, and the great majority are rejected by the expensive DP alignment. A **filter** is a cheap test that is *conservative* — it never rejects a location that alignment would accept — applied before alignment, so DP runs only on survivors.

The filters, in order of appearance: SHD (shifted Hamming distance, exploiting that an indel shifts the diagonal), GRIM-Filter (which pushes the filter into 3D-stacked memory), MAGNET and Shouji (FPGA, bit-vector based), and SneakySnake, which reformulates the problem as single-net routing in a grid and is the strongest of the software filters.

The common mechanism is that a substitution keeps a comparison on the same diagonal while an indel displaces it, so comparing a read against a candidate region at several diagonal offsets and taking the per-position AND of the resulting match masks bounds the achievable alignment.

```rust
/// Shifted-Hamming-Distance-style pre-alignment filter.
///
/// Conservative: a candidate rejected here cannot align within `max_errors`,
/// so alignment need never be run on it. The reverse is not guaranteed --
/// some accepted candidates still fail alignment -- which is what makes this
/// a filter rather than an aligner.
///
/// Encodes read and reference as bit vectors, compares at each diagonal
/// offset in [-max_errors, max_errors], and ANDs the mismatch masks. A
/// position that mismatches at every offset cannot be explained by any
/// combination of that many indels.
pub fn shd_filter(read: &[u8], reference: &[u8], max_errors: usize) -> bool {
    let n = read.len();
    debug_assert!(reference.len() >= n);
    let words = n.div_ceil(64);

    // Start with all-mismatch; AND in each shift's mismatch mask.
    let mut accum = vec![u64::MAX; words];

    for shift in -(max_errors as isize)..=(max_errors as isize) {
        let mut mask = vec![0u64; words];
        for i in 0..n {
            let j = i as isize + shift;
            let matched = j >= 0
                && (j as usize) < reference.len()
                && read[i] == reference[j as usize];
            if !matched {
                mask[i / 64] |= 1u64 << (i % 64);
            }
        }
        for w in 0..words {
            accum[w] &= mask[w];
        }
    }

    // Clear bits past the read length in the final word.
    if n % 64 != 0 {
        accum[words - 1] &= (1u64 << (n % 64)) - 1;
    }

    // Count maximal runs of surviving mismatch bits; each run of length L
    // needs at least ceil(L / (max_errors + 1)) errors to explain.
    let mut needed = 0usize;
    let mut run = 0usize;
    for i in 0..n {
        if accum[i / 64] >> (i % 64) & 1 == 1 {
            run += 1;
        } else {
            needed += run.div_ceil(max_errors + 1);
            run = 0;
        }
        if needed > max_errors {
            return false;          // reject: cannot align
        }
    }
    needed += run.div_ceil(max_errors + 1);
    needed <= max_errors           // accept: alignment must be run
}
```

Two properties make filters architecturally interesting. They are bit-parallel, so they map onto wide datapaths, DRAM row buffers or content-addressable memory far better than DP does. And because they eliminate most of the work before it reaches the expensive stage, a modest filter gives a larger end-to-end gain than a large speedup on the aligner — which is the standing argument for spending the hardware budget on filtering rather than on DP.

## ASIC accelerators

**GenASM** (Senol Cali et al., MICRO 2020, arXiv:2009.07692) is the reference design. It accelerates approximate string matching generically by hardware-implementing the Bitap algorithm with traceback, and is applied to three stages. The reported results, verbatim from the paper: for long reads it "outperforms state-of-the-art software and hardware accelerators by 116× and 3.9×, respectively, while reducing power consumption by 37× and 2.7×"; for short reads, "111× and 1.9×" over software and hardware accelerators, with power reduced by 31× and 33× against 12-thread minimap2 and BWA-MEM alignment steps respectively; for pre-alignment filtering it gives "3.7× speedup over Shouji, while reducing power consumption by 1.7×, and also significantly improving the filtering accuracy"; and for edit distance, "22–12501× and 9.3–400× speedups over the state-of-the-art software library and FPGA-based accelerator, respectively, while reducing power consumption by 548–582× and 67×". The spread in that last range is the honest signal: an accelerator's advantage depends enormously on the sequence lengths and error rates it is measured at.

**SeGraM** (Senol Cali et al., ISCA 2022, arXiv:2205.05883) extends this to graph references (Ch. 34-36) and is the first accelerator to handle both seeding and sequence-to-graph alignment: MinSeed for minimizer-based seeding and BitAlign for bit-vector graph alignment, 32 accelerators across four HBM2E stacks at 1 GHz, 27.7 mm² and 24.3 W in a 28 nm process. It reports 5.9×/3.9× over GraphAligner and vg for long reads and 106×/742× for short reads, with power reduced 4.1×/4.4× and 3.0×/3.2× respectively, and BitAlign alone at 41×-539× over 48-thread AVX-512 PaSGAL.

**Motivo** (ETH Zürich and NTUA, arXiv:2611.29410) is the current state of that line, and its contribution is algorithmic rather than merely architectural: it replaces graph traversal with motif-based path selection, reducing the work to memory lookups and arithmetic, which is why its hardware units are simple. Motivo-ASIC reports 7.4-11.7× speedup over CPU tools for short reads and 138-274× for long reads, and against SeGraM and HARP achieves 5.3× and 4.0-4.3× higher throughput per Watt and 1.7× and 2.7-3.0× higher throughput per mm², in 36.7 mm² at 10.6-12.0 W. Mapping accuracy is maintained at 96.8%-99.7%, which is the figure that matters — an accelerator that is fast and less accurate has not accelerated anything.

Earlier designs in the lineage: Darwin's GACT for long-read alignment, GenAx's SillaX for short reads, ASMCap using capacitive content-addressable memory (arXiv:2302.07478), RAPIDx on ReRAM (arXiv:2211.05733), GeneTEK on FPGA for exact unit-cost edit distance (arXiv:2509.01020), and Scrooge (arXiv:2208.09985), which is the useful counterpoint — a memory-frugal aligner implemented for CPUs, GPUs *and* ASICs, showing how much of the claimed accelerator advantage is recoverable in software with the right algorithm.

## Processing in and near memory

If the workload is memory-bound, the architectural move is to compute where the data already is. Two paradigms, frequently combined:

- **Processing-near-memory (PNM)**: logic placed in the logic layer of a 3D-stacked memory or beside the DRAM subarrays, with ordinary arithmetic units that simply sit closer to the data.
- **Processing-using-memory (PUM)**: exploiting the memory array itself to compute, typically bitwise operations across DRAM rows or analog accumulation in a resistive crossbar. Cheap for bit-parallel operations, which is why filters and bit-vector alignment are the natural fit (Ch. 17's packed representations exist partly for this reason).

**GenPIP** (arXiv:2209.08600) integrates basecalling and read mapping in memory, so that signal need not round-trip through the host between the two. **Digital PIM read mapping** (arXiv:2411.03832) and **compute-in-SRAM seed filtering** (arXiv:2401.11685, using a commercial architecture rather than a hypothetical one) cover the mapping and filtering stages.

**MARS** (ETH Zürich and King's College London, arXiv:2506.10931) is the fullest current example: it places accelerators inside the SSD's DRAM, near its subarrays, and in the SSD controller, combining both PIM paradigms inside the storage system, to perform raw signal genome analysis — mapping nanopore signal directly without basecalling (Ch. 25). It reports outperforming basecalling-based software and hardware-accelerated pipelines "by 93× and 40×, on average across different datasets, while reducing their energy consumption by 427× and 72×", and improving on the state-of-the-art CPU RSGA pipeline (RawHash2) by 28× with 180× less energy. The area argument is the persuasive part: 16.78 mm² of DRAM overhead at 22 nm against at least 6,400 mm² of NAND in the SSD configuration — the accelerator is free relative to the storage it sits in.

## In-storage processing

The newest and arguably most practical direction, because it attacks a bottleneck nobody models: getting the data out of storage at all.

**GenStore** established the idea — filter reads inside the SSD so that reads which will not map, or which map trivially, never cross the storage interface. **SAGe** (HPCA 2026, arXiv:2504.03732) attacks the *data preparation* bottleneck specifically: genomic data is stored compressed, and an accelerator cannot operate until it has been decompressed and formatted, so the decompression becomes the limit on every accelerator downstream. SAGe co-designs a lossless compression scheme with lightweight decompression logic in the SSD, reporting that it "improves the average end-to-end performance and energy efficiency of two state-of-the-art genome sequence analysis accelerators by 3.0×-32.1× and 13.0×-34.0×, respectively", at an area cost of 0.002 mm² and 0.49 mW at 22 nm — 0.7% of the three cores in an SSD controller.

**GRAINS** (arXiv:2606.26468) extends in-storage processing to large-scale genome graphs, using both the SSD controller and in-flash processing on the die, reporting 2.7×-47.8× speedup and 4.4×-31.6× energy reduction over software baselines (Fulgor, MetaGraph) and 1.5×-17.0× over a hardware-accelerated baseline, with on-controller logic at 0.0025 mm².

The pattern across SAGe, GenStore, GRAINS and MARS is consistent and is the main lesson of this chapter: at genome scale the bottleneck is frequently the data path, not the datapath, and a few thousand gates placed in the right position beat a large accelerator fed through a narrow interface.

## Basecalling on device

Nanopore sequencing's appeal includes portability, which basecalling's compute requirement undermines — the MinION Mk1C carries a 322 mm² embedded GPU to do it. **CiMBA** (IBM, EPFL, AMD, ETH, arXiv:2504.07298) addresses this with analog compute-in-memory: phase-change-memory crossbars eliminate weight movement entirely and perform up to 262K MAC operations per tile, paired with AL-Dorado, a basecalling network family designed for analog execution. The reported result is a roughly 25 mm² accelerator at 1.17 W average power sustaining 4.77 million bases per second — 24× real-time — with "17×/27× power/area efficiency over the best prior basecalling embedded accelerator while maintaining a high accuracy comparable to state-of-the-art software basecallers", and 2×/17×/27× throughput, throughput-per-Watt and throughput-per-mm² over Dorado-Fast on a Jetson Xavier AGX at 91% basecalling accuracy. Note that the 17× is throughput per Watt, not absolute energy; and that 91% accuracy is the fast-tier regime, not SUP-tier.

The analog caveat is the familiar one: conductance drift, write noise and limited precision in the crossbar mean the network must be trained or adapted for analog deployment, and accuracy is not independent of the device physics — the hardware-software co-design here is not optional packaging but the substance of the contribution.

## Programmable vector extensions

Between general-purpose CPUs and fixed-function ASICs sits the option of extending a programmable core. **VEGA** (Zhejiang University and EPFL, arXiv:2611.28741) adds four custom instructions to RISC-V Vector 1.0 on a CVA6 + Ara2 core, targeting the anti-diagonal dataflow of banded edit distance and Smith-Waterman-Gotoh. It reports up to 15.1× and 9.7× over the Ara2-RVV vector baseline for the two algorithms, 10.2× and 6.7× sustained at 10 kbp, and — the figure that makes the case — "only 1.0% area overhead compared to a standard RISC-V core, with performance-per-area efficiency rivaling specialized ASICs", at 1,241.5 throughput/mm² scaled to 22 nm, second only to a hard-wired ASIC among the designs compared and highest in energy efficiency at 14.7 alignments/mJ.

This is the pragmatic middle. A 1% area overhead on a programmable core that remains programmable is a materially different proposition from a fixed-function accelerator that handles one scoring scheme, because scoring schemes, read lengths and error profiles change with every sequencing chemistry.

## Hardware for the ML side

The model-training side of this book runs on the same accelerators as the rest of deep learning, with the long-context constraints of Ch. 16. Two points specific to this domain.

First, inference hardware choices interact with correctness in ways that are not true for text models, because genomic models are often used for scoring rather than generation and small numerical differences change a variant's rank. The Evo 2 FP8 case (Ch. 16) is the documented instance and should be read as a general warning about deploying low-precision genomic checkpoints on hardware other than the one they were validated on.

Second, the economics differ. For a sequencing core facility, the alignment and variant-calling pipeline runs continuously on every sample, so a fixed-function accelerator amortizes; for a research group training models, the workload changes monthly and programmability dominates. This is why DRAGEN and Parabricks exist as products while the ASIC literature remains largely academic.

## Co-design, honestly

The explicit framing of this field is algorithm-architecture co-design (arXiv:2305.00492, arXiv:2111.01916), and its recurring findings are worth stating as principles.

**Reformulate before accelerating.** Motivo's gain comes from replacing graph traversal with lookups; SneakySnake's from recasting filtering as routing; GenASM's from choosing Bitap, a bit-parallel algorithm, over the standard DP formulation. The architecture follows the reformulation.

**Attack the data path.** SAGe, GenStore, GRAINS and MARS all find that decompression, transfer and preparation dominate once the kernel is fast. Accelerating a kernel that is 20% of runtime caps the gain at 1.25×.

**Filter before computing.** The cheapest operation is the one not performed.

**Keep accuracy in the comparison.** An accelerator that changes mapping or calling accuracy has changed the task. Motivo reporting 96.8%-99.7% mapping accuracy alongside its speedups, and CiMBA stating 91%, is the right form; a speedup without an accuracy column is not evaluable.

**Check the baseline's competence.** Scrooge is the standing rebuke: a substantial fraction of reported accelerator advantage over "state-of-the-art software" reflects software that was not well optimized. A hardware comparison against a poorly tuned baseline measures the baseline.

And the structural reason most of this literature has not reached deployment: an accelerator must be integrated into a pipeline, produce output that downstream tools accept, be maintained against changing chemistries and file formats, and be purchasable. DRAGEN and Parabricks cleared that bar; the ASIC designs above mostly have not, which is a statement about the path from a simulated 100× to a usable 2× and not about the quality of the research.
