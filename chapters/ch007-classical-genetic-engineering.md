# Chapter 7 - Classical Genetic Engineering

- [Cutting and joining](#cutting-and-joining)
- [Scarless and multipart assembly](#scarless-and-multipart-assembly)
- [Plasmids and vectors](#plasmids-and-vectors)
- [Model organisms](#model-organisms)
- [Directed evolution](#directed-evolution)
- [What this layer constrains](#what-this-layer-constrains)

Everything in Track F is built on a set of techniques developed between 1972 and roughly 2010. They are still the physical substrate: a designed sequence becomes a molecule through these methods, and their constraints — overhang compatibility, assembly junction count, host toxicity, marker availability — are hard constraints on what a design algorithm may propose.

## Cutting and joining

**Restriction enzymes** are bacterial endonucleases that cleave DNA at specific short palindromic sites. Type II enzymes cut within or adjacent to their recognition site and are the useful class. EcoRI recognizes `GAATTC` and cuts between G and A on both strands, leaving a 4-nt 5′ overhang (`AATT`) — a *sticky end* that anneals to any other EcoRI-cut end. SmaI cuts `CCCGGG` bluntly. Type IIS enzymes (BsaI `GGTCTC(1/5)`, BsmBI/Esp3I `CGTCTC(1/5)`, SapI `GCTCTTC(1/4)`) cut *outside* their recognition site, which means the overhang sequence is user-defined and the recognition site is removed from the product — the property that makes Golden Gate possible. REBASE is the reference database of specificities.

**Ligase** (T4 DNA ligase) seals nicks, joining compatible ends. Classical cloning is: cut vector and insert with the same enzyme pair, mix, ligate, transform into *E. coli*, select. The limitations are that the sites must be absent from the insert, the scar remains in the product, and only one or two fragments can be joined reliably per reaction.

**PCR** amplifies a defined interval exponentially using two primers and a thermostable polymerase, through cycles of denaturation (~95 °C), annealing (~50-65 °C) and extension (~72 °C). It is also the main method for *modifying* sequence, since primers need only match at their 3′ end: 5′ tails add restriction sites, overhangs, tags and mutations. Proofreading polymerases (Q5, Phusion — family B, 3′→5′ exonuclease) are used where fidelity matters; Taq lacks proofreading and has an error rate around 10⁻⁴-10⁻⁵ per base per cycle, which matters when a product is going to be cloned and sequenced.

Primer design is a real optimization problem: melting temperature matched between the pair, no stable self- or hetero-dimers (especially at the 3′ end), no hairpins, GC-clamped 3′ terminus, and unique binding in the template. The nearest-neighbour thermodynamic model (SantaLucia) is the standard Tm calculation, and `primer3` implements the full objective.

```python
from Bio.SeqUtils import MeltingTemp as mt
from Bio.Seq import Seq
import primer3

def tm(seq: str, na_mM=50.0, primer_nM=500.0) -> float:
    """Nearest-neighbour Tm with salt correction (SantaLucia 1998)."""
    return mt.Tm_NN(Seq(seq), Na=na_mM, dnac1=primer_nM / 2, dnac2=primer_nM / 2,
                    nn_table=mt.DNA_NN3, saltcorr=5)

def design_amplicon(template: str, start: int, end: int,
                    tm_target: float = 62.0, tm_tol: float = 2.0):
    """Walk primer length to hit the target Tm at both ends of [start, end)."""
    def pick(seq: str) -> str | None:
        for L in range(18, 36):
            cand = seq[:L]
            if abs(tm(cand) - tm_target) <= tm_tol and cand[-1] in "GC":
                return cand
        return None

    fwd = pick(template[start:start + 40])
    rev_region = str(Seq(template[end - 40:end]).reverse_complement())
    rev = pick(rev_region)
    if fwd is None or rev is None:
        return None
    hairpin = primer3.calc_hairpin(fwd).dg, primer3.calc_hairpin(rev).dg
    hetero = primer3.calc_heterodimer(fwd, rev).dg
    return {"fwd": fwd, "rev": rev, "tm": (tm(fwd), tm(rev)),
            "hairpin_dg": hairpin, "heterodimer_dg": hetero,
            "amplicon_len": end - start}
```

A ΔG above roughly −9 kcal/mol for secondary structure is the usual acceptance threshold; 3′-end complementarity matters far more than internal complementarity because only a 3′-paired dimer is extendable.

## Scarless and multipart assembly

**Gibson assembly** joins fragments sharing 20-40 bp of terminal homology in a single isothermal reaction at 50 °C, using three enzymes: a 5′ exonuclease chews back to expose complementary single strands, which anneal; a polymerase fills gaps; a ligase seals nicks. It is sequence-independent and scarless, handles several fragments at once, and has no site-avoidance requirement — which is why it displaced restriction cloning for one-off constructs. The homology arms are added by PCR primer tails, so the design work is primer design plus junction-uniqueness checking. Related homology-based methods: In-Fusion, SLIC, CPEC, and yeast assembly by homologous recombination (transformation-associated recombination), which handles the largest constructs and was used to assemble synthetic chromosomes.

**Golden Gate** uses a Type IIS enzyme to cut outside its recognition site, generating user-defined 4-nt overhangs. Because cutting removes the recognition site, the ligated product cannot be re-cut, so digestion and ligation run simultaneously in one pot with thermocycling, and the reaction drives to completion. Assembly order is determined entirely by overhang complementarity, so a set of fragments with mutually distinguishable overhangs assembles in a defined order in one reaction — routinely 10-20 fragments, and demonstrably more with optimized overhang sets.

Overhang choice is the design problem. Overhangs must be mutually non-complementary, must not be palindromic, and must not mis-ligate. Fidelity is not uniform: Potapov et al. (*ACS Synth. Biol.* 2018) measured all 240 overhang pair ligation frequencies for T4 ligase, and the resulting data (and NEB's Ligase Fidelity Viewer / GetSet tools built on it) is what overhang selection should be optimized against, not against Hamming distance alone.

```python
from itertools import combinations

COMPLEMENT = str.maketrans("ACGT", "TGCA")

def rc(s: str) -> str:
    return s.translate(COMPLEMENT)[::-1]

TYPE_IIS = {"BsaI": "GGTCTC", "BsmBI": "CGTCTC", "SapI": "GCTCTTC",
            "BbsI": "GAAGAC", "AarI": "CACCTGC"}

def internal_sites(seq: str, enzyme: str) -> list[int]:
    """Positions of the recognition site on either strand; these must be
    domesticated out before the part can be used in Golden Gate."""
    site = TYPE_IIS[enzyme]
    hits = []
    for pattern in (site, rc(site)):
        i = seq.find(pattern)
        while i != -1:
            hits.append(i)
            i = seq.find(pattern, i + 1)
    return sorted(hits)

def overhang_set_is_valid(overhangs: list[str]) -> tuple[bool, str]:
    for o in overhangs:
        if len(o) != 4:
            return False, f"{o}: not 4 nt"
        if o == rc(o):
            return False, f"{o}: palindromic, self-ligates"
    for a, b in combinations(overhangs, 2):
        if a == b:
            return False, f"{a}: duplicated"
        if a == rc(b):
            return False, f"{a}/{b}: complementary, will cross-ligate"
        mismatches = sum(x != y for x, y in zip(a, rc(b)))
        if mismatches <= 1:
            return False, f"{a}/{b}: one mismatch from ligating"
    return True, "ok"
```

**Domestication** — removing internal recognition sites by synonymous substitution — is a required preprocessing step for any part entering a Type IIS standard, and is the main reason part libraries are curated rather than assembled ad hoc. MoClo and Golden Braid define hierarchical, standardized overhang grammars so that parts compose across levels; the Standard European Vector Architecture (SEVA) and the Registry of Standard Biological Parts serve the same role for vector backbones and parts respectively.

## Plasmids and vectors

A plasmid is a self-replicating extrachromosomal DNA circle. Its functional anatomy:

- **Origin of replication**, which sets copy number and host range. pUC-derived origins give several hundred copies per cell, pBR322/p15A tens, pSC101 a handful. Copy number trades yield against metabolic burden and against the fidelity of a circuit's stoichiometry.
- **Selection marker**: ampicillin (bla, β-lactamase — note it degrades the antibiotic in the medium, so satellite colonies appear), kanamycin, chloramphenicol, tetracycline, spectinomycin. Auxotrophic markers (LEU2, URA3, HIS3) in yeast; URA3 is counter-selectable with 5-FOA, which makes it reusable. In mammalian cells: neo/G418, puromycin, hygromycin, blasticidin. Marker choice constrains co-transformation and is a limiting resource in multi-construct work.
- **Promoter and expression cassette.** In *E. coli*: T7 (requires a T7 polymerase host such as BL21(DE3), very strong, IPTG-inducible), *tac*/*trc*, araBAD (arabinose, tunable and titratable in a transporter-deleted host), rhaBAD, tetracycline-responsive systems. In mammalian cells: CMV, EF1α, CAG, with tissue-specific promoters where expression must be restricted.
- **Incompatibility group**, which determines whether two plasmids can be maintained together.

Other vector classes: bacteriophage λ and cosmids (historically, for libraries), BACs and PACs (100-300 kb, F-plasmid-based, single copy, stable — the substrate of the Human Genome Project's clone-by-clone phase and still used for large transgenes), YACs (megabase, unstable), and for mammalian delivery lentivirus (integrating, ~8 kb payload), AAV (non-integrating, ~4.7 kb — the binding constraint on gene-therapy design), and adenovirus. Transposon systems (Sleeping Beauty, piggyBac) integrate without a virus, and piggyBac excises seamlessly, which makes it the usual choice when the cargo must later be removed.

Host strains are engineered for the job: recA⁻ and endA⁻ for plasmid stability and clean preps (DH5α, Stbl3 for repeat-containing constructs), protease-deficient and codon-supplemented strains for expression (BL21(DE3), Rosetta), *dam*/*dcm*⁻ when methylation blocks a restriction site.

## Model organisms

Choice of host is a choice of what is measurable and how fast.

| Organism | Doubling / generation | Why it is used |
|---|---|---|
| *E. coli* | 20 min | genetics, cloning, protein expression, metabolic engineering |
| *S. cerevisiae* | 90 min | eukaryotic secretion and PTMs, homologous recombination, synthetic chromosomes (Sc2.0) |
| *B. subtilis*, *P. putida*, *Vibrio natriegens* | 10-60 min | secretion, solvent tolerance, very fast growth |
| *C. elegans* | 3 days | invariant lineage, transparent, full connectome |
| *D. melanogaster* | 10 days | developmental genetics, the genetic toolkit's origin |
| *D. rerio* | 3 months | vertebrate development, optical access to embryos |
| *M. musculus* | 10 weeks | mammalian physiology, immunology, disease models |
| Human cell lines / iPSC / organoids | 1-7 days | human-specific biology, scalable perturbation screens |

Immortalized lines (HEK293, HeLa, K562, U2OS, A549) are the substrate of most high-throughput perturbation data, and their karyotypic abnormality and drift is a structural limitation on how far results transfer to primary cells — a generalization gap that has to be handled explicitly in evaluation design (Ch. 14).

## Directed evolution

When the sequence-to-function map is not known well enough to design, evolve. The cycle is: generate diversity, apply selection or screen, recover winners, repeat.

**Diversification.** Error-prone PCR (Mn²⁺, nucleotide analogues, or a low-fidelity polymerase) gives random point mutations at a tunable rate, with a transition-biased spectrum that limits accessible substitutions. DNA shuffling and StEP recombine homologous parents, which samples combinations of substitutions already vetted by evolution. Site-saturation mutagenesis (NNK codons — 32 codons covering all 20 amino acids with one stop) targets chosen positions. Synthetic library construction allows arbitrary designed distributions and is now cheap enough to be the default for focused libraries.

**Selection versus screening.** Selection couples function to survival and scales to 10⁹-10¹² variants: antibiotic resistance, auxotrophy complementation, phage display, mRNA and ribosome display (which decouple library size from transformation efficiency), yeast display with FACS. Screening measures each variant and scales to 10⁴-10⁶: plate assays, FACS on a fluorescent reporter, droplet microfluidics, and increasingly a sequencing readout where the assay is made to produce a count.

**Continuous evolution.** PACE (phage-assisted continuous evolution) couples the function of interest to M13 phage propagation in a chemostat, so rounds occur every ~10 minutes with no manual intervention, compressing dozens of rounds into days. OrthoRep and MutaT7 localize hypermutation to a target locus in vivo, allowing continuous diversification without mutating the host genome.

**Deep mutational scanning** is the measurement side of the same machinery: build all single mutants (and sometimes doubles), apply a selection, and sequence before and after; the log enrichment ratio per variant is a fitness estimate. ProteinGym and MaveDB aggregate these datasets, and they are the principal benchmark for zero-shot variant-effect prediction by protein language models (Track B) — which makes their assay heterogeneity, dynamic-range differences and selection-specific biases a first-order problem for anyone using them as labels (Ch. 15).

```python
import numpy as np
import pandas as pd

def dms_enrichment(counts_pre: pd.Series, counts_post: pd.Series,
                   pseudocount: float = 0.5, wt_key: str = "WT") -> pd.DataFrame:
    """Log2 enrichment relative to wild type, with a Poisson-propagated SE.
    Index: variant identifier. Counts: raw read counts per variant."""
    pre = counts_pre.add(pseudocount)
    post = counts_post.reindex(pre.index).fillna(0).add(pseudocount)
    f_pre, f_post = pre / pre.sum(), post / post.sum()
    score = np.log2(f_post / f_pre)
    se = np.sqrt(1 / pre + 1 / post) / np.log(2)
    return pd.DataFrame({
        "score": score - score[wt_key],
        "se": np.sqrt(se**2 + se[wt_key]**2),
        "count_pre": counts_pre.reindex(pre.index).fillna(0),
    }).sort_values("score", ascending=False)
```

The pseudocount and the normalization choice both matter: variants with low pre-selection counts have enrichment estimates dominated by sampling noise, and filtering on `count_pre` is necessary before the scores are used as labels. Replicate correlation is the only reliable indicator of a DMS dataset's usable dynamic range, and it varies by more than an order of magnitude across published sets.

## What this layer constrains

Three constraints from this chapter propagate into every design algorithm in Track F. Synthesis has a length limit and a sequence-composition limit — oligos to ~200 nt, gene synthesis to a few kilobases per fragment, with high GC, long homopolymers, repeats and strong secondary structure raising cost or failing outright, so a designed sequence must be synthesizable before it is good. Assembly is junction-limited, so a design that requires many unique compatible overhangs or many homology arms is more expensive and lower-yield than its sequence length suggests. And the build-test step is the slowest and most expensive part of the Design-Build-Test-Learn loop (Ch. 9), which is why the value of a predictive model is measured in experiments avoided, not in held-out correlation.
