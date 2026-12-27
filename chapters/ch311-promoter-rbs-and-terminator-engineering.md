# Chapter 311 - Promoter, RBS, and Terminator Engineering

- [Expression as a product of separable factors, and where that factorization breaks](#expression-as-a-product-of-separable-factors-and-where-that-factorization-breaks)
- [Promoter engineering](#promoter-engineering)
- [RBS engineering](#rbs-engineering)
- [Insulation](#insulation)
- [Terminators](#terminators)
- [Composing the three](#composing-the-three)

## Expression as a product of separable factors, and where that factorization breaks

The working model of bacterial expression treats steady-state protein concentration as a product:

$$[\text{P}] \;=\; \frac{\alpha_{\text{txn}} \cdot \beta_{\text{tl}}}{(\delta_{\text{mRNA}})(\delta_{\text{prot}} + \mu)}$$

with $\alpha_{\text{txn}}$ set by the promoter, $\beta_{\text{tl}}$ by the ribosome binding site, $\delta_{\text{mRNA}}$ by transcript stability, $\delta_{\text{prot}}$ by proteolysis and $\mu$ by growth-rate dilution. Tuning expression means moving $\alpha$ and $\beta$ independently over several orders of magnitude.

The factorization fails in one specific and consequential way: $\beta_{\text{tl}}$ is not a property of the RBS sequence. The translation initiation rate depends on the folding free energy of the whole 5′ end of the transcript, which is determined jointly by the promoter's transcription start site, any 5′ UTR sequence between promoter and RBS, the RBS itself, and the first ~35 nucleotides of the coding sequence. Changing the promoter changes the transcript's 5′ end and therefore changes $\beta_{\text{tl}}$ for an unchanged RBS. Changing the coding sequence's first few codons does the same. This is the sequence-context problem of Ch. 308 in its most quantitatively severe form.

## Promoter engineering

Three routes to a promoter of specified strength.

**Library and selection.** Mutagenize the spacer between the −35 and −10 elements, or the elements themselves, and screen. The classic Anderson collection spans roughly three orders of magnitude from a single scaffold by varying these positions. Advantages: no model needed, and the parts are in the same sequence context family. Disadvantages: discrete levels, and the library is host-specific.

**Scaffold design.** Build a promoter from consensus elements with tunable spacing: a σ70 promoter is `TTGACA`-N(17±1)-`TATAAT`, and deviation from consensus at each position reduces strength monotonically with roughly additive effects in log space. Insertion or deletion in the spacer costs more than a substitution because it rotates the two elements relative to each other on the helix.

**Regulated promoters.** An inducible or repressible promoter is a constitutive scaffold with operator sites placed to occlude polymerase binding (repression) or to recruit an activator. Operator position determines the repression mechanism and the achievable fold change: an operator overlapping the −10 blocks open-complex formation and gives high fold change with low maximal activity; an operator upstream of the −35 gives activation-compatible architectures with lower fold change. Multiple operators give cooperativity and a steeper Hill coefficient, at the cost of higher leak when the repressor is limiting.

Sequence-to-activity predictors trained on massively parallel reporter data (Track B, Part XVII) are increasingly deployed as design tools here rather than as analysis tools, and recent work assesses pretrained DNA language models directly on promoter-activity regression (bioRxiv 10.64898/2026.02.05.704015). The deployment caveat is the one Ch. 14 states for all of genomics: a model trained on a library from one scaffold family predicts within that family and degrades sharply outside it, so a predictor is a design tool for interpolation inside a characterized design space and not for extrapolation to a new architecture.

## RBS engineering

**The biophysical model.** The RBS Calculator family (Salis et al., *Nat. Biotechnol.* 2009; Espah Borujeni et al., *Nucleic Acids Res.* 2014 for the standby-site term) computes translation initiation rate from a thermodynamic decomposition of the 30S ribosomal subunit binding step:

$$\beta_{\text{tl}} \;\propto\; \exp(-\Delta G_{\text{total}} / kT), \qquad
\Delta G_{\text{total}} = \Delta G_{\text{mRNA:rRNA}} + \Delta G_{\text{start}} + \Delta G_{\text{spacing}} - \Delta G_{\text{mRNA}} + \Delta G_{\text{standby}}$$

where $\Delta G_{\text{mRNA:rRNA}}$ is hybridization of the Shine–Dalgarno sequence to the 16S rRNA 3′ end (`ACCUCCUUA` in *E. coli*), $\Delta G_{\text{mRNA}}$ is the folding energy of the unbound mRNA that must be disrupted, $\Delta G_{\text{spacing}}$ penalizes deviation from the optimal SD-to-start distance, and $\Delta G_{\text{standby}}$ accounts for the unstructured region upstream where the 30S initially binds. The model's design mode inverts this: given a target rate and a fixed coding sequence, search RBS sequences whose $\Delta G_{\text{total}}$ hits the target.

The two structural assumptions are that the ribosome sees an equilibrium-folded transcript and that the relevant window is fixed. Both are approximations — initiation competes with co-transcriptional folding, so a kinetically trapped structure can dominate — and they are the main source of the model's residual error.

A direct implementation of the energy terms using ViennaRNA:

```python
import RNA
import math

ANTI_SD = "ACCUCCUUA"          # 3' end of E. coli 16S rRNA, 5'->3'
RT = 0.6163                    # kcal/mol at 37 C

def dg_mrna(utr, cds, footprint=35):
    """Folding free energy of the mRNA segment the ribosome must melt."""
    seq = (utr + cds[:footprint]).replace("T", "U")
    return RNA.fold(seq)[1]

def dg_hybrid(utr, window=20):
    """Best SD:anti-SD duplex energy over the 3' window of the UTR."""
    region = utr[-window:].replace("T", "U")
    best = 0.0
    for i in range(len(region)):
        for j in range(i + 4, min(i + 10, len(region)) + 1):
            duplex = RNA.duplexfold(region[i:j], ANTI_SD)
            best = min(best, duplex.energy)
    return best

def dg_spacing(utr, optimal=5, c1=0.048, c2=0.24):
    """Penalty for SD-to-start-codon distance away from optimum (nt)."""
    region = utr.replace("T", "U")
    best_e, best_end = 0.0, len(region)
    for i in range(len(region)):
        for j in range(i + 4, min(i + 10, len(region)) + 1):
            e = RNA.duplexfold(region[i:j], ANTI_SD).energy
            if e < best_e:
                best_e, best_end = e, j
    d = len(region) - best_end
    if d >= optimal:
        return c1 * (d - optimal) ** 2
    return c2 * (optimal - d)

def initiation_rate(utr, cds, beta=0.45, k0=2500.0):
    """Relative translation initiation rate, arbitrary scale."""
    dg_tot = dg_hybrid(utr) + dg_spacing(utr) - dg_mrna(utr, cds)
    return k0 * math.exp(-beta * dg_tot)

def design_rbs(cds, target_rate, n_iter=4000, seed=0):
    """Hill-climb an RBS toward a target initiation rate."""
    import random
    rng = random.Random(seed)
    utr = "".join(rng.choice("ACGT") for _ in range(30))
    best, best_err = utr, abs(math.log(initiation_rate(utr, cds) / target_rate))
    for _ in range(n_iter):
        cand = list(best)
        for _ in range(rng.randint(1, 3)):
            cand[rng.randrange(len(cand))] = rng.choice("ACGT")
        cand = "".join(cand)
        err = abs(math.log(initiation_rate(cand, cds) / target_rate))
        if err < best_err:
            best, best_err = cand, err
    return best, initiation_rate(best, cds)
```

`design_rbs` reproduces the structure of the real tool's forward-model-plus-search design: the predictor is cheap enough that exhaustive local search over a 30-nucleotide UTR is affordable, and the design problem is therefore limited by predictor accuracy rather than by search.

**The data-driven model.** Where a sufficiently large library can be measured in one sequence context, a learned model outperforms the biophysical one. The uASPIre approach (Höllerer et al., *Nat. Commun.* 2020) records each variant's activity in DNA — a Bxb1 recombinase inverts a discriminator sequence, and sequencing reports the inverted fraction over a time course, summarized as a normalized integral — so the readout is sequencing depth rather than cytometry throughput. On a composite library of 303,503 RBS variants yielding over 2.7 million sequence-function pairs, an ensemble of ten residual CNNs (SAPIENs) trained on 248,451 sequences reached $R^2 = 0.927$ and MAE $= 0.039$ on 27,654 held-out variants, against $R^2 = 0.835$ for random forest, $0.893$ for gradient-boosted trees, $0.738$ for $k$-NN and $0.678$ for ridge regression on the same split. Each network outputs the shape parameters of a beta distribution, so predictions carry calibrated uncertainty, which is what makes them usable for design: a predicted rate with a wide posterior is a sequence to avoid rather than a sequence to build.

The limit is that held-out performance here is within one library, one host and one reporter context. The companion literature on eukaryotic 5′ UTR models makes the generalization problem explicit (Schlusser et al., *Genome Biol.* 2024): models trained on synthetic reporter libraries transfer poorly to endogenous transcripts, differences between datasets exceed differences between architectures, and the replicate reliability of the target measurement itself caps achievable $R^2$. For design, the operational reading is that a high-$R^2$ predictor licenses interpolation within its library's sequence distribution and nothing more.

## Insulation

Two devices that decouple the RBS from upstream context.

**Self-cleaving ribozymes.** A hammerhead ribozyme (RiboJ and its sequence-divergent variants) inserted between promoter and RBS cleaves the transcript co-transcriptionally at a defined site, so every transcript presents the same 5′ end to the ribosome regardless of which promoter produced it. This removes promoter-dependent variance in $\beta_{\text{tl}}$ and is the reason ribozyme insulators appear in essentially every modern bacterial gate architecture, including Cello's libraries. Residual variance remains because cleavage is not instantaneous and uncleaved transcripts retain the original context.

**Bicistronic design.** A BCD places a short upstream cistron whose stop codon overlaps the downstream gene's start (`TAATG`, or `ATGA` arrangements) so that a ribosome terminating on the leader is positioned to re-initiate on the gene. Translating ribosomes traversing the leader melt structures that would otherwise sequester the gene's start codon, so the measured expression becomes much less sensitive to the gene's own 5′ coding sequence. The cost is a short N-terminal extension requirement on the construct architecture and a fixed, non-tunable initiation rate unless a graded BCD set is used.

## Terminators

A rho-independent (intrinsic) terminator is a GC-rich hairpin followed by a U-tract. Termination efficiency is

$$\text{TE} = 1 - \frac{\text{read-through transcription}}{\text{total transcription}}$$

and the quantity that matters for circuit design is the read-through, because read-through from an upstream transcription unit raises the OFF level of the downstream gate and collapses its dynamic range.

Cambray et al. (*Nucleic Acids Res.* 2013) measured 61 candidate terminators in a standardized reporter device in *E. coli*, spanning roughly an 800-fold expression range, of which 17 had TE > 95%. Cited values include ~99.9% for an M13 central terminator combined with *rrnD* T1, ~99.4% for `BBa_B1006` with a U10 tail, ~90% for a minimal *trp* terminator and ~51% for `amyA(L2)`. Bulk and single-cell TE measurements agreed at $r = 0.99$ ($n=61$). Their sequence-based model reached $r = 0.67$ (cross-validated $r = 0.61$) on all 54 modelled terminators, and $r = 0.9$ (cross-validated $0.85$) on a curated 31-terminator subset with four features, with a two-feature model using a U-tail quality score and hairpin stability normalized by stem length reaching $r = 0.85$ ($0.8$ cross-validated). The curated model's predictions were biased for the excluded low-efficiency and extended-architecture terminators. The qualitative determinants they identified: hairpin stability normalized by stem length predicts better than raw stability, a G–C closing pair at the stem base associates with higher TE, and U-tail quality counts both the number of uracils and their proximity to the hairpin.

A minimal predictor using those two features:

```python
import RNA, re

def terminator_features(seq):
    """hp_norm_dg and a U-tail score for an intrinsic terminator candidate."""
    rna = seq.replace("T", "U")
    structure, dg = RNA.fold(rna)
    m = re.search(r"\(+[.()]*\)+", structure)
    if m is None:
        return None
    stem_len = structure[m.start():m.end()].count("(")
    hp_norm_dg = dg / max(stem_len, 1)
    tail = rna[m.end():m.end() + 9]
    utail = sum((9 - i) * (1.0 if b == "U" else 0.0) for i, b in enumerate(tail))
    closing_gc = 1.0 if {rna[m.start()], rna[m.end() - 1]} == {"G", "C"} else 0.0
    return dict(hp_norm_dg=hp_norm_dg, utail=utail, closing_gc=closing_gc,
                stem_len=stem_len)

def predict_te(f, w=(-0.9, 0.035, 0.05), intercept=0.35):
    """Logistic readout of the two-feature model's structure (coefficients
    must be refit against measured TE in the user's own device)."""
    import math
    z = (intercept + w[0] * f["hp_norm_dg"] + w[1] * f["utail"]
         + w[2] * f["closing_gc"])
    return 1.0 / (1.0 + math.exp(-z))
```

The coefficients above are placeholders for a fit the user must perform in their own reporter device; the published models were fitted in a specific architecture and their absolute calibration does not transfer. The feature definitions do.

Design rules that follow:

| Requirement | Rule |
|---|---|
| Strong termination between transcription units | TE > 98%; use a tandem pair of sequence-divergent terminators |
| No recombination between transcription units | pairwise identity between terminators below ~15 bp exact match (Ch. 310) |
| Unidirectional termination | asymmetric U-tract; bidirectional terminators leak in reverse |
| Terminator does not perturb upstream translation | keep hairpin outside the stop-codon-proximal window |

Tandem terminators are the standard solution to the tension between the first two rules: two different weak-to-moderate terminators in series give a combined read-through of the product of the individual read-throughs, so two 90%-efficient terminators give 99%, with no repeated sequence.

## Composing the three

The expression cassette that modern bacterial design flows emit has a fixed grammar:

```text
[promoter] [ribozyme insulator] [RBS] [CDS] [terminator 1] [terminator 2]
```

Each slot absorbs one failure mode: the insulator removes promoter-to-RBS context coupling, the tandem terminators remove read-through without introducing a repeat, and the RBS is designed against a predictor in the fixed context the insulator guarantees. The residual uncertainty is dominated by host and growth-condition context (Ch. 312) and by resource competition (Ch. 313), neither of which any part-level choice removes.
