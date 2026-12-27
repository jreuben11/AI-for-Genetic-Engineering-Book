# Chapter 501 - AI-Resilient Screening

- [The demonstration](#the-demonstration)
- [The disclosure process](#the-disclosure-process)
- [From similarity to function](#from-similarity-to-function)
- [The standing problem](#the-standing-problem)

Identity-based screening (Ch. 500) asks whether an ordered sequence resembles a known sequence of concern. Generative protein design asks for a sequence that performs a given function, and function is not uniquely determined by sequence: natural protein families routinely span below 30% pairwise identity at conserved fold and activity (Ch. 14). A design tool that samples the functional neighbourhood of a protein therefore produces sequences that are, by construction, outside the similarity radius the screener was calibrated on. This is not an exploit; it is what the tools are for.

## The demonstration

Wittmann et al. (*Science* 2025, 390:82–87, DOI 10.1126/science.adu8578) tested the consequence directly. Using three open-source generative protein design tools, the team generated roughly 76,000 variant sequences — 76,089 by the count reported in the collaboration's own description — of 72 natural proteins of concern, mainly well-characterized toxins with a small number of viral proteins, and submitted them to the screening software of four developers.

The result was that existing screening did not reliably flag the redesigned sequences: hundreds of potentially dangerous sequences passed unflagged. The developers then patched their tools, and the patched versions reduced missed cases to a few percent per software version, with roughly 3% of concerning sequences still passing. Twist Bioscience and Integrated DNA Technologies participated in evaluating their production screening systems, and the Common Mechanism was among the tools covered.

Three features of the result matter more than the headline.

**It is a structural failure, not a tuning error.** The variants retained predicted function while falling below identity thresholds. Lowering the thresholds does not fix this: it raises false positives on conserved domains present in benign organisms, and the design tools can be run at any distance from the parent sequence. There is no threshold that admits legitimate orders and excludes function-retaining redesigns, because the two populations overlap in identity space.

**Residual evasion is the honest finding.** A few percent of concerning sequences still pass the patched screeners. The patches converted a systematic blind spot into a quantified residual rate, which is the realistic goal for a screening layer: no single control is expected to be complete, and a 3% pass rate for an attacker who must also acquire, produce and disseminate is a different proposition from a 3% failure rate in a safety-critical system.

**Nothing was synthesized.** The variants were designed and screened computationally; none was ordered or made, and the retained-function claim rests on computational prediction rather than assay. The uplift the study demonstrates is to screening evasion, not to the production of a functional toxin.

## The disclosure process

The study's process is cited as a precedent at least as often as its result. The work began after an October 2022 biosecurity workshop prompted the initial concern, and proceeded as a confidential collaboration among the researchers, four screening-software developers and synthesis providers. Findings were withheld until protective measures had been developed and distributed. Publication followed on 2 October 2025 — roughly three years from first concern to public disclosure.

Data and code are released under tiered access: some materials are available only after third-party review, administered independently by IBBIS, with Microsoft funding the review and hosting through an endowment intended to keep the materials available long-term. Stakeholder views during the process ranged from full open publication to closed briefings for cleared officials, and the tiered arrangement was the compromise.

The template this establishes — coordinated disclosure to defenders, patch development before publication, a neutral third party administering access to hazardous artefacts, and endowment funding so that access outlives the project — is the first worked example of vulnerability disclosure norms transplanted from software security to biological design. The transplant is imperfect in one important respect: a patched screener protects only the providers who deploy it, and deployment across a voluntary, fragmented global market is not analogous to pushing a software update.

## From similarity to function

The argument the study motivates is that screening should detect what a sequence *does* rather than what it resembles. Several detection strategies follow, each with its own failure mode.

**Structure-based detection.** Predict the structure of the ordered sequence and compare against structures of concern with a structural aligner. Fold is conserved far below the sequence-identity twilight zone, so structural comparison catches redesigns that sequence search misses. The costs are compute per order, the dependence on structure prediction quality for designed sequences — which is systematically better than for natural remote homologues, since design tools optimize for predictability — and the fact that fold alone does not determine function. Toxicity in particular often depends on a small active-site constellation within a fold that also hosts harmless proteins.

**Motif and active-site detection.** Search for the catalytic residues, binding motifs or structural constellations that the function requires. More specific than fold, and harder to curate: it requires a mechanistic account of each protein of concern (Ch. 223, Ch. 229), and that account does not exist for most of them.

**Learned function classifiers.** Train a model to predict the function of concern directly from sequence or structure. This is an ordinary classification problem with an extraordinary evaluation problem. The training positives are a few dozen protein families; the adversary draws negatives from a generative model conditioned to be unlike them; and the deployment distribution is defined by whatever design tool is released next. A classifier validated on natural sequences has been validated on the easy case, and the homology-aware splitting and adversarial-negative requirements of Ch. 14 apply with unusual force — a function classifier that has not been evaluated against the output of current generative models has not been evaluated.

**Defence in depth.** Combining sequence, structure, motif and learned detectors, with the flag raised on any one, is the deployed answer and the one the patches implement. It increases false positives, and it is the only configuration for which the residual-evasion rate has been measured.

```python
def layered_screen(sequence, *, seq_search, fold_search, motif_scan, fn_classifier,
                   fn_threshold=0.5):
    """Any-layer-flags screening. Each layer has an independent failure mode;
    the point of the combination is that a design optimized to pass one
    layer is not thereby optimized to pass the others.

    Returns the layers that fired, so a human reviewer sees why. A screener
    that returns only a boolean cannot be curated or audited, and NIST's
    verification mandate (Ch. 500) makes auditability a conformance property.
    """
    fired = {}
    hits = seq_search(sequence)                       # translated identity search
    if hits:
        fired["sequence_identity"] = hits
    folds = fold_search(sequence)                     # predicted structure vs. PoC structures
    if folds:
        fired["structural_similarity"] = folds
    motifs = motif_scan(sequence)                     # catalytic / binding constellations
    if motifs:
        fired["functional_motif"] = motifs
    p = fn_classifier(sequence)                       # learned function-of-concern model
    if p >= fn_threshold:
        fired["learned_function"] = {"score": float(p)}
    return {"flagged": bool(fired), "layers": fired}

def measure_residual_evasion(screener, concerning_variants):
    """The number that matters for a patched screener: the fraction of
    function-retaining variants of proteins of concern that pass. It must be
    measured against variants from current design tools, and remeasured when
    a new tool is released, because the evasion distribution is defined by
    the tools rather than by nature."""
    passed = [v for v in concerning_variants if not screener(v)["flagged"]]
    return {"n": len(concerning_variants), "passed": len(passed),
            "evasion_rate": len(passed) / max(1, len(concerning_variants))}
```

## The standing problem

AI-resilient screening is a moving target by construction. Each generation of design tools redefines the distribution of sequences a screener must catch, and the screener can only be patched against tools that exist. The patch cycle for this instance took three years from concern to deployment and disclosure; the release cadence of open-weight protein design models is months. Closing that gap is the explicit motivation for putting red-teaming of screeners inside a standards body with a continuing mandate (Ch. 500) rather than leaving it to periodic academic studies, and for the model- and tool-layer controls of Ch. 502, which act before a sequence reaches an order form.

Two asymmetries bound what screening can deliver. Open-weight design tools are irrevocable, so the set of tools a screener must defend against only grows. And screening is a per-order control: it sees the sequence, not the intent, and a sufficiently fragmented order pattern looks like ordinary research to any per-order decision rule. These are reasons to treat screening as one layer with a measured residual rate rather than as the control that makes design-tool proliferation safe.
