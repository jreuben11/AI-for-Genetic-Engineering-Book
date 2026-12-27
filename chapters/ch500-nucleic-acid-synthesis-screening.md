# Chapter 500 - Nucleic Acid Synthesis Screening

- [What screening does](#what-screening-does)
- [The industry baseline](#the-industry-baseline)
- [The U.S. policy sequence](#the-us-policy-sequence)
- [What the policy covers and what it does not](#what-the-policy-covers-and-what-it-does-not)
- [The computational contribution](#the-computational-contribution)

A designed sequence is inert until someone synthesizes it. Commercial DNA synthesis is therefore the field's one natural chokepoint: a small number of providers convert digital sequences into physical material, and screening at that step applies to every design regardless of which model produced it or whether that model had safeguards. The entire architecture of biosecurity for computational biology rests on this observation, and on how much weight a voluntary commercial practice can bear.

## What screening does

An order arrives as a sequence and a customer identity. Screening has two halves.

**Sequence screening** compares the ordered sequence against curated sequences of concern — the genomes of select agents and controlled pathogens, and the coding sequences of regulated toxins — and flags matches above a similarity threshold. Implementations are alignment-based: translated nucleotide search against a protein database of concern, with the flag raised on identity and coverage criteria that distinguish a genuine hit from an incidental homology to a conserved domain present in harmless organisms.

**Customer screening** verifies who is ordering: institutional affiliation, legitimate research purpose, shipping address, and checks against denied-party lists. A sequence of concern ordered by a credentialed laboratory with an appropriate biosafety registration is a routine transaction; the same order from an unverifiable individual is not.

```python
# Screening logic sketch: translated search against sequences of concern,
# with the decision resting on identity, coverage and taxonomic specificity.
# Real implementations (e.g. the Common Mechanism) add curated exclusion sets
# for domains that are conserved in benign organisms.
from dataclasses import dataclass

@dataclass
class Hit:
    subject: str
    organism: str
    pct_identity: float
    query_coverage: float
    is_regulated: bool
    present_in_benign_taxa: bool

def flag_order(hits, min_identity=0.70, min_coverage=0.50):
    """Return the hits that warrant human review, with the reason.

    Thresholds are policy choices, not biology. Lower identity catches more
    engineered variants and raises the false-positive rate on conserved
    domains, which is the cost borne by legitimate customers; this trade-off
    is why function-based detection (Ch. 501) is argued for.
    """
    flagged = []
    for h in hits:
        if not h.is_regulated:
            continue
        if h.pct_identity < min_identity or h.query_coverage < min_coverage:
            continue
        if h.present_in_benign_taxa:
            flagged.append((h, "conserved-domain match, requires curation"))
        else:
            flagged.append((h, "specific match to regulated sequence"))
    return flagged

def order_requires_review(sequence_len, flagged, customer_verified):
    """Screening thresholds apply above a length floor; short oligos are
    excluded because they are too short to carry a specific match and too
    numerous to review. The floor is itself a policy parameter."""
    if sequence_len < 50:
        return False, "below length floor"
    if flagged and not customer_verified:
        return True, "flagged sequence, unverified customer"
    if flagged:
        return True, "flagged sequence, verified customer: purpose review"
    return False, "no regulated match"
```

The curated database and the thresholds are the whole of the system's discrimination, which is why Ch. 501's demonstration that engineered variants fall below identity thresholds while retaining function is a structural rather than an incidental failure.

## The industry baseline

The International Gene Synthesis Consortium, formed in 2009, is the industry self-governance body. Its members commit to screening both sequences and customers against a harmonized protocol, to record retention, and to reporting. Membership has historically covered a large majority of commercial gene synthesis capacity by volume but by no means all of it, and the consortium has no authority over non-members. In 2025 it spun out the Sequence Biosecurity Risk Consortium to carry the technical screening work. The Common Mechanism, developed as an open-source screening implementation, lowered the cost of entry for providers who were not previously screening at all, which is the main lever available to a voluntary regime: make compliance cheap rather than mandatory.

The persistent gap is measurable. Early results from the Global DNA Synthesis Map indicate that providers and intermediaries which do not screen orders remain easy to locate, and screening is voluntary, inconsistent and fragmented across jurisdictions. Benchtop synthesizers compound this by moving synthesis inside the customer's own laboratory, where no provider sits between design and material.

## The U.S. policy sequence

Three instruments in rapid succession define the current regime.

**The 2024 OSTP Framework for Nucleic Acid Synthesis Screening** set federal expectations: providers were to screen orders and verify customers, benchtop synthesizer manufacturers were covered on the sale side, and agencies funding life sciences research were to direct their grantees toward compliant providers. Its mechanism was procurement conditionality rather than regulation, and its obligations on providers were framed as expectations.

**Executive Order 14292, "Improving the Safety and Security of Biological Research"** (signed 5 May 2025, published 8 May 2025), directed that the 2024 Framework be revised or replaced with an approach encouraging "comprehensive, scalable, and verifiable" procurement screening, within 90 days; that agencies funding life sciences research ensure their synthetic nucleic acid purchases come from providers following the updated framework, with enforcement mechanisms; and that a separate strategy extend screening to non-federally funded research, with any necessary legislative authority proposed to the President within 180 days. The same order suspended federally funded dangerous gain-of-function research and directed replacement of the 2024 dual-use research policy (Ch. 503), and requires both the dual-use policy and the screening framework to be reviewed at least every four years.

**The National Policy for Nucleic Acid Synthesis Screening (NSTM-6)**, issued 5 November 2026 — about fifteen months after the executive order's 90-day deadline — is the operative instrument. Its provisions:

- Recipients and subrecipients of federal life sciences funding may purchase synthetic nucleic acids and benchtop synthesizers only from certified **Adherent Suppliers**.
- Suppliers must screen every order of 50 or more nucleotides through a NIST-verified screener, verify customers, report flagged orders, and retain records for at least eight years.
- Benchtop synthesizers must refuse any synthesis job that a verified screener has not authorized; limited offline operation must satisfy NIST-verified conditions.
- Verified screeners report flagged orders directly to federal authorities.
- Compliance is tied to federal payment decisions under the False Claims Act, with violations carrying loss of funding and up to five years of ineligibility; one researcher's violation can be attributed to their institution.
- Implementation is phased, reaching full force in October 2027.

NIST's role is the technical core: it writes the screening and verification standards, maintains the list and the algorithm for sequences of concern, red-teams screeners and suppliers, and standardizes reporting timelines and procedures — all "subject to the availability of funding". A test-and-evaluation mandate at a standards body is the substantive change from 2024, because it replaces "providers should screen" with a verifiable conformance target that can be audited and that vendors can be measured against.

## What the policy covers and what it does not

NSTM-6 binds federal funding recipients and subrecipients. It does not bind privately funded laboratories, companies or individuals. The text encourages applicability to all synthetic nucleic acid orders, and no implementation detail or enforcement mechanism supports that encouragement. The coverage gap is therefore precisely the population least likely to be screened voluntarily, and closing it requires legislation that the executive order contemplated and that does not exist.

Three further limits follow from the design.

The 50-nucleotide floor excludes short oligonucleotides, which are ordered in enormous volume and which can be assembled. Any screening regime with a length floor is defeated by ordering below it, and lowering the floor multiplies both cost and false positives — which is why the floor is set where it is and why it is a known, accepted gap rather than an oversight.

Benchtop synthesizers shift the control from the order to the device. Requiring a machine to refuse unauthorized jobs makes the device's firmware and its attestation the security boundary, with the offline-use exception as the explicit relief valve.

Jurisdiction. Synthesis is a global market, and a U.S. funding condition does not reach a provider in another jurisdiction selling to a buyer in a third. Calls to make screening of sequence orders and of synthesis equipment mandatory, rather than conditioned on funding, are motivated principally by this: a funding condition is an instrument of procurement policy, and the threat model is not confined to grantees. The counter-arguments are the compliance burden on small providers and academic cores, the false-positive cost to legitimate researchers working on regulated agents, and the observation that a mandatory national regime still does not bind foreign suppliers.

## The computational contribution

Screening is a sequence-similarity problem with an asymmetric cost function, and its open technical problems are the ones this book is about: curation of the database of concern and its taxonomic exclusions; detection that generalizes beyond identity to function (Ch. 501); calibration of thresholds against a measured false-positive rate on legitimate orders; and verification methodology — how a standards body red-teams a screener, which is now a statutory function rather than an academic exercise. A screening algorithm's failure modes are the leakage and generalization failures of any other sequence classifier, evaluated under an adversary rather than under a random split.
