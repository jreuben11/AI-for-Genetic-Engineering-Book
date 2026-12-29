# Chapter 563 - Animal Welfare, Ethics, and Biodiversity Governance

- [What the governance layer regulates](#what-the-governance-layer-regulates)
- [Assessing welfare](#assessing-welfare)
  - [Severity classification and humane endpoints](#severity-classification-and-humane-endpoints)
- [The 3Rs in computational practice](#the-3rs-in-computational-practice)
- [Welfare consequences specific to genome editing](#welfare-consequences-specific-to-genome-editing)
- [CITES](#cites)
- [Access and benefit sharing under the Nagoya Protocol](#access-and-benefit-sharing-under-the-nagoya-protocol)
- [Digital sequence information](#digital-sequence-information)
- [Biodiversity data governance](#biodiversity-data-governance)
- [Release into natural ecosystems](#release-into-natural-ecosystems)
- [Compliance as part of project design](#compliance-as-part-of-project-design)

Work on animals is governed by two distinct regimes that are often handled by different people in the same project and that intersect badly. Animal welfare regulation controls what may be done to individual animals and requires a justification weighed against harm. Biodiversity governance controls access to genetic resources, the sharing of benefits arising from their use, trade in specimens, and the release of modified organisms. A computational project that never touches an animal is subject to the second regime whenever it uses sequence data derived from a sampled organism, which is almost always.

## What the governance layer regulates

Four questions determine which instruments apply, and they should be answered at project design rather than at publication.

- **Are live vertebrates or cephalopods used, and for what?** This triggers animal welfare law, institutional review, and severity assessment.
- **Where did the biological material come from, and when?** This determines whether the Nagoya Protocol and national access legislation apply, and under which terms.
- **Is the species listed under CITES?** This governs international movement of specimens and derivatives.
- **Will anything be released?** This triggers biosafety regulation, environmental assessment, and in a conservation context the IUCN policy framework discussed below.

## Assessing welfare

Welfare assessment has moved from the absence of suffering to a positive account of what an animal experiences. The Five Domains model structures it as four physical and functional domains — nutrition, physical environment, health, and behavioural interactions — each of which contributes to a fifth, the animal's mental state, which is where welfare is held to reside. The framework's practical value is that it requires the assessor to name the pathway from a husbandry or procedural fact to an affective consequence, rather than scoring conditions directly.

Measurement combines three classes of indicator. Physiological indicators — corticosterone or cortisol, heart rate variability, body weight trajectory, immune parameters — are objective and ambiguous, since stress responses accompany positive arousal as well as distress. Behavioural indicators — activity, social interaction, burrowing and nest building in rodents, stereotypies, grooming, facial expression of pain — are closer to the construct and require trained scoring. Resource-based indicators describe what is provided rather than what is experienced and are the weakest evidence, though the easiest to audit.

Automated behavioural measurement has changed what is feasible here. Home-cage monitoring with pose tracking (Ch. 551) supplies continuous, observer-independent measures of activity, posture and social behaviour, which detect deterioration earlier than scheduled observation and remove the confound that handling for assessment is itself a stressor.

### Severity classification and humane endpoints

Regulatory frameworks classify procedures by the severity of expected harm. The European scheme — non-recovery, mild, moderate and severe — is applied prospectively to authorize a project and retrospectively to the harm actually incurred, and the gap between the two is itself reportable. Severity is cumulative over an animal's lifetime, not per procedure, and this is the provision most often overlooked when a genetically altered line is maintained over generations.

A humane endpoint is a predefined criterion at which an animal is removed from a study before reaching the scientific endpoint, chosen so that the information is obtained with less suffering. Defining it quantitatively in advance, and monitoring against it, is the operational core of refinement.

```python
import numpy as np
from dataclasses import dataclass, field


@dataclass
class WelfareScore:
    """Cumulative severity record for one animal.

    Severity is assessed over the whole lifetime, not per procedure, because
    repeated mild interventions can sum to a moderate or severe experience.
    Recording the score trajectory rather than a single classification is what
    makes the retrospective assessment possible.
    """
    animal_id: str
    baseline_weight_g: float
    scores: list = field(default_factory=list)

    def observe(self, day: int, weight_g: float, body_condition: int,
                posture_score: int, activity_fraction: float,
                clinical_signs: int):
        """Record one assessment.

        body_condition: 1 (emaciated) to 5 (obese), 3 is normal.
        posture_score: 0 normal, 1 hunched intermittently, 2 persistent.
        activity_fraction: active time relative to this animal's own baseline,
            from home-cage monitoring. Using the animal as its own control
            removes strain and individual variation, which otherwise dominate
            any absolute activity threshold.
        clinical_signs: count of predefined signs present.
        """
        pct_loss = 100.0 * (self.baseline_weight_g - weight_g) / self.baseline_weight_g
        self.scores.append({
            "day": day, "pct_weight_loss": pct_loss,
            "body_condition": body_condition, "posture": posture_score,
            "activity_fraction": activity_fraction, "signs": clinical_signs})
        return self.scores[-1]

    def endpoint_triggered(self, max_loss_pct: float = 20.0,
                           min_body_condition: int = 2,
                           min_activity: float = 0.5,
                           consecutive_days: int = 2):
        """Evaluate predefined humane endpoints against the record.

        Thresholds are set in the protocol before the study, not chosen while
        looking at the data. Requiring a criterion to persist across
        consecutive assessments avoids terminating on a single measurement
        error, and is appropriate only where the trajectory is not steep: a 20%
        loss reached in one day is an endpoint on its own.
        """
        if not self.scores:
            return {"triggered": False, "reasons": []}
        last = self.scores[-1]
        reasons = []
        if last["pct_weight_loss"] >= max_loss_pct:
            reasons.append("weight_loss")
        if last["body_condition"] <= min_body_condition:
            reasons.append("body_condition")
        if last["posture"] >= 2:
            reasons.append("persistent_abnormal_posture")
        recent = self.scores[-consecutive_days:]
        if len(recent) == consecutive_days and all(
                s["activity_fraction"] < min_activity for s in recent):
            reasons.append("sustained_inactivity")
        return {"triggered": bool(reasons), "reasons": reasons}

    def cumulative_severity(self):
        """Classify lifetime severity from the trajectory.

        The classification is of what the animal experienced, which is the
        quantity a retrospective assessment reports, and it can exceed the
        prospective classification the project was authorized under. When it
        does, that discrepancy is the finding.
        """
        if not self.scores:
            return "mild"
        peak_loss = max(s["pct_weight_loss"] for s in self.scores)
        persistent = sum(1 for s in self.scores if s["posture"] >= 1
                         or s["signs"] > 0)
        if peak_loss >= 20.0 or any(s["posture"] >= 2 for s in self.scores):
            return "severe"
        if peak_loss >= 10.0 or persistent >= 3:
            return "moderate"
        return "mild"
```

## The 3Rs in computational practice

Russell and Burch's framework — replacement, reduction, refinement (*The Principles of Humane Experimental Technique*, 1959) — is a legal requirement in most jurisdictions with animal research regulation, and computational work bears on all three, in both directions.

**Replacement.** Models that predict a property without an animal replace the animal that would have measured it. Toxicity prediction, physiologically based pharmacokinetic modelling (Ch. 555), organoid and organ-on-chip systems, and in silico trials all count. The honest constraint is that a replacement must be validated against the animal data it displaces, so replacement methods are developed from animal data and their domain of applicability is bounded by it. A model applied outside that domain is not a replacement; it is an untested prediction, and presenting it as a replacement is the main failure mode of this argument.

**Reduction.** Fewer animals per experiment, through power analysis that specifies the effect size worth detecting, through designs that estimate more per animal, and through reuse. Data sharing is a reduction measure with large leverage: systematic phenotyping consortium data (Ch. 561) answers many questions that would otherwise each require a cohort, and failing to check existing data before generating new animals is a reduction failure. Reduction also has a limit in the opposite direction: an underpowered experiment uses animals to produce an uninterpretable result, which is a larger welfare cost than the additional animals a powered design would have used.

**Refinement.** Automated monitoring detects deterioration earlier; non-invasive sampling replaces terminal sampling; telemetry replaces restraint; machine-learned pain scoring from facial images standardizes an assessment that is otherwise observer-dependent and infrequent. Refinement is where computational methods contribute most directly and least controversially.

A fourth consideration, sometimes called responsibility, concerns the animals a programme creates incidentally. Generating a genetically altered line produces animals of unwanted genotype and sex, and the cost of a line is the total animals produced, not the ones used. Breeding-scheme design that minimizes surplus — correct choice of breeding pair genotypes, cryopreservation instead of live maintenance, and editing strategies that reach homozygosity in the founder generation — is a quantitative reduction measure. The multiplex zygote-editing results in Ch. 562 are relevant here: producing animals homozygous at several loci in a single generation removes the intercrossing generations a conventional scheme requires, and with them the animals those generations produce.

## Welfare consequences specific to genome editing

Three welfare questions attach to editing in particular.

**Unintended phenotypes.** An edit's off-target and pleiotropic consequences may themselves be welfare-relevant, and they are discovered by phenotyping the animals. Broad phenotyping of edited lines is therefore both a scientific and a welfare requirement, and severity classification for a new line should be provisional until it has been done.

**Editing that improves welfare.** Polledness in cattle removes a painful dehorning procedure; disease resistance removes the disease; sex determination edits avoid the culling of day-old male layer chicks. These are the clearest cases where editing's welfare benefit is direct and quantifiable, and they are the strongest welfare argument available to the technology (Ch. 560).

**Welfare of animals produced to test an edit.** Somatic cell nuclear transfer has high loss rates and well-documented abnormalities in offspring, and de-extinction programmes use it in species with long gestations and complex social needs. The welfare cost of producing an animal falls on that animal regardless of the programme's purpose, and it is the cost that the prominence of such projects tends to displace.

## CITES

The Convention on International Trade in Endangered Species of Wild Fauna and Flora (1973, in force 1975) regulates cross-border movement of listed species and their parts and derivatives through three appendices. Appendix I covers species threatened with extinction, where commercial international trade is prohibited and non-commercial movement requires both export and import permits. Appendix II covers species that may become threatened without trade control, requiring an export permit issued on a non-detriment finding. Appendix III covers species a party regulates domestically and seeks cooperation on.

Two points matter for genomics work. A "specimen" includes readily recognizable parts and derivatives, so tissue and extracted DNA from a listed species are in scope, and the common assumption that a sequencing project moves only data rather than specimens fails as soon as material is shipped. And a permit's validity depends on the species determination and on provenance, which means that specimens of uncertain identity, including museum material, require the determination to be made before shipment rather than inferred afterwards from the sequence.

## Access and benefit sharing under the Nagoya Protocol

The Nagoya Protocol to the Convention on Biological Diversity (adopted 2010, in force 2014) implements the principle that states have sovereign rights over their genetic resources, and that access requires prior informed consent and mutually agreed terms, with benefits arising from use shared with the providing country and, where applicable, with Indigenous peoples and local communities holding associated traditional knowledge.

Implementation is through national legislation, which varies substantially: some parties require a permit for any collection, some only for commercial use, some distinguish research from development, and some have no implementing measures at all. The compliance obligation falls on the user's jurisdiction, so a researcher in a party state using material from another party state must be able to demonstrate due diligence on provenance.

For a computational project the practical consequence is that provenance metadata is a compliance artifact, not bookkeeping. Sequence records derived from material collected after the Protocol entered into force for the providing country carry obligations that travel with any downstream use, including reuse of published data.

```python
from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class SampleProvenance:
    """Provenance fields a sequence record needs for ABS due diligence.

    These are the fields a compliance check will ask for, and they cannot be
    reconstructed after the fact: a published accession with no country of
    origin cannot be made compliant later, which is why the check belongs at
    submission and not at publication.
    """
    sample_id: str
    species: str
    country_of_origin: Optional[str]
    collection_date: Optional[date]
    in_situ: bool                      # collected from the wild, vs ex situ collection
    permit_id: Optional[str]           # PIC / access permit reference
    mat_reference: Optional[str]       # mutually agreed terms reference
    associated_tk: bool                # associated traditional knowledge used
    cites_appendix: Optional[str]      # 'I', 'II', 'III' or None
    intended_use: str                  # 'non_commercial_research' | 'commercial'


NAGOYA_IN_FORCE = date(2014, 10, 12)


def due_diligence_check(p: SampleProvenance, user_party: bool = True):
    """Flag what a sample's record is missing for ABS and CITES purposes.

    The check is deliberately conservative: it reports an issue where a field is
    absent, because absence of a permit reference and absence of an obligation
    look identical in a record, and only the first can be remedied.
    """
    issues = []
    if p.country_of_origin is None:
        issues.append("country_of_origin_missing")
    if p.collection_date is None:
        issues.append("collection_date_missing: cannot establish whether "
                      "Nagoya applies")
    elif p.collection_date >= NAGOYA_IN_FORCE and p.in_situ:
        if p.permit_id is None:
            issues.append("access_permit_missing_for_post_2014_in_situ_sample")
        if p.mat_reference is None and p.intended_use == "commercial":
            issues.append("mutually_agreed_terms_missing_for_commercial_use")
    if p.associated_tk and p.mat_reference is None:
        issues.append("traditional_knowledge_used_without_agreed_terms")
    if p.cites_appendix in {"I", "II"}:
        issues.append(f"cites_appendix_{p.cites_appendix}_permits_required_"
                      "for_any_international_movement_of_specimens")
    if not user_party:
        issues.append("user_jurisdiction_not_a_party: provider country "
                      "legislation may still apply contractually")
    return {"sample_id": p.sample_id, "compliant_record": not issues,
            "issues": issues}


def audit_dataset(samples):
    """Summarize provenance completeness across a dataset before submission."""
    results = [due_diligence_check(s) for s in samples]
    n_bad = sum(1 for r in results if not r["compliant_record"])
    by_issue = {}
    for r in results:
        for i in r["issues"]:
            by_issue[i.split(":")[0]] = by_issue.get(i.split(":")[0], 0) + 1
    return {"n_samples": len(results), "n_with_issues": n_bad,
            "issue_counts": by_issue, "details": results}
```

## Digital sequence information

The unresolved question through the 2010s was whether sequence data derived from a genetic resource — digital sequence information, in the Convention's terminology — falls within access and benefit-sharing obligations when the physical material does not move. Sequence databases are open, deposition is a condition of publication, and the value generated downstream frequently bears no traceable relation to the originating sample.

The Convention's parties addressed this at COP16 in Cali, Colombia, finalizing the operationalization of a multilateral mechanism on 2 November 2024 through Decision 16/2, and launching the Cali Fund on 25 February 2025 at FAO headquarters in Rome during the resumed session. Under the agreed arrangement, companies that benefit commercially from digital sequence information — pharmaceuticals, biotechnology, agriculture and cosmetics are the sectors named — are requested to contribute either 1% of profits or 0.1% of revenue, with academic institutions, public research bodies and other non-commercial entities exempt. At least half of the fund's resources are to go to the self-identified needs of Indigenous peoples and local communities. Contributions were requested rather than legally mandated, further operational details including allocation formulas were deferred to COP17, and at the time of the summaries cited here no contributions had been reported.

Two implications for practice follow regardless of how contributions develop. Sequence records are now explicitly within the benefit-sharing conversation, so provenance metadata on deposited sequence has a function beyond reproducibility. And the commercial-versus-non-commercial distinction, which has no clean definition in a research environment where academic work is licensed to companies, is now doing load-bearing work in determining obligation.

## Biodiversity data governance

Biodiversity data raise governance questions that genomic data do not.

**Occurrence data can harm the organism.** Precise localities for threatened species are poaching intelligence, and publication of a new species description with coordinates has been followed by collection pressure. Aggregators therefore support generalization of sensitive records, and the decision of what to generalize is species- and threat-specific rather than general.

```python
import math


def generalize_coordinates(lat, lon, sensitivity: str):
    """Reduce locality precision for sensitive occurrence records.

    sensitivity: 'none', 'moderate' (1 km), 'high' (10 km), 'extreme' (100 km
    or withhold). Rounding to a grid rather than adding random jitter is
    deliberate: jitter is reversible in aggregate across repeated publication of
    the same population, while a published grid cell is not. The generalized
    value must also be labelled as generalized, or a downstream analysis will
    treat a 10 km cell centroid as a point observation.
    """
    precision = {"none": None, "moderate": 0.01, "high": 0.1, "extreme": 1.0}
    step = precision[sensitivity]
    if step is None:
        return {"lat": lat, "lon": lon, "generalized_km": 0.0}
    g_lat = math.floor(lat / step) * step + step / 2.0
    g_lon = math.floor(lon / step) * step + step / 2.0
    km = step * 111.0
    return {"lat": round(g_lat, 6), "lon": round(g_lon, 6),
            "generalized_km": km, "coordinate_uncertainty_in_meters": km * 1000.0,
            "informationWithheld": f"coordinates generalized to {km:.0f} km grid"}
```

**Indigenous and local community rights in data.** The FAIR principles — findable, accessible, interoperable, reusable — govern technical openness and say nothing about who has authority over data describing a community's territory or knowledge. The CARE Principles for Indigenous Data Governance — collective benefit, authority to control, responsibility, ethics — were formulated to sit alongside FAIR rather than replace it, and Traditional Knowledge and Biocultural Labels provide a mechanism for attaching provenance and permissions to records in databases that have no field for them. For a project working with material collected on Indigenous lands, these are not an addendum to Nagoya compliance; they address a different question, since national prior informed consent does not constitute community consent.

**Specimen and sequence linkage.** A sequence's scientific value depends on the voucher specimen it came from, and its governance status depends on that specimen's provenance. Maintaining the link — accession to voucher to collecting event to permit — is what makes both the science and the compliance auditable, and it is routinely broken at the point where sequence is deposited.

## Release into natural ecosystems

Whether to release genetically modified organisms into wild ecosystems for conservation purposes is the most contested question in this area, and the positions have now been tested by a vote.

At the IUCN World Conservation Congress in Abu Dhabi, 9 to 15 October 2025, members voted in favour of an IUCN policy on synthetic biology on 14 October. A separate motion concerning genetically engineered wild species in natural ecosystems was debated the following day; after a procedural challenge arguing that it conflicted with IUCN statutes and with CBD Decision 14/19, members narrowly voted to close debate, five amendments were approved, and the amended motion was then narrowly rejected (Earth Negotiations Bulletin summary, 9-15 October 2025). The outcome is therefore an adopted policy framework for synthetic biology in conservation and no moratorium on engineered organisms in natural ecosystems.

The substantive questions the vote does not settle are the ones a project must still answer. Gene drives are designed to spread through a wild population and therefore cannot be confined by containment, which makes the release decision irreversible in a way other releases are not and raises the question of who holds authority to consent on behalf of affected populations and nations. Facilitated adaptation introduces alleles whose effects in the recipient population's environment and genetic background are inferred rather than measured (Ch. 562). And for any release, the comparison that matters is not between the intervention and an unchanged baseline but between the intervention and the trajectory the population is already on, which is frequently toward extinction.

## Compliance as part of project design

Five commitments make the governance layer tractable rather than obstructive, and all five are cheap at design time and expensive afterwards.

**Record provenance at collection.** Country of origin, date, permit identifiers, mutually agreed terms, and whether traditional knowledge was involved, attached to the sample and carried to every derived record. None of these can be reconstructed later.

**Determine CITES status before material moves.** The determination depends on species identity, which for uncertain material must be established first.

**Classify severity prospectively and assess it retrospectively.** Record what animals actually experienced, including animals produced and not used, and report the discrepancy with the authorized classification.

**Check existing data before generating animals.** Systematic phenotyping and essentiality resources already answer many questions, and a cohort generated to re-derive an available result is a reduction failure.

**State the release question explicitly, including when the answer is that nothing will be released.** Containment is a design property, and a project that has not specified it has not decided it.
