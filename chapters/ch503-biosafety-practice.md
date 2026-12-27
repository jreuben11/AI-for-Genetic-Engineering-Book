# Chapter 503 - Biosafety Practice

- [Containment levels](#containment-levels)
- [Institutional machinery](#institutional-machinery)
- [The U.S. policy for stopping high-risk life sciences research](#the-us-policy-for-stopping-high-risk-life-sciences-research)
- [Where computational contributors stand](#where-computational-contributors-stand)
- [What containment does not reach](#what-containment-does-not-reach)

Biosafety is the accident-prevention regime; biosecurity is the misuse-prevention regime. They share physical infrastructure and institutional machinery and answer to different threat models, and a computational contributor who designs a construct is inside both regimes whether or not they ever enter a laboratory.

## Containment levels

Biosafety levels (BSL-1 to BSL-4 in the WHO and U.S. schemes, equivalently in national variants) are assigned to work rather than to agents, from the combination of the agent's hazard, the procedure, and the availability of prophylaxis or treatment.

**BSL-1** covers agents not known to cause disease in healthy adults: standard microbiological practice, open bench, no special containment.

**BSL-2** covers agents of moderate hazard transmitted by ingestion or percutaneous exposure. Biological safety cabinets for aerosol-generating procedures, restricted access, autoclave on site. Most human cell culture (Ch. 7) and most clinical specimen work sits here.

**BSL-3** covers agents transmissible by the respiratory route and capable of serious disease. Directional inward airflow, HEPA-filtered exhaust, controlled access through an anteroom, respiratory protection, and all open manipulation inside a cabinet. Work with *M. tuberculosis* and most respiratory viruses sits here.

**BSL-4** covers agents causing life-threatening disease with no available prophylaxis or therapy. Positive-pressure suits or Class III cabinet lines, dedicated air and waste systems, chemical shower exit. A few dozen facilities worldwide.

Two distinctions matter for anyone reading an experimental section. Containment is assigned to the procedure, so growing a virus at scale and running a sequencing reaction on inactivated material from that virus are different levels; and the animal (ABSL) and plant (BSL-P) series are separate scales with their own criteria, so a vertebrate challenge study is not simply the cell-culture level plus animals.

## Institutional machinery

**Institutional Biosafety Committees** review recombinant and synthetic nucleic acid research. In the United States the NIH Guidelines make IBC review a condition of funding for institutions receiving NIH support for such work, and the committee must include members unaffiliated with the institution. The IBC's determination sets the containment level, approves the protocol and reviews changes.

**Select agent regulation** is a separate and stricter track. Possession, use or transfer of listed agents and toxins requires registration with the relevant authority, security risk assessment of each individual with access, inventory control and incident reporting. Registration applies to the physical material, which is the gap a synthetic route creates and the reason synthesis screening (Ch. 500) exists as a parallel control: the sequence is not a select agent until it is synthesized.

**Dual-use research of concern review** addresses the misuse dimension rather than the accident dimension. The DURC category covers research that, based on current understanding, could be directly misapplied to pose a significant threat, and the review asks whether the knowledge, products or technologies produced warrant risk mitigation rather than whether containment is adequate.

## The U.S. policy for stopping high-risk life sciences research

Executive Order 14292 (5 May 2025) suspended federally funded dangerous gain-of-function research and directed replacement of the 2024 dual-use and enhanced-pandemic-potential-pathogen policy. The replacement, the *United States Government Policy for Stopping High-Risk Life Sciences Research*, was released 28 July 2026 (NIH Notice NOT-OD-26-101) with implementation guidance due within 120 days, a single independent third-party review body to be established within 90 days, and an implementation deadline in January 2027. Research flagged as potential DGOF under the interim notices remains paused until implementation completes, at which point the suspension lifts.

The policy defines two covered categories.

**Dangerous gain-of-function (DGOF) research** is research with a biological agent that seeks, achieves or has a substantial risk of achieving at least one of seven listed outcomes, and that could result in significant negative societal consequences. The seven outcomes are: enhancing the agent's harmful consequences, including creating mirror organisms; disrupting beneficial immune responses or the effectiveness of immunization; conferring resistance to useful interventions or aiding evasion of detection; increasing stability, transmissibility or dissemination; altering host range or tropism; increasing host population susceptibility; and generating or reconstituting an eradicated or extinct agent. DGOF research is prohibited from federal funding outright. "Potential DGOF" — research that could produce those outcomes — may be funded only after review by the independent third-party review body, which aims to issue recommendations within 90 days.

**International research of concern (IROC)** is life sciences research that could reasonably threaten public health, public safety, or economic or national security and is conducted in a country with inadequate oversight. Federal funds cannot support research in countries of concern, or research conducted abroad by entities or individuals of concern; other international research requires a risk-based assessment of both the threat and the institution's oversight capacity.

The obligations are distributed. Principal investigators determine and **attest in writing** whether their research is DGOF or potential DGOF, complete an initial risk-benefit analysis with their institutional review entity before submission, and provide a full risk-benefit assessment and mitigation plan for third-party review; if DGOF may occur during the work, it must stop immediately and be reported within 24 hours. Institutions designate an Institutional Contact for DGOF, certify proposals, and constitute an institutional review entity of at least five members with relevant expertise, mandate annual training, and monitor non-federally funded research. Agencies review attestations and identify missed cases. Enforcement runs through funding: revocation and up to five years of ineligibility for federal life sciences funds.

Attestation is the structural change. Previous frameworks placed the determination with reviewers; this one places it with the investigator, under a certification that carries funding consequences. The practical effect is to require every principal investigator in the life sciences to form and record a view about the seven outcomes, which pushes the judgement onto people who may have no training in making it and creates a strong incentive toward conservative self-classification.

## Where computational contributors stand

The policy addresses in-silico work explicitly, and the boundary it draws is the one that matters for this book. Purely computational work — building models and software, and designing novel agents — is **not prohibited**, unless it involves an entity of concern. The policy applies when an in-silico-based proposal **plans to create or modify an agent** meeting the DGOF or potential DGOF definition. The Office of Science and Technology Policy is to convene an interagency group to monitor the intersection of biology and artificial intelligence.

Four consequences follow for a computational researcher.

**The trigger is the plan to make something, not the computation.** A generative model trained to design proteins is outside the category; the same model used within a project that proposes to synthesize and test a design meeting one of the seven outcomes is inside it. The determination therefore depends on the project's downstream intent, and a computational collaborator on a larger programme is inside whatever determination that programme's investigator attests to.

**The attestation is not delegable by convenience.** A dry-lab collaborator who writes the design section of a proposal has contributed to the covered research, and the determination covers the proposal rather than the collaborator's own activity. Reading the seven outcomes against one's own design objective is now part of proposal preparation.

**Mirror organisms are named.** Their inclusion in the first listed outcome is the single clearest instance of a purely design-stage hazard entering a biosafety policy, and it is there because the hazard was identified computationally and prospectively rather than from an incident.

**Institutional review is the practical channel.** For work that touches the boundary, the institutional review entity is where the question gets resolved, and the five-member expertise requirement means the committee can be asked. Computational researchers have historically had no reason to approach an IBC; under an attestation regime the expectation is reversed.

## What containment does not reach

Two gaps are structural rather than remediable by better practice.

Containment governs material, and a sequence is information. A design held in a repository, a model checkpoint that can generate it, and a published method are all outside the containment regime by construction, which is the entire reason the synthesis chokepoint (Ch. 500) and the model-layer controls (Ch. 502) exist. The policy's own treatment of in-silico work confirms the boundary: it declines to regulate computation and regulates the proposal to build.

And the regimes are national. BSL assignment, select agent lists, IBC requirements and DURC review differ across jurisdictions, and funding-conditioned policy reaches only funded work. A design produced in one jurisdiction, synthesized in a second and tested in a third encounters whichever regime each step's jurisdiction imposes, which is the same fragmentation that limits screening and is not addressed by any instrument discussed here.
