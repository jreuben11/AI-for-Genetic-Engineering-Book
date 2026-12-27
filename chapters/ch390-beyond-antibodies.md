# Chapter 390 - Beyond Antibodies

- [Enzyme therapeutics](#enzyme-therapeutics)
- [Cytokine therapeutics and engineered variants](#cytokine-therapeutics-and-engineered-variants)
- [Engineered scaffolds](#engineered-scaffolds)
- [Fusion proteins and half-life extension](#fusion-proteins-and-half-life-extension)
- [Antibody–drug conjugates](#antibodydrug-conjugates)

## Enzyme therapeutics

Enzyme replacement treats a deficiency by supplying the missing catalyst, and the computational problems are distinct from binder design because the molecule's job is turnover, not occupancy.

**Approved classes.** Lysosomal storage disorders (imiglucerase for Gaucher, agalsidase for Fabry, laronidase for MPS I, alglucosidase alfa for Pompe), metabolic disorders (pegvaliase, a PEGylated phenylalanine ammonia-lyase for phenylketonuria; rasburicase, a urate oxidase), and oncology depletion enzymes (asparaginase).

**Problems that computation addresses.**

*Immunogenicity.* The deficient patient has never been tolerized to the protein, so ERT is intrinsically immunogenic — pegvaliase is a non-human enzyme and virtually all patients develop ADAs, with anaphylaxis requiring a REMS programme. Deimmunization by T-cell epitope removal (Ch. 403) is the main lever, and it conflicts with activity whenever epitopes overlap the active site.

*Trafficking.* Lysosomal enzymes require mannose-6-phosphate for CI-MPR-mediated uptake, which is a glycan property set by the production cell line, not a sequence property. Pompe disease illustrates the consequence: the second-generation product avalglucosidase alfa carries engineered bis-M6P-conjugated glycans to improve muscle uptake over the first-generation enzyme.

*Stability and half-life.* PEGylation, Fc fusion, albumin binding, or engineered thermostability. Stability prediction methods (FoldX, Rosetta ddG, and the ThermoMPNN/stability-oracle family of learned predictors) are directly applicable, and the standard caution holds: predicted ΔΔG correlates with measured at r ≈ 0.5–0.7 on held-out mutations, which supports ranking a designed set and not selecting a single variant.

*Activity in the target compartment.* The lysosome is pH 4.5–5.0; the bloodstream is 7.4. An enzyme optimized for in vitro activity at neutral pH may be inactive where it works.

## Cytokine therapeutics and engineered variants

Cytokines are potent, pleiotropic and short-lived, and all three properties need engineering.

**Partial agonists and receptor-biased variants.** IL-2 signals through the high-affinity trimeric receptor (IL-2Rα/β/γ, on Tregs) and the intermediate-affinity dimeric receptor (IL-2Rβ/γ, on effector T and NK cells). Ablating IL-2Rα binding biases toward effector expansion ("not-alpha" IL-2); enhancing it biases toward Treg expansion for autoimmune indications. The design problem is to change one interface of a four-helix bundle without changing the other, and it is a well-posed structural problem with solved receptor complexes.

**De novo mimetics.** Neoleukin-2/15 (Silva et al., *Nature* 2019) is the landmark: a computationally designed protein that binds IL-2Rβγ with no IL-2Rα binding site at all, built on a non-natural topology, hyperstable, and functionally superior to IL-2 in mouse models. It is the clearest demonstration that de novo design can produce a receptor agonist rather than an inhibitor. Its clinical development was discontinued, which is a reminder that design success and clinical success are different events.

**Half-life.** Fc fusion, PEGylation, albumin fusion, or conditional activation — masked cytokines released by tumour-associated proteases, where the design problem is the mask and the linker rather than the cytokine.

## Engineered scaffolds

Non-immunoglobulin binding proteins, each a rigid framework with a variable surface:

| Scaffold | Origin | Size | Variable surface | Clinical status |
|---|---|---|---|---|
| DARPin | ankyrin repeat | 14–21 kDa | concave repeat face | abicipar (not approved), ensovibep (EUA not granted), multiple in trials |
| Affibody | protein A Z domain | 6 kDa | 13 residues on two helices | imaging agents approved as diagnostics |
| Monobody / Adnectin | fibronectin type III | 10 kDa | loops analogous to CDRs | pegdinetanib and others in trials |
| Anticalin | lipocalin | 20 kDa | four loops over a β-barrel | in trials |
| Knottin | cystine-knot miniproteins | 3–4 kDa | loops between disulfides | in trials |
| Affimer | cystatin | 12–14 kDa | two loops | research reagents |

The shared advantages: microbial expression, high thermostability, small size for tissue and tumour penetration, easy multimerization and fusion, and no Fc. The shared disadvantages: short half-life without engineering, immunogenicity risk from a non-human framework (DARPins derive from a human consensus ankyrin, which mitigates it), and a much smaller base of clinical precedent — which matters for regulatory risk and for the availability of training data.

Computationally, scaffolds are an easier design problem than antibodies: the framework is rigid, the variable surface is contiguous, and there is no CDR-H3 analogue with somatic-recombination-driven length variation. De novo binder design methods reach higher hit rates on miniprotein and scaffold formats than on antibodies for exactly this reason, and the antibody problem's difficulty is specific to the antibody fold rather than general to binder design.

## Fusion proteins and half-life extension

$$t_{1/2} \approx \frac{\ln 2 \cdot V_d}{\mathrm{CL}}$$

Small proteins below the ~60 kDa glomerular filtration cutoff are cleared renally within hours. Extension strategies, with their mechanisms:

| Strategy | Mechanism | Typical t₁/₂ |
|---|---|---|
| Fc fusion | FcRn recycling + size | 1–3 weeks |
| Albumin fusion | FcRn recycling via albumin + size | 1–3 weeks |
| Albumin binding (domain or fatty-acid conjugate) | non-covalent hitchhiking | days–2 weeks |
| PEGylation (20–40 kDa) | hydrodynamic radius | days–2 weeks |
| XTEN / PAS / ELP polypeptide | genetically encoded hydrodynamic radius | days–2 weeks |
| Glycan engineering (sialylation) | reduced asialoglycoprotein clearance | modest |

Trade-offs: PEG reduces activity through steric shielding (typically 2–10-fold) and raises concerns about vacuolation and anti-PEG antibodies, which are prevalent in the general population and have caused clinical hypersensitivity; Fc fusion adds effector function unless silenced (Ch. 383); and unstructured polypeptide extensions add substantially to molecular weight and manufacturing burden.

**Linker design** is the under-appreciated part. Flexible (G₄S)ₙ linkers permit independent domain motion and are protease-susceptible at the junctions; rigid linkers ((EAAAK)ₙ, or proline-rich) hold a defined geometry, which matters when the two domains must engage simultaneously. Cleavable linkers (MMP, uPA, cathepsin substrates) make the construct conditionally active. Linker length is a geometric constraint computable from the distance between the two domains' termini in the intended bound state, and getting it wrong produces a construct where each domain binds in isolation and neither does in the fusion.

## Antibody–drug conjugates

An ADC is an antibody, a linker and a cytotoxic payload, and the design problem is dominated by the linker and the payload rather than the antibody.

**Payload classes.** Microtubule inhibitors (MMAE, MMAF, DM1, DM4), DNA-damaging agents (calicheamicin, PBD dimers, duocarmycins) and, increasingly, topoisomerase I inhibitors (deruxtecan/DXd, exatecan derivatives, SN-38). The shift toward topoisomerase payloads reflects a specific mechanistic advantage: moderate potency with high membrane permeability gives strong bystander killing, which allows efficacy in tumours with heterogeneous antigen expression — trastuzumab deruxtecan's activity in HER2-low breast cancer is the clinical demonstration.

**Linker chemistry.**

*Cleavable:* valine–citrulline dipeptide (cathepsin B), hydrazone (acid-labile), disulfide (glutathione-reducible), glucuronide (β-glucuronidase). Release free payload, which diffuses and kills neighbouring cells — the bystander effect. Also release payload in circulation at a rate that sets systemic toxicity.

*Non-cleavable:* thioether (SMCC). Release requires complete lysosomal degradation of the antibody, yielding a charged amino-acid–payload adduct that does not cross membranes. No bystander effect, better plasma stability, narrower applicability.

**Drug-to-antibody ratio.** Higher DAR gives more payload per binding event and faster clearance, greater aggregation and a narrower therapeutic index; conventional lysine or interchain-cysteine conjugation gives a heterogeneous distribution (DAR 0–8, average ~3.5–4) whose species differ in PK. Site-specific conjugation — engineered cysteines (THIOMAB), unnatural amino acids, enzymatic conjugation via transglutaminase or sortase, glycan remodelling — gives homogeneous DAR 2, 4 or 8. Deruxtecan ADCs demonstrate that high homogeneous DAR (8) is tolerable when the payload is moderately potent and the linker is stable.

**Where computation enters.**

- *Conjugation-site selection*: solvent accessibility, distance from the paratope, local structural context, and the effect of the introduced cysteine on stability and aggregation. Directly computable from an Fv/Fc structure.
- *Linker stability*: the plasma half-life of the linker is the quantity that sets off-target exposure, and it is predicted poorly; measurement is the route.
- *Payload physicochemistry*: permeability and efflux-substrate status determine the bystander effect, and these are standard small-molecule ADMET predictions (Track C).
- *Target selection*: the dominant determinant of ADC success is internalization rate and lysosomal trafficking, not affinity. An antibody against a non-internalizing antigen makes a poor ADC regardless of its binding properties, and internalization is measurable but not reliably predictable.
- *PK modelling*: an ADC has at least three species to track — conjugated antibody, total antibody, free payload — and the standard framework is a PBPK model (Ch. 408) extended with a payload-deconjugation term.

The recurring lesson from ADC programme failures is that the therapeutic index is set by payload release in circulation and by target expression in normal tissue, not by the antibody's selectivity. Gemtuzumab ozogamicin's withdrawal and subsequent re-approval at a fractionated dose is the clearest example: the molecule did not change, the dosing schedule did.
