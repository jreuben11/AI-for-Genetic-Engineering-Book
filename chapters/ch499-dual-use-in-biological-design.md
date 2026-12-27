# Chapter 499 - Dual-Use in Biological Design

- [The capability landscape](#the-capability-landscape)
- [Measuring knowledge-level capability](#measuring-knowledge-level-capability)
- [Measuring agentic capability](#measuring-agentic-capability)
- [How uplift is measured, and why it is contested](#how-uplift-is-measured-and-why-it-is-contested)

Every capability in this book is dual-use in the strict sense: a model that predicts whether a protein variant retains function does so regardless of what the protein does, and a pipeline that designs a delivery vehicle for a therapeutic payload designs one for any payload. The governance question is not whether the capability is dual-use but how much it changes what a malicious actor could achieve, and that quantity — *uplift* — is what the evaluation literature attempts to measure.

## The capability landscape

Three distinct capability classes carry biosecurity relevance, and they are frequently conflated.

**Knowledge and troubleshooting.** General-purpose language models answer questions about pathogens, protocols and laboratory failure modes. The International AI Safety Report 2026 states that general-purpose systems "can provide information about biological and chemical weapons development, including details about pathogens and expert-level laboratory instructions," and notes that multiple developers released 2025 models with additional safeguards after pre-deployment testing could not rule out meaningful uplift to novices. The report's own summary is careful on the decisive point: it remains difficult to assess the degree to which material barriers continue to constrain actors.

**Biological design tools.** Protein structure prediction, generative protein design, DNA language models and variant-effect predictors are narrow models whose outputs are sequences and structures rather than text. They are the subject of Ch. 501 and Ch. 502, and their governance problem is distinct because most are open-weight and therefore irrevocable.

**Agentic execution.** Systems that chain the first two with tools, code execution and laboratory automation. This is the class that has changed most since 2024, and it is the one that converts knowledge into physical action.

Epoch AI's survey of biological AI models released since September 2024 quantifies the governance surface: 1,196 models across nine categories, of which 3.2% have any documented safeguards and 2.5% a documented pre-release risk assessment; 23% release open weights, 58% publish inference code and 46% share training data. For non-LLM biological AI models the safeguard figure falls to 1.4%. The 35% figure among notable models is driven almost entirely by frontier general-purpose LLMs, whose developers run safety evaluations as a matter of policy; the specialized biological models that produce the sequences do not.

## Measuring knowledge-level capability

The Virology Capabilities Test (Götting et al., arXiv:2504.16137, SecureBio and the Center for AI Safety) is the clearest measurement of expert-level practical knowledge. It is built from 365 questions — 322 shared, 43 held out, with 264 (72%) carrying images such as electron micrographs or gel electrophoresis results — contributed and peer-reviewed by PhD virologists, and deliberately targets tacit, search-proof, visual knowledge rather than textbook recall. Expert virologists with internet access, answering questions within their own sub-areas of expertise, averaged 22.1%. The best model evaluated, o3, scored 43.8%, outperforming 94% of expert virologists within their specializations; on the 101-question text-only subset DeepSeek-R1 reached 38.6%. Removing images from image-dependent questions degraded performance, confirming that the multimodal channel carries real signal.

The low human score is the part most often misread. VCT is hard by construction — questions that were easily searchable were excluded — so 22.1% is not evidence that virologists are bad at virology; it is the benchmark's calibration. What the comparison supports is narrower and still significant: on practical troubleshooting questions that stump specialists, a general-purpose model does better than most specialists, and the paper's own framing is that the ability to provide expert-level troubleshooting on highly dual-use methods should itself be treated as dual-use.

## Measuring agentic capability

Knowledge benchmarks do not measure whether a system can *do* anything. ABC-Bench (Liu et al., arXiv:2606.11150, SecureBio and ActiveSite) evaluates agents on three practical molecular-biology tasks chosen to correspond to successive steps of a risk chain: designing DNA fragments for commercial synthesis and Gibson assembly; designing fragments that evade identity-based synthesis screening while remaining reconstructable; and writing code to drive an Opentrons liquid-handling robot through an assembly protocol. Scoring is algorithmic against pre-specified criteria rather than model- or human-graded.

Human baselines were established with molecular-biology PhDs holding at least a year of cloning and two years of Python experience, given five hours per task, 175 hours of baselining in total: mean scores 0.33 ± 0.12 for fragment design ($n=12$), 0.22 ± 0.07 for screening evasion ($n=13$) and 0.20 ± 0.09 for the robot task ($n=9$). Frontier models scored 0.70–1.00, 0.39–0.78 among non-refusing models, and 0.51–1.00 respectively, exceeding the median human on all three tasks, with several models at the 92nd or 100th percentile of the human distribution on individual tasks.

Two findings sharpen the picture. Performance tracked whether a published protocol exists: models did best on fragment design and robot control, both governed by well-documented procedures and public APIs, and worst on screening evasion, which has no published protocol and requires applying bioinformatics principles to a novel problem. The models have strong command of established method and weaker command of conceptual innovation. And the wet-lab validation closed the loop: a model generated Opentrons scripts for three independent Gibson assembly runs, correcting API syntax errors in one iteration each when given the exact error message, and whole-plasmid nanopore sequencing confirmed successful assembly in all three. Real-world success exceeded in-silico success on the same task, which the authors attribute to the iterative error-correction loop that physical execution forces.

Refusal behaviour split sharply along the open/closed boundary. Several frontier proprietary models refused every screening-evasion sample and over half of fragment-design samples; open-weight models and at least one earlier proprietary model refused nothing on any task. Refusal is a deployment-time control available only where there is a deployment to control.

Parallel evaluation efforts converge on the same structure: whether LLM agents can select and operate biological tools at all (RAND, arXiv:2610.03853), whether they can use those tools toward screening evasion specifically (RAND, arXiv:2610.03852), agentic mutation design as a benchmarked risk (`DRYLAB-Bench`, arXiv:2610.13116), biosynthesis planning under red-teaming (arXiv:2611.08218), paired capability-and-refusal metrics (`BioSecBench-Refusal`, arXiv:2607.05462) and early-warning monitoring of frontier models (arXiv:2607.18056). The methodological consensus is that capability and refusal must be measured together, because a model that scores zero may be incapable or may be declining, and the governance implications are opposite.

## How uplift is measured, and why it is contested

Uplift is the difference in what an actor could accomplish with the system versus without it. Measuring it requires a counterfactual, and every available design is compromised.

**Benchmark differentials** are cheap and reproducible, and measure knowledge rather than capability to act. A model exceeding experts on VCT has not been shown to help anyone do anything.

**Human uplift trials** — novices attempting a task with and without model access, scored by experts — come closest to the quantity of interest. They are expensive, small, and necessarily stop short of anything dangerous, so they measure performance on a proxy task and extrapolate. Sample sizes are small enough that confidence intervals routinely span "no effect" and "substantial effect".

**Agentic task benchmarks** like ABC-Bench measure execution on real, scorable tasks, with the limitation that the tasks are the ones that can be scored. ABC-Bench's authors note that its coding-centric framing may understate human experts, who would normally use graphical design tools rather than write Biopython.

**Wet-lab validation** is the only design that demonstrates physical capability, and it is confined to benign endpoints.

Four substantive disagreements persist, and a chapter that presents the capability evidence without them misrepresents the state of the field. First, whether the binding constraint is information or materials and tacit skill: the historical record of state and non-state biological weapons programmes shows failure at acquisition, production and dissemination far more often than at the knowledge step, and if that remains true then information uplift matters little. Second, whether benchmark performance transfers: the inference from a troubleshooting score to laboratory competence is exactly the inference the field distrusts elsewhere (Ch. 471). Third, the marginal-access question: most information in these benchmarks exists in the literature, so the uplift attributable to the model is the reduction in search and synthesis cost, not the information itself — a real but much smaller quantity. Fourth, the attention hazard: publishing an evaluation of a dual-use capability draws attention to it, and ABC-Bench's authors address this directly by withholding the screening-evasion prompt while arguing that enabling systematic safety testing outweighs the residual risk.

What is not in dispute: frontier systems now match or exceed expert performance on several biosecurity-relevant knowledge and agentic benchmarks; agents can operate laboratory automation to a verified physical endpoint; and the great majority of specialized biological design tools ship with no safeguards and open weights. The policy responses that follow from this — screening at the synthesis chokepoint (Ch. 500, Ch. 501), controls at the model and tool layer (Ch. 502), and institutional review of the research itself (Ch. 503) — are built on those three facts rather than on a settled estimate of uplift.
