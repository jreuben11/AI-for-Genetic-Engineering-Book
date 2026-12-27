# Chapter 106 - Variant Risk Assessment

- [What a risk call claims](#what-a-risk-call-claims)
- [Antigenic evidence](#antigenic-evidence)
  - [Reading an antigenic map](#reading-an-antigenic-map)
  - [What deep mutational scanning measures](#what-deep-mutational-scanning-measures)
  - [An escape prediction is not a clinical endpoint](#an-escape-prediction-is-not-a-clinical-endpoint)
- [Relative growth from frequency trajectories](#relative-growth-from-frequency-trajectories)
  - [What a rising share identifies](#what-a-rising-share-identifies)
  - [Sampling, delays, and the comparator](#sampling-delays-and-the-comparator)
- [Severity and burden](#severity-and-burden)
- [What real-time calls got right](#what-real-time-calls-got-right)
  - [Omicron: the growth alert was not a severity forecast](#omicron-the-growth-alert-was-not-a-severity-forecast)
  - [JN.1 and XFG: low additional risk is not low circulation](#jn1-and-xfg-low-additional-risk-is-not-low-circulation)
- [Auditing a risk call](#auditing-a-risk-call)

A lineage can replace its competitors without causing more severe disease per infection. It can raise admissions even if disease is less severe per infection. It can also compromise a particular treatment without changing severity in untreated patients. These are different claims about different outcomes. A risk assessment names the comparator, population, place, time horizon, and decision before assigning a label.

## What a risk call claims

The WHO SARS-CoV-2 framework separates growth advantage, immune escape and clinical severity, considers diagnostics and therapeutics separately, and distinguishes the level of risk from confidence in the evidence ([WHO, 2023, *SARS-CoV-2 variant risk evaluation framework*](https://iris.who.int/server/api/core/bitstreams/0d2e35b7-4661-4674-8ec5-deee99cfe6a5/content)). A designation that prioritizes a lineage for monitoring is not a prediction that it will dominate. An assessment of *additional* risk compares the lineage with what is already circulating; it does not measure the total risk of the disease.

| Question | Evidence that addresses it | What that evidence alone cannot show |
|---|---|---|
| Is the lineage taking a greater share of infections? | Comparable, denominator-based surveillance across time and place | That the lineage is increasing in absolute incidence or why it is gaining share |
| Does prior immunity protect less well against it? | Comparative serology and endpoint-specific studies of reinfection or vaccine effectiveness | That a laboratory change translates proportionally to hospitalizations |
| Are outcomes worse once infected? | Linked clinical cohorts with comparable case definitions, follow-up, and risk adjustment | The total future burden on hospitals |
| Has a countermeasure lost performance? | Evidence for the specific test or treatment, interpreted alongside local variant circulation | That all tests, therapies, or vaccines are affected |

Evidence maturity differs by endpoint. A sequence proportion can move before the recent reporting window fills in; a clinical outcome often requires both linkage and follow-up. “No evidence yet of higher severity” is not “evidence of unchanged severity.” A narrow interval around a growth estimate does not resolve a separate uncertainty about severe outcomes.

## Antigenic evidence

### Reading an antigenic map

Antigenic cartography represents how previously collected sera react to a panel of circulating strains. In the classic influenza work, strains and sera share a low-dimensional map; distance from a serum to a strain represents a drop in the measured antibody titer relative to that serum's reference response. In the hemagglutination-inhibition maps used by Fonville et al., one antigenic unit corresponds to a twofold dilution. Smith et al. found that antigenic change in historical H3N2 was more punctuated than genetic change: the genetic distance between two strains was not a reliable ruler for their antigenic separation ([Smith et al., *Science* 2004](https://pubmed.ncbi.nlm.nih.gov/15218094); [Fonville et al., *Science* 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4246172)).

The points summarize an assay table, not physical positions or a transmission history. Axis direction has no biological meaning. A sparse table or a two-dimensional projection can make an apparent separation look more definitive than the underlying data warrant. Before interpreting a distance, check which serum cohorts, reference strains, assays and time points contribute to it. A measurement below the detection limit is a bound, not zero; an unmeasured pairing is not a negative result. If cohorts differ in infection and vaccination histories, a pooled map can hide differences that matter to the assessment. Fonville et al. distinguished the antigenic map from the individual antibody landscapes plotted over it; the second describes a person's measured response, not another coordinate system for the virus ([Fonville et al., *Science* 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4246172)).

### What deep mutational scanning measures

Deep mutational scanning (DMS) is a high-throughput way to measure how protein variation affects a specified laboratory readout ([Fowler and Fields, *Nat. Methods* 2014](https://www.nature.com/articles/nmeth.3027)). For an assessment of an already circulating lineage, a reported scan of a surface protein is laboratory evidence about the readout it measured. It is not a panel of patient outcomes. The experimental background, the measured endpoint, and the uncertainty in the measurement define the claim. A result for one protein background need not hold in another; effects of individual changes do not necessarily add up to the phenotype of a lineage. An unmeasured effect is unknown, not neutral.

For evidence review, distinguish a measurement on the lineage of interest from a result inferred from some of its component changes. Distinguish a binding readout from neutralization and a result for a single therapeutic antibody from one for polyclonal serum. Those distinctions matter even if every assay is internally reproducible. A laboratory result can raise concern before clinical data arrive, but agreement between a model and the assay on which it was trained is not independent confirmation.

### An escape prediction is not a clinical endpoint

A prediction of reduced neutralization, a measured reduction, and a decline in clinical protection are three claims with different denominators. A fold change describes the relative titer, not the remaining absolute titer, and neither quantity is an individual probability of severe disease. Khoury et al. found that neutralization correlated with protection across vaccine and convalescent datasets, with different modeled relationships for detectable infection and severe disease ([Khoury et al., *Nat. Med.* 2021](https://www.nature.com/articles/s41591-021-01377-8)). In England, the Omicron-era test-negative study by Andrews et al. estimated lower vaccine effectiveness against *symptomatic disease* for Omicron than for Delta across the schedules and time points studied. That endpoint was not hospitalization ([Andrews et al., *N. Engl. J. Med.* 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8908811)).

An honest audit of an escape prediction uses the endpoint the model actually predicted. For a prediction about a newly observed lineage, the test data must postdate the information cutoff; repeated measurements from the same study or lineage are not independent evaluations. Report laboratory prediction error separately from any error in predicting vaccine effectiveness. A good fit on one serum cohort provides no estimate of performance in a cohort the model has never seen.

## Relative growth from frequency trajectories

### What a rising share identifies

Suppose the focal lineage and its comparator have incidences `I_A(t)` and `I_B(t)` and approximately constant exponential growth rates `r_A` and `r_B` over a short window. If `p(t) = I_A(t) / (I_A(t) + I_B(t))`, its odds are `I_A(t) / I_B(t)`, so the slope of `log(p(t) / (1 - p(t)))` is `r_A - r_B`. This is a difference in growth rates, in inverse time. It is neither an estimate of the focal lineage's growth rate on its own nor a ratio of reproduction numbers. Translating a growth difference into an `R` comparison requires information about underlying incidence and assumptions about generation intervals (Ch. 104; [Park et al., *J. R. Soc. Interface* 2022](https://pmc.ncbi.nlm.nih.gov/articles/pmid/35702867)).

A hypothetical catchment illustrates the distinction. If the focal lineage rises from 10% of 10,000 infections to 25% of 3,000 infections over seven days, its share more than doubles but its infections fall from 1,000 to 750. The relative odds of the focal lineage triple, equivalent to an average log-odds increase of `log(3) / 7`, about `0.157 day⁻¹`. Both lineages are declining; the focal lineage is declining more slowly. A statement about replacement is not a statement about the direction of the epidemic.

### Sampling, delays, and the comparator

The regression typically observes lineage counts among sampled specimens, not infections. Use collection date and carry the denominators through the analysis (Ch. 102). Compare places and sampling streams rather than pooling them blindly. If sequencing expands in a place where the lineage is already common, a national raw share can rise with no change in any local share. Early importations and concentrated outbreaks can also mimic a sustained local advantage. A pooled “all other lineages” comparator changes composition over time; the resulting slope belongs to that rotating mixture, not to any one competitor. A narrow model interval does not account for a biased sampling frame.

Recent specimens are often underreported. A nowcast estimates the recent period before the records are complete; it is not a weighted estimate from a mature reporting window and not a forecast of a future week. In its 2023 surveillance update, CDC described using weighted proportions for earlier windows and nowcasts for the most recent windows ([Ma et al., *MMWR* 2023, 10.15585/mmwr.mm7224a2](https://www.cdc.gov/mmwr/volumes/72/wr/mm7224a2.htm)). Preserve the version that was available at the decision date. If backfill changes the estimated crossing date, the revised estimate is useful for scoring the early call, not for reconstructing what analysts knew when they made it.

## Severity and burden

A clinical comparison needs a named event and a time origin: admission for respiratory illness within a defined interval after a positive test is not the same as any admission in a person who tests positive. Compare co-circulating lineages where possible to reduce confounding by calendar time. Account for age, geography, vaccination and prior infection, and check how testing and admission practices change across the comparison window. Detected cases are not a random sample of infections, recorded prior infection misses undetected episodes, and the newest cases may not have completed follow-up. Adjustment helps only for the variables that are measured and represented in both groups. An adjusted hazard ratio is not an absolute risk or an estimate of bed occupancy.

For burden planning, combine infection incidence with severity in the people who are being infected. More infections can outweigh lower per-infection risk; conversely, replacement during a declining wave may not increase admissions. Admission lags and length of stay separate the date of a change in incidence from the date of peak occupancy. A single overall risk category should not replace the local estimate needed for a staffing or capacity decision.

## What real-time calls got right

### Omicron: the growth alert was not a severity forecast

On 26 November 2021, WHO designated Omicron a variant of concern, citing evidence of rapid spread in South Africa and preliminary evidence of increased reinfection risk. Its 17 December brief still treated severity as unresolved and warned that rapidly rising case counts could strain hospitals ([WHO, 26 November 2021, classification of Omicron](https://www.who.int/news/item/26-11-2021-classification-of-omicron-(b.1.1.529)-sars-cov-2-variant-of-concern); [WHO, 17 December 2021, *Enhancing Readiness for Omicron*](https://www.who.int/docs/default-source/coronaviruse/20211217-global-technical-brief-and-priority-action-on-omicron_latest-2.pdf)). The direction of the replacement signal held up: in the subsequent U.S. analysis, Omicron rose from about 1% to more than 50% of circulating lineages over two weeks in December ([Lambrou et al., *MMWR* 2022, 10.15585/mmwr.mm7106a4](https://www.cdc.gov/mmwr/volumes/71/wr/mm7106a4.htm)). This confirms rapid replacement, not an exact early prevalence estimate or a universal replacement date.

The early U.S. estimate got the timing wrong. On 28 December, the CDC revised its estimate of Omicron's national share for the week ending 18 December from about 73% to 22.5%, reversing the conclusion that Omicron was already predominant that week ([Robertson, *FactCheck.org*, 28 December 2021 update](https://www.factcheck.org/2021/12/scicheck-early-data-on-omicron/); [Herman, *Axios*, 28 December 2021](https://www.axios.com/2021/12/28/cdc-slashes-estimate-omicron-proportion-covid)). The revision is evidence against the early point estimate, not against the larger replacement trend. Nor are the initial and revised estimates two independent observations: they are successive versions of the same surveillance estimate.

In a linked English cohort of confirmed cases, the adjusted Omicron-to-Delta hazard ratio was 0.41 (95% CI 0.39–0.43) for admission within 14 days and 0.31 (0.26–0.37) for death within 28 days. The associations varied by age ([Nyberg et al., *Lancet* 2022, 10.1016/S0140-6736(22)00462-7](https://pubmed.ncbi.nlm.nih.gov/35305296)). This was evidence of lower observed severity under that cohort's conditions. It did not refute the early warning about hospital demand: the denominator for that warning was the population, not a fixed number of cases.

A different question led to a specific regulatory action. On 24 January 2022, the U.S. FDA limited use of two monoclonal-antibody treatments to situations in which infection or exposure was likely to involve a susceptible variant. Reduced expected activity against Omicron plus its high U.S. prevalence were the relevant facts, not severity in untreated patients. That was a treatment-specific, time-specific decision ([FDA statement reproduced by the Louisiana Department of Health, 24 January 2022](https://ldh.la.gov/assets/oph/Center-CP/HANs/2022/HANS22-07-FDALimitsUse-Certain-Monoclonal-Antibodies-Omicron-Variant.pdf)).

### JN.1 and XFG: low additional risk is not low circulation

In December 2023, WHO's initial JN.1 assessment rated growth advantage high and additional global public-health risk low. The assessment noted that cases could increase while the available evidence did not suggest greater clinical severity than for other circulating variants. Its 25 June 2025 XFG assessment again judged additional global risk low despite increasing proportions and reports that cases and admissions were rising together in several South-East Asian countries. Those concurrent rises were not evidence of higher severity *per infection* ([WHO, 19 December 2023, *Initial Risk Evaluation of JN.1*](https://www.who.int/docs/default-source/coronaviruse/18122023_jn.1_ire_clean.pdf?sfvrsn=6103754a_3); [WHO, 25 June 2025, *Initial Risk Evaluation of XFG*](https://www.who.int/docs/default-source/coronaviruse/25062025_xfg_ire.pdf)). The calls show why both the comparison class and the qualifier *additional* belong in the headline. These assessments were judgments against contemporaneous alternatives, not numerical forecasts with a stated evaluation horizon.

## Auditing a risk call

A handful of memorable decisions cannot establish a track record. Selective review of lineages that later dominated excludes alerts that fizzled and lineages that were missed altogether. An audit must define the set of eligible signals before inspecting outcomes and keep dated copies of initial calls, revisions, and the information available to each. A designation, a quantitative forecast, and a recommendation have different evaluation criteria.

| Item to archive | What to evaluate |
|---|---|
| Claim, comparator, area, issue date, data cutoff, and horizon | Did the named event occur by the specified time in the specified population? |
| Probability or prediction interval, if issued | Across all eligible calls, check calibration, interval coverage and width, and performance against a prespecified baseline. |
| Evidence snapshot and subsequent revisions | Separate backfill, genuinely new evidence, changes in lineage definitions, and changes in the judgment itself. |
| Decision, review date, and evidence that would change it | Evaluate lead time, missed signals and false alarms against the real cost of waiting or acting. |

For a probability of a binary event, the Brier score is the mean squared difference between the issued probabilities and the observed indicators. Compare it with a baseline scored over the same origins and outcomes; a lower score on a selectively reported subset is not evidence of skill. A risk category without a probability and a verifiable endpoint cannot be scored as if it were a probability forecast ([Gneiting and Raftery, *J. Am. Stat. Assoc.* 2007, 10.1198/016214506000001437](https://www.tandfonline.com/doi/abs/10.1198/016214506000001437)). Nor does a warning become a false alarm merely because an intervention followed and the worst outcome did not occur: the observed outcome is under the action taken, not its unobserved counterfactual.
