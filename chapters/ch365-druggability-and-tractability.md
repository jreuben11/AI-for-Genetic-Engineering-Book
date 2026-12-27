# Chapter 365 - Druggability and Tractability

- [The ligandability question](#the-ligandability-question)
- [Pocket detection](#pocket-detection)
- [The undrugged proteome](#the-undrugged-proteome)
- [Cryptic pockets](#cryptic-pockets)
- [Ensemble tractability prediction](#ensemble-tractability-prediction)
- [The assessment, written down](#the-assessment-written-down)

Druggability is a property of a binding site: can a drug-like ligand bind it with sufficient affinity and selectivity? Tractability is a property of a target–modality pair in an organizational context: is there a credible path from this target to a molecule, given available chemistry, assays and precedent? The two are routinely conflated, and the conflation produces both false negatives (declaring a target undruggable when the required modality was never considered) and false positives (declaring a pocket druggable when no chemistry reaches it in a cell).

## The ligandability question

The physical question is whether a surface cavity can bury enough hydrophobic surface area, with enough shape enclosure and enough polar contact, to reach sub-micromolar affinity for a molecule under 500 Da. The empirical answer, from the ~700 targets of approved small-molecule drugs, is that successful pockets cluster tightly: volume ~300–1,000 Å³, enclosure high, hydrophobicity moderate to high, with one or two buried polar anchors.

The ligand-efficiency framing makes the constraint explicit. For a ligand with $N$ heavy atoms,

$$\mathrm{LE} = \frac{-\Delta G}{N} \approx \frac{1.37 \cdot \mathrm{pIC}_{50}}{N} \quad (\text{kcal mol}^{-1}\,\text{atom}^{-1})$$

Approved oral drugs sit mostly at LE between 0.3 and 0.5. A 30-heavy-atom molecule at LE 0.3 reaches pIC₅₀ ≈ 6.6. A pocket that cannot support LE ≥ 0.25 for any fragment cannot be driven to potency within a drug-like size budget — which is the quantitative content of "undruggable", and why fragment screening doubles as a druggability assay (Ch. 377).

## Pocket detection

Three algorithmic families, in rough order of deployment:

**Geometric.** fpocket (alpha spheres from a Voronoi tessellation, clustered into pockets, scored by a trained descriptor combination), POCASA, LIGSITE. Fast — milliseconds per structure — and therefore the only option at proteome scale. They find cavities, not necessarily functional or ligandable ones.

**Energetic.** FTMap and its commercial sibling map the surface with 16 small organic probes by rigid docking plus clustering; consensus sites where many probe types cluster are "hot spots", and the FTMap literature establishes that a site capable of supporting a sub-micromolar ligand generally contains a hot spot with ≥16 probe clusters. SILCS and MixMD run mixed-solvent molecular dynamics instead, yielding probe occupancy maps that incorporate protein flexibility and explicit water.

**Learned.** DeepSite, P2Rank (random forest on local geometric/physicochemical descriptors over solvent-accessible surface points; fast and consistently near the top of CASP/CAMEO ligand-binding assessments), PUResNet, and more recently models that score pockets directly from structure-prediction embeddings. P2Rank is the sensible default: it outperforms purely geometric methods on standard benchmarks at comparable cost.

```python
# fpocket via subprocess, then rank by druggability score.
# fpocket writes <stem>_out/<stem>_info.txt with per-pocket descriptors.
import re
import subprocess
from pathlib import Path

def fpocket_pockets(pdb_path: str):
    pdb = Path(pdb_path)
    subprocess.run(["fpocket", "-f", str(pdb)], check=True,
                   stdout=subprocess.DEVNULL)
    info = pdb.with_name(f"{pdb.stem}_out") / f"{pdb.stem}_info.txt"
    pockets, current = [], None
    for line in info.read_text().splitlines():
        if line.startswith("Pocket"):
            current = {"id": int(re.search(r"Pocket (\d+)", line).group(1))}
            pockets.append(current)
        elif current is not None and ":" in line:
            key, _, val = line.partition(":")
            try:
                current[key.strip()] = float(val.strip())
            except ValueError:
                pass
    return pockets

pockets = fpocket_pockets("4obe.pdb")          # BRD4 BD1
for p in sorted(pockets, key=lambda d: -d.get("Druggability Score", 0))[:5]:
    print(f"pocket {p['id']:>2}  drug={p.get('Druggability Score', 0):.2f} "
          f"vol={p.get('Volume', 0):7.1f}  hydroph={p.get('Hydrophobicity score', 0):6.1f} "
          f"spheres={int(p.get('Number of Alpha Spheres', 0))}")
```

fpocket's druggability score is a logistic model fitted on a set of known druggable and non-druggable pockets; it saturates, it is sensitive to the input conformation, and it will score a crystallographic artefact cavity highly. Run it over an ensemble, not a single structure.

## The undrugged proteome

Of ~20,000 human protein-coding genes, approved drugs act on roughly 700–900 human protein targets depending on how the count is taken (DrugBank, ChEMBL and Pharos give different numbers, and whether to count antitargets and transporters shifts the figure). The Illuminating the Druggable Genome programme's Pharos classification partitions the proteome by how much is known, not by how druggable it is:

- **Tclin** — targets of approved drugs with known mechanism of action.
- **Tchem** — bound by small molecules meeting activity thresholds in ChEMBL, but no approved drug.
- **Tbio** — has GO annotation, phenotype or literature evidence, but no qualifying ligand.
- **Tdark** — essentially unstudied: little literature, no antibody, no GO annotation, no ligand.

Tdark contains thousands of proteins and is where novel target space actually is, with the obvious caveat that it is dark partly because the proteins are hard to study — poor expression, no assay, no antibody, no structure, membrane-embedded or intrinsically disordered. A target-prioritization model that ranks a Tdark protein highly has made a prediction that no existing dataset can check.

Protein classes that resist small molecules as a class:

- **Transcription factors.** Flat, extended DNA-binding and activation surfaces; MYC, most nuclear receptors excepted. Degradation and glues are the realistic routes (Ch. 395).
- **Protein–protein interfaces.** Typically 1,500–3,000 Å² of flat, solvent-exposed surface with hot-spot residues distributed across it. Macrocycles and antibodies fit better than small molecules (Ch. 392).
- **Scaffolding and adaptor proteins.** No catalytic site to occupy; function is proximity, so occupancy-based pharmacology has nothing to block.
- **Intrinsically disordered regions.** No persistent pocket; ligands bind transiently to conformational sub-ensembles, and affinity is entropically penalized.

## Cryptic pockets

A cryptic pocket is absent or sub-critical in the apo structure and formed upon ligand binding. They are the main reason that apo-structure druggability assessment under-reports. The canonical cases — the KRAS switch-II pocket, the BCL-2 family P2/P4 grooves, the IL-2/IL-2Rα interface site, TEM-1 β-lactamase — were all declared undruggable from static structures.

Detection requires sampling the conformational ensemble: long MD with enhanced sampling, mixed-solvent MD where co-solvent probes open and stabilize transient cavities, Markov state models to estimate the population of the open state, and more recently generative ensemble models conditioned on apo structure. The methods and their validation are Part XXIV; the consequence for target assessment is that a druggability verdict must state which conformational ensemble it was computed over, and an apo-crystal verdict is a lower bound.

The decision-relevant quantity is not whether an open state exists but its equilibrium population $p_{\text{open}}$, because the effective affinity penalty for conformational selection is $\Delta G_{\text{conf}} = -RT \ln p_{\text{open}}$ — roughly 2.7 kcal/mol at $p_{\text{open}} = 1\%$, which is about 2.5 log units of potency that the binding interaction must pay for before any net affinity appears.

## Ensemble tractability prediction

**DrugnomeAI** (Raies et al., AstraZeneca) is the representative proteome-wide tractability predictor: a semi-supervised ensemble (stochastic positive-unlabelled learning across multiple base learners, following the mantis-ml approach) trained on Tclin/Tchem-style positive sets with unlabelled genes treated as the unlabelled pool rather than as negatives. It produces per-gene druggability probabilities for the whole proteome, plus per-feature contributions, and offers modality-specific variants (small molecule, antibody, "Tclin-like").

Its value is as a prior, and its limits follow from its training labels. The positive set is historically drugged proteins, so the features that drive the prediction — protein class, expression breadth, sequence and structural properties, interaction degree, literature volume — are partly features of what was historically *studied*. A model trained this way will assign high probability to a novel kinase and low probability to a novel disordered protein, which is correct as a base rate and uninformative as a judgement about the specific protein. Use it to triage a 500-gene list, not to veto a target with strong human genetics.

**Modality-specific tractability** is where Open Targets' structured annotation is more useful than any single score, because it records the *reason* for a tractability call per modality:

| Modality | Tractability evidence tiers |
|---|---|
| Small molecule | approved drug; clinical candidate; PDB structure with drug-like ligand; ligand in ChEMBL meeting activity cut-off; predicted druggable pocket; structural precedent in family |
| Antibody | approved antibody; clinical antibody; predicted extracellular/secreted by UniProt + GO; high-confidence signal peptide and transmembrane topology |
| PROTAC/degrader | literature-reported degrader; E3-accessible subcellular localization; ligandable surface anywhere (not necessarily functional) |
| Oligonucleotide | expressed in a tissue reachable by current delivery (liver, CNS intrathecal, eye, muscle with conjugation) |

The antibody column collapses almost entirely to localization: if the target is intracellular, antibodies are out, and no amount of pocket analysis changes that. The degrader column is the loosest, because a degrader needs only a ligandable surface rather than a functional site, which is why degradation expanded accessible target space more than any new pocket-finding method did.

## The assessment, written down

A tractability assessment that supports a decision states, per modality: the required perturbation; whether a site exists and in which conformational state; the evidence class for that site (experimental ligand, apo structure, ensemble prediction, homology); whether an assay exists that reads out the required perturbation in the relevant compartment; and whether a chemical probe meeting the Structural Genomics Consortium criteria (<100 nM potency, >30-fold selectivity over related family members, demonstrated cellular target engagement, and a validated inactive control compound) exists. Absence of a probe for a well-studied family member is usually evidence of difficulty, not of neglect.
