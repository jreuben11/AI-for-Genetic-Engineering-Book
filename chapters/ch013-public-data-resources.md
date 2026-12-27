# Chapter 13 - Public Data Resources

- [Sequence archives](#sequence-archives)
- [Protein sequence and structure](#protein-sequence-and-structure)
- [Functional genomics](#functional-genomics)
- [Human variation and phenotype](#human-variation-and-phenotype)
- [Single cell and spatial](#single-cell-and-spatial)
- [Proteomics, metabolomics, communities](#proteomics-metabolomics-communities)
- [Chemistry and bioactivity](#chemistry-and-bioactivity)
- [Licensing, access and provenance](#licensing-access-and-provenance)

Record sizes below are release-pinned and grow; treat them as scale indicators and read the version in use from the release notes, not from this table. Every figure in a paper should name the release it came from, because allele frequencies, annotations and structure counts all change between releases in ways that change conclusions.

## Sequence archives

**INSDC** — the International Nucleotide Sequence Database Collaboration — is GenBank (NCBI), ENA (EMBL-EBI) and DDBJ (Japan), mirroring each other daily. An accession deposited at one is retrievable from all three. The distinction that matters:

- **GenBank / ENA / DDBJ** hold annotated assembled sequence: genes, genomes, plasmids, constructs. Accessions like `NM_000546` (RefSeq curated transcript), `CP000819` (complete genome), `U00096` (*E. coli* K-12 MG1655).
- **RefSeq** is NCBI's curated, non-redundant subset, with prefixes encoding the molecule type and curation status (`NM_`/`NR_` curated transcripts, `XM_`/`XR_` predicted, `NP_` proteins, `NC_` genomic). Use RefSeq or Ensembl/GENCODE for annotation, not raw GenBank, which contains redundant and contradictory submissions.
- **SRA / ENA read archive** holds raw reads — hundreds of petabases and the largest public biological dataset by volume. Accession hierarchy: BioProject (`PRJNA…`) → BioSample (`SAMN…`) → Experiment (`SRX…`) → Run (`SRR…`). The run accession is what you download. `dbGaP`-controlled subsets require application.
- **Assembly** database holds genome assemblies with accessions like `GCA_000001405` (GenBank) / `GCF_000001405` (RefSeq) plus a version suffix. The `GCA`/`GCF` distinction and the version are both load-bearing.

Retrieval at scale should not use the web interfaces. `sra-tools` (`prefetch` + `fasterq-dump`) is the canonical path; cloud mirrors on S3 and GCS allow direct streaming without a local copy, which is usually the right choice for genome-scale work (Ch. 16).

```bash
# Metadata first: resolve a BioProject to its runs with their attributes.
esearch -db sra -query "PRJNA1092001" | efetch -format runinfo > runs.csv

# Reads. --split-files for paired-end; check the layout in runinfo first.
prefetch SRR12345678 && fasterq-dump --split-files --skip-technical SRR12345678

# ENA is often faster and needs no toolkit: direct FASTQ over HTTPS/FTP.
curl -s "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA1092001&result=read_run&fields=run_accession,fastq_ftp,library_layout,read_count&format=tsv"
```

**OpenGenome2** is the pretraining corpus assembled for Evo 2 (Brixi et al., 2025, bioRxiv 2025.02.18.638918): roughly 9.3 trillion nucleotides spanning bacteria, archaea, eukaryotes and phage. Its existence is the point — genomic model pretraining now depends on curated, deduplicated, license-clear corpora rather than on ad-hoc downloads, and corpus construction (deduplication, contamination removal, taxonomic balancing) is a research contribution in its own right. Corpus-level evaluation resources have followed for specific domains (for bacteria, a unified corpus and multi-scale benchmark, arXiv:2612.13125).

## Protein sequence and structure

**UniProt** is the reference protein resource. **Swiss-Prot** is manually reviewed and curated (on the order of 570,000 entries — small, high quality, the right source for labels); **TrEMBL** is automatic translation of coding sequences (hundreds of millions of entries, the right source for pretraining corpora). **UniRef** provides clustered views at 100%, 90% and 50% identity, and **UniParc** is the non-redundant archive of every sequence ever seen. The UniRef levels exist precisely so that you can build a homology-reduced training set, and UniRef50 is the standard pretraining corpus for protein language models.

```python
import requests, io
import pandas as pd

def uniprot_query(query: str, fields: str, size: int = 500) -> pd.DataFrame:
    """Paginated UniProtKB REST search. Follows the RFC 5988 'next' link."""
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {"query": query, "fields": fields, "format": "tsv", "size": size}
    frames, session = [], requests.Session()
    resp = session.get(url, params=params, timeout=60)
    while True:
        resp.raise_for_status()
        frames.append(pd.read_csv(io.StringIO(resp.text), sep="\t"))
        nxt = resp.links.get("next", {}).get("url")
        if not nxt:
            break
        resp = session.get(nxt, timeout=60)
    return pd.concat(frames, ignore_index=True)

# Reviewed human enzymes with an experimentally determined structure.
df = uniprot_query(
    query="organism_id:9606 AND reviewed:true AND ec:* AND database:pdb",
    fields="accession,id,protein_name,ec,length,sequence,xref_pdb",
)
```

**PDB** (wwPDB: RCSB, PDBe, PDBj, BMRB) holds experimentally determined structures — on the order of 230,000 entries, overwhelmingly X-ray with a growing cryo-EM fraction. Note what this number does not mean: entries are not independent structures, since the same protein appears many times in different ligand complexes and crystal forms, so sequence-level non-redundancy reduces it by roughly an order of magnitude. Essential fields for ML use: resolution, R-free, experimental method, the biological assembly (distinct from the asymmetric unit), and per-residue occupancy and B-factors. Hetero-atom records carry ligands, waters and ions, and stripping them indiscriminately removes cofactors that are structurally required.

**AlphaFold DB** (Varadi et al., *Nucleic Acids Res.* 2024) provides predicted structures covering over 214 million protein sequences, with per-residue pLDDT and PAE. **ESM Atlas** holds predicted structures for metagenomic sequences. Both are predictions, and using them as ground truth mixes prediction into labels — a leakage pathway that is easy to create and hard to detect downstream. The confidence scores are the mitigation: filter on pLDDT, and remember that low pLDDT in a predicted structure is informative (it indicates disorder, Ch. 5) rather than merely missing.

**Foldseek** and the structure-clustered databases built with it are the practical access path for structure at this scale, since all-against-all structural alignment is otherwise infeasible (Ch. 81).

## Functional genomics

**ENCODE** is the reference for human and mouse regulatory annotation: ChIP-seq for hundreds of transcription factors and histone marks, DNase and ATAC accessibility, RNA-seq, Hi-C and derivatives, across a large panel of cell lines and tissues, with uniform processing pipelines and a candidate cis-regulatory element registry on the order of a million elements. ENCODE's uniform reprocessing is its main value: the raw data would otherwise be incomparable across labs. Its blacklist of artefact-prone regions is a required filter for any peak-based analysis (Ch. 8). Related consortia: Roadmap Epigenomics (primary tissues, now folded into ENCODE processing), IHEC internationally, and modENCODE for fly and worm.

**GTEx** (v8: 17,382 RNA-seq samples from 948 donors across 54 tissues) is the reference for tissue-specific expression and for expression QTLs. Its known limitations are donor demographics skewed toward older European-ancestry individuals, post-mortem tissue with ischaemic-time effects on expression, and bulk measurement that averages cell types — so a GTEx eQTL in a heterogeneous tissue may reflect cell-composition variation rather than regulation within a cell type.

**Recount3**, **ARCHS4** and similar provide uniformly reprocessed quantifications of tens of thousands of public RNA-seq runs, which is the way to use SRA RNA-seq without reprocessing it yourself. **GEO** and **ArrayExpress/BioStudies** hold author-submitted processed data; the processing is heterogeneous by construction, so GEO series are a source of hypotheses and a poor source of comparable matrices.

## Human variation and phenotype

**gnomAD** is the reference population allele-frequency resource. v4.1 spans 730,947 exomes and 76,215 whole genomes on GRCh38 (807,162 samples), with per-population allele frequencies, variant quality metrics, constraint scores per gene (pLI, LOEUF — the measure of intolerance to loss of function, which is the single most useful gene-level prior in rare-disease work), and structural variants. gnomAD summary data is released without restriction; the underlying individual data is not. The critical caveat for variant interpretation is ancestry representation: a variant's absence from gnomAD is much weaker evidence of rarity for an under-represented population, and this asymmetry propagates directly into diagnostic yield disparities (Ch. 48).

**ClinVar** aggregates submitted clinical variant interpretations with review status ("stars"). It is indispensable and must be used with its conflict structure visible: submitters disagree, classifications are revised, and single-submitter entries without assertion criteria are weak evidence. Any ML model trained on ClinVar labels inherits its ascertainment — variants in well-studied genes, in well-studied populations, that someone chose to test — and benchmark results on ClinVar holdouts overstate performance on novel variants, particularly because many pathogenic entries are supported by the same computational predictors being evaluated (circularity).

**Biobanks.** UK Biobank (~500,000 participants with deep phenotyping, imaging in a subset, exome and whole-genome sequencing released for the full cohort) and *All of Us* (NIH, whole-genome sequencing of several hundred thousand participants, with deliberate recruitment of groups historically under-represented in genomics) are the two dominant resources for genotype-phenotype work at scale. Both require application and analysis inside a controlled environment — UK Biobank's Research Analysis Platform, *All of Us*'s Researcher Workbench — rather than data download. This is a hard architectural constraint: code must run where the data is, egress is restricted to aggregate results, and cohort-level results cannot be combined across biobanks except as summary statistics. FinnGen, Biobank Japan, Million Veteran Program and the Estonian Biobank fill ancestry and phenotype gaps.

## Single cell and spatial

**Human Cell Atlas** is the consortium; **CELLxGENE Discover** (CZI) is the practical access point, serving tens of millions of cells with standardized ontology annotations (Cell Ontology terms, UBERON tissue, assay and disease ontology), a uniform schema, and a Census API that gives programmatic slicing across the whole corpus without downloading it. The ontology standardization is the reason this corpus is usable for training where GEO submissions are not.

```python
import cellxgene_census

with cellxgene_census.open_soma(census_version="latest") as census:
    adata = cellxgene_census.get_anndata(
        census, organism="Homo sapiens",
        obs_value_filter=(
            "tissue_general == 'lung' and is_primary_data == True "
            "and disease == 'normal'"
        ),
        column_names={"obs": ["cell_type", "assay", "donor_id", "dataset_id"]},
    )
```

The `is_primary_data` filter matters: the corpus contains the same cells in multiple datasets, and omitting it duplicates cells across a train/test split.

**Tahoe-100M** (Tahoe/Vevo Therapeutics, published in *Cell* 2026, and the inaugural contribution to Arc Institute's Virtual Cell Atlas) is the largest single-cell perturbation resource: on the order of 100 million transcriptomic profiles (95,624,334 in the released train split) across 1,100 small-molecule perturbations in 50 cancer cell lines, released CC0. Its scale is what makes supervised perturbation-response modelling tractable (Ch. 6, Track E); its limitation is that it is cell lines and small molecules, so transfer to primary cells and to genetic perturbation is an open question rather than an assumption. Other large perturbation resources: the genome-wide Perturb-seq atlases, LINCS L1000 (about a million profiles using 978 landmark genes with the rest inferred — the inference is a modelling step baked into the data), and DepMap for CRISPR knockout dependency across approximately a thousand cell lines.

**Spatial**: HEST-1k pairs H&E histology with spatial transcriptomics (Ch. 72); SpatialData provides a common format; platform-specific repositories hold the rest.

## Proteomics, metabolomics, communities

**PRIDE** (EBI) and **MassIVE** (UCSD) are the mass-spectrometry repositories, federated under **ProteomeXchange**; **PeptideAtlas** and **MassIVE-KB** provide reprocessed spectral libraries. Raw vendor formats require conversion (msconvert to mzML) and reanalysis, because submitted identifications depend on the search engine, database and FDR procedure used, which differ across submissions. **Human Protein Atlas** provides antibody-based and transcript-based localization and tissue expression, widely used and dependent on antibody specificity (Ch. 367).

**MetaboLights** and **Metabolomics Workbench** hold metabolomics data; **GNPS/MassIVE** hosts the MS/MS molecular-networking ecosystem and community spectral libraries (Ch. 91).

**MGnify** (EBI) is the metagenomics resource: assemblies, MAGs, and protein catalogues — including the unified human gut and other biome-specific protein catalogues with hundreds of millions of sequences. **JGI IMG/M** and **NCBI's** metagenome holdings complement it, and **GTDB** provides the standardized bacterial and archaeal taxonomy that makes cross-study comparison possible; the profilers that consume it are Ch. 84.

## Chemistry and bioactivity

**PubChem** (hundreds of millions of compounds, with bioassay data of highly variable quality), **ChEMBL** (manually curated bioactivities extracted from the medicinal-chemistry literature, with assay descriptions and confidence scores — the standard source for activity labels), **BindingDB** (binding affinities), **ZINC** (purchasable compounds for virtual screening, with the Enamine REAL and other make-on-demand spaces now reaching billions of enumerable molecules), **DrugBank** and **ChEBI**. Track C covers their use; the recurring hazard is that activity values from different assays are not comparable, and ChEMBL's `standard_type`, `standard_relation` and `assay_id` fields exist to let you avoid pooling them (Ch. 15).

## Licensing, access and provenance

Three access tiers, and the difference determines what is buildable:

- **Open.** INSDC, PDB, UniProt, ENCODE, gnomAD summary data, CELLxGENE, Tahoe-100M (CC0). Usable for training and redistribution, subject to attribution.
- **Registered / managed access.** dbGaP, EGA, controlled subsets of consortium data. Requires an application naming an approved research use; derived data usually cannot be redistributed, and model weights trained on it may be considered derived data — a question that is not uniformly settled and should be checked against the specific data-access agreement before publishing weights.
- **Trusted research environment.** UK Biobank RAP, *All of Us* Workbench. Compute goes to the data; only aggregates leave.

Licences are not uniform even within "open". AlphaFold DB is CC-BY-4.0. Some tool-adjacent resources carry academic-use-only terms that forbid commercial use (notably some clinical variant databases and some chemistry resources), and several widely used models and datasets in this field carry non-commercial or research-only licences that are routinely overlooked in downstream work.

**Provenance** is the discipline that makes any of this reproducible, and it is the part most often skipped. The minimum record for any dataset entering a model: accession, release version, download date, checksum, reference assembly, annotation release, and the processing pipeline with its version. Reference assembly and annotation release in particular are the difference between results that reconcile and results that do not — coordinates differ between GRCh37, GRCh38 and T2T-CHM13, and gene models differ between GENCODE releases, so a quantification is defined by its annotation and not just by its reads. Dataset and model cards (Ch. 18) are where this is recorded, and a dataset card without a version is not a record.

One further provenance hazard specific to this field: **reference data is increasingly model-derived**. Predicted structures, imputed genotypes, LINCS inferred transcripts, automatic UniProt annotations and computational variant classifications all circulate as if they were measurements. Training on them and then evaluating against them measures agreement with the upstream model, not with biology. Checking whether a label is measured or predicted is the first step of dataset assembly, not an afterthought.
