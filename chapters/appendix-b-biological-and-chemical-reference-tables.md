# Appendix B - Biological and Chemical Reference Tables

- [Genetic code and recoding schemes](#genetic-code-and-recoding-schemes)
  - [Recoded *E. coli* strains](#recoded-e-coli-strains)
- [Amino acid properties](#amino-acid-properties)
- [Noncanonical monomers](#noncanonical-monomers)
  - [Orthogonal pairs](#orthogonal-pairs)
  - [Noncanonical amino acids in routine use](#noncanonical-amino-acids-in-routine-use)
  - [Backbone-altered monomers, in vitro against in vivo](#backbone-altered-monomers-in-vitro-against-in-vivo)
- [Common vectors, promoters and part collections](#common-vectors-promoters-and-part-collections)
  - [Promoters](#promoters)
  - [The Anderson collection](#the-anderson-collection)
- [Cas ortholog properties](#cas-ortholog-properties)
- [Sequencing platform error profiles](#sequencing-platform-error-profiles)
- [Reference assemblies](#reference-assemblies)
- [Common reagents and protecting groups](#common-reagents-and-protecting-groups)
  - [Phosphoramidite oligonucleotide synthesis](#phosphoramidite-oligonucleotide-synthesis)
  - [Solid-phase peptide synthesis](#solid-phase-peptide-synthesis)
  - [Buffers, selection and induction](#buffers-selection-and-induction)
- [E3 ligase ligands](#e3-ligase-ligands)

Every value carries its source in the same row. Cells that could not be sourced are absent rather than estimated; where a figure is a manufacturer claim it is marked vendor-stated, and where two authorities disagree both are given.

## Genetic code and recoding schemes

NCBI translation table IDs are the identifiers used by GenBank, Biopython's `CodonTable`, and every annotation pipeline. Names are verbatim from the NCBI Taxonomy genetic codes page.

| ID | Official name | Differences from the standard code |
|---|---|---|
| 1 | The Standard Code | — |
| 2 | The Vertebrate Mitochondrial Code | AGA Ter, AGG Ter, ATA Met, TGA Trp |
| 3 | The Yeast Mitochondrial Code | ATA Met, CTT/CTC/CTA/CTG Thr, TGA Trp |
| 4 | The Mold, Protozoan, and Coelenterate Mitochondrial Code and the Mycoplasma/Spiroplasma Code | TGA Trp |
| 5 | The Invertebrate Mitochondrial Code | AGA Ser, AGG Ser, ATA Met, TGA Trp |
| 6 | The Ciliate, Dasycladacean and Hexamita Nuclear Code | TAA Gln, TAG Gln |
| 11 | The Bacterial, Archaeal and Plant Plastid Code | — (internal assignments as standard; start-codon set differs) |
| 25 | Candidate Division SR1 and Gracilibacteria Code | TGA Gly |
| 33 | Cephalodiscidae Mitochondrial UAA-Tyr Code | TAA Tyr, TGA Trp, AGA Ser, AGG Lys |

Source for the whole table: NCBI Taxonomy, "The Genetic Codes", `https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi`. The page also defines tables 9, 10, 12-16, 21-24 and 26-32. Table 1 permits initiation from TTG and CTG as well as ATG; table 11 lists TTG, CTG, ATT, ATC, ATA, ATG and GTG as starts, which is why bacterial gene callers must be told the table rather than assuming ATG.

### Recoded *E. coli* strains

Recoding removes a codon from the genome rather than reassigning it, so the coding table of a recoded strain is unchanged from table 11 until an orthogonal pair is introduced. The NCBI set has no table for an engineered strain.

| Strain | Codons replaced | Sites | Decoders deleted | Source |
|---|---|---|---|---|
| C321.ΔA | TAG → TAA | 321 | *prfA* (RF1) | Lajoie et al., *Science* 2013, 10.1126/science.1241459 |
| Syn61 | TCG → AGC, TCA → AGT, TAG → TAA | 18,214 (abstract) / 18,218 (Methods, as designed) | none | Fredens et al., *Nature* 2019, 10.1038/s41586-019-1192-5 |
| Syn61Δ3 | inherits Syn61's three substitutions | as Syn61 | *serU*, *serT*, *prfA* | Robertson et al., *Science* 2021, 10.1126/science.abg3029 |

Syn61's two site counts differ between the abstract and the Methods and the paper does not reconcile them; cite the one matching the claim being made. Syn61Δ3 was built from the evolved derivative Syn61(ev2), not from Syn61 directly, and is the strain reported resistant to a phage cocktail of λ, P1vir, T4, T6 and T7 (Robertson et al. 2021). The per-codon breakdown of Syn61's TCG, TCA and TAG replacements is in that paper's Supplementary Data 3 and not in either main text. Design and verification of these genomes is covered in Ch. 318 and Ch. 345.

## Amino acid properties

Monoisotopic residue masses from the Expasy residue-mass table (`https://web.expasy.org/findmod/findmod_masses.html`). Hydropathy from Expasy ProtScale "Hydropathicity", which implements Kyte & Doolittle, *J. Mol. Biol.* 157:105-132 (1982). Side-chain pK values are model-compound values from Pace, Grimsley & Scholtz, *J. Biol. Chem.* 284(20):13285-13289 (2009), Table 1.

| Amino acid | 3-letter | 1-letter | Class | Residue mass (Da, monoisotopic) | Side-chain pK (model) | Kyte-Doolittle |
|---|---|---|---|---|---|---|
| Alanine | Ala | A | nonpolar aliphatic | 71.03711 | — | 1.8 |
| Arginine | Arg | R | basic | 156.10111 | 12.3 | −4.5 |
| Asparagine | Asn | N | polar amide | 114.04293 | — | −3.5 |
| Aspartic acid | Asp | D | acidic | 115.02694 | 3.9 | −3.5 |
| Cysteine | Cys | C | thiol | 103.00919 | 8.6 | 2.5 |
| Glutamine | Gln | Q | polar amide | 128.05858 | — | −3.5 |
| Glutamic acid | Glu | E | acidic | 129.04259 | 4.3 | −3.5 |
| Glycine | Gly | G | no side chain | 57.02146 | — | −0.4 |
| Histidine | His | H | basic, imidazole | 137.05891 | 6.5 | −3.2 |
| Isoleucine | Ile | I | nonpolar aliphatic | 113.08406 | — | 4.5 |
| Leucine | Leu | L | nonpolar aliphatic | 113.08406 | — | 3.8 |
| Lysine | Lys | K | basic | 128.09496 | 10.4 | −3.9 |
| Methionine | Met | M | thioether | 131.04049 | — | 1.9 |
| Phenylalanine | Phe | F | aromatic | 147.06841 | — | 2.8 |
| Proline | Pro | P | cyclic imino | 97.05276 | — | −1.6 |
| Serine | Ser | S | hydroxyl | 87.03203 | — | −0.8 |
| Threonine | Thr | T | hydroxyl | 101.04768 | — | −0.7 |
| Tryptophan | Trp | W | aromatic | 186.07931 | — | −0.9 |
| Tyrosine | Tyr | Y | aromatic hydroxyl | 163.06333 | 9.8 | −1.3 |
| Valine | Val | V | nonpolar aliphatic | 99.06841 | — | 4.2 |

Selenocysteine (Sec, U) 150.953636 and pyrrolysine (Pyl, O) 237.147727, same source. Leu and Ile are isobaric, which is why de novo peptide sequencing cannot distinguish them from mass alone (Ch. 77).

A dash means no ionizable side chain in the Pace et al. table. Model-compound pK values are the right choice for sequence-level calculations; the same paper's averages measured *in folded proteins* differ substantially and carry wide ranges — Asp 3.5 ± 1.2 (0.5-9.2), Glu 4.2 ± 0.9 (2.1-8.8), His 6.6 ± 1.0 (2.4-9.2), Cys 6.8 ± 2.7 (2.5-11.1), Tyr 10.3 ± 1.2 (6.1-12.1), Lys 10.5 ± 1.1 (5.7-12.1), with C-terminus 3.3 ± 0.8 and N-terminus 7.7 ± 0.5. A buried ionizable group can sit anywhere in those ranges, and a p*K*a predictor evaluated against the model-compound values is being graded against the wrong answer (Ch. 216).

## Noncanonical monomers

### Orthogonal pairs

| Parent pair | Host | Codon | Source |
|---|---|---|---|
| *M. jannaschii* TyrRS / tRNA<sup>Tyr</sup><sub>CUA</sub> | *E. coli* | amber TAG | Huang et al., *Chem. Rev.* 125(2):523-598 |
| *M. mazei* / *M. barkeri* PylRS / tRNA<sup>Pyl</sup><sub>CUA</sub> | *E. coli*, mammalian cells, *C. elegans* | amber TAG; anticodon mutants read TAA, TGA and the quadruplet AGGA | Wan, Tharp & Liu, *BBA* 1844(6):1059-1070 (2014) |
| *E. coli* TyrRS / tRNA<sup>Tyr</sup> | *S. cerevisiae*, mammalian cells | amber | Dumas et al., *Chem. Sci.* 6(1):50-69 (2015) |
| *E. coli* LeuRS / tRNA<sup>Leu</sup> | eukaryotes (orthogonal to all yeast aaRS/tRNA) | amber | Dumas et al. 2015 |
| *B. subtilis* TrpRS V144P / opal suppressor tRNA<sup>Trp</sup> | human 293T | opal TGA | Zhang et al., *PNAS* 101:8882 (2004) |
| SepRS / tRNA<sup>Sep</sup> + EF-Sep | *E. coli* | TAG as a sense codon | Heinemann et al., *FEBS Lett.* 2012 |

The PylRS pair carries most of the field because its active site is unusually permissive: Wan, Tharp & Liu (2014) is the standard reference for that promiscuity, reporting roughly 23 native substrates, more than 30 encoded lysine derivatives, and an N346A/C348A variant that additionally accepts phenylalanine derivatives bearing alkyne, azide, ketone and halobenzene groups, plus α-hydroxy acids. PylRS also needs no cognate amino acid recognition by the anticodon, which is what permits the codon reassignments above (Ch. 343, Ch. 344).

### Noncanonical amino acids in routine use

| ncAA | Abbrev. | Pair | Codon | Handle or use | Source |
|---|---|---|---|---|---|
| *O*-methyl-L-tyrosine | OMeY | Mj TyrRS variant | amber | first ncAA incorporated in vivo by codon reassignment; no handle | Dumas et al. 2015 |
| *p*-benzoyl-L-phenylalanine | pBpa | Mj BpaRS-1 | amber | benzophenone photo-crosslinker; >50% crosslinking of an SjGST dimer at Phe-52 | Chin et al., *PNAS* 99:11020 (2002) |
| *p*-acetyl-L-phenylalanine | pAcF | Mj TyrRS clone LW1 | amber | ketone; condenses with hydrazides, hydroxylamines, semicarbazides (≈90% fluorescein hydrazide labelling) | Wang, Zhang, Brock & Schultz, *PNAS* 100(1):56-61 |
| *p*-azido-L-phenylalanine | pAzF | Mj TyrRS | amber; AGGA quadruplet also shown | azide for CuAAC | Dumas et al. 2015 |
| *p*-propargyloxy-phenylalanine | — | Mj TyrRS; Ec TyrRS in eukaryotes | — | alkyne for CuAAC | Dumas et al. 2015 |
| 3-nitro-L-tyrosine | — | Mj TyrRS, expanded pocket | — | oxidative-damage / PTM mimic | Dumas et al. 2015 |
| 8-hydroxyquinolin-3-yl-alanine | HQ-Ala | Mj TyrRS variant HQ-3D4 | amber | metal chelator; Zn<sup>2+</sup> probe and SAD phasing site | Lee, Spraggon, Schultz & Wang, *JACS* 131:2481 (2009) |
| 5-hydroxy-L-tryptophan | 5-HTP | Bs TrpRS V144P | opal TGA | fluorescent and redox probe; A<sub>310</sub> ε = 2,450 M⁻¹cm⁻¹ against 62 for Trp; >97% fidelity in 293T | Zhang et al., *PNAS* 101:8882 (2004) |
| *N*<sup>6</sup>-Boc-L-lysine | BocK | wild-type PylRS | amber; AGGA with tRNA<sup>Pyl</sup><sub>UCCU</sub> | native PylRS substrate; standard positive control | Wan, Tharp & Liu 2014 |
| *N*<sup>6</sup>-propargyloxycarbonyl-L-lysine | PrK | wild-type PylRS | amber | alkyne | Dumas et al. 2015 |
| azide-bearing lysine carbamate | AzK | PylRS (wild-type and variants) | amber | azide | Lang et al., *JACS* 134:10317 (2012); Dumas et al. 2015 |
| *trans*-cyclooctene-lysine | TCO*K | PylRS Y271A/L274M/C313A ("TCORS") | amber | inverse-electron-demand Diels-Alder with tetrazines, fluorogenic | Lang et al., *JACS* 134:10317 (2012) |
| bicyclononyne-lysine | BCNK | PylRS Y271M/L274G/C313A ("BCNRS") | amber | IEDDA; single stereochemically defined product; EGFR labelled within 2 min | Lang et al., *JACS* 134:10317 (2012) |
| *N*<sup>6</sup>-acetyl-L-lysine | AcK | PylRS, six mutations | amber | acetylation mimic for chromatin work | Wan, Tharp & Liu 2014 |
| photocaged Cys, Ser, Tyr, Lys | — | Ec LeuRS (Cys, Ser); Mj (Tyr); PylRS variants (Lys) | — | light-activated function | Dumas et al. 2015; Wan, Tharp & Liu 2014 |
| L-phosphoserine | Sep | SepRS / tRNA<sup>Sep</sup> + EF-Sep | TAG as sense | phosphorylation, installed not mimicked | Heinemann et al., *FEBS Lett.* 2012 |

TCO*K and BCNK are the field's abbreviations, not the primary paper's, which calls them amino acids 2 and 1.

Selenocysteine is not a genetic-code-expansion amino acid. It is read at UGA through a *cis*-acting SECIS element — immediately 3′ of the UGA within the ORF in bacteria, in the 3′-UTR at least 51-111 nt away in eukaryotes — and delivered by the dedicated factor SelB (bacteria) or eEFSec with SBP2 (eukaryotes), not EF-Tu. Sec is synthesized on its own tRNA: SerRS charges tRNA<sup>[Ser]Sec</sup> and SelA converts Ser to Sec in bacteria, PSTK and SepSecS doing so in eukaryotes (Peng et al., *Molecules* 26:7120, 2021). A recoding pipeline that treats in-frame UGA as a stop will truncate every selenoprotein.

Counts of how many ncAAs have been encoded disagree, and a chapter quoting one should attach the review and its date: "over 150" (Dumas et al., *Chem. Sci.* 2015); "more than 200" in the introduction of Huang et al., *Chem. Rev.* 125(2):523-598, which later says "several hundred" and "hundreds" in the same review; "more than 100" in the abstract of Wan, Tharp & Liu 2014 against "close to 100" in its introduction, for PylRS systems alone.

### Backbone-altered monomers, in vitro against in vivo

The distinction is routinely overstated. Flexizyme charging in a reconstituted (PURE-type) translation system is not an in vivo result.

| Monomer class | In vitro | In vivo | Source |
|---|---|---|---|
| α-hydroxy acids (ester backbone) | charged and incorporated | yes: PylRS variants incorporate aliphatic and aromatic α-hydroxy acids into sfGFP in *E. coli* Syn61Δ3(ev5) and DH10B, with the ester bond confirmed by ESI-MS under cleavage conditions; Mj and Af TyrRS tested on the aromatic members gave only the amino acid | Spinck et al., *Nat. Chem.* 2022 |
| β-amino acids | single incorporation long established; up to seven consecutive β-hMet with engineered tRNA<sup>Pro1E2</sup> plus EF-P, no more than three without it | yes, since 2024, single-site only: three β3-aryl monomers at GFP(150TAG) via *M. mazei* PylRS variants selected by tRNA display; not incorporated at position 3; consecutive incorporation not reported | Dunkelmann et al., *Nature* 625:603 (2024); Katoh & Suga, *BCSJ* 2021 |
| D-amino acids | yes, extensively: all tested D-residues can initiate; elongation efficiency is strongly side-chain dependent; 2-3 consecutive with tRNA<sup>Pro1E2</sup> and EF-P, and 10 consecutive D-Ser after optimizing EF-Tu, EF-G and IF2; D-Asp and D-Glu require EF-Sep | not demonstrated in any source read | Katoh & Suga, *BCSJ* 2021; Katoh & Suga, *Phil. Trans. R. Soc. B* 2023 |
| *N*-methyl amino acids | yes: multiple residues per macrocycle in RaPID selections; negatively charged *N*-Me-Asp and *N*-Me-Glu require EF-Sep; bulky and acidic members are poor substrates | not demonstrated in any source read | Katoh & Suga 2021, 2023 |
| α,α-disubstituted | Aib, three consecutive | yes, single-site, via a PylRS variant | Dunkelmann et al. 2024 |
| β-hydroxy acids | — | charged onto tRNA in *E. coli* but no incorporation observed | Dunkelmann et al. 2024 |

## Common vectors, promoters and part collections

| Item | What it is | Reference |
|---|---|---|
| pUC19 | high-copy *E. coli* cloning vector, 2686 bp, *lac* promoter, ampicillin; identical to pUC18 but for MCS orientation | Addgene #50005; Norrander et al., *Gene* 1983 |
| pET series | T7-driven *E. coli* expression; requires a T7 RNA polymerase source in the host; pET-28a(+) offers N-terminal His-tag/thrombin/T7-tag and an optional C-terminal His-tag | Novagen pET-28a product page; Studier & Moffatt, *J. Mol. Biol.* 1986 |
| pBAD series | arabinose-inducible P<sub>BAD</sub> with *araC*; induction ratios up to 1,200-fold against roughly 50-fold for P<sub>tac</sub> vectors, tunable across arabinose concentrations and repressed by glucose | Guzman, Belin, Carson & Beckwith, *J. Bacteriol.* 177(14):4121-4130 (1995) |
| pSB1C3 | BioBrick RFC[10] assembly backbone, chloramphenicol, 100-300 copies/cell, pUC19-derived pMB1 origin | iGEM Parts Registry, `Part:pSB1C3` |
| BioBrick RFC10 | idempotent standard: EcoRI + XbaI prefix, SpeI + PstI suffix; insert cut EcoRI/SpeI into an EcoRI/XbaI recipient, the SpeI and XbaI ends ligating to a scar neither enzyme cuts | Knight, "Idempotent Vector Design for Standard Assembly of Biobricks", MIT, 2003 |
| MoClo Toolkit | 95 empty standardized modules; hierarchical Golden Gate assembling a eukaryotic multigene construct in three steps | Addgene kit 1000000044; Weber et al., *PLoS ONE* 2011, 10.1371/journal.pone.0016765 |
| MoClo-YTK (yeast) | 96 characterized parts, pYTK001-096; Golden Gate, also usable with yeast in vivo assembly | Addgene kit 1000000061; Lee, DeLoache, Cervantes & Dueber, *ACS Synth. Biol.* 2015 |
| MoClo plant parts | standardized level-0 parts for plant multigene constructs | Addgene kit 1000000047; Engler et al., *ACS Synth. Biol.* 2014, 10.1021/sb4001504 |
| Loop assembly | recursive assembly alternating two type IIS enzymes; plasmids to 16 genes and 38 kb at >80% efficiency; released under OpenMTA | Pollak et al., *New Phytologist* (PMID 30521109) |
| Mobius Assembly | two-level hierarchical Golden Gate; 16-plasmid toolkit | Addgene kit 1000000134; Andreou & Nakayama, *PLoS ONE* 13(1):e0189892 (2018) |
| SEVA | Standard European Vector Architecture: fixed rules for combining origin, marker and cargo, with an unambiguous nomenclature per vector | `https://seva-plasmids.com/`; SEVA 4.0, *Nucleic Acids Res.*, 10.1093/nar/gkac1059 |

Part registries and their characterization data are treated in Ch. 309; the assembly standards themselves in Ch. 317.

### Promoters

| Promoter | Host | Control |
|---|---|---|
| T7 | *E. coli* with T7 RNAP | orthogonal; high expression only when T7 polymerase is present |
| SP6 | *E. coli*, in vitro | requires SP6 RNAP |
| *lac* | *E. coli* | IPTG or lactose inducible; constitutive without LacI |
| *tac* | *E. coli* | *trp*-*lac* hybrid; tacI carries consensus −35 and −10, which neither parent has |
| *araBAD* | *E. coli* | arabinose inducible via AraC, glucose repressed |
| *trp* | *E. coli* | repressed by tryptophan |
| GPD / TDH3 | *S. cerevisiae* | strong constitutive |
| TEF1 | *S. cerevisiae* | constitutive |
| CMV | mammalian | strong constitutive |
| EF-1α | mammalian | strong constitutive |
| CAG | mammalian | CMV enhancer plus chicken β-actin promoter, strong constitutive |
| PGK | mammalian | constitutive, moderate |
| U6 | mammalian | Pol III, small RNA expression, species-specific variants |

Sources: Addgene molecular biology reference, Promoters (`https://www.addgene.org/mol-bio-reference/promoters/`); for *tac*, de Boer, Comstock & Vasser, *PNAS* 80(1):21-25 (1983); for P<sub>BAD</sub>, Guzman et al. 1995; for TEF1, Mumberg, Müller & Funk, *Gene* 156:119-122 (1995), as cited by Addgene #15972 and #15976. Engineering of promoter strength is Ch. 311 and Ch. 151.

### The Anderson collection

These are registry-reported relative RFP fluorescence values in strain TG1 grown in LB to saturation, measured via the BBa_J61002 distribution plasmid, attributed to Chris Anderson and the 2006 Berkeley iGEM team (iGEM Parts Registry, `Promoters/Catalog/Anderson`). They are one laboratory's single-condition readout with no replicate or error information on the page, and are not transferable units.

| Part | Reported activity | Part | Reported activity |
|---|---|---|---|
| BBa_J23100 | 1 | BBa_J23110 | 0.33 |
| BBa_J23101 | 0.70 | BBa_J23111 | 0.58 |
| BBa_J23102 | 0.86 | BBa_J23112 | 0.00 |
| BBa_J23103 | 0.01 | BBa_J23113 | 0.01 |
| BBa_J23104 | 0.72 | BBa_J23114 | 0.10 |
| BBa_J23105 | 0.24 | BBa_J23115 | 0.15 |
| BBa_J23106 | 0.47 | BBa_J23116 | 0.16 |
| BBa_J23107 | 0.36 | BBa_J23117 | 0.06 |
| BBa_J23108 | 0.51 | BBa_J23118 | 0.56 |
| BBa_J23109 | 0.04 | BBa_J23119 | consensus; no value given |

BBa_J23100 is listed with a value of 1 but the page does not state that the others are normalized to it and names no reference part. Calibrated measurement, which is what would make such numbers comparable between laboratories, is Ch. 314.

## Cas ortholog properties

PAM strings are the single most frequently miscopied values in this field. Each is taken from the source named in its row.

| Enzyme | Length (aa) | PAM / PFS | Cut | Source |
|---|---|---|---|---|
| SpCas9 | 1368 (UniProt Q99ZW2) | 5′-NGG-3′ | blunt, 3 bp upstream of the PAM | Jinek et al., *Science* 337:816-821 (2012), 10.1126/science.1225829 |
| SaCas9 | 1053 (UniProt J7RUA5) | 5′-NNGRRT-3′; also given as NNGRRN with a preference for T at position 6 | — | PAM attributed to Ran et al., *Nature* 520:186-191 (2015); read in Nishimasu et al., *Cell* 162:1113-1126 (2015) |
| SpCas9-NG | 1368 | NGN | — | Walton, Christie, Whittaker & Kleinstiver, *Science* 368:290-296 (2020) |
| SpRY | 1368 | NRN > NYN | — | Walton et al., *Science* 368:290-296 (2020) |
| Nme1Cas9 | 1082 (UniProt C9X1G5) | 5′-N<sub>4</sub>GATT-3′, G strictly required | — | Amrani et al., *Genome Biol.* 2018, 10.1186/s13059-018-1591-1 |
| Nme2Cas9 | 1082 | 5′-N<sub>4</sub>CC-3′ | — | Sun et al., *Mol. Cell* 76:938-952.e5 (2019) |
| CjCas9 | 984 (UniProt Q0P897) | 5′-NNNNRYAC-3′, optimal NNNNACAC | — | Kim et al., *Nat. Commun.* 8:14500 (2017) |
| AsCas12a | 1307 (UniProt U2UMQ6) | 5′-TTTV-3′ | staggered, 5′ overhangs | Gao et al., *Nat. Biotechnol.* 35:789-792 (2017); Zetsche et al., *Cell* 163:759-771 (2015) |
| LbCas12a | 1228 (UniProt A0ACD6BAZ6) | 5′-TTTV-3′ | staggered, 5′ overhangs | as AsCas12a |
| FnCas12a | — | 5′-TTN | staggered, 5-nt 5′ overhang; cut after base 18 on the non-target strand and 23 on the target strand | Zetsche et al., *Cell* 163:759-771 (2015) |
| Cas12f / Cas14 family | 422-603 | T-rich PAM (Un1Cas12f1 5′-TTTA-3′, Mi1Cas12f2 5′-TTAT-3′); no PAM for ssDNA targeting | staggered 5′ overhangs, cut sites around positions 20-24 from the PAM; collateral ssDNA cleavage | Karvelis et al., *Nucleic Acids Res.* 48:5016-5023 (2020); Harrington et al., *Science* 362:839-842 (2018) |
| LshCas13a | 1389 (UniProt P0DOC6) | 3′ PFS, prefers A/C/U, G disfavoured | ssRNA cleavage plus collateral RNase activity; no dsRNA, dsDNA or ssDNA cleavage | Abudayyeh et al., *Science* 353:aaf5573 (2016) |
| LbuCas13a | 1159 (UniProt C7NBY4) | — | as Cas13a | UniProt |
| RfxCas13d / CasRx | family ≈930 | no PFS dependence | RNA-specific; bystander activity on non-matching RNA, inefficient relative to the target | Konermann et al., *Cell* 173:665-676.e14 (2018) |
| Cas3 (type I-E, with Cascade) | 888 (UniProt P38036) | 5′-AAG most active in human cells | processive unidirectional degradation upstream of the target, 100 bp to 100 kb, no defined endpoints | Morisaka et al., *Nat. Commun.* 2019, 10.1038/s41467-019-13226-x |

A dash in the cut column means no source read states the geometry for that ortholog. The Cas9 family cuts bluntly as a rule, but the rule is not a citation.

Nme1Cas9 and Nme2Cas9 are both 1082 aa and their PAMs are frequently swapped, including on curated pages: a table listing a single "Nme" row with N<sub>4</sub>GATT and labelling it Nme2Cas9 has the Nme1 PAM. Size does not disambiguate them. Mechanisms are Ch. 418; PAM-dependent targeting range and its effect on guide design are Ch. 419 and Ch. 429.

*E. coli* K-12 Cascade subunit lengths, from UniProt: CasA/Cse1 Q46901 502, CasB P76632 160, CasC Q46899 363, CasD Q46898 224.

## Sequencing platform error profiles

Read lengths and accuracies from a manufacturer's specification page are that manufacturer's claims under its own conditions, which are not the conditions of a sample. Independently measured figures are marked as such.

| Platform | Read length | Accuracy | Dominant error mode |
|---|---|---|---|
| Illumina NovaSeq X | 2×50, 2×100, 2×150 bp; 2×300 on the 1.5B flow cell (vendor-stated) | vendor-stated ≥90% of bases >Q30 at 2×50, ≥85% at 2×100 and 2×150, ≥75% at 2×300 (10B reagents, PhiX). Measured from overlapping read pairs: median per-base mismatch 0.109% on NovaSeq 6000, 0.087% HiSeq X Ten, 0.473% MiSeq, 0.593% NextSeq 550 | substitutions; indels comparatively rare. Post-homopolymer errors are 0.7-5.3% of all errors depending on base and platform |
| PacBio HiFi | vendor-stated 1-25 kb (the same page's FAQ says 500-20,000 bases) | vendor-stated 99.95% (Q33); the same page also states 99.9% | residual indel bias in homopolymers |
| PacBio CLR | ~30 kb average polymerase read, Sequel chemistry v3 | 85-87% single-pass for fragments over 10 kb; roughly four passes for Q20, nine for Q30 | indels rather than mismatches |
| Oxford Nanopore R10.4.1, Dorado v5 | 10-30 kb libraries common; 500 bp to a 2.3 Mb record | vendor-stated 99.75% (Q26) simplex on HG002 | both indels and substitutions; homopolymers and low-complexity tracts are the hard cases |
| Ultima UG 100 | ~300 bp single-end; GIAB reads averaged 282 bp | raw substitution error below 0.1%, total indel 0.3%; 86.8% of bases at BQ≥30 | homopolymer indels: ~99.5% homopolymer accuracy at length 1-2, falling to ~90% at length 8; substitutions arise only from two or more adjacent homopolymer errors |
| Element AVITI | vendor-stated 2×75 to 2×300 | vendor-stated ≥70% Q50 and ≥90% Q40 with Cloudbreak UltraQ | — |
| Sanger (capillary) | vendor-stated 500-950 nt by run module, >1,000 bp on an 80-cm array; ~600 bp typical on a 36-cm 3730xl | vendor-stated 98.5% base-calling accuracy at >1,000 bp on the 80-cm array | — |

Sources: Illumina NovaSeq X Series specifications (vendor) and Illumina's own UG 100 comparison (vendor); PacBio HiFi technology page (vendor); Oxford Nanopore accuracy page (vendor); Element Biosciences AVITI product page (vendor); Applied Biosystems ABI PRISM 3100 specification sheet (vendor). Measured Illumina figures: Stoler & Nekrutenko, *NAR Genomics and Bioinformatics* 3(1):lqab019 (2021). Long-read error modes: Amarasinghe et al., *Genome Biology* 21:30 (2020). Ultima: Almogy et al., bioRxiv 10.1101/2022.05.29.493900.

Two cells are absent because no source read states them: the dominant error mode for AVITI and for Sanger. One cell is weaker than the rest: the "substitutions" label for Illumina rests on measured *mismatch* rates — Stoler & Nekrutenko and Pfeiffer et al. (*Sci. Rep.* 8:10950, 2018) both analyse mismatches only — together with Illumina's own relative indel comparison. The ABRF cross-platform study (Foox et al., *Nat. Biotechnol.* 39:1129-1140, 2021) gives a per-platform substitution-against-indel split for the GenapSys GS111 alone, and reports error ranging "from 0.1% up to 20% in poorly defined satellite repeat regions", which is the figure to quote when the question is what a caller faces rather than what a platform claims. What each measurement is and what noise it carries is Ch. 8; basecalling is Ch. 25.

## Reference assemblies

A version string is part of a result. GRCh38 and GRCh38.p14 are different sequences, and a methods section naming one without the patch level has not specified its reference.

| Organism | Assembly | Accession | Date |
|---|---|---|---|
| *Homo sapiens* | GRCh38.p14 | GCA_000001405.29 | base GRCh38 2013-12 |
| *Homo sapiens* | GRCh38 (no patches) / hg38 | GCA_000001405.15 | 2013-12 |
| *Homo sapiens* | T2T-CHM13v2.0 | GCA_009914755.4 | — |
| *Mus musculus* | GRCm39 | GCA_000001635.9 | 2020-06 |
| *Rattus norvegicus* | GRCr8 (Ensembl current) | GCA_036323735.1 | 2024-01 |
| *Rattus norvegicus* | mRatBN7.2 (UCSC rn7) | — | 2020-11 |
| *Danio rerio* | GRCz11 | GCA_000002035.4 | 2017-05 |
| *Drosophila melanogaster* | BDGP6.54 (Ensembl current) | — | — |
| *Drosophila melanogaster* | BDGP Release 6 + ISO1 MT (UCSC dm6) | GCA_000001215.4 | 2014-08 |
| *Caenorhabditis elegans* | WBcel235 | GCA_000002985.3 | 2012-12 |
| *Arabidopsis thaliana* | TAIR10 | GCA_000001735.1 | 2008-04 |
| *Saccharomyces cerevisiae* S288C | R64-1-1 (UCSC sacCer3) | GCA_000146045.2 | 2011-09 |
| *Escherichia coli* K-12 MG1655 | single chromosome record | U00096.3, 4,641,652 bp | — |
| *Bacillus subtilis* subsp. *subtilis* 168 | single chromosome record | AL009126.3, 4,215,606 bp | — |
| *Pseudomonas putida* KT2440 | single chromosome record | AE015451.2, 6,181,873 bp | — |
| *Corynebacterium glutamicum* ATCC 13032 | single chromosome record | BA000036.3, 3,309,401 bp | — |
| *Yarrowia lipolytica* | ASM252v1 | GCA_000002525.1 | 2012-05 |
| *Vibrio natriegens* | ASM168004v1 | GCF_001680045.1 | 2016-07-06, both components draft |
| CHO (*Cricetulus griseus*, PICR) | CriGri-PICRH-1.0 | GCA_003668045.2 | 2020-06 |
| CHO-K1 GS | CHOK1GS_HDv1 | GCA_900186095.1 | genebuild 2017-08 |

Sources: Ensembl REST `/info/assembly` for the eukaryotic rows; UCSC `list/ucscGenomes` for the UCSC-named builds; the T2T consortium CHM13v2 page; ENA browser summary records for the four bacterial accessions; the UCSC GenArk hub page for *V. natriegens*.

Two traps. Ensembl has moved rat to GRCr8 while UCSC `rn7` remains mRatBN7.2, so "current rat" denotes different sequences in the two ecosystems. And the *V. natriegens* assembly above is draft in both components, with no strain stated on the page that carries it, which makes it a poor citation for a chassis whose selling point is growth rate (Ch. 312, Ch. 451). RefSeq GCF_ accessions are given only where one was read; the patch suffix is exactly the part that goes wrong when such a string is filled in from memory.

## Common reagents and protecting groups

### Phosphoramidite oligonucleotide synthesis

Synthesis runs 3′→5′ on a solid support, one nucleotide per four-step cycle. Reagents and times below are from the ATDBio solid-phase synthesis reference; the cycle is corroborated by Hughes & Ellington, *Cold Spring Harb. Perspect. Biol.* on synthetic DNA.

| Step | Reagent | Time |
|---|---|---|
| Detritylation | 3% trichloroacetic acid in dichloromethane | 50 s |
| Coupling | 0.1 M phosphoramidite + 0.5 M tetrazole (or 5-ethylthio-1*H*-tetrazole) in acetonitrile | 30 s |
| Capping | acetic anhydride/pyridine/THF 1:1:8 with 17.6% *N*-methylimidazole in acetonitrile | 30 s |
| Oxidation | 0.015 M iodine in water/pyridine/THF 2:20:78 | 45 s |
| Cleavage and deprotection | concentrated ammonium hydroxide, 55 °C | 5 h |

| Group | Role |
|---|---|
| DMT (4,4′-dimethoxytrityl) | 5′-OH protection, removed by acid each cycle; the released trityl cation absorbs at 495 nm, which is the per-cycle coupling-efficiency readout every synthesizer records |
| 2-cyanoethyl | phosphate protection, removed by β-elimination in ammonia; the acrylonitrile by-product can alkylate thymine, avoided by pre-treating with 10% diethylamine in acetonitrile |
| Bz-dA, Bz-dC, iBu-dG | standard exocyclic amine protection; iBu-dG's resistance to hydrolysis is what sets the 5 h / 55 °C ammonia condition |
| dmf-dG | labile alternative, 1 h at 55 °C |
| Ac-dC | avoids the transamidation side reaction of Bz-dC with methylamine |
| UltraMILD: Pac-dA, iPr-Pac-dG, Ac-dC | for base-labile labels; 0.05 M K<sub>2</sub>CO<sub>3</sub> in methanol, ≥4 h at room temperature. Cap A must be changed to phenoxyacetic anhydride, or the iPr-Pac group on dG exchanges for acetate |

RNA requires 2′-OH protection as well, and the choice trades coupling efficiency against deprotection chemistry: TBS/TBDMS with 5′-DMT is the most common and needs coupling times up to 6 min for its steric bulk, removed with tetrabutylammonium fluoride; TOM gives high yields in shorter times, also fluoride-removed; ACE pairs a 5′-silyl ether with a 2′ orthoester removed at pH 3, 55 °C, 10 min; TC is removed in one step with anhydrous ethylenediamine together with the base protecting groups (ATDBio RNA synthesis reference).

Phosphorothioate linkages are installed by replacing the oxidation step with sulfurization, and capping then follows sulfurization rather than preceding it. Reported efficiencies: Beaucage reagent and EDITH both >99% sulfur transfer per step at 0.05 M/30 s; DtsNH >98% at 0.05 M/30-60 s and >99% at 0.2 M/5 min; TETD ~96% even at 0.5 M for 15 min (Xu et al., *Nucleic Acids Res.* 1996). DDTT at 0.05 M in 40% pyridine/acetonitrile for 400 s was more efficient than Beaucage reagent in its own comparison (Li & Piccirilli 2012). The yield arithmetic matters: 2% non-sulfurized product per step leaves 59% fully sulfurized 20-mer.

Stepwise coupling efficiency sets the achievable length. At 99.5% per coupling, full-length yield is 90.9% at 20 bases, 60.9% at 100 and 36.9% at 200; at 98.5%, 22.4% at 100; at 90%, below 0.01% at 100 (ATDBio). Column synthesis reaches about 100 nt at error rates at or below 0.5%, and microarray synthesis about 200 nt (Hughes & Ellington). This is the constraint Ch. 315 and Ch. 316 are about.

### Solid-phase peptide synthesis

Two Nα strategies, orthogonal in their lability. Fmoc is base-labile, removed with 20% piperidine in DMF, and is the route for most synthetic peptides. Boc is acid-labile, uses TFA every cycle and anhydrous HF for final cleavage, and survives mainly in specialist applications — its repeated TFA treatment also disrupts secondary structure during the synthesis, which is occasionally the reason to choose it (Behrendt, White & Offer, *J. Pept. Sci.* on Fmoc SPPS; Spears & Chudasama, *Chem. Soc. Rev.* 2021).

| Residues | Side-chain group |
|---|---|
| Arg | Pbf (2,2,4,6,7-pentamethyldihydrobenzofuran-5-sulfonyl) |
| Asn, Gln, Cys, His | Trt (trityl) |
| Asp, Glu | OtBu |
| Ser, Thr, Tyr | tBu |
| Lys, Trp | Boc |

For orthogonal or semi-orthogonal handling: Mtt comes off in 1% TFA with scavengers; Acm is not acid-labile at all and needs Hg(II), Ag(I), Pd(II), I<sub>2</sub> or CuSO<sub>4</sub>; Alloc is removed by Pd(0) with a hydride source, and survives the conditions that remove Acm (Spears & Chudasama 2021).

Coupling uses uronium/carbenium reagents (HBTU, HATU, HCTU, COMU), a phosphonium reagent (PyBOP), or a carbodiimide with an additive (DIC with HOBt or Oxyma). Cleavage cocktails are TFA with scavengers chosen for the residues present — TFA/TIS 95:5 for a plain peptide, with ethanedithiol, thioanisole, phenol and water added for Cys, Met and Trp, since benzyl cations released during cleavage alkylate tryptophan in particular.

### Buffers, selection and induction

| Reagent | Composition | Use |
|---|---|---|
| TAE 50× | per L: 242 g Tris base, 37.2 g Na<sub>2</sub>EDTA·2H<sub>2</sub>O, 57.1 mL glacial acetic acid | DNA agarose gels, preparative work; not inhibitory to downstream enzymes; low buffering capacity, exhausted by long runs |
| TBE 10× | per L: 108 g Tris base, 55 g boric acid, 40 mL 0.5 M EDTA pH 8.0 | DNA and RNA, native and denaturing; high buffering capacity for long runs; borate inhibits ligase and other enzymes |
| TE | 10 mM Tris-HCl pH 8.0, 1 mM EDTA | nucleic acid storage |
| PBS | per L: 8 g NaCl, 0.2 g KCl, 1.44 g Na<sub>2</sub>HPO<sub>4</sub>, 0.24 g KH<sub>2</sub>PO<sub>4</sub>, pH 7.4 | isotonic wash and dilution |
| LB | per L: 10 g tryptone, 5 g yeast extract, 5 g NaCl (Lennox) or 10 g NaCl (Miller), pH 7.5 | general bacterial growth |
| SOC | per 100 mL: 2.0 g tryptone, 0.5 g yeast extract, 10 mM NaCl, 2.5 mM KCl, then Mg<sup>2+</sup> and glucose to 20 mM each, pH 7.0 | recovery step after transformation |
| M9 | per L: 6 g Na<sub>2</sub>HPO<sub>4</sub>, 3 g KH<sub>2</sub>PO<sub>4</sub>, 0.5 g NaCl, 1 g NH<sub>4</sub>Cl, pH 7.4, with MgSO<sub>4</sub>, CaCl<sub>2</sub>, glucose and thiamine added after autoclaving | defined minimal medium; strain auxotrophies must be supplemented (DH10B leucine, DH5α thiamine) |

Compositions from Promega, "Recipes for Common Laboratory Solutions" (Part #GE641); LB variants and auxotrophies from the Salis Lab protocol book.

Selection antibiotics for *E. coli*, from the Addgene bacterial plates protocol: ampicillin 100 µg/mL, kanamycin 50, chloramphenicol 25 (in ethanol), tetracycline 10, spectinomycin 50, gentamicin 10. The Salis Lab protocol book gives ampicillin 50 and chloramphenicol 50 in rich media, dropping to 5 µg/mL in M9 — concentrations differ by protocol and by medium, and copy number interacts with both, so a published concentration is a starting point rather than a constant.

| Inducer | System | Working range |
|---|---|---|
| IPTG | *lac*, *lacUV5*, *tac*; gratuitous, not metabolized | 1 mM is full induction; subsaturating concentrations give more soluble protein; graded induction needs lactose at 1-100 µM or a *lacY*<sup>−</sup> host |
| L-arabinose | *araBAD* via AraC | 0-0.2% w/v; no gratuitous inducer of the wild-type promoter is reported |
| L-rhamnose | *rhaBAD*, *rhaT*; RhaR→RhaS cascade | — |
| anhydrotetracycline | TetR-regulated *tet* promoters | 200 ng/mL (≈0.5 µM) fully induces most bacterial *tet* systems; less toxic and more potent than tetracycline, but unstable to prolonged light |
| doxycycline | mammalian Tet-On (rtTA) and Tet-Off (tTA) | 0-1000 ng/mL in vitro; 600 mg/L in drinking water gave ~5.3 µg/mL plasma in rat |
| galactose | *GAL1* and the *GAL* regulon via Gal4/Gal80/Gal3 | 2% inducing, 2% glucose repressing |
| propionate | *prpBCDE*; the actual inducer is 2-methylcitrate, not propionate | — |

Sources: inducible bacterial systems and their regulators, including the IPTG, arabinose, rhamnose and propionate rows, from a review of inducible expression in *E. coli*; aTc figures from a TetR-system review; doxycycline from a Tet-system review; *GAL* from a *S. cerevisiae* regulon review. The load an inducible system places on a host, and its effect on circuit behaviour, is Ch. 313.

Transfection reagent classes and their trade-offs — calcium phosphate, DEAE-dextran, cationic lipids (Lipofectamine is DOSPA with DOPE), cationic polymers (PEI, PAMAM dendrimers), electroporation and viral vectors — follow the comparison in a transfection-methods review; delivery as an engineering problem is Ch. 430 to Ch. 434.

## E3 ligase ligands

Ligand identities for degrader design. Names only; chemistry and linker design are Ch. 200 and Ch. 395.

| E3 ligase | Ligands used as handles | Source |
|---|---|---|
| CRBN | thalidomide, lenalidomide, pomalidomide; phenyl glutarimide; TD-106 | Dale et al., *Nat. Rev. Cancer* 21:638-654 (2021); Lee et al., *Molecules* 27(19):6515 (2022) |
| VHL | VH032, VH101, VH298 | Lee et al. 2022 |
| MDM2 | nutlin-3, RG7112, RG7388 (idasanutlin) | Dale et al. 2021; Lee et al. 2022 |
| IAP (cIAP1, XIAP, ML-IAP) | MV1, bestatin and its methyl ester, LCL161, GDC-0152, AT-IAP | Dale et al. 2021; Lee et al. 2022 |
| DCAF15 | aryl sulfonamides: indisulam, E7820, chloroquinoxaline sulfonamide | Dale et al. 2021; Lee et al. 2022 |
| DCAF16 | KB02 (covalent) | Dale et al. 2021; Lee et al. 2022 |
| DCAF11 | an electrophilic ligand, unnamed in the review | Lee et al. 2022 |
| KEAP1 | bardoxolone methyl (reversible covalent), piperlongumine | Lee et al. 2022 |
| RNF114 | nimbolide, EN219 (covalent) | Dale et al. 2021; Lee et al. 2022 |
| RNF4 | CCW16 | Dale et al. 2021; Lee et al. 2022 |
| FEM1B | EN106 (chloroacetamide covalent) | Lee et al. 2022 |
| AhR | β-naphthoflavone | Lee et al. 2022 |
| DDB1 / CRL4<sup>CDK12</sup> | CR8, HQ461, dCeMM2-4 (molecular glues) | Dale et al. 2021 |
| UBR7 | manumycin polyketides | Dale et al. 2021 |

The IAP ligands are reported for cIAP1, XIAP and ML-IAP collectively rather than per paralogue, which is the selectivity question a degrader programme actually faces.
