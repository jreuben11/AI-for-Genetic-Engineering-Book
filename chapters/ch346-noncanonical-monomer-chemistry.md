# Chapter 346 - Noncanonical Monomer Chemistry

- [Beyond α-L-amino acids](#beyond-α-l-amino-acids)
- [Decoupling synthetase engineering from ribosomal incorporation](#decoupling-synthetase-engineering-from-ribosomal-incorporation)
- [Flexizymes](#flexizymes)
- [Autonomous monomer biosynthesis](#autonomous-monomer-biosynthesis)
- [What the ribosome will and will not do](#what-the-ribosome-will-and-will-not-do)
- [Design considerations for a monomer campaign](#design-considerations-for-a-monomer-campaign)

## Beyond α-L-amino acids

Genetic code expansion as described in Ch. 343 and Ch. 344 substitutes side chains while keeping the backbone: the monomer is still an α-L-amino acid, and the ribosome forms the same amide bond. Changing the *backbone* is a different problem, because the ribosomal peptidyl transferase centre, EF-Tu, and the synthetases all evolved for one backbone geometry.

The monomer classes of interest and what each would buy:

| Class | Structural change | Property it confers | Ribosomal incorporation |
|---|---|---|---|
| β-amino acids | extra methylene in the backbone | protease-resistant backbone; novel secondary structure (β-peptide helices) | poor; requires engineered machinery |
| α,α-disubstituted (e.g. α-methyl) | quaternary α-carbon | conformational constraint; helix stabilization | poor; steric clash at the PTC |
| D-amino acids | inverted stereocentre | protease resistance; mirror-image structures | very poor; EF-Tu and PTC discriminate stereochemistry |
| N-methyl amino acids | methylated backbone nitrogen | membrane permeability; reduced hydrogen bonding | poor; slow peptide-bond formation |
| Hydroxy acids (ester backbone) | ester instead of amide | backbone cleavable; altered stability | moderate |
| Aramid / aromatic backbone units | non-amino-acid monomer | entirely non-peptidic polymers | demonstrated only in reconstituted systems |

The common obstacle is that the ribosome is a poor catalyst for every one of these, and the bottlenecks are distributed across the whole pathway: the synthetase must charge the monomer, EF-Tu must bind the charged tRNA, and the PTC must form the bond. A monomer can fail at any of the three, and failure at one is usually diagnosed as failure of the whole.

## Decoupling synthetase engineering from ribosomal incorporation

The sequencing of these obstacles has a practical consequence. Screening synthetases for a new monomer in the conventional way — expressing a reporter whose yield depends on incorporation — requires the monomer to be a ribosomal substrate, so monomers the ribosome cannot use look like monomers no synthetase accepts.

**tRNA display** breaks that dependency. The assay reads out *charging* directly rather than protein yield: a library of synthetase variants is expressed, each with its tRNA, and the charged versus uncharged state of the tRNA is the selected phenotype — by display of the charged tRNA, by a chemical capture of the amino acid, or by sequencing the charged fraction. Because the readout is charging, the screen works for monomers that the ribosome cannot incorporate at all.

The design implication is a change in the order of engineering: find a synthetase for the monomer first, then engineer the ribosome and EF-Tu for it, rather than requiring all three to work before anything is detectable. This is the methodological reason the backbone-modified monomer field has moved.

```python
def monomer_pathway_audit(monomer, charging_rate_rel, eftu_kd_rel,
                          ptc_incorporation_rel, threshold=0.05):
    """Localize which step blocks a noncanonical monomer.

    Each argument is the measured value relative to a canonical amino acid.
    """
    steps = dict(charging=charging_rate_rel,
                 ef_tu_delivery=1.0 / max(eftu_kd_rel, 1e-9),
                 ptc_incorporation=ptc_incorporation_rel)
    limiting = min(steps, key=steps.get)
    product = 1.0
    for v in steps.values():
        product *= min(v, 1.0)
    return dict(monomer=monomer, steps=steps, limiting_step=limiting,
                overall_relative=product,
                assay_recommendation=("tRNA display: charging is measurable "
                                      "independently of incorporation"
                                      if steps["ptc_incorporation"] < threshold
                                      else "reporter assay is adequate"))
```

The `assay_recommendation` output encodes the rule: when PTC incorporation is below a few percent, a reporter-based synthetase screen has no signal and the charging assay is the only informative one.

## Flexizymes

A flexizyme is a ribozyme that charges tRNA with essentially arbitrary activated carboxylic acids, recognizing the leaving group (a cyanomethyl ester, dinitrobenzyl ester or aminophenyl ester) rather than the amino acid's side chain or backbone. It replaces the synthetase entirely.

This is the enabling technology for exploratory monomer chemistry in vitro. The workflow — flexizyme-mediated reprogramming — charges tRNAs with any desired monomer set, removes the canonical amino acids from a reconstituted translation system (PURE, Ch. 335), and translates a template with the reprogrammed code. Because the translation system is built from purified components, any subset of canonical amino acids can be withheld and their codons reassigned, giving a freely reprogrammable code limited only by what the ribosome will incorporate.

| Property | Flexizyme (in vitro) | Engineered synthetase (in vivo) |
|---|---|---|
| Monomer scope | very broad; recognizes the leaving group | narrow; one monomer per engineered enzyme |
| Setting | reconstituted translation only | living cells |
| Scale | analytical to small preparative | fermentation scale in principle |
| Engineering cost per monomer | activation chemistry only | a directed-evolution campaign |
| Use | discovery, macrocyclic peptide libraries, mRNA display | production, in vivo protein engineering |

The division is clean: flexizymes answer "can the ribosome make this polymer at all", and synthetase engineering answers "can a cell make it". Macrocyclic peptide display libraries built on flexizyme-reprogrammed translation are the largest commercial application, and they sit in the first column.

## Autonomous monomer biosynthesis

A cell incorporating a noncanonical monomer normally depends on the monomer being supplied in the medium. That dependency is a cost in production (the monomer must be chemically synthesized and fed, and must be transported into the cell) and an asset in containment (Ch. 359).

Removing it requires the cell to *make* the monomer: a biosynthetic pathway to the ncAA, coupled to the orthogonal translation machinery that incorporates it. This joins metabolic engineering to genetic code expansion, and the coupling is non-trivial because the pathway's intermediates and product must not be consumed by host metabolism, and the product's concentration must be high enough to charge the orthogonal tRNA against the synthetase's $K_M$.

Continuous hypermutation and evolution of noncanonical amino acid synthases (bioRxiv 10.64898/2026.03.11.711232) addresses the biosynthetic side of this directly: genetic code expansion is constrained by reliance on exogenously supplied chiral ncAAs, and evolving the synthases that produce them — using continuous evolution platforms of the kind described in Ch. 357 — is the route to autonomy. The same continuous-evolution machinery applied to aminoacyl-tRNA synthetases through in vivo hypermutation (bioRxiv 10.1101/2024.09.27.615507) covers the charging side, so both halves of the autonomy problem are being attacked with the same tool.

## What the ribosome will and will not do

The empirical boundary, as established by flexizyme-reprogrammed in vitro translation:

- **Readily incorporated:** α-L-amino acids with almost any side chain, including bulky, charged and reactive ones; hydroxy acids (ester bonds); some N-alkyl amino acids at low efficiency.
- **Incorporated with engineered machinery or in favourable contexts:** α,α-disubstituted residues, D-amino acids at single positions, β-amino acids at single positions.
- **Not incorporated consecutively:** runs of backbone-modified monomers. A single β-amino acid can be placed; a β-peptide cannot be translated, because each incorporation leaves the P-site geometry wrong for the next.

That last line is the structural limit. Making a polymer of noncanonical monomers — as distinct from a protein with noncanonical residues — requires a PTC that accepts the modified geometry *repeatedly*, which is a ribosome engineering problem rather than a monomer or synthetase problem. Engineered ribosomes with altered PTC loops, selected in recoded hosts where the host's own translation does not depend on them (Ch. 342, Ch. 345), are the route being pursued, and the number of consecutive noncanonical monomers achieved remains small.

## Design considerations for a monomer campaign

1. **Choose the monomer for the property, then check the pathway.** Run the audit above before committing: a monomer that fails at the PTC cannot be rescued by a better synthetase.
2. **Decide in vitro or in vivo first.** Flexizyme plus PURE answers feasibility in weeks; a synthetase campaign is months to years.
3. **Secure the codon.** Single-site incorporation works with amber suppression; multi-site requires a blank codon and therefore a recoded host (Ch. 345).
4. **Account for the burden.** Synthetase, tRNA, possibly an orthogonal ribosome, possibly a biosynthetic pathway, possibly a transporter — each is expressed protein (Ch. 313).
5. **Measure misincorporation, not only incorporation.** An orthogonal synthetase with residual activity on a canonical amino acid produces a heterogeneous product that looks like reduced yield in a reporter assay and like a contaminant in mass spectrometry. Intact-mass MS of the purified product is the measurement that distinguishes them, and it is the one that is most often omitted.
