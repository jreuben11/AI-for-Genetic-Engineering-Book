# Conventions

Authoring rules for this book. `ai-for-genetic-engineering-outline.md` is the authoritative scope; it is never edited.

## Files

One markdown file per chapter, in `chapters/`:

```
chapters/ch<NNN>-<slug>.md
```

`<NNN>` is the zero-padded three-digit outline number. `<slug>` is the chapter title lowercased, with `&` expanded to `and`, every run of non-alphanumeric characters collapsed to a single `-`, and no leading or trailing `-`. Em dashes and en dashes collapse to `-` like any other separator.

```
chapters/ch001-the-central-dogma-as-an-information-system.md
chapters/ch012-representing-expression-and-multi-omics.md
```

`chapters/README.md` is the generated index of every chapter and appendix, with filenames.

## Headings

H1 once per file, as the first line:

```markdown
# Chapter 12 - Representing Expression and Multi-omics
```

The number is unpadded, the separator is a hyphen with single spaces, and the title matches the outline. H2 for sections, H3 for subsections. H4 and deeper are not used. No numbered section headings; cross-reference by chapter, not by section.

Every file carries a table of contents directly after the H1: a nested list linking each of its own H2 and H3 headings to its GitHub anchor, updated whenever a heading changes.

## Code

Fenced, with a language tag: `python`, `rust`, `bash`, `nextflow`, `r`, `sql`, `toml`, `yaml`, `json`, `text`. Use `text` for file-format excerpts, tool output and pseudocode.

Code is runnable and minimal. No toy stubs, no placeholder comments standing in for the algorithm, no `...` in place of a body. Imports appear where a snippet would not otherwise run. Python targets 3.11+; JAX for models and training; PyTorch where the reference implementation demands it; RDKit and ASE for chemistry; Rust (2021 edition) for sequence indexing, k-mer and alignment kernels, graph traversal and genome-scale inner loops; Nextflow DSL2 for pipelines.

A chapter carrying no method carries no code.

## Cross-references

Inline, parenthesized, with a non-breaking convention of `Ch.` and the unpadded number:

```markdown
Homology-aware splitting (Ch. 14) is the only defensible protocol here.
Covered in detail elsewhere (Ch. 23, Ch. 28).
```

Each concept has one canonical chapter. Cite rather than restate.

## Citations

Inline, in running text, as author-year plus the venue or identifier where it pins the claim:

```markdown
DeepVariant reframes calling as image recognition over read pileups (Poplin et al., *Nat. Biotechnol.* 2018).
Evo 2 trained on 9.3T nucleotides across OpenGenome2 (Brixi et al., 2025, bioRxiv 2025.02.18.638918).
```

Preprints carry the server and DOI suffix. Tools are named with their paper on first use in a chapter. No bibliography section and no footnotes.

Identifiers must be well formed, because a reader follows them. An arXiv id is numeric (`arXiv:2403.03234`); a bioRxiv DOI is `10.64898/` plus a dated suffix. Literature search tools return their own internal handles, and some are not arXiv ids — alphaXiv hosts native preprints under slug identifiers such as `2612.genomic-benchmark-leak-detection`. Cite those as what they are, naming the author and the server, never prefixed with `arXiv:`:

```markdown
(Tomar, alphaXiv preprint `2612.genomic-benchmark-leak-detection`)
```

Before pushing, grep for identifiers that cannot resolve: `grep -noE "arXiv:[0-9]{4}\.[A-Za-z][A-Za-z0-9-]*" chapters/*.md` should return nothing.

Datasets are pinned by accession (`GSE164736`, `PRJNA1092001`, `PDB 7XYZ`), releases by version (`gnomAD v4.1`, `GENCODE v47`, `T2T-CHM13v2.0`).

## Figures and numbers

Every measured figure carries its source in the same sentence. A figure that cannot be sourced is omitted and the claim made without it. Benchmark numbers are never estimated, interpolated or recalled.

Units follow the field: bp, kb, Mb, Gb for sequence; Å for distance; kcal/mol for energy; tokens for context length.

## Voice

Neutral and authoritative. Explain the concept, the method, why it works, and where it fails. No first-person plural, no meta-commentary about the chapter's own scope or coverage, no closing summary, no hedging boilerplate.
