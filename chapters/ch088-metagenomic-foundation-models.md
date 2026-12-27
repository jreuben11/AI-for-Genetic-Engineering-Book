# Chapter 88 - Metagenomic Foundation Models

- [The OMG corpus](#the-omg-corpus)
- [gLM2: tokens for two modalities](#glm2-tokens-for-two-modalities)
- [Nammu: state space in place of attention](#nammu-state-space-in-place-of-attention)
  - [What Nammu reports](#what-nammu-reports)
- [TaxDistill: the foundation model as regulariser](#taxdistill-the-foundation-model-as-regulariser)
- [Evaluating these models](#evaluating-these-models)
- [What these models have not displaced](#what-these-models-have-not-displaced)

Protein language models see one open reading frame at a time, and nucleotide language models see bases without knowing which stretches code. A metagenomic contig carries information that neither representation exposes: which genes sit next to which, on which strand, separated by how much intergenic DNA. Operonic structure, synteny and regulatory syntax live in that arrangement, and they are the signals that let a model say something about a protein beyond what the protein's own sequence says. Mixed-modality pretraining is the attempt to put the arrangement in the input.

The scale argument is separate and weaker than it looks. Metagenomes are the largest and most diverse sequence corpus available, but they are also the least curated, the most assembly-error-laden, and the most redundant in uncontrolled ways; the preprocessing that makes them usable is a substantial part of what the corpus papers contribute.

## The OMG corpus

The Open MetaGenome corpus combines JGI's IMG (snapshot 2023-08-27) and EMBL's MGnify (snapshot 2022-11-23) into 3.1 trillion base pairs across 271 million contigs, comprising 3.3 billion coding sequences and 2.8 billion intergenic sequences, 1.25 TB in mixed-modality form (Cornman et al., 2024, bioRxiv 2024.08.14.607850). Two derived sets accompany it: OG, the prokaryotic and viral INSDC genome fraction of IMG at 6.2 million contigs and 0.4 trillion bp; and OMG_prot50, a protein-only set clustered at 50% identity and 90% coverage with singleton clusters removed, giving 207 million representatives from 4.2 billion input proteins — more than a threefold increase in sequence diversity over UniRef50's 66 million.

The quality filtering is the part that transfers to other corpora, because each rule corrects a documented metagenomic artefact.

- **Edge-element removal.** A contig that begins or ends inside a coding sequence loses that CDS; a contig that begins or ends in an intergenic region loses that IGS and the CDS beside it. Contig ends concentrate gene-calling error (Ch. 87).
- **Length and content filtering.** Contigs shorter than 2 kb are dropped, and contigs with fewer than three CDS elements or fewer than seven elements in total are dropped, which enriches for the multi-gene context the model is supposed to learn from.
- **Assembly-gap filtering.** Processing runs element by element; an element with more than 20% invalid characters (N in nucleotide, X in amino acid) is discarded and a new contig started, so a high-quality stretch of a partly misassembled contig survives rather than the whole contig being lost.
- **Implausible-element filtering.** A CDS over 15,000 amino acids or an IGS over 4,000 bp signals a gene-calling failure — a eukaryotic sequence processed by a prokaryotic caller, an alternative genetic code, or an assembly chimera — and the element is cut.

Deduplication is where genomic corpora differ from protein corpora. Proteins are short enough to cluster by sequence identity; contigs vary in length and genomic region, so identity-based clustering is both expensive and ill-defined. OMG uses SemDeDup on embeddings instead: a 150M gLM2 is trained for 600k steps, the corpus is embedded as mean-pooled last-hidden-layer vectors, and examples within a cosine distance of 2e-3 of a retained neighbour are pruned, removing 49% of the data. Retraining on the pruned corpus for the same number of steps raised the aggregate DGEB score from 0.474 to 0.482, with gains concentrated in underrepresented taxa — archaeal retrieval 0.408 to 0.418, archaeal RpoB phylogeny 0.312 to 0.353 — and regressions on tasks biased toward overrepresented taxa, including bacteria-archaea bigene 0.750 to 0.722 and eukaryotic retrieval 0.196 to 0.172. Pruning rebalances; it does not uniformly improve.

## gLM2: tokens for two modalities

gLM2 represents a contig as an ordered list of elements, each a coding sequence or an intergenic sequence. CDS elements are tokenised per amino acid, IGS elements per nucleotide, and two special tokens `<+>` and `<->` are prepended to each element to mark strand. The model is a transformer encoder — RoPE position encoding, SwiGLU feed-forward layers, RMS normalisation, FlashAttention 2 — trained with masked language modelling at 30% masking of both CDS and IGS tokens, cross-entropy on masked positions only, at 150M (dim 640, 10 heads, 30 layers) and 650M (dim 1280, 20 heads, 33 layers) parameters, 4,096-token context, 600k steps, 315B pretraining tokens.

Mixed modality buys two distinct things. The first is compression: translating a CDS to amino acids shortens it threefold relative to its nucleotides, so a 4,096-token window holds 9.7 ± 3.3 elements rather than one gene's worth of DNA, which is what makes multi-gene context affordable at all. The second is that intergenic sequence remains visible, so promoters, terminators, ribosome binding sites and non-coding RNAs are in the input rather than discarded by a protein-only encoding.

The strongest evidence that gLM2 uses the arrangement rather than just tolerating it is the inter-protein coevolution result. Applying the categorical Jacobian to the concatenated sequences of ModA and ModC (PDB 2ONK) recovers inter-protein contacts that match the coupling pattern a GREMLIN Potts model extracts from a multiple sequence alignment, validated against the PDB structure at an 8 Å contact threshold; ESM2-650M and Evo-1-8k-base show no inter-protein signal on the same input. The equivalent analysis over the *E. coli* K-12 MG1655 region 236,866-237,087 bp containing *aspV* recovers tRNA-Asp structural signal together with σ70 binding sites, the -35 and -10 elements and a rho-independent terminator, and over the *B. subtilis* 168 region 119,848-120,978 bp recovers contacts between the L10 leader RNA and RplL, between RplJ and RplL, and between the two Shine-Dalgarno sequences. A protein-only model cannot represent any of these because the sequences are not in its input.

```python
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWYX"      # 20 residues plus X for undetermined
NT = "ACGTN"
SPECIAL = ["<pad>", "<mask>", "<+>", "<->"]

# Amino-acid and nucleotide tokens must occupy DISJOINT id ranges: 'A' as a residue and
# 'A' as a base are different symbols, and a shared id would make the stream ambiguous.
VOCAB = SPECIAL + [f"aa:{c}" for c in AA] + [f"nt:{c}" for c in NT]
STOI = {t: i for i, t in enumerate(VOCAB)}
AA_IDS = np.array([STOI[f"aa:{c}"] for c in AA])
NT_IDS = np.array([STOI[f"nt:{c}"] for c in NT])
PAD, MASK, PLUS, MINUS = (STOI[t] for t in SPECIAL)

CDS, IGS = 0, 1


def encode_contig(elements, max_len=20_000):
    """Interleave CDS (amino acids) and IGS (nucleotides) into one token stream.

    elements: list of (kind, sequence, strand) in contig order, kind in {CDS, IGS},
    strand in {+1, -1}. Each element is prefixed with its strand token, following the
    OMG encoding. An IGS has no strand of its own; the convention here gives it the
    strand of the CDS that follows, which keeps the marker informative rather than
    constant.

    Returns token ids, a per-token modality label, and the element index per token.
    """
    ids, modality, element = [], [], []
    for e_idx, (kind, seq, strand) in enumerate(elements):
        ids.append(PLUS if strand >= 0 else MINUS)
        modality.append(kind)
        element.append(e_idx)
        table, alphabet = (AA_IDS, AA) if kind == CDS else (NT_IDS, NT)
        unknown = len(alphabet) - 1               # 'X' for protein, 'N' for nucleotide
        lut = {c: i for i, c in enumerate(alphabet)}
        body = [int(table[lut.get(c, unknown)]) for c in seq.upper()]
        ids.extend(body)
        modality.extend([kind] * len(body))
        element.extend([e_idx] * len(body))
        if len(ids) >= max_len:
            break
    return (np.array(ids[:max_len], dtype=np.int32),
            np.array(modality[:max_len], dtype=np.int8),
            np.array(element[:max_len], dtype=np.int32))


_COMP = str.maketrans("ACGTN", "TGCAN")
_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODONS = {b1 + b2 + b3: _AAS[i * 16 + j * 4 + k]
          for i, b1 in enumerate(_BASES)
          for j, b2 in enumerate(_BASES)
          for k, b3 in enumerate(_BASES)}


def revcomp(s):
    return s.translate(_COMP)[::-1]


def translate(nt):
    aa = (CODONS.get(nt[i:i + 3], "X") for i in range(0, len(nt) - 2, 3))
    return "".join(a for a in aa if a != "*")


def elements_from_calls(contig, calls, drop_edges=True):
    """Build the element list from gene calls, in the OMG preprocessing style.

    calls: (begin, end, strand) with 1-based inclusive coordinates, as pyrodigal reports
    them (Ch. 87). Edge elements go because contig ends carry gene-calling errors.
    """
    calls = sorted(calls)
    elements, cursor = [], 1
    for begin, end, strand in calls:
        if begin > cursor:
            elements.append((IGS, contig[cursor - 1:begin - 1], strand))
        nt = contig[begin - 1:end]
        elements.append((CDS, translate(nt if strand > 0 else revcomp(nt)), strand))
        cursor = end + 1
    if cursor <= len(contig):
        elements.append((IGS, contig[cursor - 1:], +1))
    if not drop_edges or not elements:
        return elements
    # One pass at each end, as the OMG rule states it. The result can still begin or end
    # with an IGS; the rule removes one element pair, it does not normalise the ends.
    if elements[0][0] == CDS:
        if calls[0][0] == 1:                      # contig begins inside a CDS
            elements = elements[1:]
    else:
        elements = elements[2:]                   # leading IGS and the CDS beside it
    if elements:
        if elements[-1][0] == CDS:
            if calls[-1][1] == len(contig):       # contig ends inside a CDS
                elements = elements[:-1]
        else:
            elements = elements[:-2]
    return elements


def mask_tokens(rng, ids, rate=0.30):
    """gLM2 masks 30% of both CDS and IGS tokens; strand markers stay visible."""
    is_marker = (ids == PLUS) | (ids == MINUS)
    choose = (rng.random(ids.shape) < rate) & ~is_marker
    return np.where(choose, MASK, ids), choose


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    contig = "".join(rng.choice(list("ACGT"), size=3000))
    calls = [(1, 300, +1), (401, 1100, -1), (1150, 2000, +1), (2100, 2700, +1)]
    raw = elements_from_calls(contig, calls, drop_edges=False)
    kept = elements_from_calls(contig, calls)
    print("raw: ", [("CDS" if k == CDS else "IGS", len(s)) for k, s, _ in raw])
    print("kept:", [("CDS" if k == CDS else "IGS", len(s)) for k, s, _ in kept])

    ids, modality, element = encode_contig(kept)
    corrupted, chosen = mask_tokens(rng, ids)
    print(f"tokens {ids.size}  CDS {int((modality == CDS).sum())}"
          f"  IGS {int((modality == IGS).sum())}  elements {int(element.max()) + 1}"
          f"  masked {chosen.mean():.1%}  vocab {len(VOCAB)}")
    nt_only = sum(len(s) * 3 if k == CDS else len(s) for k, s, _ in kept)
    print(f"nucleotide-only tokens {nt_only}, mixed-modality {ids.size}")
# raw:  [('CDS', 95), ('IGS', 100), ('CDS', 213), ('IGS', 49), ('CDS', 270), ('IGS', 99), ('CDS', 191), ('IGS', 300)]
# kept: [('IGS', 100), ('CDS', 213), ('IGS', 49), ('CDS', 270), ('IGS', 99)]
# tokens 736  CDS 485  IGS 251  elements 5  masked 33.0%  vocab 30
# nucleotide-only tokens 1697, mixed-modality 736
```

The `element` array is the piece that matters downstream. Gene-level embeddings are obtained by pooling over an element's token span, so the boundary index is the interface between the token stream and anything gene-level: per-protein representation, per-gene annotation, operon-boundary prediction.

## Nammu: state space in place of attention

The context limit is the binding constraint on mixed-modality models. A 4,096-token window covers roughly ten elements, which is an operon or a small cluster, not a contig; biosynthetic gene clusters, defence islands and prophages exceed it. Attention costs O(L²) in time and memory, so extending the window several-fold is not a matter of configuration.

Nammu replaces attention with a selective state-space recurrence, which costs O(L), and uses the headroom for a 20,000-token context — chosen because more than 95% of OMG contigs are shorter than 20 kbp, so the window covers whole contigs rather than windows of them (Azbijari et al., 2026, bioRxiv 2026.07.07.736993). The model is 167M parameters in 18 bidirectional Mamba blocks built on Mamba-1 (Gu & Dao, 2024), with input and output projections shared between the forward and reverse streams and independent SSM parameters per direction, each block summing the two streams and carrying an outer residual. The bidirectional formulation follows Caduceus (Schiff et al., 2024). Tokenisation is gLM2's, unchanged.

Training proceeds as a curriculum: 500K steps on 64M protein sequences drawn from OMG_prot50 at 15% masking, then 250K steps on 32M mixed-modality contigs at 30% masking, with AdamW at batch size 128 and a cosine schedule from 1e-3 to 1e-4 originally planned over 600K steps but stopped at 250K when training loss stopped improving. Total training was roughly 230B tokens on an NVIDIA GH200 system over about two months. The abstract states this as approximately 37% fewer training tokens than gLM2; the token counts the two papers report — about 230B for Nammu against 315B for gLM2 — work out at 27%, so the stated percentage and the stated totals do not agree, and the defensible claim is the one both papers' totals support: Nammu trained on substantially fewer tokens than the model it beats.

```python
import jax
import jax.numpy as jnp
from jax import random


def silu(x):
    return x * jax.nn.sigmoid(x)


def rms_norm(w, x, eps=1e-5):
    return w * x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)


def depthwise_causal_conv(w, b, x):
    """x: (L, D). w: (K, D). One independent length-K causal filter per channel."""
    k = w.shape[0]
    xp = jnp.pad(x, ((k - 1, 0), (0, 0)))
    idx = jnp.arange(x.shape[0])[:, None] + jnp.arange(k)[None, :]
    return jnp.einsum("lkd,kd->ld", xp[idx], w) + b


def selective_scan(delta, A, B, C, D, x):
    """Selective SSM (S6) over one sequence, by associative scan.

    delta (L, Di)  input-dependent step size, positive
    A     (Di, N)  diagonal state matrix, negative
    B, C  (L, N)   input-dependent input and output projections
    D     (Di,)    skip path
    x     (L, Di)

    h_t = exp(delta_t * A) h_{t-1} + (delta_t * B_t) x_t ;  y_t = C_t . h_t + D * x_t

    The recurrence is first-order linear, so it composes: the pair (a, b) representing
    h -> a*h + b is closed under composition, which turns the sequential scan into a
    parallel prefix scan of depth O(log L).
    """
    dA = jnp.exp(jnp.einsum("ld,dn->ldn", delta, A))
    dBx = jnp.einsum("ld,ln,ld->ldn", delta, B, x)

    def combine(left, right):
        a_l, b_l = left
        a_r, b_r = right
        return a_r * a_l, a_r * b_l + b_r

    _, h = jax.lax.associative_scan(combine, (dA, dBx))
    return jnp.einsum("ldn,ln->ld", h, C) + D * x


def stream(p, u):
    """One directional Mamba stream: causal conv, SiLU, selective SSM."""
    xc = silu(depthwise_causal_conv(p["conv_w"], p["conv_b"], u))
    dbc = xc @ p["x_proj"]
    n = p["A_log"].shape[1]
    dt_rank = dbc.shape[-1] - 2 * n
    dt, B, C = jnp.split(dbc, [dt_rank, dt_rank + n], axis=-1)
    delta = jax.nn.softplus(dt @ p["dt_proj_w"] + p["dt_proj_b"])
    return selective_scan(delta, -jnp.exp(p["A_log"]), B, C, p["D"], xc)


def bimamba_block(p, h):
    """Nammu's block: shared in/out projections, independent SSM parameters per
    direction, the two streams summed, gated, and added back as a residual."""
    x = rms_norm(p["norm"], h)
    u, z = jnp.split(x @ p["in_proj"], 2, axis=-1)
    y_f = stream(p["fwd"], u)
    y_r = jnp.flip(stream(p["rev"], jnp.flip(u, axis=0)), axis=0)
    return h + ((y_f + y_r) * silu(z)) @ p["out_proj"]


def init_stream(key, d_inner, d_state, dt_rank, d_conv, dt_min=1e-3, dt_max=1e-1):
    k1, k2, k3, k4 = random.split(key, 4)
    # Mamba's dt bias init: softplus(bias) log-uniform in [dt_min, dt_max], so effective
    # memory at initialisation spans 1/dt_max to 1/dt_min tokens. With a bias that makes
    # delta large, the state decays within a few hundred steps and a 20k context is
    # nominal only.
    dt = jnp.exp(random.uniform(k4, (d_inner,),
                                minval=jnp.log(dt_min), maxval=jnp.log(dt_max)))
    return {
        "conv_w": random.normal(k1, (d_conv, d_inner)) / d_conv,
        "conv_b": jnp.zeros(d_inner),
        "x_proj": random.normal(k2, (d_inner, dt_rank + 2 * d_state)) * d_inner ** -0.5,
        "dt_proj_w": random.normal(k3, (dt_rank, d_inner)) * dt_rank ** -0.5 * 0.1,
        "dt_proj_b": dt + jnp.log(-jnp.expm1(-dt)),        # inverse softplus
        # S4D-real initialisation: A_n = -n, so each state channel has its own timescale.
        "A_log": jnp.log(jnp.tile(jnp.arange(1, d_state + 1, dtype=jnp.float32),
                                  (d_inner, 1))),
        "D": jnp.ones(d_inner),
    }


def init_block(key, d_model, expand=2, d_state=16, d_conv=4):
    d_inner = expand * d_model
    dt_rank = max(1, d_model // 16)
    k1, k2, k3, k4 = random.split(key, 4)
    return {
        "norm": jnp.ones(d_model),
        "in_proj": random.normal(k1, (d_model, 2 * d_inner)) * d_model ** -0.5,
        "out_proj": random.normal(k2, (d_inner, d_model)) * d_inner ** -0.5,
        "fwd": init_stream(k3, d_inner, d_state, dt_rank, d_conv),
        "rev": init_stream(k4, d_inner, d_state, dt_rank, d_conv),
    }


if __name__ == "__main__":
    d_model, L = 64, 1024
    p = init_block(random.PRNGKey(0), d_model)
    h = random.normal(random.PRNGKey(1), (L, d_model)) * 0.1
    block = jax.jit(bimamba_block)
    out = block(p, h)

    # Bidirectionality: position 0 must respond to a perturbation 1023 tokens later.
    out2 = block(p, h.at[L - 1].add(5.0))
    print("out", out.shape, "| influence of last token on position 0:",
          float(jnp.abs(out2[0] - out[0]).max()))

    # The scan against the recurrence it claims to compute.
    d_i, n = 8, 4
    delta = jnp.abs(random.normal(random.PRNGKey(2), (L, d_i))) * 0.1
    A = -jnp.ones((d_i, n))
    B = random.normal(random.PRNGKey(3), (L, n))
    C = random.normal(random.PRNGKey(4), (L, n))
    Dv, x = jnp.ones(d_i), random.normal(random.PRNGKey(5), (L, d_i))
    y_scan = selective_scan(delta, A, B, C, Dv, x)
    hh, ys = jnp.zeros((d_i, n)), []
    for t in range(L):
        hh = (jnp.exp(delta[t][:, None] * A) * hh
              + (delta[t][:, None] * B[t][None, :]) * x[t][:, None])
        ys.append(hh @ C[t] + Dv * x[t])
    print("scan vs sequential loop, max abs diff:",
          float(jnp.abs(y_scan - jnp.stack(ys)).max()))
# out (1024, 64) | influence of last token on position 0: 5.513429641723633e-06
# scan vs sequential loop, max abs diff: 7.152557373046875e-07
```

The printed influence figure is the honest version of the long-context claim. The architecture permits dependence across the full 20,000 tokens at linear cost; whether the trained model carries information that far is a property of the learned `delta`, not of the architecture, and at initialisation the state decays by orders of magnitude over a thousand positions. Nammu's authors note that whether Mamba-based context-length generalisation holds for their model has not been established, and that padding tokens were not excluded from the state-space layers during training, so some of the state updates were spent on padding.

### What Nammu reports

On the CAMI II Marine dataset — contigs of at least 1 kbp with species-level assignments, 101,968 contigs spanning 246 species, 177 genera and 37 classes, ORFs called with Prodigal — Nammu outperformed gLM2-150M at all five taxonomic ranks from species to class, on top-1 accuracy, macro F1, Matthews correlation, precision and recall, with paired t-tests Holm-corrected across three seeds. Both models were evaluated the same way: k-nearest-neighbour classification (k = 10, cosine) over frozen intermediate-layer embeddings, layer 9 for Nammu and layer 15 for gLM2, on an 80/20 split. Contigs exceeding gLM2's 4,096-token window were handled by rolling windows with averaged chunk embeddings, which is the comparison's weak point: part of what is being measured is the cost of windowing a long contig, not the representation quality of the architecture.

The larger evaluation is CAMI II Strain Madness, chosen because it contains many closely related genomes. From 100 samples, 11,878,846 training and 2,969,712 held-out test contigs covering 13 genera and 382 source-genome identifiers were used; searching both partitions against the OMG contig cache for exact matches to complete predicted proteins of at least 100 amino acids or intergenic segments of at least 150 nucleotides and removing every contig with a match left an exact-feature-unmatched set of 8,680,742 training and 2,169,868 test contigs. On that set, genus-level accuracy by cosine nearest neighbour (k = 1) over L2-normalised mean-pooled layer-9 embeddings was 0.9182 against 0.8142 for Kraken2 with the 2025 Standard database, unresolved assignments counted as incorrect.

That comparison is not like for like, and the asymmetry runs in Nammu's favour: Nammu's k-nearest-neighbour classifier was fitted on 8.7 million labelled contigs from the same dataset and the same 13 genera, while Kraken2 classified against a generic reference database with no exposure to the benchmark's labels or its restricted genus set. It measures whether the embedding space separates these genera given labels, not whether the model profiles an unknown community (Ch. 84).

On functional tasks, Nammu beat gLM2-150M at KEGG Orthology prediction over 67,172 ORFs carrying KO assignments (2,080 unique KOs) from more than 3,000 deep-sea methane-seep MAGs (Han et al., *Sci. Data* 2023, 10:596), where ORFs were called with Prodigal and annotated by DIAMOND against KEGG at 90% identity and E < 1e-5. The authors state that comparisons against established annotation tools such as BLAST were not performed and remain future work, and that no protein-only baseline such as ESM-2 was included, so the experiments establish a ranking between two mixed-modality models and not a ranking against the methods a practitioner would otherwise use.

## TaxDistill: the foundation model as regulariser

TaxDistill applies a genomic foundation model to taxonomic annotation without deploying it as the classifier (Ye, Li et al., 2026, arXiv:2605.28868). The teacher is GenomeOcean — a generative genomic language model pretrained on more than 600 Gbp of metagenome-assembled sequence with byte-pair tokenisation — with a frozen backbone and a learnable classification head, at 100M and 500M scales. The student is Taxometer's lightweight MLP over a (103 + K + 1)-dimensional feature vector of tetranucleotide-frequency features, abundances across K environments and total abundance (Ch. 84, Ch. 85).

The distillation is one-way and online. Both branches carry a hierarchical taxonomic loss in which leaf probabilities come from a softmax and an internal node's probability is the sum over its descendant leaves, with the loss maximising the joint log-likelihood of every node on the assigned label path. The teacher is updated by that loss alone; the student is updated by a weighted sum of its own hierarchical loss and a KL divergence to the teacher's temperature-softened, stop-gradient distribution, with α = 0.3 and τ = 4 as the reported optimum. Low α is the point: the student leans on the teacher's distribution as the dominant supervision signal.

The motivation the paper gives is not inference cost. Upstream classifiers produce noisy pseudo-labels in complex communities, and a post-hoc corrector trained on hard pseudo-labels memorises their errors; a softened teacher distribution encodes inter-taxon relationships and acts as an instance-specific regulariser, which is the established argument for distillation under label noise. Inference cost enters as a constraint on *how* the foundation model is used rather than as the reason to use it: GenomeOcean truncates long contigs at its input limit, so the teacher loses exactly the long-range signal that distinguishes taxa, while the student's handcrafted features see the whole contig. The paper reports TaxDistill (500M) running about 110 minutes longer end to end than Taxometer on the Marine dataset and TaxDistill (100M) about 36 minutes longer, on a single RTX 5090.

Results across seven CAMI2 datasets: on Marine (N = 216,508) with MMseqs2 as the upstream classifier, F1 went from 0.743 raw to 0.847 under Taxometer to 0.864 under TaxDistill; on Gastrointestinal, MMseqs2's F1 went from 0.763 to 0.941. On Rhizosphere with Kraken2 upstream, TaxDistill gained roughly 2.6% F1 and about 8% precision over Taxometer at comparable recall by reassigning uncertain predictions to unclassified. Across 21 scenarios spanning five human microbiome datasets, Rhizosphere, Marine and three classifiers, TaxDistill beat the Taxometer variant using GenomeOcean embeddings as replacement features in 19. The teacher used directly as a classifier is much worse than the distilled student: on Marine, GenomeOcean (500M) with a fine-tuned head reached F1 0.7203 against TaxDistill's 0.8660, and on Urogenital 0.7326 against 0.9103. A better student than its teacher is the expected outcome when the teacher is truncating its input and the student is not.

The method's stated scope is narrow and worth repeating: it recalibrates annotations for reference-supported taxa and is not a route to de novo discovery of unknown organisms, and it inherits the biases of GenomeOcean, of the reference databases and of the upstream classifier.

## Evaluating these models

Taxonomic classification is the benchmark these models are most often scored on and the one most exposed to leakage. Pretraining corpora are drawn from IMG, MGnify and the public assemblies, and CAMI datasets are simulated from reference genomes drawn from the same public space, so a taxon in the evaluation set is frequently represented in pretraining — not necessarily as the same contig, but as a close relative. A random contig-level train/test split inside one dataset leaves relatives on both sides by construction. The leakage audits for genomic benchmarks are stated precisely in Ch. 14, which is the citation for the magnitude of the effect; the specific requirement here is that a taxonomic benchmark be held out at the clade level, not the contig level, and that a no-model baseline be reported.

Nammu's Strain Madness evaluation does more than most: the exact-feature-match removal against the OMG cache is a real control and a reproducible one. It is also exact-match only, so it removes identical proteins and intergenic segments and leaves every relative in place, which is the effect that actually matters. For the Marine benchmark the authors state the limitation themselves — the comparison evaluated held-out contigs from genomes closely related to the training set, not generalisation to phylogenetically distant or previously unseen organisms — and that is the correct reading of the result.

What a mixed-modality model is credited with is a separate question from whether it earns the credit. Tomar re-ran the 12 protein and genomic language models of the BacBench benchmark against a baseline that uses nothing but strand and intergenic distance: the untuned rule `1[same strand] · exp(-gap/500)`, zero above 500 bp, with constants taken from Bacformer's own operon formula (Tomar, alphaXiv preprint `2612.distance-rule-genomic-language-models-operon-prediction`). On long-read operon maps covering 21,639 adjacent gene pairs in five strains, the rule reached 0.826 mean AUROC while the best model reached 0.776; gLM2 scored 0.728, below strand alone at 0.738. Holding position fixed by comparing pairs only within strata sharing strand state and one of 17 gap bins, every model scored between 0.414 and 0.511, gLM2 at 0.417 with a 95% interval of [0.405, 0.432]. On zero-shot protein-protein interaction prediction over 16,410,869 STRING v12 pairs across 53 genomes, the rule reached 0.669 AUROC and 0.402 AUPRC while gLM2 reached 0.540 and 0.197, and within position strata gLM2 sat at chance (0.510) and added nothing to a fitted position model (-0.0002, 95% CI [-0.0015, +0.0010]). Five of the six re-run models retained signal beyond position; gLM2 did not. The STRING labels are themselves partly built from genome organisation — removing the neighbourhood, fusion and co-occurrence channels drops 38.6% of positives below the positive threshold — so a model that encodes gene order can score on these labels by recovering position. Tomar notes the complementary caveat, that pretraining-corpus overlap with the test genomes was not checked and would favour the models.

The implication is specific. Gene adjacency and intergenic distance are in a mixed-modality model's input by construction, and operon and interaction benchmarks are substantially predictable from those two quantities alone, so a score on them is not evidence that the model learned operon structure until the position baseline is subtracted. Nammu's operon-boundary and EC-subclass results come from OperonDB; the same analysis found the BacBench OperonDB protocol impure — 25.9% of its negative windows lie entirely inside a known operon — and reported the models at 0.500-0.648 where the position rule reached 0.755 under that protocol. No position baseline accompanies Nammu's operon numbers.

## What these models have not displaced

For a protein in a well-characterised family, a profile HMM remains the better tool. HMMER against Pfam gives a calibrated E-value, a domain architecture, an explicit statement of which positions matched, and a cost of milliseconds per sequence against a database that fits in memory (Ch. 21, Ch. 22). A foundation model gives an embedding whose nearest neighbour must then be interpreted, with no calibrated significance and an inference cost per sequence orders of magnitude higher. Across the billions of sequences that community annotation runs over (Ch. 87), that difference decides what is feasible, which is why TaxDistill puts the foundation model in the training loop and a 103-feature MLP in the inference loop.

The case for these models is the part of the space where homology transfer has nothing to transfer: the roughly 30% of metagenomic genes with no functional assignment, the families with no characterised member, and the questions that are not about a single sequence at all — whether two genes are co-transcribed, whether two proteins interact, where a cluster begins and ends. That case is argued, not yet settled. The evidence that the models represent genomic arrangement is strongest where it is mechanistic rather than benchmark-shaped: gLM2's categorical Jacobian recovering inter-protein contacts validated against a solved structure, and recovering σ70 binding sites and terminators in intergenic DNA, are results that no position baseline explains and no protein-only model reproduces.
