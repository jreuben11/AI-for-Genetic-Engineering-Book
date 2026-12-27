# Chapter 477 - Interpretability for Biology

- [Attribution on sequence](#attribution-on-sequence)
- [From attribution to motifs](#from-attribution-to-motifs)
- [Sparse autoencoders and feature dictionaries](#sparse-autoencoders-and-feature-dictionaries)
- [Probing representations for known biology](#probing-representations-for-known-biology)
- [Interpretability as validation versus discovery](#interpretability-as-validation-versus-discovery)
- [What to report](#what-to-report)

Interpretability in this field has a sharper purpose than in most: biology has a pre-existing vocabulary of mechanisms — motifs, domains, pathways, complexes — so a model's internal structure can be compared against known biology rather than merely described. That comparison is the field's distinctive interpretability method, and it serves two separable goals: *validating* that a model learned signal rather than artefact, and *discovering* mechanism the model found and nobody had catalogued. The first is routine and achievable; the second is rare and requires experimental confirmation.

## Attribution on sequence

**In-silico mutagenesis.** Substitute every position with every alternative base or residue and record the change in prediction. Exact for the model, model-agnostic, and O(L × |alphabet|) forward passes — trivial for a 30-mer (Ch. 419), expensive for a 100 kb regulatory window.

**Gradient-based methods.** Saliency (∂output/∂input) is cheapest and suffers from gradient saturation: once a motif is fully present, the gradient is near zero although the feature is essential. **DeepLIFT** and **integrated gradients** fix this by attributing relative to a reference, which for sequence should be a dinucleotide-shuffled version of the input rather than an all-zero input — a zero reference is not a sequence and attributions against it are not interpretable. **DeepSHAP** combines DeepLIFT with Shapley-value weighting over multiple references, which is the standard for regulatory models.

The reference choice is the decision that most affects the result and is most often left at a default.

```python
import jax, jax.numpy as jnp, numpy as np

def dinuc_shuffle(seq: str, rng=None, n: int = 20):
    """Dinucleotide-preserving shuffles: the correct reference for DNA.

    Preserves composition and dinucleotide frequency, which is what a GC- or
    CpG-sensitive model keys on, so attributions are against 'sequence with
    the same composition' rather than against 'nothing'.
    """
    rng = rng or np.random.default_rng(0)
    out = []
    for _ in range(n):
        # Altschul-Erickson style: Eulerian path over the dinucleotide graph.
        edges = {}
        for a, b in zip(seq, seq[1:]):
            edges.setdefault(a, []).append(b)
        for k in edges:
            rng.shuffle(edges[k])
        cur, res = seq[0], [seq[0]]
        try:
            for _ in range(len(seq) - 1):
                nxt = edges[cur].pop()
                res.append(nxt); cur = nxt
            out.append("".join(res))
        except (KeyError, IndexError):
            out.append("".join(rng.permutation(list(seq))))
    return out

def integrated_gradients(apply_fn, params, x, references, steps=50):
    """IG averaged over dinucleotide-shuffled references.

    x, references: one-hot (L, 4). Averaging over several references is what
    makes the attribution a property of the sequence rather than of one
    arbitrary baseline.
    """
    grad_fn = jax.grad(lambda z: apply_fn(params, z[None]).squeeze())
    total = jnp.zeros_like(x)
    for ref in references:
        alphas = jnp.linspace(0.0, 1.0, steps)
        g = sum(grad_fn(ref + a * (x - ref)) for a in alphas) / steps
        total = total + (x - ref) * g
    return total / len(references)
```

## From attribution to motifs

An attribution map is per-position; biology's unit is a motif. Converting one to the other is what makes attribution usable.

**TF-MoDISco** clusters high-attribution subsequences ("seqlets") across many examples into recurring patterns, aggregating them into position-frequency matrices. It is the standard method and the step that turns per-example noise into a model-wide motif vocabulary.

**Tomtom** matches discovered motifs against a reference database — **JASPAR**, HOCOMOCO, CIS-BP — reporting significance of the match. A discovered motif that matches a known transcription factor's motif is validation; one that matches nothing is either a discovery or an artefact, and the two are distinguished only experimentally.

```python
def modisco_to_known(discovered_pfms, jaspar_db, tomtom_fn, q_threshold=0.05):
    """Match learned motifs to a reference database and partition the results.

    The partition is the useful output: matched motifs validate the model,
    unmatched ones are candidates that require experimental follow-up, and
    low-complexity ones are artefacts.
    """
    import numpy as np
    matched, novel, artefact = [], [], []
    for pfm in discovered_pfms:
        ic = float(np.sum(pfm * np.log2(np.maximum(pfm, 1e-9) / 0.25)))
        if ic < 6.0 or _is_low_complexity(pfm):
            artefact.append({"pfm": pfm, "info_content": ic}); continue
        hits = [h for h in tomtom_fn(pfm, jaspar_db) if h["q_value"] <= q_threshold]
        (matched if hits else novel).append(
            {"pfm": pfm, "info_content": ic, "hits": hits[:5]})
    return {"matched": matched, "novel": novel, "artefact": artefact,
            "validation_rate": len(matched) / max(len(discovered_pfms), 1)}

def _is_low_complexity(pfm, max_single_base_frac=0.8):
    """Homopolymer and simple-repeat filters: the commonest attribution artefact."""
    import numpy as np
    return bool((pfm.max(axis=1) > max_single_base_frac).mean() > 0.7)
```

The `validation_rate` is the diagnostic. A regulatory model whose discovered motifs largely match known transcription-factor motifs has learned regulatory grammar; one whose motifs are mostly low-complexity has learned composition, which is the confound the leakage audits identified (Ch. 14's finding that GC-matched negatives change performance by 0.14 to 0.31 AUROC).

## Sparse autoencoders and feature dictionaries

A model's internal activations are polysemantic: one unit responds to several unrelated things, because the model packs more features than it has dimensions. A sparse autoencoder trained on the activations learns an overcomplete dictionary with a sparsity penalty, decomposing each activation into a few active features that are more often monosemantic.

Applied to biological models the method is young and the evaluation question is the one that matters: a dictionary is useful only if its features correspond to something — a motif, a pathway, a cell state — and establishing that correspondence requires the same matching-to-known-biology step as motif discovery. A dictionary of 16,384 features of which a handful are interpretable is a result about those few.

```python
import jax.numpy as jnp, flax.linen as nn

class SparseAutoencoder(nn.Module):
    """Overcomplete dictionary over model activations."""
    d_hidden: int

    @nn.compact
    def __call__(self, x):
        pre = nn.Dense(self.d_hidden, use_bias=True)(x - self.param(
            "b_dec", nn.initializers.zeros, (x.shape[-1],)))
        f = nn.relu(pre)
        recon = nn.Dense(x.shape[-1], use_bias=False)(f) + self.variables[
            "params"]["b_dec"]
        return recon, f

def sae_loss(recon, f, x, l1=3e-4):
    return jnp.mean((recon - x) ** 2) + l1 * jnp.mean(jnp.abs(f).sum(-1))

def feature_annotation(f_activations, metadata, min_cells=50):
    """Annotate dictionary features by what they fire on.

    A feature is interpretable when its top-activating inputs share a property
    recorded in metadata: a cell type, a motif, a pathway. Reporting the
    fraction of features that pass this test is the dictionary's real score.
    """
    import numpy as np
    out = []
    for j in range(f_activations.shape[1]):
        top = np.argsort(-f_activations[:, j])[:min_cells]
        if f_activations[top, j].min() <= 0:
            continue
        enrich = {k: float(np.mean(v[top]) / (np.mean(v) + 1e-9))
                  for k, v in metadata.items()}
        best = max(enrich, key=enrich.get)
        out.append({"feature": j, "top_property": best,
                    "enrichment": enrich[best],
                    "interpretable": enrich[best] > 3.0})
    return {"features": out,
            "interpretable_fraction": float(np.mean([o["interpretable"] for o in out]))}
```

## Probing representations for known biology

A linear probe fitted from a frozen representation to a known biological label — gene function, cell type, subcellular localization, pathway membership — tests whether the information is *present and linearly accessible*. Three cautions.

The probe's accuracy depends on the probe, so a strong probe can extract information a downstream task cannot use; reporting both a linear probe and a nonlinear one bounds this. The comparison that matters is against a baseline representation (one-hot, *k*-mer, PCA — Ch. 473), because a probe on raw features often does nearly as well. And probing is correlational: a representation encoding cell type does not mean the model *uses* cell type, which is what attribution answers.

The finding from Ch. 437 applies here directly: evaluating single-cell foundation models as frozen feature extractors shows that useful depth is task-dependent and final-layer embeddings are not the right default, so a probing study that reads only the final layer understates the model.

## Interpretability as validation versus discovery

The distinction decides what evidence is required.

**Validation** asks whether the model learned real signal. The evidence is correspondence with known biology — motifs matching JASPAR, attributions concentrating on known functional positions, probes recovering known annotations — and it is achievable, cheap and should be standard practice. Attribution-based diagnostics for single-cell foundation models exist for exactly this purpose: predictive performance alone does not reveal whether decisions rest on biologically meaningful genes.

**Discovery** asks whether the model found mechanism nobody knew. The evidence is an experiment. An unmatched motif, a novel feature, an unexpected attribution is a hypothesis with a prior set by the model's validation rate, and the literature contains more claimed discoveries than confirmed ones because the step from hypothesis to confirmation is a wet-lab project.

A specific trap: a model trained on data that encode a confound will attribute to the confound, and the attribution will look like a discovery. Gene position predicting operon membership (Ch. 14) is the clearest case — a model attending to position is reporting genome layout, and an attribution analysis would show it attending to something real and uninteresting.

## What to report

For a model whose interpretability is claimed: the attribution method with its reference distribution; the motif-discovery and database-matching results with the matched, novel and artefact partition; the probing results against a baseline representation and across layers; and, for any claimed discovery, the experiment that would confirm it and whether it was done. Interpretability without the matching step is description; with it, it is evidence.
