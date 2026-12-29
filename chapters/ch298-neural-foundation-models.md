# Chapter 298 - Neural Foundation Models

- [Making sessions commensurable](#making-sessions-commensurable)
- [Pretraining objectives](#pretraining-objectives)
- [Encoding models as foundation models](#encoding-models-as-foundation-models)
- [Brain-wide prediction and the benchmark question](#brain-wide-prediction-and-the-benchmark-question)

A neural recording has no fixed input schema. Every session samples a different set of neurons, in different numbers, at different depths, in a different animal, with no correspondence between a unit in one session and any unit in another. A model trained on one session has therefore learned a mapping whose input dimension is meaningless elsewhere. Pooling data across sessions, animals and species is the central architectural problem, and it is upstream of every claim about pretraining.

## Making sessions commensurable

Three strategies exist, and they differ in what they assume is shared.

**Session-specific input layers ("stitching")** keep a shared backbone and learn a per-session linear map from that session's units into a common space. This is the approach of the Neural Data Transformer family and its stitched variants. It works, but a new session requires fitting a new input layer, so the model is not zero-shot on unseen recordings, and each session's map is estimated from that session's data alone.

**Unit embeddings** give every neuron a learned vector and treat the population as a set rather than a vector, so population size is not part of the architecture. A new session then needs only new unit embeddings, which can be fitted with far less data than a full model.

**Per-spike tokenization** goes further. **POYO** (Azabou, Arora, Ganesh, Mao, Nachimuthu, Mendelson, Richards, Perich, Lajoie and Dyer, *A Unified, Scalable Framework for Neural Population Decoding*, NeurIPS 2023, arXiv:2310.16046) represents each individual spike as a token carrying a unit embedding and a timestamp, compresses the resulting variable-length sequence through cross-attention into a fixed set of latent tokens with a PerceiverIO backbone, and reads out behaviour by querying with output tokens at the requested times. Because the sequence is a set of spike events, the model is indifferent to how many units a session has, and adaptation to a new session reduces to learning that session's unit embeddings while the backbone stays frozen. The pretraining corpus was 158 sessions from 7 nonhuman primates, 27,373 units and over 100 hours of recording.

The cost of unit embeddings is that each session is still partly an out-of-distribution input: the embedding table has no entry for a neuron it has never seen, and whatever is learned about that neuron comes from the adaptation data, not from pretraining. This is why tokenization schemes that attach meaning to a unit independent of its session — inter-spike-interval statistics, waveform features, co-firing structure — matter, and why they perform differently on different downstream tasks.

```python
import jax
import jax.numpy as jnp
from flax import linen as nn


def rotary(x, t, base=10_000.0):
    """Rotary position encoding on continuous timestamps (seconds).

    Spike tokens carry real-valued times, not integer positions, so the
    standard integer RoPE table does not apply; evaluating the sinusoid at
    the actual timestamp keeps relative-time attention exact.
    """
    d = x.shape[-1]
    inv = base ** (-jnp.arange(0, d, 2) / d)
    ang = t[..., None] * inv
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(x.shape)


class SpikeTokenEncoder(nn.Module):
    """POYO-style encoder: per-spike tokens -> fixed latent set.

    Session adaptation fits only `unit_embed` for the new units; the latent
    tokens and the cross-attention weights are shared across all sessions,
    which is what makes population size irrelevant to the architecture.
    """
    n_units: int
    n_latents: int = 128
    d_model: int = 128
    n_heads: int = 8

    @nn.compact
    def __call__(self, unit_ids, spike_times, query_times):
        # unit_ids, spike_times: (batch, n_spikes); query_times: (batch, n_out)
        tok = nn.Embed(self.n_units, self.d_model, name="unit_embed")(unit_ids)
        tok = rotary(tok, spike_times)

        latents = self.param("latents", nn.initializers.normal(0.02),
                             (self.n_latents, self.d_model))
        z = jnp.broadcast_to(latents, (tok.shape[0], *latents.shape))

        z = z + nn.MultiHeadDotProductAttention(num_heads=self.n_heads)(
            inputs_q=nn.LayerNorm()(z), inputs_k=nn.LayerNorm()(tok))
        for _ in range(4):
            h = nn.LayerNorm()(z)
            z = z + nn.MultiHeadDotProductAttention(num_heads=self.n_heads)(h, h)
            z = z + nn.Dense(self.d_model)(nn.gelu(nn.Dense(4 * self.d_model)(nn.LayerNorm()(z))))

        q = rotary(jnp.zeros((*query_times.shape, self.d_model)) +
                   self.param("query", nn.initializers.normal(0.02), (self.d_model,)),
                   query_times)
        out = nn.MultiHeadDotProductAttention(num_heads=self.n_heads)(
            inputs_q=nn.LayerNorm()(q), inputs_k=nn.LayerNorm()(z))
        return nn.Dense(2)(out)          # e.g. cursor velocity
```

## Pretraining objectives

Two families dominate, and the choice determines what transfers.

**Task-suite supervised** pretraining trains directly on behavioural decoding across many sessions. POYO and its successor POYO+ are of this kind, as is POSSM. The resulting representation is aligned with behaviour by construction.

**Task-suite unsupervised** pretraining masks and reconstructs neural activity. NDT masks time points; MtM masks along the neuron axis for most training steps, which aligns it with **co-smoothing** — prediction of held-out neurons from simultaneously recorded ones, the metric introduced by the Neural Latents Benchmark precisely because reconstructing the neurons a model was fitted on measures nothing.

## Encoding models as foundation models

A separate line models stimulus-to-activity rather than activity-to-behaviour, and in mouse visual cortex it has produced the clearest demonstration of transfer. Wang, Fahey, Ding, Papadopoulos, Ponder, Weis, Chang, Muhammad, Patel, Ding, Tran, Fu, Schneider-Mizell, Reid, Collman, da Costa, Franke, Ecker, Reimer, Pitkow, Sinz and Tolias (*Nature* 640:470–477, 2025) trained on responses from ~135,000 neurons in 14 awake behaving mice, with a foundation cohort of 8 mice, ~66,000 neurons, 6 visual areas and more than 900 minutes of natural-video responses.

The architecture separates what is shared from what is animal-specific, which is the whole point. A **perspective** module ray-traces the monitor through eye-tracking to recover what the mouse actually saw (Ch. 558); a **modulation** module is a small LSTM mapping locomotion and pupil diameter to a behavioural state; the **core** — a three-block 3D DenseNet followed by an LSTM — holds most of the capacity; the **readout** is a linear combination of core features at each neuron's receptive-field location. All four are trained end-to-end for a single-animal model. For transfer, the core is frozen and only perspective, modulation and readout are refitted to the new mouse.

The results are the strongest available evidence that a shared visual core exists. On natural video, single-animal models needed more than 60 minutes of training data to reach a median CC<sub>norm</sub> of 0.65, while frozen-core foundation models needed under 30; on MICrONS data, single-animal models reached median CC<sub>norm</sub> 0.48–0.65 against 0.58–0.76 for foundation models, and the gain over the previous best dynamic V1 model was a 25–46% increase in CC<sub>norm</sub>. Out-of-domain generalization is the more interesting claim: trained only on natural video, the models predicted responses to drifting Gabors, flashing Gaussian dots, directional pink noise, random dot kinematograms and static natural images, exceeding median CC<sub>norm</sub> 0.55 on drifting Gabors from 16 minutes of natural-video adaptation where single-animal models needed over an hour. For strongly orientation-tuned neurons (in-silico OSI > 0.5) the median difference between in-silico and in-vivo preferred orientation was 4°, rising to 7° at OSI > 0.3. Ablations put the perspective module at 2.3% of performance, modulation at 2.8%, 3D versus 2D convolutions at 0.88%, and a Poisson likelihood at 9.6% over MSE — the loss function mattering more than most architectural choices.

The link back to structure comes from the readout weights. Treated as a **functional barcode** per neuron, they predicted which pairs of neurons in the co-registered MICrONS EM volume are synaptically connected beyond what axon–dendrite proximity explains, and predicted visual area at 68% balanced accuracy (chance 25%) and excitatory cell type at 32% (chance 9%). Cell-type prediction barely above a quarter of the way from chance is the honest reading: functional response properties carry area information and much weaker subclass information, consistent with the morphological typing ceiling in Ch. 296.

## Brain-wide prediction and the benchmark question

Scaling to many animals across many regions requires a dataset with a fixed task and standardized processing. The International Brain Laboratory Brainwide Map supplies it: spike-sorted recordings spanning 276 brain regions from 139 mice performing the same sensory-guided decision task, with session-, probe- and unit-level quality control, amounting to over 800,000 neuron-hours.

**BrainWideBench** (Andre, Mahato, Arora, Balaji, Lachi, Krishna, Xiao, Zhang, Mao, Ma, Yu, the International Brain Laboratory et al., Pennsylvania and Columbia, arXiv:2609.22064) uses it to ask whether any pretrained model generalizes along more than one axis at once. 126 mice are used for pretraining and 13 are held out, across three suites: behavioural and stimulus decoding (TS1), masked and future activity prediction (TS2), and zero-shot brain-region classification from neuron-level representations (TS3).

The headline result is that pretraining helps and that the help is objective-specific. Pretraining improved every model over its matched single-session baseline — POYO's average rank across TS1 tasks went from 4.80 to 2.53 as POYO+, NDT's from 6.80 to 3.58 as NDT-Stitch — and behaviourally supervised models (POYO+, POSSM) led TS1. On TS2, NDT-Stitch was strongest at forecasting and MtM at co-smoothing, matching their masking strategies. On TS3 the ordering inverts: methods that explicitly learn stable neuron-level representations across animals (NuCLR, macro-F1 0.654 with a multi-unit linear probe; NEMO, 0.605 with an MLP probe) substantially beat POYO+, POSSM, NDT-Stitch and MtM, whose objectives do not encourage anatomical structure. Among those four, masked prediction preserved more region information than behavioural decoding. No model led all three suites, and most were built to address only one.

Two cautions belong with any report of these numbers. The absolute values on TS2 are low — the best D<sup>2</sup> figures for co-smoothing and forecasting sit between roughly 0.10 and 0.19, meaning under a fifth of the deviance in held-out activity is explained — so "pretraining improves forecasting" is a statement about relative ordering, not about predictive adequacy. And the comparison between a pretrained model and a single-session baseline is only informative if the baseline was tuned as hard; recurrent and convolutional single-session models remained competitive on high-signal variables such as licking and whisker motion, which is what one would expect if much of the decoding signal is coarse.

What counts as generalization, then, has three defensible operational definitions, and they do not coincide: prediction of held-out *neurons* in a session the model was fitted on (co-smoothing); prediction in a session or animal the model never saw, with only unit embeddings or a readout refitted (the Wang et al. frozen-core protocol, and POYO's few-shot setting); and prediction of a property the pretraining objective never mentioned (brain region, cell type, or responses to a stimulus class absent from training). The third is the only one that tests whether a representation is general rather than merely reusable, and it is the one on which current models separate most sharply by objective.
