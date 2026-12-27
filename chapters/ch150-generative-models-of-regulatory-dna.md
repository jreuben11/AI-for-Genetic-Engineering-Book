# Chapter 150 - Generative Models of Regulatory DNA

- [Generation versus optimisation](#generation-versus-optimisation)
- [DNA-Diffusion](#dna-diffusion)
- [Autoregressive generation and language-model conditioning](#autoregressive-generation-and-language-model-conditioning)
- [Reinforcement learning and constrained RL](#reinforcement-learning-and-constrained-rl)
- [Tunable activity with score-entropy discrete diffusion](#tunable-activity-with-score-entropy-discrete-diffusion)
- [Evaluating a generative model](#evaluating-a-generative-model)

## Generation versus optimisation

The methods of Ch. 149 optimise a sequence against an oracle starting from random or natural sequence. A generative model instead learns a distribution over regulatory DNA and samples from it, optionally conditioned on cell type or activity.

The difference matters in three ways. An optimiser's output is whatever maximises the oracle, which is frequently off-distribution; a generative model samples from a learned distribution and stays on it by construction (Ch. 143). An optimiser produces one sequence per run and diversity must be engineered; a generative model produces a distribution and diversity is the default. And an optimiser requires a differentiable or queryable oracle at every step, whereas a conditional generative model has internalised the mapping and samples in one pass.

The cost is that a generative model can only produce what its training distribution contains. For CRE design this is a real limit, since the whole point of the condensed-grammar results (Ch. 149) is that natural enhancers are not optimally packed.

## DNA-Diffusion

DNA-Diffusion (bioRxiv 2024.02.01.578352) is a conditional DDPM over 200 bp sequences centred on the summits of cell-type-specific DNase hypersensitive sites. Sequence is encoded in a one-hot-like format with nucleotide values in $[-1, 1]$ so that zero-centred Gaussian noise can be added — a continuous relaxation of a discrete space, which is the approach the discrete formulations of Ch. 139 were developed to replace. The backbone is a denoising U-Net with two embedding layers, one for the cell-type label and one for the timestep; generation denoises a noisy matrix over 50 steps. A single model is trained across cell types with the label supplied as a categorical class embedding, so no external classifier or guidance model is needed.

Training used the Meuleman DHS index (Meuleman et al., *Nature* 2020; 733 biosamples, 438 cell and tissue types) restricted to GM12878, K562 and HepG2, with chromosome 1 held out for test and chromosome 2 for validation.

Its evaluation is the most careful in this literature and the template for Ch. 154:

**Memorisation.** BLAT alignment of generated sequences against training sequences gave mean alignment length 23.4 bp, against 48.8 bp for endogenous test sequences; only 111 of 300,000 generated sequences had more than 40 bp overlap with the training set. Checking novelty by alignment rather than by model likelihood is the correct method, since a memorised sequence has high likelihood by construction (Ch. 122).

**Motif composition.** MOODS scanning with JASPAR matrices gave a Jensen-Shannon divergence of 0.101 between generated and endogenous test motif distributions, against 0.048 between endogenous train and test. Reporting the train-versus-test divergence as the floor is what makes 0.101 interpretable: the generated distribution is about twice as far from the test distribution as the test distribution is from the training distribution. Cell-type-specific motifs (HNF4A, IRF1, GATA1-TAL1) were enriched as expected.

**Independent oracles.** ChromBPNet ATAC models per cell type predicted accessibility, and fine-tuned Enformer models predicted MPRA activity across five cell lines plus DNase and CAGE signal at GATA1, HNF4A and CD19. Generated sequences generally showed the expected cell-type-specific pattern.

**No experimental validation.** All evaluation is in silico, which the authors state plainly. Given that the oracles are models trained on the same genomic data as the generator's training set, this is the circularity of Ch. 154 in full: a generated sequence agreeing with ChromBPNet and Enformer establishes that three models trained on overlapping data agree.

## Autoregressive generation and language-model conditioning

Autoregressive gLMs (Ch. 119) generate regulatory DNA by sampling, with conditioning supplied as a prefix or by fine-tuning on labelled sequences. Controllable DNA sequence design with language models (arXiv:2507.19523) conditions generation on biological properties directly, and few-shot regulatory sequence design (bioRxiv 10.64898/2026.10.28.762639) exploits in-context learning: supplying a handful of measured sequence-activity examples in the prompt steers generation without fine-tuning, which is the cheapest conditioning mechanism available when only a few hundred measurements exist.

Diffusion adaptation of a pretrained genomic foundation model (DAPE-PD, bioRxiv 10.64898/2026.10.24.761598) converts an existing gLM into a conditional generator for regulatory DNA, inheriting the evolutionary prior rather than learning sequence plausibility from a narrow MPRA corpus. GENECraft (bioRxiv 10.64898/2026.11.16.767190) reconciles the two paradigms explicitly: gLMs capture evolutionary syntax without guaranteeing targeted activity, sequence-to-function models guarantee activity without guaranteeing plausibility, and a function- and prior-constrained discrete dynamical system imposes both.

That tension is the central design question of this chapter. Optimising activity alone produces implausible sequence; sampling plausibility alone produces inactive sequence; every effective method combines a plausibility term from a generative model with an activity term from an oracle, and the methods differ mainly in how the two are combined.

## Reinforcement learning and constrained RL

RL treats generation as a policy and oracle-predicted fitness as a reward, which allows non-differentiable oracles and multi-objective rewards.

**Ctrl-DNA** (arXiv:2505.20578) formulates cell-type-specific regulatory DNA design as constrained optimisation and applies RL to autoregressive genomic language models, maximising predicted activity in the target cell type while limiting off-target activity, with a penalty keeping the tuned policy near the pretrained model. Training alternates generating a batch, scoring it with activity predictors across cell types, computing rewards, and updating the policy. Reported results are that it outperforms existing generative and RL approaches on human promoters and enhancers, reaches state-of-the-art cell-type specificity, and produces sequences containing cell-type-specific transcription factor binding sites; the published summary reports these qualitatively rather than with figures.

The KL-to-pretrained penalty is the mechanism that prevents the reward hacking that unconstrained RL against a sequence-to-function oracle reliably produces, and it is the same device used in language-model RLHF and in the steering methods of Ch. 143. Constraining off-target activity rather than folding it into a weighted sum is the better formulation for this problem: a weighted sum permits trading away specificity for activity, while a constraint does not.

Related approaches include RL for regulatory sequence design on CRE fitness directly (arXiv:2503.07981), and guided discrete diffusion for cell-type-specific regulatory DNA (arXiv:2604.20488), which applies the guidance machinery of Ch. 139 in the discrete space where it belongs rather than through a continuous relaxation.

## Tunable activity with score-entropy discrete diffusion

Designing for a *specified* activity level rather than for maximal activity is the requirement most gene-therapy applications actually have — a transgene expressed too highly is as much a failure as one expressed too little. Score-entropy discrete diffusion (Ch. 139) supports this by conditioning on a target activity value, with the forward process a continuous-time Markov chain over the discrete alphabet and no relaxation to a continuous space.

```python
import numpy as np

def discrete_diffusion_sample(score_model, length, target_activity, n_steps=128,
                              alphabet=4, rng=np.random.default_rng(0)):
    """Reverse process for an absorbing-state discrete diffusion over DNA.
    State `alphabet` is the mask token; the reverse process unmasks positions,
    with the model conditioned on the target activity value at every step."""
    x = np.full(length, alphabet, dtype=np.int64)           # fully masked
    schedule = np.linspace(1.0, 0.0, n_steps + 1)
    for i in range(n_steps):
        t, t_next = schedule[i], schedule[i + 1]
        masked = np.flatnonzero(x == alphabet)
        if masked.size == 0:
            break
        # Expected number of positions to reveal at this step.
        k = max(1, int(round(masked.size * (t - t_next) / max(t, 1e-6))))
        logits = score_model(x, t, target_activity)          # (length, alphabet)
        conf = logits[masked].max(axis=-1)
        reveal = masked[np.argsort(-conf)[:k]]               # most confident first
        for p in reveal:
            prob = np.exp(logits[p] - logits[p].max()); prob /= prob.sum()
            x[p] = rng.choice(alphabet, p=prob)
        x = x.astype(np.int64)
    x[x == alphabet] = rng.integers(0, alphabet, (x == alphabet).sum())
    return "".join("ACGT"[i] for i in x)
```

Revealing the most confident positions first is the standard confidence-based schedule and matters more than the step count: committing uncertain positions early forces the rest of the sequence to accommodate a poor choice.

## Evaluating a generative model

Four properties, none of which substitutes for another:

| Property | Measure |
|---|---|
| Plausibility | Motif-distribution divergence against held-out natural sequence, with the train-test divergence as the floor |
| Novelty | Alignment to the training corpus (BLAT/BLAST), not model likelihood |
| Activity | Independent oracle prediction, ideally from a different architecture and training set |
| Diversity | Pairwise identity and motif-composition entropy within the generated set |

A model scoring well on activity and poorly on novelty has memorised; well on plausibility and poorly on activity has learned the background distribution rather than the functional one; well on everything in silico and untested in vitro has established agreement among models (Ch. 154).
