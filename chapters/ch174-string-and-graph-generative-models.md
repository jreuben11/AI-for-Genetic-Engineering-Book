# Chapter 174 - String and Graph Generative Models

- [Autoregressive SMILES models](#autoregressive-smiles-models)
  - [Conditioning](#conditioning)
  - [Transfer learning and the REINVENT recipe](#transfer-learning-and-the-reinvent-recipe)
- [Variational autoencoders and latent-space optimization](#variational-autoencoders-and-latent-space-optimization)
- [Autoregressive graph generation](#autoregressive-graph-generation)
- [GFlowNets](#gflownets)
- [Genetic algorithms, and why they are the baseline](#genetic-algorithms-and-why-they-are-the-baseline)
- [Choosing among them](#choosing-among-them)

Two-dimensional generative models operate on SMILES strings or molecular graphs and produce a connectivity, leaving conformation to a separate step (Ch. 160). They are older than the 3D methods of Ch. 175, simpler, faster by orders of magnitude, and — on the oracle-budget benchmarks that matter — not clearly worse.

## Autoregressive SMILES models

A SMILES string is a token sequence, so a language model generates molecules:

$$p_\theta(s) = \prod_{t=1}^{T} p_\theta(s_t \mid s_{<t}).$$

Trained by teacher forcing on a corpus (ChEMBL, ZINC, PubChem), sampled left-to-right with temperature or nucleus sampling. The architecture went RNN → LSTM → transformer with no change in the formulation.

The model must learn ring-closure bookkeeping and valence arithmetic as a side task, which it does imperfectly: character-level RNNs on ChEMBL reach 95–98% validity after adequate training, transformers slightly higher. Grammar-constrained decoding, or SELFIES, forces validity at the representation level, with the caveats of Ch. 155.

```python
import jax, jax.numpy as jnp
from flax import linen as nn

class SmilesLM(nn.Module):
    vocab: int
    d_model: int = 512
    n_layer: int = 8
    n_head: int = 8

    @nn.compact
    def __call__(self, tokens, train: bool = True):
        x = nn.Embed(self.vocab, self.d_model)(tokens)
        T = tokens.shape[1]
        x = x + self.param("pos", nn.initializers.normal(0.02), (1, T, self.d_model))
        mask = nn.make_causal_mask(tokens)
        for _ in range(self.n_layer):
            h = nn.LayerNorm()(x)
            x = x + nn.MultiHeadDotProductAttention(
                num_heads=self.n_head, deterministic=not train)(h, h, mask=mask)
            h = nn.LayerNorm()(x)
            x = x + nn.Dense(self.d_model)(nn.gelu(nn.Dense(4 * self.d_model)(h)))
        return nn.Dense(self.vocab)(nn.LayerNorm()(x))

def sample(params, model, bos, eos, max_len, key, temperature=1.0, top_p=0.95):
    toks = jnp.full((1, 1), bos, dtype=jnp.int32)
    for _ in range(max_len):
        logits = model.apply({"params": params}, toks, train=False)[:, -1, :]
        logits = logits / temperature
        # Nucleus filtering.
        order = jnp.argsort(-logits, axis=-1)
        probs = jax.nn.softmax(jnp.take_along_axis(logits, order, -1))
        keep = jnp.cumsum(probs, -1) - probs <= top_p
        logits = jnp.where(jnp.zeros_like(logits, bool).at[0, order[0]].set(keep[0]),
                           logits, -jnp.inf)
        key, sub = jax.random.split(key)
        nxt = jax.random.categorical(sub, logits)[:, None]
        toks = jnp.concatenate([toks, nxt], axis=1)
        if int(nxt[0, 0]) == eos:
            break
    return toks
```

### Conditioning

- **Prefix / prompt conditioning.** Prepend a scaffold's SMILES and let the model complete it. Works because SMILES is written depth-first from an arbitrary start atom, so a prefix *is* a connected substructure — provided the training data was written with matching traversal roots, which randomized-SMILES augmentation (Ch. 155) supplies.
- **Property tokens.** Prepend discretized property values (`<logP:3>`, `<MW:400>`) and train on the joint; at sampling time set the tokens. Cheap and surprisingly effective for coarse control, with no guarantee that the generated molecule actually has the requested property.
- **Latent conditioning** via an encoder, i.e. the VAE below.

### Transfer learning and the REINVENT recipe

The production pattern, and still the strongest practical approach for 2D goal-directed design:

1. **Pretrain** on a large corpus for general chemical grammar.
2. **Fine-tune** on a focused set (known actives for the target class, or a scaffold family) to shift the prior.
3. **Reinforcement learning** against a scoring function, with a KL-style penalty to the prior so the policy does not collapse.

REINVENT's augmented likelihood makes the prior penalty explicit. The agent's objective per sequence $s$:

$$\log \pi_{\text{aug}}(s) = \log \pi_{\text{prior}}(s) + \sigma \cdot r(s), \qquad \mathcal{L} = \left[\log \pi_{\text{aug}}(s) - \log \pi_\theta(s)\right]^2$$

so the policy is pulled toward a prior-reweighted-by-reward target rather than toward pure reward maximization. $\sigma$ sets the aggressiveness; large $\sigma$ produces reward hacking (Ch. 173), small $\sigma$ produces the prior.

```python
def reinvent_loss(logp_agent, logp_prior, reward, sigma=120.0):
    """logp_* are per-sequence log-likelihoods; reward in [0, 1]."""
    augmented = logp_prior + sigma * reward
    return jnp.mean((augmented - logp_agent) ** 2)
```

**Experience replay** — retaining the best-scoring sequences and replaying them — is what makes this sample-efficient enough to work under a realistic oracle budget. **Diversity filters** that penalize repeated scaffolds prevent the well-documented mode collapse onto a single high-scoring chemotype.

Uncertainty-aware RL for chemical language models (arXiv:2606.24990, AstraZeneca) attacks the reward-hacking problem directly by propagating reward-model uncertainty into the policy update, which is the right place for it.

## Variational autoencoders and latent-space optimization

Encode a molecule to a continuous latent $z$, decode back, and optimize properties in $z$-space:

$$\mathcal{L} = -\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x \mid z)] + \beta \, \mathrm{KL}\!\left(q_\phi(z \mid x) \,\|\, p(z)\right).$$

The original ChemVAE demonstrated gradient-based optimization in latent space with a jointly trained property predictor; the latent was poorly organized and decoding off-manifold produced invalid strings. Successors addressed this: grammar VAEs constrain decoding to a context-free grammar; junction-tree VAEs (JT-VAE) decode a tree of valid chemical substructures and then assemble, guaranteeing validity; SELFIES VAEs get validity from the representation.

The practical use is **Bayesian optimization in latent space**: fit a GP to (latent, property) pairs and optimize the acquisition function over $z$. The failure mode is universal and worth stating precisely: the optimizer walks into low-density regions of the latent prior, where the decoder was never trained, and decodes garbage or the same few molecules. Mitigations are a trust region around the data (LS-BO with constraints, LaMBO-style), periodic retraining of the VAE on newly acquired points, and uncertainty-guided fine-tuning of the generator itself (arXiv:2405.20573).

VAEs have largely been displaced for de novo generation by autoregressive models and diffusion, and the continuous latent remains useful where a differentiable, invertible embedding is genuinely needed.

## Autoregressive graph generation

Generate the graph directly: add a node, choose its type, add edges to existing nodes, repeat. The formulation avoids SMILES's ring-closure bookkeeping and makes validity checkable at each step (valence is known), at the cost of a node-ordering choice — the likelihood depends on the generation order, and marginalizing over orders is intractable, so models use a canonical order (BFS from a canonical root) and accept the resulting asymmetry.

**Fragment-based autoregressive generation** sidesteps most of the problem: instead of atoms, generate from a vocabulary of chemically sensible fragments (rings, linkers, functional groups) extracted from the training set by BRICS or RECAP decomposition. Every intermediate is valid, the action space is small, the generated molecules inherit the fragment vocabulary's synthetic plausibility, and the sequence length drops by a factor of 5–10. This is the formulation that works best in practice, and it recurs in 3D (Ch. 177).

```python
from rdkit import Chem
from rdkit.Chem import BRICS

def fragment_vocabulary(smiles_list, min_count=50):
    """BRICS fragments with attachment points, filtered by frequency."""
    from collections import Counter
    counts = Counter()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        counts.update(BRICS.BRICSDecompose(mol, returnMols=False))
    return [f for f, c in counts.items() if c >= min_count]
```

## GFlowNets

A GFlowNet learns a policy that constructs objects through a sequence of actions such that the probability of terminating at object $x$ is proportional to a reward:

$$p_\theta(x) \propto R(x).$$

This is the key difference from RL, which concentrates on the argmax. For chemistry the distinction matters: a project does not want the single highest-scoring molecule from an imperfect reward model, it wants a *diverse set* of high-scoring candidates, because the reward model is wrong and diversity hedges against the specific way in which it is wrong.

Training enforces a flow-conservation condition. The trajectory-balance objective, which is the practical one:

$$\mathcal{L}_{\text{TB}}(\tau) = \left( \log \frac{Z_\theta \prod_{t} P_F(s_{t+1} \mid s_t; \theta)}{R(x) \prod_{t} P_B(s_t \mid s_{t+1}; \theta)} \right)^2,$$

with $Z_\theta$ a learned partition-function estimate, $P_F$ the forward policy and $P_B$ the backward policy over the construction DAG.

```python
import jax.numpy as jnp

def trajectory_balance_loss(log_z, log_pf_traj, log_pb_traj, log_reward):
    """log_pf_traj, log_pb_traj: summed log-probabilities along one trajectory."""
    return (log_z + log_pf_traj - log_reward - log_pb_traj) ** 2
```

The construction DAG is usually fragment addition, so every state is a valid molecule and $P_B$ is computable. The reward is exponentiated and tempered, $R(x) = \exp(\beta \cdot \text{score})$, with $\beta$ controlling the diversity–quality trade-off: $\beta \to \infty$ recovers argmax behaviour, small $\beta$ samples broadly.

What GFlowNets deliver, from their chemistry evaluations: comparable top-$k$ scores to RL with substantially higher diversity among the top candidates, which is the right trade for a downstream experimental campaign. Torsional-GFN (Ch. 160) applies the same machinery to conformer sampling, where the Boltzmann distribution is the target and proportional sampling is exactly what is wanted.

## Genetic algorithms, and why they are the baseline

A genetic algorithm over SMILES or graph mutations — crossover at a random bond, substituent swap, ring fusion, atom-type change, with selection by the objective — is simple, needs no training, and is competitive with or better than deep generative models on goal-directed benchmarks under a fixed oracle budget.

GraphGA and SMILES-GA on the GuacaMol suite, and genetic baselines in the PMO protocol, consistently rank at or near the top. STONED-SELFIES performs string mutations directly on SELFIES, exploiting the representation's robustness to arbitrary edits, and achieves strong results on similarity-based tasks with essentially no machinery.

The honest reading: for a well-specified scalar objective and a fast oracle, a GA is the right first thing to run. Deep generative models earn their place when the objective is expensive (so sample efficiency matters and a learned prior helps), when the constraint is structural (scaffolds, 3D geometry, synthesis routes), or when the output must be a distribution rather than a maximum.

```python
import random
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS

def crossover(parent_a, parent_b, rng):
    """BRICS-based crossover: recombine fragments from two parents."""
    frags = list(BRICS.BRICSDecompose(parent_a)) + list(BRICS.BRICSDecompose(parent_b))
    rng.shuffle(frags)
    builder = BRICS.BRICSBuild([Chem.MolFromSmiles(f) for f in frags[:6]],
                               scrambleReagents=True, maxDepth=2)
    try:
        child = next(builder)
        Chem.SanitizeMol(child)
        return child
    except (StopIteration, ValueError):
        return None

def ga_step(population, fitness, rng, pop_size=200, mutation_rate=0.3):
    scored = sorted(zip(population, fitness), key=lambda t: -t[1])
    elite = [m for m, _ in scored[: pop_size // 10]]
    children = []
    while len(children) < pop_size - len(elite):
        a, b = rng.sample(elite, 2) if len(elite) > 1 else (elite[0], elite[0])
        child = crossover(a, b, rng)
        if child is not None:
            children.append(child)
    return elite + children
```

## Choosing among them

| Method | Needs training | Sample efficiency | Diversity | Structural constraints | Use when |
|---|---|---|---|---|---|
| Genetic algorithm | no | good | good with niching | awkward | fast scalar oracle, first baseline |
| SMILES LM + RL (REINVENT) | yes, cheap | good with replay | needs a diversity filter | prefix / scaffold | the default production choice for 2D design |
| Fragment autoregressive | yes | good | good | natural | synthesizability matters, fragment vocabulary available |
| VAE + Bayesian optimization | yes | moderate | poor | hard | a differentiable latent is genuinely required |
| GFlowNet | yes | moderate | best | natural on fragment DAGs | you need many diverse candidates, not one |
| 3D diffusion / flow (Ch. 175) | yes, expensive | poor | moderate | pocket geometry | the objective is geometric |

The 2D methods in this chapter generate connectivity and leave the pose to docking, which has a specific advantage over the 3D methods of Ch. 175: a docked pose is produced by a method that has been validated for pose prediction, while a generated pose is produced by a model that was not trained to be physically valid (Ch. 178). For many objectives, generating 2D and docking is both cheaper and more reliable than generating 3D.
