# Chapter 329 - Memory and State

- [Two substrates for memory](#two-substrates-for-memory)
- [Toggle switches](#toggle-switches)
- [Recombinase memory](#recombinase-memory)
- [State machines](#state-machines)
- [DNA writing as a recording medium](#dna-writing-as-a-recording-medium)
- [Lineage recorders](#lineage-recorders)

## Two substrates for memory

A cell can hold state in protein concentrations or in DNA sequence, and the choice determines every property that matters.

| Property | Protein-level (bistable network) | DNA-level (recombinase) |
|---|---|---|
| Write speed | minutes | minutes to hours (recombinase expression + reaction) |
| Retention without input | hours to many generations, if the loop holds | permanent; copied with the chromosome |
| Retention through stationary phase / dormancy | fails (dilution and proteolysis stop) | holds |
| Read-out | reporter expression | sequencing or PCR, plus optional reporter |
| Erasability | spontaneous, by switching | needs an excisionase/RDF, or is irreversible |
| Capacity | one bit per bistable loop, needing 2 orthogonal repressors | $\log_2$ of the reachable register states |
| Failure mode | switching under noise or growth change | unwanted recombination; register loss |

## Toggle switches

The minimal bistable network: two repressors, each repressing the other's promoter.

$$\dot{u} = \frac{\alpha_1}{1 + v^{\beta}} - u, \qquad \dot{v} = \frac{\alpha_2}{1 + u^{\gamma}} - v$$

Bistability requires cooperativity ($\beta, \gamma > 1$) and balanced strengths. The nullclines intersect three times — two stable fixed points and a saddle — only inside a region of $(\alpha_1, \alpha_2, \beta, \gamma)$ space, and outside it the switch is monostable.

```python
import numpy as np
from scipy.optimize import fsolve
import itertools

def toggle_rhs(y, a1, a2, beta, gamma):
    u, v = y
    return np.array([a1 / (1 + v ** beta) - u,
                     a2 / (1 + u ** gamma) - v])

def toggle_fixed_points(a1, a2, beta, gamma, n_seed=60):
    """Find all fixed points and classify stability from the Jacobian."""
    roots, seen = [], []
    for u0, v0 in itertools.product(np.logspace(-3, np.log10(a1 * 1.2), 8),
                                    np.logspace(-3, np.log10(a2 * 1.2), 8)):
        sol, info, ier, _ = fsolve(toggle_rhs, [u0, v0],
                                   args=(a1, a2, beta, gamma), full_output=True)
        if ier != 1 or np.any(sol < 0):
            continue
        if any(np.allclose(sol, s, atol=1e-6) for s in seen):
            continue
        seen.append(sol)
        u, v = sol
        J = np.array([[-1.0, -a1 * beta * v ** (beta - 1) / (1 + v ** beta) ** 2],
                      [-a2 * gamma * u ** (gamma - 1) / (1 + u ** gamma) ** 2, -1.0]])
        ev = np.linalg.eigvals(J)
        roots.append(dict(u=float(u), v=float(v),
                          stable=bool(np.all(ev.real < 0)),
                          eigenvalues=ev))
    return roots

def bistability_region(beta, gamma, a_range=np.logspace(0, 2.2, 40)):
    """Map the (alpha1, alpha2) region supporting two stable states."""
    grid = np.zeros((len(a_range), len(a_range)), dtype=bool)
    for i, a1 in enumerate(a_range):
        for j, a2 in enumerate(a_range):
            fps = toggle_fixed_points(a1, a2, beta, gamma)
            grid[i, j] = sum(f["stable"] for f in fps) >= 2
    return a_range, grid
```

Two practical consequences of the region structure. The switch is bistable only for balanced $\alpha_1 \approx \alpha_2$ — an imbalance of a few-fold collapses it to monostable — so a toggle switch needs its two arms tuned against each other after assembly, and that tuning does not survive a change of host or growth condition. And because dilution by growth is the $-u$, $-v$ term, the bistability region moves with growth rate: a switch that is bistable in exponential phase can be monostable in slow growth and vice versa, which is the growth-feedback problem of Ch. 313 acting on a circuit's qualitative behaviour.

Noise-driven switching sets the retention time. In the stochastic system the state escapes over the saddle at a rate $\sim \exp(-\Delta\Phi/\epsilon)$ with $\Delta\Phi$ the quasi-potential barrier and $\epsilon$ the noise amplitude (inversely related to molecule number). Retention is therefore exponentially sensitive to expression level: a toggle built with low-copy, low-expression components switches spontaneously within a few generations.

## Recombinase memory

A serine integrase (Bxb1, φC31, TP901-1, and the curated orthogonal sets, Ch. 428) catalyses recombination between *attB* and *attP*, producing *attL* and *attR*. Because the integrase alone cannot recombine *attL* with *attR*, the operation is unidirectional and the state is permanent until a recombination directionality factor (RDF) is supplied, which converts the enzyme into an excisionase. The DNA sequence is the memory, so it survives dormancy, dilution and loss of the recombinase, and it is copied to daughter cells.

The two elementary operations, set by relative site orientation:

- **Excision.** *attB* and *attP* in direct repeat: the intervening DNA is excised as a circle and lost. Irreversible, and the state is detectable by the absence of a PCR product.
- **Inversion.** *attB* and *attP* in inverted repeat: the intervening DNA flips. Reversible in principle by the integrase–RDF pair.

A one-bit memory: place a promoter between inverted *att* sites so that it points at gene A in one state and at gene B in the other. A read-out by expression plus a read-out by PCR across the junction gives both a live signal and a sequence record.

## State machines

Chaining recombinase operations makes the DNA a register whose state records not merely which inputs occurred but in what order, because each recombination changes the sites available to the next.

The reference realization (Roquet et al., *Science* 2016) used chemically controlled DNA excision and inversion in *E. coli* to build state machines with one, two or three chemical inputs reaching up to 16 DNA states, recording the temporal order of all inputs and performing multi-input, multi-output control of gene expression, with states read out by sequencing and/or PCR, accompanied by a computational tool for automatically designing gene regulation programs on the architecture.

Why order is recorded rather than only input identity: the register is built from *overlapping* or nested recognition sites, so recombinase 1 acting first destroys or creates sites that determine what recombinase 2 can do. The reachable state graph is therefore a directed acyclic graph over input sequences, not a lattice over input sets.

```python
from itertools import permutations

class RecombinaseRegister:
    """Register of att-site pairs; recombinases act on their own site type.

    Sites are a list of dicts: {'enzyme', 'kind' in {'B','P','L','R'},
    'orientation' in {+1,-1}}. Segments between sites carry payload labels.
    """

    def __init__(self, sites, segments):
        self.sites = [dict(s) for s in sites]
        self.segments = list(segments)

    def _pairs(self, enzyme):
        idx = [i for i, s in enumerate(self.sites)
               if s["enzyme"] == enzyme and s["kind"] in ("B", "P")]
        out = []
        for a, b in zip(idx, idx[1:]):
            if {self.sites[a]["kind"], self.sites[b]["kind"]} == {"B", "P"}:
                out.append((a, b))
        return out

    def act(self, enzyme):
        """Apply one recombinase; returns True if the state changed."""
        pairs = self._pairs(enzyme)
        if not pairs:
            return False
        a, b = pairs[0]
        direct = self.sites[a]["orientation"] == self.sites[b]["orientation"]
        if direct:                                   # excision
            del self.segments[a:b]
            del self.sites[a:b + 1]
            self.sites.insert(a, dict(enzyme=enzyme, kind="L", orientation=1))
        else:                                        # inversion
            inner = self.segments[a:b]
            self.segments[a:b] = [f"-{x}" if not x.startswith("-") else x[1:]
                                  for x in reversed(inner)]
            self.sites[a]["kind"], self.sites[b]["kind"] = "L", "R"
        return True

    def state(self):
        return (tuple(s["kind"] for s in self.sites), tuple(self.segments))

def reachable_states(sites, segments, enzymes):
    """Enumerate the state reached by every input order (and every subset)."""
    out = {}
    for r in range(len(enzymes) + 1):
        for order in permutations(enzymes, r):
            reg = RecombinaseRegister(sites, segments)
            applied = [e for e in order if reg.act(e)]
            out[tuple(order)] = dict(state=reg.state(), effective=tuple(applied))
    distinct = {v["state"] for v in out.values()}
    return out, len(distinct)
```

`reachable_states` returns both the map from input order to state and the number of distinct states, which is the design objective: a register architecture is chosen so that the orders the application must distinguish map to distinct states. With three enzymes there are 15 ordered input sequences (subsets with order), and a well-designed register distinguishes 16 states including the start.

## DNA writing as a recording medium

Beyond discrete registers, two mechanisms record analogue or continuous signals into DNA:

**Recombinase-based analogue memory.** A signal driving recombinase expression produces recombination in a fraction of a cell population proportional to the integral of the signal over time. Reading the fraction of recombined cells by sequencing gives an analogue value, with the population serving as the register bank. Resolution is set by population size and by sequencing depth.

**Base editing and prime editing recorders.** A signal drives a deaminase or prime-editing complex targeting a synthetic recorder locus; the accumulated edit fraction records exposure. Advantages over recombinases: the recording locus can be large, giving more capacity, and the edits are fine-grained.

**Terminal-transferase recording.** TdT (Ch. 316) expressed in cells, with its nucleotide incorporation bias modulated by an intracellular signal such as Ca²⁺, writes a time-ordered record into a continuously extended strand. This records *temporal* information at minutes resolution because the strand grows monotonically and position along it is time, which is a property no other recorder has. The challenge is reading it: the record is a homopolymer-rich single strand whose length and composition must be recovered by sequencing, with exactly the error profile that makes homopolymer sequencing hard.

## Lineage recorders

Memory applied to development rather than to logic. A recorder that accumulates random, heritable edits at a synthetic target array lets a cell's descendants be assigned to a lineage by shared edits. Implementations use Cas9 cutting a tandem target array (generating indel barcodes), base editors producing substitution barcodes, or prime editors writing defined insertions.

The design parameters and their tension:

| Parameter | Effect of increasing | Cost |
|---|---|---|
| Edit rate | finer temporal resolution | array saturates earlier, losing late lineage |
| Array size | more capacity, longer recording window | larger construct; delivery and expression burden |
| Barcode diversity per site | fewer homoplasies (independent identical edits) | needs base/prime editing rather than indels |
| Readout modality | single-cell RNA plus barcode gives state + lineage | requires the array to be transcribed |

Homoplasy — the same edit arising independently in two lineages — is the error that corrupts a reconstructed tree, and it is minimized by maximizing the per-site outcome diversity, which is the main argument for prime-editing recorders over Cas9 indel recorders. Saturation is the complementary failure: a fast recorder has no capacity left for late development, so recorders are designed with a distribution of edit rates across sites so that different sites resolve different epochs.

Ch. 65 and Part XXXIV connect these to developmental and tissue models, where they are the measurement technology rather than the engineered function.
