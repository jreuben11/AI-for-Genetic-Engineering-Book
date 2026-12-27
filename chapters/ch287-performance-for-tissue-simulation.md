# Chapter 287 - Performance for Tissue Simulation

- [Diffusion at organ scale](#diffusion-at-organ-scale)
- [Mechanics on GPUs](#mechanics-on-gpus)
- [Multi-GPU and dynamic load balancing](#multi-gpu-and-dynamic-load-balancing)
- [What sets the ceiling](#what-sets-the-ceiling)
- [Real-time interaction](#real-time-interaction)

A tissue simulation spends its time in three places, and which one dominates depends on the cell count, the domain size and the number of substrates, not on which is conceptually hardest. Knowing the split for a given model is the precondition for making it faster, because every optimization in this chapter addresses exactly one of the three and Amdahl's law applies ruthlessly to the other two.

*Diffusion* scales with domain volume and substrate count, independent of cell number. A $120\,000\ \mu\text{m}$ cube at $10\ \mu\text{m}$ resolution is $1.7\times10^9$ voxels; the cells in it are irrelevant to the cost of a diffusion step.

*Mechanics* scales with cell number times neighbours per cell, or with element number for a subcellular element model (Ch. 285), and it runs on a short time step, typically 0.1 min against 0.01 min for diffusion (Ch. 285).

*Phenotype and intracellular state* scales with cell number times the cost of one intracellular update, which for a Boolean network inside every agent (Ch. 286) is a Gillespie walk and not a trivial cost.

## Diffusion at organ scale

BioFVM solves diffusion-decay by locally one-dimensional (LOD) operator splitting: a 3D step becomes three sequential 1D solves, each decomposing into many independent tridiagonal systems whose count is set by the other two dimensions times the substrate count. Each system is solved by the Thomas algorithm in $O(n)$. The coefficients are constant in time because diffusion and decay coefficients are, so they are precomputed on the first iteration. The solver is first-order accurate in time and is used with steps from 0.01 to 0.1 min.

The Thomas algorithm is serial *within* one system, which is the wrong thing to parallelize; the parallelism is across the many independent systems. Most of the literature on parallel tridiagonal solvers (cyclic reduction, parallel cyclic reduction, recursive doubling) attacks the single-system case and does not help here.

```python
# Batched LOD diffusion-decay: Thomas algorithm over many independent
# tridiagonal systems at once. The coefficients are constant in time, so the
# forward-elimination factors are computed once and reused every step, as
# BioFVM does. Shape convention: solve along axis 0 of a (n, m) array, where
# m is the number of independent systems (the other two spatial dimensions
# times the substrate count flattened together).
import jax
import jax.numpy as jnp
from functools import partial


def lod_coefficients(n, D, decay, dx, dt, n_dims=3):
    """Precompute (c_star, denom) for one dimension. D, decay: scalars or
    per-substrate. Decay is split evenly across the n_dims LOD sub-steps."""
    a = -dt * D / dx**2                       # sub-diagonal
    c = -dt * D / dx**2                       # super-diagonal
    b_int = 1.0 + 2.0 * dt * D / dx**2 + dt * decay / n_dims
    b_end = 1.0 + 1.0 * dt * D / dx**2 + dt * decay / n_dims
    b = jnp.full((n,), b_int).at[0].set(b_end).at[-1].set(b_end)

    # forward sweep on the coefficients alone
    def step(denom_prev_cstar, i):
        denom_prev, c_prev = denom_prev_cstar
        denom = b[i] - a * c_prev
        c_star = c / denom
        return (denom, c_star), (denom, c_star)

    (_, _), (denom, c_star) = jax.lax.scan(
        step, (b[0], c / b[0]), jnp.arange(1, n)
    )
    denom = jnp.concatenate([b[:1], denom])
    c_star = jnp.concatenate([jnp.array([c / b[0]]), c_star])
    return a, c_star, denom


@partial(jax.jit, static_argnames=())
def thomas_batched(rhs, a, c_star, denom):
    """Solve n x n tridiagonal systems for rhs of shape (n, m), all systems
    sharing the same coefficients. Returns (n, m)."""
    n = rhs.shape[0]

    def fwd(d_prev, i):
        d = (rhs[i] - a * d_prev) / denom[i]
        return d, d

    _, d_tail = jax.lax.scan(fwd, rhs[0] / denom[0], jnp.arange(1, n))
    d = jnp.concatenate([(rhs[0] / denom[0])[None], d_tail], axis=0)

    def bwd(x_next, i):
        x = d[i] - c_star[i] * x_next
        return x, x

    _, x_head = jax.lax.scan(bwd, d[-1], jnp.arange(n - 2, -1, -1))
    return jnp.concatenate([x_head[::-1], d[-1][None]], axis=0)
```

The per-substrate-per-dimension vector length is what makes this fast, and it is also what the original implementation got wrong. BioFVM and its MPI extension BioFVM-X store microenvironment densities as a vector of vectors: one vector over flattened spatial coordinates, each entry a vector of substrate values at that position. That layout means vector operations can only span the substrate axis, on the order of 10 elements. BioFVM-B replaces it with one contiguous four-dimensional allocation over $(z, y, x, \text{substrate})$, after which x-diffusion vectorizes over the $y$, $z$ and substrate axes — $10^4$ to $10^{11}$ operations per diffusion step at centimetre scale — y-diffusion over $z$ and substrate ($10^2$ to $10^6$), and z-diffusion only over substrate (up to 10). The asymmetry is intrinsic to LOD on a row-major array and it means the three sub-steps have completely different performance characteristics.

The measured consequences, on MareNostrum 5 nodes with two Intel Xeon Platinum 8480+ (112 cores, 256 GB) and AVX256D:

| Problem | Nodes | BioFVM (ms) | BioFVM-X (ms) | BioFVM-B (ms) |
|---|---|---|---|---|
| 5 mm cube, 2 substrates | 1 | 241.4 | 469 | 107.5 |
| 10 mm cube, 4 substrates | 8 | — | 2 390 | 270 |
| 15 mm cube, 8 substrates | 48 | — | 21 850 | 356.1 |
| 20 mm cube, 8 substrates | 96 | — | 87 050 | 453.4 |
| 25 mm cube, 8 substrates | 96 | — | 163 500 | 830.8 |
| 120 mm cube, 1 substrate | 125 | — | — | 32 943.2 |

Three things to read off this. First, the distributed version was *slower* than the shared-memory one on a single node (469 ms against 241 ms), because its MPI domain decomposition serialized the x-dimension forward and backward sweeps across processes; distribution bought capacity at a cost in speed. Second, the speedup ratio grows with size — $4.36\times$ over BioFVM-X at 5 mm, $196.8\times$ at 25 mm — because the serialization got worse with node count, not because the solver got better. Overlapping communication with computation by splitting x-diffusion into blocks and sending frontier planes with non-blocking MPI is what fixed it, taking parallel efficiency from about 20% with a single block to about 66% at 32 to 64 blocks, with the best measured throughput above 120 million tridiagonal systems per second at 128 blocks on 96 nodes. The useful heuristic is blocks $= 2\times$ nodes; the authors report that OS preemption makes the true optimum unidentifiable run to run.

Third, memory is the binding constraint before speed is. Shared-memory BioFVM cannot allocate beyond an 8 mm cube on one machine. An 8 mm cube with 8 substrates needs 228 GB under BioFVM-B against 280.2 GB under BioFVM-X, and the saving from removing the vector-of-vectors indirection ranges from about 40% at one substrate to about 15% at 32. A full liver-sized microenvironment — a 12 cm cube, here with a single substrate — needs 27 TB across 125 nodes and 33 s per diffusion step. That is the diffusion component alone, with no cells in it.

Hyper-threading hurts every MPI version here, because paired logical threads on one physical core serialize against each other; 112 threads per node is the operating point. AVX512D gave no improvement over AVX256D because of frequency throttling.

## Mechanics on GPUs

Mechanics parallelizes cleanly: forces are local, the neighbour search is a spatial binning, and the integration is embarrassingly parallel. Several ports exist.

FLAME GPU 2 is the general GPU agent-based framework in this space, with agent functions, message exchange and spatial partitioning as primitives; Borau et al. applied it to cell-microenvironment simulation with cell-cell and cell-matrix interactions. A 2026 port of Chaste's overlapping-spheres cell-centre mechanics onto FLAME GPU 2 is the clearest measurement of what GPU acceleration actually buys a mature CPU framework, because it kept everything else the same: force resolution became agent functions exchanging location messages under spatial partitioning, forward Euler integration became a third agent function, and the whole thing runs as a modifier replacing the CPU location-update step inside Chaste's existing loop. On one node with an Intel Xeon Gold 6138 and an NVIDIA Tesla V100, the mechanics component alone reached $24\times$ in 2D; the 3D mechanics figure is reported inconsistently, with the Figure 3 caption giving $58\times$ and the text $93.6\times$. Overall speedup was about $2.5\times$ in 2D and $3.73\times$ in 3D — 78% and about 90% of the respective theoretical maxima of about $3.2\times$ and $4.13\times$. A consumer RTX 2060 reached $4.5\times$ overall.

The gap between $24\times$ on the kernel and $2.5\times$ overall is the whole lesson. On the 2D GPU build, the CPU accounts for 70–90% of runtime: cell-cycle updates and other per-cell serial work were never ported. Data transfer and translation dominate at small populations, aggravated by Chaste's array-of-structures layout against FLAME GPU 2's structure-of-arrays. Validation against the CPU path — two cells in range, two out of range, multiple cells in range, across densities, in 2D and 3D — found no significant difference in final positions, with discrepancies around $10^{-8}$ attributable to floating point. Only one force law and one integrator were ported; biological components and PDE solvers remain on the CPU.

What the acceleration is worth is better stated as resolution than as wall time: for a 2D simulation of about 10 000 cells, the GPU version runs 300 mechanics timesteps per biological timestep in roughly the time the CPU version takes for one. Very large populations saturate the GPU and compute becomes dominant again.

```rust
// Structure-of-arrays cell store. The array-of-structures layout that most
// CPU frameworks use (a Vec<Cell> with position, radius, type, phase in one
// struct) is the stated bottleneck when handing data to a GPU: every field
// has to be gathered into a separate buffer. Storing SoA from the start makes
// the transfer a memcpy per field and makes CPU-side force loops vectorizable.
pub struct CellStore {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub radius: Vec<f32>,
    pub cell_type: Vec<u8>,
    pub phase: Vec<u8>,
    pub phase_clock: Vec<f32>,
    len: usize,
}

impl CellStore {
    pub fn with_capacity(n: usize) -> Self {
        Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
            radius: Vec::with_capacity(n),
            cell_type: Vec::with_capacity(n),
            phase: Vec::with_capacity(n),
            phase_clock: Vec::with_capacity(n),
            len: 0,
        }
    }

    /// Division appends the daughter; the mother keeps its index, so any
    /// neighbour list built this step stays valid for existing indices.
    pub fn divide(&mut self, i: usize, offset: [f32; 3], new_radius: f32) -> usize {
        self.x.push(self.x[i] + offset[0]);
        self.y.push(self.y[i] + offset[1]);
        self.z.push(self.z[i] + offset[2]);
        self.radius.push(new_radius);
        self.cell_type.push(self.cell_type[i]);
        self.phase.push(0);
        self.phase_clock.push(0.0);
        self.radius[i] = new_radius;
        self.phase[i] = 0;
        self.phase_clock[i] = 0.0;
        self.len += 1;
        self.len - 1
    }

    /// Death compacts with swap_remove on every field, which invalidates the
    /// index of the last cell only. Callers holding indices across a death
    /// must remap that one index.
    pub fn remove(&mut self, i: usize) -> Option<usize> {
        let last = self.len - 1;
        self.x.swap_remove(i);
        self.y.swap_remove(i);
        self.z.swap_remove(i);
        self.radius.swap_remove(i);
        self.cell_type.swap_remove(i);
        self.phase.swap_remove(i);
        self.phase_clock.swap_remove(i);
        self.len -= 1;
        if i == last { None } else { Some(i) }   // `last` now lives at `i`
    }

    #[inline]
    pub fn len(&self) -> usize { self.len }
}
```

The index-stability comments matter more than they look. Division during a mechanics sweep and death during a phenotype sweep both mutate the population mid-iteration, and most framework bugs at this layer are stale indices rather than wrong physics.

## Multi-GPU and dynamic load balancing

One GPU is bounded by memory and by compute, so subcellular element models at tissue scale need several. Spatial domain decomposition with ghost regions of the interaction cutoff width is the standard arrangement. The problem specific to growing tissue is that the workload is neither spatially uniform nor temporally stationary: growth, division and migration continuously change local element density, so a decomposition balanced at the start becomes imbalanced later, and because ranks synchronize, the slowest rank sets the pace.

Moisseyev et al. measured each layer of this for an epidermal SEM on NVIDIA L40S GPUs (48 GB each, four per node) with OpenCL and MPI. Single-GPU acceleration with spatial binning over the naive all-pairs serial CPU baseline is roughly three orders of magnitude, with binning contributing a further $9.2\times$ over GPU all-pairs at $6.3\times10^6$ elements; the test range spans 60 cells (891 elements) to 435 661 cells ($6.3\times10^6$ elements).

Their load-balancing result is the instructive one. The controller is a recurrent network that observes recent per-rank execution times and partition state at each boundary and emits *residual corrections to a reactive boundary-adjustment rule* rather than boundary positions directly — a structured hybrid in the sense of Chapter 271, where the known reactive policy carries the bulk of the behaviour and the network corrects it. It is trained entirely offline in a differentiable surrogate of the rebalancing loop on synthetic traces with randomized workload evolution, periodic growth events, transient bursts and measurement jitter, with no measured execution traces: the loss is relative imbalance $(\max - \text{mean})/\text{mean}$ of per-rank times plus a normalized spread term weighted 0.3, an $L_1$ migration penalty of $5\times10^{-4}$ per moved slice, backpropagation through time over 50-event rollouts (5 000 iterations at a 100-iteration cadence), Adam at $3\times10^{-3}$ with cosine annealing, 6 000 steps, batches of 32 episodes sampling 2–16 ranks. Integer boundary assignment is relaxed during training with a temperature annealed from 1.5 to 0.4.

In end-to-end 435 K-cell simulations on 8 GPUs, mean global imbalance falls from 11.3% under static partitioning to 3.5%, against 3.8% for the reactive rule alone, and total runtime falls 9.0% relative to static. The controller's actual contribution over the reactive rule is not better balance — the difference is 3.5% against 3.8% — but $7.7\times$ fewer slice migrations for comparable runtime. At 16 ranks the forecast-then-repartition baselines break down: persistence and Holt migrate 6 481 and 5 243 slices while producing *higher* imbalance than static partitioning, whereas the reactive and RNN controllers hold imbalance at or below static with fewer than 60 migrations. At 2 ranks static partitioning is already balanced to within 0.5% and every adaptive policy is counterproductive.

Two cautions carry over. A 9.0% end-to-end gain from a load balancer that improved its own metric by a factor of three is Amdahl again: the rebalancing was never most of the runtime. And the strong-scaling experiments use fixed problem sizes, so at high GPU counts the per-GPU workload becomes too small to use the devices; the authors name million-cell simulations as the regime that would actually test the approach.

## What sets the ceiling

Two limits dominate, and they are different limits.

*Cell count* is bounded by mechanics and per-cell phenotype work. Center-based models reach $10^6$ cells on a workstation and have been pushed further on GPUs; SEM at 100 elements per cell pays 100 times the force sites for the same tissue, which is why the 435 K-cell SEM runs need 8 GPUs where a center-based model of the same tissue would not. Adding a Boolean network per agent adds a Gillespie walk per phenotype step per cell, and for a 157-node network that is not negligible.

*Microenvironment size* is bounded by memory and by diffusion cost, independent of cells. The practical frontier is a centimetre-scale domain at $10\ \mu\text{m}$ resolution, which is a real tumour but not a real organ at single-cell resolution. Coarsening the mesh is the obvious lever and it changes the physics: substrate gradients at the scale of a few cell diameters, which is what drives hypoxic core formation (Ch. 289), are not resolved at $50\ \mu\text{m}$.

The conclusion that Estragués-Muñoz et al. draw — that organ-scale cellular resolution is now reachable for the diffusion component — should be read precisely. The full-liver run is a microenvironment with no cells, one substrate, 33 s per diffusion step, on 125 nodes. At $10^{12}$ cells, which is the organ-scale cell count, nothing in this chapter is close.

GPU multi-physics agent-based frameworks aimed at organoid scale (Cellfoundry) target the intermediate regime: enough cells for an organoid, with mechanics and transport coupled, on one or a few devices. That is the scale where Chapter 293's informatics questions become answerable.

## Real-time interaction

A simulation that takes hours to run is explored by batch sweep; one that runs at interactive rates is explored by hand, and the difference changes what questions get asked. Merchant et al. demonstrated dense agent-based simulation of cell physics and signalling with real-time user interaction, and a Start&Stop add-on for PhysiCell allows a running simulation to be paused, inspected and resumed with changed parameters. The computational requirement is not raw throughput but bounded per-step latency and the ability to serialize and restore full state cheaply, which argues for the structure-of-arrays store above and against frameworks that keep state inside closures or per-cell objects.

Interactive control also makes the sloppiness of these models visible in a way that a parameter sweep does not: a user who drags an adhesion parameter and sees nothing happen has learned something about identifiability (Ch. 285) directly.
