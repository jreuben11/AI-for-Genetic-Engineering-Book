# Chapter 452 - Bioprocess Optimization

- [The variables and the measurement problem](#the-variables-and-the-measurement-problem)
- [Soft sensors](#soft-sensors)
- [Reinforcement learning for process control](#reinforcement-learning-for-process-control)
- [Scale-up and scale-down](#scale-up-and-scale-down)
- [Techno-economic coupling](#techno-economic-coupling)

A strain is not a product. Between a producing strain and a commodity is a fermentation process: a medium, a feed schedule, controlled temperature, pH and dissolved oxygen, in a vessel that behaves differently at 10 litres and at 100 cubic metres. The process typically contributes as much to final titer and far more to cost than the last round of strain engineering, and it is the stage where techno-economic constraints become binding.

## The variables and the measurement problem

**Medium design.** Carbon and nitrogen sources and their ratio, phosphate, sulphate, trace metals, vitamins, buffering. A mixed continuous-categorical design space of 10-30 variables with strong interactions — the classic setting for statistical design of experiments, and the one where Plackett-Burman screening followed by response-surface optimization has been standard for decades and remains competitive with anything newer.

**Feed strategy.** Batch, fed-batch with a specified feed profile, or continuous. Fed-batch dominates industrially because it avoids substrate inhibition and overflow metabolism by holding the specific growth rate below the threshold at which overflow begins — a threshold a GEM with enzyme constraints predicts (Ch. 445). The design object is a function of time, not a scalar, which is what makes feed optimization a control problem rather than a parameter-tuning problem.

**Process control.** Temperature, pH, dissolved oxygen, agitation, back pressure. Mostly held at setpoints, with the interesting question being whether a *time-varying* setpoint outperforms a constant one — a temperature shift to decouple growth from production, for instance.

The measurement problem bounds everything. Online measurements are limited to dissolved oxygen, pH, temperature, off-gas composition (O₂ uptake and CO₂ evolution rates, which give the respiratory quotient) and optical density or capacitance for biomass. The quantities a controller actually needs — substrate concentration, product titer, specific growth rate — are measured offline, at intervals of hours, by assays that destroy sample.

## Soft sensors

A soft sensor estimates an unmeasured quantity from measured ones. The combination that matters: off-gas rates plus a mass balance give a real-time estimate of specific growth rate and substrate consumption, which is what closes a feed control loop.

```python
import numpy as np

def growth_rate_from_offgas(our, cer, biomass, yield_x_o2=1.0):
    """Specific growth rate from oxygen uptake rate; the workhorse soft sensor.

    our, cer: mmol/L/h oxygen uptake and CO2 evolution from off-gas analysis
    biomass:  g/L (from capacitance or a correlated OD)
    yield_x_o2: g biomass per mmol O2, calibrated per strain and condition
    Respiratory quotient CER/OUR diagnoses the metabolic regime: ~1.0 for
    sugar respiration, >1.1 indicates overflow or fermentation onset.
    """
    mu = yield_x_o2 * our / np.maximum(biomass, 1e-6)
    rq = cer / np.maximum(our, 1e-9)
    return {"mu_per_h": float(mu), "respiratory_quotient": float(rq),
            "overflow_suspected": bool(rq > 1.1)}

class KalmanBiomass:
    """Fuse a noisy online biomass signal with a growth model.

    State: [X, mu]. The model says X grows at rate mu and mu drifts slowly;
    the measurement is a noisy capacitance reading. Fusing them gives a
    smoother mu than differencing the measurement, which amplifies noise.
    """
    def __init__(self, dt=0.1, q_x=1e-4, q_mu=1e-3, r=1e-2):
        self.dt, self.x = dt, np.array([0.1, 0.3])
        self.P = np.eye(2) * 1e-2
        self.Q = np.diag([q_x, q_mu]); self.R = np.array([[r]])

    def step(self, z):
        X, mu = self.x
        F = np.array([[1 + mu * self.dt, X * self.dt], [0.0, 1.0]])
        self.x = np.array([X * (1 + mu * self.dt), mu])
        self.P = F @ self.P @ F.T + self.Q
        H = np.array([[1.0, 0.0]])
        y = z - H @ self.x
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y).ravel()
        self.P = (np.eye(2) - K @ H) @ self.P
        return {"X": float(self.x[0]), "mu": float(self.x[1])}
```

## Reinforcement learning for process control

Feed-profile and setpoint optimization is a sequential decision problem with a delayed reward (final titer), continuous actions, and partial observability — which is RL's problem shape, and the reason RL for bioprocess control appears repeatedly in the literature.

The obstacle is sample complexity against an episode cost of days and thousands of dollars. The responses, all partial:

**Train in a simulator.** Fit a dynamic model — dynamic FBA (Ch. 445), a kinetic model (Ch. 447), or a learned surrogate from historical batches — and train the policy against it. The policy then inherits the simulator's errors, and the sim-to-real gap for bioprocess models is large, so the policy must be validated and usually retuned on real batches.

**Use model predictive control instead.** MPC solves a finite-horizon optimal control problem at each step against the current model and state estimate, re-solving as new measurements arrive. It needs no training episodes, handles constraints explicitly, and degrades gracefully when the model is wrong because the horizon is short and the model is re-anchored to measurement every step. For most bioprocess control problems MPC is the better default and RL's advantage is unproven.

**Offline RL from historical batches.** A manufacturing facility has hundreds of past batches with recorded trajectories. Offline RL learns from them without new episodes, subject to the distribution-shift problem of Ch. 456 — a policy that recommends actions outside the historical range is extrapolating, and the conservative-objective methods of that chapter apply directly.

```python
import numpy as np
from scipy.optimize import minimize

def mpc_feed(state, model_step, horizon=12, dt=0.5, f_max=2.0,
             mu_setpoint=0.15, w_mu=1.0, w_du=0.1):
    """Model predictive control of a fed-batch feed rate.

    Holds specific growth rate at a setpoint below the overflow threshold,
    penalising feed-rate changes for actuator smoothness. Re-solved every
    control interval against the current state estimate, so model error is
    corrected by measurement rather than accumulated.
    """
    def cost(u):
        s, c = dict(state), 0.0
        prev = state.get("F", 0.0)
        for k in range(horizon):
            s = model_step(s, float(u[k]), dt)
            c += w_mu * (s["mu"] - mu_setpoint) ** 2 + w_du * (u[k] - prev) ** 2
            prev = u[k]
            if s["S"] > 5.0:                       # substrate accumulation penalty
                c += 10.0 * (s["S"] - 5.0) ** 2
        return c - 0.1 * s.get("P", 0.0)           # reward final product
    u0 = np.full(horizon, state.get("F", 0.1))
    res = minimize(cost, u0, bounds=[(0.0, f_max)] * horizon, method="L-BFGS-B")
    return float(res.x[0])                          # apply the first action only
```

## Scale-up and scale-down

A process developed at 1 litre behaves differently at 100 m³, and the differences are physical rather than biological.

**Mixing time** scales with vessel size; a large fermenter has gradients. A cell circulating through a 100 m³ vessel experiences a substrate concentration varying over orders of magnitude on a timescale of tens of seconds, and oxygen and pH gradients as well. The cell's response to this fluctuating environment — overflow metabolism in the high-substrate zone, starvation response in the low — is not captured by any constant-condition model.

**Oxygen transfer** (k<sub>L</sub>a) does not scale with volume; maintaining it requires power input per volume that becomes prohibitive, so large-scale processes are frequently oxygen-transfer-limited where small-scale ones were not.

**Shear and pressure** differ; shear matters for mammalian and filamentous cultures, hydrostatic head changes dissolved gas concentrations.

The standard methodology inverts the problem: **scale-down simulators** reproduce large-scale heterogeneity at bench scale, typically as a two-compartment system (a stirred vessel coupled to a plug-flow loop) through which cells circulate with a residence-time distribution matched to the large vessel. A strain and a process are then screened under representative gradients before scale-up. Computationally, the coupling of a computational-fluid-dynamics simulation of the vessel to a metabolic model of the cell — Euler-Lagrange tracking of cell trajectories through a CFD-resolved concentration field, with each cell carrying a metabolic state — is the mechanistic version of this, and it is expensive, specialized, and the only approach that predicts heterogeneity effects from first principles.

```python
def lifeline_statistics(cfd_field, n_cells=10_000, duration_s=600, dt=0.1):
    """Substrate-concentration lifelines from a CFD field; the scale-up diagnostic.

    Returns the distribution of time a cell spends in each concentration regime
    and the frequency of transitions, which is what determines whether a
    scale-down simulator's residence-time distribution is representative.
    """
    import numpy as np
    traj = cfd_field.track_particles(n_cells, duration_s, dt)   # (n_cells, n_steps)
    regimes = {"starved": traj < 0.01, "optimal": (traj >= 0.01) & (traj < 1.0),
               "overflow": traj >= 1.0}
    out = {k: float(v.mean()) for k, v in regimes.items()}
    switches = np.abs(np.diff((traj >= 1.0).astype(int), axis=1)).sum(axis=1)
    out["mean_transitions_per_cell"] = float(switches.mean())
    out["mean_time_between_transitions_s"] = float(duration_s / (switches.mean() + 1e-9))
    return out
```

## Techno-economic coupling

The objective that matters is cost per kilogram, not titer. Titer, rate and yield enter it differently: yield sets raw-material cost, which dominates for commodity products; titer sets downstream separation cost and vessel productivity; rate sets capital utilization. Optimizing titer alone can increase cost per kilogram, by requiring a richer medium or a longer fermentation.

```python
def cost_per_kg(titer_g_L, yield_g_g, rate_g_L_h, volume_m3=200.0,
                substrate_cost_per_kg=0.35, downstream_cost_per_kg_base=1.2,
                capex_per_m3_year=400.0, batches_per_year=None,
                turnaround_h=12.0):
    """First-order production cost. Titer, rate and yield enter differently.

    Downstream cost falls with titer (less water to remove); substrate cost is
    set by yield alone; capital cost per kg falls with rate.
    """
    batch_h = titer_g_L / max(rate_g_L_h, 1e-9) + turnaround_h
    if batches_per_year is None:
        batches_per_year = 8000.0 / batch_h
    kg_per_batch = titer_g_L * volume_m3            # g/L * m3 = kg
    annual_kg = kg_per_batch * batches_per_year
    substrate = substrate_cost_per_kg / max(yield_g_g, 1e-9)
    downstream = downstream_cost_per_kg_base * (50.0 / max(titer_g_L, 1e-9)) ** 0.5
    capital = capex_per_m3_year * volume_m3 / max(annual_kg, 1e-9)
    return {"substrate": substrate, "downstream": downstream, "capital": capital,
            "total_per_kg": substrate + downstream + capital,
            "annual_kg": annual_kg, "batch_hours": batch_h}
```

Running this calculation early changes design priorities. For a commodity chemical at a selling price of a few dollars per kilogram, substrate cost at anything below near-theoretical yield exceeds the price, so yield is the only objective that matters and titer improvements are irrelevant until yield is solved — which is the maximum-theoretical-yield bound of Ch. 445 reappearing as an economic constraint. For a high-value product, titer and rate dominate because capital and downstream costs dominate. The host and pathway decisions of Ch. 451 should be made against this calculation, not against titer.
