# Chapter 229 - Mechanism-Informed Enzyme Engineering

- [Mutational effects on computed barriers](#mutational-effects-on-computed-barriers)
- [Electrostatic preorganization as a design target](#electrostatic-preorganization-as-a-design-target)
- [The de novo design record](#the-de-novo-design-record)
- [The Kemp eliminase history](#the-kemp-eliminase-history)
- [Ancestral sequence reconstruction](#ancestral-sequence-reconstruction)
- [Reconciling computed mechanism with measured activity](#reconciling-computed-mechanism-with-measured-activity)

The design logic of Ch. 223 — optimize electrostatic preorganization and transition-state complementarity — meets measured outcomes here. The central fact of the field is that computational design produces activity orders of magnitude below natural enzymes, and that directed evolution supplies most of the remaining gain. Understanding why is the content of this chapter.

## Mutational effects on computed barriers

The direct application of Ch. 225 is a mutant panel: compute $\Delta\Delta G^\ddagger$ for each substitution and rank. Two verified results establish what this delivers.

A gas-phase-trained EMLE model applied to *B. subtilis* chorismate mutase and its Arg90Cit variant with no retraining predicted a +3.4 kcal/mol barrier increase against +3.3 kcal/mol from prior QM/MM (Ch. 225). And MACE plus EMLE on two Kemp eliminase variants differing by six mutations gave $\Delta\Delta G^\ddagger$ = 3.9 kcal/mol against an experimental 4.4, with both absolute barriers within 1 kcal/mol of experiment (Lear et al., bioRxiv 10.64898/2026.09.14.751485).

Both are relative comparisons within one chemistry on one scaffold, which is the regime where systematic error cancels (Ch. 225). The replicate spread in the Kemp case reached 7 kcal/mol, so the agreement rests on averaging across replicas, and the sampling requirement from Ch. 227 — on the order of ten starting conformations per variant — multiplies the cost of each panel member.

The honest statement: computed $\Delta\Delta G^\ddagger$ can rank a small panel of mutations within a known mechanism at perhaps 1 kcal/mol, at a cost of microseconds of ML/MM sampling per variant. It cannot screen a library.

## Electrostatic preorganization as a design target

The explicit program is to maximize the active-site electric field projected onto the breaking or forming bond (Świderek and Tuñón, *ACS Catal.* 2015, doi 10.1021/cs501904w; Vaissier Welborn and Head-Gordon, *Curr. Opin. Struct. Biol.* 2022; Warshel, *Curr. Opin. Chem. Biol.* 2014). The field is computable from the molecular-mechanics charges of the environment, which makes it cheap enough to use as a scoring function during design, and it is measurable by vibrational Stark spectroscopy on a nitrile or carbonyl probe, which makes the design hypothesis testable.

The complication is that the field is a property of the conformational ensemble rather than of a structure. A designed site whose field is correct in the deposited model may have the wrong field in most of its populated conformations, which is where the designed-versus-evolved comparison below becomes mechanistically informative.

```python
"""Active-site electric field projected on the reacting bond.

The quantity the preorganization program optimizes, and the one vibrational
Stark spectroscopy measures. Computed from environment point charges, so it is
cheap enough to score designs and must be averaged over an ensemble.
"""
import numpy as np

COULOMB_CONSTANT = 332.0637  # kcal*Angstrom/(mol*e^2)


def electric_field_at_point(point, charges, positions, exclude_mask=None):
    """Field in units of kcal/(mol*e*Angstrom) at `point` from environment charges.

    Divide by 332.0637 and multiply by 1e-2 for MV/cm if a spectroscopic
    comparison is intended; keep consistent units when comparing designs.
    """
    q = np.asarray(charges, float)
    r = np.asarray(positions, float) - np.asarray(point, float)
    if exclude_mask is not None:
        keep = ~np.asarray(exclude_mask, bool)
        q, r = q[keep], r[keep]
    d = np.linalg.norm(r, axis=1)
    d = np.where(d < 1e-6, np.inf, d)
    return COULOMB_CONSTANT * np.sum((q / d**3)[:, None] * r, axis=0)


def projected_field_on_bond(atom_a, atom_b, charges, positions, exclude_mask=None):
    """Field at the bond midpoint projected on the bond axis, signed a->b."""
    a = np.asarray(atom_a, float)
    b = np.asarray(atom_b, float)
    midpoint = 0.5 * (a + b)
    axis = (b - a) / np.linalg.norm(b - a)
    field = electric_field_at_point(midpoint, charges, positions, exclude_mask)
    return float(np.dot(field, axis))


def ensemble_field(trajectory_coords, charge_array, idx_a, idx_b, reacting_indices):
    """Projected field averaged over an ensemble, with its spread.

    A design whose mean field is right but whose spread spans zero is not
    preorganized: most of its populated conformations do not stabilize the TS.
    """
    exclude = np.zeros(charge_array.shape[0], dtype=bool)
    exclude[list(reacting_indices)] = True
    values = [
        projected_field_on_bond(frame[idx_a], frame[idx_b], charge_array, frame, exclude)
        for frame in trajectory_coords
    ]
    v = np.array(values)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "fraction_favourable": float((v > 0).mean())}
```

`fraction_favourable` is the ensemble diagnostic: a site with a favourable mean field but a favourable fraction near 0.5 is not preorganized, it is fluctuating through a favourable geometry.

## The de novo design record

The most informative single dataset is the 2025 computational design of serine hydrolases, because it reports success rates per round and identifies which mechanistic step failed (Lauko et al., *Science* 2025, 388:eadu2454).

| Round | Active designs | Rate |
|---|---|---|
| 1 | 2 of 129 | 1.6% |
| 2 | 10 of 192 | 5.2% |
| 3, hydrolysed substrate | 20 of 132 | 15% |
| 3, **multiple turnover** | 2 of 132 | 1.5% |

The gap between round 3's 15% and 1.5% is the result. Of the designs that engaged the substrate, **84% were covalently labelled** — they acylated and the acyl-enzyme did not hydrolyse. The designs got the first chemical step right and the second wrong, which is the cleanest published statement of the computed-mechanism-versus-measured-activity gap: a design scored on a single transition state optimizes that step and leaves the rest of the catalytic cycle unconstrained.

The fix was multi-state filtering. PLACER-based filtering on two states raised the rate to 9 of 45 (20%); on **four states, 8 of 11 (73%)**, and redesigns on the best backbone gave 65 of 65 active. PLACER's benchmark RMSD on native structures is 1.1 Å. Designing against every intermediate and transition state in the cycle, rather than one, is what converted a 1.5% rate into a 73% one.

Best activity: momi120-103 on 4-methylumbelliferyl phenylacetate at $k_{\text{cat}}/K_M = 2.2 \times 10^5$ M$^{-1}$s$^{-1}$, $k_{\text{cat}}$ 0.057 s$^{-1}$, $K_M$ 0.26 µM. In context: acetylcholinesterase exceeds $10^8$ M$^{-1}$s$^{-1}$, $\alpha$-chymotrypsin on $p$-nitrophenyl acetate is 3,530 and subtilisin 610 M$^{-1}$s$^{-1}$; a prior designed esterase OE1 reached 210 and 3,190 after four rounds of evolution, and a prior cysteine-based de novo esterase 3.7 — so the best design is roughly 60,000× better than that predecessor and still three orders below a natural hydrolase. One design, kent1, died after about ten turnovers with a stable acylated species.

The authors attribute the residual gap to a structural detail: the oxyanion-hole hydrogen bonds lie **in-plane** with the substrate carbonyl rather than out-of-plane as in natural hydrolases. That is a geometric specification error in the design objective, not a sampling or scoring failure, and it is the kind of thing that only becomes visible once a design works well enough to be characterized.

Companion work extends the approach to de novo cysteine proteases (bioRxiv 2025.11.21.689808) and metalloproteases (bioRxiv 2025.11.20.689622).

## The Kemp eliminase history

The canonical cautionary series. KE07 and KE70 came from Rosetta design (Röthlisberger et al., *Nature* 2008, 453:190); HG3 followed (Privett et al., *PNAS* 2012, 109:3790); HG3.17 emerged after 17 rounds of directed evolution (Blomberg et al., *Nature* 2013, 503:418). The HG3 to HG3.17 improvement was roughly three to four orders of magnitude in $k_{\text{cat}}/K_M$ and came from evolution, not design.

What evolution did has been characterized experimentally (Otten et al., *Science* 2020, 370:1442) and computationally. The 2026 mechanistic result is that evolution promotes transition-state-like conformations with enhanced basicity and electric fields in the substrate complex (Lear, Bunzel and Mulholland, bioRxiv 10.64898/2026.09.09.750330): selection acted on **ground-state conformational populations**, raising the catalytic base's pK$_a$ and the active-site field.

This is the single most useful finding for design practice in this chapter. Evolution did not install a new interaction; it shifted the ensemble so that the preorganized geometry is populated. A design method that scores a single structure cannot represent that objective, which connects the whole of Part XXIV to enzyme design: the design target is a population, and the failure of single-structure design is the failure to specify one.

Three further 2025-2026 designed-enzyme papers postdate the serine hydrolase work and represent the current state: Listov et al., *Nature* 2025, 643:1421; Chen et al., *Nat. Chem.* 2026, 18:1334; Beck et al., *Nat. Chem. Biol.* 2026.

## Ancestral sequence reconstruction

ASR infers ancestral sequences from a phylogeny and resurrects them. Reconstructed ancestors are frequently more thermostable and more substrate-promiscuous than extant descendants, which makes them attractive engineering scaffolds — a stable, promiscuous starting point tolerates the destabilizing substitutions that specialization requires (Spence, Jackson et al., *JACS Au* 2024, doi 10.1021/jacsau.4c00653; and for a 2026 primary example, *EMBO J.* 2026, doi 10.1038/s44318-026-00699-y on thermostable ancestors enabling diversification of promiscuous chemical-defence enzymes). Specific $\Delta T_m$ figures were not verified for this chapter.

Two interpretive cautions. A reconstructed ancestor is a maximum-likelihood point estimate over a posterior, and alternative reconstructions at ambiguous positions can differ in properties, so a single resurrected sequence is one sample. And the thermostability trend has competing explanations — genuinely thermophilic ancestors, or a reconstruction artefact in which consensus-like sequences are stabilized because the maximum-likelihood estimate at each site favours the most common residue, which is the same effect that makes consensus design work.

Either way, the engineering value stands: a stabilized scaffold with headroom is the enabling condition for directed evolution, which is the mechanism by which stability buys activity (Ch. 218).

## Reconciling computed mechanism with measured activity

Six checks before a computed mechanism directs a design campaign.

**Which step is rate-limiting?** The serine hydrolase result shows a design can be correct on step one and fail on step two. Pre-steady-state kinetics distinguishes them; a design objective written for one step does not constrain the others.

**Is every intermediate and transition state in the objective?** Multi-state filtering moved the success rate from 1.5% to 73% on one system. This is the largest documented single improvement in the field.

**Is the geometry specification right?** The in-plane versus out-of-plane oxyanion hole is a detail no scoring function penalized and which cost orders of magnitude.

**Is the target a structure or a population?** The Kemp result says selection acts on ground-state populations. A single-structure objective cannot encode that.

**Was the barrier computed over enough conformations?** On the order of ten, per Ch. 227, and the per-variant cost of that multiplied by a panel is the binding constraint on mechanism-informed screening.

**Does the measured activity change for the reason computed?** A mutation that improves activity and also stabilizes the protein, or that changes expression, has an explanation that the barrier calculation does not supply. Vibrational Stark measurement of the field, and pre-steady-state kinetics on the proposed rate-limiting step, are the orthogonal evidence.
