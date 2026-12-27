# Chapter 432 - Tissue Targeting and Barrier Crossing

- [The Ly6a lesson](#the-ly6a-lesson)
- [Designing for cross-species transfer](#designing-for-cross-species-transfer)
- [The tissues and what limits each](#the-tissues-and-what-limits-each)
- [Modelling tropism from pooled data](#modelling-tropism-from-pooled-data)
- [What a tropism claim should state](#what-a-tropism-claim-should-state)

A capsid's tropism is the composition of several physical steps: circulation and clearance, extravasation across an endothelium, binding a cell-surface receptor, internalization, endosomal escape, nuclear entry, and second-strand synthesis. Engineering changes one of them — usually receptor binding — and the others set whether that change produces a clinical effect. The field's central cautionary result comes from exactly this: a capsid engineered to bind a mouse receptor crossed the mouse blood-brain barrier spectacularly and did nothing in primates.

## The Ly6a lesson

PHP.eB and PHP.B are AAV9 variants carrying 7-mer insertions selected by CREATE, an *in-vivo* Cre-dependent selection in mouse brain. They cross the mouse blood-brain barrier after intravenous administration with an efficiency that transformed mouse neuroscience. Two independent groups then showed that their activity depends on **Ly6a**, a GPI-anchored murine protein with no primate ortholog, and that PHP.B's activity varies between mouse strains according to Ly6a allele. In non-human primates the capsids provide no CNS advantage over AAV9.

Three implications follow, and all three now shape how targeting campaigns are designed.

1. **Selection finds the strongest binding partner available in the selection host**, which need not be conserved. The failure is in the selection design, not in the model or the chemistry.
2. **Mouse CNS tropism is not a transferable phenotype.** Any capsid selected for BBB crossing in mouse must be counter-screened against a primate system before it means anything translationally.
3. **Knowing the receptor is worth more than knowing the sequence.** Once Ly6a was identified, the non-transferability was predictable from a sequence database. Receptor identification — by CRISPR screens in permissive and non-permissive cells, or by pulldown and mass spectrometry — converts a tropism result into a transferable claim.

Capsids with conserved receptor mechanisms do transfer. AAV-BR1 and the human-transferrin-receptor-binding capsids (BI-hTFR1 and relatives) target a receptor present in both humans and in the humanized mouse models used for selection, and their activity carries across. The engineering principle is to select against a conserved target deliberately rather than to select for a phenotype and discover the mechanism afterwards.

## Designing for cross-species transfer

Four designs, increasing in cost and in confidence.

**Humanized receptor models.** Select in a mouse expressing the human receptor. Transfer is then by construction, conditional on the receptor being the mechanism.

**Multi-species pooled screening.** Administer the same library to mouse, macaque and a human-cell or organoid system, and keep only variants enriched in all. This is the conjunctive-screen logic of Ch. 431 applied across species, and it has the same property: individually noisy per-species readouts compose into a precise joint criterion. Macaque experiments are the cost constraint — a 100,000-variant library in a single cynomolgus macaque was enough to show that mouse-and-human-cell-trained models transfer for liver, which is the right scale of experiment for this question.

**Conserved-epitope selection.** Select against a biochemical feature known to be conserved rather than against a tissue. Selection on conserved glycan structures has produced a cross-species retinal capsid for panretinal intravitreal delivery, which addresses the specific clinical problem that photoreceptor-directed AAV has required subretinal injection and therefore treats only part of the retina.

**Receptor-first design.** Given a receptor whose structure is known and whose expression pattern is the desired tropism, design a capsid surface loop to bind it — a protein-protein interface design problem (Track B, Part XVI) with the capsid as scaffold. This is the most principled approach and the least demonstrated, because the capsid surface loop is conformationally constrained by the assembled 60-mer in ways a monomeric design pipeline does not model.

## The tissues and what limits each

**Central nervous system.** The blood-brain barrier is the hardest barrier and the one with the most engineering attention. Transcytosis across brain endothelium requires receptor-mediated transport, so the design target is a transcytosing receptor (transferrin receptor, LRP1, CD98hc) rather than a neuronal receptor. Direct administration — intraparenchymal, intracisternal, intrathecal — bypasses the barrier and buys tissue distribution at the cost of an invasive procedure and limited spread from the injection site.

**Retina.** Intravitreal administration is simple but faces the inner limiting membrane; subretinal administration reaches photoreceptors and RPE efficiently but detaches the retina locally and treats only the injected region. The engineering objective is an intravitreally administered capsid with panretinal photoreceptor transduction, and AI-guided capsids with improved non-human-primate retinal transduction after intravitreal delivery are among the clearer recent successes.

**Muscle.** Skeletal muscle is a large mass with accessible vasculature, so systemic delivery works in principle; the dose required to transduce the whole musculature is what makes Duchenne programmes dose-limited. Muscle-tropic capsids (MyoAAV and relatives, selected by directed evolution on integrin heterodimer binding) reduce the required dose substantially and transfer across species because the receptor is conserved — the counter-example to the Ly6a story and the demonstration that the problem is solvable when the mechanism is chosen rather than discovered.

**Liver detargeting.** For any non-liver indication, liver uptake is the dominant sink and the dominant toxicity. Detargeting is a separate objective from retargeting and is achievable by the same pooled screen, scored negatively — the Fit4Function MultiFunction variants reduced brain, spinal cord and kidney targeting while increasing hepatocyte transduction, showing that selectivity is a tractable objective when it is included in the conjunctive criterion rather than hoped for.

## Modelling tropism from pooled data

The data structure is a variant × tissue × species matrix of enrichment scores, usually log₂ ratios against the injected library, with per-animal replicates. Two modelling choices matter.

```python
import jax, jax.numpy as jnp, flax.linen as nn

class MultiTissueTropism(nn.Module):
    """Shared sequence encoder, per-tissue heads, explicit animal random effect.

    The shared trunk is what transfers; per-tissue heads absorb tissue-specific
    receptor usage; the animal effect absorbs injection and recovery variance,
    which otherwise appears as sequence signal.
    """
    n_tissues: int
    n_animals: int

    @nn.compact
    def __call__(self, pep, animal_id):           # pep: (B, 7, 20)
        h = pep.reshape(pep.shape[0], -1)
        for d in (256, 128):
            h = nn.relu(nn.Dense(d)(h))
        trunk = nn.LayerNorm()(h)
        per_tissue = nn.Dense(self.n_tissues)(trunk)
        animal = nn.Embed(self.n_animals, self.n_tissues)(animal_id)
        return per_tissue + animal                # (B, n_tissues)

def conjunctive_rank(pred, thresholds):
    """Score by the worst-performing trait: the quantity the screen actually selects on."""
    margins = pred - thresholds[None, :]
    return margins.min(axis=-1)                   # min-margin, not mean
```

Ranking by the minimum margin rather than the mean is the detail that matches the selection criterion. A mean-ranked variant can be excellent in liver and absent from muscle; a min-ranked variant is above threshold everywhere, which is what a multi-tissue specification asks for.

The animal random effect is the second detail. Library recovery from a tissue varies between animals by amounts comparable to the sequence effect being measured, and with few animals per condition — frequently one or two for primates — an unmodelled animal effect is absorbed into the sequence coefficients. Reporting per-animal enrichment alongside the pooled estimate is the minimum; a hierarchical fit is better.

## What a tropism claim should state

A capsid tropism result is interpretable when it states the species and strain, the route and dose, the readout level (vector genomes, transgene mRNA, or protein), the time after administration, and the comparator serotype at matched dose. Vector-genome recovery in a tissue is not transduction; transduction of an endothelial cell is not transduction of a parenchymal cell; and a result in a naive animal is not a result in a seropositive one. Most of the translational failures in this area trace to a claim that was true at the level it was measured and was read as a claim at a different level.
