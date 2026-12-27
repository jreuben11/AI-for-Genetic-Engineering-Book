# Chapter 300 - Interfaces and Decoding

- [The decoding stack](#the-decoding-stack)
- [What the numbers mean](#what-the-numbers-mean)
- [Nonstationarity](#nonstationarity)
- [Closed-loop stimulation](#closed-loop-stimulation)
- [What bounds these systems](#what-bounds-these-systems)

A brain–computer interface is a supervised learning problem with three properties that distinguish it from the rest of this book: the input distribution shifts every day, the output is published as the user's own words or actions, and the system has to work in real time with a human adapting to it at the same time. The models are modest; the engineering around them is not.

## The decoding stack

Intracortical speech and handwriting BCIs have converged on one architecture. Per-electrode multiunit threshold crossings and spike-band power are binned (20 ms is typical) and smoothed, passed through a **day-specific input layer** into a shared recurrent network, which emits phoneme or character probabilities at a fixed rate; a language model then decodes the probability sequence into text by beam search. Training uses connectionist temporal classification, because the participant's intended phoneme boundaries are unobserved — only the sentence is known.

```python
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn


class SpeechDecoder(nn.Module):
    """Day-specific input layer + shared GRU stack + phoneme logits.

    The per-day affine map is what absorbs electrode drift and array
    micromotion: the shared recurrent weights see a roughly stationary input
    distribution, and recalibration refits only this layer.
    """
    n_days: int
    n_features: int
    n_phonemes: int = 41          # 39 ARPAbet phonemes + silence + CTC blank
    d_model: int = 512
    n_layers: int = 5

    @nn.compact
    def __call__(self, x, day_idx, train: bool = True):
        # x: (batch, T, n_features) binned threshold crossings + spike power
        W = self.param("day_W", nn.initializers.normal(0.02),
                       (self.n_days, self.n_features, self.n_features))
        b = self.param("day_b", nn.initializers.zeros, (self.n_days, self.n_features))
        x = jnp.einsum("btf,bfg->btg", x, W[day_idx]) + b[day_idx][:, None, :]

        x = nn.Dense(self.d_model)(x)
        for _ in range(self.n_layers):
            x = nn.RNN(nn.GRUCell(features=self.d_model))(x)
            x = nn.Dropout(0.4, deterministic=not train)(x)
        return nn.log_softmax(nn.Dense(self.n_phonemes)(x), axis=-1)


def ctc_objective(log_probs, labels, input_lengths, label_lengths, blank=0):
    """CTC loss over phoneme sequences.

    Intended phoneme onsets are unobservable, so the alignment is marginalised
    rather than supervised; this is why the decoder emits a probability stream
    at a fixed rate instead of segmented phonemes.
    """
    return optax.ctc_loss(
        logits=log_probs,
        logit_paddings=(jnp.arange(log_probs.shape[1])[None, :] >= input_lengths[:, None]
                        ).astype(log_probs.dtype),
        labels=labels,
        label_paddings=(jnp.arange(labels.shape[1])[None, :] >= label_lengths[:, None]
                        ).astype(log_probs.dtype),
        blank_id=blank,
    ).mean()


def rolling_adaptation(features, buffer_mean, buffer_var, momentum=0.99, eps=1e-5):
    """Online z-scoring of each electrode against a rolling estimate.

    Within-day nonstationarity (electrode gain changes, arousal-dependent
    firing rate shifts) is handled by renormalising features rather than
    retraining; this runs between the array and the day-specific layer.
    """
    m = features.mean(axis=0)
    v = features.var(axis=0)
    buffer_mean = momentum * buffer_mean + (1.0 - momentum) * m
    buffer_var = momentum * buffer_var + (1.0 - momentum) * v
    return (features - buffer_mean) / jnp.sqrt(buffer_var + eps), buffer_mean, buffer_var
```

## What the numbers mean

Performance is reported as speed in words per minute and accuracy as word error rate, and WER is meaningless without the vocabulary size it was measured at.

Willett, Kunz, Fan and colleagues (*Nature* 620:1031–1036, 2023) implanted four 64-electrode arrays (256 electrodes total, each array covering 3.2 × 3.2 mm<sup>2</sup>) in a participant with bulbar-onset ALS, two in ventral premotor cortex (area 6v) and two in area 44; area 44 carried little or no speech-related information and was not used. A five-layer GRU emitting phoneme probabilities every 80 ms, decoded by a 125,000-word trigram model, reached 62 words per minute at 9.1% WER on a 50-word vocabulary and 23.8% on the full 125,000-word vocabulary (11.2% and 24.7% for silent, mouthed speech, which the participant preferred as less tiring). The authors' own assessment is the one to carry: a 24% word error rate is "probably not yet sufficiently low for everyday use" against 4–5% for commercial speech-to-text.

Card, Wairagkar, Iacobacci, Brandman, Stavisky and colleagues (*N. Engl. J. Med.* 391:609–618, 2024) reduced the error by an order of magnitude with a different array placement — four 64-electrode arrays in left precentral gyrus, two in area 6v, one in area 4, one in area 55b — and 30 minutes of initial calibration. First-session WER on a 50-word vocabulary was 0.44% (95% CI 0.0–1.4%); after 1.4 further hours of training, 9.8% on the 125,000-word vocabulary on day 2, falling to 2.5% by session 15 and holding through session 84, across 32 weeks, 248.3 cumulative hours and 22,679 sentences. Decoded rate was 31.6 words per minute, against the participant's prior 6.8 correct words per minute with expert listeners.

The figure that describes lived use is different from either. In free conversation mode the measured WER was 3.7%, but the participant's own report was that 52.9% of sentences were decoded correctly and 32.3% mostly correctly. A 3.7% word error rate distributes across sentences such that about half arrive intact. Both facts are true and they answer different questions; a paper reporting only the first is not wrong, and a reader who takes it as the conversational experience has misread it.

Natural conversation is about 160 words per minute, so the best intracortical speech BCI runs at roughly a fifth of speech rate with a few percent of words wrong, for one participant, with hardware that has not been shown to last. ECoG-based systems trade single-unit resolution for coverage and stability and reach comparable rates on restricted vocabularies.

The language model deserves explicit accounting. The neural decoder emits phoneme posteriors; the reported WER is the output of a beam search over a 125,000-word n-gram model. Offline substitution of a better language model cut Willett et al.'s large-vocabulary WER from 23.8% to 17.4% with no change to the neural data or the decoder. Part of every headline number is therefore a property of the prior over English, not of the recording, and a BCI evaluated on sentences the language model finds improbable — proper nouns, code-switching, a technical register — performs worse than its published figure.

## Nonstationarity

Neural features drift across days through array micromotion, electrode impedance change and tissue response, and within days through arousal and fatigue. Three mechanisms handle it: day-specific input layers, rolling feature renormalization, and periodic recalibration. The practical cost is now small — about 7.5 minutes using 20 copy-task sentences in Card et al., with the participant requesting recalibration three times across 29 days of personal use — but it is not zero, and a decoder is only as stable as its recalibration protocol. Benchmarks that evaluate within-session decoding measure nothing about this; cross-day and cross-participant held-out evaluation is the relevant protocol, and it is where foundation-model pretraining across sessions (Ch. 298) has an argument.

## Closed-loop stimulation

Decoding reads; stimulation writes; closing the loop couples them through a controller whose plant is a brain whose transfer function is unknown and time-varying. The clinically deployed version is adaptive deep brain stimulation, where a local-field-potential biomarker gates or modulates stimulation amplitude.

```python
import numpy as np
from scipy import signal


class BetaBandController:
    """Dual-threshold adaptive DBS controller on a beta-band LFP biomarker.

    Hysteresis is not a refinement: a single threshold on a noisy biomarker
    chatters between amplitudes at a rate the tissue responds to, and the
    ramp rate bounds stimulation-induced paraesthesia.
    """

    def __init__(self, fs, band=(13.0, 30.0), lo_thresh=None, hi_thresh=None,
                 amp_lo=1.0, amp_hi=3.0, ramp_ma_per_s=0.1, tau_s=0.4):
        self.sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
        self.zi = signal.sosfilt_zi(self.sos)
        self.fs, self.tau = fs, tau_s
        self.lo, self.hi = lo_thresh, hi_thresh
        self.amp_lo, self.amp_hi = amp_lo, amp_hi
        self.ramp = ramp_ma_per_s
        self.env = 0.0
        self.amp = amp_lo
        self.target = amp_lo

    def calibrate(self, baseline_lfp, lo_pct=25, hi_pct=75):
        """Thresholds are set from the patient's own biomarker distribution;
        absolute beta power is not comparable across patients or electrodes."""
        env = np.abs(signal.hilbert(signal.sosfiltfilt(self.sos, baseline_lfp)))
        self.lo, self.hi = np.percentile(env, [lo_pct, hi_pct])
        return self.lo, self.hi

    def step(self, sample, dt):
        x, self.zi = signal.sosfilt(self.sos, [sample], zi=self.zi)
        a = np.exp(-dt / self.tau)
        self.env = a * self.env + (1.0 - a) * abs(float(x[0]))

        if self.env > self.hi:
            self.target = self.amp_hi
        elif self.env < self.lo:
            self.target = self.amp_lo

        step = self.ramp * dt
        self.amp += np.clip(self.target - self.amp, -step, step)
        return self.amp
```

The pivotal evidence is ADAPT-PD (*JAMA Neurology*, 2025), an unblinded, non-randomized trial in which each participant's adaptive stimulation was compared against their own prior continuous stimulation across 10 centres: 45 patients evaluated over 30 days, 40 continuing beyond a year, with dual-threshold adaptive stimulation reported to add 1.3 hours of "On" time and remove 1.6 hours of "Off" time per day at lower total delivered energy, and 44 of 45 electing to continue. The design bounds the inference: unblinded and within-subject against a non-contemporaneous control, so the effect includes whatever a newly optimized programme and a patient who knows they are on the new mode contribute. The direction is consistent across reports; the magnitude should be read as an upper bound.

Responsive neurostimulation for epilepsy is the other deployed closed loop, detecting electrographic seizure onset and delivering stimulation to abort it. Both systems share a structure that the decoding literature does not: the control signal is a scalar derived from a hand-chosen biomarker, not a learned representation. That is partly a hardware constraint — an implanted device has a few milliwatts and a few hundred kilobytes — and partly because a learned controller's failure mode is a stimulation pattern nobody specified.

## What bounds these systems

**Hardware.** Array longevity is the unresolved engineering problem; the published high-performance results are months of data from single participants, and the authors state that durability as disease progresses has not been studied. Channel count is limited by implant power and heat dissipation rather than by electrode fabrication. Percutaneous pedestals, which most intracortical research systems use, are an infection route and preclude unsupervised home use.

**Generalization across people.** Every result above is n = 1 or n = 2. Cortical anatomy varies, array placement is guided by atlas parcellation and may miss, and area 44 carrying no usable speech signal in one participant is a direct demonstration that targeting is not solved.

**Agency.** A speech decoder's output is attributed to the user. An error is not a misclassification, it is something the user did not say appearing as something they said, and the language model's prior determines which errors occur. Closed-loop stimulation raises the converse: a controller that modulates brain state in response to a brain state has no step at which the user intervenes, which is why adaptive DBS systems ship with patient-accessible bounds on the amplitude range rather than letting the controller set it.

**Data.** Neural recordings are identifying and are not de-identifiable in the way tabular clinical data is; a decoder fitted to a participant is a model of that participant. The governance of this sits in Track H, and the relevant point here is that the same cross-session pretraining that improves decoders (Ch. 298) requires pooling exactly this data.

**Continuity.** An implanted device depends on a manufacturer continuing to support it. Retinal implant programmes have been discontinued with devices still in patients and no path to repair or software support, which is the precedent that any long-term BCI deployment has to answer for.
