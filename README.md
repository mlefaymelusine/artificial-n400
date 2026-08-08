# artificial-n400

Modeling the N400 ERP component using causal-LM surprisal, visualized as
Gaussian-smoothed EEG-style waveforms. Built on GPT-2 / GPT-Neo-2.7B (and
easily swapped for other HF causal LMs), the simulation asks: does the
surprisal a language model assigns to a word behave like the amplitude of
the human N400 response to that word?

## Background

The N400 is a negative EEG deflection ~300–500ms after a word that is
semantically anomalous or hard to predict from context (e.g. *"He spread
the warm bread with **socks**"*). Its amplitude tracks how surprising a
word is given its context — which is exactly what a causal language
model's per-token log-probability measures. This project converts
GPT-2/GPT-Neo token surprisal into a simulated EEG-style waveform (Gaussian
kernel, sigma = 3.5 samples at 5 ms/sample ≈ 17.5 ms FWHM, chosen to
approximate a typical 40 Hz EEG low-pass filter) and tests whether known
N400 effects replicate.

## Experiments

- **A — End-sentence violations** (15 pairs, 5 semantic categories): critical
  word is sentence-final. Replicates the classic N400 paradigm.
- **B — Mid-sentence violations** (5 pairs): critical word is embedded
  mid-sentence, testing whether the violation *spills over* onto subsequent
  words, as observed in human ERP studies.
- **C — Anchor word / animacy effect** (human / animal / plant / solid /
  liquid anchors): fixed sentence template, only the subject changes, testing
  whether higher-animacy subjects produce a larger surprisal gap at the
  critical word.
- **D — Progressive context richness** (3 chains × 5 levels): target word
  fixed, preceding context grows from minimal to rich, testing whether more
  constraining context widens the control/violation surprisal gap.

Each experiment reports a paired t-test, Cohen's *d*, and 95% CI on the
surprisal gap between control and violation sentences.

## Results

**A — End-sentence violations.** Violations carried far more surprisal than
controls: mean 25.80 bits vs. 7.33 bits, paired *t*(14) = 15.13, *p* < .0001,
Cohen's *d* = 3.91. A clean, large replication of the classic N400 contrast.

![Experiment A waveforms](output/expA_waveforms.png)
![Statistical summary](output/statistics_summary.png)

**B — Mid-sentence violations & spillover.** The surprisal gap between
control and violation grows the further you get from the critical word:
~0.8 bits at the +1 word, ~0.6 bits at +2, widening to ~6.3 bits by +3 —
consistent with the human spillover effect, where a semantic violation's
processing cost bleeds into subsequent words rather than resolving
immediately.

![Experiment B spillover](output/expB_waveforms_spillover.png)

**C — Anchor word / animacy effect. Hypothesis did not hold.** Predicted
ordering was living > non-living anchors. Actual mean surprisal gaps by
category: Human 13.0, Animal 17.2, Plant 16.1, **Solid object 21.2**, Liquid
14.2 bits — non-living solid-object anchors produced the *largest* gap, the
opposite of the animacy prediction. Most likely cause: the anchor phrases
weren't matched for collocational fixedness (e.g. "sank to the bottom of the
lake" is a much more fixed phrase than some of the human-anchor sentences),
so phrase predictability confounded the animacy comparison. A follow-up
controlling for phrase frequency/collocational strength is the obvious next
step.

![Experiment C anchor effect](output/expC_anchor_effect.png)

**D — Progressive context richness. Mixed support.** Of the three stimulus
chains, only one (bedtime reading: "book" vs. "satellite") showed the
predicted monotonic widening, from a 18.6-bit gap at minimal context (L1) to
25.7 bits at maximal context (L5). The other two chains widened then
plateaued or wobbled rather than increasing monotonically — richer context
doesn't reliably widen the gap in this setup, at least not for every
target-word pair.

![Experiment D progressive context](output/expD_progressive_context.png)

## Usage

```bash
pip install -r requirements.txt
python n400_simulation.py
