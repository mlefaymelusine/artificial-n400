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

| Figure | Experiment |
|---|---|
| `output/expA_waveforms.png` | End-sentence violation waveforms |
| `output/expB_waveforms_spillover.png` | Mid-sentence violation + spillover |
| `output/expC_anchor_effect.png` | Animacy/anchor effect on surprisal gap |
| `output/expD_progressive_context.png` | Context richness vs. gap size |
| `output/statistics_summary.png` | Summary statistics across experiments |

**Note:** Experiment C's animacy hypothesis did not hold up as predicted —
plausibly because collocational fixedness of the anchor phrases varied
alongside animacy, confounding the comparison. A follow-up controlling for
phrase frequency is a natural next step.

## Usage

```bash
pip install -r requirements.txt
python n400_simulation.py
```

Change `MODEL_NAME` in the script to swap models (GPT-2, GPT-2-XL,
GPT-Neo-2.7B, OPT-2.7B, Phi-2, or Llama-3-8B with `hf auth login`). Set
`RUN_MODEL_COMPARISON = True` to sweep across models and compare effect
sizes.

## Biological mapping (interpretive framing, not a claim of mechanism)

| Model component | ERP analog |
|---|---|
| Self-attention over context | Ventral-stream semantic integration |
| Per-word surprisal | N400 amplitude |
| Gaussian-smoothed surprisal trace | Continuous EEG readout |
| Post-critical-word surprisal | N400 spillover / wrap-up effect |
