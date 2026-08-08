#!/usr/bin/env python3
"""
N400 Simulation — Extended Study
=================================
Models the N400 ERP using causal-LM surprisal scores visualised as
Gaussian-smoothed EEG-style waveforms.  Two experiments are run:

  Experiment A — End-sentence violations (15 pairs, 5 semantic categories)
      Critical word is sentence-final.  Replicates classic N400 paradigm.

  Experiment B — Mid-sentence violations (5 pairs)
      Critical word is embedded mid-sentence.  The key new question is
      whether the semantic violation *propagates* to subsequent words
      (spillover effect), mirroring psycholinguistic findings in humans.

  Experiment C — Anchor word effect (3 sub-groups: human / animal / plant)
      Fixed sentence template; only the subject (anchor) changes.  Tests
      whether higher-animacy anchors create tighter semantic fields and
      therefore larger surprisal gaps at the critical word.

  Experiment D — Progressive context richness (3 chains × 5 levels)
      Target word is fixed; context before it grows from minimal (L1) to
      rich (L5).  Tests whether more constraining context widens the gap
      between expected and unexpected completions.

Biological mapping
------------------
  Transformer self-attention ->  ventral stream semantic context integration
  Per-word surprisal         ->  N400 amplitude
  Gaussian-smoothed plot     ->  continuous EEG readout
  Post-critical surprisal    ->  N400 spillover / wrap-up effects

Gaussian kernel (sigma=3.5 samples, 5 ms/sample -> ~17.5 ms FWHM)
was chosen to approximate the temporal resolution of typical EEG
low-pass filters (40 Hz cutoff -> ~25 ms), while preserving word-level
peak structure at 600 ms SOA.

Model options (change MODEL_NAME)
----------------------------------
  "gpt2"                          117M   2019  no auth
  "gpt2-xl"                      1.5B   2019  no auth
  "EleutherAI/gpt-neo-2.7B"      2.7B   2021  no auth
  "facebook/opt-2.7b"            2.7B   2022  no auth
  "microsoft/phi-2"              2.7B   2023  no auth
  "meta-llama/Meta-Llama-3-8B"    8B   2024  hf auth login

Run
---
    pip install -r requirements.txt
    python n400_simulation.py
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats
from scipy.ndimage import gaussian_filter1d

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedTokenizerBase,
    PreTrainedModel,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter


# =============================================================================
# Configuration
# =============================================================================

MODEL_NAME         = "EleutherAI/gpt-neo-2.7B"
WORD_DURATION_MS   = 600      # simulated stimulus-onset asynchrony (ms)
TIME_RESOLUTION_MS = 5        # waveform sample interval (ms)
GAUSSIAN_SIGMA     = 3.5      # Gaussian kernel width in samples (~17.5 ms FWHM)
N400_WINDOW_MS     = (300, 600)
OUTPUT_DIR         = Path("output")

# Set True to run all MODELS_TO_COMPARE sequentially (adds significant runtime)
RUN_MODEL_COMPARISON = False
MODELS_TO_COMPARE = [
    "gpt2",
    "gpt2-xl",
    "EleutherAI/gpt-neo-2.7B",
    "microsoft/phi-2",
]


# =============================================================================
# Sentence Stimuli
# =============================================================================

# Experiment A: End-sentence violations (15 pairs, 5 semantic categories of 3)
SENTENCE_PAIRS_END: list[dict] = [

    # ── Category A: Instrument violations ────────────────────────────────────
    {"control":  "He spread the warm bread with butter.",
     "violation":"He spread the warm bread with socks.",
     "critical_word": "butter",  "category": "Instrument",
     "title": "E01 — bread / butter vs. socks"},

    {"control":  "She locked the door with her key.",
     "violation":"She locked the door with her cloud.",
     "critical_word": "key",     "category": "Instrument",
     "title": "E02 — door / key vs. cloud"},

    {"control":  "The carpenter nailed the board with a hammer.",
     "violation":"The carpenter nailed the board with a symphony.",
     "critical_word": "hammer",  "category": "Instrument",
     "title": "E03 — board / hammer vs. symphony"},

    # ── Category B: Substance violations ─────────────────────────────────────
    {"control":  "The baby drank the warm milk.",
     "violation":"The baby drank the warm gravel.",
     "critical_word": "milk",    "category": "Substance",
     "title": "E04 — warm / milk vs. gravel"},

    {"control":  "The chef seasoned the stew with salt.",
     "violation":"The chef seasoned the stew with furniture.",
     "critical_word": "salt",    "category": "Substance",
     "title": "E05 — stew / salt vs. furniture"},

    {"control":  "He filled the glass with water.",
     "violation":"He filled the glass with algebra.",
     "critical_word": "water",   "category": "Substance",
     "title": "E06 — glass / water vs. algebra"},

    # ── Category C: Object violations ─────────────────────────────────────────
    {"control":  "The scientist published her research paper.",
     "violation":"The scientist published her research umbrella.",
     "critical_word": "paper",   "category": "Object",
     "title": "E07 — research / paper vs. umbrella"},

    {"control":  "She wrapped the birthday gift with ribbon.",
     "violation":"She wrapped the birthday gift with thunder.",
     "critical_word": "ribbon",  "category": "Object",
     "title": "E08 — gift / ribbon vs. thunder"},

    {"control":  "The librarian stamped the returned book.",
     "violation":"The librarian stamped the returned earthquake.",
     "critical_word": "book",    "category": "Object",
     "title": "E09 — returned / book vs. earthquake"},

    # ── Category D: Action-outcome violations ──────────────────────────────────
    {"control":  "The pianist performed a beautiful sonata.",
     "violation":"The pianist performed a beautiful avalanche.",
     "critical_word": "sonata",  "category": "Action-outcome",
     "title": "E10 — beautiful / sonata vs. avalanche"},

    {"control":  "She signed the contract with a pen.",
     "violation":"She signed the contract with a volcano.",
     "critical_word": "pen",     "category": "Action-outcome",
     "title": "E11 — contract / pen vs. volcano"},

    {"control":  "The gardener watered the roses with a hose.",
     "violation":"The gardener watered the roses with a philosophy.",
     "critical_word": "hose",    "category": "Action-outcome",
     "title": "E12 — roses / hose vs. philosophy"},

    # ── Category E: Context-semantic violations ────────────────────────────────
    {"control":  "He blew out the candles on his birthday cake.",
     "violation":"He blew out the candles on his birthday invoice.",
     "critical_word": "cake",    "category": "Context-semantic",
     "title": "E13 — birthday / cake vs. invoice"},

    {"control":  "The surgeon completed the delicate operation.",
     "violation":"The surgeon completed the delicate sandwich.",
     "critical_word": "operation","category": "Context-semantic",
     "title": "E14 — delicate / operation vs. sandwich"},

    {"control":  "She deposited her paycheck at the bank.",
     "violation":"She deposited her paycheck at the jungle.",
     "critical_word": "bank",    "category": "Context-semantic",
     "title": "E15 — paycheck / bank vs. jungle"},
]

# Experiment B: Mid-sentence violations (5 pairs) — spillover analysis
SENTENCE_PAIRS_MID: list[dict] = [
    {"control":  "I plan to have bread on Monday.",
     "violation":"I plan to have pillow on Monday.",
     "critical_word": "bread",
     "title": "M01 — bread/pillow on Monday"},

    {"control":  "She drinks coffee every morning.",
     "violation":"She drinks cement every morning.",
     "critical_word": "coffee",
     "title": "M02 — drinks coffee/cement every morning"},

    {"control":  "He drove his car to the store.",
     "violation":"He drove his theorem to the store.",
     "critical_word": "car",
     "title": "M03 — drove car/theorem to the store"},

    {"control":  "The children played with toys at school.",
     "violation":"The children played with earthquakes at school.",
     "critical_word": "toys",
     "title": "M04 — toys/earthquakes at school"},

    {"control":  "We found a stray cat in the garden.",
     "violation":"We found a stray integer in the garden.",
     "critical_word": "cat",
     "title": "M05 — stray cat/integer in the garden"},
]


# =============================================================================
# Experiment C: Anchor Word Effect
# =============================================================================
# All three sub-groups use a FIXED sentence template; only the anchor (subject)
# word changes.  This isolates the contribution of the anchor's semantic field
# to the surprisal gap at the critical word.

# 1A — Human anchors: "The [ANCHOR] drank the warm milk/cement."
ANCHOR_HUMAN: list[dict] = [
    {"anchor": "infant",       "control": "The infant drank the warm milk.",
     "violation": "The infant drank the warm cement.",       "critical_word": "milk"},
    {"anchor": "toddler",      "control": "The toddler drank the warm milk.",
     "violation": "The toddler drank the warm cement.",      "critical_word": "milk"},
    {"anchor": "child",        "control": "The child drank the warm milk.",
     "violation": "The child drank the warm cement.",        "critical_word": "milk"},
    {"anchor": "teenager",     "control": "The teenager drank the warm milk.",
     "violation": "The teenager drank the warm cement.",     "critical_word": "milk"},
    {"anchor": "young woman",  "control": "The young woman drank the warm milk.",
     "violation": "The young woman drank the warm cement.",  "critical_word": "milk"},
    {"anchor": "elderly man",  "control": "The elderly man drank the warm milk.",
     "violation": "The elderly man drank the warm cement.",  "critical_word": "milk"},
    {"anchor": "athlete",      "control": "The athlete drank the warm milk.",
     "violation": "The athlete drank the warm cement.",      "critical_word": "milk"},
    {"anchor": "doctor",       "control": "The doctor drank the warm milk.",
     "violation": "The doctor drank the warm cement.",       "critical_word": "milk"},
]

# 1B — Animal anchors: "The [ANCHOR] ate the fresh fish/algebra."
ANCHOR_ANIMAL: list[dict] = [
    {"anchor": "kitten",   "control": "The kitten ate the fresh fish.",
     "violation": "The kitten ate the fresh algebra.",   "critical_word": "fish"},
    {"anchor": "puppy",    "control": "The puppy ate the fresh fish.",
     "violation": "The puppy ate the fresh algebra.",    "critical_word": "fish"},
    {"anchor": "cat",      "control": "The cat ate the fresh fish.",
     "violation": "The cat ate the fresh algebra.",      "critical_word": "fish"},
    {"anchor": "dog",      "control": "The dog ate the fresh fish.",
     "violation": "The dog ate the fresh algebra.",      "critical_word": "fish"},
    {"anchor": "eagle",    "control": "The eagle ate the fresh fish.",
     "violation": "The eagle ate the fresh algebra.",    "critical_word": "fish"},
    {"anchor": "bear",     "control": "The bear ate the fresh fish.",
     "violation": "The bear ate the fresh algebra.",     "critical_word": "fish"},
    {"anchor": "wolf",     "control": "The wolf ate the fresh fish.",
     "violation": "The wolf ate the fresh algebra.",     "critical_word": "fish"},
]

# 1C — Plant anchors: "The [ANCHOR] grew tall in the garden/symphony."
ANCHOR_PLANT: list[dict] = [
    {"anchor": "sunflower",  "control": "The sunflower grew tall in the garden.",
     "violation": "The sunflower grew tall in the symphony.",  "critical_word": "garden"},
    {"anchor": "oak tree",   "control": "The oak tree grew tall in the garden.",
     "violation": "The oak tree grew tall in the symphony.",   "critical_word": "garden"},
    {"anchor": "rose bush",  "control": "The rose bush grew tall in the garden.",
     "violation": "The rose bush grew tall in the symphony.",  "critical_word": "garden"},
]

# 1D — Solid inanimate anchors: "The [ANCHOR] sank to the bottom of the lake/justice."
# Hypothesis: lifeless solids have no biological role -> weaker semantic field ->
# higher control surprisal -> smaller gap than living anchors.
ANCHOR_SOLID: list[dict] = [
    {"anchor": "rock",        "control": "The rock sank to the bottom of the lake.",
     "violation": "The rock sank to the bottom of the justice.",       "critical_word": "lake"},
    {"anchor": "stone",       "control": "The stone sank to the bottom of the lake.",
     "violation": "The stone sank to the bottom of the justice.",      "critical_word": "lake"},
    {"anchor": "brick",       "control": "The brick sank to the bottom of the lake.",
     "violation": "The brick sank to the bottom of the justice.",      "critical_word": "lake"},
    {"anchor": "iron bar",    "control": "The iron bar sank to the bottom of the lake.",
     "violation": "The iron bar sank to the bottom of the justice.",   "critical_word": "lake"},
    {"anchor": "pebble",      "control": "The pebble sank to the bottom of the lake.",
     "violation": "The pebble sank to the bottom of the justice.",     "critical_word": "lake"},
    {"anchor": "boulder",     "control": "The boulder sank to the bottom of the lake.",
     "violation": "The boulder sank to the bottom of the justice.",    "critical_word": "lake"},
    {"anchor": "cannonball",  "control": "The cannonball sank to the bottom of the lake.",
     "violation": "The cannonball sank to the bottom of the justice.", "critical_word": "lake"},
]

# 1E — Liquid anchors: "The [ANCHOR] flowed through the narrow pipe/democracy."
# Hypothesis: liquids are also lifeless -> smaller gap than living anchors,
# potentially similar to solid objects.
ANCHOR_LIQUID: list[dict] = [
    {"anchor": "water",   "control": "The water flowed through the narrow pipe.",
     "violation": "The water flowed through the narrow democracy.",   "critical_word": "pipe"},
    {"anchor": "oil",     "control": "The oil flowed through the narrow pipe.",
     "violation": "The oil flowed through the narrow democracy.",     "critical_word": "pipe"},
    {"anchor": "honey",   "control": "The honey flowed through the narrow pipe.",
     "violation": "The honey flowed through the narrow democracy.",   "critical_word": "pipe"},
    {"anchor": "lava",    "control": "The lava flowed through the narrow pipe.",
     "violation": "The lava flowed through the narrow democracy.",    "critical_word": "pipe"},
    {"anchor": "mercury", "control": "The mercury flowed through the narrow pipe.",
     "violation": "The mercury flowed through the narrow democracy.", "critical_word": "pipe"},
    {"anchor": "syrup",   "control": "The syrup flowed through the narrow pipe.",
     "violation": "The syrup flowed through the narrow democracy.",   "critical_word": "pipe"},
]


# =============================================================================
# Experiment D: Progressive Context Richness
# =============================================================================
# Three chains.  Each chain fixes the target word (control + violation) and
# progressively adds pre-critical context from L1 (minimal) to L5 (rich).
# Prediction: as context becomes more constraining, control surprisal falls
# and violation surprisal rises, widening the gap.

PROGRESSIVE_CHAINS: list[dict] = [
    {
        "name":          "Chain 2A — breakfast scene  (eggs / bricks)",
        "critical_ctrl": "eggs",
        "critical_viol": "bricks",
        "levels": [
            {"label": "L1\nminimal",
             "control":   "I had eggs.",
             "violation": "I had bricks."},
            {"label": "L2\n+ setting",
             "control":   "For breakfast, I had eggs.",
             "violation": "For breakfast, I had bricks."},
            {"label": "L3\n+ routine",
             "control":   "Every morning I had eggs for breakfast.",
             "violation": "Every morning I had bricks for breakfast."},
            {"label": "L4\n+ location",
             "control":   "Every morning at home, I cooked and had eggs for breakfast.",
             "violation": "Every morning at home, I cooked and had bricks for breakfast."},
            {"label": "L5\n+ social",
             "control":   "Every morning at home with my family, I sat at the kitchen table and had eggs for breakfast.",
             "violation": "Every morning at home with my family, I sat at the kitchen table and had bricks for breakfast."},
        ],
    },
    {
        "name":          "Chain 2B — post-run hydration  (water / acid)",
        "critical_ctrl": "water",
        "critical_viol": "acid",
        "levels": [
            {"label": "L1\nminimal",
             "control":   "She drank water.",
             "violation": "She drank acid."},
            {"label": "L2\n+ activity",
             "control":   "After running, she drank water.",
             "violation": "After running, she drank acid."},
            {"label": "L3\n+ time",
             "control":   "After her morning run, she drank water.",
             "violation": "After her morning run, she drank acid."},
            {"label": "L4\n+ intensity",
             "control":   "After her long morning run in the heat, she drank water.",
             "violation": "After her long morning run in the heat, she drank acid."},
            {"label": "L5\n+ exhaustion",
             "control":   "After her exhausting five-mile run in the summer heat, she finally drank water.",
             "violation": "After her exhausting five-mile run in the summer heat, she finally drank acid."},
        ],
    },
    {
        "name":          "Chain 2C — bedtime reading  (book / satellite)",
        "critical_ctrl": "book",
        "critical_viol": "satellite",
        "levels": [
            {"label": "L1\nminimal",
             "control":   "He read a book.",
             "violation": "He read a satellite."},
            {"label": "L2\n+ time",
             "control":   "Before bed, he read a book.",
             "violation": "Before bed, he read a satellite."},
            {"label": "L3\n+ routine",
             "control":   "Every night before bed, he read a book.",
             "violation": "Every night before bed, he read a satellite."},
            {"label": "L4\n+ setting",
             "control":   "Every quiet night before bed, he sat down and read a book.",
             "violation": "Every quiet night before bed, he sat down and read a satellite."},
            {"label": "L5\n+ ritual",
             "control":   "Every peaceful evening before sleep, he made tea and read a book.",
             "violation": "Every peaceful evening before sleep, he made tea and read a satellite."},
        ],
    },
]


# =============================================================================
# Model Loading
# =============================================================================

def load_model(
    name: str = MODEL_NAME,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel, torch.device]:
    """
    Load any causal LM onto the best available device.

    float16 on GPU (halves VRAM); float32 on CPU (no native fp16 speedup).
    Gated models: run `hf auth login` first and accept licence on the Hub.
    """
    print(f"Loading {name!r} ...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float16 if device.type == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Device    : {device}  ({dtype})")
    print(f"  Parameters: {n_params:.0f}M")
    return tokenizer, model, device


# =============================================================================
# Surprisal Calculation
# =============================================================================

def _aggregate_to_words(
    token_surprisals: np.ndarray,
    word_ids: list[int | None],
) -> dict[int, float]:
    """
    Sum BPE sub-word surprisals per whole-word index.

    token_surprisals[i] = surprisal of token (i+1) given tokens 0..i.
    word_ids[1:] aligns element-for-element with token_surprisals.
    """
    agg: dict[int, float] = {}
    for idx, word_idx in enumerate(word_ids[1:]):
        if word_idx is None:
            continue
        agg[word_idx] = agg.get(word_idx, 0.0) + float(token_surprisals[idx])
    return agg


def _build_word_spans(sentence: str, raw_words: list[str]) -> list[tuple[int, int]]:
    """Return (char_start, char_end) for each whitespace-split word."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for word in raw_words:
        start = sentence.find(word, pos)
        spans.append((start, start + len(word)))
        pos = start + len(word)
    return spans


def _offsets_to_word_map(
    offsets:    list[tuple[int, int]],
    word_spans: list[tuple[int, int]],
) -> list[int | None]:
    """
    Map each token to its raw-word index using character overlap.

    This is more robust than word_ids() for tokenizers that assign an
    independent word_id to mid-sentence punctuation (e.g. commas), which
    shifts all subsequent word_ids and causes misalignment with sentence.split().
    """
    result: list[int | None] = []
    for tok_s, tok_e in offsets:
        if tok_s == tok_e:          # special token (BOS/EOS) — zero-length span
            result.append(None)
            continue
        matched: int | None = None
        for wi, (ws, we) in enumerate(word_spans):
            if tok_s < we and tok_e > ws:   # any character overlap
                matched = wi
                break
        result.append(matched)
    return result


def get_word_surprisals(
    sentence: str,
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    device: torch.device,
) -> list[tuple[str, float]]:
    """
    Return [(word, surprisal_bits), ...] for every whitespace token.

    Surprisal(w_i) = -log2 P(w_i | w_0 ... w_{i-1})

    Edge cases: empty string -> ValueError; <2 tokens -> all 0.0;
    first word -> 0.0; sub-word BPE -> summed; fp underflow -> clipped.
    """
    sentence = sentence.strip()
    if not sentence:
        raise ValueError("Sentence must be non-empty.")

    raw_words  = sentence.split()
    word_spans = _build_word_spans(sentence, raw_words)

    # Prefer offset-mapping alignment: more robust than word_ids() when the
    # tokenizer assigns independent word_ids to mid-sentence punctuation (e.g.
    # commas), which shifts subsequent ids and misaligns with sentence.split().
    encoding = tokenizer(
        sentence, return_tensors="pt", return_offsets_mapping=True)
    offsets   = encoding["offset_mapping"][0].tolist()
    input_ids = encoding["input_ids"].to(device)
    seq_len   = input_ids.shape[1]

    if seq_len < 2:
        return [(w, 0.0) for w in raw_words]

    with torch.no_grad():
        logits = model(input_ids).logits            # (1, seq_len, vocab)

    shift_logits = logits[0, :-1, :]
    shift_labels = input_ids[0, 1:].long()

    log_probs        = F.log_softmax(shift_logits, dim=-1)
    idx              = torch.arange(shift_labels.size(0), device=device)
    actual_log_probs = log_probs[idx, shift_labels]

    token_surprisals = (-actual_log_probs / math.log(2)).cpu().numpy()
    np.clip(token_surprisals, 0.0, None, out=token_surprisals)

    token_to_word = _offsets_to_word_map(offsets, word_spans)
    agg           = _aggregate_to_words(token_surprisals, token_to_word)

    return [(word, agg.get(i, 0.0)) for i, word in enumerate(raw_words)]


# =============================================================================
# Waveform Synthesis
# =============================================================================

def surprisals_to_waveform(
    surprisals:       list[float],
    word_duration_ms: int   = WORD_DURATION_MS,
    resolution_ms:    int   = TIME_RESOLUTION_MS,
    sigma:            float = GAUSSIAN_SIGMA,
    total_ms:         int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Place surprisal impulses on a time axis, Gaussian-smooth, then negate.

    Negation follows EEG convention: unexpected words -> negative amplitude.
    sigma=3.5 samples at 5 ms/sample gives ~17.5 ms FWHM, approximating a
    40 Hz EEG low-pass filter at 600 ms word-onset asynchrony.
    """
    n_words  = len(surprisals)
    total_ms = total_ms or (n_words + 1) * word_duration_ms

    n_samples = max(2, int(total_ms / resolution_ms))
    time_ms   = np.arange(n_samples, dtype=float) * resolution_ms
    signal    = np.zeros(n_samples, dtype=float)

    for i, s in enumerate(surprisals):
        idx = int(round(i * word_duration_ms / resolution_ms))
        if 0 <= idx < n_samples:
            signal[idx] = float(s)

    return time_ms, -gaussian_filter1d(signal, sigma=sigma)


# =============================================================================
# Statistics
# =============================================================================

def compute_group_statistics(
    ctrl_vals: list[float],
    viol_vals: list[float],
) -> dict:
    """
    Paired t-test, Cohen's d, and 95% CI on the surprisal gap
    (violation - control) at the critical word across N sentence pairs.
    """
    c    = np.array(ctrl_vals, dtype=float)
    v    = np.array(viol_vals, dtype=float)
    gaps = v - c
    n    = len(gaps)

    mean_gap = float(np.mean(gaps))
    std_gap  = float(np.std(gaps, ddof=1))
    se       = std_gap / math.sqrt(n)

    t_stat, p_val = sp_stats.ttest_rel(v, c)
    cohen_d       = mean_gap / std_gap if std_gap > 0 else float("inf")
    ci            = sp_stats.t.interval(0.95, df=n - 1, loc=mean_gap, scale=se)

    return {
        "n":         n,
        "mean_ctrl": float(np.mean(c)),  "std_ctrl": float(np.std(c, ddof=1)),
        "mean_viol": float(np.mean(v)),  "std_viol": float(np.std(v, ddof=1)),
        "mean_gap":  mean_gap,           "std_gap":  std_gap,
        "t":         float(t_stat),
        "p":         float(p_val),
        "cohen_d":   cohen_d,
        "ci_95":     (float(ci[0]), float(ci[1])),
    }


def print_statistics_report(label: str, s: dict) -> None:
    print(f"\n  {'─'*50}")
    print(f"  Statistics — {label}  (n={s['n']})")
    print(f"  {'─'*50}")
    print(f"  Control  surprisal : {s['mean_ctrl']:6.3f} ± {s['std_ctrl']:.3f} bits")
    print(f"  Violation surprisal: {s['mean_viol']:6.3f} ± {s['std_viol']:.3f} bits")
    print(f"  Mean gap           : {s['mean_gap']:6.3f} ± {s['std_gap']:.3f} bits")
    print(f"  95% CI of gap      : [{s['ci_95'][0]:.3f}, {s['ci_95'][1]:.3f}]")
    print(f"  Paired t-test      : t = {s['t']:.3f},  p = {s['p']:.4f}"
          + ("  ***" if s['p'] < 0.001 else "  **" if s['p'] < 0.01
             else "  *" if s['p'] < 0.05 else "  n.s."))
    print(f"  Cohen's d          : {s['cohen_d']:.3f}"
          + ("  (large)" if abs(s['cohen_d']) >= 0.8
             else "  (medium)" if abs(s['cohen_d']) >= 0.5 else "  (small)"))


# =============================================================================
# Visualization Helpers
# =============================================================================

def _find_critical_index(words: list[str], critical_word: str) -> int:
    STRIP = ".,!?;:'\""
    target = critical_word.strip(STRIP).lower()
    for i, w in enumerate(words):
        if w.strip(STRIP).lower() == target:
            return i
    raise ValueError(f"Critical word {critical_word!r} not in {words}")


def _pad_or_trim(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    return np.concatenate([arr, np.full(n - len(arr), arr[-1])])


def _shared_time(ctrl_time, viol_time, ctrl_amp, viol_amp):
    n = max(len(ctrl_time), len(viol_time))
    t = ctrl_time if len(ctrl_time) >= len(viol_time) else viol_time
    return t[:n], _pad_or_trim(ctrl_amp, n), _pad_or_trim(viol_amp, n)


# =============================================================================
# Main Waveform Plot (Experiment A & B)
# =============================================================================

def render_pair(
    ax:               "plt.Axes",
    ctrl_words:       list[str],
    ctrl_time:        np.ndarray,
    ctrl_amp:         np.ndarray,
    viol_time:        np.ndarray,
    viol_amp:         np.ndarray,
    critical_idx:     int,
    title:            str,
    word_duration_ms: int   = WORD_DURATION_MS,
    show_spillover:   bool  = False,
) -> None:
    """
    Draw one control/violation pair.  When show_spillover=True (Experiment B),
    the post-critical region is shaded green to highlight the spillover window.
    """
    t, w_ctrl, w_viol = _shared_time(ctrl_time, viol_time, ctrl_amp, viol_amp)
    crit_ms = critical_idx * word_duration_ms

    ax.plot(t, w_ctrl, color="#2166AC", linewidth=2.0,
            label="Control (congruent)", zorder=3)
    ax.plot(t, w_viol, color="#D6604D", linewidth=2.0,
            label="Violation (incongruent)", zorder=3)
    ax.fill_between(t, w_ctrl, w_viol, alpha=0.18, color="#D6604D", zorder=2)

    crit_label = ctrl_words[critical_idx].strip(".,!?;:'\"")
    ax.axvline(crit_ms, color="#444444", linestyle="--", linewidth=1.3,
               zorder=4, label=f'Critical word: "{crit_label}"')

    n400_lo = crit_ms + N400_WINDOW_MS[0]
    n400_hi = crit_ms + N400_WINDOW_MS[1]
    ax.axvspan(n400_lo, n400_hi, alpha=0.12, color="#F4A600", zorder=1,
               label=f"N400 window ({N400_WINDOW_MS[0]}–{N400_WINDOW_MS[1]} ms)")

    if show_spillover and critical_idx < len(ctrl_words) - 1:
        spill_start = (critical_idx + 1) * word_duration_ms
        spill_end   = len(ctrl_words) * word_duration_ms
        ax.axvspan(spill_start, spill_end, alpha=0.08, color="#4DAF4A", zorder=1,
                   label="Post-critical spillover region")

    onsets = [i * word_duration_ms for i in range(len(ctrl_words))]
    labels = [w.strip(".,!?;:'\"") for w in ctrl_words]
    ax.xaxis.set_major_locator(FixedLocator(onsets))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)

    ax.set_xlabel("Word position  (onset every 600 ms)", fontsize=9)
    ax.set_ylabel("Amplitude (a.u.)\nneg. = unexpected", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.85)
    ax.grid(alpha=0.22, linestyle=":")
    ax.invert_yaxis()


# =============================================================================
# Figure Builders
# =============================================================================

def build_waveform_figure(
    pairs_data:       list[dict],
    output_path:      Path,
    model_name:       str   = MODEL_NAME,
    word_duration_ms: int   = WORD_DURATION_MS,
    resolution_ms:    int   = TIME_RESOLUTION_MS,
    sigma:            float = GAUSSIAN_SIGMA,
    show_spillover:   bool  = False,
) -> None:
    if not pairs_data:
        warnings.warn("build_waveform_figure: empty pairs_data.")
        return

    n = len(pairs_data)
    fig, axes = plt.subplots(n, 1, figsize=(13, 4.6 * n),
                             constrained_layout=True)
    if n == 1:
        axes = [axes]

    short_name = model_name.split("/")[-1]
    fig.suptitle(
        f"Artificial N400 — {short_name}  |  "
        f"SOA={word_duration_ms} ms  "
        f"σ={sigma} samples  "
        f"res={resolution_ms} ms/sample",
        fontsize=12, fontweight="bold",
    )

    for ax, data in zip(axes, pairs_data):
        ctrl_s = [s for _, s in data["ctrl_pairs"]]
        viol_s = [s for _, s in data["viol_pairs"]]
        ctrl_w = [w for w, _ in data["ctrl_pairs"]]
        n_max  = max(len(ctrl_s), len(viol_s))
        shared = (n_max + 1) * word_duration_ms

        tc, ac = surprisals_to_waveform(ctrl_s, word_duration_ms, resolution_ms, sigma, shared)
        tv, av = surprisals_to_waveform(viol_s, word_duration_ms, resolution_ms, sigma, shared)

        render_pair(ax, ctrl_w, tc, ac, tv, av,
                    data["critical_idx"], data["title"],
                    word_duration_ms, show_spillover)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {output_path}")
    plt.close(fig)


def build_statistics_figure(
    end_data:    list[dict],
    mid_data:    list[dict],
    output_path: Path,
    model_name:  str = MODEL_NAME,
) -> None:
    """
    Two-panel figure:
      Left  — paired dot plot for Experiment A (end-sentence, 15 pairs)
      Right — spillover bar chart for Experiment B (mid-sentence, 5 pairs)
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6),
                                      constrained_layout=True)
    short_name = model_name.split("/")[-1]
    fig.suptitle(
        f"Statistical Summary — {short_name}",
        fontsize=13, fontweight="bold",
    )

    # ── Panel A: paired dot plot (control vs. violation at critical word) ─────
    ctrl_end = [d["ctrl_critical"] for d in end_data]
    viol_end = [d["viol_critical"] for d in end_data]

    for c, v in zip(ctrl_end, viol_end):
        ax_a.plot([0, 1], [c, v], color="gray", alpha=0.4, linewidth=0.9)
    ax_a.scatter([0] * len(ctrl_end), ctrl_end, color="#2166AC",
                 s=50, zorder=5, label=f"Control  (M={np.mean(ctrl_end):.2f})")
    ax_a.scatter([1] * len(viol_end), viol_end, color="#D6604D",
                 s=50, zorder=5, label=f"Violation  (M={np.mean(viol_end):.2f})")

    stats_end = compute_group_statistics(ctrl_end, viol_end)
    sig_label = ("***" if stats_end["p"] < 0.001 else
                 "**"  if stats_end["p"] < 0.01  else
                 "*"   if stats_end["p"] < 0.05  else "n.s.")
    y_max = max(viol_end) * 1.08
    ax_a.plot([0, 1], [y_max, y_max], color="black", linewidth=1)
    ax_a.text(0.5, y_max * 1.02, sig_label, ha="center", fontsize=12)

    ax_a.set_xticks([0, 1])
    ax_a.set_xticklabels(["Control", "Violation"], fontsize=10)
    ax_a.set_ylabel("Surprisal at critical word (bits)", fontsize=9)
    ax_a.set_title(
        f"Exp. A — End-sentence (n={len(ctrl_end)})\n"
        f"t={stats_end['t']:.2f}, p={stats_end['p']:.4f}, "
        f"d={stats_end['cohen_d']:.2f}",
        fontsize=9,
    )
    ax_a.legend(fontsize=8)
    ax_a.grid(alpha=0.25, axis="y", linestyle=":")

    # ── Panel B: spillover bar chart ─────────────────────────────────────────
    # For each post-critical position, plot mean ctrl vs. viol surprisal
    # across all mid-sentence pairs.
    max_post = max(
        len(d["ctrl_pairs"]) - d["critical_idx"] - 1 for d in mid_data
    )
    offsets     = list(range(1, max_post + 1))
    mean_ctrl_s = []
    mean_viol_s = []

    for offset in offsets:
        c_vals, v_vals = [], []
        for d in mid_data:
            ci = d["critical_idx"]
            cp = d["ctrl_pairs"]
            vp = d["viol_pairs"]
            if ci + offset < len(cp):
                c_vals.append(cp[ci + offset][1])
            if ci + offset < len(vp):
                v_vals.append(vp[ci + offset][1])
        mean_ctrl_s.append(np.mean(c_vals) if c_vals else 0.0)
        mean_viol_s.append(np.mean(v_vals) if v_vals else 0.0)

    x  = np.arange(len(offsets))
    bw = 0.35
    ax_b.bar(x - bw / 2, mean_ctrl_s, bw, color="#2166AC",
             alpha=0.8, label="Control")
    ax_b.bar(x + bw / 2, mean_viol_s, bw, color="#D6604D",
             alpha=0.8, label="Violation")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"+{o} word" for o in offsets], fontsize=9)
    ax_b.set_xlabel("Position relative to critical word", fontsize=9)
    ax_b.set_ylabel("Mean surprisal (bits)", fontsize=9)
    ax_b.set_title(
        f"Exp. B — Post-critical spillover (n={len(mid_data)} pairs)\n"
        f"Mean surprisal at each post-critical word position",
        fontsize=9,
    )
    ax_b.legend(fontsize=8)
    ax_b.grid(alpha=0.25, axis="y", linestyle=":")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {output_path}")
    plt.close(fig)


def build_model_comparison_figure(
    comparison: list[dict],
    output_path: Path,
) -> None:
    """
    Bar chart comparing mean critical-word surprisal gap across models.
    comparison = [{"model": str, "mean_gap": float, "std_gap": float, "cohen_d": float}, ...]
    """
    if not comparison:
        return

    names    = [c["model"].split("/")[-1] for c in comparison]
    gaps     = [c["mean_gap"]  for c in comparison]
    errs     = [c["std_gap"]   for c in comparison]
    cohen_ds = [c["cohen_d"]   for c in comparison]

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.8), 5),
                           constrained_layout=True)
    x  = np.arange(len(names))
    bars = ax.bar(x, gaps, yerr=errs, capsize=5,
                  color="#4C72B0", alpha=0.85, error_kw={"linewidth": 1.5})

    for bar, d in zip(bars, cohen_ds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(errs) * 0.15,
                f"d={d:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Mean surprisal gap  (violation − control, bits)", fontsize=9)
    ax.set_title(
        "Model Comparison — Artificial N400 Gap at Critical Word\n"
        "(error bars = SD;  d = Cohen's d)",
        fontsize=11, fontweight="bold",
    )
    ax.grid(alpha=0.25, axis="y", linestyle=":")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {output_path}")
    plt.close(fig)


# =============================================================================
# Console Output
# =============================================================================

def print_table(
    ctrl_pairs:   list[tuple[str, float]],
    viol_pairs:   list[tuple[str, float]],
    critical_idx: int,
) -> None:
    hdr = f"  {'Word (ctrl)':<18} {'Ctrl bits':>10}   {'Word (viol)':<18} {'Viol bits':>10}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for i, ((cw, cs), (vw, vs)) in enumerate(zip(ctrl_pairs, viol_pairs)):
        marker = "  <- CRITICAL" if i == critical_idx else ""
        print(f"  {cw:<18} {cs:>10.3f}   {vw:<18} {vs:>10.3f}{marker}")


# =============================================================================
# Experiment C & D helpers
# =============================================================================

def get_critical_surprisal(
    sentence:      str,
    critical_word: str,
    tokenizer:     PreTrainedTokenizerBase,
    model:         PreTrainedModel,
    device:        torch.device,
) -> float:
    """Return the surprisal (bits) of critical_word inside sentence."""
    pairs = get_word_surprisals(sentence, tokenizer, model, device)
    words = [w for w, _ in pairs]
    try:
        idx = _find_critical_index(words, critical_word)
        return pairs[idx][1]
    except ValueError:
        warnings.warn(f"Critical word {critical_word!r} not found in: {words}")
        return 0.0


def run_anchor_experiment(
    anchor_list: list[dict],
    tokenizer:   PreTrainedTokenizerBase,
    model:       PreTrainedModel,
    device:      torch.device,
) -> list[dict]:
    """
    For each anchor entry compute ctrl/viol surprisal at the critical position.

    Uses position-based lookup (same word index in both sentences) rather than
    name-based lookup.  The control and violation sentences are structurally
    identical; only the final content word differs.  Looking up by the control
    word name fails for the violation sentence because the violation word has a
    different spelling (e.g. "milk" is not in "...drank the warm cement.").
    """
    results = []
    for entry in anchor_list:
        ctrl_pairs = get_word_surprisals(entry["control"],   tokenizer, model, device)
        viol_pairs = get_word_surprisals(entry["violation"],  tokenizer, model, device)
        ctrl_words = [w for w, _ in ctrl_pairs]

        try:
            ci = _find_critical_index(ctrl_words, entry["critical_word"])
        except ValueError:
            warnings.warn(f"Anchor '{entry['anchor']}': critical word not found — using last word.")
            ci = len(ctrl_words) - 1

        ctrl_s = ctrl_pairs[ci][1]
        viol_s = viol_pairs[ci][1] if ci < len(viol_pairs) else 0.0
        gap    = viol_s - ctrl_s

        ctrl_word = ctrl_pairs[ci][0].strip(".,!?")
        viol_word = viol_pairs[ci][0].strip(".,!?") if ci < len(viol_pairs) else "?"
        print(f"    {entry['anchor']:<14}  "
              f"ctrl={ctrl_s:6.2f} ({ctrl_word})  "
              f"viol={viol_s:6.2f} ({viol_word})  gap={gap:+6.2f}")
        results.append({
            "anchor": entry["anchor"],
            "ctrl":   ctrl_s,
            "viol":   viol_s,
            "gap":    gap,
        })
    return sorted(results, key=lambda r: r["gap"], reverse=True)


def run_progressive_experiment(
    chains:    list[dict],
    tokenizer: PreTrainedTokenizerBase,
    model:     PreTrainedModel,
    device:    torch.device,
) -> list[dict]:
    """
    For each chain, compute ctrl and viol surprisal at every context level.
    Returns list of chain result dicts ready for plotting.
    """
    chain_results = []
    for chain in chains:
        print(f"\n  {chain['name']}")
        levels, ctrl_vals, viol_vals = [], [], []
        for lv in chain["levels"]:
            ctrl_s = get_critical_surprisal(
                lv["control"],   chain["critical_ctrl"], tokenizer, model, device)
            viol_s = get_critical_surprisal(
                lv["violation"], chain["critical_viol"], tokenizer, model, device)
            print(f"    {lv['label'].split(chr(10))[0]}  ctrl={ctrl_s:6.2f}  viol={viol_s:6.2f}  gap={viol_s-ctrl_s:+6.2f}")
            levels.append(lv["label"])
            ctrl_vals.append(ctrl_s)
            viol_vals.append(viol_s)
        chain_results.append({
            "name":         chain["name"],
            "ctrl_word":    chain["critical_ctrl"],
            "viol_word":    chain["critical_viol"],
            "level_labels": levels,
            "ctrl_vals":    ctrl_vals,
            "viol_vals":    viol_vals,
        })
    return chain_results


# =============================================================================
# Experiment C & D figure builders
# =============================================================================

def build_anchor_figure(
    results_human:  list[dict],
    results_animal: list[dict],
    results_plant:  list[dict],
    results_solid:  list[dict],
    results_liquid: list[dict],
    output_path:    Path,
    model_name:     str = MODEL_NAME,
) -> None:
    """
    Five per-category panels (horizontal bar charts) + one summary panel.
    Living groups: human, animal, plant.  Non-living groups: solid, liquid.
    Summary panel compares mean gap across all five categories.
    """
    groups = [results_human, results_animal, results_plant, results_solid, results_liquid]
    titles = [
        "1A — Human\n(drank warm milk / cement)",
        "1B — Animal\n(ate fresh fish / algebra)",
        "1C — Plant\n(grew tall in garden / symphony)",
        "1D — Solid object\n(sank to bottom of lake / justice)",
        "1E — Liquid\n(flowed through narrow pipe / democracy)",
    ]
    category_labels = ["Human", "Animal", "Plant", "Solid\nobject", "Liquid"]
    living_mask     = [True,    True,     True,    False,         False]

    # Layout: 2 rows.  Top row = 5 per-category panels.  Bottom row = 1 summary (centred).
    fig = plt.figure(figsize=(22, 12), constrained_layout=True)
    gs  = fig.add_gridspec(2, 5, height_ratios=[3, 1.6])

    top_axes = [fig.add_subplot(gs[0, i]) for i in range(5)]
    sum_ax   = fig.add_subplot(gs[1, 1:4])   # centred across middle three columns

    short = model_name.split("/")[-1]
    fig.suptitle(
        f"Experiment C — Anchor Word Effect  ({short})\n"
        f"Hypothesis: living anchors create tighter semantic fields → larger surprisal gaps",
        fontsize=13, fontweight="bold",
    )

    # ── Per-category bar charts ──────────────────────────────────────────────
    for ax, group, title in zip(top_axes, groups, titles):
        anchors = [r["anchor"] for r in group]
        ctrl_v  = [r["ctrl"]   for r in group]
        viol_v  = [r["viol"]   for r in group]
        gaps    = [r["gap"]    for r in group]
        y       = np.arange(len(anchors))
        bw      = 0.35

        ax.barh(y + bw / 2, ctrl_v, bw, color="#2166AC", alpha=0.85, label="Control")
        ax.barh(y - bw / 2, viol_v, bw, color="#D6604D", alpha=0.85, label="Violation")

        x_max = max(viol_v + ctrl_v) * 1.02
        for yi, gap in zip(y, gaps):
            ax.text(x_max, yi, f"Δ{gap:+.1f}", va="center", fontsize=7,
                    color="#333333", fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels(anchors, fontsize=7.5)
        ax.set_xlabel("Surprisal (bits)", fontsize=7.5)
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.22, axis="x", linestyle=":")
        ax.set_xlim(0, x_max * 1.22)

    # ── Summary panel: mean gap per category ────────────────────────────────
    mean_gaps = [np.mean([r["gap"] for r in g]) for g in groups]
    sd_gaps   = [np.std([r["gap"] for r in g], ddof=1) if len(g) > 1 else 0.0 for g in groups]
    bar_colors = ["#4DAF4A" if lv else "#FF7F00" for lv in living_mask]

    bars = sum_ax.bar(category_labels, mean_gaps, yerr=sd_gaps, capsize=5,
                      color=bar_colors, alpha=0.82, edgecolor="white", linewidth=0.8)
    for bar, mg in zip(bars, mean_gaps):
        sum_ax.text(bar.get_x() + bar.get_width() / 2, mg + 0.4, f"{mg:.1f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Boundary line between living and non-living
    sum_ax.axvline(x=2.5, color="black", linestyle="--", linewidth=1.2, alpha=0.6)
    sum_ax.text(1.0, max(mean_gaps) * 1.02, "← Living", ha="center", fontsize=8, color="#4DAF4A")
    sum_ax.text(3.5, max(mean_gaps) * 1.02, "Non-living →", ha="center", fontsize=8, color="#FF7F00")

    sum_ax.set_ylabel("Mean gap (bits)", fontsize=9)
    sum_ax.set_title("Summary — Mean surprisal gap by animacy category\n"
                     "(error bars = 1 SD)", fontsize=9, fontweight="bold")
    sum_ax.grid(alpha=0.25, axis="y", linestyle=":")
    sum_ax.set_ylim(0, max(mean_gaps) * 1.18)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {output_path}")
    plt.close(fig)


def build_progressive_figure(
    chain_results: list[dict],
    output_path:   Path,
    model_name:    str = MODEL_NAME,
) -> None:
    """
    Three-panel line plot (one per chain).
    X-axis = context level L1→L5.  Two lines per panel: control word (blue,
    should fall) and violation word (red, should rise).  Shaded area between
    them shows the widening gap — the core result of Experiment D.
    """
    n = len(chain_results)
    fig, axes = plt.subplots(n, 1, figsize=(10, 4.2 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]

    short = model_name.split("/")[-1]
    fig.suptitle(
        f"Experiment D — Progressive Context Richness  ({short})\n"
        f"Does richer context widen the N400 surprisal gap?",
        fontsize=12, fontweight="bold",
    )

    for ax, chain in zip(axes, chain_results):
        labels  = chain["level_labels"]
        ctrl_v  = chain["ctrl_vals"]
        viol_v  = chain["viol_vals"]
        x       = np.arange(len(labels))

        ax.plot(x, ctrl_v, "o-", color="#2166AC", linewidth=2.2, markersize=7,
                label=f"Control word: \"{chain['ctrl_word']}\"")
        ax.plot(x, viol_v, "s-", color="#D6604D", linewidth=2.2, markersize=7,
                label=f"Violation word: \"{chain['viol_word']}\"")
        ax.fill_between(x, ctrl_v, viol_v, alpha=0.15, color="#D6604D")

        # Annotate the gap at each level
        for xi, cv, vv in zip(x, ctrl_v, viol_v):
            gap = vv - cv
            mid = (cv + vv) / 2
            ax.annotate(f"Δ{gap:.1f}", xy=(xi, mid),
                        ha="center", va="center", fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Surprisal at target word (bits)", fontsize=8.5)
        ax.set_title(chain["name"], fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.25, linestyle=":")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {output_path}")
    plt.close(fig)


# =============================================================================
# Main Pipeline
# =============================================================================

def _process_pairs(
    pairs:     list[dict],
    tokenizer: PreTrainedTokenizerBase,
    model:     PreTrainedModel,
    device:    torch.device,
) -> list[dict]:
    """Run surprisal extraction for a list of sentence pairs."""
    results = []
    for pair in pairs:
        print(f"\n{'=' * 64}")
        print(f"  {pair['title']}")

        ctrl_pairs = get_word_surprisals(pair["control"],   tokenizer, model, device)
        viol_pairs = get_word_surprisals(pair["violation"], tokenizer, model, device)
        ctrl_words = [w for w, _ in ctrl_pairs]

        try:
            ci = _find_critical_index(ctrl_words, pair["critical_word"])
        except ValueError as exc:
            warnings.warn(f"{exc} — using second-to-last word.")
            ci = max(0, len(ctrl_words) - 2)

        print()
        print_table(ctrl_pairs, viol_pairs, ci)

        results.append({
            "ctrl_pairs":    ctrl_pairs,
            "viol_pairs":    viol_pairs,
            "critical_idx":  ci,
            "ctrl_critical": ctrl_pairs[ci][1],
            "viol_critical": viol_pairs[ci][1],
            "title":         pair["title"],
            "category":      pair.get("category", ""),
        })
    return results


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model, device = load_model()

    # ── Experiment A: End-sentence ────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  EXPERIMENT A — End-sentence violations (15 pairs)")
    end_data = _process_pairs(SENTENCE_PAIRS_END, tokenizer, model, device)

    stats_end = compute_group_statistics(
        [d["ctrl_critical"] for d in end_data],
        [d["viol_critical"] for d in end_data],
    )
    print_statistics_report("Experiment A — End-sentence", stats_end)

    build_waveform_figure(
        end_data,
        OUTPUT_DIR / "expA_waveforms.png",
        model_name=MODEL_NAME,
    )

    # ── Experiment B: Mid-sentence (spillover) ────────────────────────────────
    print("\n" + "=" * 64)
    print("  EXPERIMENT B — Mid-sentence violations + spillover (5 pairs)")
    mid_data = _process_pairs(SENTENCE_PAIRS_MID, tokenizer, model, device)

    stats_mid = compute_group_statistics(
        [d["ctrl_critical"] for d in mid_data],
        [d["viol_critical"] for d in mid_data],
    )
    print_statistics_report("Experiment B — Mid-sentence", stats_mid)

    build_waveform_figure(
        mid_data,
        OUTPUT_DIR / "expB_waveforms_spillover.png",
        model_name=MODEL_NAME,
        show_spillover=True,
    )

    # ── Combined statistics figure ────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  Generating statistics figure ...")
    build_statistics_figure(
        end_data, mid_data,
        OUTPUT_DIR / "statistics_summary.png",
        model_name=MODEL_NAME,
    )

    # ── Optional multi-model comparison ──────────────────────────────────────
    if RUN_MODEL_COMPARISON:
        print("\n" + "=" * 64)
        print("  MULTI-MODEL COMPARISON")
        comparison_results = []
        for model_id in MODELS_TO_COMPARE:
            print(f"\n  --- {model_id} ---")
            try:
                tok2, mdl2, dev2 = load_model(model_id)
                data2 = _process_pairs(SENTENCE_PAIRS_END, tok2, mdl2, dev2)
                s2    = compute_group_statistics(
                    [d["ctrl_critical"] for d in data2],
                    [d["viol_critical"] for d in data2],
                )
                comparison_results.append({
                    "model":    model_id,
                    "mean_gap": s2["mean_gap"],
                    "std_gap":  s2["std_gap"],
                    "cohen_d":  s2["cohen_d"],
                })
                del tok2, mdl2    # free memory before next model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:
                warnings.warn(f"Skipping {model_id}: {exc}")

        build_model_comparison_figure(
            comparison_results,
            OUTPUT_DIR / "model_comparison.png",
        )

    # ── Experiment C: Anchor Word Effect ─────────────────────────────────────
    print("\n" + "=" * 64)
    print("  EXPERIMENT C — Anchor Word Effect")

    print("\n  1A — Human anchors")
    res_human  = run_anchor_experiment(ANCHOR_HUMAN,  tokenizer, model, device)
    print("\n  1B — Animal anchors")
    res_animal = run_anchor_experiment(ANCHOR_ANIMAL, tokenizer, model, device)
    print("\n  1C — Plant anchors")
    res_plant  = run_anchor_experiment(ANCHOR_PLANT,  tokenizer, model, device)
    print("\n  1D — Solid inanimate anchors")
    res_solid  = run_anchor_experiment(ANCHOR_SOLID,  tokenizer, model, device)
    print("\n  1E — Liquid anchors")
    res_liquid = run_anchor_experiment(ANCHOR_LIQUID, tokenizer, model, device)

    build_anchor_figure(
        res_human, res_animal, res_plant, res_solid, res_liquid,
        OUTPUT_DIR / "expC_anchor_effect.png",
        model_name=MODEL_NAME,
    )

    # Print compact cross-category stats
    all_cat = [("Human",  res_human), ("Animal", res_animal), ("Plant",  res_plant),
               ("Solid",  res_solid), ("Liquid", res_liquid)]
    print("\n  Cross-category gap summary:")
    for label, results in all_cat:
        gaps = [r["gap"] for r in results]
        print(f"  {label:<8}  mean gap = {np.mean(gaps):.2f}  SD = {np.std(gaps, ddof=1):.2f}  "
              f"max = {max(gaps):.2f} ({max(results, key=lambda r: r['gap'])['anchor']})")

    # ── Experiment D: Progressive Context Richness ────────────────────────────
    print("\n" + "=" * 64)
    print("  EXPERIMENT D — Progressive Context Richness (3 chains × 5 levels)")
    chain_results = run_progressive_experiment(
        PROGRESSIVE_CHAINS, tokenizer, model, device)

    build_progressive_figure(
        chain_results,
        OUTPUT_DIR / "expD_progressive_context.png",
        model_name=MODEL_NAME,
    )

    print(f"\n{'=' * 64}")
    print(f"Done.  All outputs saved to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
