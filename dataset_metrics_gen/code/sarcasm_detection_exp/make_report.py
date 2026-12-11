# -*- coding: utf-8 -*-
"""EXPERIMENT_REPORT.md synthesizer. Run after all stages."""
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def read(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return "(missing)"

R = []
R.append("# Experiment Report: Does Gemini target characteristics in its sarcasm generation & detection?\n")
R.append("**Setup.** 12 NEW Telugu two-turn sarcastic dialogues (Gemini text model), rendered in 5 matched "
         "conditions on identical text (60 TTS calls, within quota): `sarcastic` (default '[sarcastic tone]' "
         "marker), `neutral_tone` (forced neutral style), `exaggerated` (explicit drawl instruction), "
         "`deadpan` (explicit flat instruction), `normal_rewrite` (text sincerely rewritten). Unlike the "
         "original pipeline, every pass-1 parse (turns + markers Gemini chose) was logged. "
         "Analysis: parent-pipeline features + DNSMOS + sklearn detectors + Gemini-as-judge.\n")

R.append("\n## 1. Generation-side: what Gemini does when asked to be sarcastic\n")
R.append(read("outputs/pass1_summary.txt"))
R.append("""
**Observations (pass-1 / "when it decides to be sarcastic"):**
- Marker compliance is perfect (12/12 lines, marker always on the reply turn) — the marker
  mechanism is deterministic *given the instruction*: "deciding to be sarcastic" happens in
  our prompt, not in Gemini's judgment of the line.
- `neutral_tone` run shows pass-1 wobble: speaker assignment changed in some lines
  (Female 16 / Male 8 vs 12/12 elsewhere) — dialogue parsing is not stable across conditions.
- `normal_rewrite` rewrites genuinely change meaning (absurd claims -> sincere excuses),
  so the sincere condition differs in BOTH text and prosody.
""")

R.append("\n## 2. Acoustic side: does the TTS actually differentiate the styles?\n")
R.append(read("outputs/style_analysis.md"))
R.append("""
**Observations (acoustics, identical text):**
- `[sarcastic tone]` alone produces almost NO acoustic change vs forced-neutral
  (separability 41.7% = chance). The generic marker is acoustically vacuous.
- Explicit prosody instructions DO work: `exaggerated drawl` is strongly differentiated
  (79.2% vs neutral; slower speech, longer duration, lower voiced ratio, more silence).
- `deadpan` vs `neutral` is barely separable (45.8%) — expected: deadpan IS near-neutral
  delivery; its one strong cue is energy rhythm (nPVI +0.93).
- **Consistent sarcasm signature Gemini does use: voice quality.** All sarcastic variants are
  MORE creaky than neutral (creaky ratio d = -0.80..-1.23) and place the loudness peak EARLIER
  (loudness-peak-position d = +0.94..+1.33 vs neutral). Pitch-range differences are modest.
- Quality cost is small: DNSMOS OVRL 3.27-3.39 across all conditions.
""")

R.append("\n## 3. Detection side (learned detectors): transfer between cohorts\n")
R.append(read("outputs/detection_report.md"))
R.append("""
**Observations (learned detection):**
- Honest same-text numbers: original matched pairs ~**58.5% bal-acc, AUC 62%** (weak but above
  chance; the earlier '50%' estimate was an underfit artifact of the hand-rolled optimizer —
  corrected with sklearn GroupKFold). Class-imbalanced accuracies (79%/70%) are inflated by
  majority-class prediction; rely on balanced accuracy / AUC.
- Cross-cohort transfer is weak (E1/E1b AUC 0.56/0.59): Gemini's sarcasm prosody is NOT a
  stable acoustic pattern across different lines — each rendering's 'sarcasm' is largely ad hoc.
- E2 (train original -> test new) AUC 0.73 shows *some* shared signal (the creak/voice-quality
  axis), but threshold calibration does not transfer (acc 54%).
- What detectors rely on (E3): spectral flatness, F0 jump rate, rate variability, jitter —
  voice-quality/roughness features, NOT classic pitch-range exaggeration. Matches the paired-d
  analysis (creak is the one robust sarcastic cue Gemini produces).
- E4: the three sarcasm flavors are separable above chance (50% vs 33%).
""")

R.append("\n## 4. Detection side (Gemini-as-judge): does Gemini hear its own sarcasm?\n")
R.append(read("outputs/gemini_judge_analysis.md"))
R.append("""
**Observations (judge factorial, 8 matched pairs):**
- text-only: 50% acc, sar-recall 88% — Gemini calls almost any sarcastic-WORDING reply
  sarcastic from text alone; identical text across conditions => text cannot separate
  the renderings (as designed).
- audio-only: 56% acc but sar-recall 25% vs neutral-recall 88% — **anti-correlated with the
  intended condition**: Gemini hears the FORCED-NEUTRAL renders as sarcastic! The most
  plausible reading: flat delivery of an absurd/sarcastic statement *is* deadpan sarcasm,
  which a listener recognizes — while Gemini's own '[sarcastic tone]' renderings are not
  recognizable as sarcastic even to Gemini.
- Verdicts flip between text and audio in 11/16 pairs — modality dominates Gemini's judgment.
""")

R.append("\n## 5. What it signifies (bottom line)\n")
R.append("""
1. **"When does Gemini decide to be sarcastic?"** — In our pipeline, never autonomously:
   sarcasm marking is fully prompt-driven (12/12 marker compliance); pass-1 only wobbles on
   speaker assignment. Gemini-level sarcasm *decisions* must be elicited explicitly (as in
   our text-cue labels) and then human-verified.
2. **"What characteristics does Gemini target in sarcastic generation?"** — With the generic
   marker: essentially none measurable (why our benchmark's sar vs neutral-tone pairs are
   near-indistinguishable). With explicit prosody instructions: real, targeted changes (slow
   drawl, pauses, and consistently **creaky voice quality + early loudness peak**).
   Recommendation for dataset v2: use *specific* prosody directives, not '[sarcastic tone]'.
3. **"Is Gemini's sarcasm detectable?"** — By small feature-based detectors: barely (AUC 62%
   within-cohort; no cross-cohort transfer). By Gemini itself (audio): no — its judgment is
   transcript-dominated and reads flat sarcasm-text deliveries as deadpan sarcasm. Both facts
   justify the benchmark's design: prosody-only sarcasm in Telugu needs HUMAN perceptual
   evaluation, and LLM judges must be validated against humans (VākQA lesson).
4. **Benchmark implications:** (a) report balanced accuracy/AUC, never raw accuracy under
   imbalance; (b) treat forced-neutral renders of sarcastic text as an explicit DEADPAN
   condition — the 'neutral' contrast is partially confounded by design; (c) quota budgeting
   works: 60/100 TTS calls used today.
""")

with open("EXPERIMENT_REPORT.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print("wrote EXPERIMENT_REPORT.md")
