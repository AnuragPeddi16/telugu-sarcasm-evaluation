# Telugu Sarcasm TTS Benchmark — Code & Results

BTP project: a benchmark of Telugu speech recordings (matched sarcastic–neutral pairs,
plus sincere rewrites) generated with Gemini TTS, plus an evaluation suite of automated
metrics for expressive/sarcastic speech.

This folder contains only the final code and result tables (no audio, no dataset
text).

## Layout

```
submission/
├── requirements.txt        # pip freeze of the project venv (Python 3.13)
├── code/
│   ├── pipeline/           # full automated metric pipeline (root scripts)
│   ├── generation/         # Gemini TTS dataset construction scripts
│   ├── sarcasm_detection_exp/  # graded-flavor experiment suite
│   ├── scalable_metrics/   # no-human scalable metrics + Gemini-proxy validation
│   ├── non_gemini/         # Edge-TTS / gTTS vendor comparison
│   └── dataset_extension/  # neutral-side batch generation (lines 101–130)
└── results/                # CSV/JSON result tables + generated analysis outputs
```

## code/

### `pipeline/` — automated metric pipeline (run order)

```
python prep_audio.py          # 1) mp3 -> 16 kHz mono WAV cache (cache_wav/)
python features.py            # 2) prosody/voice-quality features -> features.csv
python features2.py           # 3) rhythm/pause/contour extras -> features2.csv
python quality_mos.py         # 4) DNSMOS -> dnsmos.csv
python asr_cer.py             # 5) Whisper large-v3-turbo ASR + CER -> transcriptions.csv (GPU)
python llm_labels.py          # 6) Gemini text-cue labels -> llm_labels.json
python aggregate_ext.py       # 7) stats, Cohen's d, paired contrasts -> pairs.csv
```

Every script is resumable and time-budgeted; rerun until it reports nothing pending.

### `generation/` — dataset construction (Gemini TTS)

- `google_tts_sarcastic_final.py` — sarcastic delivery of sarcastic text (Side A)
- `google_tts_normal_tone_final.py` — forced-neutral delivery of the SAME text (Side B)
- `google_tts_normal_final.py` — sincere rewritten text, sincere delivery (Side C)

All use TTS model `gemini-3.8-flash-tts` + text model `gemini-3.5-flash-lite`,
are resume-safe (generation tracker JSON), and require `GEMINI_API_KEY` in a `.env`.

### `sarcasm_detection_exp/`

12 new Telugu dialogues x 5 delivery conditions (sarcastic / neutral_tone / deadpan /
exaggerated / normal_rewrite): `gen_lines.py` (dialogue generation) → `gen_audio.py`
(rendering) → `features_new.py` + `analyze_styles.py` (style separability) →
`detect_experiment.py` (LOO logistic detectors) → `gemini_judge.py` (Gemini-as-judge
factorial: text/audio/both) → `judge_analysis.py` / `pass1_summary.py` → `make_report.py`.

### `scalable_metrics/`

- `pair_scores.py` — automatic per-pair sarcasm-contrast score S (all 130 pairs)
- `gemini_pair_choice.py` — Gemini A/B pair-choice validation (100 original pairs)
- `gemini_mos.py` — Gemini naturalness MOS (60 clips) to validate DNSMOS
- `gemini_humor.py` — Gemini funniness/sarcasm ratings (trade-off analysis)
- `ordinal_score.py` — learned ordinal sarcasm-intensity model v2 (pair_intensity.csv)
- `humor_tradeoff.py` — funniness vs sarcasm-marking trade-off
- `validate_scalable.py` — overall validation report (validations.csv)

### `non_gemini/`

Edge-TTS + gTTS renders of the same texts: `edge_tts_gen.py` / `gtts_gen.py` →
`edge_features.py` → `neutral_anchor.py` (true-neutral anchor test) →
`vendor_matrix.py`. `dl_model.py` is the watchdog-resume HF model downloader.

### `dataset_extension/`

`gen_neutral_batch.py` — batch generation of neutral renders for lines 101–130
(resume-safe; pass-1 parse logs). The +30 extension renders were generated but are
kept separate from the merged benchmark tables.

## results/

| File | Content |
|---|---|
| `results/*.csv`, `llm_labels.json` | full-benchmark metric tables: prosody/voice-quality (`features.csv`), rhythm/pause/contour (`features2.csv`), DNSMOS (`dnsmos.csv`), ASR/CER via Whisper large-v3-turbo (`transcriptions.csv`; `transcriptions_whispersmall.csv` = whisper-small sanity check), per-pair stats + Cohen's d + separability (`pairs.csv`), Gemini text-cue labels (`llm_labels.json`) |

| `results/sarcasm_detection_exp/` | `features_new.csv`, `dnsmos_new.csv`, `gemini_judge.json` (judge factorial cache), `new_lines.json` (the 12 generated dialogues), `outputs/` (style analysis, detection report, judge analysis, pass-1 summary) |
| `results/scalable_metrics/` | `pair_scores.csv`, `pair_intensity.csv` (v2 ordinal scores), `pair_choice.json` / `pair_choice_decoded.csv` (judge A/B cache), `validations.csv`, Gemini MOS/humor caches, `outputs/` (validation reports) |
| `results/non_gemini/` | `edge_features.csv`, `gtts_features.csv`, `outputs/` (vendor matrix, neutral-anchor, comparison) |

All tables are keyed by `style` + `line`, so any grouping (per-style, per-pair, pooled)
can be recomputed without re-running the audio stages.

## Reproducing

1. `pip install -r requirements.txt` (Python 3.13; see note on torch at the top).
   ffmpeg must be on PATH.
2. The dataset itself (audio mp3s + the two Telugu text files,
   `telugu_sarcasm_tts_formatted.txt` / `telugu_normal_tts_formatted.txt`) is not part
   of this code; it is released separately on HuggingFace
   (`btp-telugu-sarcasm-2026/telugu-sarcasm-samples`). Place the text files and the
   three `output_audio_*/` folders next to `code/pipeline/` to re-run the metric
   pipeline.
3. Gemini API calls (TTS generation, LLM labels, judge experiments) require
   `GEMINI_API_KEY` in a `.env` file next to the scripts.
4. Only the ASR stage (`asr_cer.py`) uses the GPU (Whisper large-v3-turbo); everything
   else runs on CPU.