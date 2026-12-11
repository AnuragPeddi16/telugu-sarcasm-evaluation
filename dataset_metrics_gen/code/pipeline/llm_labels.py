# -*- coding: utf-8 -*-
"""Stage 3b: LLM text-side sarcasm-cue labels (Gemini) -> llm_labels.json

For each line of telugu_sarcasm_tts_formatted.txt, ask Gemini whether the
sarcastic meaning is evident from the TEXT ALONE (semantic-cue strength).
Used to stratify paired prosody contrast per Li et al. (Interspeech 2024):
prosodic marking should matter more when semantics are 'sarcastically opaque'.

Resume-safe: results cached in llm_labels.json keyed by line number.
Usage: python llm_labels.py [max_seconds=240] [limit]
"""
import json
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()
import google.genai as genai  # noqa: E402

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"
CACHE = "llm_labels.json"
INPUT = "telugu_sarcasm_tts_formatted.txt"

PROMPT = """Analyze this Telugu dialogue line: "{text}"

Question: If you ONLY read this text (no audio, no tone), is the line
sarcastic/ironic on its face? Judge purely from wording, exaggeration,
absurd claims, or ironic phrasing.

Return ONLY JSON: {{"sarcastic_from_text": true/false, "confidence": 0.0-1.0}}
"""


def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(c):
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=1)


def judge(text):
    r = client.models.generate_content(
        model=MODEL,
        contents=PROMPT.format(text=text),
        config={"response_mime_type": "application/json",
                "temperature": 0.0},
    )
    raw = r.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    d = json.loads(raw)
    return {"sarcastic_from_text": bool(d.get("sarcastic_from_text")),
            "confidence": float(d.get("confidence", 0.5))}


def main(max_seconds=240, limit=None, max_line=400):
    t0 = time.time()
    with open(INPUT, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    lines = lines[:max_line]  # only lines that can have generated audio
    cache = load_cache()
    n_new = 0
    for i, text in enumerate(lines, 1):
        if str(i) in cache:
            continue
        if limit and n_new >= limit:
            break
        if time.time() - t0 > max_seconds:
            print(f"time budget reached; {n_new} new labels; rerun to continue", flush=True)
            save_cache(cache)
            return
        try:
            res = judge(text)
            cache[str(i)] = res
            n_new += 1
            if n_new % 10 == 0:
                save_cache(cache)
                print(f"labeled {i}/{len(lines)}", flush=True)
            time.sleep(0.2)
        except Exception as e:
            print(f"FAIL line {i}: {e}", flush=True)
            time.sleep(1.0)
    save_cache(cache)
    print(f"ALL DONE: {n_new} new labels; cache has {len(cache)}", flush=True)


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(max_seconds=sec, limit=lim)
