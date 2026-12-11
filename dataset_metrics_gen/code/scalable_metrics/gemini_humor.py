# -*- coding: utf-8 -*-
"""Humor-axis probe (abstract: sarcasm vs regular humour): Gemini rates the
FUNNINESS (0-5) and perceived sarcasm (0-5) of each sarcastic-benchmark clip.
Anchored rubric + temp 0.7 (degeneracy-guarded). Resume-safe: gemini_humor.json
Usage: python gemini_humor.py [max_seconds=260] [n_lines=30]
"""
import json
import os
import sys
import time

from dotenv import load_dotenv

os.chdir(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()
import google.genai as genai  # noqa: E402
from google.genai import types  # noqa: E402

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"
CACHE = "gemini_humor.json"
ROOT = os.path.dirname(os.getcwd())

Q = ("Listen to this Telugu dialogue. Rate TWO things strictly (0-5 each; "
     "most speech is NOT funny - be discriminating):\n"
     "funniness: 0 = not funny at all .. 5 = genuinely hilarious;\n"
     "sarcasm: 0 = no sarcasm .. 5 = extreme sarcasm.\n"
     "Answer ONLY JSON: {\"funniness\": <0-5>, \"sarcasm\": <0-5>}")


def main(max_seconds=260, n_lines=30):
    t0 = time.time()
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    folder = os.path.join(ROOT, "output_audio_sarcastic")
    n_new = 0
    for i in range(1, n_lines + 1):
        key = str(i)
        if key in cache:
            continue
        p = os.path.join(folder, f"sample_{i:03d}.mp3")
        if not os.path.exists(p):
            continue
        if time.time() - t0 > max_seconds:
            with open(CACHE, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=1)
            print(f"time budget; {n_new} ratings; rerun", flush=True)
            return
        try:
            with open(p, "rb") as f:
                audio = types.Part.from_bytes(data=f.read(), mime_type="audio/mp3")
            r = client.models.generate_content(
                model=MODEL, contents=[audio, Q],
                config={"response_mime_type": "application/json", "temperature": 0.7})
            raw = r.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1].lstrip("json").strip()
            d = json.loads(raw)
            cache[key] = {"funniness": float(d["funniness"]),
                          "sarcasm": float(d["sarcasm"])}
            n_new += 1
            time.sleep(0.3)
        except Exception as e:
            print(f"FAIL {i}: {e}", flush=True)
            time.sleep(2.0)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)
    print(f"ALL DONE: {n_new} ratings; cache {len(cache)}/{n_lines}")


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 260
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    main(max_seconds=sec, n_lines=n)

pass
