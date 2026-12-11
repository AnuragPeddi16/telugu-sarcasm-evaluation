# -*- coding: utf-8 -*-
"""Gemini naturalness MOS (1-5) for 60 ORIGINAL clips (lines 1-30, both renderings).

Purpose: pseudo-human reference for validating DNSMOS as a scalable quality
metric (correlate DNSMOS OVRL/SIG vs Gemini MOS; SRCC). Audio understanding
only -> NO TTS quota. Resume-safe cache: gemini_mos.json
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
CACHE = "gemini_mos2.json"
ROOT = os.path.dirname(os.getcwd())
N_LINES = 30

Q = ("You are a strict speech-quality rater following ITU-T P.800 style MOS. "
     "Anchors: 5 = indistinguishable from natural human studio speech; 4 = natural with "
     "minor synthetic quirks; 3 = noticeably synthetic/flat or small artifacts; "
     "2 = clearly artificial, awkward prosody; 1 = unintelligible or broken audio. "
     "Most TTS systems score 3-4; be discriminating, do not default to 5. "
     "Listen to this Telugu speech and rate its naturalness. "
     "Answer ONLY JSON: {\"naturalness_mos\": <float 1-5>, \"reason\": \"<10 words>\"}")


conds = {"sarcastic": "output_audio_sarcastic",
         "neutral_tone": "output_audio_normal_tone"}


def main(max_seconds=260):
    t0 = time.time()
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    n_new = 0
    for cond, folder in conds.items():
        for i in range(1, N_LINES + 1):
            key = f"{cond}:{i}"
            if key in cache:
                continue
            p = os.path.join(ROOT, folder, f"sample_{i:03d}.mp3")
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
                mos = float(json.loads(raw)["naturalness_mos"])
                cache[key] = mos
                n_new += 1
                time.sleep(0.3)
            except Exception as e:
                print(f"FAIL {key}: {e}", flush=True)
                time.sleep(2.0)
        if cond == "sarcastic":
            with open(CACHE, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=1)
            print("sarcastic batch done", flush=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)
    print(f"ALL DONE: {n_new} ratings; cache {len(cache)}/60")


if __name__ == "__main__":
    main(max_seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 260)
