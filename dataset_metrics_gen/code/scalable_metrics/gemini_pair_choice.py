# -*- coding: utf-8 -*-
"""Gemini pair-choice validation: 'which rendition sounds more sarcastic?'

For each of the 100 matched ORIGINAL pairs (same text, sarcastic vs forced-neutral
render), ask Gemini flash-lite twice (A,B and B,A order) which sounds more
sarcastic. Audio-understanding only -> NO TTS quota. Resume-safe cache.
Usage: python gemini_pair_choice.py [max_seconds=260]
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
CACHE = "pair_choice.json"
ROOT = os.path.dirname(os.getcwd())
N_PAIRS = 100

Q = ("You will hear TWO renditions of the SAME Telugu two-turn dialogue. "
     "Which rendition sounds MORE SARCASTIC in its delivery (tone, not words)? "
     "Answer ONLY JSON: {\"more_sarcastic\": \"first\" | \"second\" | \"same\"}")


def ask(path1, path2):
    parts = [Q]
    for p in (path1, path2):
        with open(p, "rb") as f:
            parts.append(types.Part.from_bytes(data=f.read(), mime_type="audio/mp3"))
    r = client.models.generate_content(model=MODEL, contents=parts,
                                       config={"response_mime_type": "application/json",
                                               "temperature": 0.0})
    raw = r.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    return str(json.loads(raw).get("more_sarcastic", "same")).lower()


def sar_path(i):
    return os.path.join(ROOT, "output_audio_sarcastic", f"sample_{i:03d}.mp3")


def neu_path(i):
    return os.path.join(ROOT, "output_audio_normal_tone", f"sample_{i:03d}.mp3")


def main(max_seconds=260):
    t0 = time.time()
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    n_new = 0
    for i in range(1, N_PAIRS + 1):
        s, n = sar_path(i), neu_path(i)
        if not (os.path.exists(s) and os.path.exists(n)):
            continue
        for order in ("AB", "BA"):
            key = f"{i}:{order}"
            if key in cache:
                continue
            if time.time() - t0 > max_seconds:
                with open(CACHE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, indent=1)
                print(f"time budget; {n_new} judgments; rerun", flush=True)
                return
            try:
                if order == "AB":
                    v = ask(s, n)
                else:
                    v = ask(n, s)
                cache[key] = v
                n_new += 1
                time.sleep(0.3)
            except Exception as e:
                print(f"FAIL {key}: {e}", flush=True)
                time.sleep(2.0)
        if i % 10 == 0:
            with open(CACHE, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=1)
            print(f"pair {i}/100 done", flush=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)
    print(f"ALL DONE: {n_new} judgments; cache {len(cache)}/200")


if __name__ == "__main__":
    main(max_seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 260)
