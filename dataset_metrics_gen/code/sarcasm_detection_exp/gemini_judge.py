# -*- coding: utf-8 -*-
"""Gemini-as-sarcasm-detector: factorial text-only / audio-only / both.

Uses 8 matched ORIGINAL pairs (lines 1-8: sarcastic + neutral_tone renders of
the same text). Ground truth = rendering condition. Gemini flash-lite judges:
  (a) text only   -> "is this reply sarcastic from the words alone?"
  (b) audio only  -> "does the second speaker SOUND sarcastic?"
  (c) both        -> text + audio
No TTS quota used (flash-lite text/audio understanding).
Resume-safe cache: gemini_judge.json
"""
import json
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()
import google.genai as genai  # noqa: E402
from google.genai import types  # noqa: E402

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"
CACHE = "gemini_judge.json"
N_PAIRS = 8

TEXT_Q = ('Here is a Telugu two-turn dialogue: "{text}"\n'
          'Question: is the second speaker\'s reply sarcastic/ironic? '
          'Judge from the WORDS ALONE. Answer ONLY JSON: {{"sarcastic": true/false}}')
AUDIO_Q = ('Listen to this Telugu two-turn dialogue. Question: does the second speaker '
           'sound sarcastic (ironic delivery)? Judge from the SOUND/PROSODY. '
           'Answer ONLY JSON: {{"sarcastic": true/false}}')
BOTH_Q = ('Here is a Telugu two-turn dialogue (text + audio). Question: is the second '
          'speaker\'s reply sarcastic? You may use both wording and delivery. '
          'Answer ONLY JSON: {{"sarcastic": true/false}}')


def load_refs():
    sar = {}
    for path in (os.path.join(ROOT, "telugu_sarcasm_tts_formatted.txt"),):
        with open(path, encoding="utf-8") as f:
            for i, ln in enumerate(f, 1):
                if i <= N_PAIRS:
                    sar[i] = ln.strip()
    return sar


def ask(cond, text, audio_path):
    if cond == "text":
        parts = [TEXT_Q.format(text=text)]
    else:
        with open(audio_path, "rb") as f:
            data = f.read()
        audio_part = types.Part.from_bytes(data=data, mime_type="audio/mp3")
        parts = [audio_part, BOTH_Q if cond == "both" else AUDIO_Q]
    r = client.models.generate_content(model=MODEL, contents=parts,
                                       config={"response_mime_type": "application/json",
                                               "temperature": 0.0})
    raw = r.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    return bool(json.loads(raw).get("sarcastic"))


def main(max_seconds=280):
    t0 = time.time()
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    refs = load_refs()
    n_new = 0
    for i in range(1, N_PAIRS + 1):
        for cond_label, truth in (("sarcastic", True), ("neutral_tone", False)):
            audio_path = os.path.join(ROOT, "output_audio_sarcastic" if truth else
                                      "output_audio_normal_tone", f"sample_{i:03d}.mp3")
            if not os.path.exists(audio_path):
                continue
            for cond in ("text", "audio", "both"):
                key = f"{cond_label}:{i}:{cond}"
                if key in cache:
                    continue
                if time.time() - t0 > max_seconds:
                    with open(CACHE, "w", encoding="utf-8") as f:
                        json.dump(cache, f, ensure_ascii=False, indent=1)
                    print(f"time budget; {n_new} judgments; rerun", flush=True)
                    return
                try:
                    res = ask(cond, refs[i], audio_path)
                    cache[key] = {"pred": res, "truth": truth}
                    n_new += 1
                    time.sleep(0.5)
                except Exception as e:
                    print(f"FAIL {key}: {e}", flush=True)
                    time.sleep(2.0)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    print(f"ALL DONE: {n_new} new judgments; cache {len(cache)}")


if __name__ == "__main__":
    main(max_seconds=int(sys.argv[1]) if len(sys.argv) > 1 else 280)
