# -*- coding: utf-8 -*-
"""Extend the benchmark toward its '500 matched pairs' target: render the
neutral-tone side for lines 101-130 (30 TTS calls; total daily quota stays <=90/100).

Same neutral_tone pipeline as google_tts_normal_tone_final.py, plus pass-1 parse
logging. Resume-safe (skips existing mp3s), time-budgeted.
Usage: python gen_neutral_batch.py [max_seconds=260] [start=101] [end=130]
"""
import json
import os
import sys
import time

from dotenv import load_dotenv

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
load_dotenv()
import google.genai as genai  # noqa: E402
from google.genai import types  # noqa: E402

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
TEXT_MODEL = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-3.8-flash-tts"
STYLE = "neutral tone, calm and straightforward delivery"
SRC = os.path.join(ROOT, "telugu_sarcasm_tts_formatted.txt")
OUTDIR = os.path.join(ROOT, "output_audio_normal_tone")
TURNLOG = "turns_logs"
TRACKER = os.path.join(ROOT, "generation_tracker_normal_tone.json")

multi_speaker_config = types.SpeechConfig(
    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
        speaker_voice_configs=[
            types.SpeakerVoiceConfig(
                speaker="Male",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck"))),
            types.SpeakerVoiceConfig(
                speaker="Female",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore"))),
        ]))


def pass1(text):
    p = (f'Analyze this Telugu line: "{text}"\n'
         'Split into two speaker turns ("Female" or "Male"). Keep the text clean and literal. '
         'Do NOT add any sarcasm markers or tone instructions. '
         'Return ONLY JSON: [{"speaker": "Female", "text": "..."}, {"speaker": "Male", "text": "..."}]')
    r = client.models.generate_content(
        model=TEXT_MODEL, contents=p,
        config={"response_mime_type": "application/json", "temperature": 0.2})
    raw = r.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    return json.loads(raw)


def tts(turns):
    parts = []
    for t in turns:
        sp = t.get("speaker", "Male")
        if sp not in ("Male", "Female"):
            sp = "Male"
        parts.append(types.Part(
            text=str(t.get("text", "")).strip(),
            speech_metadata=types.SpeechMetadata(speaker=sp, style=STYLE)))
    r = client.models.generate_content(
        model=TTS_MODEL,
        contents=types.Content(parts=parts),
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"], speech_config=multi_speaker_config))
    return r.candidates[0].content.parts[0].inline_data.data


def main(max_seconds=260, start=101, end=130):
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(TURNLOG, exist_ok=True)
    with open(SRC, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    tracker = {}
    if os.path.exists(TRACKER):
        with open(TRACKER, encoding="utf-8") as f:
            tracker = json.load(f)
    n_done = 0
    for i in range(start, end + 1):
        if i > len(lines) or tracker.get(str(i)) == "success":
            continue
        mp3 = os.path.join(OUTDIR, f"sample_{i:03d}.mp3")
        if os.path.exists(mp3):
            tracker[str(i)] = "success"
            continue
        if time.time() - t0 > max_seconds:
            with open(TRACKER, "w", encoding="utf-8") as f:
                json.dump(tracker, f, indent=2)
            print(f"time budget; {n_done} clips; rerun to continue", flush=True)
            return
        try:
            turns = pass1(lines[i - 1])
            with open(os.path.join(TURNLOG, f"line_{i:03d}.json"), "w", encoding="utf-8") as f:
                json.dump({"line": i, "source": lines[i - 1], "turns": turns},
                          f, ensure_ascii=False, indent=1)
            audio = tts(turns)
            with open(mp3, "wb") as f:
                f.write(audio)
            tracker[str(i)] = "success"
            n_done += 1
            print(f"line {i}: ok", flush=True)
            time.sleep(2.0)
        except Exception as e:
            print(f"FAIL line {i}: {e}", flush=True)
            tracker[str(i)] = "failed_tts"
            time.sleep(2.0)
    with open(TRACKER, "w", encoding="utf-8") as f:
        json.dump(tracker, f, indent=2)
    print(f"ALL DONE: {n_done} new neutral clips")


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 260
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 101
    e = int(sys.argv[3]) if len(sys.argv) > 3 else 130
    main(max_seconds=sec, start=s, end=e)

