# -*- coding: utf-8 -*-
"""Generate matched Gemini-TTS samples in 5 delivery conditions (resume-safe).

For each of 12 new Telugu sarcastic dialogues, render:
  sarcastic      : pass-1 prepends "[sarcastic tone]" to sarcastic turns (original pipeline)
  neutral_tone   : no markers + forced neutral style metadata (original normal_tone pipeline)
  exaggerated    : "[sarcastic tone: exaggerated drawl, drawn-out vowels, dramatic irony]"
  deadpan        : "[sarcastic tone: deadpan, flat, understated delivery]"
  normal_rewrite : pass-1 REWRITES the reply sincerely + calm style metadata

Every pass-1 parse (turns + markers Gemini chose) is saved to turns/<cond>/line_NNN.json
-> this is the 'when does Gemini decide to be sarcastic' evidence the original
pipelines never logged.

60 TTS calls total (12 lines x 5 conditions) — under the 100/day/model quota.
Usage: python gen_audio.py [max_seconds=240]
"""
import json
import os
import sys
import time

from dotenv import load_dotenv

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # CWD-independent
load_dotenv()
import google.genai as genai  # noqa: E402
from google.genai import types  # noqa: E402

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
TEXT_MODEL = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-3.8-flash-tts"

LINES = "new_lines.json"
MARKERS = {
    "sarcastic": "[sarcastic tone]",
    "exaggerated": "[sarcastic tone: exaggerated drawl, drawn-out vowels, dramatic irony]",
    "deadpan": "[sarcastic tone: deadpan, flat, understated delivery]",
}
NEUTRAL_STYLE = "neutral tone, calm and straightforward delivery"
SINCERE_STYLE = "calm, sincere and polite delivery"

multi_speaker_config = types.SpeechConfig(
    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
        speaker_voice_configs=[
            types.SpeakerVoiceConfig(
                speaker="Male",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
                ),
            ),
            types.SpeakerVoiceConfig(
                speaker="Female",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                ),
            ),
        ]
    )
)


def pass1(cond, text):
    """Pass 1: dialogue parsing / rewriting. Returns (turns, meta)."""
    if cond == "normal_rewrite":
        p = (f'Rewrite this Telugu dialogue so the sarcastic reply becomes a SINCERE, '
             f'polite, neutral answer with the same meaning: "{text}"\n'
             'Split into two speaker turns ("Female" or "Male"). Keep it Telugu. '
             'Return ONLY JSON: [{"speaker": "Female", "text": "..."}, {"speaker": "Male", "text": "..."}]')
    elif cond == "neutral_tone":
        p = (f'Analyze this Telugu line: "{text}"\n'
             'Split into two speaker turns ("Female" or "Male"). Keep the text clean and literal. '
             'Do NOT add any sarcasm markers or tone instructions. '
             'Return ONLY JSON: [{"speaker": "Female", "text": "..."}, {"speaker": "Male", "text": "..."}]')
    else:
        marker = MARKERS[cond]
        p = (f'Analyze this Telugu line: "{text}"\n'
             f'Split into two speaker turns ("Female" or "Male"). The reply turn is sarcastic: '
             f'prepend "{marker}" to the sarcastic turn\'s text. Keep turn text otherwise clean. '
             'Return ONLY JSON: [{"speaker": "Female", "text": "..."}, {"speaker": "Male", "text": "..."}]')
    r = client.models.generate_content(
        model=TEXT_MODEL,
        contents=p,
        config={"response_mime_type": "application/json", "temperature": 0.2},
    )
    raw = r.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    turns = json.loads(raw)
    marked = [t for t in turns if str(t.get("text", "")).strip().startswith("[")]
    meta = {
        "cond": cond, "n_turns": len(turns), "speakers": [t.get("speaker") for t in turns],
        "n_marked_turns": len(marked),
        "markers_used": sorted({str(t["text"]).split("]")[0] + "]"
                                for t in marked if "[" in str(t.get("text", ""))}),
    }
    return turns, meta


def tts(turns, cond):
    style = None
    if cond == "neutral_tone":
        style = NEUTRAL_STYLE
    elif cond == "normal_rewrite":
        style = SINCERE_STYLE
    parts = []
    for t in turns:
        sp = t.get("speaker", "Male")
        if sp not in ("Male", "Female"):
            sp = "Male"
        meta = {"speaker": sp}
        if style:
            meta["style"] = style
        parts.append(types.Part(text=str(t.get("text", "")).strip(),
                                speech_metadata=types.SpeechMetadata(**meta)))
    r = client.models.generate_content(
        model=TTS_MODEL,
        contents=types.Content(parts=parts),
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"], speech_config=multi_speaker_config),
    )
    return r.candidates[0].content.parts[0].inline_data.data


def main(max_seconds=240, conds=None):
    t0 = time.time()
    with open(LINES, encoding="utf-8") as f:
        lines = json.load(f)
    conds = conds or ["sarcastic", "neutral_tone", "exaggerated", "deadpan", "normal_rewrite"]
    for cond in conds:
        os.makedirs(os.path.join("audio", cond), exist_ok=True)
        os.makedirs(os.path.join("turns", cond), exist_ok=True)
    n_done = 0
    for cond in conds:
        for line in lines:
            mp3 = os.path.join("audio", cond, f"line_{line['id']:03d}.mp3")
            tj = os.path.join("turns", cond, f"line_{line['id']:03d}.json")
            if os.path.exists(mp3):
                continue
            if time.time() - t0 > max_seconds:
                print(f"time budget; {n_done} new clips; rerun to continue", flush=True)
                return
            try:
                turns, meta = pass1(cond, line["text"])
                with open(tj, "w", encoding="utf-8") as f:
                    json.dump({"id": line["id"], "source_text": line["text"],
                               "turns": turns, "meta": meta}, f, ensure_ascii=False, indent=1)
                audio = tts(turns, cond)
                with open(mp3, "wb") as f:
                    f.write(audio)
                n_done += 1
                print(f"{cond} line {line['id']}: ok (marked_turns={meta['n_marked_turns']})", flush=True)
                time.sleep(2.0)
            except Exception as e:
                print(f"FAIL {cond} line {line['id']}: {e}", flush=True)
                time.sleep(2.0)
    print(f"ALL DONE: {n_done} new clips this run")


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    main(max_seconds=sec)
