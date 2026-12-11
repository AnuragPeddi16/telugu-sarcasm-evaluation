# -*- coding: utf-8 -*-
"""Generate NEW Telugu sarcastic dialogue lines with Gemini (text only, no TTS quota).

Writes new_lines.json: [{id, text}] — 12 two-utterance everyday Telugu dialogues
whose reply is sarcastic; mix of blatant (absurd/exaggerated) and subtle
(deadpan understatement) sarcasm so text-cue strength varies.
Resume-safe (skips ids already in the file).
"""
import json
import os
import sys

from dotenv import load_dotenv

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # CWD-independent
load_dotenv()
import google.genai as genai  # noqa: E402

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"
OUT = "new_lines.json"
N = 12

PROMPT = f"""Write {N} short Telugu two-utterance dialogues in the style of everyday
Telugu family/office sarcastic banter (Telugu sitcom register, natural spoken Telugu,
code-mixed English words allowed like the examples: టైమ్, బ్యాటరీ, షిప్).

Each item: exactly TWO utterances separated by a space — a setup question/statement
and a sarcastic reply. Vary topics: office, cooking, relatives, movies, traffic,
mobile phones, exams, cricket. Make about half the replies OBVIOUSLY sarcastic
(absurd or exaggerated claims) and the other half subtly sarcastic (deadpan
understatement, fake politeness). Do not use speaker labels; no quotes; no newlines.

Return ONLY a JSON array:
[{{"id": 1, "text": "..."}}, ...]
"""


def load():
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            return json.load(f)
    return []


def save(d):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def main():
    data = load()
    if len(data) >= N:
        print(f"already have {len(data)} lines")
        return
    r = client.models.generate_content(
        model=MODEL,
        contents=PROMPT,
        config={"response_mime_type": "application/json", "temperature": 0.9},
    )
    raw = r.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].lstrip("json").strip()
    items = json.loads(raw)
    if isinstance(items, dict):
        items = items.get("dialogues", items.get("items", []))
    for it in items:
        if isinstance(it, dict) and it.get("text") and len(data) < N:
            data.append({"id": len(data) + 1, "text": str(it["text"]).strip()})
    save(data)
    print(f"saved {len(data)} lines")
    for d in data:
        print(d["id"], d["text"][:60])


if __name__ == "__main__":
    main()
