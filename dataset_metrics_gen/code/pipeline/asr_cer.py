# -*- coding: utf-8 -*-
"""Stage 3: Whisper ASR transcriptions + CER/WER per utterance (resume-safe).

Transcribes cache_wav/<style>/sample_NNN.wav, compares against the reference
Telugu line, appends to transcriptions.csv:
  style, line, ref, hyp, cer, wer, telugu_ratio, asr_model
telugu_ratio = fraction of alphabetic hyp chars in the Telugu Unicode block
(U+0C00-0C7F) -> script-match check that catches the whisper-small
Devanagari failure mode.

Usage: python asr_cer.py [max_seconds=240]
"""
import csv
import json
import math
import os
import re
import sys
import time

STYLES = {
    "sarcastic": "telugu_sarcasm_tts_formatted.txt",
    "neutral_tone": "telugu_sarcasm_tts_formatted.txt",
    "normal": "telugu_normal_tts_formatted.txt",
}
CACHE = "cache_wav"
MODEL_NAME = "openai/whisper-large-v3-turbo"
CSV_PATH = "transcriptions.csv"

PUNCT = re.compile(r"[\s!\"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~।॥…–—“”‘’؟،]+")
TELUGU = re.compile(r"[\u0C00-\u0C7F]")

def normalize(t):
    t = t.strip()
    t = PUNCT.sub("", t)
    return t.lower()

def telugu_ratio(t):
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if TELUGU.match(c)) / len(letters)

def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]

def cer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)

def wer(ref, hyp):
    r = PUNCT.sub(" ", ref.strip()).split()
    h = PUNCT.sub(" ", hyp.strip()).split()
    r = [w.lower() for w in r if w]
    h = [w.lower() for w in h if w]
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def load_model():
    import torch
    from transformers import pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ASR device: {device}", flush=True)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=MODEL_NAME,
        device=0 if device == "cuda" else -1,
    )
    return pipe

FIELDS = ["style", "line", "ref", "hyp", "cer", "wer", "telugu_ratio", "asr_model"]


def load_done():
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("asr_model", "") == MODEL_NAME or "asr_model" not in r:
                    done.add((r["style"], r["line"]))
    return done


def append_row(row):
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main(max_seconds=240, language="te", limit_per_style=None):
    t0 = time.time()
    refs = {}
    for style, path in STYLES.items():
        with open(path, "r", encoding="utf-8") as f:
            refs[style] = [ln.strip() for ln in f.readlines()]

    pipe = load_model()
    done = load_done()
    n_new = 0

    # build pending task list
    tasks = []
    for style in ("sarcastic", "neutral_tone", "normal"):
        wdir = os.path.join(CACHE, style)
        wavs = sorted(w for w in os.listdir(wdir) if w.endswith(".wav"))
        if limit_per_style:
            wavs = wavs[:limit_per_style]
        for i, w in enumerate(wavs, 1):
            stem = os.path.splitext(w)[0]
            try:
                line_no = int(stem.split("_")[1])
            except Exception:
                line_no = i
            if (style, str(line_no)) in done:
                continue
            ref = refs[style][line_no - 1] if line_no <= len(refs[style]) else ""
            tasks.append((style, line_no, os.path.join(wdir, w), ref))

    print(f"pending ASR tasks: {len(tasks)}", flush=True)
    CHUNK = 12
    for ci in range(0, len(tasks), CHUNK):
        if time.time() - t0 > max_seconds:
            print(f"time budget reached; {n_new} new rows; rerun to continue", flush=True)
            return
        chunk = tasks[ci:ci + CHUNK]
        try:
            results = pipe([t[2] for t in chunk], batch_size=8,
                           generate_kwargs={"language": language, "task": "transcribe"})
        except Exception as e:
            print(f"ASR BATCH FAIL @chunk {ci}: {e}", flush=True)
            results = [{"text": ""} for _ in chunk]
        for (style, line_no, path, ref), res in zip(chunk, results):
            hyp = res["text"].strip()
            c = cer(ref, hyp) if ref else float("nan")
            w_ = wer(ref, hyp) if ref else float("nan")
            append_row({"style": style, "line": line_no, "ref": ref,
                        "hyp": hyp, "cer": round(c, 4), "wer": round(w_, 4),
                        "telugu_ratio": round(telugu_ratio(hyp), 3),
                        "asr_model": MODEL_NAME})
            done.add((style, str(line_no)))
            n_new += 1
        print(f"chunk {ci//CHUNK}: {n_new} total new rows", flush=True)
    print(f"ALL DONE: {n_new} new rows this run")


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(max_seconds=sec, limit_per_style=lim)


