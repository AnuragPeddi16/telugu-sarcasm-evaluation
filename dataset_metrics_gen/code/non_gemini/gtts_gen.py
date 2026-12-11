# -*- coding: utf-8 -*-
"""Third TTS vendor for the cross-vendor matrix: Google Translate TTS (gTTS).
Single-voice (no multi-speaker), reads the full dialogue text. Lines 101-130.
Resume-safe, time-budgeted. Usage: python gtts_gen.py [max_seconds=240]
"""
import os
import subprocess
import sys
import time

from gtts import gTTS

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
SRC = os.path.join(ROOT, "telugu_sarcasm_tts_formatted.txt")
OUTDIR = "gtts_audio"


def main(max_seconds=240, start=101, end=130):
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    with open(SRC, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    n_done = 0
    for i in range(start, end + 1):
        mp3 = os.path.join(OUTDIR, f"sample_{i:03d}.mp3")
        if os.path.exists(mp3) and os.path.getsize(mp3) > 1000:
            continue
        if i > len(lines):
            break
        if time.time() - t0 > max_seconds:
            print(f"time budget; {n_done} clips; rerun", flush=True)
            return
        try:
            t = gTTS(text=lines[i - 1], lang="te")
            t.save(mp3)
            # normalize to 16k mono for consistency
            wav = mp3.replace(".mp3", "_tmp.wav")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3,
                            "-ac", "1", "-ar", "16000", wav],
                           check=True, capture_output=True)
            os.replace(wav, mp3)
            n_done += 1
            print(f"line {i}: ok", flush=True)
        except Exception as e:
            print(f"FAIL {i}: {e}", flush=True)
            if os.path.exists(mp3) and os.path.getsize(mp3) < 1000:
                os.remove(mp3)
            time.sleep(1.0)
    print(f"ALL DONE: {n_done} gtts clips")


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    main(max_seconds=sec)

pass
