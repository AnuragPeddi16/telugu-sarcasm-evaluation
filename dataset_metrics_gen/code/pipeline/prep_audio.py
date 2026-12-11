# -*- coding: utf-8 -*-
"""Stage 1: convert generated MP3s to 16 kHz mono WAV for analysis.

Converts a subset (first N lines per style, default 100) of
output_audio_sarcastic, output_audio_normal_tone, output_audio_normal
into cache_wav/<style>/sample_NNN.wav using ffmpeg.
"""
import os
import subprocess
import sys

STYLES = {
    "sarcastic": "output_audio_sarcastic",
    "neutral_tone": "output_audio_normal_tone",
    "normal": "output_audio_normal",
}
CACHE = "cache_wav"
N_PER_STYLE = None  # full dataset (resumable: existing wavs are skipped)


def main(max_seconds=240):
    import time
    t0 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    for style, folder in STYLES.items():
        outdir = os.path.join(CACHE, style)
        os.makedirs(outdir, exist_ok=True)
        files = sorted(
            f for f in os.listdir(folder)
            if f.lower().endswith(".mp3") and f.startswith("sample_")
        )
        if N_PER_STYLE:
            files = files[:N_PER_STYLE]
        done = 0
        converted = 0
        for f in files:
            if time.time() - t0 > max_seconds:
                print(f"time budget reached in {style}; rerun to continue", flush=True)
                return
            src = os.path.join(folder, f)
            dst = os.path.join(outdir, os.path.splitext(f)[0] + ".wav")
            if os.path.exists(dst):
                done += 1
                continue
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-ac", "1", "-ar", "16000", dst,
                    ],
                    check=True,
                    capture_output=True,
                )
                done += 1
                converted += 1
            except subprocess.CalledProcessError as e:
                print(f"FFMPEG FAIL {src}: {e.stderr.decode()[:200]}", flush=True)
        print(f"{style}: {done}/{len(files)} wav files ready ({converted} new)", flush=True)
    print("ALL WAVS DONE")


if __name__ == "__main__":
    sec = 240
    if len(sys.argv) > 1:
        sec = int(sys.argv[1])
    main(max_seconds=sec)

