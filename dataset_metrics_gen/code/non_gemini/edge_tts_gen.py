# -*- coding: utf-8 -*-
"""Arm 2: cross-vendor neutral baseline with Microsoft Edge-TTS (free, no quota).

Synthesizes the SAME dialogues as the extended benchmark (lines 101-130) turn-by-turn:
Female turn -> te-IN-ShrutiNeural, Male turn -> te-IN-MohanNeural, concatenated with a
300 ms gap via ffmpeg. Uses the pass-1 turn splits from dataset_extension/turns_logs
so the TEXT per turn is identical to the Gemini neutral-tone renders of lines 101-130.
Resume-safe (skips existing mp3s), time-budgeted.
Usage: python edge_tts_gen.py [max_seconds=240] [start=101] [end=130]
"""
import json
import os
import subprocess
import sys
import tempfile
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.getcwd())
TURNLOG = os.path.join(ROOT, "dataset_extension", "turns_logs")
OUTDIR = "edge_tts_audio"
VOICES = {"Female": "te-IN-ShrutiNeural", "Male": "te-IN-MohanNeural"}
GAP_S = 0.3


def synth_turn(text, voice, out_mp3):
    subprocess.run(
        ["edge-tts", "--voice", voice, "--text", text, "--write-media", out_mp3],
        check=True, capture_output=True, timeout=60)


def concat(turn_files, out_mp3):
    # normalize each turn to 16k mono wav, then concat via the concat FILTER
    tmpdir = tempfile.mkdtemp()
    wavs = []
    for k, tf in enumerate(turn_files):
        w = os.path.join(tmpdir, f"t{k}.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tf,
                        "-ac", "1", "-ar", "16000", w], check=True, capture_output=True)
        wavs.append(w)
    silence = os.path.join(tmpdir, "gap.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-t", str(GAP_S),
                    silence], check=True, capture_output=True)
    n = 2 * len(wavs) - 1
    inputs = []
    for k, w in enumerate(wavs):
        if k > 0:
            inputs += ["-i", silence]
        inputs += ["-i", w]
    chains = "".join(f"[{k}:a]" for k in range(n))
    fc = f"{chains}concat=n={n}:v=0:a=1[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs,
                    "-filter_complex", fc, "-map", "[out]",
                    "-ar", "16000", "-ac", "1", out_mp3],
                   check=True, capture_output=True)



def main(max_seconds=240, start=101, end=130):
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    n_done = 0
    for i in range(start, end + 1):
        mp3 = os.path.join(OUTDIR, f"sample_{i:03d}.mp3")
        if os.path.exists(mp3) and os.path.getsize(mp3) > 1000:
            continue
        tj = os.path.join(TURNLOG, f"line_{i:03d}.json")
        if not os.path.exists(tj):
            continue
        if time.time() - t0 > max_seconds:
            print(f"time budget; {n_done} clips; rerun to continue", flush=True)
            return
        try:
            with open(tj, encoding="utf-8") as f:
                turns = json.load(f)["turns"]
            tmpdir = tempfile.mkdtemp()
            turn_files = []
            for k, t in enumerate(turns):
                sp = t.get("speaker", "Male")
                voice = VOICES.get(sp, VOICES["Male"])
                tf = os.path.join(tmpdir, f"turn_{k}.mp3")
                ok = False
                for attempt in range(3):
                    try:
                        synth_turn(str(t.get("text", "")).strip(), voice, tf)
                        if os.path.exists(tf) and os.path.getsize(tf) > 1000:
                            ok = True
                            break
                    except Exception as e2:
                        print(f"  turn {k} attempt {attempt}: {e2}", flush=True)
                        time.sleep(1.0)
                if ok:
                    turn_files.append(tf)
            if len(turn_files) < 1:
                raise RuntimeError("no valid turns synthesized")
            concat(turn_files, mp3)
            n_done += 1
            print(f"line {i}: ok ({len(turn_files)} turns)", flush=True)

        except Exception as e:
            print(f"FAIL line {i}: {e}", flush=True)
            time.sleep(1.0)
    print(f"ALL DONE: {n_done} edge-tts clips")


if __name__ == "__main__":
    sec = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 101
    e = int(sys.argv[3]) if len(sys.argv) > 3 else 130
    main(max_seconds=sec, start=s, end=e)

pass
