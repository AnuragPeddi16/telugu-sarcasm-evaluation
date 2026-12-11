import os
import re
import glob
import numpy as np
import pandas as pd
import librosa

# ============================================================
# PATHS
# ============================================================

AUDIO_FOLDER = r"C:\Users\mrudu\OneDrive\Desktop\Gemini_output_audio_telugu\output_audio"
TEXT_FILE = r"C:\Users\mrudu\OneDrive\Desktop\BTP\Telugu_sarcasm_formatted.txt"

OUTPUT_FILE = "telugu_tts_prosody_metrics.csv"


# ============================================================
# LOAD FIRST 100 SENTENCES
# ============================================================

def load_sentences(text_file, n=100):
    sentences = {}

    pattern = re.compile(r"^\s*(\d+)\.\s*(.*)$")

    with open(text_file, "r", encoding="utf-8-sig") as f:
        for line in f:
            match = pattern.match(line)

            if match:
                number = int(match.group(1))
                text = match.group(2).strip()

                if 1 <= number <= n:
                    sentences[number] = text

    return sentences


# ============================================================
# ANALYZE TIMING + PAUSES
# ============================================================

def analyze_audio(filepath):

    # Load audio
    y, sr = librosa.load(filepath, sr=None, mono=True)

    duration = len(y) / sr

    # --------------------------------------------------------
    # PAUSE DETECTION
    # --------------------------------------------------------

    # Detect non-silent regions
    intervals = librosa.effects.split(
        y,
        top_db=30
    )

    pauses = []

    # Calculate gaps between consecutive speech regions
    for i in range(len(intervals) - 1):

        pause_start = intervals[i][1]
        pause_end = intervals[i + 1][0]

        pause_duration = (pause_end - pause_start) / sr

        # Ignore extremely short gaps
        if pause_duration >= 0.15:
            pauses.append(pause_duration)

    # --------------------------------------------------------
    # PAUSE STATISTICS
    # --------------------------------------------------------

    pause_count = len(pauses)

    if pause_count > 0:
        total_pause_duration = float(np.sum(pauses))
        mean_pause_duration = float(np.mean(pauses))
        max_pause_duration = float(np.max(pauses))
    else:
        total_pause_duration = 0.0
        mean_pause_duration = 0.0
        max_pause_duration = 0.0

    pause_ratio = total_pause_duration / duration

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return {
        "duration_sec": duration,
        "pause_count": pause_count,
        "total_pause_duration_sec": total_pause_duration,
        "mean_pause_duration_sec": mean_pause_duration,
        "max_pause_duration_sec": max_pause_duration,
        "pause_ratio": pause_ratio
    }


# ============================================================
# MAIN
# ============================================================

sentences = load_sentences(TEXT_FILE, n=100)

print(f"Loaded {len(sentences)} Telugu sentences.")

results = []

# Find audio files
audio_files = sorted(
    glob.glob(
        os.path.join(AUDIO_FOLDER, "sample_*.mp3")
    )
)

print(f"Found {len(audio_files)} matching audio files.")


for filepath in audio_files:

    filename = os.path.basename(filepath)

    # Extract sample number
    match = re.search(r"sample_(\d+)", filename)

    if not match:
        continue

    sample_id = int(match.group(1))

    # Only process samples 1-100
    if sample_id > 100:
        print(f"Skipping {filename}")
        continue

    print(f"Processing {filename} ...")

    try:

        metrics = analyze_audio(filepath)

        text = sentences.get(sample_id, "")

        # Approximate word count
        word_count = len(text.split())

        # Approximate speaking rate
        speaking_rate_wps = (
            word_count / metrics["duration_sec"]
            if metrics["duration_sec"] > 0
            else 0
        )

        results.append({
            "sample_id": sample_id,
            "filename": filename,
            "text": text,
            "condition": "sarcastic",

            "duration_sec": metrics["duration_sec"],

            "word_count": word_count,
            "speaking_rate_wps": speaking_rate_wps,

            "pause_count": metrics["pause_count"],
            "total_pause_duration_sec":
                metrics["total_pause_duration_sec"],
            "mean_pause_duration_sec":
                metrics["mean_pause_duration_sec"],
            "max_pause_duration_sec":
                metrics["max_pause_duration_sec"],
            "pause_ratio":
                metrics["pause_ratio"]
        })

    except Exception as e:

        print(f"ERROR in {filename}: {e}")


# ============================================================
# SAVE CSV
# ============================================================

df = pd.DataFrame(results)

df = df.sort_values("sample_id")

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nDone!")
print(f"Samples processed: {len(df)}")
print(f"Saved results to: {OUTPUT_FILE}")

# ============================================================
# QUICK SUMMARY
# ============================================================

summary_columns = [
    "duration_sec",
    "word_count",
    "speaking_rate_wps",
    "pause_count",
    "total_pause_duration_sec",
    "mean_pause_duration_sec",
    "max_pause_duration_sec",
    "pause_ratio"
]

print("\n================ SUMMARY ================\n")
print(
    df[summary_columns]
    .agg(["mean", "median", "std", "min", "max"])
    .T
    .round(3)
)