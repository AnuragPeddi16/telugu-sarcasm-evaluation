import os
import glob
import numpy as np
import pandas as pd
import librosa

# --------------------------------------------------
# PATHS
# --------------------------------------------------

AUDIO_FOLDER = (
    r"C:\Users\mrudu\OneDrive\Desktop"
    r"\Gemini_output_audio_telugu\output_audio"
)

OUTPUT_CSV = (
    r"C:\Users\mrudu\OneDrive\Desktop\BTP"
    r"\telugu_tts_audio_metrics_v3_with_frame_counts.csv"
)

# --------------------------------------------------
# AUDIO ANALYSIS
# --------------------------------------------------

def analyze_audio(filepath):

    try:
        # Load audio as mono, preserving its original sample rate
        y, sr = librosa.load(
            filepath,
            sr=None,
            mono=True
        )

        # Duration
        duration = len(y) / sr

        # --------------------------------------------------
        # PITCH EXTRACTION USING pYIN
        # --------------------------------------------------

        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=65,
            fmax=500,
            sr=sr
        )

        # --------------------------------------------------
        # ORIGINAL PITCH FILTERING CONDITIONS
        # --------------------------------------------------

        valid_f0 = f0[
            (~np.isnan(f0)) &
            (voiced_prob >= 0.75) &
            (f0 > 70) &
            (f0 < 500)
        ]

        # --------------------------------------------------
        # NEW: PITCH FRAME COUNTS
        # --------------------------------------------------

        total_pitch_frames = len(f0)
        valid_pitch_frames = len(valid_f0)

        # --------------------------------------------------
        # ORIGINAL PITCH STATISTICS
        # --------------------------------------------------

        if len(valid_f0) > 0:

            f0_mean = np.mean(valid_f0)
            f0_median = np.median(valid_f0)

            f0_p05 = np.percentile(valid_f0, 5)
            f0_p95 = np.percentile(valid_f0, 95)

            f0_variability = np.std(valid_f0)

        else:

            f0_mean = np.nan
            f0_median = np.nan
            f0_p05 = np.nan
            f0_p95 = np.nan
            f0_variability = np.nan

        # --------------------------------------------------
        # ORIGINAL VOICED PERCENTAGE CALCULATION
        # --------------------------------------------------

        if total_pitch_frames > 0:
            voiced_percentage = (
                100 * len(valid_f0) / len(f0)
            )
        else:
            voiced_percentage = np.nan

        # --------------------------------------------------
        # RMS ENERGY
        # --------------------------------------------------

        rms = librosa.feature.rms(y=y)[0]
        mean_rms = np.mean(rms)

        # --------------------------------------------------
        # RETURN RESULTS
        # --------------------------------------------------

        return {
            "filename": os.path.basename(filepath),

            "duration_sec": duration,
            "sample_rate": sr,

            "f0_mean_hz": f0_mean,
            "f0_median_hz": f0_median,
            "f0_p05_hz": f0_p05,
            "f0_p95_hz": f0_p95,
            "f0_variability_hz": f0_variability,

            "voiced_percentage": voiced_percentage,

            "mean_rms": mean_rms,

            # New columns
            "valid_pitch_frames": valid_pitch_frames,
            "total_pitch_frames": total_pitch_frames
        }

    except Exception as e:

        print(
            f"Error processing {os.path.basename(filepath)}: {e}"
        )

        return None


# --------------------------------------------------
# PROCESS ALL AUDIO FILES
# --------------------------------------------------

def main():

    audio_extensions = [
        "*.wav",
        "*.mp3",
        "*.flac",
        "*.m4a",
        "*.ogg"
    ]

    audio_files = []

    for extension in audio_extensions:
        audio_files.extend(
            glob.glob(
                os.path.join(AUDIO_FOLDER, extension)
            )
        )

    audio_files = sorted(audio_files)

    print(f"Total audio files found: {len(audio_files)}")

    results = []

    for index, filepath in enumerate(audio_files, start=1):

        filename = os.path.basename(filepath)

        print(
            f"[{index}/{len(audio_files)}] Processing: {filename}"
        )

        result = analyze_audio(filepath)

        if result is not None:
            results.append(result)

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\n---------------------------------------")
    print("Processing completed.")
    print(f"Files successfully processed: {len(df)}")
    print(f"Output saved to:\n{OUTPUT_CSV}")
    print("---------------------------------------")

    # --------------------------------------------------
    # FRAME COUNT SUMMARY
    # --------------------------------------------------

    if not df.empty:

        print("\nPITCH FRAME COUNT SUMMARY")

        print(
            df[
                [
                    "valid_pitch_frames",
                    "total_pitch_frames"
                ]
            ].describe()
        )

        print(
            "\nRecordings with no valid pitch frames:",
            (df["valid_pitch_frames"] == 0).sum()
        )


# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":
    main()