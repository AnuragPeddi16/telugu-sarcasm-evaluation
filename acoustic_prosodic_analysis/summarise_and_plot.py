import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# LOAD CSV
# ============================================================

df = pd.read_csv("telugu_tts_audio_metrics_v3.csv")

# ============================================================
# SELECT FEATURES WE WANT TO ANALYZE
# ============================================================

metrics = [
    "duration_sec",
    "mean_f0_hz",
    "median_f0_hz",
    "f0_variability_hz",
    "mean_rms_dbfs"
]

# ============================================================
# SUMMARY STATISTICS
# ============================================================

summary = df[metrics].agg(
    ["mean", "median", "std", "min", "max"]
).T

print("\n================ SUMMARY STATISTICS ================\n")
print(summary.round(2))

# ============================================================
# ADD QUARTILES AS WELL
# ============================================================

print("\n================ DESCRIPTIVE STATISTICS ================\n")
print(df[metrics].describe().round(2))

# ============================================================
# TOP 10 HIGHEST / LOWEST F0 SAMPLES
# ============================================================

print("\n================ HIGHEST F0 SAMPLES ================\n")
print(
    df[["sample_id", "mean_f0_hz"]]
    .sort_values("mean_f0_hz", ascending=False)
    .head(10)
    .round(2)
)

print("\n================ LOWEST F0 SAMPLES ================\n")
print(
    df[["sample_id", "mean_f0_hz"]]
    .sort_values("mean_f0_hz")
    .head(10)
    .round(2)
)

# ============================================================
# PLOT 1: MEAN F0 ACROSS SAMPLES
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(df["sample_id"], df["mean_f0_hz"], marker="o")
plt.xlabel("Sample ID")
plt.ylabel("Mean F0 (Hz)")
plt.title("Mean F0 Across 100 Telugu Sarcastic Speech Samples")
plt.grid(True)
plt.tight_layout()
plt.savefig("mean_f0_across_samples.png", dpi=300)
plt.show()

# ============================================================
# PLOT 2: DURATION DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))
plt.hist(df["duration_sec"], bins=10)
plt.xlabel("Duration (seconds)")
plt.ylabel("Number of Samples")
plt.title("Duration Distribution")
plt.grid(True)
plt.tight_layout()
plt.savefig("duration_distribution.png", dpi=300)
plt.show()

# ============================================================
# PLOT 3: F0 VARIABILITY ACROSS SAMPLES
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(
    df["sample_id"],
    df["f0_variability_hz"],
    marker="o"
)
plt.xlabel("Sample ID")
plt.ylabel("F0 Variability (Hz)")
plt.title("F0 Variability Across 100 Samples")
plt.grid(True)
plt.tight_layout()
plt.savefig("f0_variability_across_samples.png", dpi=300)
plt.show()

print("\n======================================================")
print("Analysis complete.")
print("Three plots have been saved as PNG files.")
print("======================================================")