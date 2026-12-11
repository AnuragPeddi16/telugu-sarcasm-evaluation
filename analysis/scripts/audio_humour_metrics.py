"""Label-free, non-LLM audio metrics for the Telugu sarcasm TTS clips.

Clip layout (from the HF dataset btp-telugu-sarcasm-2026/telugu-sarcasm-samples):
    audio/output_audio_sarcastic/sample_XXX.mp3   sarcastic line XXX, sarcastic delivery
    audio/output_audio_normal/sample_XXX.mp3      sincere line XXX (same setup), normal delivery
    audio/output_audio_normal_tone/sample_XXX.mp3 sarcastic line XXX, normal delivery (items 1-100;
                                                  inferred from durations, see the stats step)
The '.mp3' files are actually 24 kHz mono 16-bit WAV.

Metric families (each one is optional, results are cached per family):
    prosody    Praat via parselmouth: duration, F0 mean/SD (semitones), mean intensity.
               Manipulation check only -- these are sarcasm cues, not humour metrics.
    laughter   AST AudioSet tagger: laughter-class probability over 10 s windows.
    emotion    emotion2vec+ large (funasr): utterance-level class probabilities, incl. "happy".
    valence    audeering wav2vec2 MSP-dim: arousal / dominance / valence regression.
    aesthetics Meta Audiobox Aesthetics: CE (content enjoyment), CU, PC, PQ.

Usage:
    python scripts/audio_humour_metrics.py --families prosody laughter emotion valence aesthetics
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SR = 16000
CONDITIONS = {
    "sarcastic": "output_audio_sarcastic",
    "normal": "output_audio_normal",
    "normal_tone": "output_audio_normal_tone",
}


def list_clips(data_dir: Path) -> pd.DataFrame:
    rows = []
    for cond, folder in CONDITIONS.items():
        for p in sorted((data_dir / "audio" / folder).glob("*.mp3")):
            m = re.fullmatch(r"sample_(\d+)\.mp3", p.name)
            if m:
                rows.append({"condition": cond, "item": int(m.group(1)), "mp3": str(p)})
    return pd.DataFrame(rows)


def read_source(path):
    """The dataset's '.mp3' files are really 24 kHz 16-bit PCM WAV (RIFF header), so read them as WAV."""
    import wave

    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2, path
        sr, ch = w.getframerate(), w.getnchannels()
        y = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(axis=1)
    return y, sr


def ensure_wav16k(clips: pd.DataFrame, wav_dir: Path) -> pd.DataFrame:
    """Decode every source clip once to 16 kHz mono wav; all models read these."""
    import librosa
    import soundfile as sf

    paths = []
    for r in clips.itertuples():
        out = wav_dir / r.condition / f"sample_{r.item:03d}.wav"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            y, sr = read_source(r.mp3)
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            sf.write(out, y, SR, subtype="PCM_16")
        paths.append(str(out))
    clips = clips.copy()
    clips["wav"] = paths
    return clips


def load(path):
    import soundfile as sf

    y, sr = sf.read(path, dtype="float32")
    assert sr == SR, (path, sr)
    return y


# ---------------------------------------------------------------- prosody
def fam_prosody(clips, dev):
    import parselmouth

    out = []
    for r in clips.itertuples():
        snd = parselmouth.Sound(load(r.wav), sampling_frequency=SR)
        f0 = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
        f0 = f0[f0 > 0]
        st = 12 * np.log2(f0 / 100.0) if len(f0) else np.array([np.nan])
        inten = snd.to_intensity(minimum_pitch=75).values.ravel()
        out.append({
            "duration_s": snd.duration,
            "f0_mean_st": float(np.nanmean(st)),
            "f0_sd_st": float(np.nanstd(st)),
            "intensity_mean_db": float(np.mean(inten)),
            "voiced_frac": len(f0) / max(1, int(snd.duration / 0.01)),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- laughter
def fam_laughter(clips, dev):
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = ASTFeatureExtractor.from_pretrained(name)
    model = ASTForAudioClassification.from_pretrained(name).to(dev).eval()
    id2label = model.config.id2label
    want = {"Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"}
    laugh_ids = [int(i) for i, l in id2label.items() if l in want]
    speech_id = [int(i) for i, l in id2label.items() if l == "Speech"][0]
    assert len(laugh_ids) == len(want), laugh_ids

    win, hop = 10 * SR, 5 * SR
    out = []
    for r in clips.itertuples():
        y = load(r.wav)
        starts = list(range(0, max(1, len(y) - win) + 1, hop))
        if starts[-1] + win < len(y):
            starts.append(len(y) - win)
        chunks = [y[s:s + win] for s in starts]
        inp = fe(chunks, sampling_rate=SR, return_tensors="pt").to(dev)
        with torch.no_grad():
            p = torch.sigmoid(model(**inp).logits).cpu().numpy()
        lp = p[:, laugh_ids].max(axis=1)  # per window: strongest laughter class
        out.append({
            "laugh_max": float(lp.max()),
            "laugh_mean": float(lp.mean()),
            "ast_speech_mean": float(p[:, speech_id].mean()),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- emotion2vec+
def fam_emotion(clips, dev):
    from funasr import AutoModel

    model = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf",
                      device=dev, disable_update=True, disable_pbar=True)
    out = []
    for r in clips.itertuples():
        res = model.generate(r.wav, granularity="utterance", extract_embedding=False)[0]
        row = {}
        for lab, sc in zip(res["labels"], res["scores"]):
            row["e2v_" + lab.split("/")[-1].strip().lower()] = float(sc)
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- audeering valence
def fam_valence(clips, dev):
    import torch
    import torch.nn as nn
    from transformers import Wav2Vec2FeatureExtractor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            x = torch.tanh(self.dense(self.dropout(x)))
            return self.out_proj(self.dropout(x))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, input_values):
            h = self.wav2vec2(input_values)[0].mean(dim=1)
            return self.classifier(h)

    name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
    model = EmotionModel.from_pretrained(name).to(dev).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    out = []
    for r in clips.itertuples():
        x = fe(load(r.wav), sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            v = model(x)[0].cpu().numpy()
        out.append({"msp_" + l.lower(): float(s) for l, s in zip(labels, v)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- audiobox aesthetics
def fam_aesthetics(clips, dev):
    from audiobox_aesthetics.infer import initialize_predictor

    predictor = initialize_predictor()
    out = []
    for i in range(0, len(clips), 16):
        batch = [{"path": p} for p in clips.wav.iloc[i:i + 16]]
        for res in predictor.forward(batch):
            out.append({"aes_" + k.lower(): float(v) for k, v in res.items()})
    return pd.DataFrame(out)


FAMILIES = {
    "prosody": fam_prosody,
    "laughter": fam_laughter,
    "emotion": fam_emotion,
    "valence": fam_valence,
    "aesthetics": fam_aesthetics,
}


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=root / "data" / "telugu-sarcasm-samples", type=Path)
    ap.add_argument("--wav", default=root / "data" / "wav16k", type=Path)
    ap.add_argument("--out", default=root / "results", type=Path)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--force", action="store_true", help="recompute cached families")
    ap.add_argument("--limit", type=int, default=0, help="first N clips per condition (smoke test)")
    a = ap.parse_args()

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, file=sys.stderr)

    clips = list_clips(a.data)
    if a.limit:
        clips = clips.groupby("condition", group_keys=False).head(a.limit)
    clips = ensure_wav16k(clips, a.wav).reset_index(drop=True)
    print(clips.condition.value_counts().to_dict(), file=sys.stderr)

    cache = a.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    tag = f"_limit{a.limit}" if a.limit else ""
    merged = clips[["condition", "item"]].copy()
    for fam in a.families:
        f = cache / f"{fam}{tag}.csv"
        if f.exists() and not a.force:
            df = pd.read_csv(f)
        else:
            print(f"[{fam}] computing on {len(clips)} clips ...", file=sys.stderr)
            df = pd.concat([clips[["condition", "item"]], FAMILIES[fam](clips, dev)], axis=1)
            df.to_csv(f, index=False)
        merged = merged.merge(df, on=["condition", "item"], how="left")

    out = a.out / f"audio_metrics{tag}.csv"
    merged.to_csv(out, index=False)
    print("wrote", out, merged.shape, file=sys.stderr)


if __name__ == "__main__":
    main()
