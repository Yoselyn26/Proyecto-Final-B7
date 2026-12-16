import json
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import pipeline


class AudioSentimentClassifier:
    """Audio -> transcripción (Whisper) -> sentimiento (negative / neutral / positive)."""

    def __init__(self, module_dir=".", device=None):
        cfg = json.loads((Path(module_dir) / "config.json").read_text())
        self.cfg, self.sr = cfg, cfg["sr"]
        self.class_names = cfg["class_names"]
        dev = 0 if (device or ("cuda" if torch.cuda.is_available() else "cpu")) == "cuda" else -1
        self.asr = pipeline("automatic-speech-recognition", model=cfg["whisper_model"], device=dev)
        self.sent = pipeline("text-classification", model=cfg["sentiment_model"], top_k=None,
                             truncation=True, max_length=256, device=dev)
        self.gen_kw = {"task": "transcribe", **({"language": cfg["language"]} if cfg.get("language") else {})}

    def predict(self, audio):
        """audio: ruta a un archivo (mp3, wav, ...) o arreglo numpy a 16 kHz."""
        y = librosa.load(str(audio), sr=self.sr, mono=True)[0] if isinstance(audio, (str, Path)) else np.asarray(audio, dtype=np.float32)
        inp = {"raw": y, "sampling_rate": self.sr}
        try:
            text = self.asr(inp, generate_kwargs=self.gen_kw, chunk_length_s=30)["text"].strip()
        except Exception:
            text = self.asr(inp, generate_kwargs=self.gen_kw)["text"].strip()
        out = self.sent([text if text else "."])[0]
        probs = {c: 0.0 for c in self.class_names}
        for d in (out if isinstance(out, list) else [out]):
            lab = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}.get(str(d["label"]).lower(), str(d["label"]).lower())
            probs[lab] = float(d["score"])
        label = max(probs, key=probs.get)
        return {"transcript": text, "label": label, "confidence": probs[label], "probs": probs,
                "duration_s": round(len(y) / self.sr, 2)}
