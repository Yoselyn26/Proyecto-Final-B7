"""Módulo de AUDIO: Whisper -> texto -> RoBERTa de sentimiento (B7_Modulo_Audio_v3.ipynb).

Usa los mismos modelos y parámetros que modelos/audio/config.json y la misma lógica
que modelos/audio/audio_inference.py (clase AudioSentimentClassifier del notebook),
con dos agregados para el servidor: decodificación con ffmpeg (acepta mp3, wav, m4a,
ogg y también videos mp4/webm de TikTok o reels) y un límite de duración.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np

from .. import config
from ..etiquetas import armar_resultado, normalizar
from .base import Modulo, leer_json


class ModuloAudio(Modulo):
    nombre = "audio"

    def __init__(self, carpeta=None):
        super().__init__()
        self.carpeta = carpeta or config.DIR_AUDIO
        self.cfg = leer_json(self.carpeta / "config.json", {}) or {}
        self.sr = int(self.cfg.get("sr", 16000))
        self.asr = self.sent = None

    def _cargar(self):
        if not self.cfg:
            raise FileNotFoundError(f"Falta {self.carpeta / 'config.json'}")
        from transformers import pipeline
        dev = 0 if config.dispositivo() == "cuda" else -1
        self.asr = pipeline("automatic-speech-recognition", model=self.cfg["whisper_model"], device=dev)
        self.sent = pipeline("text-classification", model=self.cfg["sentiment_model"], top_k=None,
                             truncation=True, max_length=512, device=dev)

    # ---- lectura del archivo ----
    def decodificar(self, contenido, nombre="audio"):
        """Devuelve (señal float32 mono a 16 kHz, recortado?)."""
        sufijo = os.path.splitext(nombre)[1] or ".bin"
        with tempfile.NamedTemporaryFile(suffix=sufijo, delete=False) as f:
            f.write(contenido)
            ruta = f.name
        try:
            limite = config.MAX_SEG_AUDIO
            if shutil.which("ffmpeg"):
                cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", ruta, "-t", str(limite + 0.5),
                       "-vn", "-ac", "1", "-ar", str(self.sr), "-f", "f32le", "pipe:1"]
                proc = subprocess.run(cmd, capture_output=True, timeout=120)
                if proc.returncode != 0:
                    raise ValueError("No se pudo leer el audio: " + proc.stderr.decode(errors="ignore")[-300:])
                y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            else:
                import librosa
                y = librosa.load(ruta, sr=self.sr, mono=True)[0].astype(np.float32)
        finally:
            os.unlink(ruta)
        if y.size < self.sr * 0.3:
            raise ValueError("El audio está vacío o dura menos de 0.3 s.")
        recortado = y.size > limite * self.sr
        return y[: int(limite * self.sr)], recortado

    # ---- inferencia (misma lógica que AudioSentimentClassifier.predict) ----
    def transcribir(self, y, idioma=None):
        idioma = self.cfg.get("language") if idioma is None else (idioma or None)
        gen_kw = {"task": "transcribe", **({"language": idioma} if idioma else {})}
        inp = {"raw": y, "sampling_rate": self.sr}
        try:
            return self.asr(inp, generate_kwargs=gen_kw, chunk_length_s=30)["text"].strip()
        except Exception:
            return self.asr({"raw": y, "sampling_rate": self.sr}, generate_kwargs=gen_kw)["text"].strip()

    def sentimiento_de_texto(self, texto):
        out = self.sent([texto if texto else "."])[0]
        probs = {c: 0.0 for c in config.CLASES}
        for d in (out if isinstance(out, list) else [out]):
            probs[normalizar(d["label"])] = float(d["score"])
        return probs

    def predecir(self, contenido, nombre="audio", idioma=None):
        """idioma: None = el de config.json ('en'); '' = detección automática; o 'es', 'en', ..."""
        self.cargar()
        y, recortado = self.decodificar(contenido, nombre)
        with self._lock_uso:
            texto = self.transcribir(y, idioma)
            probs = self.sentimiento_de_texto(texto)
        return armar_resultado(
            "audio", probs, transcripcion=texto, duracion_s=round(len(y) / self.sr, 2),
            recortado=recortado, modelo=f"{self.cfg.get('whisper_model')} + {self.cfg.get('sentiment_model')}")

    def info(self):
        c = self.cfg
        return {
            "modelo": f"{c.get('whisper_model')} (ASR) + {c.get('sentiment_model')} (sentimiento)",
            "dataset": f"{c.get('n_clips')} clips propios de TikTok (reseñas), idioma '{c.get('language')}'",
            "idioma_por_defecto": c.get("language"),
            "metricas": {"macro_f1": c.get("macro_f1"), "f1_ic95": c.get("f1_ci95"),
                         "accuracy": c.get("accuracy"), "wer_aprox": c.get("wer"),
                         "rtf": c.get("rtf")},
        }
