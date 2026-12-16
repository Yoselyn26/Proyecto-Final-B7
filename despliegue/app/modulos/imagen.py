"""Módulo de IMAGEN: CLIP ViT-B/32 (extractor) + cabeza Keras entrenada (B7_Modulo_Imagen_MVSA.ipynb).

Reproduce exactamente el preprocesamiento del notebook:
  1. PIL -> RGB -> resize a 224x224 -> JPEG calidad 95  (paso "Limpieza de imágenes")
  2. CLIPImageProcessor + CLIPVisionModelWithProjection -> image_embeds (512)
  3. normalización L2 y escala por sqrt(512)            (función embeddings_clip)
  4. cabeza Dense(128) -> Dense(3) guardada en modelo_imagen.keras
"""
import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from .. import config
from ..etiquetas import armar_resultado, normalizar
from .base import Modulo, leer_json


class ModuloImagen(Modulo):
    nombre = "imagen"

    def __init__(self, carpeta=None):
        super().__init__()
        self.carpeta = carpeta or config.DIR_IMAGEN
        self.cfg = leer_json(self.carpeta / "config_imagen.json", {}) or {}
        self.clases = [normalizar(c) for c in self.cfg.get("clases", config.CLASES)]
        self.img_size = tuple(self.cfg.get("img_size", (224, 224)))
        self.backbone = self.cfg.get("backbone", "openai/clip-vit-base-patch32")
        self.procesador = self.clip = self.cabeza = None

    def _cargar(self):
        ruta = self.carpeta / "modelo_imagen.keras"
        if not ruta.exists():
            raise FileNotFoundError(f"Falta {ruta}")
        import keras
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.cabeza = keras.saving.load_model(ruta, compile=False)
        self.procesador = CLIPImageProcessor.from_pretrained(self.backbone)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(self.backbone)
        self.clip.to(config.dispositivo()).eval()
        self._torch = torch

    # Separado para poder probarlo sin descargar CLIP
    def preparar(self, contenido):
        try:
            with Image.open(io.BytesIO(contenido)) as im:
                im = im.convert("RGB").resize(self.img_size)
        except (UnidentifiedImageError, OSError) as e:
            raise ValueError("El archivo no es una imagen válida (usa JPG, PNG, WEBP o GIF).") from e
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def embedding(self, imagen):
        entradas = self.procesador(images=[imagen], return_tensors="pt").to(self.clip.device)
        with self._torch.no_grad():
            e = self.clip(**entradas).image_embeds.cpu().numpy().astype("float32")
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        return e * np.sqrt(e.shape[1])

    def predecir(self, contenido):
        self.cargar()
        imagen = self.preparar(contenido)
        with self._lock_uso:
            p = np.asarray(self.cabeza.predict(self.embedding(imagen), verbose=0))[0]
        return armar_resultado("imagen", dict(zip(self.clases, p.tolist())),
                               modelo=f"{self.backbone} + cabeza Keras")

    def info(self):
        return {
            "modelo": f"{self.backbone} (feature extraction) + Dense(128) + Dense(3)",
            "dataset": "MVSA-Single (Niu et al., 2016) — etiqueta de la imagen",
            "fase": self.cfg.get("fase"),
            "registro_mlflow": "mvsa_imagen v1 (mlops/mlflow.db)",
            "metricas": {"test_f1_macro": round(self.cfg.get("test_f1_macro", 0), 4),
                         "test_accuracy": round(self.cfg.get("test_accuracy", 0), 4)},
        }
