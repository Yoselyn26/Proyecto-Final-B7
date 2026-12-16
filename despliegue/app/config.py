"""Configuración central de la API B7 (rutas, límites y clases)."""
import os
from pathlib import Path

# Keras 3 puede usar PyTorch como motor: así no hace falta instalar TensorFlow
# para cargar la cabeza del módulo de imagen (modelo_imagen.keras).
os.environ.setdefault("KERAS_BACKEND", "torch")

RAIZ = Path(__file__).resolve().parent.parent
DIR_MODELOS = Path(os.getenv("B7_DIR_MODELOS", RAIZ / "modelos"))
DIR_DATOS = Path(os.getenv("B7_DIR_DATOS", RAIZ / "datos"))
DIR_TEXTO = DIR_MODELOS / "texto"
DIR_IMAGEN = DIR_MODELOS / "imagen"
DIR_AUDIO = DIR_MODELOS / "audio"
RUTA_HISTORIAL = DIR_DATOS / "historial.db"

VERSION_API = "1.0.0"

# Clases comunes del sistema (las mismas carpetas del módulo de audio y de MVSA)
CLASES = ["negative", "neutral", "positive"]
CLASES_ES = {"negative": "negativo", "neutral": "neutral", "positive": "positivo"}
AZAR_F1 = 1 / 3  # F1-macro esperado de un clasificador al azar con 3 clases

# Límites para que el servidor gratuito (CPU) no se sature
MAX_MB_ARCHIVO = float(os.getenv("B7_MAX_MB", 25))
MAX_SEG_AUDIO = float(os.getenv("B7_MAX_SEG_AUDIO", 180))
MAX_FILAS_LOTE = int(os.getenv("B7_MAX_FILAS_LOTE", 500))
MAX_CARACTERES = 5000

# "cpu", "cuda" o vacío para elegir solo
DISPOSITIVO = os.getenv("B7_DISPOSITIVO", "").strip() or None
# Cargar los modelos en segundo plano al arrancar (1) o recién en la primera petición (0)
PRECARGAR = os.getenv("B7_PRECARGAR", "1") == "1"


def dispositivo():
    if DISPOSITIVO:
        return DISPOSITIVO
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
