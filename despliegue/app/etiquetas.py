"""Unifica las etiquetas de los tres módulos.

Cada módulo se entrenó con nombres distintos:
  - texto  (DistilBERT): negativo / neutro / positivo
  - imagen (MVSA, CLIP): negative / neutral / positive
  - audio  (RoBERTa)   : negative / neutral / positive  (o label_0 / label_1 / label_2)
La API trabaja siempre con negative / neutral / positive y agrega el nombre en español.
"""
from .config import CLASES, CLASES_ES

_EQUIVALENCIAS = {
    "negative": "negative", "negativo": "negative", "neg": "negative", "label_0": "negative",
    "neutral": "neutral", "neutro": "neutral", "neu": "neutral", "label_1": "neutral",
    "positive": "positive", "positivo": "positive", "pos": "positive", "label_2": "positive",
}


def normalizar(etiqueta):
    clave = str(etiqueta).strip().lower()
    if clave not in _EQUIVALENCIAS:
        raise ValueError(f"Etiqueta desconocida: {etiqueta!r}")
    return _EQUIVALENCIAS[clave]


def armar_resultado(modalidad, probs, **extra):
    """probs: dict con las 3 clases canónicas -> probabilidad. Devuelve el formato común de la API."""
    total = sum(probs.get(c, 0.0) for c in CLASES) or 1.0
    probs = {c: round(float(probs.get(c, 0.0)) / total, 4) for c in CLASES}
    ganadora = max(CLASES, key=lambda c: probs[c])
    return {
        "modalidad": modalidad,
        "sentimiento": ganadora,
        "sentimiento_es": CLASES_ES[ganadora],
        "confianza": probs[ganadora],
        "probabilidades": probs,
        # índice continuo en [-1, 1]: se usa en la serie temporal
        "indice": round(probs["positive"] - probs["negative"], 4),
        **extra,
    }
