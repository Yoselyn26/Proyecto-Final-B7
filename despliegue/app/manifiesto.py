"""Versionado por contenido de los modelos desplegados (huella SHA-256 de cada archivo).

Es la misma idea que usa DVC: si un archivo de modelo cambia, cambia su huella. La API
la publica en /modelos y el script mlops/registrar_modelos.py la guarda en MLflow, así se
puede comprobar qué versión exacta de cada modelo está respondiendo en la demo.
"""
import hashlib
import json
from datetime import datetime, timezone

from .config import DIR_MODELOS, VERSION_API

EXTENSIONES = {".keras", ".safetensors", ".bin", ".joblib", ".json", ".txt", ".pt", ".model", ".py"}


def _sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for parte in iter(lambda: f.read(bloque), b""):
            h.update(parte)
    return h.hexdigest()


def generar(dir_modelos=None):
    base = dir_modelos or DIR_MODELOS
    archivos = {}
    for ruta in sorted(base.rglob("*")):
        if ruta.is_file() and ruta.suffix in EXTENSIONES and "__pycache__" not in ruta.parts:
            rel = ruta.relative_to(base).as_posix()
            archivos[rel] = {"sha256": _sha256(ruta)[:16], "bytes": ruta.stat().st_size}
    huella = hashlib.sha256(json.dumps(archivos, sort_keys=True).encode()).hexdigest()[:12]
    return {"version_api": VERSION_API, "huella_modelos": huella,
            "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"), "archivos": archivos}


_cache = None


def obtener():
    global _cache
    if _cache is None:
        _cache = generar()
    return _cache
