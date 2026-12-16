"""Descarga a la caché local los pesos preentrenados que usan los módulos.

    python scripts/descargar_modelos.py

- CLIP (imagen), Whisper y RoBERTa (audio): nombres tomados de los config de cada módulo.
- DistilBERT afinado (texto): solo si la variable B7_MODELO_TEXTO_HUB tiene el nombre de un
  repositorio de Hugging Face del equipo (ej.: "usuario/b7-distilbert-sentimiento"); se guarda
  en modelos/texto/modelo_bert/. Si el modelo ya está copiado en esa carpeta, no hace falta.
Después de esto la API no necesita internet para responder.
"""
import json
import os
import sys
from pathlib import Path

from huggingface_hub import list_repo_files, snapshot_download

RAIZ = Path(__file__).resolve().parent.parent
PATRONES = ["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.*"]


def leer(ruta):
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


def main():
    img = leer(RAIZ / "modelos" / "imagen" / "config_imagen.json")
    aud = leer(RAIZ / "modelos" / "audio" / "config.json")
    repos = [img.get("backbone", "openai/clip-vit-base-patch32"),
             aud.get("whisper_model", "openai/whisper-small"),
             aud.get("sentiment_model", "cardiffnlp/twitter-roberta-base-sentiment-latest")]
    for repo in repos:
        print("⬇", repo, flush=True)
        archivos = list_repo_files(repo)
        # pesos en safetensors si existen; si no, pytorch_model.bin (nunca los de TF/Flax)
        extra = [] if any(a.endswith(".safetensors") for a in archivos) else ["pytorch_model.bin"]
        snapshot_download(repo, allow_patterns=PATRONES + extra)

    repo_texto = os.getenv("B7_MODELO_TEXTO_HUB", "").strip()
    destino = RAIZ / "modelos" / "texto" / "modelo_bert"
    if repo_texto and not (destino / "config.json").exists():
        print("⬇", repo_texto, "→", destino, flush=True)
        snapshot_download(repo_texto, local_dir=destino, token=os.getenv("HF_TOKEN") or None)
    print("✓ Modelos listos")


if __name__ == "__main__":
    sys.exit(main())
