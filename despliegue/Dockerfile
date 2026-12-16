# Imagen para Hugging Face Spaces (SDK "Docker") o cualquier servidor con Docker.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 KERAS_BACKEND=torch
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Spaces ejecuta el contenedor con el usuario 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --user -r requirements.txt

COPY --chown=user . .
# Descarga los pesos preentrenados durante la construcción (CLIP, Whisper, RoBERTa y,
# si se define B7_MODELO_TEXTO_HUB, el DistilBERT afinado del equipo). Así la API arranca rápido.
ARG B7_MODELO_TEXTO_HUB=""
RUN python scripts/descargar_modelos.py

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
