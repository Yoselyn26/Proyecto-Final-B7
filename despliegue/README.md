---
title: B7 Sentimiento Multimodal
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# API B7 — Análisis de Sentimiento Multimodal en Redes Sociales

Proyecto Final **IS056B Ingeniería del Conocimiento** · UNCP · 2026-II · Línea temática **B7**
Integrantes: _(completar)_

API REST propia (FastAPI) + dashboard web que integra los tres módulos entrenados por el equipo
y monitorea la **evolución del sentimiento de un tema** en el tiempo. **No llama a ninguna API
externa de IA**: los pesos se descargan una sola vez y todos los modelos se ejecutan dentro
del servidor.

| Modalidad | Modelo desplegado | Dataset | Métrica (test) |
|---|---|---|---|
| Texto | `distilbert-base-multilingual-cased` afinado (Transfer Learning) + respaldo TF-IDF | Multilingual Sentiment (Kaggle, 5 idiomas) | F1-macro 0.655 · acc 0.705 |
| Imagen | CLIP ViT-B/32 (feature extraction) + cabeza Keras Dense(128)→Dense(3) | MVSA-Single | F1-macro 0.642 · acc 0.666 |
| Audio | `openai/whisper-small` → `cardiffnlp/twitter-roberta-base-sentiment-latest` | 49 clips propios de TikTok | F1-macro 0.875 (IC95 0.77–0.96) · WER≈0.046 |
| Serie temporal | Agregación por intervalo + media móvil + tendencia lineal | Lo que registra la API | — |

## Arquitectura

```
                ┌──────────── /analizar/publicacion ────────────┐
 texto  ───────►│ Módulo TEXTO  (DistilBERT multilingüe)        │──┐
 imagen ───────►│ Módulo IMAGEN (CLIP + cabeza Keras)           │──┼─► Fusión tardía ─► resultado
 audio/video ──►│ Módulo AUDIO  (ffmpeg → Whisper → RoBERTa)    │──┘   (promedio ponderado)   │
                │      └─ transcripción ─► Módulo TEXTO (2ª opinión)                           │
                └───────────────────────────────────────────────┘                             ▼
                                                      SQLite (tema, fecha, probabilidades) ─► /tendencia
                                                                                              │
                                              Dashboard web "/" (se actualiza cada 5 s) ◄─────┘
```

- **Clases comunes:** `negative`, `neutral`, `positive` (con `sentimiento_es`). Las etiquetas del
  módulo de texto (`negativo/neutro/positivo`) se traducen solas.
- **Índice de sentimiento:** `P(positive) − P(negative)`, de −1 a 1. Es el valor que se grafica.
- **Fusión:** promedio ponderado de probabilidades. Peso de cada módulo = su F1-macro de test − 1/3
  (lo que mejora sobre el azar): audio 0.54, texto 0.32, imagen 0.31, normalizados según las
  modalidades enviadas. No se entrenó un modelo de fusión porque no hay un dataset con las tres
  modalidades de la misma publicación.
- **Flujo entre módulos:** la transcripción del audio también se clasifica con DistilBERT
  (`flujo.transcripcion_por_modulo_texto`), útil para audios que no están en inglés. No entra
  a la fusión para no contar el audio dos veces.

## Endpoints

Documentación interactiva en **`/docs`** (Swagger) y **`/redoc`**.

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/` | Dashboard: analizar publicaciones y monitorear un tema en vivo |
| POST | `/analizar/texto` | JSON `{texto, tema, motor}` → sentimiento |
| POST | `/analizar/imagen` | form-data `archivo` (+ `tema`) → sentimiento de la imagen/meme |
| POST | `/analizar/audio` | form-data `archivo` audio o video (+ `tema`, `idioma`) → transcripción + sentimiento |
| POST | `/analizar/publicacion` | form-data `texto`, `imagen`, `audio` (cualquier combinación) → resultado integrado |
| POST | `/analizar/lote` | CSV con `texto` y `fecha` → clasifica todo y arma la evolución histórica |
| GET | `/tendencia?tema=…` | Serie del índice por minuto/hora/día/semana, media móvil, tendencia |
| GET | `/historial?tema=…` | Últimos análisis guardados |
| GET | `/temas` | Temas monitoreados |
| DELETE | `/historial?tema=…` | Borra un tema (para reiniciar la demo) |
| GET | `/salud` | Estado de cada modelo (pendiente, cargando, listo, error) |
| GET | `/modelos` | Modelos, métricas, pesos de fusión y huellas SHA-256 de los archivos |

Ejemplos:

```bash
curl -X POST http://localhost:7860/analizar/texto -H "Content-Type: application/json" \
     -d '{"texto": "Me encanta este celular", "tema": "aurora phone"}'

curl -X POST http://localhost:7860/analizar/publicacion \
     -F texto="Lo peor que compré" -F imagen=@meme.jpg -F audio=@tiktok.mp4 -F tema="aurora phone"

curl -X POST http://localhost:7860/analizar/lote -F archivo=@ejemplos/lote_ejemplo.csv -F tema="aurora phone"
curl "http://localhost:7860/tendencia?tema=aurora%20phone&intervalo=dia"
```

Respuesta de un módulo (formato común):

```json
{"modalidad": "texto", "sentimiento": "positive", "sentimiento_es": "positivo", "confianza": 0.97,
 "probabilidades": {"negative": 0.01, "neutral": 0.02, "positive": 0.97}, "indice": 0.96,
 "motor": "distilbert", "tiempo_ms": 85, "tema": "aurora phone", "id_registro": 12}
```

## Estructura

```
app/
  main.py            endpoints y documentación
  modulos/texto.py   DistilBERT + respaldo TF-IDF (misma limpieza del notebook)
  modulos/imagen.py  CLIP + modelo_imagen.keras (mismo preprocesamiento del notebook)
  modulos/audio.py   ffmpeg + Whisper + RoBERTa (lógica de audio_inference.py)
  fusion.py          fusión tardía
  serie_temporal.py  historial SQLite y tendencia
  manifiesto.py      huellas SHA-256 de los modelos (versionado)
  static/index.html  dashboard (HTML + JS propio, gráfico en canvas sin librerías)
modelos/
  imagen/            modelo_imagen.keras, config, reporte y matriz de confusión
  audio/             config.json, audio_inference.py, reporte y errores de WER
  texto/             ⚠️ copiar desde Drive (ver modelos/texto/LEEME.md)
mlops/
  mlflow.db, mlruns/ experimentos del módulo de imagen (registro mvsa_imagen v1)
  registrar_modelos.py  agrega texto, audio y la versión desplegada
scripts/descargar_modelos.py   descarga los pesos preentrenados una sola vez
ejemplos/lote_ejemplo.csv      28 publicaciones de ejemplo redactadas por el equipo (no son datos reales)
tests/test_api.py              pruebas automáticas
notebooks/Despliegue_API_Colab.ipynb   levanta y prueba la API en Colab con los modelos reales
Dockerfile                     despliegue en Hugging Face Spaces
```

## 1. Poner el modelo de texto

El zip de resultados no incluía el modelo de texto (los notebooks lo guardan en Drive). Copia la
carpeta como explica **`modelos/texto/LEEME.md`**. Sin ella el módulo de texto aparece con
estado `error` en `/salud`; imagen y audio funcionan igual.

## 2. Ejecutar en local

Requiere Python 3.10–3.12 y, de preferencia, [ffmpeg](https://ffmpeg.org/) (para mp3/mp4/m4a).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/descargar_modelos.py                      # ~2 GB, solo la primera vez
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Abrir http://localhost:7860 (dashboard) y http://localhost:7860/docs (API). Los modelos se cargan
en segundo plano al arrancar; los chips de arriba del dashboard muestran cuándo están listos.

**En Google Colab:** abre `notebooks/Despliegue_API_Colab.ipynb`; descomprime el proyecto, copia el
modelo de texto desde Drive, corre las pruebas, levanta la API, la prueba endpoint por endpoint y
registra la versión en MLflow.

Variables opcionales: `B7_DISPOSITIVO=cuda`, `B7_PRECARGAR=0`, `B7_MAX_SEG_AUDIO=180`,
`B7_MAX_MB=25`, `B7_MAX_FILAS_LOTE=500`, `B7_ZONA_HORARIA=America/Lima`.

## 3. Desplegar en Hugging Face Spaces (gratis, enlace activo para la defensa)

1. En huggingface.co → **New Space** → SDK **Docker** → plantilla *Blank* → hardware *CPU basic*.
2. Sube **todo el contenido de esta carpeta** (el `README.md` ya trae la cabecera que Spaces necesita).
   Desde la web: *Files → Add file → Upload files* (los archivos grandes van por LFS solos). Con git:
   ```bash
   git lfs install
   git clone https://huggingface.co/spaces/USUARIO/b7-sentimiento && cd b7-sentimiento
   # copiar aquí los archivos del proyecto, incluido modelos/texto/modelo_bert/
   git add . && git commit -m "API B7" && git push
   ```
   _Alternativa para no subir los 540 MB de DistilBERT al Space:_ súbelo a un repositorio de modelo
   propio en Hugging Face y define en el Space la variable `B7_MODELO_TEXTO_HUB=usuario/repositorio`
   (si es privado, agrega también el secreto `HF_TOKEN`).
3. Espera a que termine *Building* (descarga los modelos una vez) → el enlace queda en
   `https://USUARIO-b7-sentimiento.hf.space`.

En la CPU gratuita el audio es lo más lento (Whisper-small transcribe más despacio que en la GPU
de Colab, donde el RTF fue 0.1). Cada respuesta trae `tiempo_ms`: mídelo en tu Space y usa clips
cortos en la defensa. El historial se borra cuando el Space se reinicia (disco no persistente): para la demo, cargar
`ejemplos/lote_ejemplo.csv` antes de presentar.

## 4. MLOps

- **Registro de experimentos y versionado:** `mlops/mlflow.db` ya contiene el experimento
  `B7_imagen_mvsa` (6 corridas: 3 CNN, fine-tuning, CLIP y modelo final) y el modelo registrado
  `mvsa_imagen` v1. Para agregar texto, audio y la versión desplegada:
  ```bash
  pip install -r requirements-mlops.txt
  python mlops/registrar_modelos.py
  mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db     # http://127.0.0.1:5000
  ```
  Ejecútalo **después** de copiar los archivos de texto (lee `registro_experimentos_texto.csv` y
  `metadata.json`).
- **Versión de los modelos en producción:** `/modelos` publica la huella SHA-256 de cada archivo y
  una huella global; `registrar_modelos.py` guarda ese manifiesto en el experimento
  `B7_despliegue`. Si cambia un modelo, cambia la huella y queda una nueva versión registrada.
- **Monitoreo:** cada predicción queda en `datos/historial.db` con fecha, modalidad, tema y
  probabilidades (`/historial`).
- **Pruebas:** `python -m pytest -q` (7 pruebas; usan el `modelo_imagen.keras` real y no
  necesitan internet).

## Limitaciones (para el informe)

- **Audio:** el sentimiento se calcula con un modelo entrenado en tweets en inglés y se evaluó
  con 49 clips en inglés; en otros idiomas conviene usar `idioma=es` y mirar la segunda opinión
  de DistilBERT.
- **Texto:** el dataset son fragmentos tipo noticia con etiquetas de estrellas, no tweets; la
  clase *neutral* es la más difícil (F1 ≈ 0.45).
- **Imagen:** el sentimiento visual es subjetivo; F1-macro 0.64 frente a 0.23 de la línea base.
- **Fusión:** los pesos salen de métricas medidas por separado, no de un entrenamiento conjunto.
- **Serie temporal:** describe la evolución de lo registrado (agregación y tendencia lineal);
  no es un pronóstico con LSTM/GRU.

## Datasets y modelos

- Niu, T. et al. (2016). *Sentiment Analysis on Multi-view Social Data* (MVSA). MMM 2016.
- suraj520. *Multilingual Sentiment Analysis*. Kaggle.
- Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
- Radford, A. et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper).
- Sanh, V. et al. (2019). *DistilBERT, a distilled version of BERT*.
- Loureiro, D. et al. (2022). *TimeLMs: Diachronic Language Models from Twitter* (twitter-roberta-base-sentiment-latest).
