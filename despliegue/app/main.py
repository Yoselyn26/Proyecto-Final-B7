"""API REST del sistema B7 — Análisis de Sentimiento en Redes Sociales (IS056B, UNCP 2026-II).

Integra los modelos entrenados por el equipo:
  - Texto : DistilBERT multilingüe afinado        (Modulo_Texto_NLP_B7.ipynb)
  - Imagen: CLIP ViT-B/32 + cabeza Keras (MVSA)    (B7_Modulo_Imagen_MVSA.ipynb)
  - Audio : Whisper-small + RoBERTa de sentimiento (B7_Modulo_Audio_v3.ipynb)
  - Serie temporal: evolución del sentimiento por tema con lo que registra la API
Todo corre en este servidor: no se llama a ninguna API externa de IA.

Ejecutar:  uvicorn app.main:app --host 0.0.0.0 --port 7860
Documentación interactiva: /docs (Swagger) y /redoc
"""
import csv
import io
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import config, manifiesto, serie_temporal
from .fusion import fusionar, pesos_por_metricas
from .modulos.audio import ModuloAudio
from .modulos.base import ModuloNoDisponible
from .modulos.imagen import ModuloImagen
from .modulos.texto import ModuloTexto

# Los tres módulos (se pueden reemplazar en las pruebas automáticas)
MODULOS = {"texto": ModuloTexto(), "imagen": ModuloImagen(), "audio": ModuloAudio()}
INICIO = time.time()


def _precargar():
    for m in MODULOS.values():
        try:
            m.cargar()
        except ModuloNoDisponible:
            pass  # queda registrado en /salud
    manifiesto.obtener()


@asynccontextmanager
async def ciclo_de_vida(app):
    serie_temporal.iniciar()
    if config.PRECARGAR:
        threading.Thread(target=_precargar, daemon=True).start()
    yield


ETIQUETAS_DOC = [
    {"name": "Análisis", "description": "Clasifican el sentimiento (negative / neutral / positive)."},
    {"name": "Serie temporal", "description": "Evolución del sentimiento de un tema a lo largo del tiempo."},
    {"name": "Sistema", "description": "Estado, modelos desplegados y métricas (MLOps)."},
]

app = FastAPI(
    title="API B7 — Sentimiento multimodal en redes sociales",
    version=config.VERSION_API,
    description=(
        "Sistema multimodal del Proyecto Final IS056B (línea **B7**). Recibe el **texto**, la "
        "**imagen** y/o el **audio o video** de una publicación, devuelve su sentimiento y lo "
        "acumula por **tema** para monitorear su evolución en el tiempo.\n\n"
        "Todas las respuestas usan las clases `negative`, `neutral`, `positive` (con su nombre "
        "en español en `sentimiento_es`) y un `indice` = P(positive) − P(negative) en [−1, 1]."
    ),
    openapi_tags=ETIQUETAS_DOC,
    lifespan=ciclo_de_vida,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(ModuloNoDisponible)
async def _no_disponible(_, exc):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _valor_invalido(_, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------------- utilidades ----------------
def _leer(archivo: UploadFile):
    datos = archivo.file.read(int(config.MAX_MB_ARCHIVO * 1024 * 1024) + 1)
    if len(datos) > config.MAX_MB_ARCHIVO * 1024 * 1024:
        raise HTTPException(413, f"El archivo supera {config.MAX_MB_ARCHIVO:g} MB.")
    if not datos:
        raise HTTPException(422, "El archivo está vacío.")
    return datos


def _pesos():
    return pesos_por_metricas({
        "texto": MODULOS["texto"].info().get("metricas", {}).get("test_f1_macro"),
        "imagen": MODULOS["imagen"].info().get("metricas", {}).get("test_f1_macro"),
        "audio": MODULOS["audio"].info().get("metricas", {}).get("macro_f1"),
    })


def _cronometrar(func, *args, **kwargs):
    t0 = time.time()
    r = func(*args, **kwargs)
    r["tiempo_ms"] = int((time.time() - t0) * 1000)
    return r


def _guardar(registrar, tema, r, fuente="api", resumen=None):
    if registrar:
        r["id_registro"] = serie_temporal.registrar(tema, r, fuente=fuente, resumen=resumen)
        r["tema"] = serie_temporal.normalizar_tema(tema)
    return r


# ---------------- esquemas para la documentación ----------------
class EntradaTexto(BaseModel):
    texto: str = Field(..., min_length=1, max_length=config.MAX_CARACTERES,
                       examples=["Me encanta este producto, superó todas mis expectativas"])
    tema: str = Field("general", examples=["lanzamiento celular X"])
    motor: Literal["auto", "distilbert", "tfidf"] = "auto"
    registrar: bool = Field(True, description="Guardar el resultado en la serie temporal del tema")


class Probabilidades(BaseModel):
    negative: float
    neutral: float
    positive: float


class Resultado(BaseModel):
    modalidad: str
    sentimiento: str
    sentimiento_es: str
    confianza: float
    probabilidades: Probabilidades
    indice: float
    tiempo_ms: Optional[int] = None
    tema: Optional[str] = None
    id_registro: Optional[int] = None
    model_config = {"extra": "allow"}


# ---------------- páginas y sistema ----------------
@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(config.RAIZ / "app" / "static" / "index.html")


@app.get("/salud", tags=["Sistema"], summary="Estado de la API y de cada modelo")
def salud():
    estados = {n: m.estado() for n, m in MODULOS.items()}
    return {"api": "ok", "version": config.VERSION_API,
            "segundos_activo": int(time.time() - INICIO),
            "dispositivo": config.dispositivo(), "modulos": estados}


@app.get("/modelos", tags=["Sistema"], summary="Modelos desplegados, métricas, pesos de fusión y huellas")
def modelos():
    man = manifiesto.obtener()
    return {"version_api": config.VERSION_API, "huella_modelos": man["huella_modelos"],
            "modulos": {n: m.info() for n, m in MODULOS.items()},
            "fusion": {"metodo": "promedio ponderado de probabilidades (late fusion)",
                       "peso": "F1-macro de test − 1/3 (mejora sobre el azar)",
                       "pesos": _pesos()},
            "archivos": man["archivos"]}


# ---------------- análisis ----------------
@app.post("/analizar/texto", tags=["Análisis"], response_model=Resultado,
          summary="Sentimiento de un texto (es, en, fr, de, it)")
def analizar_texto(entrada: EntradaTexto):
    r = _cronometrar(MODULOS["texto"].predecir, entrada.texto, entrada.motor)
    return _guardar(entrada.registrar, entrada.tema, r, resumen=entrada.texto)


@app.post("/analizar/imagen", tags=["Análisis"], response_model=Resultado,
          summary="Sentimiento de una imagen o meme")
def analizar_imagen(archivo: UploadFile = File(..., description="JPG, PNG, WEBP o GIF"),
                    tema: str = Form("general"), registrar: bool = Form(True)):
    r = _cronometrar(MODULOS["imagen"].predecir, _leer(archivo))
    return _guardar(registrar, tema, r, resumen=archivo.filename)


@app.post("/analizar/audio", tags=["Análisis"], response_model=Resultado,
          summary="Transcribe un audio o video (TikTok/reel) y clasifica su sentimiento")
def analizar_audio(archivo: UploadFile = File(..., description="mp3, wav, m4a, ogg, mp4 o webm"),
                   tema: str = Form("general"),
                   idioma: Optional[str] = Form(None, description="'en' por defecto; 'es', 'fr'...; 'auto' para detectar"),
                   registrar: bool = Form(True)):
    idioma = "" if (idioma or "").lower() == "auto" else idioma
    r = _cronometrar(MODULOS["audio"].predecir, _leer(archivo), archivo.filename or "audio", idioma)
    return _guardar(registrar, tema, r, resumen=r.get("transcripcion"))


@app.post("/analizar/publicacion", tags=["Análisis"],
          summary="Publicación completa: texto + imagen + audio → sentimiento integrado")
def analizar_publicacion(texto: Optional[str] = Form(None), imagen: Optional[UploadFile] = File(None),
                         audio: Optional[UploadFile] = File(None), tema: str = Form("general"),
                         idioma: Optional[str] = Form(None), registrar: bool = Form(True)):
    """Envía cualquier combinación de modalidades (al menos una). Flujo de datos:

    1. Cada modalidad pasa por su módulo.
    2. La **transcripción** del audio también pasa por el módulo de **texto** (DistilBERT
       multilingüe) como segunda opinión; no entra a la fusión para no contar el audio dos veces.
    3. Las probabilidades se combinan con un promedio ponderado por el F1-macro de cada módulo.
    4. El resultado integrado se guarda en la serie temporal del tema.
    """
    t0 = time.time()
    tiene_imagen = imagen is not None and imagen.filename
    tiene_audio = audio is not None and audio.filename
    if not (texto and texto.strip()) and not tiene_imagen and not tiene_audio:
        raise HTTPException(422, "Envía al menos una modalidad: texto, imagen o audio.")

    resultados, segunda_opinion = {}, None
    if texto and texto.strip():
        resultados["texto"] = _cronometrar(MODULOS["texto"].predecir, texto)
    if tiene_imagen:
        resultados["imagen"] = _cronometrar(MODULOS["imagen"].predecir, _leer(imagen))
    if tiene_audio:
        idioma = "" if (idioma or "").lower() == "auto" else idioma
        resultados["audio"] = _cronometrar(MODULOS["audio"].predecir, _leer(audio), audio.filename, idioma)
        transcripcion = resultados["audio"].get("transcripcion", "")
        if transcripcion:
            try:
                segunda_opinion = MODULOS["texto"].predecir(transcripcion)
            except (ModuloNoDisponible, ValueError):
                segunda_opinion = None

    integrado = fusionar(resultados, _pesos())
    integrado["tiempo_ms"] = int((time.time() - t0) * 1000)
    resumen = " | ".join(filter(None, [texto, resultados.get("audio", {}).get("transcripcion")]))
    _guardar(registrar, tema, integrado, fuente="publicacion", resumen=resumen or "publicación sin texto")
    return {"resultado": integrado, "modulos": resultados,
            "flujo": {"transcripcion_por_modulo_texto": segunda_opinion}}


@app.post("/analizar/lote", tags=["Serie temporal"],
          summary="Analiza un CSV de publicaciones con fecha y arma su evolución")
def analizar_lote(archivo: UploadFile = File(..., description="CSV con columna 'texto' y opcional 'fecha'"),
                  tema: str = Form(...), motor: Literal["auto", "distilbert", "tfidf"] = Form("auto")):
    """Columnas: `texto` (obligatoria) y `fecha` (opcional, AAAA-MM-DD o AAAA-MM-DD HH:MM).
    También se aceptan los nombres `tweet`, `text`, `date` o `created_at`. Máximo de filas:
    `B7_MAX_FILAS_LOTE` (500 por defecto)."""
    crudo = _leer(archivo)
    try:
        contenido = crudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        contenido = crudo.decode("latin-1")
    lector = csv.DictReader(io.StringIO(contenido))
    columnas = {c.strip().lower(): c for c in (lector.fieldnames or [])}
    col_texto = next((columnas[c] for c in ("texto", "tweet", "text") if c in columnas), None)
    col_fecha = next((columnas[c] for c in ("fecha", "date", "created_at") if c in columnas), None)
    if not col_texto:
        raise HTTPException(422, f"El CSV necesita una columna 'texto'. Columnas recibidas: {lector.fieldnames}")

    filas = [f for f in lector if (f.get(col_texto) or "").strip()]
    if len(filas) > config.MAX_FILAS_LOTE:
        raise HTTPException(413, f"Máximo {config.MAX_FILAS_LOTE} filas por lote (llegaron {len(filas)}).")
    # Validar todas las fechas antes de guardar nada
    fechas = [serie_temporal.leer_fecha(f.get(col_fecha)) if col_fecha else None for f in filas]

    t0 = time.time()
    procesadas = []
    for fila, fecha in zip(filas, fechas):
        r = MODULOS["texto"].predecir(fila[col_texto], motor)
        serie_temporal.registrar(tema, r, fuente="lote", fecha=fecha, resumen=fila[col_texto])
        procesadas.append({"texto": fila[col_texto][:120], "fecha": fecha.isoformat(timespec="minutes") if fecha else None,
                           "sentimiento": r["sentimiento"], "confianza": r["confianza"]})
    return {"tema": serie_temporal.normalizar_tema(tema), "procesadas": len(procesadas),
            "segundos": round(time.time() - t0, 1), "muestra": procesadas[:20],
            "tendencia": serie_temporal.tendencia(tema)}


# ---------------- serie temporal ----------------
@app.get("/tendencia", tags=["Serie temporal"], summary="Evolución del sentimiento de un tema")
def ver_tendencia(tema: str = Query(..., examples=["general"]),
                  intervalo: Literal["auto", "minuto", "hora", "dia", "semana"] = "auto",
                  modalidad: Optional[Literal["texto", "imagen", "audio", "multimodal"]] = None,
                  desde: Optional[str] = None, hasta: Optional[str] = None):
    return serie_temporal.tendencia(tema, intervalo, modalidad, desde, hasta)


@app.get("/historial", tags=["Serie temporal"], summary="Últimos análisis registrados")
def ver_historial(tema: Optional[str] = None, limite: int = Query(50, ge=1, le=500)):
    return serie_temporal.historial(tema, limite)


@app.get("/temas", tags=["Serie temporal"], summary="Temas monitoreados")
def ver_temas():
    return serie_temporal.temas()


@app.delete("/historial", tags=["Serie temporal"], summary="Borra el historial de un tema")
def borrar_historial(tema: str = Query(...)):
    return {"tema": serie_temporal.normalizar_tema(tema), "borrados": serie_temporal.borrar(tema)}
