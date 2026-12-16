"""Pruebas automáticas de la API (no descargan modelos de Hugging Face).

- El módulo de TEXTO se prueba con un TF-IDF entrenado aquí mismo (mismo formato que el
  joblib del notebook) para recorrer el código real de carga y predicción.
- El módulo de IMAGEN carga el modelo_imagen.keras REAL; solo CLIP se reemplaza por un
  vector aleatorio de 512 dimensiones.
- El módulo de AUDIO usa ffmpeg real para decodificar y reemplaza Whisper/RoBERTa.

Ejecutar desde la raíz del proyecto:  python -m pytest -q
"""
import io
import os
import shutil
import wave

import numpy as np
import pytest

os.environ["B7_PRECARGAR"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from app import config, main, serie_temporal  # noqa: E402
from app.modulos.audio import ModuloAudio  # noqa: E402
from app.modulos.imagen import ModuloImagen  # noqa: E402
from app.modulos.texto import ModuloTexto  # noqa: E402


@pytest.fixture(scope="module")
def carpeta_texto(tmp_path_factory):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from app.modulos.texto import limpieza_fuerte
    textos = ["me encanta excelente feliz", "odio terrible horrible malo", "la reunión es a las cinco",
              "love it amazing great", "awful worst hate", "the meeting is on monday"] * 5
    y = [2, 0, 1, 2, 0, 1] * 5
    vec = TfidfVectorizer().fit([limpieza_fuerte(t) for t in textos])
    clf = LogisticRegression(max_iter=500).fit(vec.transform([limpieza_fuerte(t) for t in textos]), y)
    d = tmp_path_factory.mktemp("texto")
    joblib.dump({"vectorizador": vec, "clasificador": clf, "clases": ["negativo", "neutro", "positivo"]},
                d / "tfidf_lr.joblib")
    return d


@pytest.fixture(scope="module")
def cliente(carpeta_texto, tmp_path_factory):
    serie_temporal.iniciar(str(tmp_path_factory.mktemp("datos") / "historial.db"))

    texto = ModuloTexto(carpeta_texto)

    imagen = ModuloImagen()
    def cargar_imagen():
        import keras
        imagen.cabeza = keras.saving.load_model(imagen.carpeta / "modelo_imagen.keras", compile=False)
    imagen._cargar = cargar_imagen
    rng = np.random.default_rng(0)
    imagen.embedding = lambda im: (lambda e: e / np.linalg.norm(e) * np.sqrt(512))(
        rng.standard_normal((1, 512)).astype("float32"))

    audio = ModuloAudio()
    audio._cargar = lambda: None
    audio.transcribir = lambda y, idioma=None: "I love this phone, the camera is amazing"
    audio.sentimiento_de_texto = lambda t: {"negative": 0.05, "neutral": 0.15, "positive": 0.80}

    main.MODULOS.update(texto=texto, imagen=imagen, audio=audio)
    with TestClient(main.app) as c:
        yield c


def _png():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGBA", (300, 180), (200, 30, 30, 128)).save(buf, format="PNG")
    return buf.getvalue()


def _wav(segundos=1.5, sr=22050):
    t = np.linspace(0, segundos, int(sr * segundos), endpoint=False)
    s = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(s.tobytes())
    return buf.getvalue()


def test_salud_y_modelos(cliente):
    r = cliente.get("/salud").json()
    assert r["api"] == "ok" and set(r["modulos"]) == {"texto", "imagen", "audio"}
    m = cliente.get("/modelos").json()
    assert set(m["fusion"]["pesos"]) == {"texto", "imagen", "audio"}
    assert m["fusion"]["pesos"]["audio"] > m["fusion"]["pesos"]["imagen"]  # audio tiene mayor F1
    assert "imagen/modelo_imagen.keras" in m["archivos"]


def test_texto(cliente):
    r = cliente.post("/analizar/texto", json={"texto": "Me encanta, excelente!", "tema": "Prueba"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["sentimiento"] == "positive" and d["motor"] == "tfidf" and d["tema"] == "prueba"
    assert abs(sum(d["probabilidades"].values()) - 1) < 1e-3
    assert cliente.post("/analizar/texto", json={"texto": ""}).status_code == 422
    assert cliente.post("/analizar/texto", json={"texto": "hola", "motor": "distilbert"}).status_code == 503


def test_imagen_con_cabeza_real(cliente):
    r = cliente.post("/analizar/imagen", files={"archivo": ("meme.png", _png(), "image/png")},
                     data={"tema": "prueba"})
    assert r.status_code == 200, r.text
    assert r.json()["sentimiento"] in config.CLASES
    malo = cliente.post("/analizar/imagen", files={"archivo": ("x.png", b"no soy imagen", "image/png")})
    assert malo.status_code == 422


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg no instalado")
def test_audio(cliente):
    r = cliente.post("/analizar/audio", files={"archivo": ("clip.wav", _wav(), "audio/wav")},
                     data={"tema": "prueba"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["sentimiento"] == "positive" and d["transcripcion"] and 1.4 < d["duracion_s"] < 1.6


def test_publicacion_multimodal(cliente):
    files = {"imagen": ("meme.png", _png(), "image/png")}
    if shutil.which("ffmpeg"):
        files["audio"] = ("clip.wav", _wav(), "audio/wav")
    r = cliente.post("/analizar/publicacion", data={"texto": "odio esto, terrible", "tema": "prueba"}, files=files)
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d["modulos"]) >= {"texto", "imagen"}
    assert abs(sum(d["resultado"]["pesos_usados"].values()) - 1) < 1e-3
    if "audio" in d["modulos"]:
        assert d["flujo"]["transcripcion_por_modulo_texto"]["sentimiento"] == "positive"
    assert cliente.post("/analizar/publicacion", data={"tema": "x"}).status_code == 422


def test_lote_y_tendencia(cliente):
    filas = ["texto,fecha"] + [f"{'me encanta excelente' if d % 2 else 'odio terrible'},2026-11-{d:02d} 10:00"
                               for d in range(1, 11)]
    csv = ("\n".join(filas)).encode()
    r = cliente.post("/analizar/lote", files={"archivo": ("lote.csv", csv, "text/csv")}, data={"tema": "Marca X"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["procesadas"] == 10 and d["tendencia"]["intervalo"] == "dia"
    assert len(d["tendencia"]["puntos"]) == 10
    assert d["tendencia"]["tendencia"]["direccion"] in {"al_alza", "a_la_baja", "estable"}
    t = cliente.get("/tendencia", params={"tema": "marca x", "intervalo": "semana"}).json()
    assert t["total"] == 10 and t["intervalo"] == "semana"
    assert any(x["tema"] == "marca x" for x in cliente.get("/temas").json())
    malo = cliente.post("/analizar/lote", files={"archivo": ("l.csv", b"texto,fecha\nhola,ayer", "text/csv")},
                        data={"tema": "y"})
    assert malo.status_code == 422
    assert cliente.delete("/historial", params={"tema": "marca x"}).json()["borrados"] == 10


def test_dashboard_y_docs(cliente):
    assert "Monitor de sentimiento" in cliente.get("/").text
    assert cliente.get("/openapi.json").status_code == 200
