"""Registra en MLflow los experimentos de texto y audio y la versión desplegada de la API.

Usa la MISMA base mlflow.db que generó el notebook de imagen (experimento
B7_imagen_mvsa y modelo registrado mvsa_imagen v1), así los tres módulos y el
despliegue quedan en un solo lugar.

    python mlops/registrar_modelos.py            # registra lo que falte
    python mlops/registrar_modelos.py --forzar   # vuelve a registrar texto y audio
    mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db   # ver en http://127.0.0.1:5000

Experimentos que crea:
  - B7_texto      : una corrida por fila de registro_experimentos_texto.csv (si está en modelos/texto/)
  - B7_audio      : una corrida por tamaño de Whisper (tabla de reporte_audio.md) + el modelo final
  - B7_despliegue : una corrida por versión desplegada, con las huellas SHA-256 de los modelos
"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import mlflow

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from app import config, manifiesto  # noqa: E402
from app.fusion import pesos_por_metricas  # noqa: E402
from app.modulos.audio import ModuloAudio  # noqa: E402
from app.modulos.imagen import ModuloImagen  # noqa: E402
from app.modulos.texto import ModuloTexto  # noqa: E402


def _numero(valor):
    try:
        return float(valor)
    except (TypeError, ValueError):
        return None


def _experimento(nombre):
    """Crea el experimento guardando sus archivos en mlops/mlruns (no en la carpeta actual)."""
    if mlflow.get_experiment_by_name(nombre) is None:
        mlflow.create_experiment(nombre, artifact_location=(RAIZ / "mlops" / "mlruns" / nombre).as_uri())
    mlflow.set_experiment(nombre)


def _ya_tiene_corridas(nombre):
    exp = mlflow.get_experiment_by_name(nombre)
    return exp is not None and not mlflow.search_runs([exp.experiment_id], max_results=1).empty


def registrar_texto(forzar):
    nombre = "B7_texto"
    if _ya_tiene_corridas(nombre) and not forzar:
        print(f"· {nombre}: ya registrado (usa --forzar para repetir)")
        return
    _experimento(nombre)
    carpeta = config.DIR_TEXTO
    registro = next((carpeta / n for n in ("registro_experimentos_texto.csv", "registro_experimentos.csv")
                     if (carpeta / n).exists()), None)
    if registro:
        with open(registro, encoding="utf-8-sig") as f:
            for fila in csv.DictReader(f):
                with mlflow.start_run(run_name=fila.get("modelo", "texto")):
                    for parte in str(fila.get("parametros", "")).split(";"):
                        if "=" in parte:
                            k, v = parte.split("=", 1)
                            mlflow.log_param(k.strip()[:250], v.strip()[:500])
                    for k, v in fila.items():
                        if k not in ("modelo", "parametros") and _numero(v) is not None:
                            mlflow.log_metric(k, _numero(v))
                        elif k in ("fecha", "responsable", "observaciones", "modulo") and v:
                            mlflow.set_tag(k, v[:500])
        print(f"✓ {nombre}: corridas desde {registro.name}")
    info = ModuloTexto().info()
    with mlflow.start_run(run_name="modelo_final_texto"):
        mlflow.log_params({"modelo": info["modelo"], "respaldo": info["respaldo"], "dataset": info["dataset"]})
        mlflow.log_metrics({k: float(v) for k, v in info["metricas"].items() if v is not None})
        mlflow.set_tag("fuente_metricas", info["fuente_metricas"])
        for archivo in ("clases.json", "metadata.json"):
            if (carpeta / archivo).exists():
                mlflow.log_artifact(str(carpeta / archivo), artifact_path="modelo_texto")
    print(f"✓ {nombre}: modelo final")


def _tabla_whisper(md):
    filas = []
    for linea in md.splitlines():
        celdas = [c.strip() for c in linea.strip().strip("|").split("|")]
        if len(celdas) >= 9 and celdas[0].startswith("whisper-"):
            nombres = ["wer", "n_ref", "rtf", "acc", "f1", "f1_lo", "f1_hi", "seconds"]
            filas.append((celdas[0], {n: _numero(v) for n, v in zip(nombres, celdas[1:9])}))
    return filas


def registrar_audio(forzar):
    nombre = "B7_audio"
    if _ya_tiene_corridas(nombre) and not forzar:
        print(f"· {nombre}: ya registrado (usa --forzar para repetir)")
        return
    _experimento(nombre)
    carpeta = config.DIR_AUDIO
    cfg = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    reporte = carpeta / "reporte_audio.md"
    for modelo, metricas in _tabla_whisper(reporte.read_text(encoding="utf-8") if reporte.exists() else ""):
        with mlflow.start_run(run_name=modelo):
            mlflow.log_params({"whisper": f"openai/{modelo}", "sentimiento": cfg["sentiment_model"],
                               "idioma": cfg["language"], "n_clips": cfg["n_clips"]})
            mlflow.log_metrics({k: v for k, v in metricas.items() if v is not None})
    with mlflow.start_run(run_name="modelo_final_audio"):
        mlflow.log_params({k: cfg[k] for k in ("whisper_model", "sentiment_model", "language", "sr", "seed")})
        mlflow.log_metrics({"macro_f1": cfg["macro_f1"], "accuracy": cfg["accuracy"], "wer_aprox": cfg["wer"],
                            "rtf": cfg["rtf"], "f1_ic95_inf": cfg["f1_ci95"][0], "f1_ic95_sup": cfg["f1_ci95"][1],
                            "f1_solo_resenas": cfg["f1_solo_resenas"]})
        for archivo in ("config.json", "reporte_audio.md", "errores_transcripcion.csv", "audio_inference.py"):
            if (carpeta / archivo).exists():
                mlflow.log_artifact(str(carpeta / archivo), artifact_path="modulo_audio")
    print(f"✓ {nombre}: comparación de Whisper + modelo final")


def registrar_despliegue():
    nombre = "B7_despliegue"
    _experimento(nombre)
    man = manifiesto.generar()
    exp = mlflow.get_experiment_by_name(nombre)
    previas = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.huella_modelos = '{man['huella_modelos']}'")
    if not previas.empty:
        print(f"· {nombre}: la versión {man['huella_modelos']} ya estaba registrada")
        return
    f1 = {"texto": ModuloTexto().info()["metricas"]["test_f1_macro"],
          "imagen": ModuloImagen().info()["metricas"]["test_f1_macro"],
          "audio": ModuloAudio().info()["metricas"]["macro_f1"]}
    pesos = pesos_por_metricas(f1)
    with mlflow.start_run(run_name=f"api_v{config.VERSION_API}_{man['huella_modelos']}"):
        mlflow.set_tags({"version_api": config.VERSION_API, "huella_modelos": man["huella_modelos"]})
        mlflow.log_params({"fusion": "promedio ponderado de probabilidades",
                           **{f"peso_{m}": p for m, p in pesos.items()},
                           "texto_bert_presente": any(k.startswith("texto/") and k.endswith(".safetensors")
                                                      for k in man["archivos"])})
        mlflow.log_metrics({f"f1_{m}": v for m, v in f1.items()})
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "manifiesto.json"
            ruta.write_text(json.dumps(man, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(ruta))
    print(f"✓ {nombre}: versión {config.VERSION_API} (huella {man['huella_modelos']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forzar", action="store_true", help="registrar texto y audio aunque ya existan")
    args = parser.parse_args()
    mlflow.set_tracking_uri(f"sqlite:///{(RAIZ / 'mlops' / 'mlflow.db').as_posix()}")
    registrar_texto(args.forzar)
    registrar_audio(args.forzar)
    registrar_despliegue()
    print("Listo. Ver con: mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db")
