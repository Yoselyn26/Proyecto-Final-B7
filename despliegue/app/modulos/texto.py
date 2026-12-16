"""Módulo de TEXTO: DistilBERT multilingüe afinado (Modulo_Texto_NLP_B7.ipynb).

Busca el modelo exportado desde Drive en modelos/texto/ con cualquiera de los dos
nombres que usan los notebooks del equipo:
  - modelo_bert/              (Modulo_Texto_NLP_B7.ipynb)
  - distilbert_sentimiento/   (02_Texto_NLP_Entregable_Final_B7.ipynb)
Si no está, usa el respaldo liviano TF-IDF + Regresión Logística (tfidf_lr.joblib o
baseline_tfidf_char.joblib), igual que la función predecir() del notebook.
"""
import re

from .. import config
from ..etiquetas import armar_resultado, normalizar
from .base import Modulo, ModuloNoDisponible, leer_json

CARPETAS_BERT = ("modelo_bert", "distilbert_sentimiento")
ARCHIVOS_TFIDF = ("tfidf_lr.joblib", "baseline_tfidf_char.joblib")

# Métricas del notebook Modulo_Texto_NLP_B7 (test, 725 textos). Si existe
# modelos/texto/metadata.json, se usan las de ese archivo.
METRICAS_POR_DEFECTO = {"val_f1_macro": 0.6835, "test_f1_macro": 0.6553,
                        "test_f1_ponderado": 0.7007, "test_accuracy": 0.7048}


# --- Misma limpieza que en el notebook (Parte 2) ---
def limpieza_ligera(texto):
    t = re.sub(r"https?://\S+|www\.\S+", " ", str(texto))
    t = re.sub(r"@\w+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def limpieza_fuerte(texto):
    t = limpieza_ligera(texto).lower().replace("#", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\d+", " ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


class ModuloTexto(Modulo):
    nombre = "texto"

    def __init__(self, carpeta=None):
        super().__init__()
        self.carpeta = carpeta or config.DIR_TEXTO
        self.bert = None      # (tokenizer, modelo, etiquetas)
        self.tfidf = None     # dict del joblib
        self.ruta_bert = None
        self.ruta_tfidf = None
        info = leer_json(self.carpeta / "clases.json", {}) or {}
        self.max_len = int(info.get("max_len", 128))
        self.umbral = float(info.get("umbral_confianza", 0.5))

    def _cargar(self):
        for nombre in CARPETAS_BERT:
            if (self.carpeta / nombre / "config.json").exists():
                self.ruta_bert = self.carpeta / nombre
                break
        for nombre in ARCHIVOS_TFIDF:
            if (self.carpeta / nombre).exists():
                self.ruta_tfidf = self.carpeta / nombre
                break
        if not self.ruta_bert and not self.ruta_tfidf:
            raise FileNotFoundError(
                f"No hay modelo de texto en {self.carpeta}. Copia desde Drive la carpeta "
                "modelo_bert/ (o distilbert_sentimiento/) y tfidf_lr.joblib. Ver modelos/texto/LEEME.md")

        if self.ruta_bert:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.ruta_bert)
            modelo = AutoModelForSequenceClassification.from_pretrained(self.ruta_bert)
            modelo.to(config.dispositivo()).eval()
            id2label = modelo.config.id2label
            try:
                etiquetas = [normalizar(id2label[i]) for i in range(len(id2label))]
            except ValueError:  # LABEL_0... -> orden del LabelEncoder: negativo, neutro, positivo
                etiquetas = list(config.CLASES)
            self.bert = (tok, modelo, etiquetas)

        if self.ruta_tfidf:
            import joblib
            self.tfidf = joblib.load(self.ruta_tfidf)

    # ---- inferencia ----
    def _probs_bert(self, texto):
        import torch
        tok, modelo, etiquetas = self.bert
        entrada = tok(limpieza_ligera(texto), return_tensors="pt", truncation=True,
                      max_length=self.max_len).to(modelo.device)
        with torch.no_grad():
            logits = modelo(**entrada).logits
        p = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        return dict(zip(etiquetas, p.tolist()))

    def _probs_tfidf(self, texto):
        m = self.tfidf
        X = m["vectorizador"].transform([limpieza_fuerte(texto)])
        p = m["clasificador"].predict_proba(X)[0]
        clases = [m["clases"][int(i)] for i in m["clasificador"].classes_]
        return {normalizar(c): float(v) for c, v in zip(clases, p)}

    def predecir(self, texto, motor="auto"):
        """motor: 'auto' (DistilBERT y, si falta, TF-IDF), 'distilbert' o 'tfidf'."""
        self.cargar()
        texto = str(texto or "").strip()
        if not texto:
            raise ValueError("El texto está vacío.")
        texto = texto[: config.MAX_CARACTERES]
        if motor not in ("auto", "distilbert", "tfidf"):
            raise ValueError("motor debe ser 'auto', 'distilbert' o 'tfidf'.")
        if motor == "distilbert" and not self.bert:
            raise ModuloNoDisponible("DistilBERT no está en modelos/texto/.")
        if motor == "tfidf" and not self.tfidf:
            raise ModuloNoDisponible("El respaldo TF-IDF no está en modelos/texto/.")

        with self._lock_uso:
            if self.bert and motor in ("auto", "distilbert"):
                probs, usado = self._probs_bert(texto), "distilbert"
            else:
                probs, usado = self._probs_tfidf(texto), "tfidf"
        r = armar_resultado("texto", probs, motor=usado)
        r["confiable"] = bool(r["confianza"] >= self.umbral)
        return r

    def predecir_varios(self, textos, motor="auto"):
        return [self.predecir(t, motor) for t in textos]

    def info(self):
        meta = leer_json(self.carpeta / "metadata.json", {}) or {}
        m = meta.get("metricas_del_mejor") or {}
        metricas = {
            "val_f1_macro": m.get("Val F1 macro", METRICAS_POR_DEFECTO["val_f1_macro"]),
            "test_f1_macro": m.get("Test F1 macro", METRICAS_POR_DEFECTO["test_f1_macro"]),
            "test_f1_ponderado": m.get("Test F1 ponderado", METRICAS_POR_DEFECTO["test_f1_ponderado"]),
            "test_accuracy": m.get("Test accuracy", METRICAS_POR_DEFECTO["test_accuracy"]),
        }
        return {
            "modelo": "distilbert-base-multilingual-cased (fine-tuning, 3 clases)",
            "respaldo": "TF-IDF + Regresión Logística",
            "dataset": "Multilingual Sentiment Analysis (suraj520, Kaggle) — es/en/fr/de/it",
            "carpeta_modelo": str(self.ruta_bert) if self.ruta_bert else None,
            "archivo_respaldo": str(self.ruta_tfidf) if self.ruta_tfidf else None,
            "metricas": metricas,
            "fuente_metricas": "metadata.json" if m else "notebook Modulo_Texto_NLP_B7 (valores por defecto)",
        }

