
# Módulo de texto del sistema B7: clasifica el sentimiento de un texto en cualquier idioma.
import json, os, re
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_INFO = json.load(open(os.path.join(_DIR, 'clases.json'), encoding='utf-8'))
CLASES = _INFO['clases']
_CACHE = {}

def _limpieza_ligera(texto):
    t = re.sub(r'https?://\S+|www\.\S+', ' ', str(texto))
    t = re.sub(r'@\w+', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def _limpieza_fuerte(texto):
    t = _limpieza_ligera(texto).lower().replace('#', ' ')
    t = re.sub(r'[^\w\s]', ' ', t)
    t = re.sub(r'\d+', ' ', t).replace('_', ' ')
    return re.sub(r'\s+', ' ', t).strip()

def _probs_tfidf(texto):
    if 'tfidf' not in _CACHE:
        import joblib
        _CACHE['tfidf'] = joblib.load(os.path.join(_DIR, 'tfidf_lr.joblib'))
    m = _CACHE['tfidf']
    X = m['vectorizador'].transform([_limpieza_fuerte(texto)])
    return m['clasificador'].predict_proba(X)[0]

def _probs_distilbert(texto):
    import torch
    if 'bert' not in _CACHE:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        ruta = os.path.join(_DIR, 'modelo_bert')
        modelo = AutoModelForSequenceClassification.from_pretrained(ruta)
        modelo.eval()
        _CACHE['bert'] = (AutoTokenizer.from_pretrained(ruta), modelo)
    tok, modelo = _CACHE['bert']
    entrada = tok(_limpieza_ligera(texto), return_tensors='pt', truncation=True, max_length=_INFO['max_len'])
    with torch.no_grad():
        logits = modelo(**entrada).logits
    return torch.softmax(logits, dim=-1)[0].numpy()

def predecir(texto, modelo='auto'):
    # modelo: 'auto' (DistilBERT si está disponible, si no TF-IDF), 'distilbert' o 'tfidf'
    usado = modelo
    if modelo in ('auto', 'distilbert') and os.path.isdir(os.path.join(_DIR, 'modelo_bert')):
        try:
            probs, usado = _probs_distilbert(texto), 'distilbert'
        except Exception:
            if modelo == 'distilbert':
                raise
            probs, usado = _probs_tfidf(texto), 'tfidf'
    else:
        probs, usado = _probs_tfidf(texto), 'tfidf'
    k = int(np.argmax(probs))
    return {'modulo': 'texto', 'texto': texto, 'sentimiento': CLASES[k],
            'probabilidad': round(float(probs[k]), 4),
            'probabilidades': {c: round(float(p), 4) for c, p in zip(CLASES, probs)},
            'confiable': bool(probs[k] >= _INFO['umbral_confianza']),
            'sentimiento_imagen': _INFO['equivalencia_imagen'].get(CLASES[k]),
            'modelo': usado}
