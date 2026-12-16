"""Fusión tardía (late fusion) de los módulos de texto, imagen y audio.

Cada módulo entrega probabilidades para negative / neutral / positive. La publicación
completa se clasifica con un promedio PONDERADO de esas probabilidades.

Peso de cada módulo = su F1-macro en test menos el F1 del azar (1/3), es decir,
cuánto aprende por encima de adivinar. No se entrena ningún modelo de fusión porque
no existe un dataset con texto + imagen + audio de la misma publicación; los pesos
salen solo de las métricas medidas en los notebooks.
"""
from .config import AZAR_F1, CLASES
from .etiquetas import armar_resultado


def pesos_por_metricas(f1_por_modulo):
    return {m: round(max(f1 - AZAR_F1, 0.01), 4) for m, f1 in f1_por_modulo.items() if f1 is not None}


def fusionar(resultados, pesos):
    """resultados: dict modalidad -> resultado de un módulo (formato de armar_resultado)."""
    usados = {m: r for m, r in resultados.items() if r is not None}
    if not usados:
        raise ValueError("Envía al menos una modalidad: texto, imagen o audio.")
    total = sum(pesos[m] for m in usados)
    probs = {c: sum(pesos[m] * r["probabilidades"][c] for m, r in usados.items()) / total for c in CLASES}
    etiquetas = {m: r["sentimiento"] for m, r in usados.items()}
    distintas = set(etiquetas.values())
    return armar_resultado(
        "multimodal", probs,
        pesos_usados={m: round(pesos[m] / total, 4) for m in usados},
        por_modalidad=etiquetas,
        concordancia=("una_modalidad" if len(usados) == 1 else "total" if len(distintas) == 1
                      else "parcial" if len(distintas) < len(usados) else "ninguna"),
    )
