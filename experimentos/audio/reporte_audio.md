# Reporte – Módulo de audio (Línea B7)

**Datos:** 43 clips propios de TikTok (reseñas), 3-30 s, idioma: en. Uso exclusivamente de evaluación (no se entrena ningún modelo).
**Pipeline:** audio (16 kHz mono) -> Whisper -> texto -> cardiffnlp/twitter-roberta-base-sentiment-latest -> negative / neutral / positive.
**Referencia de azar (macro-F1):** 0.333.

## Comparación de modelos Whisper
| modelo          |     rtf |   wer |   n_ref |     acc |    f1 |   f1_lo |   f1_hi |   seconds |
|:----------------|--------:|------:|--------:|--------:|------:|--------:|--------:|----------:|
| whisper-tiny    |   0.401 |       |       0 |   0.884 | 0.884 |   0.67  |   0.971 |       389 |
| whisper-base    |   0.649 |       |       0 |   0.837 | 0.838 |   0.617 |   0.942 |       630 |
| whisper-small   |   1.929 |       |       0 |   0.884 | 0.884 |   0.67  |   0.971 |      1871 |
| azar (esperado) | nan     |   nan |     nan | nan     | 0.333 | nan     | nan     |       nan |

## Modelo seleccionado
**openai/whisper-small** (el más grande (aún sin WER)).

## Resultado
Accuracy 0.884 | Macro-F1 0.884 (IC 95% 0.670-0.971)

```
              precision    recall  f1-score   support

    negative      0.929     0.867     0.897        15
     neutral      0.800     0.857     0.828        14
    positive      0.929     0.929     0.929        14

    accuracy                          0.884        43
   macro avg      0.886     0.884     0.884        43
weighted avg      0.887     0.884     0.885        43

```

## Análisis (completar con el equipo)
- Calidad de transcripción (WER) frente al tamaño del modelo y su costo en velocidad:
- Propagación del error de transcripción al sentimiento:
- Errores de sentimiento: sarcasmo, reseñas neutrales, cambio de dominio (modelo entrenado con tweets):
- Limitaciones (pocos clips, intervalos amplios, pocos creadores, etiquetado propio):
- Mejoras propuestas (más clips, etiquetado por dos personas, modelo de sentimiento afinado):
