# Reporte – Módulo de audio (Línea B7)

**Datos:** 49 clips propios de TikTok (reseñas), 3-60 s, idioma: en. Uso exclusivamente de evaluación (no se entrena ningún modelo).
**Pipeline:** audio (16 kHz mono) -> Whisper -> texto -> cardiffnlp/twitter-roberta-base-sentiment-latest -> negative / neutral / positive.
**Referencia de azar (macro-F1):** 0.333.

## Comparación de modelos Whisper
| modelo          |     wer |   n_ref |    rtf |     acc |    f1 |   f1_lo |   f1_hi |   seconds |
|:----------------|--------:|--------:|-------:|--------:|------:|--------:|--------:|----------:|
| whisper-tiny    |   0.097 |       0 |   0.04 |   0.898 | 0.897 |   0.799 |   0.976 |        46 |
| whisper-base    |   0.078 |       0 |   0.05 |   0.837 | 0.837 |   0.722 |   0.936 |        56 |
| whisper-small   |   0.046 |       0 |   0.1  |   0.878 | 0.875 |   0.768 |   0.959 |       113 |
| azar (esperado) | nan     |     nan | nan    | nan     | 0.333 | nan     | nan     |       nan |

## Modelo seleccionado
**openai/whisper-small** (menor WER aproximado (vs large-v3); empate: el más rápido).

## Transcripción (WER)
WER aproximado (vs large-v3): 0.046 (aproximada (large-v3)). El WER aproximado usa openai/whisper-large-v3 como referencia: sirve para comparar modelos, no es el error real.

## Sensibilidad (clips que no son reseñas)
Todos los clips (49): macro-F1 0.875 (IC 0.768-0.959) | solo reseñas (47): macro-F1 0.912 (IC 0.814-0.979)

## Resultado
Accuracy 0.878 | Macro-F1 0.875 (IC 95% 0.768-0.959)

```
              precision    recall  f1-score   support

    negative      1.000     0.882     0.938        17
     neutral      0.800     0.800     0.800        15
    positive      0.842     0.941     0.889        17

    accuracy                          0.878        49
   macro avg      0.881     0.875     0.875        49
weighted avg      0.884     0.878     0.879        49

```

## Análisis (completar con el equipo)
- Calidad de transcripción (WER) frente al tamaño del modelo y su costo en velocidad:
- Propagación del error de transcripción al sentimiento:
- Errores de sentimiento: sarcasmo, reseñas neutrales, cambio de dominio (modelo entrenado con tweets):
- Limitaciones (pocos clips, intervalos amplios, pocos creadores, etiquetado propio):
- Mejoras propuestas (más clips, etiquetado por dos personas, modelo de sentimiento afinado):
