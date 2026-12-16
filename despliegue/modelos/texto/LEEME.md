# Archivos del módulo de texto (copiar desde Google Drive)

El zip no traía el modelo de texto: los notebooks lo guardan en Drive. Copia aquí
**una** de estas dos opciones (la API reconoce ambas):

**Opción A — notebook `Modulo_Texto_NLP_B7.ipynb`** (recomendada: es la que exporta todo para la API)
Carpeta en Drive: `MyDrive/Proyecto_Final_B7/modelos/texto/`

```
modelos/texto/
├── modelo_bert/            ← DistilBERT afinado (config.json, model.safetensors, tokenizer...)
├── tfidf_lr.joblib         ← respaldo liviano TF-IDF + Regresión Logística
├── clases.json             ← clases, largo máximo y umbral de confianza
├── metadata.json           ← métricas y versiones (la API muestra estas métricas)
└── registro_experimentos_texto.csv   ← (opcional) para registrar en MLflow
```

**Opción B — notebook `02_Texto_NLP_Entregable_Final_B7.ipynb`**
Carpeta en Drive: `MyDrive/Proyecto_Final_B7/modelo_texto/`

```
modelos/texto/
├── distilbert_sentimiento/
├── baseline_tfidf_char.joblib
└── registro_experimentos_texto.csv
```

⚠️ En ese notebook la celda de guardado dice `MODELO_FINAL = modelo_v7`, pero en su tabla ganó
**v8** (lr 2e-5, 4 épocas). Si usan esta opción, cambien a `modelo_v8` y vuelvan a guardar.
Además, esa opción no guarda `metadata.json`, así que /modelos mostrará las métricas por defecto
(las de la opción A) hasta que creen uno.

Con solo el `.joblib` la API funciona en modo TF-IDF (más liviano, menos preciso).

**Ojo con las versiones:** instala en el servidor la misma versión de `transformers` y
`scikit-learn` que usó Colab (están en `metadata.json` → `librerias`), o el modelo puede no cargar.
