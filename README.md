# Proyecto Final B7 — Análisis de Sentimiento Multimodal en Redes Sociales

**Curso:** Ingeniería del Conocimiento (IS056B) · **Línea temática:** B7
**Integrantes:**
| Apellidos y Nombres | Código | Rol |
|---|---|---|
| *LÓPEZ GRANADOS KARITO DALI YOSELYN* | *2024200191I* | Responsable de NLP (texto) |
| *ALFARO VICTORIA GINO PAOLI* | *2024200179J* | Responsable del Despliegue |
| *HUAMAN GUIZGUETA FERNANDO* | *2024200187E* | Responsable de imagen |
| *ESPINOZA MEDINA FELIPE REYMUNDO* | *2024200185C* | Responsable de audio |

---

Sistema multimodal que clasifica sentimiento (negativo / neutro / positivo) a partir de **texto, imagen y audio**,
con transfer learning, modelos preentrenados de Hugging Face, registro de experimentos y una API REST propia desplegada.
No se usan APIs externas de IA: todos los modelos se ejecutan dentro del servidor.

## Estructura del repositorio
| Carpeta | Contenido |
|---|---|
| `cuadernos/final/` | Cuadernos de la versión final: imagen, texto, audio y despliegue |
| `experimentos/` | Por módulo (texto, imagen, audio): registro de experimentos, métricas, gráficos y `versiones_anteriores/` con los cuadernos de intentos previos |
| `datos/` | Datasets (o instrucciones para descargarlos) |
| `modelos/` | Archivos livianos de los modelos y enlaces a los pesos pesados |
| `despliegue/` | API REST (FastAPI) + dashboard web, con Dockerfile y pruebas |
| `src/`, `docs/` | Código de apoyo y documentación |

## Módulos y resultados (test)
| Modalidad | Modelo | Dataset | Métrica |
|---|---|---|---|
| Texto | `distilbert-base-multilingual-cased` (fine-tuning) + respaldo TF-IDF | Multilingual Sentiment (Kaggle) | F1-macro 0.655 · acc 0.705 |
| Imagen | CLIP ViT-B/32 + cabeza Dense | MVSA-Single | F1-macro 0.642 · acc 0.666 |
| Audio | Whisper-small + RoBERTa de sentimiento | Clips propios de TikTok | F1-macro 0.875 |

## Cómo reproducir
1. Abrir el cuaderno del módulo en Google Colab (`cuadernos/final/`).
2. Descargar el dataset según `datos/README.md`.
3. Ejecutar todas las celdas. Los resultados se guardan en `experimentos/`.
4. Para la API: ver `despliegue/README.md`.

## Pesos de los modelos
El modelo de texto (DistilBERT, ~540 MB) supera el límite de GitHub y se publica en Hugging Face:
**_(pegar aquí el enlace del repositorio de modelo en Hugging Face)_**.

## Aplicación desplegada
**_(pegar aquí el enlace de la demo: Hugging Face Spaces / Render / otro)_**
