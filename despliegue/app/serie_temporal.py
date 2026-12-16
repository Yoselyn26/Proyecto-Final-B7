"""Serie temporal del sentimiento por tema (componente "Serie Temporal" de la línea B7).

Cada análisis que pasa por la API se guarda en SQLite con su tema, fecha, modalidad y
probabilidades. Con eso se arma la evolución del sentimiento público de un tema:
  - agrupación por minuto / hora / día / semana (elegida sola según el rango de fechas)
  - índice de sentimiento por intervalo = promedio de P(positive) - P(negative), en [-1, 1]
  - media móvil de 3 intervalos
  - tendencia por regresión lineal (mínimos cuadrados) sobre el índice
Es un análisis estadístico de lo registrado, no un modelo LSTM de pronóstico.
"""
import os
import sqlite3
import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .config import CLASES, RUTA_HISTORIAL

ZONA = ZoneInfo(os.getenv("B7_ZONA_HORARIA", "America/Lima"))
_lock = threading.Lock()
_ruta = RUTA_HISTORIAL

_ESQUEMA = """
CREATE TABLE IF NOT EXISTS predicciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tema TEXT NOT NULL,
    ts REAL NOT NULL,
    fecha TEXT NOT NULL,
    modalidad TEXT NOT NULL,
    fuente TEXT NOT NULL,
    sentimiento TEXT NOT NULL,
    p_negative REAL, p_neutral REAL, p_positive REAL,
    indice REAL,
    resumen TEXT
);
CREATE INDEX IF NOT EXISTS ix_tema_ts ON predicciones(tema, ts);
"""


def iniciar(ruta=None):
    global _ruta
    _ruta = ruta or RUTA_HISTORIAL
    os.makedirs(os.path.dirname(_ruta), exist_ok=True)
    with _conectar() as c:
        c.executescript(_ESQUEMA)


def _conectar():
    c = sqlite3.connect(_ruta, timeout=10)
    c.row_factory = sqlite3.Row
    return c


def normalizar_tema(tema):
    t = " ".join(str(tema or "").strip().lower().split())
    return t or "general"


def leer_fecha(valor):
    """Acepta ISO 8601 ('2026-12-01', '2026-12-01 14:30', '2026-12-01T14:30:00-05:00')."""
    if valor is None or str(valor).strip() == "":
        return datetime.now(ZONA)
    texto = str(valor).strip().replace("Z", "+00:00")
    try:
        f = datetime.fromisoformat(texto)
    except ValueError:
        for formato in ("%d/%m/%Y %H:%M", "%d/%m/%Y"):
            try:
                f = datetime.strptime(texto, formato)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"Fecha no reconocida: {valor!r}. Usa AAAA-MM-DD o AAAA-MM-DD HH:MM.")
    return f.replace(tzinfo=ZONA) if f.tzinfo is None else f.astimezone(ZONA)


def registrar(tema, resultado, fuente="api", fecha=None, resumen=None):
    f = leer_fecha(fecha)
    p = resultado["probabilidades"]
    fila = (normalizar_tema(tema), f.timestamp(), f.isoformat(timespec="seconds"), resultado["modalidad"],
            fuente, resultado["sentimiento"], p["negative"], p["neutral"], p["positive"],
            resultado["indice"], (resumen or "")[:300])
    with _lock, _conectar() as c:
        cur = c.execute("INSERT INTO predicciones (tema, ts, fecha, modalidad, fuente, sentimiento, "
                        "p_negative, p_neutral, p_positive, indice, resumen) VALUES (?,?,?,?,?,?,?,?,?,?,?)", fila)
        return cur.lastrowid


def historial(tema=None, limite=50):
    sql, args = "SELECT * FROM predicciones", []
    if tema:
        sql, args = sql + " WHERE tema = ?", [normalizar_tema(tema)]
    sql += " ORDER BY ts DESC, id DESC LIMIT ?"
    with _conectar() as c:
        return [dict(r) for r in c.execute(sql, args + [int(limite)])]


def temas():
    with _conectar() as c:
        filas = c.execute("SELECT tema, COUNT(*) n, MAX(fecha) ultima FROM predicciones "
                          "GROUP BY tema ORDER BY MAX(ts) DESC").fetchall()
    return [dict(f) for f in filas]


def borrar(tema):
    with _lock, _conectar() as c:
        return c.execute("DELETE FROM predicciones WHERE tema = ?", [normalizar_tema(tema)]).rowcount


# ---------------- agregación ----------------
_INTERVALOS = ("minuto", "hora", "dia", "semana")


def _inicio_intervalo(f, intervalo):
    if intervalo == "minuto":
        return f.replace(second=0, microsecond=0)
    if intervalo == "hora":
        return f.replace(minute=0, second=0, microsecond=0)
    d = f.replace(hour=0, minute=0, second=0, microsecond=0)
    return d - timedelta(days=d.weekday()) if intervalo == "semana" else d


def _elegir_intervalo(segundos):
    if segundos <= 2 * 3600:
        return "minuto"
    if segundos <= 3 * 86400:
        return "hora"
    if segundos <= 120 * 86400:
        return "dia"
    return "semana"


def _pendiente(ys):
    n = len(ys)
    mx, my = (n - 1) / 2, sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0


def tendencia(tema, intervalo="auto", modalidad=None, desde=None, hasta=None):
    sql, args = "SELECT ts, modalidad, sentimiento, indice FROM predicciones WHERE tema = ?", [normalizar_tema(tema)]
    if modalidad:
        sql, args = sql + " AND modalidad = ?", args + [modalidad]
    if desde:
        sql, args = sql + " AND ts >= ?", args + [leer_fecha(desde).timestamp()]
    if hasta:
        sql, args = sql + " AND ts <= ?", args + [leer_fecha(hasta).timestamp()]
    with _conectar() as c:
        filas = c.execute(sql + " ORDER BY ts", args).fetchall()

    vacio = {"tema": normalizar_tema(tema), "total": 0, "intervalo": None, "puntos": [],
             "resumen": None, "tendencia": {"direccion": "sin_datos"}}
    if not filas:
        return vacio
    if intervalo == "auto":
        intervalo = _elegir_intervalo(filas[-1]["ts"] - filas[0]["ts"])
    if intervalo not in _INTERVALOS:
        raise ValueError(f"intervalo debe ser 'auto' o uno de {_INTERVALOS}")

    grupos = {}
    for r in filas:
        clave = _inicio_intervalo(datetime.fromtimestamp(r["ts"], ZONA), intervalo)
        grupos.setdefault(clave, []).append(r)

    puntos = []
    for clave in sorted(grupos):
        g = grupos[clave]
        conteo = {c: sum(1 for r in g if r["sentimiento"] == c) for c in CLASES}
        puntos.append({"inicio": clave.isoformat(timespec="minutes"), "n": len(g),
                       "indice": round(sum(r["indice"] for r in g) / len(g), 4), "conteo": conteo})
    for i, p in enumerate(puntos):
        ventana = puntos[max(0, i - 2): i + 1]
        p["media_movil"] = round(sum(v["indice"] for v in ventana) / len(ventana), 4)

    total = len(filas)
    conteo_total = {c: sum(1 for r in filas if r["sentimiento"] == c) for c in CLASES}
    resumen = {"indice_medio": round(sum(r["indice"] for r in filas) / total, 4),
               "conteo": conteo_total,
               "porcentaje": {c: round(100 * v / total, 1) for c, v in conteo_total.items()},
               "por_modalidad": {}}
    for r in filas:
        resumen["por_modalidad"][r["modalidad"]] = resumen["por_modalidad"].get(r["modalidad"], 0) + 1

    if len(puntos) < 3:
        tend = {"direccion": "insuficiente", "detalle": "Se necesitan al menos 3 intervalos con datos."}
    else:
        m = _pendiente([p["indice"] for p in puntos])
        cambio = m * (len(puntos) - 1)
        direccion = "al_alza" if cambio > 0.1 else "a_la_baja" if cambio < -0.1 else "estable"
        tend = {"direccion": direccion, "pendiente_por_intervalo": round(m, 4),
                "cambio_estimado": round(cambio, 4),
                "detalle": "Regresión lineal del índice; |cambio| <= 0.1 se considera estable."}
    return {"tema": normalizar_tema(tema), "total": total, "intervalo": intervalo,
            "puntos": puntos, "resumen": resumen, "tendencia": tend}

