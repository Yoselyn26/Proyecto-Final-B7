"""Clase base: carga perezosa, segura entre hilos y con estado consultable."""
import json
import threading
import time
from pathlib import Path


class ModuloNoDisponible(RuntimeError):
    """El modelo no se pudo cargar (faltan archivos o dependencias)."""


class Modulo:
    nombre = "base"

    def __init__(self):
        self._listo = False
        self._error = None
        self._cargando = False
        self._lock_carga = threading.Lock()
        self._lock_uso = threading.Lock()  # una predicción a la vez por modelo (CPU gratuita)
        self.segundos_carga = None

    # ---- a implementar por cada módulo ----
    def _cargar(self):
        raise NotImplementedError

    def info(self):
        return {}

    # ---- comunes ----
    def cargar(self):
        if self._listo:
            return
        with self._lock_carga:
            if self._listo:
                return
            self._cargando, t0 = True, time.time()
            try:
                self._cargar()
                self._listo, self._error = True, None
                self.segundos_carga = round(time.time() - t0, 1)
            except Exception as e:  # se informa en /salud
                self._error = f"{type(e).__name__}: {e}"
                raise ModuloNoDisponible(f"Módulo de {self.nombre} no disponible: {self._error}") from e
            finally:
                self._cargando = False

    def estado(self):
        if self._listo:
            e = "listo"
        elif self._cargando:
            e = "cargando"
        elif self._error:
            e = "error"
        else:
            e = "pendiente"
        return {"estado": e, "error": self._error, "segundos_carga": self.segundos_carga}


def leer_json(ruta, defecto=None):
    ruta = Path(ruta)
    if not ruta.exists():
        return defecto
    return json.loads(ruta.read_text(encoding="utf-8"))
