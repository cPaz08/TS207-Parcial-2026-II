"""Utilidades de los experimentos. Cada ejecución escribe en un espacio aislado."""
import os
from pathlib import Path

BASE_LOCAL = Path(os.environ['TS207_SALIDA']).resolve()
DEMO = os.environ.get('TS207_DEMO') == '1'

def display(*valores):
    print(*valores, flush=True)

def localizar(dom, tabla):
    base = (BASE_LOCAL/'Parcial_P1'/'datos').resolve()
    rutas = {}
    for r in tabla.ruta:
        p = (base/r).resolve()
        if not p.is_relative_to(base/dom) or not p.is_file():
            raise FileNotFoundError(r)
        rutas[r] = p
    return rutas
