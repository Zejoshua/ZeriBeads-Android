import os

BASE = os.path.dirname(os.path.abspath(__file__))


def ruta_recurso(nombre):
    """Ruta de un archivo incluido en la app (Artkal.gpl, fuente, logo...)."""
    return os.path.join(BASE, nombre)
