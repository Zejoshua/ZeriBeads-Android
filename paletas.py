"""Carga de paletas: Artkal (Artkal.gpl) y Colores Propios integrados."""
from collections import Counter

import numpy as np

from colores_propios import cargar_colores_propios
from recursos import ruta_recurso


def cargar_entradas_paleta(ruta):
    """Lee el .gpl conservando TODAS las líneas (aunque un código se repita)."""
    entradas = []
    repeticiones = Counter()

    with open(ruta, "r", encoding="utf-8-sig") as archivo:
        for linea in archivo:
            linea = linea.strip()

            if not linea or linea.startswith(("#", "GIMP", "Name:", "Columns:")):
                continue

            partes = linea.split()
            if len(partes) < 4:
                continue

            try:
                r, g, b = int(partes[0]), int(partes[1]), int(partes[2])
            except ValueError:
                continue

            nombre = " ".join(partes[3:])
            repeticiones[nombre] += 1
            clave = nombre if repeticiones[nombre] == 1 \
                else f"{nombre} ({repeticiones[nombre]})"

            entradas.append({
                "clave": clave, "nombre": nombre, "rgb": (r, g, b),
                "hex": f"#{r:02x}{g:02x}{b:02x}"
            })

    return entradas


def paleta_desde_entradas(entradas):
    """{código: array RGB} que usa la detección de colores."""
    return {
        e["clave"]: np.array(e["rgb"], dtype=np.uint8) for e in entradas
    }


def paletas_deteccion():
    """Devuelve {"artkal": paleta, "propios": paleta}."""
    artkal = paleta_desde_entradas(
        cargar_entradas_paleta(ruta_recurso("Artkal.gpl"))
    )
    propios = paleta_desde_entradas(cargar_colores_propios())
    return {"artkal": artkal, "propios": propios}
