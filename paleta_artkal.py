import numpy as np


def cargar_paleta_gpl(ruta):
    """
    Carga una paleta .gpl normal en formato RGB.

    Formato esperado:
    R G B nombre
    """
    paleta = {}

    with open(ruta, "r", encoding="utf-8") as archivo:
        for linea in archivo:
            linea = linea.strip()

            if not linea:
                continue

            if linea.startswith("#"):
                continue

            if linea.startswith("GIMP"):
                continue

            if linea.startswith("Name:"):
                continue

            if linea.startswith("Columns:"):
                continue

            partes = linea.split()

            if len(partes) < 4:
                continue

            try:
                r = int(partes[0])
                g = int(partes[1])
                b = int(partes[2])
            except ValueError:
                continue

            nombre = " ".join(partes[3:])

            paleta[nombre] = np.array([r, g, b], dtype=np.uint8)

    return paleta


def codigo_artkal(nombre):
    """
    Devuelve el código/nombre limpio para mostrarlo en la leyenda.
    """
    return str(nombre)