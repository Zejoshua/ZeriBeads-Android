"""Lectura de tableros guardados (.json del editor) para verlos y exportarlos."""
import json
import os
from collections import Counter

import numpy as np

from recursos import ruta_recurso


def carpetas_tableros(carpeta_usuario=None):
    carpetas = [ruta_recurso("Tableros")]
    if carpeta_usuario:
        carpetas.append(carpeta_usuario)
    return carpetas


def leer_tablero(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)

    grid = np.array(datos["celdas"], dtype=int)
    entradas = []

    for e in datos["paleta"]:
        entradas.append({
            "clave": e["clave"], "nombre": e.get("nombre", e["clave"]),
            "rgb": tuple(int(v) for v in e["rgb"]),
        })

    return {
        "nombre": datos.get("nombre", os.path.basename(ruta)),
        "ancho": int(datos.get("ancho", grid.shape[1])),
        "alto": int(datos.get("alto", grid.shape[0])),
        "grid": grid, "entradas": entradas, "ruta": ruta,
    }


def listar_tableros(carpeta_usuario=None):
    """Lista [(nombre, ancho, alto, ruta)] ordenada por nombre."""
    encontrados = []
    vistos = set()

    for carpeta in carpetas_tableros(carpeta_usuario):
        if not os.path.isdir(carpeta):
            continue
        for archivo in sorted(os.listdir(carpeta)):
            if not archivo.lower().endswith(".json"):
                continue
            ruta = os.path.join(carpeta, archivo)
            try:
                t = leer_tablero(ruta)
            except Exception:
                continue
            if t["nombre"] in vistos:
                continue
            vistos.add(t["nombre"])
            encontrados.append((t["nombre"], t["ancho"], t["alto"], ruta))

    return sorted(encontrados, key=lambda x: x[0].lower())


def construir_datos_patron(grid, entradas):
    """Cuadrícula del editor (-1 = vacío) -> estructuras de dibujar_patron()."""
    alto, ancho = grid.shape
    matriz_ids = np.zeros((alto, ancho), dtype=int)
    matriz_colores = np.full((alto, ancho, 3), 255, dtype=np.uint8)
    contador = Counter()
    colores_usados = {}
    paleta = {}

    for y in range(alto):
        for x in range(ancho):
            indice = int(grid[y, x])
            if indice < 0:
                continue
            entrada = entradas[indice]
            clave = entrada["clave"]
            if clave not in colores_usados:
                colores_usados[clave] = len(colores_usados) + 1
                paleta[clave] = np.array(entrada["rgb"], dtype=np.uint8)
            matriz_ids[y, x] = colores_usados[clave]
            matriz_colores[y, x] = entrada["rgb"]
            contador[clave] += 1

    return matriz_ids, matriz_colores, colores_usados, contador, paleta
