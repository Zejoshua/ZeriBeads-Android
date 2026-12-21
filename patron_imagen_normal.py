import cv2_shim as cv2
import numpy as np
from collections import Counter

from utilidades_color import color_mas_cercano
from dibujador_patron import dibujar_patron


def generar_patron_imagen_normal(
    img_bgr,
    paleta,
    tamaño_x=50,
    tamaño_y=50,
    celda=24,
    progreso_callback=None
):
    if progreso_callback:
        progreso_callback(5, "Convirtiendo imagen...")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if progreso_callback:
        progreso_callback(12, "Redimensionando imagen...")

    img_small = cv2.resize(
        img_rgb,
        (tamaño_x, tamaño_y),
        interpolation=cv2.INTER_AREA
    )

    if progreso_callback:
        progreso_callback(20, "Analizando colores...")

    return convertir_imagen_a_patron(
        img_small,
        paleta,
        celda,
        progreso_callback=progreso_callback,
        progreso_inicio=20,
        progreso_fin=100
    )


def convertir_imagen_a_patron(
    img_rgb,
    paleta,
    celda,
    progreso_callback=None,
    progreso_inicio=0,
    progreso_fin=100
):
    alto_patron, ancho_patron = img_rgb.shape[:2]

    matriz_ids = np.zeros((alto_patron, ancho_patron), dtype=int)
    matriz_colores = np.zeros((alto_patron, ancho_patron, 3), dtype=np.uint8)

    contador = Counter()
    colores_usados = {}
    id_actual = 1

    progreso_colores_inicio = progreso_inicio
    progreso_colores_fin = progreso_inicio + (progreso_fin - progreso_inicio) * 0.75

    for y in range(alto_patron):
        for x in range(ancho_patron):
            color = img_rgb[y, x].astype(np.float32)

            mejor = color_mas_cercano(
                color,
                paleta,
                usar_correccion=False
            )

            if mejor not in colores_usados:
                colores_usados[mejor] = id_actual
                id_actual += 1

            id_color = colores_usados[mejor]

            matriz_ids[y, x] = id_color
            matriz_colores[y, x] = paleta[mejor].astype(np.uint8)

            contador[mejor] += 1

        if progreso_callback:
            porcentaje = progreso_colores_inicio + (
                (y + 1) / alto_patron
            ) * (progreso_colores_fin - progreso_colores_inicio)

            progreso_callback(
                porcentaje,
                f"Detectando colores... fila {y + 1}/{alto_patron}"
            )

    if progreso_callback:
        progreso_callback(
            progreso_inicio + (progreso_fin - progreso_inicio) * 0.82,
            "Ordenando colores..."
        )

    if progreso_callback:
        progreso_callback(
            progreso_inicio + (progreso_fin - progreso_inicio) * 0.90,
            "Dibujando patrón..."
        )

    resultado = dibujar_patron(
        matriz_ids,
        matriz_colores,
        colores_usados,
        contador,
        paleta,
        celda
    )
    
    if progreso_callback:
        progreso_callback(progreso_fin, "Patrón generado correctamente")

    return resultado, matriz_ids, matriz_colores, colores_usados, contador, img_rgb