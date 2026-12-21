import numpy as np
from collections import Counter

from utilidades_color import color_mas_cercano_fiel
from utilidades_malla import preparar_imagen_pixelada_con_malla
from dibujador_patron import dibujar_patron


def generar_patron_imagen_malla(
    img_bgr,
    paleta,
    celda=24,
    progreso_callback=None
):
    """
    Genera un patrón a partir de una imagen que ya tiene malla/cuadrícula.

    Esta versión está corregida para regresar también los datos necesarios
    para la validación de colores:
        patron,
        matriz_ids,
        matriz_colores,
        colores_usados,
        contador,
        img_rgb
    """

    if progreso_callback:
        progreso_callback(5, "Leyendo imagen con malla...")

    if progreso_callback:
        progreso_callback(12, "Detectando cuadrícula...")

    # Esta función prepara la imagen ya convertida a una malla limpia.
    # img_rgb queda con el tamaño real de la cuadrícula detectada.
    # mascara_exterior indica qué celdas son fondo/exterior y no deben evaluarse.
    img_rgb, mascara_exterior = preparar_imagen_pixelada_con_malla(img_bgr)

    if progreso_callback:
        progreso_callback(28, "Preparando celdas de la malla...")

    alto_patron, ancho_patron = img_rgb.shape[:2]

    matriz_ids = np.zeros(
        (alto_patron, ancho_patron),
        dtype=int
    )

    matriz_colores = np.zeros(
        (alto_patron, ancho_patron, 3),
        dtype=np.uint8
    )

    contador = Counter()
    colores_usados = {}
    id_actual = 1

    # Cada color de la imagen se compara por separado con la paleta; no se
    # agrupan ni se fusionan colores parecidos. La caché solo evita repetir
    # el cálculo para un color idéntico (mismo resultado, más rápido).
    cache_colores = {}

    total_filas = max(1, alto_patron)

    for y in range(alto_patron):
        for x in range(ancho_patron):

            # Si la celda pertenece al exterior/fondo, se deja como ID 0.
            # El evaluador de colores ya ignora ID 0.
            if mascara_exterior[y, x] == 1:
                matriz_ids[y, x] = 0
                matriz_colores[y, x] = np.array(
                    [255, 255, 255],
                    dtype=np.uint8
                )
                continue

            color = img_rgb[y, x].astype(np.float32)

            # Imagen con malla = ya está hecha de cuentas: se usa el color de
            # la paleta más cercano al color real, sin interpretación visual.
            clave = (int(color[0]), int(color[1]), int(color[2]))

            if clave not in cache_colores:
                cache_colores[clave] = color_mas_cercano_fiel(color, paleta)

            mejor = cache_colores[clave]

            if mejor not in colores_usados:
                colores_usados[mejor] = id_actual
                id_actual += 1

            id_color = colores_usados[mejor]

            matriz_ids[y, x] = id_color
            matriz_colores[y, x] = paleta[mejor].astype(np.uint8)

            contador[mejor] += 1

        if progreso_callback:
            porcentaje = 28 + ((y + 1) / total_filas) * 52
            progreso_callback(
                porcentaje,
                "Analizando colores de la malla..."
            )

    if progreso_callback:
        progreso_callback(85, "Dibujando patrón final...")

    patron = dibujar_patron(
        matriz_ids,
        matriz_colores,
        colores_usados,
        contador,
        paleta,
        celda
    )

    if progreso_callback:
        progreso_callback(100, "Patrón con malla generado correctamente")

    # IMPORTANTE:
    # Este return es necesario para que interfaz.py pueda generar el reporte.
    return patron, matriz_ids, matriz_colores, colores_usados, contador, img_rgb