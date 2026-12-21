"""
Dibuja el patrón (cuadrícula + números + leyenda + logo) como imagen RGB.

Misma disposición que la versión de escritorio, pero usando solo numpy y
Pillow (sin OpenCV). La imagen resultante es un arreglo numpy RGB uint8.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paleta_artkal import codigo_artkal
from recursos import ruta_recurso

_FUENTES = {}


def _fuente(tam):
    if tam not in _FUENTES:
        try:
            _FUENTES[tam] = ImageFont.truetype(ruta_recurso("DejaVuSans.ttf"), tam)
        except Exception:
            _FUENTES[tam] = ImageFont.load_default()
    return _FUENTES[tam]


def _ancho_texto(texto, fuente):
    try:
        return int(fuente.getlength(texto))
    except Exception:
        return int(fuente.getbbox(texto)[2])


def _alto_texto(texto, fuente):
    try:
        l, t, r, b = fuente.getbbox(texto, anchor="ls")
        return int(-t)
    except Exception:
        return 10


# =====================================================
# LOGO
# =====================================================
def cargar_logo_app():
    """Logo RGBA con el fondo blanco vuelto transparente, o None."""
    for nombre in (
        "ZeriBeads_logo.png", "ZeriBeads_maker_logo.png",
        "ZeriBeads.png", "logo_app.png"
    ):
        ruta = ruta_recurso(nombre)

        if not os.path.exists(ruta):
            continue

        try:
            logo = np.asarray(Image.open(ruta).convert("RGBA")).copy()
        except Exception:
            continue

        rgb = logo[:, :, :3].astype(np.int16)
        brillo = rgb.mean(axis=2)
        croma = rgb.max(axis=2) - rgb.min(axis=2)
        logo[(brillo > 238) & (croma < 18), 3] = 0
        return logo

    return None


def redimensionar_logo_app(logo, ancho_maximo, alto_maximo):
    if logo is None:
        return None

    alto, ancho = logo.shape[:2]
    if alto <= 0 or ancho <= 0:
        return None

    escala = min(ancho_maximo / ancho, alto_maximo / alto, 1.0)
    nuevo_ancho = max(1, int(ancho * escala))
    nuevo_alto = max(1, int(alto * escala))

    if nuevo_ancho == ancho and nuevo_alto == alto:
        return logo

    img = Image.fromarray(logo, "RGBA").resize(
        (nuevo_ancho, nuevo_alto), Image.LANCZOS
    )
    return np.asarray(img).copy()


def pegar_imagen_con_alpha(canvas, imagen_rgba, x, y):
    if imagen_rgba is None:
        return canvas

    alto_logo, ancho_logo = imagen_rgba.shape[:2]
    alto_c, ancho_c = canvas.shape[:2]

    if x >= ancho_c or y >= alto_c:
        return canvas

    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(ancho_c, x + ancho_logo), min(alto_c, y + alto_logo)

    if x2 <= x1 or y2 <= y1:
        return canvas

    recorte = imagen_rgba[y1 - y:y2 - y, x1 - x:x2 - x]
    rgb = recorte[:, :, :3].astype(np.float32)
    alpha = recorte[:, :, 3:4].astype(np.float32) / 255.0
    zona = canvas[y1:y2, x1:x2].astype(np.float32)
    canvas[y1:y2, x1:x2] = (alpha * rgb + (1.0 - alpha) * zona).astype(np.uint8)
    return canvas


# =====================================================
# PATRÓN
# =====================================================
def dibujar_patron(
    matriz_ids,
    matriz_colores,
    colores_usados,
    contador,
    paleta,
    celda=24,
    mostrar_numeros=True
):
    alto_patron, ancho_patron = matriz_ids.shape

    margen_x = 40
    margen_y = 40

    # Todo el texto escala con la celda para que se vea bien también
    # cuando la vista previa usa celdas más chicas.
    f_leyenda = _fuente(15)
    f_numero = _fuente(12)
    f_coord = _fuente(12)

    ancho_columna_leyenda = 190
    for nombre_color, id_color in colores_usados.items():
        texto = (
            f"{id_color}: {codigo_artkal(nombre_color)} "
            f"x {contador[nombre_color]}"
        )
        ancho_columna_leyenda = max(
            ancho_columna_leyenda, _ancho_texto(texto, f_leyenda) + 60
        )

    y_inicio_leyenda = margen_y
    alto_fila_leyenda = 34
    alto_base_canvas = alto_patron * celda + 80
    alto_vertical_malla = alto_patron * celda

    colores_por_columna = max(1, alto_vertical_malla // alto_fila_leyenda)
    cantidad_colores = len(colores_usados)
    columnas_leyenda = max(1, int(np.ceil(cantidad_colores / colores_por_columna)))
    espacio_leyenda = columnas_leyenda * ancho_columna_leyenda + 40

    ancho_canvas = ancho_patron * celda + margen_x + espacio_leyenda

    logo_app = cargar_logo_app()
    logo_redim = None
    x_logo = None
    x_inicio_leyenda = margen_x + ancho_patron * celda + 20

    if cantidad_colores > 0:
        n_primera = min(cantidad_colores, colores_por_columna)
        y_logo = y_inicio_leyenda + n_primera * alto_fila_leyenda + 18
    else:
        y_logo = y_inicio_leyenda

    alto_canvas = alto_base_canvas

    if logo_app is not None:
        logo_redim = redimensionar_logo_app(
            logo_app,
            ancho_maximo=min(ancho_columna_leyenda, 300),
            alto_maximo=115
        )

        if logo_redim is not None:
            alto_logo, ancho_logo = logo_redim.shape[:2]
            x_logo = x_inicio_leyenda + (ancho_columna_leyenda - ancho_logo) // 2
            alto_canvas = max(alto_base_canvas, y_logo + alto_logo + 40)

    canvas = np.full((alto_canvas, ancho_canvas, 3), 255, dtype=np.uint8)

    # ---------------- cuadrícula
    gris = np.array([180, 180, 180], dtype=np.uint8)
    negro = np.array([0, 0, 0], dtype=np.uint8)
    numeros = []

    for y in range(alto_patron):
        for x in range(ancho_patron):
            id_color = int(matriz_ids[y, x])
            x0 = x * celda + margen_x
            y0 = y * celda + margen_y
            x1 = x0 + celda
            y1 = y0 + celda

            if id_color == 0:
                borde = gris
            else:
                rgb = matriz_colores[y, x]
                canvas[y0:y1 + 1, x0:x1 + 1] = rgb
                borde = negro
                if mostrar_numeros:
                    numeros.append((id_color, x0, y0, rgb))

            canvas[y0, x0:x1 + 1] = borde
            canvas[y1, x0:x1 + 1] = borde
            canvas[y0:y1 + 1, x0] = borde
            canvas[y0:y1 + 1, x1] = borde

    # ---------------- texto
    imagen = Image.fromarray(canvas)
    dib = ImageDraw.Draw(imagen)

    for id_color, x0, y0, rgb in numeros:
        texto = str(id_color)
        brillo = float(np.mean(rgb))
        color_texto = (0, 0, 0) if brillo > 95 else (255, 255, 255)
        tw = _ancho_texto(texto, f_numero)
        th = _alto_texto(texto, f_numero)
        dib.text(
            (x0 + (celda - tw) // 2, y0 + (celda + th) // 2),
            texto, font=f_numero, fill=color_texto, anchor="ls"
        )

    dib.text((10, 30), "0", font=f_coord, fill=(0, 0, 0), anchor="ls")
    for i in range(ancho_patron):
        dib.text(
            (i * celda + margen_x + 6, 30), str(i + 1),
            font=f_coord, fill=(0, 0, 0), anchor="ls"
        )
    for i in range(alto_patron):
        dib.text(
            (10, i * celda + margen_y + 17), str(i + 1),
            font=f_coord, fill=(0, 0, 0), anchor="ls"
        )

    # ---------------- leyenda
    x_inicio = ancho_patron * celda + margen_x + 20

    for indice, (nombre, id_color) in enumerate(colores_usados.items()):
        columna = indice // colores_por_columna
        fila = indice % colores_por_columna
        x_leg = x_inicio + columna * ancho_columna_leyenda
        y_leg = y_inicio_leyenda + fila * alto_fila_leyenda

        rgb = tuple(int(c) for c in np.asarray(paleta[nombre]).astype(np.uint8))
        dib.rectangle(
            [x_leg, y_leg, x_leg + 24, y_leg + 24],
            fill=rgb, outline=(0, 0, 0)
        )
        dib.text(
            (x_leg + 36, y_leg + 18),
            f"{id_color}: {codigo_artkal(nombre)} x {contador[nombre]}",
            font=f_leyenda, fill=(0, 0, 0), anchor="ls"
        )

    canvas = np.asarray(imagen).copy()

    if logo_redim is not None and x_logo is not None:
        pegar_imagen_con_alpha(canvas, logo_redim, int(x_logo), int(y_logo))
        alto_l, ancho_l = logo_redim.shape[:2]
        dibujar_patron.ultima_region_logo = (
            int(x_logo), int(y_logo), int(ancho_l), int(alto_l)
        )
    else:
        dibujar_patron.ultima_region_logo = (
            int(x_inicio_leyenda), int(y_logo), int(ancho_columna_leyenda), 0
        )

    return canvas
