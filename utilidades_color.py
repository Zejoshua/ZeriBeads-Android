"""
Elección del color de la paleta más cercano (versión vectorizada).

Hace exactamente el mismo cálculo que la versión de escritorio, pero compara
el color contra TODA la paleta de una vez con numpy (mucho más rápido en el
celular) y calcula una sola vez los valores LAB / HSV de la paleta.
"""
import numpy as np

import cv2_shim as cv2

PESO_TINTE = 0.5
PESO_TONO = 2.0

_cache = {"clave": None, "datos": None}


def _datos_paleta(paleta):
    """Precalcula (y guarda) los arreglos de la paleta."""
    clave = (id(paleta), len(paleta))

    if _cache["clave"] == clave and _cache["datos"] is not None:
        return _cache["datos"]

    nombres = list(paleta.keys())
    rgb = np.array([paleta[n] for n in nombres], dtype=np.float32)
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(rgb_u8[:, None, :], cv2.COLOR_RGB2LAB)[:, 0, :].astype(np.float32)
    hsv = cv2.cvtColor(rgb_u8[:, None, :], cv2.COLOR_RGB2HSV)[:, 0, :].astype(np.float32)

    tinte = rgb - rgb.mean(axis=1, keepdims=True)
    croma = rgb.max(axis=1) - rgb.min(axis=1)
    tono = _tono_vec(rgb)

    datos = {
        "nombres": nombres, "rgb": rgb, "lab": lab, "hsv": hsv,
        "tinte": tinte, "croma": croma, "tono": tono,
    }
    _cache["clave"] = clave
    _cache["datos"] = datos
    return datos


def _tono_vec(rgb):
    """Tono 0-360 de cada fila RGB; NaN si es gris."""
    c = np.asarray(rgb, dtype=np.float32)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx = c.max(axis=1)
    mn = c.min(axis=1)
    d = mx - mn
    dd = np.where(d < 1e-6, 1.0, d)
    h = np.where(
        mx == r, ((g - b) / dd) % 6.0,
        np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)
    ) * 60.0
    return np.where(d < 1e-6, np.nan, h).astype(np.float32)


def _px_lab(color):
    px = np.clip(color, 0, 255).astype(np.uint8)[None, None, :]
    return cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def _px_hsv(color):
    px = np.clip(color, 0, 255).astype(np.uint8)[None, None, :]
    return cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)


def _es_blanco(c):
    return c.mean() > 235 and (c.max() - c.min()) < 28


def _es_negro(c):
    return c.mean() < 45 and (c.max() - c.min()) < 40


def _es_neutro(c):
    return (c.max() - c.min()) < 28


def color_mas_cercano(color_rgb, paleta, usar_correccion=False):
    """Color de la paleta más cercano (distancia perceptual LAB + apoyo)."""
    d = _datos_paleta(paleta)
    color = np.asarray(color_rgb, dtype=np.float32)

    dist_rgb = np.linalg.norm(color[None, :] - d["rgb"], axis=1)
    lab_1 = _px_lab(color)
    dist_lab = np.linalg.norm(lab_1[None, :] - d["lab"], axis=1)

    if _es_blanco(color) or _es_negro(color) or _es_neutro(color):
        puntaje = dist_lab * 0.75 + dist_rgb * 0.25
    else:
        h1, s1, v1 = _px_hsv(color)
        h2, s2, v2 = d["hsv"][:, 0], d["hsv"][:, 1], d["hsv"][:, 2]

        dif = np.abs(h1 - h2)
        dist_tono = np.minimum(dif, 180.0 - dif)
        dist_sat = np.abs(s1 - s2) / 255.0
        dist_val = np.abs(v1 - v2) / 255.0

        peso_tono = np.where(
            (s1 < 35) | (s2 < 35), 0.08,
            np.where((s1 < 70) | (s2 < 70), 0.18, 0.35)
        )

        pen_hsv = dist_tono * peso_tono + dist_sat * 4.0 + dist_val * 2.0

        entrada_naranja = (7 <= h1 <= 28) and (s1 >= 45) and (v1 >= 35)
        if entrada_naranja:
            paleta_roja = ((h2 <= 5) | (h2 >= 170)) & (s2 >= 70)
            pen_nr = np.where(paleta_roja, 18.0, 0.0)
        else:
            pen_nr = 0.0

        puntaje = dist_lab * 0.82 + dist_rgb * 0.18 + pen_hsv + pen_nr

    return d["nombres"][int(np.argmin(puntaje))]


def color_mas_cercano_fiel(color_rgb, paleta):
    """
    Color de la paleta más cercano al color REAL de la imagen (para imágenes
    con malla): distancia RGB + pequeñas correcciones de tinte y de tono.
    """
    d = _datos_paleta(paleta)
    color = np.asarray(color_rgb, dtype=np.float32)

    tinte_c = color - float(color.mean())
    croma_c = float(color.max() - color.min())
    tono_c = _tono_vec(color[None, :])[0]

    distancia = np.linalg.norm(color[None, :] - d["rgb"], axis=1)
    distancia = distancia + PESO_TINTE * np.linalg.norm(
        tinte_c[None, :] - d["tinte"], axis=1
    )

    if PESO_TONO > 0 and not np.isnan(tono_c):
        dh = np.abs(tono_c - d["tono"])
        dh = np.minimum(dh, 360.0 - dh)
        sat = np.minimum(croma_c, d["croma"]) / 255.0
        extra = PESO_TONO * dh * sat * sat
        distancia = distancia + np.where(np.isnan(d["tono"]), 0.0, extra)

    return d["nombres"][int(np.argmin(distancia))]
