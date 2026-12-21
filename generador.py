"""Punto de entrada del generador de patrones (sin interfaz)."""
import numpy as np
from PIL import Image

from patron_imagen_malla import generar_patron_imagen_malla
from patron_imagen_normal import generar_patron_imagen_normal


def abrir_imagen_bgr(ruta):
    """Abre una imagen y la devuelve como arreglo BGR (como cv2.imread)."""
    img = Image.open(ruta)

    try:
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)   # respeta la rotación de la cámara
    except Exception:
        pass

    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        fondo = Image.new("RGBA", img.size, (255, 255, 255, 255))
        fondo.alpha_composite(img)
        img = fondo

    rgb = np.asarray(img.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def limitar_tamano(img_bgr, lado_max=2000):
    """Reduce imágenes enormes (fotos de 12 MP) para no agotar la memoria."""
    alto, ancho = img_bgr.shape[:2]
    mayor = max(alto, ancho)

    if mayor <= lado_max:
        return img_bgr

    escala = lado_max / mayor
    nuevo = (max(1, int(ancho * escala)), max(1, int(alto * escala)))
    rgb = Image.fromarray(img_bgr[:, :, ::-1]).resize(nuevo, Image.LANCZOS)
    return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])


def generar(modo, img_bgr, paleta, ancho=50, alto=50, celda=24, progreso=None):
    """
    modo: "normal", "foto" o "malla".
    Devuelve (patron, matriz_ids, matriz_colores, colores_usados, contador, img_rgb)
    """
    if modo == "malla":
        return generar_patron_imagen_malla(
            img_bgr, paleta, celda=celda, progreso_callback=progreso
        )

    return generar_patron_imagen_normal(
        img_bgr, paleta, tamaño_x=ancho, tamaño_y=alto,
        celda=celda, progreso_callback=progreso
    )
