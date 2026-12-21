"""
Reemplazo mínimo de OpenCV (cv2) usando solo numpy y Pillow.

Solo incluye las funciones que usa ZeriBeads Maker. Así la app no depende de
compilar OpenCV para Android. Los resultados replican los de cv2.
"""
import numpy as np
from PIL import Image

COLOR_BGR2RGB = 4
COLOR_RGB2BGR = 4
COLOR_RGB2GRAY = 7
COLOR_RGB2LAB = 45
COLOR_RGB2HSV = 40

INTER_AREA = 3
BORDER_CONSTANT = 0

CC_STAT_LEFT = 0
CC_STAT_TOP = 1
CC_STAT_WIDTH = 2
CC_STAT_HEIGHT = 3
CC_STAT_AREA = 4


# ---------------------------------------------------------------- color
def _srgb_lineal(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _rgb_a_lab(rgb):
    c = _srgb_lineal(rgb.astype(np.float64) / 255.0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456
    y = 0.212671 * r + 0.715160 * g + 0.072169 * b
    z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754

    def f(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fy = f(y)
    l_ = np.where(y > 0.008856, 116.0 * fy - 16.0, 903.3 * y)
    a_ = 500.0 * (f(x) - fy) + 128.0
    b_ = 200.0 * (fy - f(z)) + 128.0
    lab = np.stack([l_ * 255.0 / 100.0, a_, b_], axis=-1)
    return np.clip(np.rint(lab), 0, 255).astype(np.uint8)


def _rgb_a_hsv(rgb):
    c = rgb.astype(np.float64)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = c.max(axis=-1)
    mn = c.min(axis=-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1) * 255.0, 0.0)
    dd = np.where(d > 0, d, 1)
    h = np.where(
        mx == r, (g - b) / dd,
        np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)
    ) * 60.0
    h = np.where(d > 0, h, 0.0)
    h = np.where(h < 0, h + 360.0, h) / 2.0
    hsv = np.stack([h, s, mx], axis=-1)
    hsv = np.rint(hsv)
    hsv[..., 0] = np.where(hsv[..., 0] >= 180, 0, hsv[..., 0])
    return np.clip(hsv, 0, 255).astype(np.uint8)


def cvtColor(img, codigo):
    if codigo == COLOR_BGR2RGB:
        return np.ascontiguousarray(img[..., ::-1])

    if codigo == COLOR_RGB2GRAY:
        i = img.astype(np.int64)
        gris = (i[..., 0] * 4899 + i[..., 1] * 9617 + i[..., 2] * 1868 + 8192) >> 14
        return gris.astype(np.uint8)

    if codigo == COLOR_RGB2LAB:
        return _rgb_a_lab(img)

    if codigo == COLOR_RGB2HSV:
        return _rgb_a_hsv(img)

    raise NotImplementedError(f"cvtColor código {codigo}")


# ---------------------------------------------------------------- tamaño
def resize(img, tam, interpolation=INTER_AREA):
    ancho, alto = tam
    pil = Image.fromarray(img)
    metodo = Image.BOX if (ancho <= img.shape[1] and alto <= img.shape[0]) \
        else Image.BILINEAR
    return np.asarray(pil.resize((ancho, alto), metodo))


# ---------------------------------------------------------------- filtros
def medianBlur(img, k):
    """Mediana k x k (k impar), bordes replicados."""
    r = k // 2
    if img.ndim == 2:
        img = img[:, :, None]
        quitar = True
    else:
        quitar = False

    alto, ancho, canales = img.shape
    pad = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
    salida = np.empty_like(img)
    bloque = max(1, 400000 // (ancho * k * k))

    for y0 in range(0, alto, bloque):
        y1 = min(alto, y0 + bloque)
        trozo = pad[y0:y1 + 2 * r]
        ventanas = np.lib.stride_tricks.sliding_window_view(
            trozo, (k, k), axis=(0, 1)
        )  # (h, ancho, canales, k, k)
        h = ventanas.shape[0]
        plano = ventanas.reshape(h, ancho, canales, k * k)
        salida[y0:y1] = np.partition(plano, (k * k) // 2, axis=3)[..., (k * k) // 2]

    return salida[:, :, 0] if quitar else salida


def filter2D(src, ddepth, kernel, borderType=BORDER_CONSTANT):
    """Correlación con ceros fuera de la imagen (solo borde constante 0)."""
    kernel = np.asarray(kernel)
    kh, kw = kernel.shape
    ry, rx = kh // 2, kw // 2
    alto, ancho = src.shape[:2]
    pad = np.pad(src.astype(np.float64), ((ry, ry), (rx, rx)), mode="constant")
    acum = np.zeros((alto, ancho), dtype=np.float64)

    for dy in range(kh):
        for dx in range(kw):
            peso = float(kernel[dy, dx])
            if peso != 0.0:
                acum += peso * pad[dy:dy + alto, dx:dx + ancho]

    if src.dtype == np.uint8:
        return np.clip(np.rint(acum), 0, 255).astype(np.uint8)

    return acum.astype(src.dtype)


# ---------------------------------------------------------------- componentes
def _etiquetar(mascara, conectividad=8):
    """Etiquetado por tramos (runs); orden de etiquetas = barrido de arriba abajo."""
    m = (np.asarray(mascara) != 0)
    alto, ancho = m.shape
    padre = []

    def buscar(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    def unir(a, b):
        a, b = buscar(a), buscar(b)
        if a != b:
            if a < b:
                padre[b] = a
            else:
                padre[a] = b

    tramos = []          # (y, x0, x1, id)
    previos = []
    extra = 1 if conectividad == 8 else 0

    for y in range(alto):
        fila = m[y]
        d = np.diff(np.concatenate(([0], fila.view(np.uint8), [0])))
        inicios = np.flatnonzero(d == 1)
        fines = np.flatnonzero(d == -1)      # exclusivo
        actuales = []
        j = 0

        for x0, x1 in zip(inicios.tolist(), fines.tolist()):
            ident = len(padre)
            padre.append(ident)
            actuales.append((x0, x1, ident))
            tramos.append((y, x0, x1, ident))

            while j < len(previos) and previos[j][1] + extra <= x0:
                j += 1
            k = j
            while k < len(previos) and previos[k][0] < x1 + extra:
                unir(ident, previos[k][2])
                k += 1

        previos = actuales

    # OpenCV numera las componentes recorriendo bloques de 2 filas, de
    # izquierda a derecha: se ordena igual para que las etiquetas coincidan.
    claves = {}
    for (y, x0, x1, ident) in tramos:
        raiz = buscar(ident)
        clave = (y // 2, x0)
        previa = claves.get(raiz)
        if previa is None or clave < previa:
            claves[raiz] = clave

    orden = sorted(claves, key=lambda r: claves[r])
    nuevo = {raiz: n + 1 for n, raiz in enumerate(orden)}

    etiquetas = np.zeros((alto, ancho), dtype=np.int32)
    total = len(orden) + 1
    st = np.zeros((total, 5), dtype=np.int32)
    izq = [ancho] * total
    arr = [alto] * total
    der = [-1] * total
    aba = [-1] * total
    area = [0] * total

    for (y, x0, x1, ident) in tramos:
        n = nuevo[buscar(ident)]
        etiquetas[y, x0:x1] = n
        izq[n] = min(izq[n], x0)
        arr[n] = min(arr[n], y)
        der[n] = max(der[n], x1 - 1)
        aba[n] = max(aba[n], y)
        area[n] += x1 - x0

    st[0] = [0, 0, ancho, alto, int((~m).sum())]
    for n in range(1, total):
        st[n] = [izq[n], arr[n], der[n] - izq[n] + 1, aba[n] - arr[n] + 1, area[n]]

    return total, etiquetas, st


def connectedComponents(mascara, connectivity=8):
    n, etiquetas, _ = _etiquetar(mascara, connectivity)
    return n, etiquetas


def connectedComponentsWithStats(mascara, connectivity=8):
    n, etiquetas, stats = _etiquetar(mascara, connectivity)
    centroides = np.zeros((n, 2), dtype=np.float64)
    return n, etiquetas, stats, centroides
