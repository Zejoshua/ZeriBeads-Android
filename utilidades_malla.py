import cv2_shim as cv2
import numpy as np

# =========================================================
# AJUSTES
# =========================================================
MAX_CELDAS_FALLBACK = 120
MIN_PASO_FALLBACK = 6
MIN_LINEAS_REJILLA = 4

# Fracción mínima del borde que debe ser del mismo color para considerarlo fondo.
DOMINANCIA_MINIMA_FONDO = 0.60

# Igual, pero cuando el color dominante del borde es blanco.
DOMINANCIA_MINIMA_FONDO_BLANCO = 0.15

# Si el "fondo" (no blanco) cubriría más de esta fracción de la imagen, en
# realidad es el dibujo: una textura oscura con detalles pequeños (por
# ejemplo, un rostro negro con ojos de color) no tiene fondo.
MAX_FRACCION_FONDO_NO_BLANCO = 0.85


# =========================================================
# UTILIDADES DE COLOR / FONDO
# =========================================================
def color_es_blanco_suave(color):
    color = color.astype(np.float32)

    brillo = np.mean(color)
    diferencia = np.max(color) - np.min(color)

    return brillo > 225 and diferencia < 45


def mascara_blanco_neutro(img):
    """
    Detecta blanco real o gris muy claro, pero evita confundir colores pastel
    como rosa claro, amarillo claro o azul claro con fondo blanco.
    """
    img = img.astype(np.float32)

    brillo = np.mean(img, axis=2)
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    diferencia = max_c - min_c

    return (
        (brillo > 220) &
        (min_c > 205) &
        (diferencia < 28)
    )


def color_es_negro_suave(color):
    color = color.astype(np.float32)

    brillo = np.mean(color)
    diferencia = np.max(color) - np.min(color)

    return brillo < 45 and diferencia < 45


def color_dominante_borde_rgb(img_rgb, cuantizacion=24):
    """
    Obtiene el color dominante del borde de una imagen.

    Es más estable que usar solo las 4 esquinas, porque algunas imágenes
    tienen ruido, antialiasing o esquinas que no representan bien el fondo.
    """
    alto, ancho = img_rgb.shape[:2]

    if alto == 0 or ancho == 0:
        return np.array([255, 255, 255], dtype=np.float32)

    borde = np.concatenate([
        img_rgb[0, :, :].reshape(-1, 3),
        img_rgb[alto - 1, :, :].reshape(-1, 3),
        img_rgb[:, 0, :].reshape(-1, 3),
        img_rgb[:, ancho - 1, :].reshape(-1, 3)
    ]).astype(np.float32)

    if len(borde) == 0:
        return np.array([255, 255, 255], dtype=np.float32)

    cuantizado = (borde // cuantizacion).astype(np.int16)

    claves, conteos = np.unique(
        cuantizado,
        axis=0,
        return_counts=True
    )

    clave_dominante = claves[int(np.argmax(conteos))]
    mascara = np.all(cuantizado == clave_dominante, axis=1)

    if np.sum(mascara) == 0:
        return np.median(borde, axis=0)

    return np.median(borde[mascara], axis=0)


def floodfill_exterior_desde_borde(candidatos_fondo):
    """
    Marca como exterior únicamente el fondo conectado con los bordes.

    Esto permite conservar colores internos iguales al fondo si están
    encerrados dentro del sprite.
    """
    alto, ancho = candidatos_fondo.shape[:2]

    exterior = np.zeros((alto, ancho), dtype=np.uint8)
    visitado = np.zeros((alto, ancho), dtype=np.uint8)

    cola = []

    for x in range(ancho):
        if candidatos_fondo[0, x] == 1:
            cola.append((0, x))

        if candidatos_fondo[alto - 1, x] == 1:
            cola.append((alto - 1, x))

    for y in range(alto):
        if candidatos_fondo[y, 0] == 1:
            cola.append((y, 0))

        if candidatos_fondo[y, ancho - 1] == 1:
            cola.append((y, ancho - 1))

    while cola:
        y, x = cola.pop()

        if y < 0 or y >= alto or x < 0 or x >= ancho:
            continue

        if visitado[y, x] == 1:
            continue

        if candidatos_fondo[y, x] == 0:
            continue

        visitado[y, x] = 1
        exterior[y, x] = 1

        cola.append((y - 1, x))
        cola.append((y + 1, x))
        cola.append((y, x - 1))
        cola.append((y, x + 1))

    return exterior.astype(np.uint8)


# =========================================================
# FONDO
# =========================================================
def detectar_fondo_por_esquinas(img_rgb):
    """
    Antes se usaban únicamente las esquinas.

    Eso fallaba cuando las esquinas no representaban bien el fondo.
    Ahora usamos el color dominante del borde.
    """
    return color_dominante_borde_rgb(img_rgb)


def es_fondo_exterior(color, fondo, tolerancia=75):
    color = color.astype(np.float32)

    distancia = np.linalg.norm(color - fondo)
    brillo = np.mean(color)
    diferencia = np.max(color) - np.min(color)

    if color_es_blanco_suave(fondo):
        color_tmp = color.reshape(1, 1, 3)
        return bool(mascara_blanco_neutro(color_tmp)[0, 0])

    if distancia < tolerancia:
        return True

    if color_es_negro_suave(fondo):
        if brillo < 45 and diferencia < 45:
            return True

    return False


def fraccion_de_borde(mascara):
    """Fracción de píxeles/celdas del borde de la imagen que están en la máscara."""
    alto, ancho = mascara.shape[:2]

    borde = np.concatenate([
        mascara[0, :],
        mascara[alto - 1, :],
        mascara[:, 0],
        mascara[:, ancho - 1]
    ])

    return float(np.mean(borde)) if borde.size else 0.0


def detectar_mascara_exterior(img_rgb, tolerancia=75):
    alto, ancho = img_rgb.shape[:2]

    fondo = detectar_fondo_por_esquinas(img_rgb)

    img = img_rgb.astype(np.float32)

    distancia = np.linalg.norm(img - fondo, axis=2)
    brillo = np.mean(img, axis=2)
    diferencia = np.max(img, axis=2) - np.min(img, axis=2)

    fondo_es_blanco = color_es_blanco_suave(fondo)
    fondo_es_negro = color_es_negro_suave(fondo)

    if fondo_es_blanco:
        # Para fondos blancos usamos una máscara estricta de blanco neutro.
        # Esto evita borrar colores pastel del sprite, como rosa muy claro.
        candidatos_fondo = mascara_blanco_neutro(img_rgb)
    else:
        candidatos_fondo = distancia < tolerancia

    if fondo_es_negro:
        candidatos_fondo = candidatos_fondo | (
            (brillo < 45) &
            (diferencia < 45)
        )

    candidatos_fondo = candidatos_fondo.astype(np.uint8)

    # Solo hay "fondo" si el color de las esquinas domina el borde de la
    # imagen. Una textura que llena todo el cuadro (por ejemplo, un bloque
    # de pasto cuyas esquinas son verdes) no tiene fondo: borrar el color de
    # las esquinas deja celdas vacías dentro del dibujo.
    fondo_blanco_elegido = fondo_es_blanco

    if fraccion_de_borde(candidatos_fondo) < DOMINANCIA_MINIMA_FONDO:
        blancos = mascara_blanco_neutro(img_rgb).astype(np.uint8)

        # El blanco sí es un fondo habitual aunque no domine el borde.
        if fraccion_de_borde(blancos) >= DOMINANCIA_MINIMA_FONDO_BLANCO:
            candidatos_fondo = blancos
            fondo_blanco_elegido = True
        else:
            return np.zeros((alto, ancho), dtype=np.uint8)

    mascara = floodfill_exterior_desde_borde(candidatos_fondo)

    # Un fondo de color u oscuro que se come casi toda la imagen es en
    # realidad el dibujo (rostro negro con ojos, textura oscura...).
    if (
        not fondo_blanco_elegido
        and float(np.mean(mascara)) > MAX_FRACCION_FONDO_NO_BLANCO
    ):
        return np.zeros((alto, ancho), dtype=np.uint8)

    return mascara


# =========================================================
# LIMPIEZA Y RECORTE
# =========================================================
def recortar_por_figura(img_rgb, mascara_exterior):
    mascara_figura = mascara_exterior == 0
    puntos = np.argwhere(mascara_figura)

    if len(puntos) == 0:
        return img_rgb, mascara_exterior

    y_min, x_min = puntos.min(axis=0)
    y_max, x_max = puntos.max(axis=0)

    return (
        img_rgb[y_min:y_max + 1, x_min:x_max + 1],
        mascara_exterior[y_min:y_max + 1, x_min:x_max + 1]
    )


def limpiar_componentes_pequenos(mascara_figura, area_minima=4):
    mascara = mascara_figura.astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara,
        connectivity=8
    )

    limpia = np.zeros_like(mascara)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= area_minima:
            limpia[labels == i] = 1

    return limpia


# =========================================================
# DETECCIÓN DE CUADRÍCULA REAL
# =========================================================
def agrupar_posiciones(posiciones, distancia_max=2):
    if len(posiciones) == 0:
        return []

    posiciones = sorted(posiciones)
    grupos = []
    grupo = [posiciones[0]]

    for p in posiciones[1:]:
        if p - grupo[-1] <= distancia_max:
            grupo.append(p)
        else:
            grupos.append(grupo)
            grupo = [p]

    grupos.append(grupo)

    return [int(np.mean(g)) for g in grupos]


def agrupar_lineas_delgadas(posiciones, distancia_max=2, grosor_max=4):
    if len(posiciones) == 0:
        return []

    posiciones = sorted(posiciones)
    grupos = []
    grupo = [posiciones[0]]

    for p in posiciones[1:]:
        if p - grupo[-1] <= distancia_max:
            grupo.append(p)
        else:
            grupos.append(grupo)
            grupo = [p]

    grupos.append(grupo)

    lineas = []

    for g in grupos:
        grosor = max(g) - min(g) + 1

        if grosor <= grosor_max:
            lineas.append(int(np.mean(g)))

    return lineas


def detectar_lineas_grises_de_malla(img_rgb):
    alto, ancho = img_rgb.shape[:2]

    img = img_rgb.astype(np.int16)

    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    brillo = np.mean(img, axis=2)
    diferencia = max_c - min_c

    # Cuadrícula gris/clara tradicional.
    # No mezclamos aquí líneas negras, porque los negros del sprite pueden
    # romper la detección y causar recortes incorrectos.
    mascara_gris = (
        (diferencia <= 22) &
        (brillo >= 90) &
        (brillo <= 238)
    ).astype(np.uint8)

    suma_x = np.sum(mascara_gris > 0, axis=0)
    suma_y = np.sum(mascara_gris > 0, axis=1)

    candidatos_x = np.where(suma_x > alto * 0.32)[0]
    candidatos_y = np.where(suma_y > ancho * 0.32)[0]

    lineas_x = agrupar_lineas_delgadas(
        candidatos_x,
        distancia_max=2,
        grosor_max=4
    )

    lineas_y = agrupar_lineas_delgadas(
        candidatos_y,
        distancia_max=2,
        grosor_max=4
    )

    return lineas_x, lineas_y


def detectar_lineas_oscuras_de_malla(img_rgb):
    """
    Detecta cuadrículas negras u oscuras.

    Se usa solo como respaldo cuando la cuadrícula gris no fue suficiente.
    Separarla evita que zonas negras del sprite contaminen la detección
    de cuadrículas claras.
    """
    alto, ancho = img_rgb.shape[:2]

    img = img_rgb.astype(np.int16)

    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    brillo = np.mean(img, axis=2)
    diferencia = max_c - min_c

    mascara_oscura = (
        (brillo <= 75) &
        (diferencia <= 60)
    ).astype(np.uint8)

    suma_x = np.sum(mascara_oscura > 0, axis=0)
    suma_y = np.sum(mascara_oscura > 0, axis=1)

    # Para cuadrícula negra pedimos más continuidad que para la gris.
    # Así evitamos tomar masas negras del sprite como si fueran líneas.
    candidatos_x = np.where(suma_x > alto * 0.55)[0]
    candidatos_y = np.where(suma_y > ancho * 0.55)[0]

    lineas_x = agrupar_lineas_delgadas(
        candidatos_x,
        distancia_max=2,
        grosor_max=3
    )

    lineas_y = agrupar_lineas_delgadas(
        candidatos_y,
        distancia_max=2,
        grosor_max=3
    )

    return lineas_x, lineas_y


# Fracción mínima de puntos de la rejilla que deben tener una línea observada
# para considerar que un paso realmente explica la cuadrícula.
COBERTURA_MINIMA_REJILLA = 0.80


def _evaluar_rejilla(lineas, paso):
    """
    Qué tan bien explica un paso una lista de líneas detectadas.

    Busca el mejor desfase y devuelve (puntuacion, paso_refinado, cobertura,
    recall):

    - cobertura: de los puntos de la rejilla entre la primera y la última
      línea que coinciden, qué fracción tiene realmente una línea.
    - recall: qué fracción de TODAS las líneas detectadas encaja en la rejilla.
    - puntuacion = cobertura * recall.

    Un paso correcto saca buena puntuación en ambas. La mitad del paso real
    (líneas falsas a mitad de celda) tiene baja cobertura; un múltiplo del paso
    real (4 celdas, por ejemplo) tiene cobertura perfecta pero explica muy
    pocas de las líneas (recall bajo).
    """
    lineas = np.asarray(sorted(lineas), dtype=np.float64)
    vacio = (0.0, float(paso), 0.0, 0.0)

    if len(lineas) < 4 or paso < 4:
        return vacio

    mejor = vacio

    # Una pasada con el paso dado y otra con el paso ya refinado por regresión
    for _ in range(2):
        tolerancia = max(2.0, 0.2 * paso)
        mejor_pasada = None

        for desfase in np.arange(0.0, paso, 1.0):
            k = np.round((lineas - desfase) / paso)
            residuo = np.abs(lineas - (desfase + k * paso))
            validas = residuo <= tolerancia

            if validas.sum() < 4:
                continue

            indices = np.unique(k[validas])
            tramo = indices.max() - indices.min() + 1
            puntuacion = (len(indices), len(indices) / tramo)

            if mejor_pasada is None or puntuacion > mejor_pasada[0]:
                mejor_pasada = (puntuacion, k[validas], lineas[validas])

        if mejor_pasada is None:
            break

        (_, cobertura), ks, posiciones = mejor_pasada
        recall = len(ks) / len(lineas)
        mejor = (float(cobertura * recall), float(paso), float(cobertura), float(recall))

        # Refina el paso con las líneas que coincidieron
        if len(np.unique(ks)) >= 3:
            pendiente = np.polyfit(ks, posiciones, 1)[0]

            if pendiente >= 4 and abs(pendiente - paso) <= paso * 0.1:
                paso = float(pendiente)
                continue

        break

    return mejor


def _cobertura_rejilla(lineas, paso):
    """(cobertura, paso_refinado) — ver _evaluar_rejilla."""
    _, refinado, cobertura, _ = _evaluar_rejilla(lineas, paso)
    return cobertura, refinado


def _candidatos_de_paso(lineas):
    diferencias = np.diff(sorted(lineas))
    diferencias = diferencias[(diferencias >= 4) & (diferencias <= 120)]

    candidatos = set()

    for d in np.unique(diferencias):
        for ajuste in (-0.5, 0.0, 0.5):
            if d + ajuste >= 4:
                candidatos.add(float(d + ajuste))

    return sorted(candidatos)


def _mejor_paso_por_puntuacion(lineas):
    """El paso candidato con mejor puntuación. Devuelve (paso, puntuacion)."""
    mejor = None

    for candidato in _candidatos_de_paso(lineas):
        puntuacion, refinado, _, _ = _evaluar_rejilla(lineas, candidato)

        if mejor is None or puntuacion > mejor[1] + 1e-9:
            mejor = (refinado, puntuacion)

    return mejor


def estimar_paso_decimal(lineas):
    """
    Paso de la rejilla (con decimales) a partir de las líneas detectadas.

    1. Estimación clásica: mediana de las diferencias pequeñas.
    2. Si esa estimación ya explica bien la rejilla, se usa (refinada).
    3. Si no, se prueban los pasos que aparecen entre líneas vecinas y gana
       el de mejor puntuación; solo reemplaza a la estimación clásica si la
       supera con claridad.

    Con líneas falsas (texto, números) la mediana de diferencias pequeñas
    puede dar la mitad del paso real; con huecos grandes entre líneas
    verdaderas, un múltiplo. Esta comprobación corrige ambos casos.
    """
    if len(lineas) < 3:
        return None

    diferencias = np.diff(sorted(lineas))
    diferencias = diferencias[(diferencias >= 4) & (diferencias <= 120)]

    if len(diferencias) == 0:
        return None

    limite = np.percentile(diferencias, 60)
    diferencias_utiles = diferencias[diferencias <= limite]

    if len(diferencias_utiles) == 0:
        diferencias_utiles = diferencias

    paso_clasico = float(round(np.median(diferencias_utiles)))

    puntuacion, refinado, cobertura, _ = _evaluar_rejilla(lineas, paso_clasico)

    if cobertura >= COBERTURA_MINIMA_REJILLA:
        return refinado if refinado >= 4 else paso_clasico

    mejor = _mejor_paso_por_puntuacion(lineas)

    if mejor is not None and mejor[1] >= 1.15 * puntuacion:
        return mejor[0]

    return refinado if (puntuacion > 0 and refinado >= 4) else paso_clasico


def estimar_paso_desde_lineas(lineas):
    paso = estimar_paso_decimal(lineas)

    if paso is None:
        return None

    return int(round(paso))


def reconstruir_bloque_regular(lineas, longitud, min_lineas=MIN_LINEAS_REJILLA):
    if len(lineas) < min_lineas:
        return []

    lineas = sorted(lineas)

    paso = estimar_paso_decimal(lineas)

    if paso is None or paso < 4:
        return []

    mejor_offset = 0.0
    mejor_score = -1

    for offset in np.arange(0.0, paso, 1.0):
        score = 0
        tolerancia = max(2, int(paso * 0.25))

        for p in lineas:
            residuo = abs((p - offset) % paso)
            cercania = min(residuo, paso - residuo)

            if cercania <= tolerancia:
                score += 1

        if score > mejor_score:
            mejor_score = score
            mejor_offset = float(offset)

    tolerancia = max(2, int(paso * 0.30))

    indices_observados = []
    pares = []

    for p in lineas:
        k = int(round((p - mejor_offset) / paso))
        pos_ideal = mejor_offset + k * paso

        if abs(p - pos_ideal) <= tolerancia:
            indices_observados.append(k)
            pares.append((k, p))

    if len(indices_observados) < min_lineas:
        return []

    # Centra la rejilla en las líneas que encajaron (el desfase entero que
    # se probó puede quedar a unos píxeles) y afina el paso.
    if len(set(indices_observados)) >= 3:
        ks_ajuste = np.array([k for k, _ in pares], dtype=np.float64)
        ps_ajuste = np.array([p for _, p in pares], dtype=np.float64)
        pendiente, ordenada = np.polyfit(ks_ajuste, ps_ajuste, 1)

        if abs(pendiente - paso) <= paso * 0.05:
            paso = float(pendiente)

        mejor_offset = float(np.median(ps_ajuste - ks_ajuste * paso))

    indices_observados = sorted(set(indices_observados))

    cobertura = len(indices_observados) / max(
        1,
        (max(indices_observados) - min(indices_observados) + 1)
    )

    if len(indices_observados) < min_lineas or cobertura < 0.18:
        return []

    k_min = min(indices_observados)
    k_max = max(indices_observados)

    lineas_reconstruidas = []

    for k in range(k_min, k_max + 1):
        pos = int(round(mejor_offset + k * paso))

        if 0 <= pos < longitud and (
            not lineas_reconstruidas or pos > lineas_reconstruidas[-1]
        ):
            lineas_reconstruidas.append(pos)

    # Algunas cuadrículas negras terminan justo en el borde final.
    # El cálculo ideal cae en `longitud`, pero el último índice real es
    # `longitud - 1`. Si no agregamos este borde, se pierde una fila/columna.
    max_observado = max(lineas)

    if max_observado >= longitud - max(2, int(paso * 0.35)):
        if not lineas_reconstruidas or lineas_reconstruidas[-1] < longitud - 1:
            lineas_reconstruidas.append(longitud - 1)

    if len(lineas_reconstruidas) < min_lineas:
        return []

    return lineas_reconstruidas


def lineas_son_cuadricula(lineas):
    if len(lineas) < 4:
        return False

    diferencias = np.diff(lineas)

    if len(diferencias) == 0:
        return False

    mediana = np.median(diferencias)

    if mediana < 4:
        return False

    buenas = np.sum(
        np.abs(diferencias - mediana) <= max(2, mediana * 0.35)
    )

    return buenas >= len(diferencias) * 0.65


def validar_malla_real(lineas_x, lineas_y, ancho, alto):
    if len(lineas_x) < MIN_LINEAS_REJILLA:
        return False

    if len(lineas_y) < MIN_LINEAS_REJILLA:
        return False

    if not lineas_son_cuadricula(lineas_x):
        return False

    if not lineas_son_cuadricula(lineas_y):
        return False

    paso_x = estimar_paso_desde_lineas(lineas_x)
    paso_y = estimar_paso_desde_lineas(lineas_y)

    if paso_x is None or paso_y is None:
        return False

    if paso_x < 6 or paso_y < 6:
        return False

    span_x = max(lineas_x) - min(lineas_x)
    span_y = max(lineas_y) - min(lineas_y)

    if span_x < ancho * 0.25:
        return False

    if span_y < alto * 0.25:
        return False

    celdas_x = len(lineas_x) - 1
    celdas_y = len(lineas_y) - 1

    if celdas_x < 4 or celdas_y < 4:
        return False

    proporcion = celdas_x / max(1, celdas_y)

    if proporcion > 4.0:
        return False

    if proporcion < 0.15:
        return False

    # Si la supuesta cuadrícula solo cubre una franja pequeña de la imagen,
    # probablemente no es la cuadrícula real sino una zona del sprite.
    cobertura_x = span_x / max(1, ancho)
    cobertura_y = span_y / max(1, alto)

    if cobertura_x < 0.35:
        return False

    if cobertura_y < 0.35:
        return False

    return True


# =========================================================
# DETECCIÓN DE CUADRÍCULA POR "CRESTAS" (cualquier color de línea)
# =========================================================
def _perfil_crestas(gris, eje):
    """
    Mide, para cada columna (eje="x") o fila (eje="y"), qué tanto destaca
    una línea delgada respecto a sus vecinos de ambos lados.

    A diferencia de usar umbrales absolutos de brillo, esto funciona aunque
    las celdas sean muy oscuras (azul marino, negro, etc.): una línea negra
    sigue siendo una "cresta" frente a una celda azul marino.

    Devuelve (perfil_linea_oscura, perfil_linea_clara).
    """
    g = gris.astype(np.float32)

    if eje == "y":
        g = g.T

    n = g.shape[1]

    oscuro = np.zeros(n, dtype=np.float32)
    claro = np.zeros(n, dtype=np.float32)

    for d in (2, 3, 4):
        if n <= 2 * d + 1:
            continue

        centro = g[:, d:n - d]
        izq = g[:, :n - 2 * d]
        der = g[:, 2 * d:]

        osc = np.clip(np.minimum(izq, der) - centro, 0, None).mean(axis=0)
        cla = np.clip(centro - np.maximum(izq, der), 0, None).mean(axis=0)

        oscuro[d:n - d] = np.maximum(oscuro[d:n - d], osc)
        claro[d:n - d] = np.maximum(claro[d:n - d], cla)

    return oscuro, claro


def _picos_del_perfil(perfil, fraccion=0.15, minimo=4.0):
    """Máximos locales del perfil que superan un umbral relativo."""
    if len(perfil) < 5:
        return []

    mediana = float(np.median(perfil))
    maximo = float(np.max(perfil))

    umbral = max(minimo, mediana + fraccion * (maximo - mediana))

    picos = []
    n = len(perfil)

    for i in range(n):
        if perfil[i] < umbral:
            continue

        ini = max(0, i - 3)
        fin = min(n, i + 4)

        if perfil[i] >= np.max(perfil[ini:fin]):
            if not picos or i - picos[-1] > 3:
                picos.append(i)

    return picos


def _ajustar_cadena_regular(picos, min_lineas=MIN_LINEAS_REJILLA):
    """
    Encuentra la cuadrícula regular dentro de los picos detectados.

    Los picos pueden incluir ruido: números de coordenadas, bordes de la
    leyenda, trazos del dibujo. Por eso no se confía en el primer pico:
    se estima el paso más común, se busca el ancla que más picos explica
    y se conserva solo el tramo continuo más largo (sin saltos grandes).

    Devuelve (desfase, paso, k_min, k_max) con paso decimal, o None.
    La posición de la línea k es: desfase + k * paso.
    """
    if len(picos) < min_lineas:
        return None

    picos = np.array(sorted(picos), dtype=np.float64)
    diferencias = np.diff(picos)
    diferencias = diferencias[diferencias >= 4]

    if len(diferencias) == 0:
        return None

    # Paso base: el valor de diferencia más frecuente.
    valores, conteos = np.unique(np.round(diferencias).astype(int), return_counts=True)
    moda = int(valores[np.argmax(conteos)])

    if moda < 4:
        return None

    cercanas = diferencias[np.abs(diferencias - moda) <= max(2.0, moda * 0.15)]
    # Promedio (no mediana): con pasos no enteros como 28.46 las diferencias
    # alternan 28/29 y el promedio es lo que evita que la cuadrícula se
    # desfase al llegar al otro extremo de la imagen.
    paso = float(np.mean(cercanas))

    tol = max(2.0, paso * 0.2)

    # Ancla que explica más picos.
    mejor_ancla = None
    mejor_cuenta = -1

    for ancla in picos:
        k = np.round((picos - ancla) / paso)
        residuo = np.abs(picos - (ancla + k * paso))
        cuenta = int(np.sum(residuo <= tol))

        if cuenta > mejor_cuenta:
            mejor_cuenta = cuenta
            mejor_ancla = ancla

    # Refinar el desfase con la mediana de los picos consistentes, para que
    # un pico ruidoso cercano a la línea real no arrastre toda la cuadrícula.
    desfase = float(mejor_ancla)
    tol_fina = max(1.5, paso * 0.12)

    for _ in range(3):
        k = np.round((picos - desfase) / paso)
        residuo = np.abs(picos - (desfase + k * paso))
        cercanos = residuo <= tol
        desfase = float(np.median((picos - k * paso)[cercanos]))

    # Refinar también el paso: ajuste por mínimos cuadrados sobre los picos
    # que ya encajan, repetido para ir sumando los más lejanos.
    for _ in range(4):
        k = np.round((picos - desfase) / paso)
        residuo = np.abs(picos - (desfase + k * paso))
        buenos = residuo <= tol_fina

        if np.sum(buenos) < 3 or len(np.unique(k[buenos])) < 3:
            break

        b_aj, a_aj = np.polyfit(k[buenos], picos[buenos], 1)

        if b_aj < 4:
            break

        paso = float(b_aj)
        desfase = float(a_aj)

    k = np.round((picos - desfase) / paso)
    residuo = np.abs(picos - (desfase + k * paso))
    validos = residuo <= tol_fina

    k_v = k[validos]
    p_v = picos[validos]

    # Un mismo índice no puede aparecer dos veces: se queda el más cercano.
    unicos = {}
    for kk, pp, rr in zip(k_v, p_v, residuo[validos]):
        if kk not in unicos or rr < unicos[kk][1]:
            unicos[kk] = (pp, rr)

    ks = sorted(unicos)

    if len(ks) < min_lineas:
        return None

    # Tramo continuo más largo: se permite faltar 1 línea, no más.
    tramos = []
    actual = [ks[0]]

    for kk in ks[1:]:
        if kk - actual[-1] <= 2:
            actual.append(kk)
        else:
            tramos.append(actual)
            actual = [kk]

    tramos.append(actual)
    tramo = max(tramos, key=len)

    if len(tramo) < min_lineas:
        return None

    k_t = np.array(tramo, dtype=np.float64)
    p_t = np.array([unicos[kk][0] for kk in tramo], dtype=np.float64)

    b, a = np.polyfit(k_t, p_t, 1)

    if b < 4:
        return None

    return float(a), float(b), int(k_t.min()), int(k_t.max())


def _reconstruir_lineas_por_regresion(picos, longitud, min_lineas=MIN_LINEAS_REJILLA):
    """Líneas enteras de la cuadrícula regular encontrada en los picos."""
    ajuste = _ajustar_cadena_regular(picos, min_lineas)

    if ajuste is None:
        return []

    a, b, k_min, k_max = ajuste

    lineas = []

    for kk in range(k_min, k_max + 1):
        pos = int(round(a + kk * b))
        pos = max(0, min(longitud - 1, pos))

        if not lineas or pos > lineas[-1]:
            lineas.append(pos)

    if len(lineas) < min_lineas:
        return []

    return lineas


def _recortar_extremos_debiles(lineas, perfil, fraccion=0.25):
    """
    Quita de los extremos las líneas que casi no se ven (por ejemplo, las
    que "cuadran" con la malla pero caen sobre la leyenda o el margen).
    """
    lineas = list(lineas)

    if len(lineas) < 4:
        return lineas

    def fuerza(l):
        ini = max(0, l - 1)
        return float(np.max(perfil[ini:l + 2]))

    mediana = float(np.median([fuerza(l) for l in lineas]))
    minimo = mediana * fraccion

    while len(lineas) > 3 and fuerza(lineas[0]) < minimo:
        lineas.pop(0)

    while len(lineas) > 3 and fuerza(lineas[-1]) < minimo:
        lineas.pop()

    return lineas


def _contraste_de_lineas(perfil, lineas):
    """Qué tan fuertes son las líneas frente a lo que hay entre ellas."""
    if len(lineas) < 3:
        return 0.0

    en_linea = float(np.mean([perfil[l] for l in lineas]))

    medios = []

    for a, b in zip(lineas[:-1], lineas[1:]):
        m = (a + b) // 2
        medios.append(float(np.mean(perfil[max(0, m - 2):m + 3])))

    entre = float(np.mean(medios)) if medios else 0.0

    return en_linea / max(entre, 1.0)


def _celdas_son_uniformes(img_rgb, lineas_x, lineas_y, umbral_std=20.0, fraccion=0.90):
    """
    Comprueba que la malla detectada es REAL: en una malla verdadera, el
    interior de cada celda es de un solo color (salvo ruido de compresión).

    En un pixel art sin malla, las líneas "detectadas" pueden ser solo los
    contornos negros que se repiten cada N px; entonces las celdas quedan
    desfasadas, cruzan dos píxeles y su interior NO es uniforme.

    Se evalúan solo las celdas que no son blancas (el margen blanco siempre
    es uniforme y no aporta información).
    """
    uniformes = 0
    evaluadas = 0

    for y in range(len(lineas_y) - 1):
        for x in range(len(lineas_x) - 1):
            x1, x2 = lineas_x[x], lineas_x[x + 1]
            y1, y2 = lineas_y[y], lineas_y[y + 1]

            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            ancho_c = x2 - x1
            alto_c = y2 - y1

            centro = img_rgb[
                y1 + int(alto_c * 0.3):y2 - int(alto_c * 0.3),
                x1 + int(ancho_c * 0.3):x2 - int(ancho_c * 0.3)
            ]

            if centro.size == 0:
                continue

            pix = centro.reshape(-1, 3).astype(np.float32)

            if float(np.mean(pix)) > 240 and float(np.min(pix)) > 225:
                continue

            evaluadas += 1

            if float(np.max(np.std(pix, axis=0))) <= umbral_std:
                uniformes += 1

    if evaluadas == 0:
        return False

    return uniformes / evaluadas >= fraccion


def _unir_picos(picos_a, picos_b, tolerancia=3):
    """Une dos listas de picos eliminando duplicados cercanos."""
    todos = sorted(list(picos_a) + list(picos_b))
    unidos = []

    for p in todos:
        if not unidos or p - unidos[-1] > tolerancia:
            unidos.append(p)

    return unidos


def detectar_lineas_por_crestas(img_rgb):
    """
    Detecta una cuadrícula visible de cualquier color (negra, gris, blanca...)
    buscando líneas delgadas que contrastan con las celdas vecinas.

    Una línea gris se ve más oscura que el blanco pero más clara que una
    celda oscura, así que se prueban tres variantes: línea oscura, línea
    clara y ambas a la vez. Gana la que cubre más imagen con una cuadrícula
    válida y regular.
    """
    alto, ancho = img_rgb.shape[:2]

    gris = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    osc_x, cla_x = _perfil_crestas(gris, "x")
    osc_y, cla_y = _perfil_crestas(gris, "y")

    picos_osc_x = _picos_del_perfil(osc_x)
    picos_cla_x = _picos_del_perfil(cla_x)
    picos_osc_y = _picos_del_perfil(osc_y)
    picos_cla_y = _picos_del_perfil(cla_y)

    variantes = (
        (picos_osc_x, picos_osc_y, osc_x, osc_y),
        (picos_cla_x, picos_cla_y, cla_x, cla_y),
        (
            _unir_picos(picos_osc_x, picos_cla_x),
            _unir_picos(picos_osc_y, picos_cla_y),
            np.maximum(osc_x, cla_x),
            np.maximum(osc_y, cla_y)
        ),
    )

    mejor = None
    mejor_cobertura = 0.0
    mejor_contraste = 0.0

    for picos_x, picos_y, perfil_x, perfil_y in variantes:
        lineas_x = _reconstruir_lineas_por_regresion(picos_x, ancho)
        lineas_y = _reconstruir_lineas_por_regresion(picos_y, alto)

        if not lineas_x or not lineas_y:
            continue

        lineas_x = _recortar_extremos_debiles(lineas_x, perfil_x)
        lineas_y = _recortar_extremos_debiles(lineas_y, perfil_y)

        if not validar_malla_real(lineas_x, lineas_y, ancho, alto):
            continue

        if not _celdas_son_uniformes(img_rgb, lineas_x, lineas_y):
            continue

        contraste = min(
            _contraste_de_lineas(perfil_x, lineas_x),
            _contraste_de_lineas(perfil_y, lineas_y)
        )

        # Una cuadrícula real destaca claramente; el contenido de un
        # pixel art sin malla no produce crestas periódicas tan marcadas.
        if contraste < 2.5:
            continue

        cobertura = float(
            (lineas_x[-1] - lineas_x[0]) * (lineas_y[-1] - lineas_y[0])
        )

        # Se prefiere la que cubre más; con cobertura casi igual, la de
        # mayor contraste.
        if (
            cobertura > mejor_cobertura * 1.03
            or (
                cobertura >= mejor_cobertura * 0.97
                and contraste > mejor_contraste
            )
        ):
            mejor_cobertura = cobertura
            mejor_contraste = contraste
            mejor = (lineas_x, lineas_y)

    if mejor is None:
        return [], []

    return mejor


# =========================================================
# MALLA SIN LÍNEAS VISIBLES: SE DEDUCE DE LOS CAMBIOS DE COLOR
# =========================================================
# Algunas imágenes (capturas de apps de cuentas) dibujan las celdas como
# fichas de colores con líneas casi invisibles. Ningún detector de líneas las
# encuentra, pero entre una celda y la siguiente el color cambia, y esos
# cambios caen siempre en una rejilla regular.


def _perfiles_de_bordes_de_color(img_rgb):
    """
    Cuántos puntos con cambio fuerte de color hay en cada columna / fila.
    Un filtro de mediana borra los trazos finos (el texto del código dentro
    de cada celda) y deja los cambios entre celdas.
    """
    suave = cv2.medianBlur(img_rgb, 9).astype(np.int16)

    dx = np.abs(np.diff(suave, axis=1)).sum(axis=2)
    dy = np.abs(np.diff(suave, axis=0)).sum(axis=2)

    perfil_x = (dx > 40).sum(axis=0).astype(np.float64)
    perfil_y = (dy > 40).sum(axis=1).astype(np.float64)

    nucleo = np.ones(3) / 3

    return (
        np.convolve(perfil_x, nucleo, mode="same"),
        np.convolve(perfil_y, nucleo, mode="same")
    )


def _periodo_por_autocorrelacion(perfil, minimo=8, maximo=120):
    """Candidatos de periodo (el mejor primero) de un perfil periódico."""
    p = perfil - perfil.mean()

    if not p.any():
        return []

    autocorr = np.correlate(p, p, mode="full")[len(p) - 1:]
    maximo = min(maximo, len(p) // 3)

    if maximo <= minimo:
        return []

    lags = np.arange(minimo, maximo + 1)
    valores = autocorr[lags]
    orden = np.argsort(valores)[::-1]

    candidatos = []

    for i in orden:
        lag = int(lags[i])

        # Solo máximos locales, y no el doble/mitad de uno ya aceptado
        if i == 0 or i == len(lags) - 1:
            continue

        if valores[i] < valores[i - 1] or valores[i] < valores[i + 1]:
            continue

        if valores[i] < 0.12 * autocorr[0]:
            break

        candidatos.append(lag)

        if len(candidatos) >= 3:
            break

    return candidatos


def _ajustar_peine(perfil, periodo_aprox):
    """
    Periodo (decimal) y fase de la rejilla que mejor encaja con el perfil:
    la que suma más cambios de color justo sobre sus líneas.
    Devuelve (periodo, fase, puntuacion).
    """
    n = len(perfil)
    mejor = (periodo_aprox, 0.0, -1.0)

    for periodo in np.arange(periodo_aprox - 1.5, periodo_aprox + 1.51, 0.05):
        if periodo < 6:
            continue

        for fase in np.arange(0.0, periodo, 1.0):
            posiciones = np.arange(fase, n - 1, periodo)
            indices = np.round(posiciones).astype(int)
            indices = indices[(indices >= 1) & (indices < n - 1)]

            if len(indices) < 4:
                continue

            # Tolera 1 px de desviación a cada lado
            puntos = np.maximum.reduce([
                perfil[indices - 1], perfil[indices], perfil[indices + 1]
            ])
            puntuacion = float(puntos.sum())

            if puntuacion > mejor[2]:
                mejor = (float(periodo), float(fase), puntuacion)

    return mejor


def _lineas_de_peine(perfil, periodo, fase):
    """
    Líneas de la rejilla (periodo, fase) en el tramo donde hay contenido:
    se corta al encontrar 3 puntos seguidos de la rejilla sin ningún cambio.
    """
    n = len(perfil)
    posiciones = np.arange(fase, n - 1, periodo)
    indices = np.round(posiciones).astype(int)
    indices = indices[(indices >= 1) & (indices < n - 1)]

    valores = np.maximum.reduce([
        perfil[indices - 1], perfil[indices], perfil[indices + 1]
    ])

    umbral = max(10.0, 0.10 * float(np.percentile(valores, 90)))
    activos = valores >= umbral

    if not activos.any():
        return []

    # Tramos de puntos activos separados por menos de 3 huecos seguidos
    tramos = []
    inicio = None
    huecos = 0

    for i, activo in enumerate(activos):
        if activo:
            if inicio is None:
                inicio = i

            fin = i
            huecos = 0
        elif inicio is not None:
            huecos += 1

            if huecos >= 3:
                tramos.append((inicio, fin))
                inicio = None

    if inicio is not None:
        tramos.append((inicio, fin))

    # El tramo con más puntos activos es la malla
    inicio, fin = max(
        tramos, key=lambda t: int(activos[t[0]:t[1] + 1].sum())
    )

    return [int(v) for v in indices[inicio:fin + 2 if fin + 1 < len(indices) else fin + 1]]


def _malla_por_bordes_de_color(img_rgb):
    """
    Última opción cuando no hay líneas de malla que detectar: la rejilla se
    deduce de los cambios de color entre celdas. Solo se acepta si ambos ejes
    dan celdas casi cuadradas y la malla pasa la validación habitual.
    """
    alto, ancho = img_rgb.shape[:2]

    perfil_x, perfil_y = _perfiles_de_bordes_de_color(img_rgb)

    candidatos_x = _periodo_por_autocorrelacion(perfil_x)
    candidatos_y = _periodo_por_autocorrelacion(perfil_y)

    if not candidatos_x or not candidatos_y:
        return [], []

    # Se usa el primer periodo en el que ambos ejes coinciden (celdas cuadradas)
    pareja = None

    for px in candidatos_x:
        for py in candidatos_y:
            if abs(px - py) <= max(2, 0.06 * px):
                pareja = (px, py)
                break

        if pareja:
            break

    if pareja is None:
        return [], []

    periodo_x, fase_x, _ = _ajustar_peine(perfil_x, pareja[0])
    periodo_y, fase_y, _ = _ajustar_peine(perfil_y, pareja[1])

    if abs(periodo_x - periodo_y) > max(1.0, 0.04 * periodo_x):
        return [], []

    lineas_x = _lineas_de_peine(perfil_x, periodo_x, fase_x)
    lineas_y = _lineas_de_peine(perfil_y, periodo_y, fase_y)

    if len(lineas_x) < MIN_LINEAS_REJILLA or len(lineas_y) < MIN_LINEAS_REJILLA:
        return [], []

    if not validar_malla_real(lineas_x, lineas_y, ancho, alto):
        return [], []

    return lineas_x, lineas_y


def _detectar_lineas_cuadricula_clasica(img_rgb):
    alto, ancho = img_rgb.shape[:2]

    # 1. Cuadrícula gris/clara (método original).
    lineas_x_gris, lineas_y_gris = detectar_lineas_grises_de_malla(img_rgb)

    lineas_x_gris = reconstruir_bloque_regular(
        lineas_x_gris,
        longitud=ancho,
        min_lineas=MIN_LINEAS_REJILLA
    )

    lineas_y_gris = reconstruir_bloque_regular(
        lineas_y_gris,
        longitud=alto,
        min_lineas=MIN_LINEAS_REJILLA
    )

    gris_valida = validar_malla_real(
        lineas_x_gris, lineas_y_gris, ancho, alto
    )

    # 2. Cuadrícula de cualquier color detectada por contraste de línea.
    # Es la más fiable cuando las celdas son oscuras (azul marino, negro...)
    # y cuando hay mucho margen blanco, porque no depende de umbrales
    # absolutos de brillo.
    lineas_x_cr, lineas_y_cr = detectar_lineas_por_crestas(img_rgb)

    crestas_valida = bool(lineas_x_cr and lineas_y_cr)

    # Si ambas son válidas se elige la que cubre más celdas: el método gris
    # puede "validar" solo una parte de la malla (por ejemplo, tomar una
    # línea de cada dos o ignorar el margen).
    if gris_valida and crestas_valida:
        # Se compara cuánta imagen cubre cada malla. El método gris usa un
        # paso entero (se desfasa si el paso real es 24.3) y puede "inventar"
        # líneas pasado el borde, así que no se mide por número de celdas.
        # Con cobertura parecida se prefiere la de crestas (paso decimal).
        cobertura_gris = float(
            (lineas_x_gris[-1] - lineas_x_gris[0])
            * (lineas_y_gris[-1] - lineas_y_gris[0])
        )
        cobertura_cr = float(
            (lineas_x_cr[-1] - lineas_x_cr[0])
            * (lineas_y_cr[-1] - lineas_y_cr[0])
        )

        if cobertura_cr >= 0.9 * cobertura_gris:
            return lineas_x_cr, lineas_y_cr

        return lineas_x_gris, lineas_y_gris

    if gris_valida:
        return lineas_x_gris, lineas_y_gris

    if crestas_valida:
        return lineas_x_cr, lineas_y_cr

    # 3. Respaldo: cuadrícula negra/oscura (método anterior).
    lineas_x_oscuras, lineas_y_oscuras = detectar_lineas_oscuras_de_malla(
        img_rgb
    )

    lineas_x_oscuras = reconstruir_bloque_regular(
        lineas_x_oscuras,
        longitud=ancho,
        min_lineas=MIN_LINEAS_REJILLA
    )

    lineas_y_oscuras = reconstruir_bloque_regular(
        lineas_y_oscuras,
        longitud=alto,
        min_lineas=MIN_LINEAS_REJILLA
    )

    if validar_malla_real(
        lineas_x_oscuras, lineas_y_oscuras, ancho, alto
    ):
        return lineas_x_oscuras, lineas_y_oscuras

    # 4. Último recurso: sin líneas visibles, la rejilla se deduce de los
    # cambios de color entre celdas.
    return _malla_por_bordes_de_color(img_rgb)


def _reconstruir_lineas_con_huecos(picos, longitud, min_lineas=MIN_LINEAS_REJILLA):
    """
    Igual que _reconstruir_lineas_por_regresion (paso decimal), pero tolera
    tramos donde faltan varias líneas seguidas (por ejemplo, donde la línea
    negra se pierde entre celdas blancas). Se usa la cuadrícula ajustada y se
    incluyen todas las líneas detectadas que encajan en ella, siempre que la
    rejilla resultante esté bien cubierta (>= 75 % de sus líneas observadas).
    """
    ajuste = _ajustar_cadena_regular(picos, min_lineas)

    if ajuste is None:
        return []

    a, b, k_min, k_max = ajuste

    picos = np.array(sorted(picos), dtype=np.float64)
    tol = max(1.5, b * 0.12)

    k = np.round((picos - a) / b)
    residuo = np.abs(picos - (a + k * b))
    encajan = residuo <= tol

    if np.sum(encajan) < min_lineas:
        return []

    ks = np.unique(k[encajan])
    k_ini, k_fin = int(ks.min()), int(ks.max())
    cobertura = len(ks) / (k_fin - k_ini + 1)

    if cobertura >= 0.75 and (k_fin - k_ini) > (k_max - k_min):
        # Reajusta la cuadrícula con todas las líneas que encajan
        if len(ks) >= 3:
            b2, a2 = np.polyfit(k[encajan], picos[encajan], 1)

            if b2 >= 4 and abs(b2 - b) <= b * 0.05:
                a, b = float(a2), float(b2)

        k_min, k_max = k_ini, k_fin

    lineas = []

    for kk in range(k_min, k_max + 1):
        pos = int(round(a + kk * b))
        pos = max(0, min(longitud - 1, pos))

        if not lineas or pos > lineas[-1]:
            lineas.append(pos)

    if len(lineas) < min_lineas:
        return []

    return lineas


def _malla_por_lineas_oscuras_decimal(img_rgb):
    """
    Cuadrícula de líneas negras/oscuras con paso decimal (p. ej. 24.6 px).

    El método clásico trabaja con pasos enteros: con un paso real de 24.6 la
    rejilla se va desfasando y deja de coincidir con las celdas. Esta versión
    conserva el paso decimal.
    """
    alto, ancho = img_rgb.shape[:2]

    crudas_x, crudas_y = detectar_lineas_oscuras_de_malla(img_rgb)

    if len(crudas_x) < MIN_LINEAS_REJILLA or len(crudas_y) < MIN_LINEAS_REJILLA:
        return [], []

    lineas_x = _reconstruir_lineas_con_huecos(crudas_x, ancho)
    lineas_y = _reconstruir_lineas_con_huecos(crudas_y, alto)

    if not lineas_x or not lineas_y:
        return [], []

    if not (lineas_son_cuadricula(lineas_x) and lineas_son_cuadricula(lineas_y)):
        return [], []

    if not validar_malla_real(lineas_x, lineas_y, ancho, alto):
        return [], []

    return lineas_x, lineas_y


def _detectar_lineas_cuadricula_base(img_rgb):
    """
    Cuadrícula de la imagen: se usa la detección clásica (gris / crestas /
    oscura) y se compara con la de líneas oscuras de paso decimal. Si esta
    última cubre claramente más imagen, la clásica estaba incompleta o
    desfasada (por ejemplo, perdía las columnas de un lado) y se prefiere la
    otra. Con cobertura parecida no cambia nada.
    """
    lineas_x, lineas_y = _detectar_lineas_cuadricula_clasica(img_rgb)

    osc_x, osc_y = _malla_por_lineas_oscuras_decimal(img_rgb)

    if not osc_x or not osc_y:
        return lineas_x, lineas_y

    if not lineas_x or not lineas_y:
        return osc_x, osc_y

    cobertura_clasica = float(
        (lineas_x[-1] - lineas_x[0]) * (lineas_y[-1] - lineas_y[0])
    )
    cobertura_oscura = float(
        (osc_x[-1] - osc_x[0]) * (osc_y[-1] - osc_y[0])
    )

    if cobertura_oscura >= 1.12 * cobertura_clasica:
        return osc_x, osc_y

    return lineas_x, lineas_y


def _clasificar_celda(img_rgb, x1, x2, y1, y2, umbral_std=20.0):
    """
    Devuelve "blanca", "uniforme" (color sólido) o "ruido" (texto, trazos,
    celda cortada entre dos colores) para el centro de una celda.
    """
    ancho_c = x2 - x1
    alto_c = y2 - y1

    centro = img_rgb[
        y1 + int(alto_c * 0.3):y2 - int(alto_c * 0.3),
        x1 + int(ancho_c * 0.3):x2 - int(ancho_c * 0.3)
    ]

    if centro.size == 0:
        return "blanca"

    pix = centro.reshape(-1, 3).astype(np.float32)

    if float(np.mean(pix)) > 240 and float(np.min(pix)) > 225:
        return "blanca"

    if float(np.max(np.std(pix, axis=0))) <= umbral_std:
        return "uniforme"

    return "ruido"


def _tiras_aceptables(img_rgb, tiras):
    """
    Una tira (fila o columna de celdas) se acepta si tiene contenido sólido
    y casi nada de ruido. Las de numeración o texto traen mucho ruido.
    """
    uniformes = sum(1 for t in tiras if t == "uniforme")
    ruido = sum(1 for t in tiras if t == "ruido")

    if uniformes == 0:
        return False

    return ruido <= 0.30 * (uniformes + ruido)


def extender_malla_hacia_contenido(img_rgb, lineas_x, lineas_y, max_pasadas=8):
    """
    Extiende una malla detectada solo en parte.

    Cuando las líneas de la cuadrícula casi no se ven sobre las zonas claras
    (JPEG de baja calidad, líneas grises sobre blanco...), solo se detecta
    un tramo. Como ya se conoce el paso y la fase de la malla, se prolonga
    celda por celda mientras haya contenido sólido. Se detiene ante la
    numeración, el texto o el margen vacío (se permite saltar hasta 3 tiras
    en blanco para no cortar partes separadas del dibujo).
    """
    alto, ancho = img_rgb.shape[:2]

    if len(lineas_x) < 4 or len(lineas_y) < 4:
        return lineas_x, lineas_y

    def ajuste(lineas):
        idx = np.arange(len(lineas), dtype=np.float64)
        b, a = np.polyfit(idx, np.array(lineas, dtype=np.float64), 1)
        return float(a), float(b)

    ax, bx = ajuste(lineas_x)
    ay, by = ajuste(lineas_y)

    if bx < 6 or by < 6:
        return lineas_x, lineas_y

    # Índices de línea (pueden ser negativos al extender hacia la izquierda).
    kx0, kx1 = 0, len(lineas_x) - 1
    ky0, ky1 = 0, len(lineas_y) - 1

    def posx(k):
        return int(round(ax + k * bx))

    def posy(k):
        return int(round(ay + k * by))

    def tira_columna(k_borde, k_nuevo):
        x1, x2 = sorted((posx(k_borde), posx(k_nuevo)))
        tiras = []

        for k in range(ky0, ky1):
            tiras.append(
                _clasificar_celda(img_rgb, x1, x2, posy(k), posy(k + 1))
            )

        return tiras

    def tira_fila(k_borde, k_nuevo):
        y1, y2 = sorted((posy(k_borde), posy(k_nuevo)))
        tiras = []

        for k in range(kx0, kx1):
            tiras.append(
                _clasificar_celda(img_rgb, posx(k), posx(k + 1), y1, y2)
            )

        return tiras

    def dentro_x(k):
        return 0 <= posx(k) <= ancho - 1

    def dentro_y(k):
        return 0 <= posy(k) <= alto - 1

    for _ in range(max_pasadas):
        cambio = False

        # Cada lado: (eje, sentido)
        for eje, sentido in (("x", 1), ("x", -1), ("y", 1), ("y", -1)):
            while True:
                aceptada = None

                for salto in range(1, 5):
                    if eje == "x":
                        k_borde = kx1 if sentido == 1 else kx0
                        k_nuevo = k_borde + sentido * salto

                        if not dentro_x(k_nuevo):
                            break

                        k_prev = k_nuevo - sentido
                        tiras = tira_columna(k_prev, k_nuevo)
                    else:
                        k_borde = ky1 if sentido == 1 else ky0
                        k_nuevo = k_borde + sentido * salto

                        if not dentro_y(k_nuevo):
                            break

                        k_prev = k_nuevo - sentido
                        tiras = tira_fila(k_prev, k_nuevo)

                    if _tiras_aceptables(img_rgb, tiras):
                        aceptada = k_nuevo
                        break

                    # Una tira con ruido corta la extensión; solo se salta
                    # si estaba completamente en blanco.
                    if any(t != "blanca" for t in tiras):
                        break

                if aceptada is None:
                    break

                if eje == "x":
                    if sentido == 1:
                        kx1 = aceptada
                    else:
                        kx0 = aceptada
                else:
                    if sentido == 1:
                        ky1 = aceptada
                    else:
                        ky0 = aceptada

                cambio = True

        if not cambio:
            break

    nuevas_x = [posx(k) for k in range(kx0, kx1 + 1)]
    nuevas_y = [posy(k) for k in range(ky0, ky1 + 1)]

    return nuevas_x, nuevas_y


def detectar_lineas_cuadricula(img_rgb):
    lineas_x, lineas_y = _detectar_lineas_cuadricula_base(img_rgb)

    if not lineas_x or not lineas_y:
        return lineas_x, lineas_y

    nuevas_x, nuevas_y = extender_malla_hacia_contenido(
        img_rgb,
        lineas_x,
        lineas_y
    )

    if lineas_son_cuadricula(nuevas_x) and lineas_son_cuadricula(nuevas_y):
        return nuevas_x, nuevas_y

    return lineas_x, lineas_y


# =========================================================
# DETECCIÓN DE NUMERACIÓN EXTERNA
# =========================================================
def celda_parece_numero_o_texto(celda_rgb):
    """
    Detecta una celda de encabezado con número:
    fondo blanco + trazos oscuros pequeños + casi sin color saturado.
    """
    if celda_rgb.size == 0:
        return False

    img = celda_rgb.astype(np.float32)

    brillo = np.mean(img, axis=2)
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    diferencia = max_c - min_c

    blanco = (brillo > 218) & (diferencia < 42)
    oscuro = brillo < 120
    saturado = (diferencia > 55) & (brillo > 35) & (brillo < 245)

    total = celda_rgb.shape[0] * celda_rgb.shape[1]

    if total <= 0:
        return False

    ratio_blanco = np.sum(blanco) / total
    ratio_oscuro = np.sum(oscuro) / total
    ratio_saturado = np.sum(saturado) / total

    return (
        ratio_blanco > 0.45 and
        0.002 <= ratio_oscuro <= 0.45 and
        ratio_saturado < 0.12
    )


def celda_esta_vacia_blanca(celda_rgb):
    """
    Detecta una celda vacía/blanca de encabezado.
    Sirve porque en la fila superior puede haber huecos sin número visible.
    """
    if celda_rgb.size == 0:
        return False

    img = celda_rgb.astype(np.float32)

    brillo = np.mean(img, axis=2)
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    diferencia = max_c - min_c

    blanco = (brillo > 225) & (diferencia < 35)
    saturado = (diferencia > 55) & (brillo > 35) & (brillo < 245)

    total = celda_rgb.shape[0] * celda_rgb.shape[1]

    if total <= 0:
        return False

    ratio_blanco = np.sum(blanco) / total
    ratio_saturado = np.sum(saturado) / total

    return (
        ratio_blanco > 0.78 and
        ratio_saturado < 0.03
    )


def recortar_celda_interior(celda_rgb, margen=0.18):
    """
    Recorta el interior de una celda para ignorar líneas de cuadrícula.

    Esto evita que una celda blanca vacía sea confundida con texto/número
    solo porque sus bordes tienen líneas grises.
    """
    alto, ancho = celda_rgb.shape[:2]

    if alto < 4 or ancho < 4:
        return celda_rgb

    y1 = int(alto * margen)
    y2 = int(alto * (1 - margen))
    x1 = int(ancho * margen)
    x2 = int(ancho * (1 - margen))

    if y2 <= y1 or x2 <= x1:
        return celda_rgb

    return celda_rgb[y1:y2, x1:x2]


def celda_esta_rellena(celda_rgb):
    """
    Una celda de numeración es blanca con trazos finos. Si la celda tiene
    relleno (negro, un color...), es parte del dibujo, no un número.
    """
    if celda_rgb.size == 0:
        return False

    img = celda_rgb.astype(np.float32)

    brillo = np.mean(img, axis=2)
    diferencia = np.max(img, axis=2) - np.min(img, axis=2)

    blanco = (brillo > 218) & (diferencia < 42)

    return float(np.mean(blanco)) < 0.30


def detectar_fila_superior_de_numeracion(img_rgb, lineas_x, lineas_y):
    """
    Detecta si la primera fila de la cuadrícula corresponde a coordenadas superiores.

    Se analiza solo el interior de cada celda para no confundir líneas de cuadrícula
    con números.
    """
    if len(lineas_x) < 3 or len(lineas_y) < 2:
        return False

    y1 = lineas_y[0]
    y2 = lineas_y[1]

    if y2 <= y1:
        return False

    celdas_texto = 0
    celdas_blancas = 0
    celdas_saturadas = 0
    celdas_totales = 0
    celdas_rellenas = 0

    for x in range(len(lineas_x) - 1):
        x1 = lineas_x[x]
        x2 = lineas_x[x + 1]

        if x2 <= x1:
            continue

        celda = img_rgb[y1:y2, x1:x2]
        celda = recortar_celda_interior(celda)

        celdas_totales += 1

        if celda_esta_rellena(celda):
            celdas_rellenas += 1

        if celda_parece_numero_o_texto(celda):
            celdas_texto += 1

        if celda_esta_vacia_blanca(celda):
            celdas_blancas += 1

        img = celda.astype(np.float32)
        max_c = np.max(img, axis=2)
        min_c = np.min(img, axis=2)
        brillo = np.mean(img, axis=2)
        diferencia = max_c - min_c

        saturado = (diferencia > 55) & (brillo > 35) & (brillo < 245)

        if np.sum(saturado) > celda.shape[0] * celda.shape[1] * 0.15:
            celdas_saturadas += 1

    if celdas_totales == 0:
        return False

    # Una fila/columna con celdas rellenas es parte del patrón (por ejemplo,
    # una fila superior con contorno negro), no una numeración.
    if celdas_rellenas > 0:
        return False

    proporcion_texto = celdas_texto / celdas_totales
    proporcion_blanco = celdas_blancas / celdas_totales
    proporcion_saturado = celdas_saturadas / celdas_totales

    return (
        celdas_texto >= 2 and
        proporcion_texto >= 0.18 and
        proporcion_blanco >= 0.35 and
        proporcion_saturado <= 0.15
    )


def detectar_columna_izquierda_de_numeracion(img_rgb, lineas_x, lineas_y):
    """
    Detecta si la primera columna de la cuadrícula corresponde a coordenadas izquierdas.

    Se analiza solo el interior de cada celda para no confundir líneas de cuadrícula
    con números.
    """
    if len(lineas_x) < 2 or len(lineas_y) < 3:
        return False

    x1 = lineas_x[0]
    x2 = lineas_x[1]

    if x2 <= x1:
        return False

    celdas_texto = 0
    celdas_blancas = 0
    celdas_saturadas = 0
    celdas_totales = 0
    celdas_rellenas = 0

    for y in range(len(lineas_y) - 1):
        y1 = lineas_y[y]
        y2 = lineas_y[y + 1]

        if y2 <= y1:
            continue

        celda = img_rgb[y1:y2, x1:x2]
        celda = recortar_celda_interior(celda)

        celdas_totales += 1

        if celda_esta_rellena(celda):
            celdas_rellenas += 1

        if celda_parece_numero_o_texto(celda):
            celdas_texto += 1

        if celda_esta_vacia_blanca(celda):
            celdas_blancas += 1

        img = celda.astype(np.float32)
        max_c = np.max(img, axis=2)
        min_c = np.min(img, axis=2)
        brillo = np.mean(img, axis=2)
        diferencia = max_c - min_c

        saturado = (diferencia > 55) & (brillo > 35) & (brillo < 245)

        if np.sum(saturado) > celda.shape[0] * celda.shape[1] * 0.15:
            celdas_saturadas += 1

    if celdas_totales == 0:
        return False

    # Una fila/columna con celdas rellenas es parte del patrón (por ejemplo,
    # una fila superior con contorno negro), no una numeración.
    if celdas_rellenas > 0:
        return False

    proporcion_texto = celdas_texto / celdas_totales
    proporcion_blanco = celdas_blancas / celdas_totales
    proporcion_saturado = celdas_saturadas / celdas_totales

    return (
        celdas_texto >= 2 and
        proporcion_texto >= 0.18 and
        proporcion_blanco >= 0.35 and
        proporcion_saturado <= 0.15
    )


def saltar_numeracion_externa(img_rgb, lineas_x, lineas_y):
    """
    Si la imagen trae números arriba o a la izquierda,
    eliminamos la primera línea de referencia correspondiente.
    """
    lineas_x = list(lineas_x)
    lineas_y = list(lineas_y)

    if detectar_fila_superior_de_numeracion(
        img_rgb,
        lineas_x,
        lineas_y
    ):
        lineas_y = lineas_y[1:]

    if detectar_columna_izquierda_de_numeracion(
        img_rgb,
        lineas_x,
        lineas_y
    ):
        lineas_x = lineas_x[1:]

    return lineas_x, lineas_y


# =========================================================
# CELDAS BLANCAS INTERNAS Y RECORTE FINAL
# =========================================================
def mascara_blancos(img_celdas):
    img = img_celdas.astype(np.float32)

    brillo = np.mean(img, axis=2)
    diferencia = np.max(img, axis=2) - np.min(img, axis=2)

    return ((brillo > 235) & (diferencia < 25)).astype(np.uint8)


def color_fondo_por_borde_celdas(img_celdas):
    """
    Estima el color de fondo usando el color dominante del borde
    de la imagen convertida a celdas.
    """
    return color_dominante_borde_rgb(
        img_celdas,
        cuantizacion=24
    )


def obtener_mascara_por_borde_cerrado(img_celdas):
    alto, ancho = img_celdas.shape[:2]

    fondo = color_fondo_por_borde_celdas(img_celdas)
    img = img_celdas.astype(np.float32)

    distancia_fondo = np.linalg.norm(img - fondo, axis=2)
    brillo = np.mean(img, axis=2)
    diferencia = np.max(img, axis=2) - np.min(img, axis=2)

    fondo_es_blanco = color_es_blanco_suave(fondo)
    fondo_es_negro = color_es_negro_suave(fondo)

    if fondo_es_blanco:
        # Antes se usaba distancia_fondo <= 58.
        # Eso eliminaba rosas muy claros porque estaban cerca del blanco.
        # Ahora solo se elimina blanco/gris claro realmente neutro.
        candidatos_fondo = mascara_blanco_neutro(img_celdas)
    else:
        candidatos_fondo = distancia_fondo <= 58

    if fondo_es_negro:
        candidatos_fondo = candidatos_fondo | (
            (brillo < 45) &
            (diferencia < 45)
        )

    candidatos_fondo = candidatos_fondo.astype(np.uint8)

    # Solo hay "fondo" si el borde es mayoritariamente de un mismo color.
    # En una imagen que llena toda la malla (por ejemplo, un cielo azul
    # marino hasta las orillas), el color más común del borde NO es fondo y
    # borrarlo dejaba celdas vacías dentro del patrón.
    def fraccion_borde(mascara):
        borde = np.concatenate([
            mascara[0, :],
            mascara[alto - 1, :],
            mascara[:, 0],
            mascara[:, ancho - 1]
        ])

        return float(np.mean(borde)) if borde.size else 0.0

    dominancia = fraccion_borde(candidatos_fondo)
    fondo_blanco_elegido = fondo_es_blanco

    # El blanco es el fondo habitual de los patrones. Si el borde no está
    # dominado con claridad por otro color, pero hay una parte importante de
    # celdas blancas (figuras que ocupan casi toda la malla y solo dejan
    # blancas las esquinas), se toma el blanco como fondo aunque el color más
    # común del borde sea otro (por ejemplo, el contorno de la figura).
    if dominancia < DOMINANCIA_MINIMA_FONDO:
        blancos = mascara_blanco_neutro(img_celdas).astype(np.uint8)

        if fraccion_borde(blancos) >= DOMINANCIA_MINIMA_FONDO_BLANCO:
            candidatos_fondo = blancos
            fondo_blanco_elegido = True
        else:
            return np.zeros((alto, ancho), dtype=np.uint8)

    mascara = floodfill_exterior_desde_borde(candidatos_fondo)

    # Un fondo de color u oscuro que se come casi toda la malla es en
    # realidad el dibujo.
    if (
        not fondo_blanco_elegido
        and float(np.mean(mascara)) > MAX_FRACCION_FONDO_NO_BLANCO
    ):
        return np.zeros((alto, ancho), dtype=np.uint8)

    return mascara


def reforzar_contornos_oscuros_conectados(img_celdas, mascara_exterior):
    """
    Recupera contornos oscuros que fueron clasificados como fondo por estar
    conectados al borde cuando el fondo real también es negro.

    Esto evita borrar partes negras del sprite, pero sin volver a convertir
    todo el fondo negro en cuentas.
    """
    if img_celdas.size == 0:
        return mascara_exterior

    fondo = color_fondo_por_borde_celdas(img_celdas)

    if not color_es_negro_suave(fondo):
        return mascara_exterior

    img = img_celdas.astype(np.float32)

    brillo = np.mean(img, axis=2)
    diferencia = np.max(img, axis=2) - np.min(img, axis=2)

    oscuras = (
        (brillo < 55) &
        (diferencia < 55)
    )

    figura = (mascara_exterior == 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)

    for _ in range(2):
        vecinos_figura = cv2.filter2D(
            figura,
            ddepth=-1,
            kernel=kernel,
            borderType=cv2.BORDER_CONSTANT
        )

        recuperar = (
            oscuras &
            (mascara_exterior == 1) &
            (vecinos_figura >= 3)
        )

        if not np.any(recuperar):
            break

        mascara_exterior[recuperar] = 0
        figura = (mascara_exterior == 0).astype(np.uint8)

    return mascara_exterior.astype(np.uint8)


def bbox_intersecta(b1, b2, margen=0):
    x1_min, y1_min, x1_max, y1_max = b1
    x2_min, y2_min, x2_max, y2_max = b2

    x1_min -= margen
    y1_min -= margen
    x1_max += margen
    y1_max += margen

    return not (
        x2_max < x1_min or
        x2_min > x1_max or
        y2_max < y1_min or
        y2_min > y1_max
    )


def eliminar_componentes_externos_leyenda(mascara_exterior):
    mascara_figura = (mascara_exterior == 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara_figura,
        connectivity=8
    )

    if num_labels <= 1:
        return mascara_exterior

    componentes = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        bbox = (
            x,
            y,
            x + w - 1,
            y + h - 1
        )

        componentes.append({
            "label": i,
            "area": area,
            "bbox": bbox
        })

    if not componentes:
        return mascara_exterior

    principal = max(
        componentes,
        key=lambda c: c["area"]
    )

    bbox_principal = principal["bbox"]

    mascara_limpia = np.ones_like(
        mascara_exterior,
        dtype=np.uint8
    )

    for comp in componentes:
        label = comp["label"]
        bbox = comp["bbox"]

        conservar = False

        if label == principal["label"]:
            conservar = True

        elif bbox_intersecta(
            bbox_principal,
            bbox,
            margen=0
        ):
            conservar = True

        if conservar:
            mascara_limpia[labels == label] = 0

    return mascara_limpia


def recortar_celdas_por_contenido(img_celdas, mascara_exterior):
    puntos = np.argwhere(mascara_exterior == 0)

    if len(puntos) == 0:
        return img_celdas, mascara_exterior

    y_min, x_min = puntos.min(axis=0)
    y_max, x_max = puntos.max(axis=0)

    return (
        img_celdas[y_min:y_max + 1, x_min:x_max + 1],
        mascara_exterior[y_min:y_max + 1, x_min:x_max + 1]
    )


# =========================================================
# PREPARACIÓN DESDE CUADRÍCULA VISIBLE
# =========================================================
# =========================================================
# CELDAS QUE NO SON PÍXELES (SELLOS DE AGUA, TEXTO SUPERPUESTO)
# =========================================================
# Una celda real es de un solo color (el texto del código ocupa poco).
# Debajo de un sello de agua o de un texto superpuesto la celda mezcla
# varios colores.
FRACCION_CELDA_SOLIDA = 0.50       # por debajo: la celda NO es un píxel
FRACCION_CELDA_DUDOSA = 0.62       # entre ambas: depende de sus vecinas
TAMANO_MINIMO_SELLO = 4            # celdas seguidas para ser un sello
MAX_PROPORCION_NO_PIXEL = 0.20     # si hay más, no es un ruido puntual


def fraccion_color_dominante_celdas(img_rgb, lineas_x, lineas_y):
    """
    Para cada celda, qué fracción de su interior (sin los bordes) es del color
    mediano de la celda. Cerca de 1 = celda de un solo color.
    """
    celdas_y = len(lineas_y) - 1
    celdas_x = len(lineas_x) - 1
    fracciones = np.ones((celdas_y, celdas_x), dtype=np.float32)

    for y in range(celdas_y):
        for x in range(celdas_x):
            x1, x2 = lineas_x[x], lineas_x[x + 1]
            y1, y2 = lineas_y[y], lineas_y[y + 1]

            if x2 <= x1 or y2 <= y1:
                continue

            margen_x = int((x2 - x1) * 0.18)
            margen_y = int((y2 - y1) * 0.18)
            interior = img_rgb[
                y1 + margen_y:y2 - margen_y,
                x1 + margen_x:x2 - margen_x
            ]

            if interior.size == 0:
                continue

            pix = interior.reshape(-1, 3).astype(np.int32)
            mediana = np.median(pix, axis=0)
            cercanos = np.abs(pix - mediana).max(axis=1) <= 28
            fracciones[y, x] = float(np.mean(cercanos))

    return fracciones


def limpiar_celdas_no_pixel(img_rgb, lineas_x, lineas_y, img_celdas):
    """
    Quita lo que no son píxeles de la malla:

    - Grupos de 4 o más celdas "sucias" seguidas (sellos de agua, cuadros de
      texto): se vuelven blancas, como el fondo.
    - Celdas sueltas con texto encima (una marca de agua pequeña sobre una
      cuenta): se conservan, con el color de sus vecinas.
    """
    fracciones = fraccion_color_dominante_celdas(img_rgb, lineas_x, lineas_y)

    sucias = fracciones < FRACCION_CELDA_SOLIDA

    if not sucias.any() or sucias.mean() > MAX_PROPORCION_NO_PIXEL:
        return img_celdas

    # Celdas dudosas pegadas a celdas claramente sucias (bordes del sello)
    vecinas_sucias = cv2.filter2D(
        sucias.astype(np.float32), -1,
        np.ones((3, 3), dtype=np.float32),
        borderType=cv2.BORDER_CONSTANT
    ) - sucias.astype(np.float32)

    dudosas = (
        (fracciones >= FRACCION_CELDA_SOLIDA) &
        (fracciones < FRACCION_CELDA_DUDOSA) &
        (vecinas_sucias >= 2)
    )

    marcadas = sucias | dudosas

    total, etiquetas = cv2.connectedComponents(
        marcadas.astype(np.uint8), connectivity=8
    )

    resultado = img_celdas.copy()
    alto, ancho = marcadas.shape

    for etiqueta in range(1, total):
        grupo = etiquetas == etiqueta

        if int(grupo.sum()) >= TAMANO_MINIMO_SELLO:
            resultado[grupo] = 255
            continue

        # Marca pequeña: se recupera el color con las vecinas sin marcar
        for y, x in np.argwhere(grupo):
            vecinos = []

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx

                    if (dy or dx) and 0 <= ny < alto and 0 <= nx < ancho \
                            and not marcadas[ny, nx]:
                        vecinos.append(img_celdas[ny, nx])

            if len(vecinos) < 2:
                continue

            vecinos = np.array(vecinos, dtype=np.int32)

            # De los colores de las vecinas, se elige el que más respalda lo
            # que sí se ve de la propia celda (fuera del texto superpuesto).
            x1, x2 = lineas_x[x], lineas_x[x + 1]
            y1, y2 = lineas_y[y], lineas_y[y + 1]
            interior = img_rgb[
                y1 + int((y2 - y1) * 0.18):y2 - int((y2 - y1) * 0.18),
                x1 + int((x2 - x1) * 0.18):x2 - int((x2 - x1) * 0.18)
            ].reshape(-1, 3).astype(np.int32)

            mejor_color = None
            mejor_apoyo = 0

            if len(interior):
                for candidato in np.unique(vecinos, axis=0):
                    apoyo = int(np.sum(
                        np.abs(interior - candidato).max(axis=1) <= 28
                    ))

                    if apoyo > mejor_apoyo:
                        mejor_apoyo = apoyo
                        mejor_color = candidato

            if mejor_color is not None and mejor_apoyo >= 0.15 * len(interior):
                resultado[y, x] = mejor_color.astype(np.uint8)
            else:
                resultado[y, x] = np.median(vecinos, axis=0).astype(np.uint8)

    return resultado


def preparar_desde_cuadricula_visible(img_rgb):
    lineas_x, lineas_y = detectar_lineas_cuadricula(img_rgb)

    if not lineas_son_cuadricula(lineas_x):
        return None, None

    if not lineas_son_cuadricula(lineas_y):
        return None, None

    lineas_x, lineas_y = saltar_numeracion_externa(
        img_rgb,
        lineas_x,
        lineas_y
    )

    if not lineas_son_cuadricula(lineas_x):
        return None, None

    if not lineas_son_cuadricula(lineas_y):
        return None, None

    celdas_x = len(lineas_x) - 1
    celdas_y = len(lineas_y) - 1

    if celdas_x <= 0 or celdas_y <= 0:
        return None, None

    img_celdas = np.zeros((celdas_y, celdas_x, 3), dtype=np.uint8)

    for y in range(celdas_y):
        for x in range(celdas_x):
            x1 = lineas_x[x]
            x2 = lineas_x[x + 1]
            y1 = lineas_y[y]
            y2 = lineas_y[y + 1]

            if x2 <= x1 or y2 <= y1:
                continue

            celda = img_rgb[y1:y2, x1:x2]

            alto_c, ancho_c = celda.shape[:2]

            cx1 = int(ancho_c * 0.25)
            cx2 = int(ancho_c * 0.75)
            cy1 = int(alto_c * 0.25)
            cy2 = int(alto_c * 0.75)

            centro = celda[cy1:cy2, cx1:cx2]

            if centro.size == 0:
                centro = celda

            color = np.median(
                centro.reshape(-1, 3),
                axis=0
            ).astype(np.uint8)

            img_celdas[y, x] = color

    # Sellos de agua y texto superpuesto: no son píxeles de la malla
    img_celdas = limpiar_celdas_no_pixel(
        img_rgb,
        lineas_x,
        lineas_y,
        img_celdas
    )

    mascara_exterior = obtener_mascara_por_borde_cerrado(img_celdas)

    mascara_exterior = reforzar_contornos_oscuros_conectados(
        img_celdas,
        mascara_exterior
    )

    mascara_exterior = eliminar_componentes_externos_leyenda(
        mascara_exterior
    )

    img_celdas, mascara_exterior = recortar_celdas_por_contenido(
        img_celdas,
        mascara_exterior
    )

    return img_celdas, mascara_exterior


# =========================================================
# FALLBACK PARA PIXEL ART SIN CUADRÍCULA
# =========================================================
def obtener_transiciones_por_eje(img_rgb, eje="x"):
    img = img_rgb.astype(np.float32)

    if eje == "x":
        diferencias = np.mean(
            np.abs(img[:, 1:] - img[:, :-1]),
            axis=(0, 2)
        )
    else:
        diferencias = np.mean(
            np.abs(img[1:, :] - img[:-1, :]),
            axis=(1, 2)
        )

    if len(diferencias) == 0:
        return []

    umbral = max(10, np.percentile(diferencias, 90))
    indices = np.where(diferencias >= umbral)[0]

    if len(indices) == 0:
        return []

    grupos = []
    grupo = [indices[0]]

    for i in indices[1:]:
        if i <= grupo[-1] + 2:
            grupo.append(i)
        else:
            grupos.append(grupo)
            grupo = [i]

    grupos.append(grupo)

    return [int(np.mean(g)) for g in grupos]


def estimar_paso_desde_transiciones(posiciones, longitud):
    if not posiciones or len(posiciones) < 2:
        return None

    diferencias = np.diff(sorted(posiciones))

    diferencias = diferencias[
        (diferencias >= MIN_PASO_FALLBACK) &
        (diferencias <= 80)
    ]

    if len(diferencias) == 0:
        return None

    return int(round(np.median(diferencias)))


def estimar_tamano_pixel(img_rgb):
    alto, ancho = img_rgb.shape[:2]

    transiciones_x = obtener_transiciones_por_eje(img_rgb, eje="x")
    transiciones_y = obtener_transiciones_por_eje(img_rgb, eje="y")

    paso_x = estimar_paso_desde_transiciones(transiciones_x, ancho)
    paso_y = estimar_paso_desde_transiciones(transiciones_y, alto)

    pasos = []

    if paso_x is not None:
        pasos.append(paso_x)

    if paso_y is not None:
        pasos.append(paso_y)

    if not pasos:
        return max(MIN_PASO_FALLBACK, int(round(max(ancho, alto) / 35)))

    paso = int(round(np.median(pasos)))

    return max(MIN_PASO_FALLBACK, paso)


def _bordes_exactos_pixel_art(img_rgb, umbral_cambio=12, max_lado_sin_escala=128):
    """
    Bordes de celda para pixel art "limpio" (sin ruido de compresión).

    En una imagen ampliada por vecino más cercano (PNG de 8x8 llevado a
    216x216, por ejemplo) todos los cambios de color caen en múltiplos del
    tamaño del píxel. Ese tamaño es el máximo común divisor de las
    distancias entre cambios y se obtiene sin estimaciones.

    También cubre las imágenes diminutas donde cada píxel ya es una cuenta
    (8x8, 16x16...). Si hay ruido (JPEG), el cálculo da tamaño 1 en una imagen
    grande y se descarta: ahí sigue el método estadístico.
    """
    from math import gcd
    from functools import reduce

    alto, ancho = img_rgb.shape[:2]
    img = img_rgb.astype(np.int16)

    ejes = []

    for eje, longitud in (("x", ancho), ("y", alto)):
        diff = np.abs(np.diff(img, axis=1 if eje == "x" else 0)).max(axis=2)
        cambios = (diff > umbral_cambio).sum(axis=0 if eje == "x" else 1)
        posiciones = np.where(cambios > 0)[0] + 1

        if len(posiciones) < 3:
            return None

        paso = int(reduce(gcd, [int(v) for v in np.diff(posiciones)]))

        if paso < 1:
            return None

        if paso == 1 and max(ancho, alto) > max_lado_sin_escala:
            return None

        if paso >= 2 and longitud / paso < 4:
            return None

        fase = int(posiciones[0] % paso)

        bordes = [fase + paso * k for k in range((longitud - fase) // paso + 1)]

        if not bordes:
            return None

        if bordes[0] >= 0.5 * paso:
            bordes = [0] + bordes

        if longitud - bordes[-1] >= 0.5 * paso:
            bordes = bordes + [longitud]

        if len(bordes) < 3:
            return None

        ejes.append((bordes, paso))

    (bordes_x, paso_x), (bordes_y, paso_y) = ejes

    if paso_x != paso_y:
        return None

    return (
        np.array(bordes_x, dtype=np.float64),
        np.array(bordes_y, dtype=np.float64)
    )


def calcular_bordes_pixel_art(img_rgb):
    """
    Calcula los bordes de las celdas de un pixel art sin malla con paso
    DECIMAL.

    Un paso entero (23 px) acumula error cuando el pixel real mide 23.4 px:
    al llegar al final las celdas quedan corridas, se muestrean mezclas de
    dos píxeles (tonos que cambian) y aparecen filas/columnas inexistentes.
    Aquí el paso y el desfase salen de un ajuste sobre todas las
    transiciones de color de la imagen.

    Devuelve (bordes_x, bordes_y) o None si no hay una rejilla clara.
    """
    alto, ancho = img_rgb.shape[:2]

    # Pixel art limpio (ampliación exacta o imagen diminuta): bordes exactos.
    exactos = _bordes_exactos_pixel_art(img_rgb)

    if exactos is not None:
        return exactos

    ejes = []

    for eje, longitud in (("x", ancho), ("y", alto)):
        transiciones = obtener_transiciones_por_eje(img_rgb, eje=eje)
        bordes_obs = [t + 1 for t in transiciones]

        ajuste = _ajustar_cadena_regular(bordes_obs, min_lineas=4)

        if ajuste is None:
            return None

        a, b, _, _ = ajuste

        if b < MIN_PASO_FALLBACK:
            return None

        k_ini = int(np.floor((0 - a) / b)) - 1
        k_fin = int(np.ceil((longitud - a) / b)) + 1

        inicios = []
        fines = []

        for k in range(k_ini, k_fin):
            e0 = a + k * b
            e1 = a + (k + 1) * b

            c0 = max(0.0, e0)
            c1 = min(float(longitud), e1)

            # Las celdas cortadas por el borde de la imagen solo cuentan
            # si conservan al menos la mitad de su tamaño.
            if c1 - c0 >= 0.5 * b:
                inicios.append(c0)
                fines.append(c1)

        if len(inicios) < 2:
            return None

        bordes = inicios + [fines[-1]]
        ejes.append((bordes, b))

    (bordes_x, paso_x), (bordes_y, paso_y) = ejes

    # Los píxeles son cuadrados: si los pasos difieren mucho, el ajuste
    # no es confiable.
    if abs(paso_x - paso_y) / max(paso_x, paso_y) > 0.25:
        return None

    return (
        np.array(bordes_x, dtype=np.float64),
        np.array(bordes_y, dtype=np.float64)
    )


def convertir_pixel_art_a_celdas(img_rgb, mascara_exterior):
    alto, ancho = img_rgb.shape[:2]

    paso = estimar_tamano_pixel(img_rgb)

    celdas_x = max(1, int(np.ceil(ancho / paso)))
    celdas_y = max(1, int(np.ceil(alto / paso)))

    if max(celdas_x, celdas_y) > MAX_CELDAS_FALLBACK:
        paso = int(np.ceil(max(ancho, alto) / MAX_CELDAS_FALLBACK))
        paso = max(paso, MIN_PASO_FALLBACK)

        celdas_x = max(1, int(np.ceil(ancho / paso)))
        celdas_y = max(1, int(np.ceil(alto / paso)))

    # Rejilla con paso decimal ajustada a las transiciones reales.
    bordes_ajustados = calcular_bordes_pixel_art(img_rgb)

    if bordes_ajustados is not None:
        celdas_x = len(bordes_ajustados[0]) - 1
        celdas_y = len(bordes_ajustados[1]) - 1

    img_celdas = np.zeros((celdas_y, celdas_x, 3), dtype=np.uint8)
    mascara_celdas = np.ones((celdas_y, celdas_x), dtype=np.uint8)

    if bordes_ajustados is not None:
        bordes_x, bordes_y = bordes_ajustados
    else:
        bordes_x = np.arange(0, celdas_x + 1) * paso
        bordes_y = np.arange(0, celdas_y + 1) * paso

        bordes_x[-1] = ancho
        bordes_y[-1] = alto

    for y in range(celdas_y):
        for x in range(celdas_x):
            x1 = int(round(bordes_x[x]))
            x2 = int(round(bordes_x[x + 1]))
            y1 = int(round(bordes_y[y]))
            y2 = int(round(bordes_y[y + 1]))

            if x2 <= x1 or y2 <= y1:
                continue

            bloque = img_rgb[y1:y2, x1:x2]
            bloque_mascara = mascara_exterior[y1:y2, x1:x2]

            alto_b, ancho_b = bloque.shape[:2]

            cx1 = int(ancho_b * 0.25)
            cx2 = int(ancho_b * 0.75)
            cy1 = int(alto_b * 0.25)
            cy2 = int(alto_b * 0.75)

            centro = bloque[cy1:cy2, cx1:cx2]

            if centro.size == 0:
                centro = bloque

            img_celdas[y, x] = np.median(
                centro.reshape(-1, 3),
                axis=0
            ).astype(np.uint8)

            centro_mascara = bloque_mascara[cy1:cy2, cx1:cx2]

            if centro_mascara.size == 0:
                centro_mascara = bloque_mascara

            # Si la máscara original indica que la mayoría del centro
            # pertenece al sprite, la marcamos como figura por ahora.
            if np.mean(centro_mascara) < 0.60:
                mascara_celdas[y, x] = 0

    mascara_color = obtener_mascara_por_borde_cerrado(img_celdas)

    # El fondo conectado al borde tiene prioridad.
    # Esto elimina fondos blancos, azules o de otro color que antes quedaban
    # como parte del sprite.
    #
    # Aun así, si un color igual al fondo está dentro del sprite pero NO está
    # conectado al borde, se conserva correctamente.
    mascara_celdas = np.where(
        mascara_color == 1,
        1,
        mascara_celdas
    ).astype(np.uint8)

    # Recupera bordes o piezas oscuras del sprite que fueron borradas
    # cuando el fondo también era negro.
    mascara_celdas = reforzar_contornos_oscuros_conectados(
        img_celdas,
        mascara_celdas
    )

    mascara_celdas = eliminar_componentes_externos_leyenda(
        mascara_celdas
    )

    img_celdas, mascara_celdas = recortar_celdas_por_contenido(
        img_celdas,
        mascara_celdas
    )

    return img_celdas, mascara_celdas


# =========================================================
# FUNCIÓN PRINCIPAL
# =========================================================
def preparar_imagen_pixelada_con_malla(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    img_celdas, mascara_celdas = preparar_desde_cuadricula_visible(img_rgb)

    if img_celdas is not None and mascara_celdas is not None:
        return img_celdas, mascara_celdas

    mascara_exterior = detectar_mascara_exterior(
        img_rgb,
        tolerancia=75
    )

    img_rgb, mascara_exterior = recortar_por_figura(
        img_rgb,
        mascara_exterior
    )

    img_celdas, mascara_celdas = convertir_pixel_art_a_celdas(
        img_rgb,
        mascara_exterior
    )

    return img_celdas, mascara_celdas