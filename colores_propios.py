"""
COLORES PROPIOS - ZeriBeads Maker
=================================
Colores integrados desde el inicio (ya no se crean colores nuevos).

Cada línea tiene el formato  CÓDIGO#RRGGBB  (por ejemplo A1#F9F0CD).
Las series se identifican por la letra del código (A, B, C ...). Al
mostrarlas, cada serie empieza en una fila nueva: sus colores nunca
continúan en la fila de la serie anterior.
"""

import colorsys
import re

import numpy as np

COLORES_PROPIOS_TEXTO = """
A1#F9F0CD
A2#FBFBD4
A3#FAFC9F
A4#FFE953
A5#F4D738
A6#FDAD49
A7#FF7C2F
A8#EACA49
A9#FF995A
A10#FF9D55
A11#FFDD99
A12#FCB58F
A13#FFBB59
A14#FF6D40
A15#FDFF44
A16#FEF9AE
A17#FFE36E
A18#FECF98
A19#FD7B72
A20#EFCD67
A21#FFE395
A22#FFF3A4
A23#F3D5BF
A24#FBF8C9
A25#FFD67D
A26#FFBB27

B1#E6EE32
B2#5BE419
B3#7CEE9D
B4#1EF942
B5#00BD35
B6#5AE8BA
B7#03AC88
B8#029D26
B9#26523A
B10#95D3C2
B11#5D722A
B12#156F40
B13#D9F794
B14#ADE945
B15#2E5132
B16#C6ED9C
B17#9BB13A
B18#E6EE49
B19#25B88C
B20#C2F0CC
B21#146A6B
B22#0B3C43
B23#303921
B24#EEFCA5
B25#4E846D
B26#8C7A36
B27#D1DCC1
B28#9EE5B9
B29#C5E254
B30#ECFBD0
B31#C4E6B5
B32#9BAB5A

C1#E8FFE7
C2#BCF9F6
C3#A0E2FB
C4#42CCFF
C5#01ACEB
C6#50A9F0
C7#0188D3
C8#1054C0
C9#314BCA
C10#3EBCE2
C11#03B9B9
C12#1C334D
C13#CDE8FF
C14#D5FDFF
C15#23C4C6
C16#1757A8
C17#50D3EC
C18#1C3344
C19#1787A2
C20#0082BE
C21#BEDDFF
C22#67B4BE
C23#C2DCEB
C24#7DC4FF
C25#A9E5E5
C26#2F99B3
C27#EBF5FC
C28#BBCFED
C29#4B5BA3

D1#AEB4F2
D2#858EDD
D3#3054AF
D4#182A84
D5#B843C5
D6#AC7BDE
D7#6E399A
D8#E2D3FF
D9#D5B9F8
D10#361B50
D11#B9BAE1
D12#DE9AD4
D13#B90295
D14#8B279B
D15#2F1F90
D16#E2E1EE
D17#C4D4F6
D18#A45EC7
D19#D8C3D7
D20#9C32B2
D21#9A009B
D22#333995
D23#EADAFC
D24#7786E5
D25#484FC7
D26#E9C3F6

E1#FDD3CC
E2#FECDDF
E3#FF97C3
E4#E8649E
E5#F551A2
E6#FF346B
E7#C63578
E8#FFDBE9
E9#E970CC
E10#D33893
E11#FCDDD2
E12#FFA1C5
E13#B6006D
E14#FFD1BA
E15#F2CFD0
E16#FFECDE
E17#FFE2EA
E18#FFC9D6
E19#FFD2E7
E20#D8C7D1
E21#BD9DA1
E22#CC78A7
E23#937A8D
E24#F6E4F9

F1#FD957B
F2#FC3D45
F3#F74941
F4#FC283C
F5#D80127
F6#B0443D
F7#971937
F8#BC0127
F9#E2677A
F10#A74D22
F11#6F201F
F12#FD4D6A
F13#DD422F
F14#FFA9AD
F15#C80020
F16#FFD9C8
F17#F79B71
F18#D37C46
F19#C1444A
F20#CD9391
F21#F4B1B4
F22#FFD0CB
F23#F57E66
F24#FCC1C4
F25#E54B4F

G1#FFE2CE
G2#FFCAAA
G3#F4C3A5
G4#E1B383
G5#ED9435
G6#F59734
G7#9D5B3E
G8#592A21
G9#E6B483
G10#C88135
G11#E0C593
G12#EBBB83
G13#B7714A
G14#8D614C
G15#FCF9E0
G16#F2D9BA
G17#56403C
G18#FFE4CC
G19#E1943A
G20#A94023
G21#CB8E77

H1#E2E2E2
H2#FFFFFF
H3#B3B3B3
H4#868686
H5#474747
H6#2C2C2C
H7#000000
H8#E7D6DB
H9#E4E7E3
H10#EEE9EA
H11#CECDD5
H12#FFF5ED
H13#F3E1C9
H14#CFD7D3
H15#98A6A8
H16#3B2F23
H17#F1EDED
H18#FFFDF0
H19#F6EFE2
H20#949FA3
H21#F7F3E4
H22#CACAD5
H23#9A9D94

M1#BCC6B8
M2#8AA385
M3#697D80
M4#DACEBE
M5#D0CCAA
M6#B0A782
M7#B4A497
M8#B38281
M9#A58767
M10#C5B1BC
M11#9F7494
M12#644749
M13#D19066
M14#C77361
M15#757D7B
"""

_PATRON_LINEA = re.compile(r"^([A-Za-z]+)(\d+)#([0-9A-Fa-f]{6})$")


def cargar_colores_propios(texto=COLORES_PROPIOS_TEXTO):
    """
    Devuelve la lista de colores propios en el orden en que están escritos,
    con la misma forma de diccionario que usa el editor.
    """
    colores = []

    for linea in texto.splitlines():
        linea = linea.strip()

        if not linea:
            continue

        coincidencia = _PATRON_LINEA.match(linea)

        if coincidencia is None:
            continue

        letra, numero, hexa = coincidencia.groups()
        codigo = f"{letra.upper()}{int(numero)}"
        r, g, b = (int(hexa[i:i + 2], 16) for i in (0, 2, 4))

        colores.append({
            "clave": codigo,
            "nombre": codigo,
            "rgb": (r, g, b),
            "hex": f"#{r:02x}{g:02x}{b:02x}",
            "serie": letra.upper(),
            "propio": True
        })

    return colores


def distribuir_series(colores, desplazamiento=0, columnas=14):
    """
    Reparte los colores en una cuadrícula de `columnas` columnas.

    Cada serie (letra) arranca SIEMPRE en una fila nueva.

    Devuelve (posiciones, letras_filas, total_filas):
      posiciones   {(fila, columna): indice}  (indice = desplazamiento + n)
      letras_filas {fila: letra}              (primera fila de cada serie)
      total_filas  cantidad de filas usadas
    """
    posiciones = {}
    letras_filas = {}

    fila = -1
    columna = columnas
    serie_actual = None

    for n, color in enumerate(colores):
        if color["serie"] != serie_actual:
            serie_actual = color["serie"]
            fila += 1
            columna = 0
            letras_filas[fila] = serie_actual
        elif columna >= columnas:
            fila += 1
            columna = 0

        posiciones[(fila, columna)] = desplazamiento + n
        columna += 1

    return posiciones, letras_filas, fila + 1


def paleta_desde_entradas(entradas):
    """
    Convierte una lista de entradas (clave + rgb) en el diccionario
    {código: array RGB} que usa la detección de colores.
    """
    return {
        entrada["clave"]: np.array(entrada["rgb"], dtype=np.uint8)
        for entrada in entradas
    }


# =====================================================
# ORGANIZACIÓN POR TONALIDAD
# =====================================================
# Orden en que aparecen las familias (cada una empieza en una fila nueva),
# como en la tabla Artkal: primero los neutros y luego el espectro.
FAMILIAS_TONALIDAD = [
    "Neutros", "Rojos", "Naranjas", "Amarillos", "Verdes",
    "Turquesas", "Azules", "Morados", "Rosas"
]


def familia_de_color(rgb):
    """Familia de tonalidad de un color RGB (ver FAMILIAS_TONALIDAD)."""
    r, g, b = (v / 255 for v in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360

    if s < 0.12 or v < 0.18:
        return "Neutros"

    if h >= 345 or h < 15:
        return "Rojos"
    if h < 45:
        return "Naranjas"
    if h < 70:
        return "Amarillos"
    if h < 165:
        return "Verdes"
    if h < 200:
        return "Turquesas"
    if h < 255:
        return "Azules"
    if h < 300:
        return "Morados"

    return "Rosas"


def _claridad(rgb):
    r, g, b = rgb
    return 0.299 * r + 0.587 * g + 0.114 * b


def distribuir_por_tonalidad(elementos, columnas=14):
    """
    Reparte colores por tonalidad en una cuadrícula.

    elementos: lista de (indice, rgb).
    Cada familia de tonalidad empieza en una fila nueva y, dentro de ella,
    los colores van del más claro al más oscuro (como las filas de Artkal).

    Devuelve (posiciones, total_filas) con posiciones {(fila, columna): indice}.
    """
    familias = {nombre: [] for nombre in FAMILIAS_TONALIDAD}

    for indice, rgb in elementos:
        familias[familia_de_color(rgb)].append((indice, rgb))

    posiciones = {}
    fila = 0

    for nombre in FAMILIAS_TONALIDAD:
        grupo = sorted(
            familias[nombre],
            key=lambda e: (-_claridad(e[1]), e[0])
        )

        if not grupo:
            continue

        for n, (indice, _) in enumerate(grupo):
            posiciones[(fila + n // columnas, n % columnas)] = indice

        fila += -(-len(grupo) // columnas)

    return posiciones, fila