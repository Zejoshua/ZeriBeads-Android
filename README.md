# ZeriBeads Maker para Android (Fase 1)

Incluye: imagen normal, imagen con malla, foto de la cámara, paletas Artkal y
Colores propios, tableros guardados (solo ver/exportar) y exportar/compartir PNG
con y sin números.

## Cómo obtener el APK (sin instalar nada en tu PC)
1. Crea un repositorio en GitHub (puede ser privado) y sube TODO el contenido
   de esta carpeta (incluida la carpeta oculta `.github`).
2. Entra a la pestaña **Actions** → **Compilar APK** → **Run workflow**.
   La primera vez tarda 20–40 min (descarga el SDK/NDK de Android).
3. Al terminar, abre la ejecución y descarga el artefacto **ZeriBeads-Maker-apk**.
   Dentro está el `.apk`.
4. Pásalo al celular e instálalo (permite "instalar apps de origen desconocido").

## Compilar en tu propia máquina (Linux / WSL2)
    pip install buildozer "cython<3"
    buildozer -v android debug      # el APK queda en bin/

## Probar en la PC antes de compilar
    pip install kivy numpy pillow
    python main.py

## Notas
- OpenCV se reemplazó por `cv2_shim.py` (numpy + Pillow) para poder compilar.
- La foto de cámara se guarda también en Imágenes/ZeriBeads del teléfono.
- Fase 2 (pendiente): editor de patrones, colores propios editables, exportar
  zonas, guardar tableros nuevos.
