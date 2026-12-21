[app]
title = ZeriBeads Maker
package.name = zeribeadsmaker
package.domain = org.zeribeads

source.dir = .
source.include_exts = py,png,jpg,json,gpl,ttf
source.include_patterns = Tableros/*.json
source.exclude_dirs = bin, .buildozer, .github, __pycache__

version = 0.1.0

# Sin OpenCV: todo corre con numpy + Pillow (cv2_shim.py reemplaza lo que se usaba)
requirements = python3,kivy==2.3.0,numpy,pillow,pyjnius,android,androidstorage4kivy

icon.filename = %(source.dir)s/ZeriBeads_maker.png
orientation = portrait
fullscreen = 0

# Escribir en la galería solo hace falta en Android 9 o menor (en 10+ se usa MediaStore).
android.permissions = (name=android.permission.WRITE_EXTERNAL_STORAGE;maxSdkVersion=28)

android.api = 33
android.minapi = 24
android.archs = arm64-v8a
android.accept_sdk_license = True
# Se pone en True solo en GitHub Actions (el workflow instala las build-tools 34).
android.skip_update = False
android.allow_backup = True

# Version estable de python-for-android compatible con Python 3.11 + Kivy 2.3.0
# (la mas nueva usa Python 3.14, que Kivy 2.3.0 no soporta).
p4a.branch = v2024.01.21

[buildozer]
log_level = 1
warn_on_root = 1
