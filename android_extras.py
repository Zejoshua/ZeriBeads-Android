"""
Funciones que dependen de Android: elegir imagen, tomar foto, guardar en la
galería y compartir. En el escritorio se usan alternativas simples para poder
probar la app.
"""
import os
import time

from kivy.utils import platform

ES_ANDROID = platform == "android"

_mantener = {}          # evita que Python borre objetos mientras Android los usa


# ------------------------------------------------------------ elegir imagen
def elegir_imagen_android(al_elegir):
    """Abre el selector del sistema; al_elegir(ruta_privada) en el hilo de UI."""
    from kivy.clock import Clock
    from androidstorage4kivy import Chooser, SharedStorage

    def callback(uris):
        if not uris:
            return
        try:
            ruta = SharedStorage().copy_from_shared(uris[0])
        except Exception:
            ruta = None
        Clock.schedule_once(lambda dt: al_elegir(ruta))

    chooser = Chooser(callback)
    _mantener["chooser"] = chooser
    chooser.choose_content("image/*")


# ------------------------------------------------------------ tomar foto
def tomar_foto_android(al_terminar):
    """
    Abre la cámara del sistema. La foto se guarda en Imágenes/ZeriBeads y
    al_terminar(ruta_privada) recibe una copia (o None si se cancela).
    """
    from android import activity, mActivity
    from android.runnable import run_on_ui_thread  # noqa: F401
    from jnius import autoclass, cast
    from kivy.clock import Clock

    Intent = autoclass("android.content.Intent")
    MediaStore = autoclass("android.provider.MediaStore")
    ContentValues = autoclass("android.content.ContentValues")
    Build = autoclass("android.os.Build$VERSION")

    valores = ContentValues()
    valores.put("_display_name", f"zeribeads_{int(time.time())}.jpg")
    valores.put("mime_type", "image/jpeg")
    if Build.SDK_INT >= 29:
        valores.put("relative_path", "Pictures/ZeriBeads")

    uri = mActivity.getContentResolver().insert(
        MediaStore.Images.Media.EXTERNAL_CONTENT_URI, valores
    )

    if uri is None:
        al_terminar(None)
        return

    codigo = 4242

    def resultado(request, result, data):
        if request != codigo:
            return
        activity.unbind(on_activity_result=resultado)
        ruta = None
        if result == -1:        # RESULT_OK
            try:
                from androidstorage4kivy import SharedStorage
                ruta = SharedStorage().copy_from_shared(uri.toString())
            except Exception:
                ruta = None
        Clock.schedule_once(lambda dt: al_terminar(ruta))

    activity.bind(on_activity_result=resultado)

    intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
    intent.putExtra(MediaStore.EXTRA_OUTPUT, cast("android.os.Parcelable", uri))
    mActivity.startActivityForResult(intent, codigo)


# ------------------------------------------------------------ guardar / compartir
def guardar_en_galeria(ruta_privada):
    """Copia el PNG a Imágenes/ZeriBeads. Devuelve un texto de dónde quedó."""
    if ES_ANDROID:
        from androidstorage4kivy import SharedStorage
        SharedStorage().copy_to_shared(ruta_privada)
        return "Galería › Imágenes › ZeriBeads"

    carpeta = os.path.join(os.path.expanduser("~"), "ZeriBeads_patrones")
    os.makedirs(carpeta, exist_ok=True)
    destino = os.path.join(carpeta, os.path.basename(ruta_privada))
    with open(ruta_privada, "rb") as a, open(destino, "wb") as b:
        b.write(a.read())
    return carpeta


def compartir_archivo(ruta_privada):
    if ES_ANDROID:
        from androidstorage4kivy import ShareSheet
        ShareSheet().share_file(ruta_privada)
        return True
    return False
