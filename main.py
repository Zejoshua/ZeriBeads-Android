"""
ZeriBeads Maker para Android (Kivy) - Fase 1

Genera patrones de cuentas (Artkal) desde una imagen normal, una imagen con
malla o una foto de la cámara, los muestra con zoom y los guarda/comparte.
"""
import os
import threading
import time
import traceback
from datetime import datetime

os.environ.setdefault("KIVY_NO_ARGS", "1")

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, InstructionGroup, PopMatrix, PushMatrix
from kivy.graphics import Rectangle, Scale, Translate
from kivy.graphics.texture import Texture
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.image import Image as KivyImage
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.stencilview import StencilView
from kivy.uix.togglebutton import ToggleButton
from PIL import Image

import android_extras as ae
from dibujador_patron import dibujar_patron
from generador import abrir_imagen_bgr, generar, limitar_tamano
from paletas import paletas_deteccion
from recursos import ruta_recurso
from tableros_lectura import construir_datos_patron, leer_tablero, listar_tableros

CELDA = 24
TAM_MIN, TAM_MAX, TAM_PASO = 50, 200, 2

FONDO = (0.933, 0.949, 0.969, 1)
AZUL = (0.145, 0.388, 0.922, 1)
GRIS = (0.278, 0.333, 0.412, 1)
VERDE = (0.086, 0.639, 0.290, 1)
ROJO = (0.863, 0.149, 0.149, 1)
TEXTO = (0.059, 0.090, 0.165, 1)
TEXTO_SUAVE = (0.392, 0.455, 0.545, 1)
BLANCO = (1, 1, 1, 1)


# =====================================================================
# Widgets básicos
# =====================================================================
def boton(texto, color=AZUL, alto=56, **kw):
    return Button(
        text=texto, size_hint_y=None, height=dp(alto), font_size=sp(16),
        background_normal="", background_color=color, color=BLANCO, **kw
    )


def etiqueta(texto, tam=16, color=TEXTO, alto=None, **kw):
    lab = Label(
        text=texto, font_size=sp(tam), color=color, halign="center",
        valign="middle", **kw
    )
    lab.bind(size=lambda w, s: setattr(w, "text_size", (s[0], None)))
    if alto:
        lab.size_hint_y = None
        lab.height = dp(alto)
    return lab


def aviso(titulo, mensaje, color=AZUL):
    caja = BoxLayout(orientation="vertical", padding=dp(12), spacing=dp(12))
    lab = etiqueta(mensaje, 15, TEXTO)
    caja.add_widget(lab)
    b = boton("Aceptar", color, 48)
    caja.add_widget(b)
    pop = Popup(
        title=titulo, content=caja, size_hint=(0.9, None), height=dp(280),
        auto_dismiss=True
    )
    b.bind(on_release=pop.dismiss)
    pop.open()
    return pop


def texturas_en_mosaico(arr, lado=2048):
    """Parte la imagen en baldosas para no pasar el límite de textura de la GPU."""
    alto, ancho = arr.shape[:2]
    baldosas = []
    for ty in range(0, alto, lado):
        for tx in range(0, ancho, lado):
            trozo = arr[ty:ty + lado, tx:tx + lado]
            th, tw = trozo.shape[:2]
            tex = Texture.create(size=(tw, th), colorfmt="rgb")
            tex.blit_buffer(
                np.ascontiguousarray(trozo[::-1]).tobytes(),
                colorfmt="rgb", bufferfmt="ubyte"
            )
            tex.mag_filter = "nearest"
            tex.min_filter = "linear"
            baldosas.append((tex, tx, alto - ty - th, tw, th))
    return baldosas


class Visor(StencilView):
    """Imagen grande con arrastre (1 dedo) y zoom de pellizco (2 dedos)."""

    ESC_MIN = 0.02
    ESC_MAX = 16.0

    def __init__(self, **kw):
        super().__init__(**kw)
        self.ancho_img = 0
        self.alto_img = 0
        self.escala = 1.0
        self.ox = 0.0
        self.oy = 0.0
        self._toques = {}

        with self.canvas:
            PushMatrix()
            self._trans = Translate(0, 0)
            self._esc = Scale(1, 1, 1)
            self._grupo = InstructionGroup()
            PopMatrix()

        self.bind(size=lambda *a: self.ajustar(), pos=lambda *a: self._aplicar())

    # ---- contenido
    def poner(self, arr):
        self._grupo.clear()
        self._grupo.add(Color(1, 1, 1, 1))
        for tex, x, y, w, h in texturas_en_mosaico(arr):
            self._grupo.add(Rectangle(texture=tex, pos=(x, y), size=(w, h)))
        self.alto_img, self.ancho_img = arr.shape[:2]
        self._reconstruir_grupo()
        self.ajustar()

    def _reconstruir_grupo(self):
        # El grupo debe ir dentro del par Push/Pop: se recrea en ese orden.
        self.canvas.clear()
        with self.canvas:
            PushMatrix()
            self._trans = Translate(self.ox, self.oy)
            self._esc = Scale(self.escala, self.escala, 1)
            self.canvas.add(self._grupo)
            PopMatrix()

    # ---- vista
    def ajustar(self):
        if not self.ancho_img or self.width <= 0:
            return
        self.escala = min(
            self.width / self.ancho_img, self.height / self.alto_img
        ) * 0.98
        self.ox = self.x + (self.width - self.ancho_img * self.escala) / 2
        self.oy = self.y + (self.height - self.alto_img * self.escala) / 2
        self._aplicar()

    def _aplicar(self):
        self._trans.xy = (self.ox, self.oy)
        self._esc.xyz = (self.escala, self.escala, 1)

    def zoom(self, factor, centro=None):
        if not self.ancho_img:
            return
        cx, cy = centro if centro else self.center
        nueva = min(max(self.escala * factor, self.ESC_MIN), self.ESC_MAX)
        factor = nueva / self.escala
        self.ox = cx - (cx - self.ox) * factor
        self.oy = cy - (cy - self.oy) * factor
        self.escala = nueva
        self._aplicar()

    # ---- gestos
    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)

        if touch.is_mouse_scrolling:
            self.zoom(1.2 if touch.button == "scrolldown" else 1 / 1.2, touch.pos)
            return True

        touch.grab(self)
        self._toques[touch.uid] = touch.pos
        return True

    def on_touch_move(self, touch):
        if touch.grab_current is not self or touch.uid not in self._toques:
            return super().on_touch_move(touch)

        antes = dict(self._toques)
        self._toques[touch.uid] = touch.pos

        if len(self._toques) == 1:
            ax, ay = antes[touch.uid]
            self.ox += touch.x - ax
            self.oy += touch.y - ay
            self._aplicar()
        elif len(self._toques) >= 2:
            ids = list(self._toques)[:2]
            a0, a1 = np.array(antes[ids[0]]), np.array(antes[ids[1]])
            n0, n1 = np.array(self._toques[ids[0]]), np.array(self._toques[ids[1]])
            d_antes = max(np.linalg.norm(a1 - a0), 1.0)
            d_ahora = np.linalg.norm(n1 - n0)
            medio_antes = (a0 + a1) / 2
            medio_ahora = (n0 + n1) / 2
            nueva = min(max(self.escala * d_ahora / d_antes, self.ESC_MIN), self.ESC_MAX)
            punto = (medio_antes - np.array([self.ox, self.oy])) / self.escala
            self.escala = nueva
            self.ox, self.oy = (medio_ahora - punto * nueva).tolist()
            self._aplicar()
        return True

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            self._toques.pop(touch.uid, None)
            return True
        return super().on_touch_up(touch)


# =====================================================================
# Pantallas (cada una es un BoxLayout que se coloca en la ventana)
# =====================================================================
class Pantalla(BoxLayout):
    def __init__(self, app, **kw):
        super().__init__(orientation="vertical", **kw)
        self.app = app
        from kivy.graphics import Rectangle as R
        with self.canvas.before:
            Color(*FONDO)
            self._fondo = R(pos=self.pos, size=self.size)
        self.bind(
            pos=lambda w, v: setattr(self._fondo, "pos", v),
            size=lambda w, v: setattr(self._fondo, "size", v)
        )

    def al_volver(self):
        """Se llama con el botón 'atrás' de Android."""
        self.app.mostrar("inicio")


class PantallaInicio(Pantalla):
    def __init__(self, app, **kw):
        super().__init__(app, padding=dp(20), spacing=dp(12), **kw)
        logo = ruta_recurso("ZeriBeads_maker_logo.png")
        if os.path.exists(logo):
            self.add_widget(KivyImage(source=logo, size_hint_y=0.35))
        self.add_widget(etiqueta("ZeriBeads Maker", 26, TEXTO, 44))
        self.add_widget(etiqueta(
            "Convierte una imagen en un patrón de cuentas Artkal.",
            14, TEXTO_SUAVE, 40
        ))
        for texto, color, accion in [
            ("Imagen normal", AZUL, lambda: app.empezar("normal")),
            ("Imagen con malla", AZUL, lambda: app.empezar("malla")),
            ("Tomar foto", AZUL, lambda: app.empezar("foto")),
            ("Mis tableros", GRIS, lambda: app.mostrar_tableros()),
        ]:
            b = boton(texto, color, 60)
            b.bind(on_release=lambda w, a=accion: a())
            self.add_widget(b)
        self.add_widget(BoxLayout())


class PantallaOpciones(Pantalla):
    def __init__(self, app, **kw):
        super().__init__(app, padding=dp(20), spacing=dp(12), **kw)
        self.modo = "normal"
        self.ancho = TAM_MIN
        self.alto = TAM_MIN
        self.paleta = "artkal"

        self.titulo = etiqueta("", 22, TEXTO, 40)
        self.add_widget(self.titulo)
        self.add_widget(etiqueta("Paleta de colores", 16, TEXTO_SUAVE, 28))

        fila = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(8))
        self.t_artkal = ToggleButton(
            text="Artkal", group="paleta", state="down", font_size=sp(16),
            allow_no_selection=False
        )
        self.t_propios = ToggleButton(
            text="Colores propios", group="paleta", font_size=sp(16),
            allow_no_selection=False
        )
        self.t_artkal.bind(on_press=lambda *a: setattr(self, "paleta", "artkal"))
        self.t_propios.bind(on_press=lambda *a: setattr(self, "paleta", "propios"))
        fila.add_widget(self.t_artkal)
        fila.add_widget(self.t_propios)
        self.add_widget(fila)

        self.caja_tamano = BoxLayout(orientation="vertical", spacing=dp(8), size_hint_y=None)
        self.caja_tamano.bind(minimum_height=self.caja_tamano.setter("height"))
        self.caja_tamano.add_widget(etiqueta("Tamaño del patrón (cuentas)", 16, TEXTO_SUAVE, 28))
        self.lab_ancho = self._fila_paso("Ancho", "ancho")
        self.lab_alto = self._fila_paso("Alto", "alto")
        self.caja_tamano.add_widget(etiqueta(
            f"Mínimo {TAM_MIN} x {TAM_MIN}  •  máximo {TAM_MAX}  •  de {TAM_PASO} en {TAM_PASO}",
            13, TEXTO_SUAVE, 24
        ))
        self.add_widget(self.caja_tamano)

        self.add_widget(BoxLayout())
        b = boton("Generar patrón", VERDE, 60)
        b.bind(on_release=lambda *a: self.app.generar_desde_opciones())
        self.add_widget(b)
        v = boton("Cancelar", GRIS, 48)
        v.bind(on_release=lambda *a: self.app.mostrar("inicio"))
        self.add_widget(v)

    def _fila_paso(self, nombre, atributo):
        fila = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(8))
        fila.add_widget(etiqueta(nombre, 16, TEXTO, size_hint_x=0.3))
        menos = boton("−", GRIS, 52, size_hint_x=0.2)
        valor = etiqueta(str(getattr(self, atributo)), 20, TEXTO, size_hint_x=0.3)
        mas = boton("+", GRIS, 52, size_hint_x=0.2)

        def cambiar(delta):
            nuevo = min(max(getattr(self, atributo) + delta, TAM_MIN), TAM_MAX)
            setattr(self, atributo, nuevo)
            valor.text = str(nuevo)

        menos.bind(on_release=lambda *a: cambiar(-TAM_PASO))
        mas.bind(on_release=lambda *a: cambiar(TAM_PASO))
        for w in (menos, valor, mas):
            fila.add_widget(w)
        self.caja_tamano.add_widget(fila)
        return valor

    def configurar(self, modo):
        self.modo = modo
        nombres = {
            "normal": "Imagen normal",
            "malla": "Imagen con malla",
            "foto": "Foto de la cámara",
        }
        self.titulo.text = nombres[modo]
        self.caja_tamano.opacity = 0 if modo == "malla" else 1
        self.caja_tamano.disabled = modo == "malla"


class PantallaResultado(Pantalla):
    def __init__(self, app, **kw):
        super().__init__(app, padding=dp(6), spacing=dp(6), **kw)
        self.resumen = etiqueta("", 14, TEXTO_SUAVE, 30)
        self.add_widget(self.resumen)

        self.visor = Visor()
        self.add_widget(self.visor)

        zoom = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(6))
        for texto, accion in [
            ("Zoom −", lambda: self.visor.zoom(1 / 1.3)),
            ("Ajustar", lambda: self.visor.ajustar()),
            ("Zoom +", lambda: self.visor.zoom(1.3)),
        ]:
            b = boton(texto, GRIS, 44)
            b.bind(on_release=lambda w, a=accion: a())
            zoom.add_widget(b)
        self.add_widget(zoom)

        fila = BoxLayout(size_hint_y=None, height=dp(56), spacing=dp(6))
        self.b_numeros = boton("Ocultar números", GRIS, 56)
        self.b_numeros.bind(on_release=lambda *a: self.alternar_numeros())
        b_guardar = boton("Guardar", VERDE, 56)
        b_guardar.bind(on_release=lambda *a: self.pedir_guardado())
        b_compartir = boton("Compartir", AZUL, 56)
        b_compartir.bind(on_release=lambda *a: self.compartir())
        for w in (self.b_numeros, b_guardar, b_compartir):
            fila.add_widget(w)
        self.add_widget(fila)

        b_inicio = boton("Volver al inicio", GRIS, 44)
        b_inicio.bind(on_release=lambda *a: self.app.mostrar("inicio"))
        self.add_widget(b_inicio)

        self.con_numeros = None
        self.sin_numeros = None
        self.mostrando_numeros = True
        self.prefijo = "patron"

    def mostrar(self, con_numeros, sin_numeros, resumen, prefijo):
        self.con_numeros = con_numeros
        self.sin_numeros = sin_numeros
        self.mostrando_numeros = True
        self.prefijo = prefijo
        self.resumen.text = resumen
        self.b_numeros.text = "Ocultar números"
        self.visor.poner(con_numeros)

    def alternar_numeros(self):
        if self.con_numeros is None:
            return
        self.mostrando_numeros = not self.mostrando_numeros
        self.b_numeros.text = (
            "Ocultar números" if self.mostrando_numeros else "Mostrar números"
        )
        self.visor.poner(
            self.con_numeros if self.mostrando_numeros else self.sin_numeros
        )

    def _guardar_png(self, arr, sufijo):
        carpeta = os.path.join(self.app.user_data_dir, "exportados")
        os.makedirs(carpeta, exist_ok=True)
        marca = datetime.now().strftime("%Y%m%d_%H%M%S")
        ruta = os.path.join(carpeta, f"{self.prefijo}_{marca}_{sufijo}.png")
        Image.fromarray(arr).save(ruta, format="PNG")
        return ruta

    def pedir_guardado(self):
        if self.con_numeros is None:
            return
        caja = BoxLayout(orientation="vertical", padding=dp(12), spacing=dp(10))
        caja.add_widget(etiqueta(
            "Puedes guardar la imagen con números, sin números o ambas versiones.",
            14, TEXTO
        ))
        pop = Popup(
            title="¿Cómo quieres guardar el patrón?", content=caja,
            size_hint=(0.92, None), height=dp(360)
        )

        def elegir(cual):
            pop.dismiss()
            self.guardar(cual)

        for texto, cual in [
            ("Guardar con números", "con"),
            ("Guardar sin números", "sin"),
            ("Guardar ambas", "ambas"),
        ]:
            b = boton(texto, AZUL, 52)
            b.bind(on_release=lambda w, c=cual: elegir(c))
            caja.add_widget(b)
        c = boton("Cancelar", GRIS, 44)
        c.bind(on_release=pop.dismiss)
        caja.add_widget(c)
        pop.open()

    def guardar(self, cual):
        try:
            donde = None
            if cual in ("con", "ambas"):
                donde = ae.guardar_en_galeria(self._guardar_png(self.con_numeros, "con_numeros"))
            if cual in ("sin", "ambas"):
                donde = ae.guardar_en_galeria(self._guardar_png(self.sin_numeros, "sin_numeros"))
            aviso("Guardado", f"El patrón se guardó en:\n{donde}", VERDE)
        except Exception as error:
            traceback.print_exc()
            aviso("No se pudo guardar", str(error), ROJO)

    def compartir(self):
        if self.con_numeros is None:
            return
        try:
            arr = self.con_numeros if self.mostrando_numeros else self.sin_numeros
            sufijo = "con_numeros" if self.mostrando_numeros else "sin_numeros"
            ruta = self._guardar_png(arr, sufijo)
            if not ae.compartir_archivo(ruta):
                aviso("Compartir", f"Solo está disponible en Android.\nArchivo: {ruta}")
        except Exception as error:
            traceback.print_exc()
            aviso("No se pudo compartir", str(error), ROJO)


class PantallaTableros(Pantalla):
    def __init__(self, app, **kw):
        super().__init__(app, padding=dp(12), spacing=dp(8), **kw)
        self.add_widget(etiqueta("Mis tableros", 22, TEXTO, 40))
        self.scroll = ScrollView()
        self.lista = BoxLayout(orientation="vertical", spacing=dp(6), size_hint_y=None)
        self.lista.bind(minimum_height=self.lista.setter("height"))
        self.scroll.add_widget(self.lista)
        self.add_widget(self.scroll)
        b = boton("Volver", GRIS, 48)
        b.bind(on_release=lambda *a: app.mostrar("inicio"))
        self.add_widget(b)

    def cargar(self):
        self.lista.clear_widgets()
        carpeta_usuario = os.path.join(self.app.user_data_dir, "Tableros")
        tableros = listar_tableros(carpeta_usuario)

        if not tableros:
            self.lista.add_widget(etiqueta("No hay tableros guardados.", 15, TEXTO_SUAVE, 50))
            return

        for nombre, ancho, alto, ruta in tableros:
            b = boton(f"{nombre}   ·   {ancho} x {alto}", BLANCO, 54)
            b.color = TEXTO
            b.bind(on_release=lambda w, r=ruta: self.app.abrir_tablero(r))
            self.lista.add_widget(b)


# =====================================================================
# Aplicación
# =====================================================================
class ZeriBeadsApp(App):
    title = "ZeriBeads Maker"

    def build(self):
        Window.clearcolor = FONDO
        self.paletas = paletas_deteccion()
        self.imagen_bgr = None
        self.pantallas = {}
        self.actual = None
        self.contenedor = BoxLayout()

        self.pantallas["inicio"] = PantallaInicio(self)
        self.pantallas["opciones"] = PantallaOpciones(self)
        self.pantallas["resultado"] = PantallaResultado(self)
        self.pantallas["tableros"] = PantallaTableros(self)

        Window.bind(on_keyboard=self._tecla)
        self.mostrar("inicio")
        return self.contenedor

    def on_pause(self):
        return True

    def _tecla(self, ventana, tecla, *args):
        if tecla == 27:                          # botón "atrás"
            if self.actual == "inicio":
                return False
            self.pantallas[self.actual].al_volver()
            return True
        return False

    def mostrar(self, nombre):
        self.contenedor.clear_widgets()
        self.contenedor.add_widget(self.pantallas[nombre])
        self.actual = nombre

    # ------------------------------------------------ entrada de imagen
    def empezar(self, modo):
        self.modo = modo
        if modo == "foto" and ae.ES_ANDROID:
            try:
                ae.tomar_foto_android(self._imagen_elegida)
            except Exception as error:
                traceback.print_exc()
                aviso("No se pudo abrir la cámara", f"{error}\n\nUsa «Imagen normal» y elige la foto de la galería.", ROJO)
            return
        self._elegir_archivo()

    def _elegir_archivo(self):
        if ae.ES_ANDROID:
            ae.elegir_imagen_android(self._imagen_elegida)
            return

        caja = BoxLayout(orientation="vertical", spacing=dp(6))
        fc = FileChooserListView(
            path=os.path.expanduser("~"), filters=["*.jpg", "*.jpeg", "*.png"]
        )
        caja.add_widget(fc)
        fila = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        ok = boton("Abrir", AZUL, 48)
        no = boton("Cancelar", GRIS, 48)
        fila.add_widget(ok)
        fila.add_widget(no)
        caja.add_widget(fila)
        pop = Popup(title="Elige una imagen", content=caja, size_hint=(0.95, 0.9))
        ok.bind(on_release=lambda *a: (
            pop.dismiss(), self._imagen_elegida(fc.selection[0] if fc.selection else None)
        ))
        no.bind(on_release=pop.dismiss)
        pop.open()

    def _imagen_elegida(self, ruta):
        if not ruta:
            return
        try:
            self.imagen_bgr = limitar_tamano(abrir_imagen_bgr(ruta))
        except Exception as error:
            traceback.print_exc()
            aviso("Error", f"No se pudo cargar la imagen.\n{error}", ROJO)
            return

        self.pantallas["opciones"].configurar(self.modo)
        self.mostrar("opciones")

    # ------------------------------------------------ generación
    def generar_desde_opciones(self):
        op = self.pantallas["opciones"]
        self._generar(op.modo, op.paleta, op.ancho, op.alto)

    def _generar(self, modo, paleta_nombre, ancho, alto):
        paleta = self.paletas[paleta_nombre]
        img = self.imagen_bgr
        self._abrir_progreso("Procesando imagen...")
        inicio = time.time()
        self._reloj = Clock.schedule_interval(
            lambda dt: self._poner_tiempo(time.time() - inicio), 0.2
        )

        def progreso(porcentaje, texto=None):
            Clock.schedule_once(lambda dt: self._poner_progreso(porcentaje, texto))

        def tarea():
            try:
                res = generar(modo, img, paleta, ancho, alto, CELDA, progreso)
                patron, ids, colores, usados, contador, _ = res
                sin = dibujar_patron(ids, colores, usados, contador, paleta, CELDA, False)
                resumen = (
                    f"{ids.shape[1]} x {ids.shape[0]} cuentas  •  {len(usados)} colores"
                )
                Clock.schedule_once(lambda dt: self._terminado(patron, sin, resumen, f"patron_{modo}"))
            except Exception as error:
                traceback.print_exc()
                msg = f"{type(error).__name__}: {error}"
                Clock.schedule_once(lambda dt: self._error(msg))

        threading.Thread(target=tarea, daemon=True).start()

    def _terminado(self, con, sin, resumen, prefijo):
        self._cerrar_progreso()
        self.pantallas["resultado"].mostrar(con, sin, resumen, prefijo)
        self.mostrar("resultado")

    def _error(self, mensaje):
        self._cerrar_progreso()
        aviso("Ocurrió un error", mensaje, ROJO)

    # ------------------------------------------------ progreso
    def _abrir_progreso(self, texto):
        caja = BoxLayout(orientation="vertical", padding=dp(14), spacing=dp(10))
        self._lab_estado = etiqueta(texto, 15, TEXTO)
        self._barra = ProgressBar(max=100, value=0, size_hint_y=None, height=dp(20))
        self._lab_pct = etiqueta("0%", 18, TEXTO, 30)
        self._lab_tiempo = etiqueta("Tiempo: 0.0 s", 13, TEXTO_SUAVE, 24)
        for w in (self._lab_estado, self._barra, self._lab_pct, self._lab_tiempo):
            caja.add_widget(w)
        self._pop_progreso = Popup(
            title="Generando patrón", content=caja, size_hint=(0.9, None),
            height=dp(280), auto_dismiss=False
        )
        self._pop_progreso.open()

    def _poner_progreso(self, porcentaje, texto):
        if getattr(self, "_pop_progreso", None) is None:
            return
        self._barra.value = porcentaje
        self._lab_pct.text = f"{int(porcentaje)}%"
        if texto:
            self._lab_estado.text = texto

    def _poner_tiempo(self, segundos):
        if getattr(self, "_pop_progreso", None) is not None:
            self._lab_tiempo.text = f"Tiempo: {segundos:.1f} s"

    def _cerrar_progreso(self):
        if getattr(self, "_reloj", None) is not None:
            self._reloj.cancel()
            self._reloj = None
        if getattr(self, "_pop_progreso", None) is not None:
            self._pop_progreso.dismiss()
            self._pop_progreso = None

    # ------------------------------------------------ tableros
    def mostrar_tableros(self):
        self.pantallas["tableros"].cargar()
        self.mostrar("tableros")

    def abrir_tablero(self, ruta):
        self._abrir_progreso("Dibujando tablero...")

        def tarea():
            try:
                t = leer_tablero(ruta)
                ids, colores, usados, contador, paleta = construir_datos_patron(
                    t["grid"], t["entradas"]
                )
                if not usados:
                    raise ValueError("El tablero está vacío.")
                con = dibujar_patron(ids, colores, usados, contador, paleta, CELDA, True)
                sin = dibujar_patron(ids, colores, usados, contador, paleta, CELDA, False)
                resumen = f"{t['nombre']}  •  {t['ancho']} x {t['alto']}  •  {len(usados)} colores"
                prefijo = "tablero_" + "".join(
                    c if c.isalnum() else "_" for c in t["nombre"]
                )
                Clock.schedule_once(lambda dt: self._terminado(con, sin, resumen, prefijo))
            except Exception as error:
                traceback.print_exc()
                msg = f"{type(error).__name__}: {error}"
                Clock.schedule_once(lambda dt: self._error(msg))

        threading.Thread(target=tarea, daemon=True).start()


if __name__ == "__main__":
    ZeriBeadsApp().run()
