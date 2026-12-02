# -*- coding: utf-8 -*-
"""
Graba un clip para medir el sistema en tiempo real sin depender de la cámara.

    # frente a la cámara, 6 segundos haciendo la seña "Verde"
    python ml/grabar_clip.py --salida clips/verde.zip --sena Verde --segundos 6

    # a partir de un video que ya existe (por ejemplo, uno de LSA64)
    python ml/grabar_clip.py --desde-video 001_001_001.mp4 --sena Opaco --salida clips/opaco.zip

El clip queda con los cuadros **ya codificados como los manda el cliente**
(espejados, 480 px de ancho, JPEG): el detalle y el porqué están en `ml/clip.py`.
Después se reproduce con `ml/medir_tiempo_real.py`, que es el que mide.

Por qué grabar a 30 cuadros por segundo
---------------------------------------
Porque es la frecuencia con la que se entrenó el modelo, y porque de 30 se
pueden derivar las dos frecuencias que hay que medir: para reproducir a 8 fps se
manda uno de cada ~4 cuadros y para 15 fps uno de cada 2, que es exactamente lo
que hace el cliente frente a la cámara (toma el cuadro que la cámara tenga en
ese momento, no el siguiente de la fila). Si el clip se grabara a 8, reproducirlo
a 15 sería imposible y a 8 sólo saldría bien de casualidad.

La frecuencia que queda anotada en el clip es la **medida**, no la pedida: si la
cámara prometió 30 y entregó 22, en `meta.json` van 22, que es lo que el
reproductor necesita para saltear bien los cuadros.

Qué hace falta para grabar bien
-------------------------------
- **Una sola persona en cuadro**, de frente, con las manos a la vista.
- **Señas que el modelo reconoce mejor**: Verde, Dónde, Dulce de leche, Agua y
  Rojo. Para medir latencia da igual cuál sea, pero para mirar si la reconoce
  conviene una de ésas.
- **Una seña por clip.** Los tres modos se comparan sobre el mismo clip, y el
  modo de seña completa informa una predicción por seña: con varias señas
  pegadas, los resultados se vuelven difíciles de leer.
- Bajar las manos al final: es lo que le avisa al modo de seña completa que la
  seña terminó.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent))

from clip import ANCHO_ENVIO, CALIDAD_JPEG, codificar_cuadro, guardar_clip  # noqa: E402

FPS_ENTRENAMIENTO = 30.0


def _texto(frame, texto: str, y: int = 30) -> None:
    """Escribe una línea sobre el cuadro de la vista previa.

    Va con borde negro atrás para que se lea tanto sobre fondo claro como sobre
    fondo oscuro, que es lo que más cambia entre una cocina y un escritorio.
    """
    for grosor, color in ((4, (0, 0, 0)), (1, (255, 255, 255))):
        cv2.putText(frame, texto, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, grosor,
                    cv2.LINE_AA)


class CamaraInutilizable(RuntimeError):
    """La cámara abre pero no sirve para grabar (negro, o lentísima)."""


#: Debajo de este brillo medio (sobre 255) no hay imagen: es una cámara tomada
#: por otra aplicación, la tapita cerrada o el permiso denegado. Un cuarto
#: realmente oscuro da 20-40; esto se cruza sólo cuando no llega luz ninguna.
BRILLO_MINIMO = 12.0

#: Qué fracción de los cuadros pedidos hay que lograr para que la toma sirva.
FRACCION_FPS_MINIMA = 0.6


def diagnostico_camara(fps_real: float, brillo: float, fps_pedido: float) -> str | None:
    """Por qué esta cámara no va a dar un clip usable, o None si está bien.

    Existe porque el modo de fallar de una cámara tomada por otra aplicación es
    silencioso: `VideoCapture` abre igual, `read()` devuelve True y entrega
    cuadros **negros**, a un cuadro por segundo. La grabación sale "bien", el
    archivo queda escrito y recién se descubre al medir, cuando MediaPipe no
    encuentra manos en ninguno. Esto se mira ANTES de pedirle a nadie que haga
    una seña frente a la cámara.
    """
    if brillo < BRILLO_MINIMO:
        return (f"la cámara entrega cuadros casi negros (brillo medio {brillo:0.1f} sobre 255). "
                "Suele ser una de tres: otra aplicación la tiene tomada —el navegador con la "
                "interfaz abierta es la más común, acordate de apretar Detener—, la tapita de "
                "privacidad está cerrada, o Windows le negó el permiso a Python "
                "(Configuración → Privacidad → Cámara).")
    if fps_pedido > 0 and fps_real < fps_pedido * FRACCION_FPS_MINIMA:
        return (f"la cámara entrega {fps_real:0.1f} cuadros por segundo y se le piden "
                f"{fps_pedido:0.0f}. Con tan pocos, el clip no sirve para comparar los modos: "
                "la seña se reproduciría mucho más rápido de lo que fue. Suele ser poca luz "
                "(el sensor alarga la exposición) u otra aplicación compitiendo por la cámara.")
    return None


def _medir_camara(captura, muestras: int = 15) -> tuple[float, float]:
    """Lee unos cuadros y devuelve (fps real, brillo medio sobre 255).

    Los dos primeros se descartan: el sensor arranca con la exposición sin
    ajustar y el primer `read()` suele cargar con la inicialización entera.
    """
    for _ in range(2):
        captura.read()

    inicio = time.perf_counter()
    leidos = 0
    brillos: list[float] = []
    for _ in range(muestras):
        ok, frame = captura.read()
        if not ok:
            break
        leidos += 1
        brillos.append(float(frame.mean()))
    duracion = time.perf_counter() - inicio

    fps = leidos / duracion if duracion > 0 else 0.0
    brillo = sum(brillos) / len(brillos) if brillos else 0.0
    return fps, brillo


def grabar_de_camara(camara: int, segundos: float, fps: float, ancho: int, calidad: int,
                     preview: bool, cuenta_regresiva: int,
                     igualmente: bool = False) -> tuple[list[bytes], float]:
    """Graba de la cámara. Devuelve (cuadros, fps medidos)."""
    captura = cv2.VideoCapture(camara, cv2.CAP_DSHOW)
    if not captura.isOpened():
        raise RuntimeError(
            f"no se pudo abrir la cámara {camara}. Si hay otra aplicación usándola "
            "(el navegador con la interfaz abierta, por ejemplo), cerrala primero."
        )

    captura.set(cv2.CAP_PROP_FPS, fps)

    fps_real, brillo = _medir_camara(captura)
    print(f"Cámara {camara}: {fps_real:0.1f} fps reales, brillo medio {brillo:0.0f}/255.")
    problema = diagnostico_camara(fps_real, brillo, fps)
    if problema and not igualmente:
        captura.release()
        raise CamaraInutilizable(problema)
    if problema:
        print(f"[aviso] {problema}")
        print("[aviso] se graba igual porque pediste --igualmente.")

    cuadros: list[bytes] = []

    try:
        if preview and cuenta_regresiva > 0:
            # La cuenta regresiva no es decorativa: sin ella el clip arranca con
            # la persona todavía acomodándose, y esos cuadros con las manos a
            # medio subir son los que el modo de seña completa toma como el
            # principio de la seña.
            fin_cuenta = time.perf_counter() + cuenta_regresiva
            while True:
                faltan = fin_cuenta - time.perf_counter()
                if faltan <= 0:
                    break
                ok, frame = captura.read()
                if not ok:
                    raise RuntimeError("la cámara dejó de entregar cuadros")
                vista = cv2.flip(frame, 1)
                _texto(vista, f"Empieza en {faltan:0.0f}...")
                _texto(vista, "Manos abajo hasta que diga GRABANDO", 56)
                cv2.imshow("Grabando clip", vista)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    raise KeyboardInterrupt

        inicio = time.perf_counter()
        intervalo = 1.0 / fps
        proximo = inicio
        while True:
            transcurrido = time.perf_counter() - inicio
            if transcurrido >= segundos:
                break

            ok, frame = captura.read()
            if not ok:
                raise RuntimeError("la cámara dejó de entregar cuadros")
            cuadros.append(codificar_cuadro(frame, ancho=ancho, calidad=calidad))

            if preview:
                vista = cv2.flip(frame, 1)
                _texto(vista, f"GRABANDO  {segundos - transcurrido:0.1f} s  "
                              f"({len(cuadros)} cuadros)")
                _texto(vista, "ESC o q para cortar", 56)
                cv2.imshow("Grabando clip", vista)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            # Paso fijo sobre el reloj de arranque en vez de dormir el intervalo
            # entero: así el error de cada vuelta no se acumula y la frecuencia
            # real termina cerca de la pedida.
            proximo += intervalo
            espera = proximo - time.perf_counter()
            if espera > 0:
                time.sleep(espera)

        duracion = time.perf_counter() - inicio
    finally:
        captura.release()
        if preview:
            cv2.destroyAllWindows()

    medidos = len(cuadros) / duracion if duracion > 0 else 0.0
    return cuadros, medidos


def grabar_de_video(ruta: str | Path, ancho: int, calidad: int,
                    limite: int | None) -> tuple[list[bytes], float]:
    """Arma un clip a partir de un archivo de video. Devuelve (cuadros, fps).

    Sirve para dos cosas: probar el arnés sin cámara, y pasar un video de LSA64
    por el sistema en vivo, que es la única forma de preguntarle al pipeline de
    tiempo real si acierta (el clip de una cámara no tiene etiqueta verdadera
    más allá de lo que uno anote a mano).
    """
    origen = Path(ruta)
    if not origen.exists():
        raise FileNotFoundError(f"no existe el video {origen}")

    captura = cv2.VideoCapture(str(origen))
    if not captura.isOpened():
        raise RuntimeError(f"OpenCV no pudo abrir {origen}")

    try:
        fps = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
        cuadros: list[bytes] = []
        while True:
            ok, frame = captura.read()
            if not ok:
                break
            cuadros.append(codificar_cuadro(frame, ancho=ancho, calidad=calidad))
            if limite is not None and len(cuadros) >= limite:
                break
    finally:
        captura.release()

    if not cuadros:
        raise RuntimeError(f"{origen} no tiene cuadros legibles")
    if fps <= 0:
        # Un contenedor sin la frecuencia declarada: se asume la del
        # entrenamiento y se avisa, porque de ese número depende el salteo.
        print(f"[aviso] {origen.name} no declara cuadros por segundo; "
              f"se asumen {FPS_ENTRENAMIENTO:0.0f}")
        fps = FPS_ENTRENAMIENTO

    return cuadros, fps


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Graba un clip de cuadros para medir el sistema en tiempo real")
    parser.add_argument("--salida", type=str, default=None,
                        help="archivo .zip donde se guarda el clip")
    parser.add_argument("--revisar", action="store_true",
                        help="sólo revisar la cámara (cuadros por segundo y brillo) y salir, "
                             "sin grabar nada")
    parser.add_argument("--sena", type=str, default=None,
                        help="qué seña se hace en el clip (queda anotada en meta.json)")
    parser.add_argument("--desde-video", type=str, default=None,
                        help="armar el clip de un archivo de video en vez de la cámara")
    parser.add_argument("--camara", type=int, default=0, help="índice de la cámara (default: 0)")
    parser.add_argument("--segundos", type=float, default=6.0,
                        help="cuánto grabar, en segundos (default: 6)")
    parser.add_argument("--fps", type=float, default=FPS_ENTRENAMIENTO,
                        help=f"cuadros por segundo de captura (default: {FPS_ENTRENAMIENTO:0.0f}, "
                             "la frecuencia del entrenamiento)")
    parser.add_argument("--ancho", type=int, default=ANCHO_ENVIO,
                        help=f"ancho del cuadro que se manda (default: {ANCHO_ENVIO})")
    parser.add_argument("--calidad", type=int, default=CALIDAD_JPEG,
                        help=f"calidad JPEG 0-100 (default: {CALIDAD_JPEG})")
    parser.add_argument("--limite", type=int, default=None,
                        help="con --desde-video, cortar a esta cantidad de cuadros")
    parser.add_argument("--sin-preview", action="store_true",
                        help="no abrir la ventana de vista previa")
    parser.add_argument("--cuenta-regresiva", type=int, default=3,
                        help="segundos de cuenta regresiva antes de grabar (default: 3)")
    parser.add_argument("--igualmente", action="store_true",
                        help="grabar aunque la cámara dé cuadros negros o muy pocos por segundo")
    return parser


def revisar(camara: int, fps: float) -> int:
    """Mira si la cámara sirve, sin grabar nada. Devuelve el código de salida.

    Vale la pena correrlo antes de la toma: el modo de fallar de una cámara
    tomada por otra aplicación es entregar cuadros negros sin avisar, y eso sólo
    se nota cuando ya se perdió la grabación.
    """
    captura = cv2.VideoCapture(camara, cv2.CAP_DSHOW)
    if not captura.isOpened():
        print(f"Cámara {camara}: no abre. ¿La tiene otra aplicación?")
        return 1
    try:
        captura.set(cv2.CAP_PROP_FPS, fps)
        fps_real, brillo = _medir_camara(captura)
    finally:
        captura.release()

    print(f"Cámara {camara}: {fps_real:0.1f} cuadros por segundo, "
          f"brillo medio {brillo:0.0f}/255.")
    problema = diagnostico_camara(fps_real, brillo, fps)
    if problema:
        print()
        print(f"NO sirve para grabar: {problema}")
        return 1
    print("Lista para grabar.")
    return 0


def main() -> None:
    args = construir_parser().parse_args()

    if args.revisar:
        raise SystemExit(revisar(args.camara, args.fps))

    if not args.salida:
        raise SystemExit("falta --salida (o usá --revisar para sólo revisar la cámara)")

    if args.desde_video:
        cuadros, fps = grabar_de_video(args.desde_video, ancho=args.ancho,
                                       calidad=args.calidad, limite=args.limite)
        origen = f"video:{Path(args.desde_video).name}"
    else:
        try:
            cuadros, fps = grabar_de_camara(
                camara=args.camara, segundos=args.segundos, fps=args.fps,
                ancho=args.ancho, calidad=args.calidad,
                preview=not args.sin_preview, cuenta_regresiva=args.cuenta_regresiva,
                igualmente=args.igualmente)
        except KeyboardInterrupt:
            print("Cancelado: no se guardó nada.")
            return
        except CamaraInutilizable as exc:
            # Sin traceback: el motivo ya está escrito para que se entienda.
            print()
            print(f"No se grabó nada: {exc}")
            print()
            print("Arreglá eso y volvé a correr el comando. Si estás seguro de que la cámara "
                  "está bien, forzalo con --igualmente.")
            raise SystemExit(1) from None
        origen = f"camara:{args.camara}"

    destino = guardar_clip(args.salida, cuadros, {
        "sena": args.sena,
        "fps_captura": round(fps, 2),
        "ancho": args.ancho,
        "calidad": args.calidad,
        "origen": origen,
        "fecha": date.today().isoformat(),
    })

    tamano_mb = destino.stat().st_size / (1024 * 1024)
    print(f"Clip guardado en {destino}")
    print(f"  seña:      {args.sena or '(sin anotar)'}")
    print(f"  cuadros:   {len(cuadros)} a {fps:0.1f} fps "
          f"({len(cuadros) / fps:0.1f} s)")
    print(f"  tamaño:    {tamano_mb:0.1f} MB")
    print()
    print("Para medir con él:")
    print(f"  python ml/medir_tiempo_real.py --clip {destino}")

    if fps < args.fps * 0.8 and not args.desde_video:
        print()
        print(f"[aviso] la cámara entregó {fps:0.1f} fps y se le pidieron {args.fps:0.0f}. "
              "El clip sirve igual (el salteo usa la frecuencia medida), pero a 15 fps "
              "va a quedar poco margen.")


if __name__ == "__main__":
    main()
