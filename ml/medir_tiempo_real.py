# -*- coding: utf-8 -*-
"""
Mide el sistema en tiempo real reproduciendo un clip contra el WebSocket.

    # los tres modos a 8 y 15 fps contra el backend local
    python ml/medir_tiempo_real.py --clip clips/verde.zip

    # contra el backend desplegado, por el túnel
    python ml/medir_tiempo_real.py --clip clips/verde.zip \
        --backend https://xxxx.ngrok-free.app --escenario "desplegado"

Cierra los dos pendientes de medición del capítulo 14:

- **14.8.1 (latencia)** — la tabla de latencia total, cómputo del servidor y red,
  por escenario y por frecuencia de envío.
- **14.8.2 (brecha con el uso en tiempo real)** — la comparación de las tres
  variantes (ventana deslizante, seña completa, y seña completa con la
  frecuencia alineada) sobre **el mismo clip**, que es lo único que permite
  atribuirle la diferencia al modo y no a cómo salió la seña esa vez.

Qué mide, exactamente lo mismo que el panel del cliente
-------------------------------------------------------
El panel de rendimiento de `frontend/app.js` muestra tres números y éste informa
los mismos tres, calculados igual, para que se puedan contrastar:

- **latencia total**: desde que el cuadro sale hasta que llega su respuesta
  (round-trip completo, como `performance.now() - enviado`);
- **cómputo del servidor**: el `ms_servidor` que trae cada respuesta, que el
  backend mide alrededor de MediaPipe más el modelo;
- **red + codificación**: la diferencia entre los dos promedios. No es una
  medición directa: es lo que queda, y por eso incluye la codificación del JPEG
  y el ida y vuelta del WebSocket.

Dos cosas que este arnés hace y el panel no: informa **percentiles** además del
promedio (en una demo lo que se nota es el peor cuadro, no el medio) y deja el
detalle cuadro por cuadro en un JSON que se puede citar y volver a correr.

Lo que copia del cliente, y por qué importa
-------------------------------------------
Si el arnés mandara los cuadros de cualquier forma, mediría otro sistema. Copia
tres comportamientos de `enviarFrame()`:

1. **La frecuencia de envío.** Manda un cuadro cada 1/fps segundos, con el paso
   fijo sobre el reloj de arranque para que el error no se acumule.
2. **El salteo de cuadros.** El clip está grabado a ~30 fps y a 8 fps el cliente
   no manda los cuadros 0, 1, 2, 3...: manda el que la cámara tenga en ese
   momento, o sea uno de cada ~4. Sin esto la seña se reproduciría casi cuatro
   veces más lenta, y la alineación de frecuencia —que mide cuánto duró la
   seña— daría cualquier cosa.
3. **La contrapresión.** Como el cliente, no deja más de `MAX_FRAMES_EN_VUELO`
   cuadros sin respuesta: si el backend se atrasa, el cuadro de ese momento se
   descarta en vez de encolarse. Sin el tope, la latencia medida crece sin
   freno y deja de representar el costo de procesar un cuadro. Los descartes se
   informan, porque son un dato en sí mismos: a 15 fps es donde aparecen.

Qué NO mide
-----------
La exactitud. Un clip de una cámara no tiene etiqueta verdadera más allá de la
que uno anota al grabarlo, así que lo que se informa es qué señas reconoció y
con cuánta confianza, no un porcentaje de acierto. Para medir acierto en vivo
hay que reproducir videos de LSA64, que sí vienen etiquetados
(`ml/grabar_clip.py --desde-video`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse, urlunparse

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))

from clip import Clip, leer_clip  # noqa: E402

from websockets.exceptions import ConnectionClosed  # noqa: E402

try:  # websockets >= 14 movió el cliente asíncrono de lugar
    from websockets.asyncio.client import connect as ws_connect
except ImportError:  # pragma: no cover - sólo en versiones viejas
    from websockets.client import connect as ws_connect  # type: ignore[no-redef]

# Copiados de frontend/app.js: si allá cambian, acá hay que cambiarlos o el
# arnés deja de medir el mismo sistema que usa la persona.
MAX_FRAMES_EN_VUELO = 2
FPS_POR_DEFECTO = (8, 15)

#: Las tres variantes que pide medir la sección 14.8.2.
MODOS = {
    "ventana": {"modo": "ventana"},
    "senas": {"modo": "senas"},
    "senas+remuestreo": {"modo": "senas", "remuestreo": "1"},
}

#: Nombres para la tabla del documento.
NOMBRES_MODOS = {
    "ventana": "Ventana deslizante",
    "senas": "Seña completa",
    "senas+remuestreo": "Seña completa + frecuencia alineada",
}

ESPERA_RESPUESTAS_S = 10.0
CUADROS_DE_CALENTAMIENTO = 8


@dataclass
class Muestra:
    """Un cuadro y su respuesta."""

    indice: int
    rtt_ms: float
    ms_servidor: float
    estado: str | None = None
    sena: str | None = None
    confianza: float = 0.0
    manos: int = 0


@dataclass
class Resultado:
    """Lo que salió de reproducir el clip una vez, con un modo y una frecuencia."""

    modo: str
    fps_pedido: float
    muestras: list[Muestra] = field(default_factory=list)
    descartados: int = 0
    enviados: int = 0
    sin_respuesta: int = 0
    duracion_s: float = 0.0
    senas: list[dict[str, Any]] = field(default_factory=list)
    repeticiones: int = 1

    # -- estadísticas ------------------------------------------------------
    def _utiles(self, calentamiento: int) -> list[Muestra]:
        """Las muestras que entran en los promedios.

        Se descartan las primeras de cada corrida porque la primera llamada a
        MediaPipe y el primer forward de PyTorch arman estructuras que después
        se reusan: son reales, pero no representan el régimen al que el sistema
        trabaja los otros 99 cuadros. El panel del cliente las pierde solo, que
        promedia las últimas 30.
        """
        return self.muestras[calentamiento:] if len(self.muestras) > calentamiento else self.muestras

    def estadisticas(self, calentamiento: int = CUADROS_DE_CALENTAMIENTO) -> dict[str, Any]:
        utiles = self._utiles(calentamiento)
        rtt = [m.rtt_ms for m in utiles]
        servidor = [m.ms_servidor for m in utiles]

        def resumen(valores: list[float]) -> dict[str, float | None]:
            if not valores:
                return {"promedio": None, "mediana": None, "p95": None,
                        "minimo": None, "maximo": None}
            ordenados = sorted(valores)
            # Percentil por el método del índice más cercano: con 30-200
            # muestras la interpolación no cambia la lectura y este es el que
            # se puede verificar a mano contra el JSON.
            pos = min(len(ordenados) - 1, max(0, math.ceil(0.95 * len(ordenados)) - 1))
            return {
                "promedio": round(statistics.fmean(valores), 1),
                "mediana": round(statistics.median(valores), 1),
                "p95": round(ordenados[pos], 1),
                "minimo": round(ordenados[0], 1),
                "maximo": round(ordenados[-1], 1),
            }

        latencia = resumen(rtt)
        computo = resumen(servidor)
        red = None
        if latencia["promedio"] is not None and computo["promedio"] is not None:
            # Igual que el panel: diferencia de promedios, con piso en 0 (el
            # cómputo del servidor nunca puede superar al round-trip, pero los
            # dos relojes son distintos y el redondeo puede dar -0,1).
            red = round(max(0.0, latencia["promedio"] - computo["promedio"]), 1)

        return {
            "latencia_total_ms": latencia,
            "computo_servidor_ms": computo,
            "red_y_codificacion_ms": red,
            "fps_real": (round(len(self.muestras) / self.duracion_s, 1)
                         if self.duracion_s > 0 else None),
            "cuadros_enviados": self.enviados,
            "cuadros_descartados": self.descartados,
            "respuestas": len(self.muestras),
            "sin_respuesta": self.sin_respuesta,
            "muestras_en_promedio": len(utiles),
            "calentamiento_descartado": len(self.muestras) - len(utiles),
            # Sin manos no corre el modelo, así que una medición con este
            # número en cero mide MediaPipe y nada más. Va en el reporte para
            # que se pueda auditar después, no sólo en el aviso de la consola.
            "cuadros_con_manos": sum(1 for m in self.muestras if m.manos > 0),
        }


def indices_a_enviar(total_cuadros: int, fps_clip: float, fps_envio: float) -> list[int]:
    """Qué cuadros del clip manda un cliente que envía a `fps_envio`.

    El cliente toma el cuadro que la cámara tiene **en ese instante**, así que a
    8 fps sobre un clip de 30 fps manda uno de cada 3,75. Se redondea el índice
    en vez de saltear una cantidad entera para que, en un clip de varios
    segundos, el error no se acumule y la seña dure lo que duró de verdad.

    Si se pide enviar más rápido de lo que se grabó, no hay cuadros nuevos que
    mandar: se manda uno por vez (paso 1) y quien llama se encarga de avisar.
    """
    if total_cuadros <= 0:
        return []
    paso = max(1.0, fps_clip / fps_envio) if fps_clip > 0 and fps_envio > 0 else 1.0
    cantidad = int(total_cuadros / paso)
    indices = [min(total_cuadros - 1, round(k * paso)) for k in range(max(1, cantidad))]
    # Al redondear, dos pasos consecutivos pueden caer en el mismo cuadro con
    # pasos cercanos a 1: mandar dos veces el mismo cuadro no lo haría un
    # cliente real.
    unicos: list[int] = []
    for i in indices:
        if not unicos or i != unicos[-1]:
            unicos.append(i)
    return unicos


def url_websocket(backend: str, modo: str, remuestreo: str | None = None) -> str:
    """Arma la URL del WebSocket a partir de la dirección del backend.

    Acepta las cuatro formas en que uno la tiene a mano: `http://`, `https://`,
    `ws://` y `wss://`. El esquema importa: contra el túnel de ngrok hay que ir
    por `wss://`, y equivocarse da un error de handshake poco claro.
    """
    partes = urlparse(backend if "//" in backend else f"http://{backend}")
    esquema = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}.get(partes.scheme)
    if esquema is None:
        raise ValueError(f"no entiendo el esquema de {backend!r}")

    consulta: dict[str, str] = {"modo": modo}
    if remuestreo:
        consulta["remuestreo"] = remuestreo

    return urlunparse((esquema, partes.netloc, "/ws/translate", "", urlencode(consulta), ""))


async def _recibir(ws, enviados: deque[tuple[int, float]], resultado: Resultado,
                   terminado: asyncio.Event) -> None:
    """Lee respuestas y las aparea con el cuadro que las pidió.

    El apareo es por orden de llegada: el backend contesta una vez por cuadro y
    en orden (`websocket_handler.recibir_frame` es un loop secuencial), así que
    la respuesta k-ésima es del k-ésimo cuadro enviado.
    """
    async for mensaje in ws:
        llegada = time.perf_counter()
        try:
            datos = json.loads(mensaje)
        except (TypeError, ValueError):
            continue

        if "error" in datos:
            terminado.set()
            raise RuntimeError(f"el backend rechazó la conexión: {datos['error']}")

        if not enviados:
            continue
        indice, salida = enviados.popleft()

        muestra = Muestra(
            indice=indice,
            rtt_ms=(llegada - salida) * 1000.0,
            ms_servidor=float(datos.get("ms_servidor") or 0.0),
            estado=datos.get("estado"),
            sena=datos.get("seña"),
            confianza=float(datos.get("confianza") or 0.0),
            manos=int(datos.get("manos") or 0),
        )
        resultado.muestras.append(muestra)

        # El modo de seña completa informa la seña una sola vez, en el cuadro
        # que la cierra, junto con cuántos cuadros se le pasaron al modelo: ésa
        # es la diferencia que deja ver si el remuestreo hizo algo.
        if datos.get("estado") in {"sena_reconocida", "sena_poco_confiable"}:
            resultado.senas.append({
                "sena": datos.get("seña"),
                "confianza": round(float(datos.get("confianza") or 0.0), 4),
                "estado": datos.get("estado"),
                "cuadros_recibidos": datos.get("cuadros_recibidos"),
                "cuadros_clasificados": datos.get("cuadros_clasificados"),
            })

        if terminado.is_set() and not enviados:
            return


async def medir_combinacion(backend: str, clip: Clip, modo: str, fps: float,
                            max_en_vuelo: int = MAX_FRAMES_EN_VUELO) -> Resultado:
    """Reproduce el clip una vez, con un modo y una frecuencia."""
    opciones = MODOS[modo]
    url = url_websocket(backend, opciones["modo"], opciones.get("remuestreo"))
    indices = indices_a_enviar(len(clip), clip.fps_captura, fps)

    resultado = Resultado(modo=modo, fps_pedido=fps)
    enviados: deque[tuple[int, float]] = deque()
    terminado = asyncio.Event()

    # max_size=None: los JPEG son chicos, pero el límite por defecto de la
    # biblioteca aplica también a los mensajes de respuesta, que con los
    # landmarks de dos manos no son triviales.
    async with ws_connect(url, max_size=None) as ws:
        receptor = asyncio.create_task(_recibir(ws, enviados, resultado, terminado))
        inicio = time.perf_counter()

        try:
            intervalo = 1.0 / fps
            proximo = inicio

            for indice in indices:
                if receptor.done():  # el backend cortó: no tiene sentido seguir
                    break

                espera = proximo - time.perf_counter()
                if espera > 0:
                    await asyncio.sleep(espera)
                proximo += intervalo

                if len(enviados) >= max_en_vuelo:
                    # Contrapresión: el cliente descarta el cuadro de este momento.
                    resultado.descartados += 1
                    continue

                enviados.append((indice, time.perf_counter()))
                try:
                    await ws.send(clip.cuadros[indice])
                except ConnectionClosed:
                    # El backend cerró (nos rechazó, o se cayó). El motivo lo
                    # tiene el receptor, que leyó el {"error": ...}: cortar acá
                    # y dejar que sea él quien lo cuente, porque
                    # "ConnectionClosedOK" no le dice nada a nadie.
                    enviados.pop()
                    break
                resultado.enviados += 1

            # Las respuestas de los últimos cuadros siguen viniendo.
            terminado.set()
            limite = time.perf_counter() + ESPERA_RESPUESTAS_S
            while enviados and not receptor.done() and time.perf_counter() < limite:
                await asyncio.sleep(0.01)
        finally:
            resultado.duracion_s = time.perf_counter() - inicio
            resultado.sin_respuesta = len(enviados)

            # Un único lugar donde se recoge el resultado del receptor, pase lo
            # que pase: si terminó con error, acá es donde sale (y si no se lo
            # recogiera, asyncio lo informaría suelto por consola al final).
            if not receptor.done():
                receptor.cancel()
            with suppress(asyncio.CancelledError):
                await receptor

    return resultado


async def medir_todo(backend: str, clip: Clip, modos: list[str], frecuencias: list[float],
                     repeticiones: int, max_en_vuelo: int,
                     pausa_s: float = 1.0) -> dict[tuple[str, float], Resultado]:
    """Corre todas las combinaciones de modo y frecuencia."""
    resultados: dict[tuple[str, float], Resultado] = {}

    for modo in modos:
        for fps in frecuencias:
            print(f"  {NOMBRES_MODOS[modo]} a {fps:g} fps...", end=" ", flush=True)
            acumulado: Resultado | None = None

            for repeticion in range(repeticiones):
                parcial = await medir_combinacion(backend, clip, modo, fps, max_en_vuelo)
                if acumulado is None:
                    acumulado = parcial
                else:
                    # Las repeticiones se juntan en un solo conjunto de
                    # muestras: son del mismo sistema en las mismas
                    # condiciones, y más muestras hacen más estable el p95.
                    acumulado.muestras.extend(parcial.muestras)
                    acumulado.senas.extend(parcial.senas)
                    acumulado.descartados += parcial.descartados
                    acumulado.enviados += parcial.enviados
                    acumulado.sin_respuesta += parcial.sin_respuesta
                    acumulado.duracion_s += parcial.duracion_s
                    acumulado.repeticiones = repeticion + 1
                if repeticiones > 1:
                    await asyncio.sleep(pausa_s)

            assert acumulado is not None
            resultados[(modo, fps)] = acumulado
            stats = acumulado.estadisticas()
            print(f"{stats['latencia_total_ms']['promedio']} ms "
                  f"({stats['respuestas']} respuestas, {acumulado.descartados} descartes)")

            # Entre combinaciones, un respiro: el backend tiene un lock
            # alrededor de MediaPipe y conviene medir cada modo con el servicio
            # en reposo, no arrastrando la cola del anterior.
            await asyncio.sleep(pausa_s)

    return resultados


# ---------------------------------------------------------------------------
# Salida
# ---------------------------------------------------------------------------

def tabla_latencia(resultados: dict[tuple[str, float], Resultado], escenario: str,
                   frecuencias: list[float]) -> str:
    """La tabla de 14.8.1: un escenario por fila, las tres latencias por celda.

    Se arma con el modo de ventana deslizante, que es el que estaba midiendo el
    panel cuando se tomó la primera medición del 17/11 y el que corresponde
    comparar con ella.
    """
    lineas = ["| Escenario | " + " | ".join(f"{f:g} fps" for f in frecuencias) + " |",
              "|---" * (len(frecuencias) + 1) + "|"]
    celdas = []
    for fps in frecuencias:
        resultado = resultados.get(("ventana", fps))
        if resultado is None:
            celdas.append("—")
            continue
        s = resultado.estadisticas()
        celdas.append(f"{s['latencia_total_ms']['promedio']:g} / "
                      f"{s['computo_servidor_ms']['promedio']:g} / "
                      f"{s['red_y_codificacion_ms']:g} ms")
    lineas.append(f"| {escenario} | " + " | ".join(celdas) + " |")
    lineas.append("")
    lineas.append("_Cada celda: latencia total / cómputo del servidor / red y codificación._")
    return "\n".join(lineas)


def tabla_modos(resultados: dict[tuple[str, float], Resultado], modos: list[str],
                frecuencias: list[float]) -> str:
    """La tabla de 14.8.2: las tres variantes sobre el mismo clip."""
    lineas = ["| Variante | fps | Latencia total | Cómputo servidor | Descartes | "
              "Señas informadas | Cuadros → modelo |",
              "|---|---|---|---|---|---|---|"]
    for modo in modos:
        for fps in frecuencias:
            resultado = resultados.get((modo, fps))
            if resultado is None:
                continue
            s = resultado.estadisticas()
            reconocidas = [x for x in resultado.senas if x["estado"] == "sena_reconocida"]
            detalle = ", ".join(
                f"{x['sena']} ({x['confianza']:.0%})" for x in reconocidas) or "—"
            cuadros = "—"
            if reconocidas:
                primera = reconocidas[0]
                if primera.get("cuadros_recibidos") is not None:
                    cuadros = (f"{primera['cuadros_recibidos']} → "
                               f"{primera['cuadros_clasificados']}")
            lineas.append(
                f"| {NOMBRES_MODOS[modo]} | {fps:g} | "
                f"{s['latencia_total_ms']['promedio']} ms "
                f"(p95 {s['latencia_total_ms']['p95']}) | "
                f"{s['computo_servidor_ms']['promedio']} ms | "
                f"{resultado.descartados} | {detalle} | {cuadros} |")
    return "\n".join(lineas)


def recortar_clip(clip: Clip, tramos: list[tuple[int, int]]) -> Clip:
    """Devuelve un clip con los cuadros de los `tramos` pedidos, concatenados.

    Sirve para preguntarle al sistema qué pasa si se le saca a la seña el
    movimiento de subir y bajar los brazos, que es lo que la segmentación por
    presencia de manos incluye y los videos de LSA64 no tienen (sección 14.8.2).

    Admite más de un tramo porque con uno solo el experimento no se puede hacer:
    un recorte del núcleo de la seña **termina con las manos arriba**, y el modo
    de seña completa cierra al ver cuadros sin manos, así que no clasificaría
    nunca. El segundo tramo es la cola del clip, con las manos ya bajas: no
    aporta nada al modelo —el backend sólo acumula los cuadros con manos— y es
    lo que dispara el cierre.
    """
    total = len(clip)
    cuadros: list[bytes] = []
    normalizados: list[list[int]] = []
    for desde, hasta in tramos:
        desde = max(0, min(desde, total))
        hasta = max(desde, min(hasta, total))
        cuadros.extend(clip.cuadros[desde:hasta])
        normalizados.append([desde, hasta])

    if not cuadros:
        raise ValueError(f"el recorte {tramos} deja el clip vacío ({total} cuadros)")

    meta = dict(clip.meta)
    meta["recorte"] = normalizados
    meta["cuadros"] = len(cuadros)
    return Clip(cuadros=cuadros, meta=meta)


def advertencias(resultados: dict[tuple[str, float], Resultado], clip: Clip,
                 frecuencias: list[float]) -> list[str]:
    """Razones por las que esta medición no se puede leer como dice el capítulo.

    Las tablas salen prolijas igual aunque el clip no sirva —promediar seis
    números negros da un promedio—, así que los motivos hay que decirlos. Los
    dos que importan son los que ya pasaron: un clip sin manos y un clip
    grabado más lento que la frecuencia a la que se lo reproduce.
    """
    avisos: list[str] = []

    con_manos = sum(r.estadisticas()["cuadros_con_manos"] for r in resultados.values())
    if resultados and con_manos == 0:
        avisos.append(
            "NINGÚN cuadro tenía manos detectadas. Sin manos el modelo no llega a correr, "
            "así que lo que se midió es MediaPipe solo y la comparación de modos no dice "
            "nada: los tres informan lo mismo porque ninguno llegó a clasificar. Mirá el "
            "clip (es un ZIP, se abre con cualquier descompresor): si los cuadros están "
            "negros, la cámara estaba tomada por otra aplicación o tapada.")

    mas_rapida = max(frecuencias) if frecuencias else 0.0
    if clip.fps_captura and mas_rapida and clip.fps_captura < mas_rapida * 0.8:
        avisos.append(
            f"el clip se grabó a {clip.fps_captura:0.1f} cuadros por segundo y se lo reproduce "
            f"hasta a {mas_rapida:0.0f}: no hay cuadros para saltear, así que la seña se "
            "reproduce más rápido de lo que fue. Los números de latencia valen igual (miden el "
            "costo de un cuadro), pero la comparación de modos de 14.8.2 no, porque la "
            "alineación de frecuencia justamente mide cuánto duró la seña.")

    cortas = [f"{NOMBRES_MODOS[modo]} a {fps:g} fps"
              for (modo, fps), r in resultados.items()
              if len(r.muestras) <= CUADROS_DE_CALENTAMIENTO]
    if cortas:
        avisos.append(
            f"hay mediciones con {CUADROS_DE_CALENTAMIENTO} respuestas o menos "
            f"({', '.join(cortas)}): son todas de calentamiento, así que el promedio está "
            "inflado por la primera llamada a MediaPipe y el primer forward de PyTorch. "
            "Para que el promedio valga, el clip tiene que durar unos segundos.")

    return avisos


def construir_reporte(resultados: dict[tuple[str, float], Resultado], clip: Clip,
                      backend: str, escenario: str, calentamiento: int,
                      guardar_muestras: bool) -> dict[str, Any]:
    mediciones = []
    for (modo, fps), resultado in resultados.items():
        entrada: dict[str, Any] = {
            "modo": modo,
            "nombre": NOMBRES_MODOS[modo],
            "fps_pedido": fps,
            "repeticiones": resultado.repeticiones,
            **resultado.estadisticas(calentamiento),
            "senas_informadas": resultado.senas,
        }
        if guardar_muestras:
            entrada["muestras"] = [
                {"indice": m.indice, "rtt_ms": round(m.rtt_ms, 2),
                 "ms_servidor": round(m.ms_servidor, 2), "estado": m.estado,
                 "sena": m.sena, "manos": m.manos}
                for m in resultado.muestras
            ]
        mediciones.append(entrada)

    return {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "escenario": escenario,
        "backend": backend,
        "clip": {
            "sena_anotada": clip.sena,
            "cuadros": len(clip),
            "fps_captura": clip.fps_captura,
            **{k: v for k, v in clip.meta.items()
               if k in {"ancho", "calidad", "espejado", "origen", "fecha"}},
        },
        "calentamiento_descartado": calentamiento,
        "max_frames_en_vuelo": MAX_FRAMES_EN_VUELO,
        "mediciones": mediciones,
    }


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mide latencia y modos de segmentación reproduciendo un clip")
    parser.add_argument("--clip", type=str, required=True, help="clip grabado con grabar_clip.py")
    parser.add_argument("--backend", type=str, default="http://localhost:8000",
                        help="dirección del backend (default: http://localhost:8000)")
    parser.add_argument("--escenario", type=str, default=None,
                        help="cómo se llama este escenario en la tabla de 14.8.1 "
                             "(default: se deduce de --backend)")
    parser.add_argument("--fps", type=float, nargs="+", default=list(FPS_POR_DEFECTO),
                        help="frecuencias de envío a medir (default: 8 15)")
    parser.add_argument("--modos", type=str, nargs="+", default=list(MODOS),
                        choices=list(MODOS), help="variantes a medir (default: las tres)")
    parser.add_argument("--repeticiones", type=int, default=1,
                        help="cuántas veces reproducir el clip por combinación (default: 1)")
    parser.add_argument("--calentamiento", type=int, default=CUADROS_DE_CALENTAMIENTO,
                        help="cuadros iniciales que no entran en los promedios "
                             f"(default: {CUADROS_DE_CALENTAMIENTO})")
    parser.add_argument("--max-en-vuelo", type=int, default=MAX_FRAMES_EN_VUELO,
                        help=f"tope de cuadros sin respuesta (default: {MAX_FRAMES_EN_VUELO}, "
                             "el del cliente)")
    parser.add_argument("--output", type=str, default="ml/reports/tiempo_real.json",
                        help="dónde dejar el reporte (default: ml/reports/tiempo_real.json)")
    parser.add_argument("--recortar", type=str, default=None,
                        help="usar sólo ciertos tramos del clip, en cuadros: DESDE:HASTA, "
                             "separados por coma (por ejemplo 40:120,160:180). El último tramo "
                             "conviene que tenga las manos abajo, que es lo que cierra la seña")
    parser.add_argument("--sin-muestras", action="store_true",
                        help="no guardar el detalle cuadro por cuadro en el JSON")
    return parser


def main() -> None:
    args = construir_parser().parse_args()

    clip = leer_clip(args.clip)
    if args.recortar:
        try:
            tramos = [tuple(int(x) for x in t.split(":", 1))  # type: ignore[misc]
                      for t in args.recortar.split(",")]
        except ValueError as exc:
            raise SystemExit("--recortar espera DESDE:HASTA[,DESDE:HASTA] en cuadros, "
                             f"no {args.recortar!r}") from exc
        enteros = len(clip)
        clip = recortar_clip(clip, tramos)
        print(f"[recorte] tramos {args.recortar}: {len(clip)} cuadros de {enteros}")

    escenario = args.escenario or (
        "Servidor local (mismo equipo)"
        if urlparse(args.backend if "//" in args.backend else f"http://{args.backend}").hostname
        in {"localhost", "127.0.0.1", "::1"}
        else urlparse(args.backend).hostname or args.backend)

    print(f"Clip: {args.clip}")
    print(f"  seña anotada: {clip.sena}")
    print(f"  {len(clip)} cuadros a {clip.fps_captura:0.1f} fps "
          f"({len(clip) / clip.fps_captura:0.1f} s)" if clip.fps_captura else
          f"  {len(clip)} cuadros")
    print(f"Backend: {args.backend}  ({escenario})")
    print()

    print("Midiendo:")
    try:
        resultados = asyncio.run(medir_todo(
            backend=args.backend, clip=clip, modos=args.modos, frecuencias=args.fps,
            repeticiones=max(1, args.repeticiones), max_en_vuelo=args.max_en_vuelo))
    except (OSError, RuntimeError) as exc:
        print()
        print(f"No se pudo medir: {exc}")
        print("¿Está levantado el backend? Probá: curl http://localhost:8000/health")
        raise SystemExit(1) from exc

    avisos = advertencias(resultados, clip, args.fps)
    if avisos:
        print()
        print("== Avisos: esta medición no se puede leer como está ==")
        for aviso in avisos:
            print(f"  - {aviso}")

    print()
    print("== 14.8.1 Latencia ==")
    print(tabla_latencia(resultados, escenario, args.fps))
    print()
    print("== 14.8.2 Variantes de segmentación ==")
    print(tabla_modos(resultados, args.modos, args.fps))

    reporte = construir_reporte(resultados, clip, args.backend, escenario,
                               args.calentamiento, not args.sin_muestras)
    reporte["avisos"] = avisos
    destino = Path(args.output)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"Reporte en {destino}")


if __name__ == "__main__":
    main()
