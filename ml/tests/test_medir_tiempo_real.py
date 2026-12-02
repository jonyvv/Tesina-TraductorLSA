# -*- coding: utf-8 -*-
"""
Tests del arnés de medición en tiempo real (`ml/medir_tiempo_real.py` y `ml/clip.py`).

Lo que se verifica es justo lo que no se ve al mirar un número de latencia: que
el arnés le mande al backend **lo mismo que le manda el cliente**. Si el salteo
de cuadros, el espejado o la contrapresión no coinciden, las mediciones salen
igual de prolijas pero son de otro sistema.

Los tests de apareo y contrapresión corren contra un servidor WebSocket de
mentira, que contesta un JSON por cuadro como el backend real: así se prueba el
arnés sin MediaPipe, sin modelo y sin cámara.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "ml"))

from clip import (  # noqa: E402
    ANCHO_ENVIO,
    Clip,
    codificar_cuadro,
    guardar_clip,
    leer_clip,
)
from grabar_clip import diagnostico_camara  # noqa: E402
from medir_tiempo_real import (  # noqa: E402
    MODOS,
    Muestra,
    Resultado,
    advertencias,
    indices_a_enviar,
    medir_combinacion,
    recortar_clip,
    url_websocket,
)

try:
    from websockets.asyncio.server import serve as ws_serve
except ImportError:  # pragma: no cover
    from websockets.server import serve as ws_serve  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Codificación de los cuadros
# ---------------------------------------------------------------------------

def _cuadro_asimetrico(ancho: int = 640, alto: int = 480) -> np.ndarray:
    """Un cuadro con la mitad izquierda blanca, para poder ver el espejado."""
    frame = np.zeros((alto, ancho, 3), dtype=np.uint8)
    frame[:, : ancho // 2] = 255
    return frame


class TestCodificarCuadro:
    def test_espeja_el_cuadro(self):
        """El contrato ESPEJADO_CANONICO: lo que sale tiene que estar espejado.

        Es el error que no da error: si el arnés mandara el cuadro crudo,
        MediaPipe asignaría la handedness al revés y las features caerían en el
        slot de la otra mano. La medición saldría igual, pero midiendo peor
        exactitud de la que el sistema tiene de verdad.
        """
        datos = codificar_cuadro(_cuadro_asimetrico())
        decodificado = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)

        alto, ancho = decodificado.shape[:2]
        izquierda = decodificado[alto // 2, : ancho // 4].mean()
        derecha = decodificado[alto // 2, -ancho // 4:].mean()

        assert derecha > izquierda, "la mitad blanca tiene que haber quedado a la derecha"

    def test_escala_al_ancho_del_cliente(self):
        datos = codificar_cuadro(_cuadro_asimetrico(1280, 720))
        decodificado = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)

        assert decodificado.shape[1] == ANCHO_ENVIO
        # Proporción conservada: 1280x720 -> 480x270
        assert decodificado.shape[0] == pytest.approx(270, abs=1)

    def test_un_cuadro_vacio_es_un_error(self):
        with pytest.raises(ValueError):
            codificar_cuadro(np.zeros((0, 0, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------
# Formato del clip
# ---------------------------------------------------------------------------

class TestClip:
    def test_ida_y_vuelta_conserva_los_bytes_y_el_orden(self, tmp_path):
        cuadros = [f"cuadro-{i}".encode() for i in range(12)]
        destino = guardar_clip(tmp_path / "c.zip", cuadros, {"sena": "Verde", "fps_captura": 30})

        leido = leer_clip(destino)

        assert leido.cuadros == cuadros, "el orden de captura ES la señal del clip"
        assert leido.sena == "Verde"
        assert leido.fps_captura == 30

    def test_la_cantidad_la_escriben_los_cuadros_no_el_que_llama(self, tmp_path):
        """Un meta mentiroso no tiene que poder desincronizarse del contenido."""
        destino = guardar_clip(tmp_path / "c.zip", [b"a", b"b"], {"cuadros": 99})

        assert leer_clip(destino).meta["cuadros"] == 2

    def test_sin_cuadros_no_se_guarda(self, tmp_path):
        with pytest.raises(ValueError):
            guardar_clip(tmp_path / "c.zip", [], {})

    def test_un_zip_que_no_es_un_clip_avisa(self, tmp_path):
        import zipfile

        ruta = tmp_path / "otro.zip"
        with zipfile.ZipFile(ruta, "w") as zf:
            zf.writestr("hola.txt", "no soy un clip")

        with pytest.raises(ValueError, match="no tiene cuadros"):
            leer_clip(ruta)


# ---------------------------------------------------------------------------
# Salteo de cuadros: lo que hace el cliente frente a la cámara
# ---------------------------------------------------------------------------

class TestIndicesAEnviar:
    def test_a_la_mitad_de_la_frecuencia_manda_uno_por_medio(self):
        assert indices_a_enviar(10, fps_clip=30, fps_envio=15) == [0, 2, 4, 6, 8]

    def test_a_8_fps_sobre_30_manda_uno_de_cada_cuatro_aproximado(self):
        """El paso es 3,75: redondeado da 0, 4, 8, 11, 15... y NO 0, 4, 8, 12.

        Importa que el error no se acumule: con paso entero 4, un clip de 6
        segundos terminaría mandando la seña un 6 % más lenta de lo que fue, y
        la alineación de frecuencia mide justamente cuánto duró.
        """
        indices = indices_a_enviar(30, fps_clip=30, fps_envio=8)

        assert indices[:5] == [0, 4, 8, 11, 15]
        assert indices[-1] <= 29
        # Un segundo de clip a 8 fps son ~8 cuadros.
        assert len(indices) == pytest.approx(8, abs=1)

    def test_no_repite_el_mismo_cuadro_dos_veces_seguidas(self):
        indices = indices_a_enviar(20, fps_clip=30, fps_envio=28)

        assert all(a != b for a, b in zip(indices, indices[1:]))

    def test_pedir_mas_rapido_que_la_captura_no_inventa_cuadros(self):
        """A 15 fps sobre un clip de 10 no hay cuadros nuevos que mandar."""
        indices = indices_a_enviar(10, fps_clip=10, fps_envio=15)

        assert indices == list(range(10))

    def test_clip_vacio(self):
        assert indices_a_enviar(0, fps_clip=30, fps_envio=8) == []


# ---------------------------------------------------------------------------
# URL del WebSocket
# ---------------------------------------------------------------------------

class TestUrlWebsocket:
    @pytest.mark.parametrize("entrada,esperado", [
        ("http://localhost:8000", "ws://localhost:8000/ws/translate?modo=senas"),
        ("https://x.ngrok-free.app", "wss://x.ngrok-free.app/ws/translate?modo=senas"),
        ("ws://localhost:8000", "ws://localhost:8000/ws/translate?modo=senas"),
        ("wss://x.ngrok-free.app", "wss://x.ngrok-free.app/ws/translate?modo=senas"),
        ("localhost:8000", "ws://localhost:8000/ws/translate?modo=senas"),
    ])
    def test_traduce_el_esquema(self, entrada, esperado):
        """https tiene que ir a wss: contra el túnel, ws:// da un error de
        handshake que no dice lo que pasa."""
        assert url_websocket(entrada, "senas") == esperado

    def test_el_remuestreo_viaja_en_la_query(self):
        url = url_websocket("http://localhost:8000", "senas", "1")

        assert "modo=senas" in url and "remuestreo=1" in url

    def test_esquema_desconocido(self):
        with pytest.raises(ValueError):
            url_websocket("ftp://localhost", "senas")

    def test_las_tres_variantes_del_documento_piden_lo_que_dicen(self):
        """La variante con remuestreo tiene que pedir modo=senas, no modo=ventana:
        el backend rechaza el remuestreo con la ventana deslizante."""
        assert MODOS["ventana"] == {"modo": "ventana"}
        assert MODOS["senas"]["modo"] == "senas"
        assert MODOS["senas+remuestreo"] == {"modo": "senas", "remuestreo": "1"}


# ---------------------------------------------------------------------------
# Estadísticas
# ---------------------------------------------------------------------------

def _resultado_con(rtts: list[float], servidor: list[float]) -> Resultado:
    resultado = Resultado(modo="ventana", fps_pedido=8)
    resultado.muestras = [
        Muestra(indice=i, rtt_ms=r, ms_servidor=s)
        for i, (r, s) in enumerate(zip(rtts, servidor))
    ]
    resultado.duracion_s = max(1e-9, len(rtts) / 8)
    return resultado


class TestEstadisticas:
    def test_descarta_el_calentamiento(self):
        """Los primeros cuadros pagan la inicialización de MediaPipe y del
        primer forward de PyTorch: son reales pero no son el régimen."""
        resultado = _resultado_con([500, 500] + [20] * 8, [480, 480] + [18] * 8)

        stats = resultado.estadisticas(calentamiento=2)

        assert stats["latencia_total_ms"]["promedio"] == 20
        assert stats["calentamiento_descartado"] == 2
        assert stats["muestras_en_promedio"] == 8

    def test_con_menos_muestras_que_el_calentamiento_no_descarta_todo(self):
        """Si se descartara todo, una corrida corta informaría None y parecería
        un error del backend en vez de un clip corto."""
        resultado = _resultado_con([20, 21], [18, 19])

        stats = resultado.estadisticas(calentamiento=8)

        assert stats["latencia_total_ms"]["promedio"] == 20.5

    def test_la_red_es_la_diferencia_de_promedios_como_en_el_panel(self):
        resultado = _resultado_con([30] * 10, [21] * 10)

        assert resultado.estadisticas(calentamiento=0)["red_y_codificacion_ms"] == 9.0

    def test_la_red_nunca_es_negativa(self):
        """Los dos relojes son distintos y el redondeo puede dar -0,1: informar
        'red: -0,1 ms' haría dudar de toda la tabla."""
        resultado = _resultado_con([20] * 5, [21] * 5)

        assert resultado.estadisticas(calentamiento=0)["red_y_codificacion_ms"] == 0.0

    def test_p95_sobre_la_muestra_ordenada(self):
        resultado = _resultado_con(list(range(1, 21)), [1] * 20)

        stats = resultado.estadisticas(calentamiento=0)

        assert stats["latencia_total_ms"]["p95"] == 19
        assert stats["latencia_total_ms"]["maximo"] == 20
        assert stats["latencia_total_ms"]["mediana"] == 10.5


# ---------------------------------------------------------------------------
# Integración contra un WebSocket de mentira
# ---------------------------------------------------------------------------

async def _servidor(manejador):
    """Levanta el servidor falso en un puerto libre y devuelve (servidor, url)."""
    servidor = await ws_serve(manejador, "127.0.0.1", 0)
    puerto = next(iter(servidor.sockets)).getsockname()[1]
    return servidor, f"http://127.0.0.1:{puerto}"


def _clip(cantidad: int = 12, fps: float = 30.0) -> Clip:
    return Clip(cuadros=[f"f{i}".encode() for i in range(cantidad)],
                meta={"sena": "Verde", "fps_captura": fps})


class TestMedirCombinacion:
    def test_aparea_cada_respuesta_con_su_cuadro(self):
        """El backend contesta una vez por cuadro y en orden: la respuesta
        k-ésima es del k-ésimo cuadro enviado."""
        async def eco(ws):
            async for _ in ws:
                await ws.send(json.dumps({"seña": None, "ms_servidor": 7.5, "manos": 1}))

        async def correr():
            servidor, url = await _servidor(eco)
            try:
                return await medir_combinacion(url, _clip(12), "ventana", fps=15)
            finally:
                servidor.close()
                await servidor.wait_closed()

        resultado = asyncio.run(correr())

        assert resultado.enviados == len(indices_a_enviar(12, 30, 15))
        assert len(resultado.muestras) == resultado.enviados
        assert resultado.sin_respuesta == 0
        assert all(m.ms_servidor == 7.5 for m in resultado.muestras)
        # El round-trip contra un servidor local es chico pero no cero.
        assert all(0 < m.rtt_ms < 2000 for m in resultado.muestras)

    def test_la_contrapresion_descarta_cuadros_cuando_el_backend_se_atrasa(self):
        """Es el comportamiento que evita que la latencia crezca sin freno.

        Con el servidor tardando más que el intervalo de envío, el arnés tiene
        que descartar cuadros en vez de encolarlos, como hace el cliente.
        """
        async def lento(ws):
            async for _ in ws:
                await asyncio.sleep(0.25)
                await ws.send(json.dumps({"seña": None, "ms_servidor": 250.0}))

        async def correr():
            servidor, url = await _servidor(lento)
            try:
                return await medir_combinacion(url, _clip(30), "ventana", fps=15,
                                               max_en_vuelo=2)
            finally:
                servidor.close()
                await servidor.wait_closed()

        resultado = asyncio.run(correr())

        assert resultado.descartados > 0, "con el backend atrasado tiene que haber descartes"
        assert resultado.enviados + resultado.descartados == len(indices_a_enviar(30, 30, 15))

    def test_registra_las_senas_que_informa_el_modo_de_sena_completa(self):
        """En el modo por seña lo que importa no es el promedio por cuadro sino
        qué señas se informaron y con cuántos cuadros se clasificaron."""
        async def una_sena(ws):
            cuadros = 0
            async for _ in ws:
                cuadros += 1
                if cuadros == 3:
                    await ws.send(json.dumps({
                        "seña": "Verde", "confianza": 0.91, "ms_servidor": 30.0,
                        "estado": "sena_reconocida", "cuadros_recibidos": 16,
                        "cuadros_clasificados": 45,
                    }))
                else:
                    await ws.send(json.dumps({
                        "seña": None, "ms_servidor": 20.0, "estado": "acumulando",
                    }))

        async def correr():
            servidor, url = await _servidor(una_sena)
            try:
                return await medir_combinacion(url, _clip(12), "senas+remuestreo", fps=15)
            finally:
                servidor.close()
                await servidor.wait_closed()

        resultado = asyncio.run(correr())

        assert len(resultado.senas) == 1
        assert resultado.senas[0]["sena"] == "Verde"
        assert resultado.senas[0]["cuadros_recibidos"] == 16
        assert resultado.senas[0]["cuadros_clasificados"] == 45

    def test_un_rechazo_del_backend_se_informa_y_no_queda_como_cero_latencia(self):
        """El backend rechaza el remuestreo con la ventana deslizante mandando
        `{"error": ...}` y cerrando. Eso tiene que explotar, no devolver una
        medición vacía que parezca válida."""
        async def rechaza(ws):
            await ws.send(json.dumps({"error": "El remuestreo sólo se aplica con senas"}))
            await ws.close()

        async def correr():
            servidor, url = await _servidor(rechaza)
            try:
                return await medir_combinacion(url, _clip(12), "ventana", fps=15)
            finally:
                servidor.close()
                await servidor.wait_closed()

        with pytest.raises(RuntimeError, match="rechazó la conexión"):
            asyncio.run(correr())


# ---------------------------------------------------------------------------
# Que una toma inservible se detecte ANTES de grabarla
# ---------------------------------------------------------------------------

class TestDiagnosticoCamara:
    """REGRESIÓN. El 2/12 se grabó un clip de "Verde" con la interfaz abierta en el
    navegador, que tenía la cámara tomada. `VideoCapture` abrió igual, `read()`
    devolvió True y entregó cuadros **negros** (brillo 1-4 sobre 255) a 0,99 cuadros
    por segundo. El clip se guardó sin una queja y el error recién apareció al medir:
    MediaPipe no encontró manos en ninguno de los seis cuadros y las seis
    combinaciones informaron lo mismo. La toma se perdió entera.
    """

    def test_cuadros_negros_se_rechazan(self):
        motivo = diagnostico_camara(fps_real=30.0, brillo=3.0, fps_pedido=30.0)

        assert motivo is not None
        assert "negros" in motivo
        # El motivo tiene que nombrar la causa más común, que es la que pasó.
        assert "navegador" in motivo

    def test_muy_pocos_cuadros_por_segundo_se_rechazan(self):
        motivo = diagnostico_camara(fps_real=1.0, brillo=90.0, fps_pedido=30.0)

        assert motivo is not None
        assert "cuadros por segundo" in motivo

    def test_el_caso_real_del_2_12(self):
        """Los números exactos de aquel clip tienen que dar rechazo."""
        assert diagnostico_camara(fps_real=0.99, brillo=3.3, fps_pedido=30.0) is not None

    def test_una_camara_sana_pasa(self):
        assert diagnostico_camara(fps_real=34.0, brillo=97.0, fps_pedido=30.0) is None

    def test_una_camara_apenas_lenta_pasa(self):
        """24 de 30 es una cámara normal con poca luz: molesta, pero el clip sirve.
        El control es para lo que no sirve, no para lo imperfecto."""
        assert diagnostico_camara(fps_real=24.0, brillo=60.0, fps_pedido=30.0) is None


class TestAdvertencias:
    def test_un_clip_sin_manos_se_avisa(self):
        resultado = Resultado(modo="ventana", fps_pedido=8)
        resultado.muestras = [Muestra(indice=i, rtt_ms=16.0, ms_servidor=15.0, manos=0)
                              for i in range(20)]
        resultado.duracion_s = 2.5

        avisos = advertencias({("ventana", 8.0): resultado}, _clip(60, 30.0), [8.0])

        assert any("NINGÚN cuadro" in a for a in avisos)

    def test_un_clip_con_manos_no_se_avisa(self):
        resultado = Resultado(modo="ventana", fps_pedido=8)
        resultado.muestras = [Muestra(indice=i, rtt_ms=16.0, ms_servidor=15.0, manos=1)
                              for i in range(20)]
        resultado.duracion_s = 2.5

        avisos = advertencias({("ventana", 8.0): resultado}, _clip(60, 30.0), [8.0])

        assert not any("NINGÚN cuadro" in a for a in avisos)

    def test_un_clip_mas_lento_que_el_envio_se_avisa(self):
        """Fue el otro problema del clip del 2/12: 0,99 fps reproducido a 8 y a 15."""
        resultado = Resultado(modo="ventana", fps_pedido=8)
        resultado.muestras = [Muestra(indice=i, rtt_ms=16.0, ms_servidor=15.0, manos=1)
                              for i in range(20)]
        resultado.duracion_s = 2.5

        avisos = advertencias({("ventana", 8.0): resultado}, _clip(6, 0.99), [8.0, 15.0])

        assert any("no hay cuadros para saltear" in a for a in avisos)

    def test_una_medicion_toda_de_calentamiento_se_avisa(self):
        resultado = Resultado(modo="ventana", fps_pedido=8)
        resultado.muestras = [Muestra(indice=i, rtt_ms=16.0, ms_servidor=15.0, manos=1)
                              for i in range(6)]
        resultado.duracion_s = 0.75

        avisos = advertencias({("ventana", 8.0): resultado}, _clip(60, 30.0), [8.0])

        assert any("calentamiento" in a for a in avisos)

    def test_una_medicion_sana_no_avisa_nada(self):
        resultado = Resultado(modo="ventana", fps_pedido=8)
        resultado.muestras = [Muestra(indice=i, rtt_ms=16.0, ms_servidor=15.0, manos=1)
                              for i in range(48)]
        resultado.duracion_s = 6.0

        assert advertencias({("ventana", 8.0): resultado}, _clip(180, 30.0), [8.0]) == []


class TestRecortarClip:
    """El recorte prueba la hipótesis de 14.8.2: que lo que arruina la segmentación
    por seña sea el movimiento de subir y bajar los brazos, ausente en LSA64."""

    def test_se_queda_con_el_tramo_pedido(self):
        recortado = recortar_clip(_clip(100, 30.0), [(40, 70)])

        assert len(recortado) == 30
        assert recortado.cuadros[0] == b"f40"
        assert recortado.cuadros[-1] == b"f69"

    def test_conserva_la_frecuencia_de_captura(self):
        """Si se perdiera, el salteo de cuadros del reproductor cambiaría y el
        recorte dejaría de ser comparable con la corrida entera."""
        assert recortar_clip(_clip(100, 30.0), [(10, 50)]).fps_captura == 30.0

    def test_deja_constancia_del_recorte(self):
        meta = recortar_clip(_clip(100, 30.0), [(10, 50)]).meta

        assert meta["recorte"] == [[10, 50]]
        assert meta["cuadros"] == 40

    def test_los_limites_se_acotan_al_clip(self):
        assert len(recortar_clip(_clip(50, 30.0), [(-10, 999)])) == 50

    def test_un_recorte_vacio_es_un_error(self):
        with pytest.raises(ValueError):
            recortar_clip(_clip(50, 30.0), [(30, 30)])

    def test_concatena_varios_tramos(self):
        """El caso que hace falta: el núcleo de la seña más una cola con las manos
        abajo, que es lo único que dispara el cierre en el modo de seña completa.
        Sin ese segundo tramo el recorte no clasifica nunca."""
        recortado = recortar_clip(_clip(200, 30.0), [(40, 70), (180, 190)])

        assert len(recortado) == 40
        assert recortado.cuadros[29] == b"f69"
        assert recortado.cuadros[30] == b"f180"
