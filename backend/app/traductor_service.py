# -*- coding: utf-8 -*-
"""
backend/app/traductor_service.py

Orquesta preprocesado + modelo, tal como aparece en el diagrama de clases
(`TraductorService: preprocesador, modelo, procesar(), traducir(), historial()`).

REFINAMIENTO respecto al diagrama original (ver docs/ARQUITECTURA.md §2):
el suavizado y el historial se movieron a una clase aparte, `SesionTraduccion`,
que se instancia UNA POR CONEXIÓN WebSocket. En el diagrama, `TraductorService`
guardaba el buffer como atributo propio; como el servicio se construye una sola
vez al arrancar la app y se comparte entre todos los clientes, ese buffer era
estado global: dos usuarios simultáneos se mezclaban las predicciones, y la
llamada a `reiniciar_buffer()` de uno le borraba el suavizado al otro.

`TraductorService` queda entonces sin estado mutable (solo preprocesador +
modelo, ambos compartibles), y todo lo que es "conversación con un cliente"
vive en `SesionTraduccion`. Eso incluye la ventana de frames de los modelos
dinámicos (la BiLSTM de LSA64): igual que el buffer de suavizado, es estado de
UNA conversación, y compartirla entre conexiones mezclaría las señas de dos
personas dentro de la misma secuencia.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .frame import Frame
from .modelo_lse import ModeloLSE
from .prediccion import Prediccion
from .preprocesador import Preprocesador

# Se importa desde el módulo compartido para no duplicar el criterio de
# serialización de landmarks entre captura y backend.
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.features import landmarks_para_overlay, remuestrear_secuencia  # noqa: E402

# --- Modos de segmentación ---------------------------------------------------
# Cómo se decide QUÉ tramo de video se clasifica. Es la diferencia más grande
# entre las condiciones del entrenamiento y las del uso en tiempo real
# (sección 14.8.2 de la tesina):
#
# - MODO_VENTANA: ventana deslizante de `ventana_inferencia` cuadros, que se
#   clasifica en cada cuadro nuevo. Es el modo histórico y el que queda por
#   omisión. Da una predicción por cuadro, pero clasifica tramos recortados en
#   cualquier punto de la seña, que no es como se entrenó el modelo.
# - MODO_SENAS: acumula mientras haya manos a la vista y clasifica la secuencia
#   COMPLETA al bajarlas, que es exactamente la unidad con la que se entrenó
#   (un video de LSA64 = una seña entera). Da una predicción por seña.
#
# Los dos conviven para poder medirlos uno contra otro sin reiniciar el backend:
# el modo se elige por `LSA_MODO_SEGMENTACION` o por `?modo=` en el WebSocket.
MODO_VENTANA = "ventana"
MODO_SENAS = "senas"
MODOS = (MODO_VENTANA, MODO_SENAS)

# Cuadros seguidos sin manos que cierran una seña. Con 3 cuadros a 8 fps son
# ~375 ms: suficiente para no cortar la seña porque MediaPipe perdió la mano en
# un cuadro suelto (pasa seguido, ver sección 9.10) y poco como pausa entre
# señas.
CUADROS_SIN_MANOS_PARA_CERRAR = 3

# Techo de cuadros por seña. Si alguien se queda con las manos arriba, sin este
# corte no se clasificaría nunca: al llegar al techo se clasifica lo acumulado y
# se arranca de nuevo. 48 cuadros son 6 s a 8 fps y 3,2 s a 15 fps, holgado
# frente a las señas de LSA64, que duran entre 1 y 3 s.
MAX_CUADROS_POR_SENA = 48

# Cuánto se sigue informando la última seña reconocida. Sin esto el cliente la
# recibiría en un único cuadro (125 ms a 8 fps) y no habría tiempo de leerla.
SOSTENER_RESULTADO_S = 1.5


# Alineación de frecuencia. El modelo se entrenó con 30 cuadros por segundo de
# video y el cliente envía 8 ó 15: una seña de un segundo ocupa 30 cuadros en el
# entrenamiento y 8 en la aplicación, así que el modelo la ve "acelerada" (la
# acción (a) de la sección 14.8.2). Con el modo por seña se puede corregir sin
# reentrenar: se mide cuánto duró la seña y se la remuestrea al largo que
# tendría a la frecuencia del entrenamiento. Queda apagado por omisión para que
# se lo pueda medir contra el modo sin remuestrear.
REMUESTREO_POR_OMISION = False


def modo_valido(valor: str | None, por_omision: str = MODO_VENTANA) -> str:
    """Normaliza un modo de segmentación; lanza ValueError si no existe."""
    if valor is None or not str(valor).strip():
        return por_omision
    modo = str(valor).strip().lower()
    if modo not in MODOS:
        raise ValueError(
            f"Modo de segmentación inválido: {valor!r}. Válidos: {', '.join(MODOS)}."
        )
    return modo


@dataclass
class Extraccion:
    """Lo que sale de MediaPipe para UN cuadro, antes de clasificar nada."""
    vector: np.ndarray
    hay_manos: bool
    landmarks: list[dict] = field(default_factory=list)
    manos_detectadas: int = 0


@dataclass
class ResultadoFrame:
    """Todo lo que produce el pipeline para UN frame.

    En el diagrama de clases `procesar()` devolvía solo una `Prediccion`. Se
    amplió porque el cliente también necesita los landmarks (para dibujar el
    overlay sobre el video) y el tiempo de cómputo (para medir latencia, ver
    docs/ARQUITECTURA.md §9). Volver a correr MediaPipe para obtenerlos sería
    duplicar la parte más cara del pipeline, así que se devuelven de una.
    """
    prediccion: Prediccion
    landmarks: list[dict] = field(default_factory=list)
    manos_detectadas: int = 0


# Condicion de operacion. No son numeros de gusto: salen de la grilla de
# ml/reports/tiempo_real_video04_*.json sobre el modelo servido. Con la ventana
# de 8 y buffer 10 anteriores, el sistema reconocia 28,8% de las senas punta a
# punta; con ventana de 15 (1 s a 15 cps) y buffer 3, 68,4%. El cliente tiene
# que mandar a 15 cps para que la ventana represente un segundo.
VENTANA_INFERENCIA = 15
TAM_BUFFER_SUAVIZADO = 3


class TraductorService:
    """Sin estado por cliente: se puede compartir entre todas las conexiones."""

    def __init__(self, preprocesador: Preprocesador, modelo: ModeloLSE,
                 tam_buffer_suavizado: int = TAM_BUFFER_SUAVIZADO,
                 ventana_inferencia: int = VENTANA_INFERENCIA,
                 modo: str = MODO_VENTANA,
                 cuadros_para_cerrar: int = CUADROS_SIN_MANOS_PARA_CERRAR,
                 max_cuadros_sena: int = MAX_CUADROS_POR_SENA,
                 remuestreo: bool = REMUESTREO_POR_OMISION):
        self.preprocesador = preprocesador
        self.modelo = modelo
        self.tam_buffer_suavizado = tam_buffer_suavizado
        # La ventana que pide el checkpoint (su min_seq_len) es un piso, no la
        # ventana a usar: es el largo minimo con que se entreno. Se respeta ese
        # piso y por encima manda la configuracion medida. Con un modelo
        # estatico `ventana_inferencia` del modelo es 1 y la ventana no se usa,
        # asi que no se toca.
        if modelo.requiere_secuencia:
            self.ventana_inferencia = max(modelo.ventana_inferencia, ventana_inferencia)
        else:
            self.ventana_inferencia = modelo.ventana_inferencia
        self.modo = modo_valido(modo)
        self.cuadros_para_cerrar = max(1, int(cuadros_para_cerrar))
        self.max_cuadros_sena = max(1, int(max_cuadros_sena))
        self.remuestreo = bool(remuestreo)

    def extraer(self, frame: Frame) -> Extraccion:
        """Decodifica el cuadro y corre MediaPipe. Es la parte cara del pipeline
        y la comparten los dos modos de segmentación, así que vive acá y no
        dentro de uno de ellos."""
        resultado = self.preprocesador.extraer_mano(frame.a_array())
        return Extraccion(
            vector=resultado.vector,
            hay_manos=bool(resultado.any_hand_present()),
            landmarks=landmarks_para_overlay(resultado.raw_result),
            manos_detectadas=int(resultado.left_present) + int(resultado.right_present),
        )

    def procesar(self, frame: Frame, secuencia: deque | None = None) -> ResultadoFrame:
        """Pipeline completo para UN frame: decodificar -> extraer mano ->
        predecir. No aplica suavizado (eso lo hace `SesionTraduccion.traducir`,
        que es el punto de entrada real desde el WebSocketHandler).

        `secuencia` es la ventana de frames de la sesión que llama. La recibe
        por parámetro en vez de guardarla: así el servicio sigue sin estado y
        dos conexiones no se pisan la secuencia (mismo motivo que el buffer de
        suavizado). Solo la usan los modelos dinámicos.
        """
        extraccion = self.extraer(frame)

        def _resultado(prediccion: Prediccion) -> ResultadoFrame:
            return ResultadoFrame(
                prediccion=prediccion,
                landmarks=extraccion.landmarks,
                manos_detectadas=extraccion.manos_detectadas,
            )

        if not extraccion.hay_manos:
            # Sin manos se corta la seña: la ventana acumulada dejó de ser una
            # secuencia continua, así que arrancar de cero es lo correcto.
            if secuencia is not None:
                secuencia.clear()
            return _resultado(Prediccion.vacia(umbral=self.modelo.umbral_confianza))

        if self.modelo.requiere_secuencia:
            if secuencia is None:
                raise RuntimeError(
                    "El modelo cargado necesita una ventana de frames. Usá "
                    "`servicio.nueva_sesion().traducir(...)` en vez de llamar a "
                    "`procesar()` suelto."
                )
            secuencia.append(extraccion.vector)
            # Hasta no llenar la ventana no hay con qué predecir. Se devuelve
            # una predicción vacía, pero CON los landmarks: el overlay tiene que
            # dibujarse desde el primer frame igual.
            if len(secuencia) < secuencia.maxlen:
                return _resultado(Prediccion.vacia(umbral=self.modelo.umbral_confianza))
            ventana = np.asarray(list(secuencia), dtype=np.float32)
            return _resultado(self.modelo.predecir_secuencia(ventana))

        return _resultado(self.modelo.predecir(extraccion.vector))

    def nueva_sesion(self, modo: str | None = None,
                     cuadros_para_cerrar: int | None = None,
                     remuestreo: bool | None = None) -> "SesionTraduccion":
        """Crea el estado de suavizado/historial para una conexión nueva.

        `modo` permite que una conexión use un modo de segmentación distinto del
        que trae el servicio, que es lo que hace falta para medir los dos modos
        uno contra otro sin reiniciar el backend."""
        return SesionTraduccion(
            servicio=self,
            tam_buffer=self.tam_buffer_suavizado,
            modo=modo_valido(modo, por_omision=self.modo),
            cuadros_para_cerrar=(self.cuadros_para_cerrar if cuadros_para_cerrar is None
                                 else max(1, int(cuadros_para_cerrar))),
            remuestreo=(self.remuestreo if remuestreo is None else bool(remuestreo)),
        )


class SesionTraduccion:
    """Estado de UNA conexión WebSocket: buffer de suavizado + ventana + historial."""

    def __init__(self, servicio: TraductorService, tam_buffer: int = TAM_BUFFER_SUAVIZADO,
                 modo: str = MODO_VENTANA,
                 cuadros_para_cerrar: int = CUADROS_SIN_MANOS_PARA_CERRAR,
                 sostener_resultado_s: float = SOSTENER_RESULTADO_S,
                 remuestreo: bool = REMUESTREO_POR_OMISION):
        self.servicio = servicio
        self.modo = modo_valido(modo)
        self.remuestreo = bool(remuestreo)
        self._cuadros_para_cerrar = max(1, int(cuadros_para_cerrar))
        self._sostener_s = float(sostener_resultado_s)
        # Estado del modo "senas": la seña que se está acumulando, cuántos
        # cuadros seguidos vinieron sin manos, y la última seña reconocida con
        # hasta cuándo se la sigue informando.
        self._sena: list[np.ndarray] = []
        # Momento en que llegó cada cuadro de la seña en curso, para saber a qué
        # frecuencia está enviando este cliente.
        self._tiempos: list[float] = []
        self._sin_manos = 0
        self._cuadros_recibidos = 0
        self._cuadros_clasificados = 0
        self._ultima: Prediccion | None = None
        self._sostener_hasta = 0.0
        # Buffer de suavizado por voto mayoritario: estabiliza la predicción
        # entre frames consecutivos (mismo patrón que el prototipo de escritorio,
        # que sí acertó en esta parte de la UX).
        self._buffer: deque[tuple[str | None, float]] = deque(maxlen=tam_buffer)
        # Ventana de features para los modelos dinámicos. Con un modelo estático
        # `ventana_inferencia` es 1 y la ventana no se usa.
        self._secuencia: deque = deque(maxlen=max(1, servicio.ventana_inferencia))
        self._historial: list[Prediccion] = []

    def traducir(self, datos: bytes) -> dict:
        """Punto de entrada usado por el WebSocketHandler (ver diagrama de
        secuencia: `traducir(frame)` -> ... -> `resultado dict`)."""
        if self.modo == MODO_SENAS:
            return self._traducir_sena(datos)
        return self._traducir_ventana(datos)

    def _traducir_sena(self, datos: bytes) -> dict:
        """Modo "senas": acumula mientras haya manos y clasifica la secuencia
        completa al bajarlas, que es la unidad con la que se entrenó el modelo.

        Devuelve una predicción por seña, no una por cuadro. Entre señas informa
        la última reconocida durante `sostener_resultado_s` para que el cliente
        tenga tiempo de mostrarla, y después vuelve a vacío. Eso encaja con cómo
        el cliente acumula el texto: agrega la seña una sola vez y se rehabilita
        cuando la predicción deja de ser válida.
        """
        inicio = time.perf_counter()
        extraccion = self.servicio.extraer(Frame(datos=datos))

        cerrada: Prediccion | None = None
        motivo = ""
        if extraccion.hay_manos:
            self._sin_manos = 0
            self._sena.append(extraccion.vector)
            self._tiempos.append(time.monotonic())
            if len(self._sena) >= self.servicio.max_cuadros_sena:
                cerrada, motivo = self._cerrar_sena()
        else:
            self._sin_manos += 1
            if self._sena and self._sin_manos >= self._cuadros_para_cerrar:
                cerrada, motivo = self._cerrar_sena()

        if cerrada is not None and cerrada.es_valida():
            self._ultima = cerrada
            self._sostener_hasta = time.monotonic() + self._sostener_s
            self._historial.append(cerrada)
            estado = "sena_reconocida"
        elif cerrada is not None:
            estado = "sena_poco_confiable"
        elif motivo == "corta":
            estado = "sena_corta"
        elif extraccion.hay_manos:
            estado = "acumulando"
        else:
            estado = "esperando"

        if estado == "sena_reconocida":
            # El cuadro que cierra la seña informa la seña, siempre: el sostén
            # es para los cuadros siguientes, y con sostén 0 la seña se informa
            # una sola vez en vez de no informarse nunca.
            prediccion = self._ultima
        elif self._ultima is not None and time.monotonic() < self._sostener_hasta:
            prediccion = self._ultima
        else:
            self._ultima = None
            prediccion = Prediccion.vacia(umbral=self.servicio.modelo.umbral_confianza)

        respuesta = prediccion.a_dict()
        respuesta["landmarks"] = extraccion.landmarks
        respuesta["manos"] = extraccion.manos_detectadas
        respuesta["modo"] = MODO_SENAS
        respuesta["estado"] = estado
        respuesta["cuadros_sena"] = len(self._sena)
        respuesta["remuestreo"] = self.remuestreo
        if cerrada is not None:
            # Cuántos cuadros se le pasaron al modelo. Con remuestreo no es la
            # cantidad que llegó de la cámara, y la diferencia entre los dos
            # números es justamente lo que hay que mirar al medir.
            respuesta["cuadros_recibidos"] = self._cuadros_recibidos
            respuesta["cuadros_clasificados"] = self._cuadros_clasificados
        respuesta["ms_servidor"] = round((time.perf_counter() - inicio) * 1000, 2)
        return respuesta

    def _cerrar_sena(self) -> tuple[Prediccion | None, str]:
        """Clasifica la seña acumulada y arranca una nueva.

        Una seña con menos cuadros que `ventana_inferencia` se descarta sin
        clasificar, que es el mismo criterio con el que se filtraron las
        secuencias del entrenamiento (sección 9.10): abajo de ese largo el
        modelo nunca vio nada.
        """
        cuadros, self._sena = self._sena, []
        tiempos, self._tiempos = self._tiempos, []
        self._sin_manos = 0
        self._cuadros_recibidos = len(cuadros)
        self._cuadros_clasificados = 0
        if not cuadros:
            return None, "corta"

        secuencia = np.asarray(cuadros, dtype=np.float32)
        if self.remuestreo:
            secuencia = self._alinear_frecuencia(secuencia, tiempos)

        # El largo mínimo se mide sobre la secuencia que va a clasificarse. Con
        # remuestreo eso es lo correcto: una seña de medio segundo son 4 cuadros
        # a 8 fps —y se descartaría— pero 15 a la frecuencia del entrenamiento,
        # que es largo de sobra. Lo que el mínimo quiere descartar es una seña
        # demasiado BREVE, no una enviada a poca frecuencia.
        minimo = max(1, self.servicio.modelo.ventana_inferencia)
        if len(secuencia) < minimo:
            return None, "corta"

        self._cuadros_clasificados = len(secuencia)
        return self.servicio.modelo.predecir_secuencia(secuencia), "ok"

    def _alinear_frecuencia(self, secuencia: np.ndarray, tiempos: list[float]) -> np.ndarray:
        """Lleva la seña al largo que tendría a la frecuencia del entrenamiento.

        La frecuencia de envío se mide acá y no se la pregunta al cliente a
        propósito: lo que importa es a qué ritmo llegan los cuadros de verdad,
        que es lo que el modelo ve. Un cliente configurado en 15 cuadros por
        segundo que solo logra 9 tiene que remuestrearse como 9.

        Los tiempos se toman al llegar el cuadro al servidor, no al capturarse,
        así que el jitter de la red mete ruido cuadro a cuadro; sobre una seña
        entera, que es el único lugar donde se usa, se promedia.
        """
        fps_entrenamiento = self.servicio.modelo.cuadros_por_segundo_entrenamiento
        if not fps_entrenamiento or len(tiempos) < 2:
            return secuencia
        duracion = tiempos[-1] - tiempos[0]
        if duracion <= 0:
            return secuencia

        # `duracion` cubre los intervalos entre cuadros, que son uno menos que
        # los cuadros: una seña de 1 s a 30 cuadros por segundo son 31 muestras.
        largo = int(round(duracion * fps_entrenamiento)) + 1
        techo = self.servicio.modelo.max_cuadros_entrenamiento
        if techo:
            # No tiene sentido pasarle una secuencia más larga que la más larga
            # con la que se entrenó.
            largo = min(largo, techo)
        return remuestrear_secuencia(secuencia, max(1, largo))

    def _traducir_ventana(self, datos: bytes) -> dict:
        inicio = time.perf_counter()

        frame = Frame(datos=datos)
        resultado_frame = self.servicio.procesar(frame, secuencia=self._secuencia)

        etiqueta, confianza, estabilidad = self._suavizar(resultado_frame.prediccion)

        prediccion_final = Prediccion(
            etiqueta=etiqueta,
            confianza=confianza,
            umbral=self.servicio.modelo.umbral_confianza,
            estabilidad=estabilidad,
        )

        if prediccion_final.es_valida():
            self._historial.append(prediccion_final)

        respuesta = prediccion_final.a_dict()
        respuesta["landmarks"] = resultado_frame.landmarks
        respuesta["manos"] = resultado_frame.manos_detectadas
        respuesta["modo"] = MODO_VENTANA
        # Tiempo de cómputo del servidor. Restándoselo al round-trip que mide el
        # cliente se obtiene el costo de red + codificación, que son dos cosas
        # distintas y conviene poder separarlas al medir (ver ARQUITECTURA.md §9).
        respuesta["ms_servidor"] = round((time.perf_counter() - inicio) * 1000, 2)
        return respuesta

    def _suavizar(self, prediccion: Prediccion) -> tuple[str | None, float, float]:
        """Voto mayoritario sobre las últimas N predicciones.

        Devuelve (etiqueta, confianza_del_modelo, estabilidad).

        Dos cambios respecto a la versión anterior:

        1. Ahora se registra TAMBIÉN el frame sin seña válida (como `None`). Antes
           solo se agregaban las predicciones válidas, así que el buffer nunca se
           vaciaba: bajabas las manos y el backend seguía reportando la última seña
           con `valida: true` para siempre. Metiendo los `None` al voto, el
           resultado decae solo cuando dejás de hacer la seña.

        2. Se separan dos números que antes viajaban con el mismo nombre y se
           comparaban contra el mismo umbral, aunque miden cosas distintas:
             - `confianza`   -> qué tan seguro está el MODELO (probabilidad media
                                de los frames que votaron por la etiqueta ganadora)
             - `estabilidad` -> qué tan consistente fue la detección en el TIEMPO
                                (proporción de votos de la ganadora en el buffer)
           Sirven además como dos métricas distintas para la sección de resultados.
        """
        if prediccion.es_valida():
            self._buffer.append((prediccion.etiqueta, prediccion.confianza))
        else:
            self._buffer.append((None, 0.0))

        # Hasta no tener suficientes muestras, no arriesgamos una etiqueta.
        minimo = max(3, (self._buffer.maxlen or 0) // 2)
        if len(self._buffer) < minimo:
            return None, 0.0, 0.0

        etiquetas = [etq for etq, _ in self._buffer]
        ganadora = max(set(etiquetas), key=etiquetas.count)
        votos = etiquetas.count(ganadora)
        estabilidad = votos / len(etiquetas)

        if ganadora is None:
            return None, 0.0, estabilidad

        confianzas = [c for etq, c in self._buffer if etq == ganadora]
        confianza_media = sum(confianzas) / len(confianzas)
        return ganadora, confianza_media, estabilidad

    def historial(self) -> list[dict]:
        return [p.a_dict() for p in self._historial]

    def reiniciar_buffer(self) -> None:
        self._buffer.clear()
        self._secuencia.clear()
        self._sena.clear()
        self._tiempos.clear()
        self._sin_manos = 0
        self._cuadros_recibidos = 0
        self._cuadros_clasificados = 0
        self._ultima = None
        self._sostener_hasta = 0.0
