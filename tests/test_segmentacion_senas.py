# -*- coding: utf-8 -*-
"""
Tests del modo de segmentación por seña (backend/app/traductor_service.py).

El modo histórico clasifica una ventana deslizante de N cuadros en cada cuadro
nuevo; el modo "senas" acumula mientras haya manos a la vista y clasifica la
secuencia completa al bajarlas, que es la unidad con la que se entrenó el modelo
(un video de LSA64 = una seña entera). Lo que se verifica acá es el criterio de
corte, porque es donde está toda la lógica nueva: cuándo se cierra una seña,
cuándo se descarta por corta, qué recibe el modelo y qué se le informa al
cliente.

Con dobles de prueba: sin cámara, sin MediaPipe y sin modelo entrenado.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

import backend.app.traductor_service as servicio_mod  # noqa: E402
from backend.app.prediccion import Prediccion  # noqa: E402
from backend.app.traductor_service import (  # noqa: E402
    MODO_SENAS,
    MODO_VENTANA,
    TraductorService,
    modo_valido,
)
from common.features import FEATURE_VECTOR_LENGTH, FeatureExtractionResult  # noqa: E402

FRAME_JPEG = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))[1].tobytes()


def _resultado_mediapipe_falso(hay_mano: bool):
    if not hay_mano:
        return SimpleNamespace(hand_landmarks=[], handedness=[])
    puntos = [SimpleNamespace(x=i / 21, y=i / 21, z=0.0) for i in range(21)]
    return SimpleNamespace(
        hand_landmarks=[puntos],
        handedness=[[SimpleNamespace(category_name="Left", score=0.99)]],
    )


class PreprocesadorFalso:
    """Manos presentes o ausentes a voluntad, y un vector distinto por cuadro
    para poder reconocer después qué cuadros entraron en la secuencia."""

    def __init__(self):
        self.hay_mano = True
        self.n = 0

    def extraer_mano(self, _arr):
        self.n += 1
        vector = np.full(FEATURE_VECTOR_LENGTH, float(self.n), dtype=np.float32)
        return FeatureExtractionResult(
            vector=vector,
            left_present=self.hay_mano,
            right_present=False,
            raw_result=_resultado_mediapipe_falso(self.hay_mano),
        )


class ModeloSecuenciaFalso:
    """BiLSTM de juguete: registra cada secuencia que le mandan a clasificar."""

    requiere_secuencia = True

    def __init__(self, umbral=0.6, ventana=4, confianza=0.9,
                 fps_entrenamiento=30.0, max_cuadros=None):
        self.umbral_confianza = umbral
        self.ventana_inferencia = ventana
        self.cuadros_por_segundo_entrenamiento = fps_entrenamiento
        self.max_cuadros_entrenamiento = max_cuadros
        self.etiqueta = "Verde"
        self.confianza = confianza
        self.secuencias: list[np.ndarray] = []

    def predecir(self, _features):
        raise AssertionError("en modo senas no se clasifica cuadro a cuadro")

    def predecir_secuencia(self, secuencia):
        self.secuencias.append(np.asarray(secuencia))
        return Prediccion(etiqueta=self.etiqueta, confianza=self.confianza,
                          umbral=self.umbral_confianza)


@pytest.fixture
def armar():
    """Devuelve una fábrica (preprocesador, modelo, sesión) configurable."""
    def _armar(ventana=4, confianza=0.9, sostener=0.0, cerrar=3, max_cuadros=48,
               remuestreo=False, fps_entrenamiento=30.0, max_cuadros_entrenamiento=None):
        prep = PreprocesadorFalso()
        modelo = ModeloSecuenciaFalso(ventana=ventana, confianza=confianza,
                                      fps_entrenamiento=fps_entrenamiento,
                                      max_cuadros=max_cuadros_entrenamiento)
        servicio = TraductorService(preprocesador=prep, modelo=modelo,
                                    modo=MODO_SENAS,
                                    cuadros_para_cerrar=cerrar,
                                    max_cuadros_sena=max_cuadros,
                                    remuestreo=remuestreo)
        sesion = servicio.nueva_sesion()
        sesion._sostener_s = sostener
        return prep, modelo, sesion
    return _armar


def correr(prep, sesion, patron: str) -> list[dict]:
    """Corre una tira de cuadros: 'm' = con manos, '.' = sin manos."""
    respuestas = []
    for c in patron:
        prep.hay_mano = c == "m"
        respuestas.append(sesion.traducir(FRAME_JPEG))
    return respuestas


class TestModoValido:
    def test_normaliza(self):
        assert modo_valido("  SENAS ") == MODO_SENAS
        assert modo_valido(None) == MODO_VENTANA
        assert modo_valido("", por_omision=MODO_SENAS) == MODO_SENAS

    def test_rechaza_lo_que_no_existe(self):
        with pytest.raises(ValueError, match="Modo de segmentación"):
            modo_valido("deslizante")


class TestCierreDeSena:
    def test_mientras_hay_manos_no_clasifica_nada(self, armar):
        prep, modelo, sesion = armar()
        respuestas = correr(prep, sesion, "mmmmmm")
        assert modelo.secuencias == []
        assert [r["estado"] for r in respuestas] == ["acumulando"] * 6
        assert [r["cuadros_sena"] for r in respuestas] == [1, 2, 3, 4, 5, 6]
        assert all(r["seña"] is None for r in respuestas)

    def test_al_bajar_las_manos_clasifica_la_sena_completa(self, armar):
        prep, modelo, sesion = armar(ventana=4, cerrar=3)
        respuestas = correr(prep, sesion, "mmmmmm...")
        assert len(modelo.secuencias) == 1
        # Lo importante del modo: el modelo recibe los SEIS cuadros de la seña,
        # no una ventana recortada de cuatro.
        assert modelo.secuencias[0].shape == (6, FEATURE_VECTOR_LENGTH)
        assert [c[0] for c in modelo.secuencias[0][:, 0:1].tolist()] == [1, 2, 3, 4, 5, 6]
        cierre = respuestas[-1]
        assert cierre["estado"] == "sena_reconocida"
        assert cierre["seña"] == "Verde"
        assert cierre["valida"] is True
        assert cierre["cuadros_sena"] == 0

    def test_no_cierra_antes_de_los_cuadros_pedidos(self, armar):
        prep, modelo, sesion = armar(cerrar=3)
        respuestas = correr(prep, sesion, "mmmm..")
        assert modelo.secuencias == []
        assert [r["estado"] for r in respuestas[-2:]] == ["esperando", "esperando"]

    def test_un_cuadro_perdido_no_corta_la_sena(self, armar):
        # REGRESIÓN del motivo por el que el corte no es "un cuadro sin manos":
        # MediaPipe pierde la mano en cuadros sueltos (sección 9.10), y cortar
        # ahí partiría la seña en dos mitades que el modelo nunca vio.
        prep, modelo, sesion = armar(ventana=4, cerrar=3)
        correr(prep, sesion, "mmmmm.mmmmm...")
        assert len(modelo.secuencias) == 1
        assert modelo.secuencias[0].shape[0] == 10

    def test_una_sena_demasiado_corta_se_descarta(self, armar):
        # Mismo criterio que el filtrado del entrenamiento: abajo de
        # ventana_inferencia cuadros el modelo nunca vio nada.
        prep, modelo, sesion = armar(ventana=4, cerrar=2)
        respuestas = correr(prep, sesion, "mmm..")
        assert modelo.secuencias == []
        assert respuestas[-1]["estado"] == "sena_corta"
        assert respuestas[-1]["seña"] is None

    def test_una_sena_poco_confiable_no_se_informa(self, armar):
        prep, modelo, sesion = armar(ventana=4, confianza=0.2, cerrar=2)
        respuestas = correr(prep, sesion, "mmmmm..")
        assert len(modelo.secuencias) == 1          # se clasificó
        assert respuestas[-1]["estado"] == "sena_poco_confiable"
        assert respuestas[-1]["valida"] is False
        assert sesion.historial() == []

    def test_dos_senas_seguidas_son_dos_predicciones(self, armar):
        prep, modelo, sesion = armar(ventana=4, cerrar=2)
        correr(prep, sesion, "mmmmm..mmmm..")
        assert [s.shape[0] for s in modelo.secuencias] == [5, 4]
        assert len(sesion.historial()) == 2

    def test_con_las_manos_arriba_sin_parar_corta_por_el_techo(self, armar):
        # Sin este corte, alguien que no baja las manos no recibiría nunca una
        # predicción.
        prep, modelo, sesion = armar(ventana=4, max_cuadros=5)
        respuestas = correr(prep, sesion, "mmmmmmmmmm")
        assert [s.shape[0] for s in modelo.secuencias] == [5, 5]
        assert respuestas[4]["estado"] == "sena_reconocida"
        assert respuestas[5]["cuadros_sena"] == 1   # arranca una seña nueva


class TestSostenDelResultado:
    def test_sin_sosten_la_sena_se_informa_una_sola_vez(self, armar):
        prep, modelo, sesion = armar(ventana=4, cerrar=2, sostener=0.0)
        respuestas = correr(prep, sesion, "mmmm...")
        validas = [r["valida"] for r in respuestas]
        assert validas.count(True) == 1
        assert respuestas[-1]["valida"] is False

    def test_con_sosten_se_sigue_informando(self, armar):
        # Es lo que le da tiempo al cliente a mostrarla: a 8 fps un cuadro son
        # 125 ms. El cliente agrega la seña al texto una sola vez igual, porque
        # compara contra la última confirmada.
        prep, modelo, sesion = armar(ventana=4, cerrar=2, sostener=30.0)
        respuestas = correr(prep, sesion, "mmmm....")
        assert [r["seña"] for r in respuestas[-3:]] == ["Verde"] * 3
        assert all(r["valida"] for r in respuestas[-3:])

    def test_reiniciar_buffer_borra_la_sena_en_curso(self, armar):
        prep, modelo, sesion = armar(ventana=4, cerrar=2, sostener=30.0)
        correr(prep, sesion, "mmmm..")
        sesion.reiniciar_buffer()
        respuesta = correr(prep, sesion, "m")[0]
        assert respuesta["seña"] is None
        assert respuesta["cuadros_sena"] == 1


class TestAislamientoYModos:
    def test_dos_sesiones_no_comparten_la_sena(self, armar):
        prep, modelo, sesion_a = armar(ventana=4, cerrar=2)
        sesion_b = sesion_a.servicio.nueva_sesion()
        sesion_b._sostener_s = 0.0
        correr(prep, sesion_a, "mmm")           # tres cuadros en A
        respuestas_b = correr(prep, sesion_b, "mm..")
        assert modelo.secuencias == []          # B tenía dos: demasiado corta
        assert respuestas_b[-1]["estado"] == "sena_corta"
        # A sigue con su seña a medio hacer, intacta.
        assert correr(prep, sesion_a, "m")[0]["cuadros_sena"] == 4

    def test_una_conexion_puede_pedir_otro_modo(self, armar):
        prep, modelo, sesion = armar()
        servicio = sesion.servicio
        assert servicio.nueva_sesion(modo=MODO_VENTANA).modo == MODO_VENTANA
        assert servicio.nueva_sesion().modo == MODO_SENAS
        with pytest.raises(ValueError):
            servicio.nueva_sesion(modo="otro")

    def test_la_respuesta_dice_en_que_modo_vino(self, armar):
        prep, modelo, sesion = armar()
        assert correr(prep, sesion, "m")[0]["modo"] == MODO_SENAS
        ventana = sesion.servicio.nueva_sesion(modo=MODO_VENTANA)
        assert correr(prep, ventana, "m")[0]["modo"] == MODO_VENTANA


class TestAlineacionDeFrecuencia:
    """El modelo se entrenó con 30 cuadros por segundo y el cliente envía 8: una
    seña de un segundo son 31 muestras en el entrenamiento y 9 en la aplicación.
    Con la seña entera se puede corregir sin reentrenar, remuestreándola al largo
    que tendría a la frecuencia del entrenamiento."""

    @pytest.fixture
    def reloj(self, monkeypatch):
        """Reloj falso que avanza un intervalo fijo en cada lectura."""
        def _reloj(intervalo_s):
            estado = {"t": 1000.0}

            def monotonic():
                ahora = estado["t"]
                estado["t"] += intervalo_s
                return ahora

            monkeypatch.setattr(servicio_mod.time, "monotonic", monotonic)
        return _reloj

    def test_sin_remuestreo_el_modelo_recibe_los_cuadros_que_llegaron(self, armar, reloj):
        reloj(0.125)                                   # 8 cuadros por segundo
        prep, modelo, sesion = armar(ventana=4, cerrar=2, remuestreo=False)
        correr(prep, sesion, "mmmmmmmmm..")
        assert modelo.secuencias[0].shape[0] == 9

    def test_con_remuestreo_la_sena_se_estira_a_la_frecuencia_del_entrenamiento(self, armar, reloj):
        reloj(0.125)
        prep, modelo, sesion = armar(ventana=4, cerrar=2, remuestreo=True)
        respuestas = correr(prep, sesion, "mmmmmmmmm..")
        # 9 cuadros a 8 fps son 1,0 s; a 30 cuadros por segundo, 31 muestras.
        assert modelo.secuencias[0].shape[0] == 31
        cierre = [r for r in respuestas if r["estado"] == "sena_reconocida"][0]
        assert cierre["cuadros_recibidos"] == 9
        assert cierre["cuadros_clasificados"] == 31
        assert cierre["remuestreo"] is True

    def test_el_remuestreo_no_inventa_poses(self, armar, reloj):
        """Vecino más cercano, no interpolación: cada cuadro que recibe el modelo
        es uno de los que llegaron de la cámara. Interpolar ensuciaría el flag de
        presencia, que es lo que distingue una mano detectada de una ausente."""
        reloj(0.125)
        prep, modelo, sesion = armar(ventana=4, cerrar=2, remuestreo=True)
        correr(prep, sesion, "mmmmmmmmm..")
        valores = {float(v) for v in modelo.secuencias[0][:, 0]}
        assert valores <= {float(i) for i in range(1, 10)}

    def test_respeta_el_maximo_con_el_que_se_entreno(self, armar, reloj):
        reloj(0.125)
        prep, modelo, sesion = armar(ventana=4, cerrar=2, remuestreo=True,
                                     max_cuadros_entrenamiento=12)
        correr(prep, sesion, "mmmmmmmmm..")
        assert modelo.secuencias[0].shape[0] == 12

    def test_rescata_una_sena_corta_enviada_a_poca_frecuencia(self, armar, reloj):
        """Cuatro cuadros a 8 fps son 0,375 s de seña: a la frecuencia del
        entrenamiento son 12 muestras, de sobra para el mínimo de 8. Sin
        remuestrear se descartaba por corta, que era lo mismo que castigar al
        cliente por enviar despacio."""
        reloj(0.125)
        prep, modelo, sesion = armar(ventana=8, cerrar=2, remuestreo=True)
        respuestas = correr(prep, sesion, "mmmm..")
        assert modelo.secuencias[0].shape[0] == 12
        assert respuestas[-1]["estado"] == "sena_reconocida"

        prep2, modelo2, sesion2 = armar(ventana=8, cerrar=2, remuestreo=False)
        assert correr(prep2, sesion2, "mmmm..")[-1]["estado"] == "sena_corta"

    def test_sin_frecuencia_conocida_no_se_remuestrea(self, armar, reloj):
        """Un modelo que no informa con qué frecuencia se entrenó no se puede
        alinear: se clasifica lo que llegó, sin inventar nada."""
        reloj(0.125)
        prep, modelo, sesion = armar(ventana=4, cerrar=2, remuestreo=True,
                                     fps_entrenamiento=None)
        correr(prep, sesion, "mmmmmmmmm..")
        assert modelo.secuencias[0].shape[0] == 9
