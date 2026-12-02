# -*- coding: utf-8 -*-
"""
Tests del modo VIDEO del detector de manos (common/features.py).

El modo IMAGE vuelve a buscar la palma de cero en cada cuadro; el modo VIDEO
sigue la mano de un cuadro al siguiente, y por eso necesita el momento de cada
uno. MediaPipe aborta si esos timestamps no son estrictamente crecientes, así
que la lógica que los calcula se prueba acá sin levantar MediaPipe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.features import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    PASO_TIMESTAMP_MS,
    HandDetector,
    new_hands_detector,
    siguiente_timestamp_ms,
)

requiere_mediapipe = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists(),
    reason="falta hand_landmarker.task (correr: python common/download_model.py)",
)


class TestSiguienteTimestamp:
    def test_sin_propuesto_arranca_en_cero(self):
        assert siguiente_timestamp_ms(-1) == 0

    def test_sin_propuesto_avanza_un_paso(self):
        assert siguiente_timestamp_ms(0) == PASO_TIMESTAMP_MS
        assert siguiente_timestamp_ms(99, paso=10) == 109

    def test_usa_el_propuesto_cuando_avanza(self):
        assert siguiente_timestamp_ms(100, 133) == 133

    def test_un_propuesto_repetido_se_empuja_un_milisegundo(self):
        # Dos cuadros muy seguidos pueden caer en el mismo milisegundo
        # redondeado: eso no puede tirar abajo la extracción entera.
        assert siguiente_timestamp_ms(100, 100) == 101

    def test_un_propuesto_hacia_atras_tambien(self):
        assert siguiente_timestamp_ms(100, 40) == 101

    def test_la_secuencia_es_estrictamente_creciente(self):
        anterior = -1
        for propuesto in (0, 0, 16, 16, 16, 33, 20, 50):
            actual = siguiente_timestamp_ms(anterior, propuesto)
            assert actual > anterior
            anterior = actual


class TestModoDelDetector:
    def test_rechaza_un_modo_invalido(self):
        # Se valida antes de abrir el archivo del modelo, así que este test
        # corre igual en un checkout sin el .task.
        with pytest.raises(ValueError, match="running_mode"):
            HandDetector(running_mode="live_stream")

    @requiere_mediapipe
    def test_modo_image_es_el_de_siempre(self):
        with new_hands_detector(max_num_hands=2) as detector:
            assert detector.running_mode == "image"
            # En modo IMAGE el timestamp se ignora: el mismo código sirve para
            # los dos modos.
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            assert detector.process(frame) is not None
            assert detector.process(frame, 0) is not None

    @requiere_mediapipe
    def test_modo_video_acepta_cuadros_consecutivos(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with new_hands_detector(max_num_hands=2, running_mode="video") as detector:
            assert detector.running_mode == "video"
            # Timestamps repetidos y hacia atrás incluidos: MediaPipe los
            # rechazaría, y acá no tienen que romper nada.
            for timestamp in (0, 0, 33, 20, 66, None):
                assert detector.process(frame, timestamp) is not None
