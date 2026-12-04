# -*- coding: utf-8 -*-
"""
Un caché extraído con otra configuración del detector no es comparable.

En modo VIDEO MediaPipe sigue la mano entre cuadros, y con otro umbral de
detección encuentra más (o menos) palmas: los landmarks no son los mismos, así
que entrenar con un caché y evaluar con otro mezcla dos extracciones distintas
sin que se note. `incompatibilities` tiene que avisar.

No requiere MediaPipe ni los videos: trabaja sobre los diccionarios de metadatos.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "ml"))

from lsa64.cache import build_meta, incompatibilities  # noqa: E402


def meta(**extra) -> dict:
    base = dict(
        feature_version="v1",
        feature_vector_length=138,
        frame_step=2,
        max_frames=0,
        keep_empty_frames=True,
    )
    base.update(extra)
    return build_meta(**base)


class TestConfiguracionDelDetector:
    def test_la_misma_configuracion_es_compatible(self):
        pedido = meta(running_mode="IMAGE", min_hand_detection_confidence=0.6)
        assert incompatibilities(meta(running_mode="IMAGE", min_hand_detection_confidence=0.6), pedido) == []

    def test_modo_distinto_es_incompatible(self):
        pedido = meta(running_mode="IMAGE", min_hand_detection_confidence=0.6)
        diffs = incompatibilities(meta(running_mode="VIDEO", min_hand_detection_confidence=0.6), pedido)
        assert any("running_mode" in d for d in diffs)

    def test_umbral_distinto_es_incompatible(self):
        pedido = meta(running_mode="IMAGE", min_hand_detection_confidence=0.6)
        diffs = incompatibilities(meta(running_mode="IMAGE", min_hand_detection_confidence=0.4), pedido)
        assert any("min_hand_detection_confidence" in d for d in diffs)

    def test_un_cache_viejo_sigue_sirviendo(self):
        # Los cachés extraídos antes de que esto fuera configurable no tienen
        # las claves: se extrajeron en modo IMAGE con umbral 0,6, que es
        # justamente lo que pide la configuración por omisión. Sin los valores
        # históricos, cada caché viejo pareceria incompatible y habría que
        # volver a extraer 47 minutos por nada.
        viejo = meta()
        viejo.pop("running_mode", None)
        viejo.pop("min_hand_detection_confidence", None)
        assert "running_mode" not in viejo
        pedido = meta(running_mode="IMAGE", min_hand_detection_confidence=0.6)
        assert incompatibilities(viejo, pedido) == []
