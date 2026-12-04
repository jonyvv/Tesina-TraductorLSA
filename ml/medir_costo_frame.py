# -*- coding: utf-8 -*-
"""
Cuanto cuesta un frame en el servidor, para saber hasta que fps se puede subir.

Reproduce lo que recibe el backend —JPEG de 480 px de ancho con calidad 0,7,
que es lo que manda el frontend (ANCHO_ENVIO y CALIDAD_JPEG en app.js)— y
cronometra las tres etapas de SesionTraduccion.traducir():

    Frame.a_array (decode) -> Preprocesador.extraer_mano (MediaPipe + features)
    -> forward de la BiLSTM

El dato que importa no es la suma: es que `extraer_mano` corre bajo un LOCK
GLOBAL compartido por todas las conexiones (preprocesador.py), porque MediaPipe
no es thread-safe. Su costo no es por cliente, es el techo de throughput de
TODO el backend, y se reparte entre los clientes conectados.

Uso:
    python ml/medir_costo_frame.py --dataset-dir .lsa64_cache/extracted/all
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.features import FEATURE_VECTOR_LENGTH, mediapipe_version  # noqa: E402
from lsa64.config import MODELS_DIR, REPORTS_DIR  # noqa: E402

# Lo que manda el frontend hoy (frontend/app.js).
ANCHO_ENVIO = 480
CALIDAD_JPEG = 70
VENTANAS = (8, 16, 32, 48, 60)


def jpegs_de_prueba(dataset_dir: Path, n: int) -> list[bytes]:
    """Frames reales del dataset, reescalados y comprimidos como los manda la app."""
    import cv2

    salida = []
    for ruta in sorted(dataset_dir.glob("*.mp4")):
        cap = cv2.VideoCapture(str(ruta))
        while len(salida) < n:
            ok, frame = cap.read()
            if not ok:
                break
            alto = round(ANCHO_ENVIO * frame.shape[0] / frame.shape[1])
            chico = cv2.resize(frame, (ANCHO_ENVIO, alto), interpolation=cv2.INTER_AREA)
            ok2, buf = cv2.imencode(".jpg", chico, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG])
            if ok2:
                salida.append(buf.tobytes())
        cap.release()
        if len(salida) >= n:
            break
    return salida


def cronometrar(fn, entradas) -> list[float]:
    muestras = []
    for entrada in entradas:
        t0 = time.perf_counter()
        fn(entrada)
        muestras.append((time.perf_counter() - t0) * 1000)
    return muestras


def resumir(nombre: str, ms: list[float]) -> dict:
    datos = {
        "etapa": nombre,
        "media_ms": round(statistics.mean(ms), 3),
        "mediana_ms": round(statistics.median(ms), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "max_ms": round(max(ms), 3),
    }
    print(f"{nombre:<34} media {datos['media_ms']:6.2f} ms | "
          f"mediana {datos['mediana_ms']:6.2f} | p95 {datos['p95_ms']:6.2f} | "
          f"max {datos['max_ms']:6.2f}")
    return datos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Costo por frame del backend")
    parser.add_argument("--dataset-dir", type=str, default=".lsa64_cache/extracted/all")
    parser.add_argument("--modelo", type=str, default=str(MODELS_DIR / "modelo_lsa64_lstm.pt"))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    from backend.app.frame import Frame
    from backend.app.modelos.torch_adapter import TorchCheckpointAdapter
    from backend.app.preprocesador import Preprocesador

    args = parse_args()
    jpegs = jpegs_de_prueba(Path(args.dataset_dir), args.frames)
    if not jpegs:
        raise SystemExit(f"No se encontraron videos en {args.dataset_dir}")

    kb = statistics.mean(len(j) for j in jpegs) / 1024
    print(f"Frames   : {len(jpegs)} a {ANCHO_ENVIO}px q{CALIDAD_JPEG}, {kb:.1f} KB promedio")
    print(f"MediaPipe: {mediapipe_version()}\n")

    pre = Preprocesador()
    adaptador = TorchCheckpointAdapter(Path(args.modelo))
    adaptador.cargar()

    # Descarte: la primera llamada a MediaPipe y a torch incluye inicializacion.
    pre.extraer_mano(Frame(datos=jpegs[0]).a_array())
    adaptador.predict_proba_secuencia(np.zeros((8, FEATURE_VECTOR_LENGTH), dtype=np.float32))

    etapas = [resumir("decode JPEG", cronometrar(lambda j: Frame(datos=j).a_array(), jpegs))]
    arrays = [Frame(datos=j).a_array() for j in jpegs]
    etapas.append(resumir("MediaPipe + features (LOCK)", cronometrar(pre.extraer_mano, arrays)))
    t_decode, t_mp = etapas[0]["media_ms"], etapas[1]["media_ms"]

    por_ventana = {}
    for largo in VENTANAS:
        ventana = np.random.randn(largo, FEATURE_VECTOR_LENGTH).astype(np.float32)
        ms = cronometrar(adaptador.predict_proba_secuencia, [ventana] * 40)
        etapas.append(resumir(f"BiLSTM forward, ventana {largo:>2}", ms))
        por_ventana[largo] = etapas[-1]["media_ms"]

    print("\nfps sostenibles con 1 cliente (sin red ni encoding del navegador):")
    print(f"{'ventana':>8} {'ms/frame':>9} {'fps max':>8}")
    sostenibles = {}
    for largo, t_lstm in por_ventana.items():
        total = t_decode + t_mp + t_lstm
        sostenibles[largo] = 1000 / total
        print(f"{largo:>8} {total:>9.2f} {sostenibles[largo]:>8.1f}")

    techo = 1000 / t_mp
    print(f"\nTecho GLOBAL: MediaPipe bajo lock = {techo:.1f} frames/s para todo el "
          f"backend, repartidos entre los clientes conectados:")
    for n in (1, 2, 4):
        print(f"  {n} cliente(s) -> {techo / n:.1f} fps cada uno")

    salida = Path(args.output) if args.output else REPORTS_DIR / "costo_frame.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({
        "protocolo": "cronometrado por etapa sobre frames reales comprimidos como los del frontend",
        "ancho_envio": ANCHO_ENVIO,
        "calidad_jpeg": CALIDAD_JPEG,
        "n_frames": len(jpegs),
        "kb_promedio": round(kb, 1),
        "modelo": str(args.modelo),
        "mediapipe_version": mediapipe_version(),
        "etapas": etapas,
        "fps_sostenibles_un_cliente": {str(k): round(v, 1) for k, v in sostenibles.items()},
        "techo_global_frames_por_segundo": round(techo, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReporte: {salida}")


if __name__ == "__main__":
    main()
