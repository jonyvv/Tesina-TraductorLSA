# -*- coding: utf-8 -*-
"""
Cuantas manos recupera MediaPipe si se le baja el umbral o se le deja seguir
la mano entre frames.

La deteccion es el techo de todo lo demas: si MediaPipe no engancha la mano, no
hay features, la ventana del backend se reinicia y el modelo no llega a decidir.
Con la configuracion con que se extrajo el cache (confianza 0,6 y
RunningMode.IMAGE) se pierde unos 25 % de los frames, y eso hace inalcanzable
cualquier ventana larga.

Dos variables:

* `min_hand_detection_confidence`: el proyecto lo fijo en 0,6 (el default de
  MediaPipe es 0,5).

* `running_mode`: IMAGE detecta cada frame aislado; VIDEO mantiene un tracker
  entre frames y sigue la mano una vez que la encontro. En IMAGE,
  min_tracking_confidence no tiene ningun efecto. Un stream de webcam es
  exactamente el caso para el que existe VIDEO.

Lo que se mide no es accuracy sino las dos cosas que limitan la app: la tasa de
frames con mano, y la racha maxima de frames CONSECUTIVOS con mano, que es lo
que decide si una ventana de N frames llega a llenarse alguna vez.

Uso:
    python ml/medir_deteccion.py --dataset-dir .lsa64_cache/extracted/all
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

from common.features import (  # noqa: E402
    build_feature_vector,
    mediapipe_version,
    new_hands_detector,
)
from lsa64.config import DEFAULT_FRAME_STEP, REPORTS_DIR  # noqa: E402
from lsa64.data import ESPEJADO_CANONICO, parse_lsa64_stem  # noqa: E402

# Rachas de interes: 8 es la ventana que usa el backend hoy; 22 y 45 son 1,5 s
# a 15 y a 30 fps, el span donde la accuracy por ventana se acerca al techo.
RACHAS = (8, 11, 15, 22, 45)
CONFIGS = ((0.6, "IMAGE"), (0.4, "IMAGE"), (0.2, "IMAGE"), (0.6, "VIDEO"), (0.4, "VIDEO"))


def videos_de_prueba(dataset_dir: Path, sujeto: str, repeticion: str) -> list[Path]:
    """Una repeticion de cada clase, un solo sujeto: estratificado y acotado.

    Medir las 3200 extracciones por configuracion costaria horas y el dato que
    interesa (el delta entre configuraciones) ya se ve con una por clase.
    """
    rutas = []
    for ruta in sorted(dataset_dir.glob("*.mp4")):
        partes = parse_lsa64_stem(ruta.stem)
        if partes and partes["sujeto"] == sujeto and partes["repeticion"] == repeticion:
            rutas.append(ruta)
    return rutas


def presencias_de_video(ruta: Path, confianza: float, modo: str, frame_step: int) -> list[bool]:
    """True/False por frame muestreado, con un detector NUEVO por video.

    En VIDEO el detector es estado: reusarlo entre videos arrastraria el tracker
    del anterior y los timestamps dejarian de ser monotonos.
    """
    import cv2

    detector = new_hands_detector(
        max_num_hands=2, min_hand_detection_confidence=confianza, running_mode=modo
    )
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    presencias, indice = [], 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if indice % frame_step == 0:
                # Mismo flip que la extraccion: contrato ESPEJADO_CANONICO.
                if ESPEJADO_CANONICO:
                    frame = cv2.flip(frame, 1)
                resultado = detector.process(frame, timestamp_ms=int(indice / fps * 1000))
                presencias.append(build_feature_vector(resultado).any_hand_present())
            indice += 1
    finally:
        cap.release()
        detector.close()

    return presencias


def racha_maxima(presencias: list[bool]) -> int:
    mejor = actual = 0
    for p in presencias:
        actual = actual + 1 if p else 0
        mejor = max(mejor, actual)
    return mejor


def evaluar(rutas, confianza: float, modo: str, frame_step: int) -> dict:
    tasas, rachas, frames = [], [], 0
    for ruta in rutas:
        presencias = presencias_de_video(ruta, confianza, modo, frame_step)
        if not presencias:
            continue
        frames += len(presencias)
        tasas.append(sum(presencias) / len(presencias))
        rachas.append(racha_maxima(presencias))

    arr = np.array(rachas)
    return {
        "min_hand_detection_confidence": confianza,
        "running_mode": modo,
        "videos": len(tasas),
        "frames": frames,
        "tasa_con_mano": statistics.mean(tasas) if tasas else 0.0,
        "racha_mediana": float(np.median(arr)) if len(arr) else 0.0,
        **{f"llena_{n}": float((arr >= n).mean()) if len(arr) else 0.0 for n in RACHAS},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Barrido de la deteccion de manos de MediaPipe")
    parser.add_argument("--dataset-dir", type=str, default=".lsa64_cache/extracted/all")
    parser.add_argument("--sujeto", type=str, default="001", help="sujeto de LSA64 (3 digitos)")
    parser.add_argument("--repeticion", type=str, default="001")
    parser.add_argument("--frame-step", type=int, default=DEFAULT_FRAME_STEP)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    rutas = videos_de_prueba(dataset_dir, args.sujeto, args.repeticion)
    if not rutas:
        raise SystemExit(f"No se encontraron videos en {dataset_dir} "
                         f"para sujeto {args.sujeto} repeticion {args.repeticion}")

    print(f"Videos    : {len(rutas)} (una repeticion por clase, sujeto {args.sujeto})")
    print(f"MediaPipe : {mediapipe_version()}")
    print(f"Espejado  : {ESPEJADO_CANONICO}\n")

    cab = (f"{'conf':>5} {'modo':>6} | {'con mano':>9} {'racha med':>10} | "
           + " ".join(f"{'>=' + str(n):>7}" for n in RACHAS) + f" {'seg':>6}")
    print(cab)
    print("-" * len(cab))

    resultados = []
    for confianza, modo in CONFIGS:
        t0 = time.perf_counter()
        r = evaluar(rutas, confianza, modo, args.frame_step)
        r["segundos"] = round(time.perf_counter() - t0, 1)
        resultados.append(r)
        print(f"{confianza:>5} {modo:>6} | {r['tasa_con_mano']:>8.1%} "
              f"{r['racha_mediana']:>10.0f} | "
              + " ".join(f"{r['llena_' + str(n)]:>6.1%}" for n in RACHAS)
              + f" {r['segundos']:>6.0f}")

    base = resultados[0]
    print(f"\nBase (0,6 IMAGE, con lo que se extrajo el cache): "
          f"{base['tasa_con_mano']:.1%} de frames con mano")
    for r in resultados[1:]:
        delta = r["tasa_con_mano"] - base["tasa_con_mano"]
        print(f"  {r['min_hand_detection_confidence']} {r['running_mode']:<6} "
              f"{delta:+.1%} frames | ventana de 8 llenable en {r['llena_8']:.1%} "
              f"contra {base['llena_8']:.1%}")

    salida = Path(args.output) if args.output else REPORTS_DIR / "deteccion.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({
        "protocolo": "una repeticion por clase, detector nuevo por video",
        "dataset_dir": str(dataset_dir),
        "sujeto": args.sujeto,
        "repeticion": args.repeticion,
        "frame_step": args.frame_step,
        "espejado": ESPEJADO_CANONICO,
        "mediapipe_version": mediapipe_version(),
        "videos": [r.name for r in rutas],
        "rachas_medidas": list(RACHAS),
        "resultados": resultados,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReporte: {salida}")


if __name__ == "__main__":
    main()
