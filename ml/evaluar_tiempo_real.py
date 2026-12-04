# -*- coding: utf-8 -*-
"""
Mide un modelo ya entrenado en la condicion de TIEMPO REAL, no en la de
entrenamiento.

El LOSO y el split unico miden la sena COMPLETA a ~30 fps efectivos (LSA64 es
60 fps y el pipeline usa frame_step 2). La app no: decide sobre una ventana
deslizante, a la tasa a la que el cliente manda frames. Ningun numero del LOSO
dice como anda en esa condicion, y la diferencia resulto ser enorme.

Las cifras historicas de este script son con 8 fps y ventana de 8 frames, que
era la configuracion del backend hasta el 28/11/2026. Desde entonces es 15 fps
con ventana de 15, que es el optimo que midio este mismo script.

Este script toma las secuencias del cache y las reproduce como si fueran un
stream: submuestrea a la tasa de la app, arma la ventana igual que
SesionTraduccion (incluido el reinicio cuando no hay mano) y aplica el mismo
suavizado por voto mayoritario. Devuelve tres metricas distintas:

  acc_por_ventana   cuantas decisiones individuales son correctas
  tasa_con_salida   en cuantas senas el sistema llega a mostrar ALGO
  acc_final_global  cuantas senas termina reconociendo bien (el numero de punta
                    a punta, que es el producto de los dos anteriores)

Las ventanas de una corrida se predicen en UN forward por lotes: no dependen de
las predicciones, solo de los frames y de la tolerancia, asi que se construyen
primero y el suavizado se replica despues sobre predicciones ya calculadas.

Uso:
    python ml/evaluar_tiempo_real.py --output ml/reports/tiempo_real.json
    python ml/evaluar_tiempo_real.py --ventana 8 --fps 7.5 15 --buffer 10 3
    python ml/evaluar_tiempo_real.py --verificar
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, deque
from itertools import product
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.features import presence_indices  # noqa: E402
from lsa64.cache import load_cache  # noqa: E402
from lsa64.config import MODELS_DIR, REPORTS_DIR, default_cache_path  # noqa: E402

# El cache guarda la grilla temporal a 60/frame_step fps. Con frame_step 2 son
# los ~30 fps efectivos con que se entreno.
FPS_CACHE = 30.0
# Celda de control para --verificar: medida con el simulador secuencial previo.
CONTROL = {"fps": 7.5, "ventana": 8, "tolerancia_frames": 2, "buffer": 3,
           "acc_por_ventana": 0.653, "tasa_con_salida": 0.591, "acc_final_global": 0.429}


def cargar_modelo(ruta: Path):
    from backend.app.modelos.torch_adapter import TorchCheckpointAdapter

    adaptador = TorchCheckpointAdapter(ruta)
    checkpoint = adaptador.cargar()
    return adaptador, list(checkpoint["label_classes"]), int(checkpoint["feature_vector_length"])


def predictor_por_lotes(adaptador, clases):
    """Un forward para todas las ventanas de una corrida (todas del mismo largo)."""
    import torch

    def predecir(ventanas):
        if not ventanas:
            return []
        tensor = torch.from_numpy(np.stack(ventanas))
        largos = torch.full((len(ventanas),), tensor.shape[1], dtype=torch.long)
        with torch.no_grad():
            probas = torch.softmax(adaptador.model(tensor, largos), dim=1)
        conf, indice = probas.max(dim=1)
        return [(clases[int(i)], float(c)) for i, c in zip(indice, conf)]

    return predecir


def construir_ventanas(seq, idx, step, fase, largo_ventana, tolerancia):
    """Primera pasada: arma las ventanas y el guion de eventos, sin predecir.

    Eventos por frame: ("v", i) se predijo la ventana i | ("r",) hueco tolerado
    con la ventana llena | ("c",) corte por ausencia sostenida | ("n",) nada.
    """
    ventana: deque = deque(maxlen=largo_ventana)
    ventanas, eventos, vacios = [], [], 0

    for frame in seq[fase::step]:
        if not any(frame[i] > 0 for i in idx):
            vacios += 1
            if vacios >= tolerancia:
                ventana.clear()
                eventos.append(("c",))
            elif len(ventana) == largo_ventana:
                eventos.append(("r",))
            else:
                eventos.append(("n",))
            continue

        vacios = 0
        ventana.append(frame)
        if len(ventana) < largo_ventana:
            eventos.append(("n",))
        else:
            ventanas.append(np.asarray(ventana, dtype=np.float32))
            eventos.append(("v", len(ventanas) - 1))

    return ventanas, eventos


def suavizar(eventos, preds, tam_buffer, umbral, voto_vacio):
    """Replica SesionTraduccion._suavizar() sobre predicciones ya calculadas.

    Devuelve las etiquetas que la sesion habria mostrado al usuario.
    """
    buffer: deque = deque(maxlen=tam_buffer)
    minimo = max(3, tam_buffer // 2)
    emitidas, ultima = [], (None, 0.0)

    for ev in eventos:
        if ev[0] == "v":
            pred = ultima = preds[ev[1]]
        elif ev[0] == "r" and voto_vacio == "repetir":
            pred = ultima
        else:
            pred = (None, 0.0)
            if ev[0] == "c":
                ultima = (None, 0.0)

        valida = pred[0] is not None and pred[1] >= umbral
        buffer.append(pred if valida else (None, 0.0))
        if len(buffer) < minimo:
            continue

        etiquetas = [e for e, _ in buffer]
        ganadora = max(set(etiquetas), key=etiquetas.count)
        if ganadora is None:
            continue
        estabilidad = etiquetas.count(ganadora) / len(etiquetas)
        confs = [c for e, c in buffer if e == ganadora]
        if sum(confs) / len(confs) >= umbral and estabilidad >= umbral:
            emitidas.append(ganadora)

    return emitidas


def evaluar(secuencias, verdades, idx, predecir, *, fps, largo_ventana,
            tam_buffer, tolerancia_ms, umbral, voto_vacio):
    step = max(1, round(FPS_CACHE / fps))
    tolerancia = max(1, round(tolerancia_ms / 1000 * fps))
    n = con_salida = ok_final = ok_modal = sin_ventana = n_vent = ok_vent = 0

    for seq, verdad in zip(secuencias, verdades):
        # Promediar sobre la fase del submuestreo: con step 4 hay 4 alineaciones
        # posibles y el resultado no deberia depender de la suerte del corte.
        for fase in range(step):
            n += 1
            ventanas, eventos = construir_ventanas(seq, idx, step, fase, largo_ventana, tolerancia)
            preds = predecir(ventanas)
            if not preds:
                sin_ventana += 1
            n_vent += len(preds)
            ok_vent += sum(1 for e, _ in preds if e == verdad)
            emitidas = suavizar(eventos, preds, tam_buffer, umbral, voto_vacio)
            if emitidas:
                con_salida += 1
                ok_final += int(emitidas[-1] == verdad)
                ok_modal += int(Counter(emitidas).most_common(1)[0][0] == verdad)

    return {
        "fps": fps,
        "ventana_frames": largo_ventana,
        "span_s": round(largo_ventana / fps, 3),
        "tam_buffer": tam_buffer,
        "tolerancia_ms": tolerancia_ms,
        "tolerancia_frames": tolerancia,
        "voto_vacio": voto_vacio,
        "corridas": n,
        "ventanas_evaluadas": n_vent,
        "acc_por_ventana": ok_vent / max(n_vent, 1),
        "tasa_con_salida": con_salida / max(n, 1),
        "acc_final_global": ok_final / max(n, 1),
        "acc_final_sobre_emitidas": ok_final / max(con_salida, 1),
        "acc_modal_global": ok_modal / max(n, 1),
        "sin_ventana_completa": sin_ventana / max(n, 1),
    }


def referencia_sena_completa(secuencias, verdades, idx, adaptador, clases):
    """La condicion del LOSO: la sena entera, con los frames sin mano filtrados
    igual que en el entrenamiento (keep_empty_frames=False)."""
    ok = 0
    for seq, verdad in zip(secuencias, verdades):
        mascara = np.logical_or.reduce([seq[:, i] > 0 for i in idx])
        filtrada = seq[mascara]
        if not len(filtrada):
            continue
        probas = adaptador.predict_proba_secuencia(filtrada)
        ok += int(clases[int(probas.argmax())] == verdad)
    return ok / max(len(secuencias), 1)


def seleccionar(cache, meta_modelo, clases, solo_test: bool):
    """Secuencias a evaluar, con la etiqueta en el vocabulario del modelo.

    Por defecto solo los sujetos de TEST: los demas estuvieron en train/val y
    cualquier numero sobre ellos estaria inflado.
    """
    sujetos = set(meta_modelo.get("split", {}).get("test_subjects", [])) if solo_test else None
    mapa = dict(zip(meta_modelo.get("labels_canonicas", []), meta_modelo.get("labels", [])))

    secuencias, verdades, descartadas = [], [], 0
    for seq, label, sujeto in zip(cache.sequences, cache.labels, cache.subjects):
        if sujetos is not None and sujeto not in sujetos:
            continue
        nombre = mapa.get(label, label)
        if nombre not in clases:
            descartadas += 1
            continue
        secuencias.append(seq)
        verdades.append(nombre)
    return secuencias, verdades, sorted(sujetos) if sujetos else "todos", descartadas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluacion en la condicion de tiempo real (ventana deslizante)"
    )
    parser.add_argument("--cache", type=str, default=None)
    parser.add_argument("--modelo", type=str, default=str(MODELS_DIR / "modelo_lsa64_lstm.pt"))
    parser.add_argument("--fps", type=float, nargs="+", default=[7.5, 15.0, 30.0])
    parser.add_argument("--span", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0],
                        help="largo de la ventana en SEGUNDOS (ventana = span * fps)")
    parser.add_argument("--ventana", type=int, nargs="+", default=None,
                        help="largo en FRAMES; si se pasa, ignora --span")
    parser.add_argument("--buffer", type=int, nargs="+", default=[3, 5, 10],
                        help="tamanos del buffer de suavizado (el backend usa 10)")
    parser.add_argument("--tolerancia-ms", type=float, default=200.0,
                        help="cuanto tiempo sin mano se tolera antes de cortar la sena. "
                             "En ms y no en frames: en frames el significado cambia con los fps")
    parser.add_argument("--voto", choices=("none", "repetir"), default="repetir",
                        help="que vota un hueco tolerado: nada, o la ultima prediccion")
    parser.add_argument("--umbral", type=float, default=0.6,
                        help="umbral de confianza y de estabilidad (el backend usa 0,6)")
    parser.add_argument("--todos-los-sujetos", action="store_true",
                        help="incluye train/val: infla el resultado, solo para diagnostico")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--verificar", action="store_true",
                        help="corre solo la celda de control y la compara con su valor conocido")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = Path(args.cache) if args.cache else default_cache_path()
    modelo_path = Path(args.modelo)
    meta_path = modelo_path.with_suffix(".json")

    cache = load_cache(cache_path)
    meta_modelo = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not meta_path.exists():
        print(f"[!] No existe {meta_path.name}: no se puede limitar a los sujetos de test")

    adaptador, clases, largo_vector = cargar_modelo(modelo_path)
    idx = presence_indices(largo_vector)
    predecir = predictor_por_lotes(adaptador, clases)

    secuencias, verdades, sujetos, descartadas = seleccionar(
        cache, meta_modelo, clases, solo_test=not args.todos_los_sujetos and bool(meta_modelo)
    )
    if not secuencias:
        raise SystemExit("No quedaron secuencias para evaluar.")

    print(f"Cache   : {cache_path}")
    print(f"Modelo  : {modelo_path.name}")
    print(f"Sujetos : {sujetos}")
    print(f"Muestras: {len(secuencias)} secuencias" +
          (f" ({descartadas} descartadas por etiqueta)" if descartadas else ""))

    if args.verificar:
        r = evaluar(secuencias, verdades, idx, predecir, fps=CONTROL["fps"],
                    largo_ventana=CONTROL["ventana"], tam_buffer=CONTROL["buffer"],
                    tolerancia_ms=CONTROL["tolerancia_frames"] / CONTROL["fps"] * 1000,
                    umbral=0.6, voto_vacio="repetir")
        print("\nCelda de control:")
        for clave in ("acc_por_ventana", "tasa_con_salida", "acc_final_global"):
            marca = "OK " if abs(r[clave] - CONTROL[clave]) < 0.002 else "DIFIERE"
            print(f"  {marca} {clave:<24} esperado {CONTROL[clave]:.1%} obtenido {r[clave]:.1%}")
        return

    referencia = referencia_sena_completa(secuencias, verdades, idx, adaptador, clases)
    print(f"\nReferencia (sena completa, condicion del LOSO): {referencia:.1%}\n")

    cab = (f"{'fps':>5} {'vent':>5} {'span':>6} {'buf':>4} | {'acc/vent':>8} "
           f"{'emite':>7} {'acc fin':>8} {'modal':>7} {'si emite':>9} {'sin vent':>8}")
    print(cab)
    print("-" * len(cab))

    inicio = time.perf_counter()
    resultados = []
    largos = args.ventana if args.ventana else None
    for fps, largo_o_span, buf in product(args.fps, largos or args.span, args.buffer):
        largo = int(largo_o_span) if largos else max(2, round(largo_o_span * fps))
        r = evaluar(secuencias, verdades, idx, predecir, fps=fps, largo_ventana=largo,
                    tam_buffer=buf, tolerancia_ms=args.tolerancia_ms,
                    umbral=args.umbral, voto_vacio=args.voto)
        resultados.append(r)
        print(f"{fps:>5} {largo:>5} {r['span_s']:>5.2f}s {buf:>4} | "
              f"{r['acc_por_ventana']:>7.1%} {r['tasa_con_salida']:>7.1%} "
              f"{r['acc_final_global']:>8.1%} {r['acc_modal_global']:>7.1%} "
              f"{r['acc_final_sobre_emitidas']:>9.1%} {r['sin_ventana_completa']:>8.1%}")

    duracion = time.perf_counter() - inicio
    mejor = max(resultados, key=lambda r: r["acc_final_global"])
    print(f"\nMejor punta a punta: {mejor['acc_final_global']:.1%} con "
          f"{mejor['fps']} fps, ventana {mejor['ventana_frames']}, buffer {mejor['tam_buffer']}")
    print(f"Duracion: {duracion:.0f} s")

    salida = Path(args.output) if args.output else REPORTS_DIR / "tiempo_real.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({
        "protocolo": "stream simulado sobre el cache (submuestreo + ventana deslizante + suavizado)",
        "modelo": str(modelo_path),
        "cache": str(cache_path),
        "cache_meta": cache.meta,
        "sujetos": sujetos,
        "n_secuencias": len(secuencias),
        "umbral": args.umbral,
        "tolerancia_ms": args.tolerancia_ms,
        "voto_vacio": args.voto,
        "referencia_sena_completa": referencia,
        "duracion_segundos": round(duracion, 1),
        "condiciones": resultados,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reporte : {salida}")


if __name__ == "__main__":
    main()
