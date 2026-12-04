# -*- coding: utf-8 -*-
"""
Latencia punta a punta contra el backend, como la mide el cliente.

    python ml/medir_latencia_despliegue.py
    python ml/medir_latencia_despliegue.py --url wss://<tunel>/ws/translate --nombre desplegado

Por que no alcanza con el panel del cliente
-------------------------------------------
El panel de frontend/app.js informa el round-trip que ve el navegador, que mezcla
tres cosas: el computo del backend, la red y la codificacion del cuadro. El
backend devuelve `ms_servidor` en cada respuesta justamente para poder separarlas
(ver ARQUITECTURA.md). Este script hace eso, y ademas es reproducible: manda
siempre los mismos cuadros de un video de LSA64, a la misma tasa y con la misma
compresion que el cliente (480 px de ancho, JPEG 0,7, espejados).

Lo que mide, por escenario:

  latencia total   round-trip del WebSocket, lo que percibe el usuario
  computo          `ms_servidor`: decodificar + MediaPipe + features + modelo
  red              total - computo: viaje de ida y vuelta mas la codificacion
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import websockets

sys.path.append(str(Path(__file__).resolve().parents[1]))

from lsa64.config import REPORTS_DIR  # noqa: E402

# Los mismos valores que usa frontend/app.js: medir con otros no dice nada del
# sistema real.
ANCHO = 480
CALIDAD_JPEG = 70


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Latencia punta a punta por WebSocket")
    p.add_argument("--url", action="append", default=None,
                   help="WebSocket a medir; se puede repetir. Default: local y, si se pasa --tunel, el tunel")
    p.add_argument("--nombre", action="append", default=None,
                   help="nombre del escenario, en el mismo orden que --url")
    p.add_argument("--origin", type=str, default=None,
                   help="header Origin, necesario si el backend tiene LSA_CORS_ORIGINS")
    p.add_argument("--video", type=str,
                   default=".lsa64_cache/extracted/all/001_001_001.mp4",
                   help="video de donde salen los cuadros de prueba")
    p.add_argument("--cuadros", type=int, default=40)
    p.add_argument("--fps", type=float, default=15.0, help="tasa de envio del cliente")
    p.add_argument("--output", type=str, default=str(REPORTS_DIR / "latencia_despliegue.json"))
    return p.parse_args()


def preparar_cuadros(video: Path, n: int) -> list[bytes]:
    """Cuadros JPEG tal como los manda el cliente. Se repite el video si hace falta."""
    if not video.exists():
        raise SystemExit(f"No existe el video {video}")
    cap = cv2.VideoCapture(str(video))
    out: list[bytes] = []
    vueltas = 0
    while len(out) < n:
        ok, img = cap.read()
        if not ok:
            vueltas += 1
            if vueltas > 3:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        img = cv2.flip(img, 1)  # contrato ESPEJADO_CANONICO
        alto, ancho = img.shape[:2]
        img = cv2.resize(img, (ANCHO, int(alto * ANCHO / ancho)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG])
        if ok:
            out.append(buf.tobytes())
    cap.release()
    if not out:
        raise SystemExit(f"No se pudo leer ningun cuadro de {video}")
    return out


async def medir(url: str, cuadros: list[bytes], fps: float, origin: str | None) -> dict:
    cabeceras = {"Origin": origin} if origin else {}
    totales: list[float] = []
    computo: list[float] = []
    con_mano = validas = 0
    async with websockets.connect(url, additional_headers=cabeceras,
                                  max_size=8 * 1024 * 1024, open_timeout=20) as ws:
        for frame in cuadros:
            inicio = time.perf_counter()
            await ws.send(frame)
            r = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            totales.append((time.perf_counter() - inicio) * 1000)
            computo.append(float(r.get("ms_servidor", 0.0)))
            con_mano += int(int(r.get("manos", 0)) > 0)
            validas += int(bool(r.get("valida")))
            # Se respeta la tasa del cliente: enviar mas rapido mediria otra cosa.
            await asyncio.sleep(max(0.0, 1 / fps - (time.perf_counter() - inicio)))

    red = [t - c for t, c in zip(totales, computo)]
    p95 = lambda v: sorted(v)[min(len(v) - 1, int(len(v) * 0.95))]
    return {
        "url": url,
        "n_cuadros": len(totales),
        "fps_envio": fps,
        "latencia_total_ms": {"media": round(statistics.mean(totales), 1), "p95": round(p95(totales), 1)},
        "computo_servidor_ms": {"media": round(statistics.mean(computo), 1), "p95": round(p95(computo), 1)},
        "red_ms": {"media": round(statistics.mean(red), 1), "p95": round(p95(red), 1)},
        "cuadros_con_mano": con_mano,
        "respuestas_validas": validas,
    }


def imprimir(nombre: str, r: dict) -> None:
    print(f"\n{nombre}  (n={r['n_cuadros']} cuadros a {r['fps_envio']:g} cps, {ANCHO} px, JPEG 0,{CALIDAD_JPEG})")
    for clave, etiqueta in [("latencia_total_ms", "latencia total"),
                            ("computo_servidor_ms", "computo del servidor"),
                            ("red_ms", "red + codificacion")]:
        print(f"  {etiqueta:<22} media {r[clave]['media']:7.1f} ms   p95 {r[clave]['p95']:7.1f} ms")
    print(f"  cuadros con mano: {r['cuadros_con_mano']}/{r['n_cuadros']} | "
          f"respuestas validas: {r['respuestas_validas']}")


async def main_async(args: argparse.Namespace) -> None:
    urls = args.url or ["ws://127.0.0.1:8000/ws/translate"]
    nombres = args.nombre or [f"escenario {i + 1}" for i in range(len(urls))]
    if len(nombres) != len(urls):
        raise SystemExit("--nombre tiene que repetirse tantas veces como --url")

    cuadros = preparar_cuadros(Path(args.video), args.cuadros)
    print(f"Cuadros de prueba: {len(cuadros)} de {Path(args.video).name} "
          f"({ANCHO} px, JPEG 0,{CALIDAD_JPEG}, espejados)")

    escenarios = {}
    for nombre, url in zip(nombres, urls):
        try:
            r = await medir(url, cuadros, args.fps, args.origin)
            escenarios[nombre] = r
            imprimir(nombre, r)
        except Exception as exc:
            print(f"\n{nombre}: FALLO -> {type(exc).__name__}: {exc}")
            escenarios[nombre] = {"url": url, "error": f"{type(exc).__name__}: {exc}"}

    salida = Path(args.output)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({
        "protocolo": "cuadros de LSA64 enviados por WebSocket a la tasa del cliente",
        "ancho_px": ANCHO,
        "calidad_jpeg": CALIDAD_JPEG,
        "video": args.video,
        "escenarios": escenarios,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Reporte guardado en: {salida}")


def main() -> None:
    asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    main()
