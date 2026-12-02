# -*- coding: utf-8 -*-
"""
Formato de "clip": una tira de cuadros ya codificados tal como el cliente los
manda por el WebSocket, guardada en un archivo para poder reproducirla.

Para qué existe
---------------
La tabla de latencia de la sección 14.8.1 y la comparación de los tres modos de
segmentación de la 14.8.2 piden medir el sistema en vivo. Medirlo frente a la
cámara tiene dos problemas para un trabajo que se publica:

1. **No es reproducible.** Cada corrida es una seña distinta, hecha a otra
   velocidad y con otra luz, así que los números de dos modos no se pueden
   comparar entre sí: no se sabe si la diferencia es del modo o de la seña.
2. **No deja evidencia.** El panel del cliente muestra un promedio en pantalla y
   nada más; no queda un archivo que se pueda citar ni volver a correr.

Un clip resuelve las dos cosas: se graba **una vez** frente a la cámara y después
se reproduce cuantas veces haga falta, con los tres modos y a las dos
frecuencias, sabiendo que todos vieron exactamente los mismos bytes.

Qué guarda, y por qué los bytes del cable
-----------------------------------------
Guarda el JPEG tal como viaja, no el cuadro crudo de la cámara. O sea que el
clip ya tiene aplicadas las tres cosas que el cliente le hace a cada cuadro
antes de mandarlo (`frontend/app.js`, función `enviarFrame`):

- **espejado horizontal** — es el contrato `ESPEJADO_CANONICO` de
  `common/features.py`: todo el pipeline procesa la imagen espejada, y si un
  extremo no lo respeta MediaPipe asigna la handedness al revés y la seña cae en
  el slot equivocado del vector. No da error: sólo predice peor;
- **escalado a `ANCHO_ENVIO` px de ancho**, conservando la proporción;
- **JPEG con calidad `CALIDAD_JPEG`**.

Dejar el crudo y codificar al reproducir sería más flexible, pero volvería a
meter variabilidad entre corridas (la codificación no es determinística entre
versiones de OpenCV) justo en lo que se quiere mantener fijo.

Formato del archivo
-------------------
Un ZIP, para que se pueda abrir con cualquier descompresor y mirar los cuadros
sin este módulo:

    meta.json            # cómo se grabó (ver METADATOS)
    cuadros/0000.jpg     # un archivo por cuadro, en orden de captura
    cuadros/0001.jpg
    ...

Se eligió ZIP y no `.npz` porque un `.npz` con bytes crudos no se puede
inspeccionar sin Python, y acá la posibilidad de abrir el clip y mirar qué se
grabó es parte de la evidencia.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Los tres valores con los que el cliente codifica cada cuadro. Están acá
# repetidos a propósito (el original es `frontend/app.js`): si allá cambian, acá
# hay que cambiarlos y volver a grabar los clips, porque un clip viejo sigue
# teniendo los bytes de antes. `meta.json` deja registrado con qué valores se
# grabó, justamente para poder darse cuenta.
ANCHO_ENVIO = 480
CALIDAD_JPEG = 70  # 0..100 en OpenCV; en el navegador es 0,7 sobre 1

CARPETA_CUADROS = "cuadros"
ARCHIVO_META = "meta.json"

#: Claves que `meta.json` siempre tiene. Las demás son libres.
METADATOS = ("sena", "fps_captura", "ancho", "calidad", "espejado", "cuadros", "origen")


@dataclass
class Clip:
    """Un clip leído de disco: los cuadros y cómo se grabaron."""

    cuadros: list[bytes]
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.cuadros)

    @property
    def sena(self) -> str:
        return str(self.meta.get("sena") or "(sin anotar)")

    @property
    def fps_captura(self) -> float:
        """Cuadros por segundo con los que se grabó.

        Importa al leer los resultados: si el clip se grabó a 30 fps y se
        reproduce a 8, se está mandando uno de cada ~4 cuadros, que es
        exactamente lo que hace la cámara en vivo a 8 fps.
        """
        try:
            return float(self.meta.get("fps_captura") or 0.0)
        except (TypeError, ValueError):
            return 0.0


def codificar_cuadro(frame_bgr: np.ndarray, ancho: int = ANCHO_ENVIO,
                     calidad: int = CALIDAD_JPEG) -> bytes:
    """Convierte un cuadro crudo de la cámara en los bytes que van por el cable.

    Hace, en este orden, lo mismo que `enviarFrame()` en el cliente: espeja,
    escala a `ancho` conservando la proporción y codifica a JPEG.

    El espejado va **antes** del escalado por claridad, no porque importe: son
    operaciones independientes.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("el cuadro está vacío")

    espejado = cv2.flip(frame_bgr, 1)

    alto_original, ancho_original = espejado.shape[:2]
    if ancho_original != ancho:
        alto = max(1, round(ancho * (alto_original / ancho_original)))
        # INTER_AREA es el que corresponde al achicar: promedia el bloque de
        # píxeles de origen en vez de muestrear uno solo, así que no deja los
        # dientes de sierra que le costarían a MediaPipe encontrar los dedos.
        espejado = cv2.resize(espejado, (ancho, alto), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", espejado, [int(cv2.IMWRITE_JPEG_QUALITY), int(calidad)])
    if not ok:
        raise RuntimeError("OpenCV no pudo codificar el cuadro a JPEG")
    return buffer.tobytes()


def guardar_clip(ruta: str | Path, cuadros: list[bytes], meta: dict[str, Any]) -> Path:
    """Escribe el clip en disco. Devuelve la ruta final."""
    if not cuadros:
        raise ValueError("no hay cuadros para guardar")

    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)

    completo = {
        "sena": None,
        "fps_captura": None,
        "ancho": ANCHO_ENVIO,
        "calidad": CALIDAD_JPEG,
        "espejado": True,
        "origen": None,
        **meta,
        # La cantidad se escribe siempre desde los cuadros reales, para que no
        # pueda quedar en desacuerdo con el contenido.
        "cuadros": len(cuadros),
    }

    # ZIP_STORED y no DEFLATE: los JPEG ya están comprimidos, así que deflate
    # agrega tiempo y no baja el tamaño.
    with zipfile.ZipFile(destino, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(ARCHIVO_META, json.dumps(completo, ensure_ascii=False, indent=2))
        for i, datos in enumerate(cuadros):
            zf.writestr(f"{CARPETA_CUADROS}/{i:04d}.jpg", datos)

    return destino


def leer_clip(ruta: str | Path) -> Clip:
    """Lee un clip de disco, con los cuadros en orden de captura."""
    origen = Path(ruta)
    if not origen.exists():
        raise FileNotFoundError(f"no existe el clip {origen}")

    with zipfile.ZipFile(origen) as zf:
        nombres = [n for n in zf.namelist() if n.startswith(f"{CARPETA_CUADROS}/")]
        if not nombres:
            raise ValueError(f"{origen} no tiene cuadros; ¿es un clip?")
        # El orden lo da el nombre, no el orden interno del ZIP: un
        # descompresor que reescriba el archivo podría alterarlo, y acá el orden
        # ES la señal.
        nombres.sort()
        cuadros = [zf.read(n) for n in nombres]

        meta: dict[str, Any] = {}
        if ARCHIVO_META in zf.namelist():
            meta = json.loads(zf.read(ARCHIVO_META).decode("utf-8"))

    return Clip(cuadros=cuadros, meta=meta)
