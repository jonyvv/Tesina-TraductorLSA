# -*- coding: utf-8 -*-
"""
backend/app/main.py

Punto de entrada de FastAPI. Arma el grafo de dependencias:
Preprocesador + ModeloLSE -> TraductorService -> WebSocketHandler

Correr con:
    uvicorn app.main:app --reload --port 8000
(desde la carpeta backend/, con el entorno virtual activado)
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .modelo_lse import ModeloLSE
from .preprocesador import Preprocesador
from .traductor_service import (
    MODO_SENAS,
    MODO_VENTANA,
    TAM_BUFFER_SUAVIZADO,
    VENTANA_INFERENCIA,
    TraductorService,
    modo_valido,
)
from .websocket_handler import WebSocketHandler

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.features import HAND_CONNECTIONS  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("lsa.main")

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "backend" / "models"

# Qué modelo se sirve, en orden de prioridad:
#   1. lo que diga LSA_MODEL_PATH (permite probar un checkpoint sin tocar código)
#   2. la BiLSTM de LSA64, si el .pt está presente (señas dinámicas, 64 clases)
#   3. el .joblib de scikit-learn (señas estáticas del dataset propio)
# El formato lo resuelve `modelos/factory.py` por la extensión del archivo.
# Se sirve el entrenado con la extracción original (IMAGE, umbral 0,6): 83,95 %
# sobre S01 y S02. `modelo_lsa64_lstm.pt` mide 86,90 %, pero se entrenó con la
# extracción nueva (VIDEO, 0,4) mientras el backend detecta en IMAGE, y esa
# combinación no está evaluada. La mejora se informa en la sección 14.6.5.
_MODELO_LSTM = MODELS_DIR / "modelo_lsa64_lstm.imagen06.pt"
RUTA_MODELO = Path(
    os.getenv("LSA_MODEL_PATH")
    or (_MODELO_LSTM if _MODELO_LSTM.exists() else MODELS_DIR / "modelo_lse.joblib")
)
UMBRAL_CONFIANZA = 0.6
# Ventana de inferencia y buffer de suavizado: los valores medidos viven en
# backend/app/traductor_service.py, y estas variables permiten moverlos sin
# tocar codigo (mismo criterio que LSA_MODEL_PATH).
VENTANA_INFERENCIA_EFECTIVA = int(os.getenv("LSA_VENTANA_INFERENCIA") or VENTANA_INFERENCIA)
BUFFER_SUAVIZADO_EFECTIVO = int(os.getenv("LSA_BUFFER_SUAVIZADO") or TAM_BUFFER_SUAVIZADO)


def modo_segmentacion_del_entorno() -> str:
    """Modo de segmentación por omisión, de `LSA_MODO_SEGMENTACION`.

    Un valor mal escrito no tiene que impedir que el backend arranque: se avisa
    y se sigue con el modo histórico, que es el que el sistema usó siempre.
    """
    try:
        return modo_valido(os.getenv("LSA_MODO_SEGMENTACION"))
    except ValueError as exc:
        logger.warning("%s Se usa '%s'.", exc, MODO_VENTANA)
        return MODO_VENTANA


MODO_SEGMENTACION = modo_segmentacion_del_entorno()


def bandera(valor: str | None) -> bool:
    """Lee una bandera de entorno o de query: 1/true/si/on prenden."""
    return str(valor or "").strip().lower() in {"1", "true", "si", "sí", "on"}


# Alinear la frecuencia de los cuadros con la del entrenamiento (acción (a) de
# la sección 14.8.2). Sólo tiene efecto con el modo de seña completa, que es el
# único que ve la seña entera antes de clasificarla.
REMUESTREO = bandera(os.getenv("LSA_REMUESTREO"))


def origenes_permitidos(valor: str | None) -> list[str]:
    """Orígenes que acepta CORS, a partir de `LSA_CORS_ORIGINS`.

    Sin la variable (desarrollo local) se acepta cualquier origen. En el deploy
    hay que fijarla al dominio real, separando varios con coma:
        LSA_CORS_ORIGINS=https://traductor-lsa.onrender.com
    Se configura por entorno y no en el código porque el dominio no se conoce
    hasta crear el servicio, y cambiarlo no debería requerir un commit.

    Nota: cuando el frontend lo sirve este mismo backend (el caso del
    Dockerfile), el navegador no hace pedidos cross-origin y CORS no interviene;
    la restricción importa si alguien sirve el frontend desde otro dominio o
    para que otro sitio no pueda usar la API.
    """
    if not valor or not valor.strip():
        return ["*"]
    return [origen.strip().rstrip("/") for origen in valor.split(",") if origen.strip()]


def origen_ws_permitido(origen: str | None, permitidos: list[str]) -> bool:
    """Si una conexión WebSocket con ese header `Origin` puede aceptarse.

    Hace falta porque **CORS no protege los WebSocket**: `CORSMiddleware` solo
    interviene en pedidos HTTP, y el navegador tampoco aplica la política de
    mismo origen al abrir un WebSocket. Sin este chequeo, `LSA_CORS_ORIGINS`
    restringe `/health` y `/model/info` —que no hacen nada interesante— mientras
    `/ws/translate`, que es todo el sistema, queda abierto a cualquier página.
    En la capa gratuita eso es, además, CPU ajena consumiendo la cuota.

    Un `Origin` ausente se acepta: ninguna página web puede omitirlo, así que
    permitirlo no debilita la protección contra otros sitios, y es lo que
    mandan los clientes que no son navegadores (los tests, un script de prueba).
    Contra esos, ni CORS ni esto sirven de nada: quien controla el cliente
    controla el header.
    """
    if "*" in permitidos:
        return True
    if origen is None:
        return True
    return origen.strip().rstrip("/") in permitidos

# --- Construcción de dependencias (equivalente al "carga modelo" del diagrama) ---
# Nota: tanto `Preprocesador` (requiere el archivo hand_landmarker.task, ver
# common/download_model.py) como `ModeloLSE` (requiere el .joblib entrenado)
# pueden no estar disponibles todavía en un checkout nuevo del proyecto. El
# arranque del servidor NO debe fallar por eso -> se resuelven de forma
# perezosa al iniciar, y /health refleja el estado real.
preprocesador: Preprocesador | None = None
modelo = ModeloLSE(ruta_modelo=str(RUTA_MODELO), umbral_confianza=UMBRAL_CONFIANZA)
traductor_service: TraductorService | None = None
ws_handler: WebSocketHandler | None = None


def inicializar() -> None:
    global preprocesador, traductor_service, ws_handler

    try:
        preprocesador = Preprocesador(max_num_hands=2)
        logger.info("Preprocesador (MediaPipe HandLandmarker) inicializado.")
    except FileNotFoundError as exc:
        logger.warning(
            "%s\nEl backend arrancará igual, pero /ws/translate va a fallar "
            "hasta que corras: python common/download_model.py",
            exc,
        )

    try:
        modelo.cargar()
        logger.info("Modelo cargado. Clases: %s", modelo.clases)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning(
            "%s\nEl backend arrancará igual, pero /ws/translate va a fallar "
            "hasta que exista un modelo entrenado válido "
            "(ver ml/train.py o ml/train_lsa64.py).",
            exc,
        )

    if preprocesador is not None:
        traductor_service = TraductorService(
            preprocesador=preprocesador,
            modelo=modelo,
            tam_buffer_suavizado=BUFFER_SUAVIZADO_EFECTIVO,
            ventana_inferencia=VENTANA_INFERENCIA_EFECTIVA,
            modo=MODO_SEGMENTACION,
            remuestreo=REMUESTREO,
        )
        ws_handler = WebSocketHandler(servicio=traductor_service)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # `@app.on_event("startup")` está deprecado en FastAPI; el reemplazo es este
    # context manager, que además da un lugar explícito para liberar recursos al
    # apagar (MediaPipe mantiene handles nativos abiertos).
    inicializar()
    yield
    if preprocesador is not None:
        preprocesador.close()
        logger.info("Preprocesador liberado.")


app = FastAPI(title="Traductor LSA API", version="0.1.0", lifespan=lifespan)

ORIGENES_PERMITIDOS = origenes_permitidos(os.getenv("LSA_CORS_ORIGINS"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGENES_PERMITIDOS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "preprocesador_listo": preprocesador is not None,
        "modelo_cargado": modelo.model is not None,
        "modelo": RUTA_MODELO.name,
        "clases": modelo.clases,
        "listo_para_traducir": ws_handler is not None and modelo.model is not None,
    }


@app.get("/model/info")
def model_info() -> dict:
    return {
        "clases": modelo.clases,
        "umbral_confianza": modelo.umbral_confianza,
        "feature_version": modelo.feature_version_entrenamiento,
        # Con un modelo de secuencias (la BiLSTM de LSA64) el backend no puede
        # predecir hasta juntar `ventana_inferencia` frames CON mano detectada.
        # El cliente lo necesita para no interpretar ese arranque como un error.
        "requiere_secuencia": modelo.requiere_secuencia,
        # La efectiva es la del servicio, no la del checkpoint: el checkpoint
        # solo fija el piso (ver TraductorService.__init__).
        "ventana_inferencia": (traductor_service.ventana_inferencia
                               if traductor_service is not None
                               else modelo.ventana_inferencia),
        # Cómo se decide qué tramo de video se clasifica (ver los modos en
        # traductor_service.py). El cliente lo muestra y puede pedir el otro con
        # `?modo=` al abrir el WebSocket.
        "modo_segmentacion": (traductor_service.modo if traductor_service else MODO_SEGMENTACION),
        "cuadros_sin_manos_para_cerrar": (
            traductor_service.cuadros_para_cerrar if traductor_service else None
        ),
        "max_cuadros_por_sena": (
            traductor_service.max_cuadros_sena if traductor_service else None
        ),
        # Alineación de frecuencia: con el modo de seña completa, la seña se
        # remuestrea al largo que tendría a la frecuencia del entrenamiento.
        "remuestreo": (traductor_service.remuestreo if traductor_service else REMUESTREO),
        "cuadros_por_segundo_entrenamiento": modelo.cuadros_por_segundo_entrenamiento,
        # El frontend dibuja el esqueleto de la mano con estas conexiones. Se
        # sirven desde acá en vez de hardcodearlas en el JS para que haya una
        # sola definición del esqueleto en todo el proyecto (misma razón por la
        # que existe common/: si cambia, no puede quedar desincronizado).
        "conexiones_mano": HAND_CONNECTIONS,
    }


@app.websocket("/ws/translate")
async def ws_translate(ws: WebSocket) -> None:
    if not origen_ws_permitido(ws.headers.get("origin"), ORIGENES_PERMITIDOS):
        # 1008 = policy violation. Se cierra ANTES del accept, así el handshake
        # nunca llega a completarse.
        logger.warning("WebSocket rechazado por origen: %s", ws.headers.get("origin"))
        await ws.close(code=1008)
        return

    if ws_handler is None:
        # El preprocesador (MediaPipe) no pudo inicializarse -> avisar y cerrar
        # en vez de crashear. Ver /health para diagnosticar qué falta.
        await ws.accept()
        await ws.send_text(
            '{"error": "Backend no inicializado del todo. '
            'Revisa /health: falta el modelo de MediaPipe o el modelo entrenado."}'
        )
        await ws.close()
        return

    # El modo de segmentación se puede pedir por conexión (`?modo=senas`), que
    # es lo que permite comparar los dos modos sin reiniciar el backend.
    try:
        modo = modo_valido(ws.query_params.get("modo"), por_omision=ws_handler.servicio.modo)
        cierre = ws.query_params.get("cierre")
        cuadros_para_cerrar = int(cierre) if cierre else None
        pedido_remuestreo = ws.query_params.get("remuestreo")
        remuestreo = bandera(pedido_remuestreo) if pedido_remuestreo is not None else None
        if remuestreo and modo != MODO_SENAS:
            # Se rechaza en vez de ignorarse: una opción que se pide y no se
            # aplica en silencio arruina cualquier medición.
            raise ValueError(
                "El remuestreo sólo se aplica con el modo de seña completa "
                f"(modo={MODO_SENAS}): la ventana deslizante no ve la seña entera."
            )
    except ValueError as exc:
        await ws.accept()
        await ws.send_text(json.dumps({"error": str(exc)}, ensure_ascii=False))
        await ws.close(code=1008)
        return

    await ws_handler.conectar(ws, modo=modo, cuadros_para_cerrar=cuadros_para_cerrar,
                              remuestreo=remuestreo)
    await ws_handler.recibir_frame(ws)


# Sirve el frontend estático (HTML/JS/CSS) directamente desde FastAPI para no
# necesitar un segundo servidor durante el desarrollo/demo de la tesina.
frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
