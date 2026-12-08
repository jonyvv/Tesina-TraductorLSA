# -*- coding: utf-8 -*-
"""
common/features.py
===================

Módulo COMPARTIDO de extracción y normalización de landmarks de mano.

IMPORTANTE — por qué existe este módulo separado:
Este código es usado tanto por el pipeline de captura/entrenamiento (carpeta `ml/`)
como por el backend de inferencia en tiempo real (carpeta `backend/`). Si esta lógica
se duplicara en ambos lados (como pasaba en el prototipo original de escritorio) y
un día se modifica en un solo lugar, el modelo entrenado y el modelo en producción
quedan desincronizados de forma silenciosa: no hay ningún error, simplemente
predicciones incorrectas. Por eso vive en un único lugar y ambos lados lo importan.

NOTA IMPORTANTE SOBRE LA API DE MEDIAPIPE (verificado al armar este proyecto):

El prototipo original usaba `mediapipe.solutions.hands`, la API "legacy". Esa API
YA NO viene incluida en los paquetes de `mediapipe` que se instalan hoy con pip
(a partir de aproximadamente la serie 0.10.21+, `import mediapipe as mp;
mp.solutions` directamente no existe — es un problema conocido y sin resolver
en el repositorio oficial de Google, ver github.com/google-ai-edge/mediapipe
issues #6192, #6200, #6204). Se comprobó al armar este proyecto: con
`mediapipe==0.10.33` instalado desde PyPI, `mp.solutions.hands` lanza
`AttributeError: module 'mediapipe' has no attribute 'solutions'`.

Por eso este módulo usa la API soportada actualmente: **MediaPipe Tasks**
(`mediapipe.tasks.vision.HandLandmarker`). Es la misma tecnología por debajo
(el mismo modelo de detección de manos de Google), pero con una interfaz
distinta y, a diferencia de la legacy, requiere descargar explícitamente el
archivo del modelo (`hand_landmarker.task`) — ver `common/download_model.py`.

Decisiones de diseño del esquema de features (corrigen problemas detectados
en el análisis del prototipo de escritorio):

1. Vector de longitud FIJA con slots estables para mano IZQUIERDA y mano DERECHA
   (según `handedness`), en vez de tomar "la mano [0]" según el orden de
   detección. Esto permite reconocer señas bimanuales y evita que el mismo
   gesto genere vectores distintos según el orden en que se detectaron las manos.

2. Normalización respecto a la muñeca (traslación) y al tamaño de la mano (escala).
   Sin esto, la misma seña genera vectores distintos según la distancia a la
   cámara o la posición dentro del encuadre.

3. Flag de presencia explícito por mano (0.0 / 1.0), para que el modelo pueda
   distinguir "mano ausente" de "mano en el origen de coordenadas".

4. FEATURE_VERSION explícito: si el esquema de features cambia, hay que subir
   la versión y re-entrenar. El backend valida esto al cargar el modelo (ver
   backend/app/modelo_lse.py) para no servir predicciones con features
   desalineadas.

5. ORIENTACIÓN CANÓNICA DE LA IMAGEN: espejada (ver ESPEJADO_CANONICO abajo).
   Este es un contrato que NO se puede validar automáticamente y que hay que
   respetar en los dos extremos del pipeline. Ver la nota completa ahí.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constantes del esquema de features
# ---------------------------------------------------------------------------

FEATURE_VERSION = "v1"

NUM_LANDMARKS = 21          # puntos del esqueleto de la mano que da MediaPipe
COORDS_PER_LANDMARK = 3     # x, y, z
ANGLES_PER_HAND = 5         # un ángulo por dedo (pulgar, índice, medio, anular, meñique)
PRESENCE_FLAG_LEN = 1

FEATURES_PER_HAND = (
    PRESENCE_FLAG_LEN + (NUM_LANDMARKS * COORDS_PER_LANDMARK) + ANGLES_PER_HAND
)  # 1 + 63 + 5 = 69

NUM_HANDS = 2  # slots fijos: [izquierda, derecha]

# Configuracion del detector. Se centraliza porque tiene que ser IDENTICA en
# extraccion y en servido: cambiarla en un solo lado desalinea las features sin
# que FEATURE_VERSION se entere (versiona el esquema, no al detector).
# Nota: en IMAGE, min_tracking_confidence no tiene ningun efecto.
# Umbral de deteccion. 0,6 y no 0,4: el modelo servido se entreno con la
# extraccion original (IMAGE, 0,6), asi que detectar en vivo con 0,4 seria
# alimentarlo con otra distribucion. En modo VIDEO, bajarlo a 0,4 recupera 241
# de las 338 secuencias descartadas y mide mejor (deteccion_barrido.json,
# seccion 14.6.5), pero ese modelo no es el que se sirve: para reproducir esa
# extraccion hay que pasar --detection-confidence 0.4 explicito.
DEFAULT_DETECTION_CONFIDENCE = 0.6

# Modo del detector. Hay DOS defaults porque los dos usos son distintos:
#
#   DEFAULT_RUNNING_MODE      = IMAGE, para uso en vivo (backend, captura).
#   EXTRACTION_RUNNING_MODE   = VIDEO, para extraer features de un dataset.
#
# VIDEO rinde bastante mas —el tracker entre cuadros sube la retencion del
# 69,9 % al 89,5 %— pero un detector en modo VIDEO es ESTADO DE UN STREAM:
# necesita un timestamp estrictamente creciente y no se puede compartir entre
# conexiones (ver HandDetector.process). El backend comparte UN HandLandmarker
# entre todos los clientes detras de un lock, asi que ahi VIDEO no es una
# opcion sin darle un detector propio a cada conexion. Por eso el default de
# la libreria sigue siendo IMAGE y el de la extraccion es explicito.
DEFAULT_RUNNING_MODE = "IMAGE"
EXTRACTION_RUNNING_MODE = "VIDEO"
RUNNING_MODES = ("IMAGE", "VIDEO")
FEATURE_VECTOR_LENGTH = FEATURES_PER_HAND * NUM_HANDS  # 138

# ---------------------------------------------------------------------------
# Contrato de orientación de la imagen — LEER ANTES DE TOCAR LA CAPTURA
# ---------------------------------------------------------------------------
# El vector de features usa slots FIJOS por handedness: los primeros 69 valores
# son siempre la mano izquierda y los últimos 69 la derecha. MediaPipe decide
# cuál es cuál a partir de la imagen que recibe — así que si la captura del
# dataset y la inferencia en producción le pasan imágenes con orientación
# OPUESTA, la misma seña cae en el slot contrario al que se entrenó. El vector
# queda espejado respecto a lo aprendido y el modelo predice cualquier cosa.
#
# No hay forma de detectar esto automáticamente: los vectores tienen la
# longitud correcta, la FEATURE_VERSION coincide, y no se lanza ningún error.
# Solo baja la accuracy sin explicación. Por eso se fija acá, en el módulo
# compartido, una única convención para todo el proyecto:
#
#   >>> La imagen se procesa SIEMPRE ESPEJADA horizontalmente. <<<
#
# Se eligió "espejada" y no "cruda" por dos motivos:
#   1. Es lo que ya venía haciendo ml/capture_dataset.py (cv2.flip(frame, 1)),
#      así que los datasets capturados hasta hoy siguen siendo válidos.
#   2. Es la orientación natural para el usuario: se ve como en un espejo, que
#      es lo que espera de una webcam, y el modelo ve exactamente lo mismo que
#      ve la persona.
#
# Quién tiene que cumplirlo:
#   - ml/capture_dataset.py  -> cv2.flip(frame, 1) antes de detector.process()
#   - frontend/index.html    -> ctx.scale(-1, 1) al dibujar el frame a enviar
#                               (¡el `transform: scaleX(-1)` del CSS NO alcanza:
#                                es solo presentación, drawImage lee el frame
#                                original sin espejar!)
ESPEJADO_CANONICO = True

# ---------------------------------------------------------------------------
# Variante v2: ubicacion de la mano
# ---------------------------------------------------------------------------
# normalize_landmarks() centra en la muneca, asi que DONDE esta la mano en el
# espacio se pierde: solo queda la forma. En una lengua de senas la ubicacion es
# uno de los parametros fonologicos: dos senas con la misma configuracion y el
# mismo movimiento pero hechas a distinta altura son indistinguibles en v1.
#
# v2 agrega la posicion de la muneca (landmark 0) en coordenadas de imagen
# normalizadas por MediaPipe, o sea x,y en [0,1] y z relativo. Tres numeros por
# mano.
#
# Limitacion conocida: la posicion queda referida al encuadre, no al cuerpo. En
# LSA64 eso alcanza porque la camara es fija y hay marcas en el piso, pero para
# la webcam habria que normalizar contra un punto del cuerpo (hombros o nariz
# via MediaPipe Pose). El propio dataset publica las posiciones normalizadas
# respecto de la cabeza, senal de que sus autores tambien lo consideraron
# necesario.
POSITION_PER_HAND = 3  # muneca: x, y, z

FEATURES_PER_HAND_CON_POSICION = FEATURES_PER_HAND + POSITION_PER_HAND  # 72
FEATURE_VECTOR_LENGTH_CON_POSICION = FEATURES_PER_HAND_CON_POSICION * NUM_HANDS  # 144
FEATURE_VERSION_CON_POSICION = "v2"


def per_hand_width(feature_vector_length: int) -> int:
    """Ancho del bloque de una mano. NO usar la constante FEATURES_PER_HAND para
    indexar: con v2 el bloque mide 72, no 69."""
    return feature_vector_length // NUM_HANDS


def incluye_posicion(feature_vector_length: int) -> bool:
    return per_hand_width(feature_vector_length) == FEATURES_PER_HAND_CON_POSICION


def remuestrear_secuencia(secuencia: np.ndarray, nuevo_largo: int) -> np.ndarray:
    """Lleva una secuencia (T, F) a `nuevo_largo` cuadros, por **vecino más
    cercano** sobre el eje temporal.

    Vive acá, y no en el pipeline de entrenamiento, porque lo usan los dos lados:
    la aumentación por escala temporal (`ml/lsa64/augment.py`) y el backend, que
    alinea la frecuencia de los cuadros que llegan de la cámara con la del
    entrenamiento (`backend/app/traductor_service.py`). Es la misma operación y
    tiene que ser la misma en los dos lugares.

    **No interpola a propósito.** Promediar dos cuadros inventaría poses
    intermedias que nunca ocurrieron y, sobre todo, ensuciaría el flag de
    presencia: la media entre "mano detectada" y "mano ausente" daría medio flag,
    que es un cuadro con datos falsos. Repetir el cuadro más cercano no inventa
    nada.
    """
    if secuencia.ndim != 2:
        raise ValueError("La secuencia debe tener forma (T, F).")
    largo = len(secuencia)
    nuevo_largo = max(1, int(nuevo_largo))
    if largo == 0 or nuevo_largo == largo:
        return secuencia
    if largo == 1:
        return np.repeat(secuencia, nuevo_largo, axis=0)
    idx = np.clip(np.round(np.linspace(0, largo - 1, nuevo_largo)).astype(int), 0, largo - 1)
    return secuencia[idx]


def presence_indices(feature_vector_length: int) -> list[int]:
    """Indices del flag de presencia de cada mano, para cualquier version."""
    ancho = per_hand_width(feature_vector_length)
    return [mano * ancho for mano in range(NUM_HANDS)]


def coord_slices(feature_vector_length: int) -> list[slice]:
    """Bloque de coordenadas normalizadas de cada mano.

    Excluye a proposito el flag de presencia, los angulos y —en v2— la posicion:
    las coordenadas de imagen viven en [0,1] mientras las normalizadas van en
    ~[-3,3], asi que un mismo sigma de ruido le pegaria muchisimo mas fuerte a la
    posicion. Que la posicion sirva es una hipotesis a medir; agregarle ruido en
    la misma corrida confundiria las dos cosas.
    """
    ancho = per_hand_width(feature_vector_length)
    inicio = PRESENCE_FLAG_LEN + (POSITION_PER_HAND if incluye_posicion(feature_vector_length) else 0)
    largo = NUM_LANDMARKS * COORDS_PER_LANDMARK
    return [slice(mano * ancho + inicio, mano * ancho + inicio + largo) for mano in range(NUM_HANDS)]


def feature_version_de(incluir_posicion: bool) -> str:
    return FEATURE_VERSION_CON_POSICION if incluir_posicion else FEATURE_VERSION


def feature_vector_length_de(incluir_posicion: bool) -> int:
    return FEATURE_VECTOR_LENGTH_CON_POSICION if incluir_posicion else FEATURE_VECTOR_LENGTH

# Cadenas de landmarks para calcular el ángulo de flexión de cada dedo
# (base de la mano -> nudillo -> punta), igual criterio que el prototipo original.
FINGER_CHAINS = [
    [0, 1, 2, 3, 4],      # pulgar
    [0, 5, 6, 7, 8],      # índice
    [0, 9, 10, 11, 12],   # medio
    [0, 13, 14, 15, 16],  # anular
    [0, 17, 18, 19, 20],  # meñique
]

# Ruta por defecto del modelo descargado por common/download_model.py
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


@dataclass
class FeatureExtractionResult:
    """Resultado de procesar un frame: el vector de features + info de debug/UI."""
    vector: np.ndarray               # shape (FEATURE_VECTOR_LENGTH,)
    left_present: bool
    right_present: bool
    raw_result: object = None        # HandLandmarkerResult crudo, útil para dibujar overlay

    def any_hand_present(self) -> bool:
        return self.left_present or self.right_present


# ---------------------------------------------------------------------------
# Funciones internas de cálculo (no dependen de MediaPipe directamente,
# reciben arrays de numpy — así se pueden testear sin cámara ni modelo)
# ---------------------------------------------------------------------------

def normalize_landmarks(landmarks_xyz: np.ndarray) -> np.ndarray:
    """
    Normaliza landmarks para que sean invariantes a:
      - posición de la mano en el encuadre (se centra en la muñeca, landmark 0)
      - distancia de la mano a la cámara (se reescala por un tamaño de referencia
        de la propia mano: distancia muñeca -> base del dedo medio, landmark 9)
    """
    wrist = landmarks_xyz[0].copy()
    centered = landmarks_xyz - wrist
    scale = np.linalg.norm(centered[9]) + 1e-6
    return centered / scale


def calculate_angles(landmarks_xyz: np.ndarray) -> list[float]:
    """Ángulo de flexión de cada dedo, calculado sobre landmarks ya normalizados."""
    angles = []
    for chain in FINGER_CHAINS:
        p1 = landmarks_xyz[chain[0]]
        p2 = landmarks_xyz[chain[2]]
        p3 = landmarks_xyz[chain[4]]
        v1, v2 = p1 - p2, p3 - p2
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angles.append(float(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
    return angles


def _hand_feature_vector(landmark_list, incluir_posicion: bool = False) -> np.ndarray:
    """`landmark_list`: lista de 21 NormalizedLandmark (con atributos .x .y .z).

    Layout por mano: [presencia] (+ [muneca x,y,z] si v2) + [21x3 coords
    normalizadas] + [5 angulos]. La posicion va pegada a la presencia para que el
    flag quede siempre en el indice 0 del bloque, que es de lo que dependen el
    filtrado de frames vacios y la augmentation.
    """
    raw = np.array([[lm.x, lm.y, lm.z] for lm in landmark_list], dtype=np.float32)
    norm = normalize_landmarks(raw)
    angles = calculate_angles(norm)
    partes = [np.array([1.0], dtype=np.float32)]
    if incluir_posicion:
        # Muneca SIN normalizar: es justamente la informacion que
        # normalize_landmarks() descarta.
        partes.append(raw[0].astype(np.float32))
    partes.append(norm.flatten().astype(np.float32))
    partes.append(np.array(angles, dtype=np.float32))
    return np.concatenate(partes)


def _empty_hand_vector(incluir_posicion: bool = False) -> np.ndarray:
    ancho = FEATURES_PER_HAND_CON_POSICION if incluir_posicion else FEATURES_PER_HAND
    return np.zeros(ancho, dtype=np.float32)


# ---------------------------------------------------------------------------
# API pública — extracción a partir del resultado de MediaPipe Tasks
# ---------------------------------------------------------------------------

def build_feature_vector(
    hand_landmarker_result, incluir_posicion: bool = False
) -> FeatureExtractionResult:
    """
    Construye el vector de features de un frame a partir de un
    `mediapipe.tasks.vision.HandLandmarkerResult` (el resultado de
    `HandLandmarker.detect(...)`).

    Devuelve siempre un vector de longitud FEATURE_VECTOR_LENGTH, aunque no se
    detecte ninguna mano (en ese caso, todo en ceros con presencia=False).
    """
    left = _empty_hand_vector(incluir_posicion)
    right = _empty_hand_vector(incluir_posicion)
    left_present = False
    right_present = False

    hand_landmarks_list = getattr(hand_landmarker_result, "hand_landmarks", None) or []
    handedness_list = getattr(hand_landmarker_result, "handedness", None) or []

    for landmark_list, handedness in zip(hand_landmarks_list, handedness_list):
        # handedness es una lista de Category; tomamos la de mayor score (la [0]).
        label = handedness[0].category_name  # "Left" o "Right"
        vec = _hand_feature_vector(landmark_list, incluir_posicion)
        if label == "Left":
            left = vec
            left_present = True
        else:
            right = vec
            right_present = True

    vector = np.concatenate([left, right])
    return FeatureExtractionResult(
        vector=vector,
        left_present=left_present,
        right_present=right_present,
        raw_result=hand_landmarker_result,
    )


def landmarks_para_overlay(hand_landmarker_result, decimales: int = 4) -> list[dict]:
    """Serializa los landmarks a una estructura liviana para dibujar en el cliente.

    Devuelve una lista con una entrada por mano detectada:
        [{"mano": "Left", "puntos": [[x, y], ...21 pares...]}, ...]

    Coordenadas normalizadas [0, 1] respecto del frame que se procesó, así el
    frontend las escala al tamaño que tenga el canvas sin saber nada del backend.
    Se omite `z` (no aporta al overlay 2D) y se redondea, para que el JSON que
    viaja por el WebSocket ~8 veces por segundo se mantenga chico: con dos manos
    son 84 números, menos de 1 KB por frame.

    IMPORTANTE: estas coordenadas están en el sistema del frame YA ESPEJADO (ver
    ESPEJADO_CANONICO). Como el cliente muestra el video espejado, se pueden
    dibujar directamente, sin volver a invertir la x.
    """
    manos = []
    lista_landmarks = getattr(hand_landmarker_result, "hand_landmarks", None) or []
    lista_handedness = getattr(hand_landmarker_result, "handedness", None) or []

    for landmarks, handedness in zip(lista_landmarks, lista_handedness):
        manos.append({
            "mano": handedness[0].category_name if handedness else "Unknown",
            "puntos": [[round(float(lm.x), decimales), round(float(lm.y), decimales)]
                       for lm in landmarks],
        })
    return manos


PASO_TIMESTAMP_MS = 33  # ~30 fps, la frecuencia efectiva con la que se extrajo LSA64


def siguiente_timestamp_ms(anterior: int, propuesto: Optional[int] = None,
                           paso: int = PASO_TIMESTAMP_MS) -> int:
    """Siguiente timestamp válido para el modo VIDEO de MediaPipe.

    `detect_for_video` exige timestamps **estrictamente crecientes** y aborta si
    recibe uno repetido o anterior al último. Eso pasa solo con cuadros muy
    seguidos, cuando dos caen en el mismo milisegundo redondeado, así que acá se
    corrige empujando un milisegundo en vez de hacer fallar la extracción entera
    por un redondeo.

    Con `propuesto=None` (el llamador no sabe en qué momento va el cuadro)
    avanza `paso` milisegundos, que equivale a suponer 30 cuadros por segundo.
    """
    if propuesto is None:
        return anterior + paso if anterior >= 0 else 0
    return max(int(propuesto), anterior + 1)


class HandDetector:
    """
    Wrapper fino sobre `mediapipe.tasks.vision.HandLandmarker`, en modo IMAGE
    (el de siempre: cada cuadro se procesa solo, como llegan por WebSocket o
    desde una cámara leída con OpenCV) o en modo VIDEO, que sigue la mano entre
    cuadros y por eso necesita el timestamp de cada uno. El modo VIDEO arrastra
    estado: un detector sirve para UN video, no para varios (ver
    `ml/lsa64/extract.py`).

    Uso:
        detector = HandDetector()
        result = detector.process(frame_bgr)   # frame_bgr: array de OpenCV
        extraccion = build_feature_vector(result)
        detector.close()

    O como context manager:
        with HandDetector() as detector:
            result = detector.process(frame_bgr)
    """

    def __init__(self, model_path: Optional[str] = None, max_num_hands: int = 2,
                 min_hand_detection_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
                 min_tracking_confidence: float = 0.5,
                 running_mode: str = DEFAULT_RUNNING_MODE):
        import mediapipe as mp

        # Se valida ANTES de tocar el disco para que un modo mal escrito falle
        # con un mensaje claro aunque falte el archivo del modelo.
        modo = (running_mode or "image").strip().lower()
        if modo not in ("image", "video"):
            raise ValueError(
                f"running_mode invalido: {running_mode!r}. Valores validos: 'image', 'video'."
            )

        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo de MediaPipe en '{path}'.\n"
                f"Corré primero:\n    python common/download_model.py\n"
                f"para descargar 'hand_landmarker.task' (una sola vez, ~8 MB)."
            )

        modos = {
            "image": mp.tasks.vision.RunningMode.IMAGE,
            "video": mp.tasks.vision.RunningMode.VIDEO,
        }
        base_options = mp.tasks.BaseOptions(model_asset_path=str(path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=modos[modo],
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mp = mp
        self._modo = modo
        self._ultimo_timestamp_ms = -1
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    @property
    def running_mode(self) -> str:
        """`"image"` o `"video"`: con cual de los dos modos se creo el detector."""
        return self._modo

    def process(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None):
        """Recibe un frame BGR (formato OpenCV) y devuelve un HandLandmarkerResult.

        `timestamp_ms` solo se usa en modo VIDEO, que necesita saber en que
        momento del video va cada cuadro para seguir la mano entre uno y otro.
        En modo IMAGE se ignora, asi que el mismo codigo sirve para los dos.

        MediaPipe exige que esos timestamps sean estrictamente crecientes dentro
        de la vida del detector y aborta con uno que no avanza; aca se corrigen
        con `siguiente_timestamp_ms`, asi que un redondeo no tira abajo la
        extraccion entera. Aun asi, un detector en modo VIDEO es ESTADO de UN
        stream: no se puede compartir entre videos ni entre conexiones.
        """
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._modo == "image":
            return self._landmarker.detect(mp_image)
        self._ultimo_timestamp_ms = siguiente_timestamp_ms(
            self._ultimo_timestamp_ms, timestamp_ms
        )
        return self._landmarker.detect_for_video(mp_image, self._ultimo_timestamp_ms)

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def new_hands_detector(model_path: Optional[str] = None, max_num_hands: int = 2,
                        min_hand_detection_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
                        min_tracking_confidence: float = 0.5,
                        running_mode: str = DEFAULT_RUNNING_MODE) -> HandDetector:
    """Factory con parámetros consistentes en todo el proyecto (captura,
    entrenamiento y backend). Ver `HandDetector` para el detalle de uso.

    Los valores por omisión son los que se usaron para extraer las
    características con las que está entrenado el modelo servido: cambiarlos
    cambia los landmarks, así que un caché extraído con otros no es comparable
    (`ml/lsa64/cache.py` lo registra y lo chequea)."""
    return HandDetector(
        model_path=model_path,
        max_num_hands=max_num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        running_mode=running_mode,
    )


def mediapipe_version() -> str:
    """Version de MediaPipe instalada, para registrarla junto a las features.

    FEATURE_VERSION versiona el ESQUEMA del vector (este modulo), no quien
    produce los landmarks. Un salto de version de MediaPipe puede cambiar los
    valores dejando el esquema intacto, asi que la provenencia se guarda
    aparte: ver build_meta() en ml/lsa64/cache.py.
    """
    try:
        import mediapipe

        return str(mediapipe.__version__)
    except Exception:
        return "desconocida"


# ---------------------------------------------------------------------------
# Utilidad de dibujo (reemplaza a mp.solutions.drawing_utils, que no existe
# más en la API nueva). Solo para visualización en capture_dataset.py — no
# se usa en el backend.
# ---------------------------------------------------------------------------

# Conexiones del esqueleto de la mano (21 puntos), equivalente a lo que
# exponía la API legacy como HAND_CONNECTIONS.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # pulgar
    (0, 5), (5, 6), (6, 7), (7, 8),          # índice
    (5, 9), (9, 10), (10, 11), (11, 12),     # medio
    (9, 13), (13, 14), (14, 15), (15, 16),   # anular
    (13, 17), (17, 18), (18, 19), (19, 20),  # meñique
    (0, 17),                                  # palma
]


def draw_landmarks(frame_bgr: np.ndarray, hand_landmarker_result) -> None:
    """Dibuja los landmarks y conexiones sobre `frame_bgr`, in-place.
    Reemplazo mínimo de `mp.solutions.drawing_utils.draw_landmarks`."""
    import cv2

    h, w = frame_bgr.shape[:2]
    hand_landmarks_list = getattr(hand_landmarker_result, "hand_landmarks", None) or []

    for landmark_list in hand_landmarks_list:
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmark_list]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, points[a], points[b], (0, 255, 0), 2)
        for x, y in points:
            cv2.circle(frame_bgr, (x, y), 3, (255, 0, 0), -1)
