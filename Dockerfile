# =============================================================================
# Traductor LSA — imagen del backend (que además sirve el frontend estático)
# -----------------------------------------------------------------------------
# Un solo servicio cubre API + WebSocket + frontend, tal como está previsto en
# docs/ARQUITECTURA.md §8: en las capas gratuitas de Render/Railway cada servicio
# ocupa un slot, así que conviene no gastar dos.
#
# Construir y correr localmente:
#     docker build -t traductor-lsa .
#     docker run --rm -p 8000:8000 traductor-lsa
# =============================================================================

FROM python:3.12-slim

# - libglib2.0-0: la requiere MediaPipe en tiempo de ejecución.
# - libegl1 y libgles2: las carga libmediapipe.so, la biblioteca nativa que
#   MediaPipe usa para el hand_landmarker. Son EGL y OpenGL ES, no el libGL
#   de escritorio; sin ellas el backend muere al arrancar (OSError al dlopen).
# - No hacen falta las bibliotecas de X11: más abajo se fuerza una única
#   variante headless de OpenCV (ver el RUN de pip).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Las dependencias van primero y en su propia capa: mientras requirements.txt no
# cambie, Docker reutiliza esta capa y no reinstala MediaPipe en cada build
# (que es lo más lento de todo el proceso).
#
# PyTorch se instala ANTES y desde el índice de ruedas CPU: la versión por
# defecto de PyPI arrastra las bibliotecas de CUDA (~4,9 GB medidos) que el contenedor
# nunca usa, porque la BiLSTM infiere de a una ventana por vez en CPU en pocos
# milisegundos. Con torch ya instalado, el `torch==2.12.1` de requirements.txt
# queda satisfecho por la 2.12.1+cpu y pip no baja la versión con CUDA.
#
# MediaPipe declara como dependencia `opencv-contrib-python`, la versión con
# interfaz gráfica, que pisa el `cv2` de la headless y al importarse pide
# bibliotecas de X11 (libxcb.so.1) que esta imagen no tiene: el backend no
# arrancaba. Se desinstala y se reinstala la headless, que tiene todo lo que
# usan backend/ y common/ (imdecode, cvtColor, flip, line, circle).
COPY backend/requirements.txt ./backend/requirements.txt
# MediaPipe declara `opencv-contrib-python` (con GUI) y pip la instala por
# encima del headless que pide requirements.txt: las dos proveen el mismo
# módulo `cv2` y la que queda en disco necesita libxcb, que esta imagen no
# trae -> `import cv2` falla y el backend no arranca. Desinstalar contrib y
# nada más tampoco alcanza, porque al desinstalarla se lleva archivos
# compartidos de `cv2/`: por eso la headless se reinstala a la fuerza y sin
# dependencias, en la misma versión exacta que backend/requirements.txt y que
# la integración continua (.github/workflows/pruebas.yml).
RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r backend/requirements.txt \
    && pip uninstall -y opencv-contrib-python \
    && pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless==5.0.0.93

# El modelo de MediaPipe se descarga en tiempo de BUILD para que la imagen quede
# autocontenida: si se bajara al arrancar, cada despliegue dependería de que
# storage.googleapis.com esté accesible desde el entorno de producción.
COPY common/ ./common/
RUN python common/download_model.py

COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Usuario sin privilegios: si algo se compromete, no corre como root.
RUN useradd --create-home --uid 1000 lsa && chown -R lsa:lsa /app
USER lsa

EXPOSE 8000

# Orígenes CORS permitidos (separados por coma). Vacío = cualquiera, que sirve
# en local; en el deploy definirlo en el panel de la plataforma con el dominio
# real, p. ej. LSA_CORS_ORIGINS=https://traductor-lsa.onrender.com
ENV LSA_CORS_ORIGINS=""

# Render/Railway inyectan el puerto en $PORT; en local cae a 8000.
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
