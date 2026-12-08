# Traductor de Lengua de Señas Argentina

Tesina de grado — Universidad Champagnat, 2026.
Leandro Provenzano y Jonatan Videla.

Aplicación web que reconoce señas aisladas de la LSA desde la cámara y muestra
su traducción al castellano escrito. El cliente captura el video; un backend en
Python con FastAPI extrae los 21 landmarks de cada mano con MediaPipe y arma un
vector de 138 características por cuadro; una red neuronal recurrente
bidireccional (BiLSTM), entrenada con PyTorch sobre el dataset público LSA64
(3200 videos, 64 señas, 10 personas), clasifica la secuencia.

## Resultados

Medidos con validación **leave-one-subject-out**: diez modelos, cada uno
evaluado sobre una persona que nunca vio durante el entrenamiento.

| Extracción de características | Exactitud (LOSO) | Sobre los 3200 videos | Reporte |
|---|---|---|---|
| Original — MediaPipe en modo imagen, umbral 0,6 (**es la que sirve el sistema**) | **81,7 % ± 7,9 %** | 73,2 % | `ml/reports/loso_do40_fd30.json` |
| Nueva — modo video, umbral 0,4 (mejora medida, todavía no desplegada) | **88,0 % ± 4,8 %** | 85,3 % | `ml/reports/loso_video_conf04.json` |

Las dos columnas de exactitud miden cosas distintas. La primera se calcula sobre
las secuencias en las que MediaPipe llega a detectar las manos. La segunda cuenta
como error los videos descartados por esa detección, así que es la cifra que
corresponde al dataset completo.

## El sistema desplegado

| Componente | Dirección pública |
|---|---|
| Interfaz web (sitio estático en Vercel) | https://frontend-theta-ten-45.vercel.app |
| Servicio de inferencia (túnel TLS) | https://freeing-harmless-senator.ngrok-free.dev |

El túnel se levanta a demanda y la dirección cambia al reiniciarlo: si no
responde, el servicio no está corriendo.

## Pruebas

225 pruebas automáticas entre `tests/` y `ml/tests/`. Corren en cada push, en
`.github/workflows/pruebas.yml`.

```bash
pytest tests ml/tests -q
```

## Punto de partida

El proyecto partió del prototipo de escritorio de
[Shadow026 (2025)](https://github.com/Shadow026/Traductor_de_Se-as). La Tabla 10
de la tesina delimita, componente por componente, qué se heredó de ahí y qué es
aporte propio.

## Licencia

MIT — ver [LICENSE](LICENSE).

## Estructura

```
lsa-traductor/
├── common/                 # Extracción/normalización de landmarks (compartido)
│   └── features.py
├── backend/                 # FastAPI: WebSocket + servicio de inferencia
│   ├── app/
│   │   ├── main.py
│   │   ├── frame.py
│   │   ├── preprocesador.py
│   │   ├── modelo_lse.py
│   │   ├── prediccion.py
│   │   ├── traductor_service.py
│   │   └── websocket_handler.py
│   ├── models/               # pesos entrenados (.joblib / .pt) — NO se versionan
│   └── requirements.txt
├── ml/                       # Captura de dataset + entrenamiento
│   ├── capture_dataset.py
│   ├── train.py                    # Random Forest vs. MLP (señas estáticas)
│   ├── train_dynamic_lstm.py       # LSTM (señas dinámicas, fase 2)
│   ├── extract_features.py         # LSA64 etapa 1: landmarks -> cache .npz
│   ├── train_lsa64.py              # LSA64 etapa 2: BiLSTM sobre el cache
│   ├── evaluate_loso.py            # validación leave-one-subject-out
│   ├── baseline_rf.py              # línea base Random Forest (mismo protocolo)
│   ├── comparar_modelos.py         # comparación pareada entre dos reportes LOSO
│   ├── analizar_movimiento.py      # movimiento por clase vs. ventaja de la red
│   ├── clip.py                     # formato de clip (cuadros tal como van por el cable)
│   ├── grabar_clip.py              # graba un clip de la cámara o de un video
│   ├── medir_tiempo_real.py        # latencia y modos de segmentación, sobre un clip
│   ├── evaluar_tiempo_real.py      # el modelo con ventana deslizante, como en la app
│   ├── medir_deteccion.py          # tasa de detección de MediaPipe (umbral y modo)
│   ├── medir_costo_frame.py        # costo por frame del backend y fps sostenibles
│   ├── lsa64/                      # implementación de LSA64 (cache, folds, fit)
│   ├── tests/                      # tests de splits, cache y entrenamiento
│   ├── reports/                    # matrices de confusión y reportes .json
│   └── requirements.txt
├── frontend/                 # cliente: cámara + WebSocket + UI
│   ├── index.html              # estructura (semántica y accesible)
│   ├── styles.css              # tokens de diseño + temas claro/oscuro
│   └── app.js                  # captura, WebSocket, overlay y métricas
├── tests/                    # tests automáticos (pytest)
│   ├── test_features.py
│   ├── test_modelo_lse.py
│   ├── test_traductor_service.py
│   ├── test_cors.py
│   └── test_backend_e2e.py
├── data/
│   └── sign_language_dataset/  # muestras capturadas (JSON)
├── Dockerfile                # imagen del backend (sirve también el frontend)
├── requirements-dev.txt      # dependencias para correr los tests
├── anteproyecto-v2.docx      # anteproyecto actualizado al estado real del proyecto
└── docs/
    ├── ARQUITECTURA.md       # documento de arquitectura formal
    ├── PROXIMOS_PASOS.md     # resultados, experimentos y qué falta
    ├── GUIA_DE_ESTUDIO.md    # por dónde empezar a entender el proyecto
    ├── CAMBIOS_LSA64.md      # historia del módulo LSA64
    └── tesina/               # el documento de la tesina (capítulos, figuras, build)
```

## Cómo correrlo (desarrollo local)

### 0. Descargar el modelo de MediaPipe (una sola vez)

Este proyecto usa la API **MediaPipe Tasks** (`HandLandmarker`), no la API legacy
`mediapipe.solutions` (esa API ya no viene incluida en los paquetes de
`mediapipe` que se instalan hoy desde PyPI — ver la nota al inicio de
`common/features.py` para el detalle). La API nueva requiere descargar
explícitamente el archivo del modelo:

```bash
pip install mediapipe --break-system-packages   # o dentro de un venv, sin la flag
python common/download_model.py
```

Esto descarga `common/models/hand_landmarker.task` (~7-8 MB) desde los
servidores de Google. Hace falta correrlo una sola vez; tanto `ml/capture_dataset.py`
como el backend (`backend/app/preprocesador.py`) lo usan automáticamente después.

Si tu red bloquea `storage.googleapis.com`, el script te va a mostrar la URL
para descargarlo manualmente desde el navegador.

### 1. Entorno para ML (captura + entrenamiento)

```bash
python -m venv .venv-ml
source .venv-ml/bin/activate   # Windows: .venv-ml\Scripts\activate
pip install -r ml/requirements.txt

# Capturar dataset (repetir por cada palabra/letra y sujeto/sesión)
python ml/capture_dataset.py --sujeto leandro --sesion 1 --luz "natural"

# Entrenar (Random Forest + MLP, comparados) sobre las muestras estáticas
python ml/train.py
```

#### LSA64: pipeline en dos etapas

Extraer los landmarks con MediaPipe es la parte cara (~130.000 inferencias sobre
frames de 1080p para los 3200 videos); entrenar la BiLSTM sobre esos landmarks
son segundos. Por eso las dos etapas están separadas: la extracción se paga una
sola vez y queda cacheada en un `.npz`.

```bash
# Etapa 1 — una sola vez (~46 min con 8 procesos en un Ryzen 7 5700)
python ml/extract_features.py --dataset-dir ".lsa64_cache/extracted/all"

# Etapa 2 — todas las veces que quieras, en segundos
python ml/train_lsa64.py --epochs 60 --hidden-size 256
python ml/train_lsa64.py --lr 5e-4 --batch-size 32
```

Opciones útiles:

Los dos scripts no aceptan los mismos flags. Cuál va con cuál:

- `--workers N` (ambos) — procesos en paralelo para la extracción (por defecto, la mitad de los hilos).
- `--labels-map labels.json` (ambos) — nombres legibles de las señas (`{"001": "Opaco", ...}`). Por defecto usa `clase_01`..`clase_64`.
- `--limit N` (solo `extract_features.py`) — prueba rápida sobre N videos.
- `--refresh-cache` (solo `train_lsa64.py`) — fuerza volver a extraer antes de entrenar, necesario si cambiás `--frame-step` o `--max-frames`; igual el cache se invalida solo. **`extract_features.py` no tiene este flag**: siempre reextrae y pisa el `.npz` de salida, así que para regenerar el cache alcanza con correrlo sin argumentos extra (guardá una copia antes si querés conservar el anterior).
- `--keep-empty-frames` (solo `train_lsa64.py` y `evaluate_loso.py`) — conserva los frames sin mano, preservando la grilla temporal. La extracción siempre guarda la secuencia completa; este flag decide qué se usa al entrenar.
- `--con-posicion` (los tres) — features **v2**: agrega la posición de la muñeca al vector (138 → 144). Hay que pasarlo tanto al extraer como al entrenar, si no el chequeo de compatibilidad del caché rechaza la corrida.
- `--labels-map ml/lsa64_labels.json` — glosas en castellano de las 64 señas (`Opaco`, `Aprender`, `Caramelo`, …) en vez de `clase_01`..`clase_64`. Las publicadas en inglés están en `ml/lsa64_labels_en.json`.

#### Features v1 vs v2: la ubicación de la mano

`normalize_landmarks()` centra los landmarks en la muñeca, así que **v1 conserva
la forma de la mano pero descarta dónde está**. En una lengua de señas la
ubicación es un parámetro fonológico: dos señas con la misma configuración y el
mismo movimiento hechas a distinta altura son indistinguibles en v1.

v2 (`--con-posicion`) agrega la muñeca sin normalizar, 3 números por mano:

```bash
# Extraer a un cache aparte, para no pisar el de v1
python ml/extract_features.py --dataset-dir .lsa64_cache/extracted/all --con-posicion --output .lsa64_cache/features_v2.npz

# Entrenar y evaluar contra ese cache
python ml/train_lsa64.py --cache .lsa64_cache/features_v2.npz --con-posicion --output backend/models/_v2.pt
python ml/evaluate_loso.py --cache .lsa64_cache/features_v2.npz --con-posicion --output ml/reports/loso_v2.json
```

`feature_version` y `feature_vector_length` son campos **derivados** de
`--con-posicion`: no se pueden contradecir. Y como el caché los guarda en su
metadata y ambos invalidan, mezclar un caché v2 con un entrenamiento v1 falla con
un mensaje claro en vez de entrenar con basura.

**Limitación:** la posición queda referida al encuadre, no al cuerpo. En LSA64
alcanza porque la cámara es fija y hay marcas en el piso; para la webcam habría
que normalizar contra un punto del cuerpo (MediaPipe Pose). El backend sigue
generando vectores v1 y **rechaza un modelo v2 con un error explícito** — la
integración es un paso aparte, solo si el experimento gana.

También podés seguir pasando `--dataset-archive` o `--download-url`: si no hay
cache, `train_lsa64.py` extrae y lo genera solo.

**Split por sujeto.** `train_val_test_split` agrupa por persona (7 sujetos a
train, 1 a val, 2 a test), y el entrenamiento verifica explícitamente que
ningún sujeto aparezca en más de un split. Si detecta fuga, lo avisa por
consola y lo deja registrado en el `.json` de resultados: una accuracy medida
sobre personas ya vistas en entrenamiento no sirve como resultado de la tesina.

#### Validación leave-one-subject-out

Un solo split con 2 sujetos de test da un número inestable: tres corridas sobre
datos prácticamente idénticos dieron 86,05 %, 78,55 % y 81,25 %. Ese spread no es
ruido de medición, es la varianza real de estimar con dos personas. Por eso el
resultado que se reporta sale de LOSO:

```bash
# Entrena 10 modelos (uno por sujeto dejado afuera) y reporta media ± desvío.
# Reusa el mismo cache y el mismo loop de entrenamiento que train_lsa64.py,
# así los números son comparables. No re-extrae nada.
python ml/evaluate_loso.py
```

Deja el reporte completo en `ml/reports/loso_lsa64.json`: accuracy por fold, por
clase y por sujeto, más las predicciones de los 10 folds agrupadas — cada muestra
del dataset queda predicha exactamente una vez por un modelo que nunca vio a esa
persona, así que sirven para armar la matriz de confusión del dataset entero.

**LOSO no guarda modelos**: es un protocolo de medición, no produce un `.pt` para
servir. El modelo que se sirve sale de `ml/train_lsa64.py`.

Mediciones registradas con el protocolo completo de 10 folds:

| Configuración | Accuracy signer-independent | Reporte |
|---|---|---|
| Referencia (sin flags) | 79,8 % ± 8,9 % | `ml/reports/loso_lsa64.json` |
| **Regularizada** (`--dropout 0.4 --aug-frame-drop 0.30`) | **81,7 % ± 7,9 %** | `ml/reports/loso_do40_fd30.json` |
| La misma, reproducida en otra máquina con GPU | 81,0 % ± 6,1 % | `ml/reports/loso_ref_gpu.json` |
| Representación v2 (`--con-posicion`), regularizada | **83,4 % ± 7,2 %** | `ml/reports/loso_v2_gpu.json` |
| v2 + ruido 0,01 y escala temporal 0,2 | 81,7 % ± 8,6 % | `ml/reports/loso_v2_aug_gpu.json` |
| v1 + ruido 0,01 y escala temporal 0,2 | 79,5 % ± 8,0 % | `ml/reports/loso_v1_aug_gpu.json` |

La **regularizada** es la configuración con la que se entrenó el modelo que sirve el
backend (ver "Regularización" más abajo) y la que informa la tesina. El análisis de los
números está en `docs/PROXIMOS_PASOS.md`.

> **v2 todavía no está adoptada.** Da el mejor número de la tabla y gana en 8 de los 10
> sujetos, pero falta decidir si pasa a ser el resultado principal: implica cambiar el
> preprocesamiento del backend y reentrenar el modelo servido. La tesina la informa en la
> sección 14.6.4 como resultado medido, comparada contra v1 en la misma máquina, y explica
> por qué el resultado principal sigue siendo v1.

#### Línea base no neuronal (Random Forest)

El planteo del proyecto promete comparar Random Forest contra una red neuronal.
La comparación corre sobre el mismo caché y los mismos 10 folds que el LOSO de la
BiLSTM, así que los números son comparables de igual a igual:

```bash
# Resume cada secuencia en media/desvío/mín/máx por feature (138 -> 552) y
# entrena un bosque por fold. Tarda ~30 s.
python ml/baseline_rf.py

# Compara los dos reportes: diferencia por sujeto, Wilcoxon pareado y McNemar.
python ml/comparar_modelos.py
```

Resultado (18/10/2026): **78,2 % ± 7,5 %** contra 79,8 % ± 8,9 % de la BiLSTM.
Solo 1,6 puntos, aunque el resumen estadístico **descarta el orden temporal por
construcción**. La ventaja de la red es detectable por muestra (McNemar p = 0,04)
pero no por sujeto (Wilcoxon p = 0,20), y los dos modelos predicen lo mismo en el
75,5 % de los casos. El análisis completo está en `docs/PROXIMOS_PASOS.md` y en la
sección 14.7.1 de la tesina.

El bosque se entrena con los mismos 8 sujetos que la red: el sujeto de validación
queda afuera aunque el bosque no lo necesite, porque entrenarlo con 9 mediría el
tamaño del conjunto y no el modelo. Con `--incluir-val` se puede ver esa variante.

#### Regularización: la configuración que se sirve

El modelo sobreajusta (el loss de train baja a 0,12 mientras la validación se estanca).
Dos técnicas contra eso dieron mejora confirmada con el protocolo completo:

```bash
# Medir (≈55 min): entrena los 10 folds con la configuración regularizada.
python ml/evaluate_loso.py --dropout 0.4 --aug-frame-drop 0.30 \
    --output ml/reports/loso_do40_fd30.json

# Comparar contra la referencia, de forma pareada.
python ml/comparar_modelos.py --a ml/reports/loso_do40_fd30.json \
    --b ml/reports/loso_lsa64.json --nombre-a Regularizada --nombre-b Baseline \
    --output ml/reports/comparacion_regularizacion.json

# Entrenar el modelo que sirve el backend con esa configuración.
python ml/train_lsa64.py --labels-map ml/lsa64_labels.json \
    --dropout 0.4 --aug-frame-drop 0.30
```

Resultado (18/10/2026): **81,7 % ± 7,9 %** contra 79,8 % ± 8,9 %. Lo que importa no es
solo el +1,9: a diferencia del experimento de la grilla temporal, **no nivela para
abajo**. El piso sube de 63,1 % a 66,7 %, el techo de 89,5 % a 91,8 % y el desvío baja
de 8,9 a 7,9. Los dos sujetos más difíciles ganan 3,5 y 4,2 puntos, que era el objetivo:
`--aug-frame-drop` simula durante el entrenamiento a la persona cuyas manos se detectan
mal, que es el caso en que el modelo falla.

McNemar sobre las 2862 predicciones da p = 0,004; Wilcoxon sobre los 10 sujetos, p = 0,13
(6 mejoras, 3 empeoramientos, 1 empate). Con n=10 la prueba por sujeto no alcanza, así
que se reportan las dos.

Todos los flags de regularización están apagados por default, así que **una corrida sin
argumentos sigue midiendo el baseline**, que es lo que hace que la comparación valga.
La reproducción es exacta dentro de la misma máquina, pero no entre máquinas: la
configuración regularizada dio 81,7 % ± 7,9 % en CPU y 81,0 % ± 6,1 % al repetirla en
otra con GPU (`ml/reports/loso_ref_gpu.json`), y la persona con peor resultado pasa de
S03 a S08. Es no-determinismo de cuDNN: la comparación entre configuraciones sigue
valiendo, pero sólo si las dos corridas salen de la misma máquina.

Esto deja `backend/models/modelo_lse.joblib` listo para que lo cargue el backend.

Si vas a usar LSA64, el flujo recomendado es organizar los videos por clase o
pasar un CSV de anotaciones con columnas `video,label,subject` y, de ser
posible, `split`. Ese script genera un modelo secuencial `.pt` pensado para
señas/palabras, no para el abecedario. Para letras sigue usando `ml/train.py`
con tus propias capturas.

La implementación de LSA64 quedó separada en `ml/lsa64/` para mantener el
entrypoint chico y dejar cada responsabilidad en su módulo. Si usás
`--dataset-archive` o `--download-url`, el script descarga/extráe y entrena en
un solo paso.

El backend ahora detecta automáticamente `backend/models/modelo_lsa64_lstm.pt`
si existe; si no, sigue usando `modelo_lse.joblib`. Para servir el `.pt`
necesitás instalar `torch` en el entorno del backend.

**Qué se versiona y qué no.** El modelo servido (`backend/models/modelo_lsa64_lstm.pt`,
~1,5 MB) y su resumen `.json` **sí** están en git: quien clone el repo puede levantar el
backend sin reentrenar. Los `.joblib` y el caché `.lsa64_cache/` (~33 MB por archivo)
no se versionan; el caché se regenera con la etapa 1.

El `.pt` que está hoy en el repo salió de `--dropout 0.4 --aug-frame-drop 0.30` y da
83,95 % sobre el split único de referencia (el anterior, sin regularización, daba
81,25 %). Ese número arrastra la variabilidad del split único: el resultado defendible
es el LOSO.

### 2. Backend

```bash
python -m venv .venv-backend
source .venv-backend/bin/activate
pip install -r backend/requirements.txt

cd backend
uvicorn app.main:app --reload --port 8000
```

Con el backend corriendo, `http://localhost:8000` ya sirve también el
frontend (FastAPI monta `frontend/` como estático), así que no hace falta un
segundo servidor para probar de punta a punta.

**Modo de segmentación** — qué tramo de video se clasifica (ver la sección 11.5
de la tesina):

- `ventana` (por omisión): ventana deslizante de 8 cuadros, se clasifica en cada
  envío.
- `senas`: acumula mientras haya manos a la vista y clasifica la seña completa
  al bajarlas, que es la unidad con la que se entrenó el modelo.

Se elige con `LSA_MODO_SEGMENTACION=senas` al levantar el backend, o por
conexión con `?modo=senas` en el WebSocket — que es lo que hace el selector del
panel de opciones del cliente, así los dos modos se pueden comparar sin
reiniciar nada. `/model/info` informa cuál está activo.

**Alineación de frecuencia** (`LSA_REMUESTREO=1`, o `?remuestreo=1`, sólo con
`modo=senas`): el modelo se entrenó con 30 cuadros por segundo de video y el
cliente envía 8 ó 15, así que ve las señas aceleradas. Con la seña completa el
servidor mide cuánto duró —por la llegada de los cuadros, o sea la frecuencia
real y no la configurada— y la remuestrea al largo que tendría a 30 cuadros por
segundo, repitiendo el cuadro más cercano (nunca interpolando: el promedio de
dos cuadros ensuciaría el flag de presencia). Pedirlo con `modo=ventana` se
rechaza en vez de ignorarse, para que no arruine una medición sin avisar.

### 3. Medir el sistema en tiempo real

Las dos preguntas que el capítulo 14 hace sobre el uso en vivo —cuánta latencia
tiene y si el modo de seña completa anda mejor que la ventana deslizante— se
responden con un clip grabado una vez y reproducido muchas:

```bash
python ml/grabar_clip.py --revisar          # ¿la cámara sirve? no graba nada
python ml/grabar_clip.py --salida clips/verde.zip --sena Verde --segundos 6
```

El `--revisar` no es ceremonia. Una cámara tomada por otra aplicación —el navegador
con la interfaz abierta es el caso típico— **abre igual** y entrega cuadros negros a
un cuadro por segundo, sin error: la grabación sale "bien" y recién se descubre al
medir, cuando MediaPipe no encuentra manos en ninguno. Por eso el grabador también
mira los cuadros por segundo y el brillo antes de la cuenta regresiva, y se niega a
grabar si no sirven (`--igualmente` lo fuerza).

```bash
python ml/medir_tiempo_real.py --clip clips/verde.zip
```

El segundo comando reproduce el clip contra el WebSocket en las seis
combinaciones (tres modos × 8 y 15 fps), imprime las dos tablas que piden las
secciones 14.8.1 y 14.8.2 y deja el detalle cuadro por cuadro en
`ml/reports/tiempo_real.json`. Conviene darle un nombre por escenario y seña
(`--output ml/reports/tiempo_real_local_verde.json`), porque si no cada corrida
pisa a la anterior y las tres filas de la tabla de 14.8.1 son tres corridas.

**Por qué un clip y no la cámara en vivo.** Medir frente a la cámara no es
reproducible —cada corrida es otra seña, a otra velocidad— así que la diferencia
entre dos modos no se puede atribuir al modo. Con un clip, los tres modos ven
exactamente los mismos bytes. Y queda un archivo que se puede citar y volver a
correr, que es lo que el panel de rendimiento del cliente no deja.

El clip guarda los cuadros **ya codificados como los manda el cliente**:
espejados (el contrato `ESPEJADO_CANONICO` de `common/features.py`), escalados a
480 px de ancho y en JPEG. El reproductor copia del cliente las otras tres cosas
que cambian lo que el backend ve: la frecuencia de envío, el salteo de cuadros
(un clip de 30 fps enviado a 8 manda uno de cada ~3,75, que es lo que hace la
cámara) y la contrapresión de dos cuadros en vuelo.

Contra el backend desplegado es el mismo comando con la dirección del túnel; el
esquema `https://` se traduce solo a `wss://`:

```bash
python ml/medir_tiempo_real.py --clip clips/verde.zip --backend https://xxxx.ngrok-free.app --escenario "desplegado"
```

Los clips van en `clips/` y **no se versionan**: son imágenes de una persona,
el mismo criterio que el dataset capturado.

### 4. Frontend (si se quiere servir aparte, ej. durante desarrollo del UI)

```bash
cd frontend
python -m http.server 5500
```

y ajustar `WS_URL` en `index.html` si el backend no corre en `localhost:8000`.

### 5. Docker (opcional, y lo que se usa para deployar)

Un solo contenedor sirve la API, el WebSocket y el frontend:

```bash
docker build -t traductor-lsa .
```

```bash
docker run --rm -p 8000:8000 traductor-lsa
```

El modelo de MediaPipe se descarga durante el build, así que la imagen queda
autocontenida. El modelo entrenado (`backend/models/modelo_lse.joblib`) se copia
si existe: se versiona junto al backend, nunca se entrena en producción.

En Render/Railway el puerto llega por la variable `$PORT` y el contenedor ya la
respeta. Los orígenes CORS se configuran con `LSA_CORS_ORIGINS` (separados por
coma); sin la variable se acepta cualquiera, que sirve en local. En el deploy hay
que definirla con el dominio real:

```bash
docker run --rm -p 8000:8000 -e LSA_CORS_ORIGINS=https://traductor-lsa.onrender.com traductor-lsa
```

Esa variable gobierna **dos** controles, no uno. `CORSMiddleware` solo interviene en
pedidos HTTP, y el navegador tampoco aplica la política de mismo origen al abrir un
WebSocket: si la restricción estuviera solo en el middleware, quedarían protegidos
`/health` y `/model/info` mientras `/ws/translate` —que es todo el cómputo— seguiría
abierto a cualquier página. Por eso el endpoint del WebSocket valida el header `Origin`
por su cuenta (`origen_ws_permitido()` en `backend/app/main.py`) y cierra con código 1008
antes del `accept` si no coincide.

Un `Origin` ausente se acepta a propósito: ninguna página web puede omitirlo, así que
permitirlo no debilita la protección contra otros sitios, y es lo que mandan los clientes
que no son navegadores. Contra un script, ni CORS ni esto sirven —quien controla el
cliente controla el header—; para eso haría falta autenticación.

La imagen instala PyTorch desde el índice de ruedas CPU. Medido sobre esta misma
imagen: con la distribución que PyPI entrega por defecto pesa 10,2 GB y la capa de
dependencias de Python concentra 6,64 GB, de los que la mayor parte son trece
paquetes `nvidia-*` y `triton` que el contenedor nunca ejecuta; con la rueda sólo
para CPU queda en 2,76 GB y esa capa en 1,75 GB. Los tamaños son los que informa
`docker images`, o sea descomprimidos: es lo que ocupa en disco y lo que hay que
desempaquetar en el arranque en frío. Comprimidos, que es lo que viaja en el
push/pull del deploy, son 3,41 GB y 638 MB.

## Despliegue público (Vercel + ngrok)

Es la arquitectura del despliegue, elegida para cumplir el requisito de costo sin pagar
hosting del backend: Vercel sirve el frontend estático (gratis) y un túnel de ngrok expone
el contenedor, que corre en una máquina propia.

```
navegador  ->  https://<proyecto>.vercel.app          (frontend estático)
     WSS   ->  https://<algo>.ngrok-free.dev  ->  localhost:8001  (contenedor)
```

Esta es la topología del despliegue, no un apaño para la demo: el requisito de costo se
cumple separando las dos mitades, interfaz estática en Vercel e inferencia por el túnel.
El Dockerfile igual sirve API, WebSocket y frontend en un solo servicio, y ese modo es el
del desarrollo local, donde el navegador nunca hace pedidos cross-origin.

Lo que sí hay que tener en cuenta al medir: cada frame hace el desvío por los servidores
de ngrok, unos 96 ms de ida y vuelta, así que las cifras del panel son las del sistema
publicado y no las del cómputo. Para separar las dos cosas está
`ml/medir_latencia_despliegue.py`, que usa el `ms_servidor` que devuelve el backend.

### 1. Frontend en Vercel

El orden importa: el backend necesita el dominio de Vercel para `LSA_CORS_ORIGINS`,
y ese dominio no se conoce hasta el primer deploy.

```bash
npm i -g vercel
```

```bash
vercel login
```

```bash
vercel deploy --cwd frontend --prod --yes
```

El deploy imprime la URL de producción. Hay que desplegar `frontend/` y no la raíz del
repo: son cuatro archivos estáticos sin build, y apuntando a la raíz Vercel intenta
detectar un framework que no existe. El CLI deja un `frontend/.vercel/` y un
`frontend/.env.local` con un token (ambos quedan ignorados por git y fuera del deploy).

### 2. Backend en un contenedor

```bash
docker run --rm -p 8001:8000 -e LSA_CORS_ORIGINS=https://<proyecto>.vercel.app --name lsa-demo traductor-lsa
```

`LSA_CORS_ORIGINS` no es opcional acá: sin el dominio exacto de Vercel, el WebSocket
cierra con 1008 antes del `accept` (ver la sección de Docker). Se usa el puerto 8001 del
host para no chocar con un `uvicorn` de desarrollo en el 8000.

### 3. Túnel

```bash
ngrok http 8001
```

La pantalla de ngrok muestra una línea `Forwarding` con la URL pública. También queda en
`http://127.0.0.1:4040/api/tunnels` si hace falta leerla desde un script.

### 4. Abrir el frontend apuntado al túnel

```
https://<proyecto>.vercel.app/?backend=https://<algo>.ngrok-free.dev
```

La cuenta tiene reservado un dominio estático de ngrok, así que la URL del túnel **no**
cambia al reiniciarlo y vive cableada en `frontend/config.js`. El frontend acepta igual
`?backend=` y lo guarda en `localStorage` (`resolverBackend()` en `frontend/app.js`),
que es lo que permite apuntar la interfaz publicada a otro backend —otro túnel, o uno
local— sin volver a desplegarla.
El frontend manda además el header `ngrok-skip-browser-warning`, porque sin él la
pantalla de advertencia de ngrok devuelve HTML donde el `fetch` espera JSON. Ese header
no se puede mandar al abrir un WebSocket —la API del navegador no lo permite—, pero en
la práctica ngrok no interpone la advertencia en el handshake.

### Si Docker Desktop no arranca

Un cierre sucio deja sockets huérfanos que el propio Docker no puede borrar (error 1920,
`El sistema no tiene acceso al archivo`), y el arranque falla al inicializar el *Inference
manager* o el *Secrets Engine*. Se destraba cerrando Docker Desktop, renombrando
`%LOCALAPPDATA%\Docker\run` (renombrar el directorio no requiere abrir los archivos de
adentro, que es lo que falla) y volviendo a abrirlo. Docker recrea la carpeta limpia.

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ ml/tests/ -v
```

**222 tests, ninguno salteado.** Cubren el módulo de features (invarianza a
traslación/escala, slots estables por mano), la carga y validación de modelos, el
suavizado temporal con aislamiento entre conexiones, el pipeline de LSA64 (splits, caché,
augmentation, línea base), los orígenes permitidos y el arnés de medición en tiempo real
(que le manda al backend lo mismo que el cliente: espejado, salteo de cuadros y
contrapresión). Buena parte son **regresiones** de
bugs reales encontrados en el proyecto — cada test de ese tipo está marcado con
`REGRESIÓN` en su docstring y explica qué fallaba antes.

Casi ninguno requiere cámara, MediaPipe ni un modelo entrenado: usan dobles de prueba y
datos sintéticos. Los nueve de `tests/test_backend_e2e.py` son la excepción —hacen el
round-trip real por WebSocket— y se saltean solos si falta `hand_landmarker.task` o si no
está instalado `httpx2` ni `httpx`. **Si ves tests salteados, miralos**: durante un tiempo
esos nueve no corrieron en ninguna máquina porque el guard pedía un paquete que no estaba,
y nadie se enteró de que el backend no se probaba de punta a punta.

## Estado actual / qué falta

- [x] Captura con soporte de dos manos y normalización de landmarks (wrist-relative, invariante a escala — verificado por tests).
- [x] Backend FastAPI con WebSocket, siguiendo el diagrama de clases y de secuencia; arranca de forma robusta aunque falten el modelo de MediaPipe o el modelo entrenado (ver `/health`).
- [x] Entrenamiento comparado Random Forest vs. MLP para señas estáticas (abecedario), con split agrupado por sesión (`GroupShuffleSplit`/`GroupKFold`) para evitar fuga de datos.
- [x] Estado de suavizado por conexión, procesamiento fuera del event loop, y validación estricta del modelo al cargarlo.
- [x] Frontend con overlay del esqueleto de la mano, métricas en vivo, temas claro/oscuro, diseño responsive y reconexión automática del WebSocket.
- [x] Accesibilidad: estructura semántica, `aria-live` en el texto traducido, barras con `role="progressbar"`, foco visible, `prefers-reduced-motion`, áreas táctiles de 24 px y contraste WCAG AA (mínimo medido 4.93:1 en ambos temas).
- [x] Medición de latencia end-to-end en el cliente, separando cómputo del servidor de red + codificación.
- [x] Suite de tests automáticos (`tests/` para el backend, `ml/tests/` para el pipeline LSA64).
- [x] `Dockerfile` para deploy en un solo servicio.
- [x] Pipeline LSA64 separado en extracción cacheada + entrenamiento, con extracción paralela.
- [x] Etiquetado correcto de LSA64 (`CCC_SSS_RRR`) y split agrupado por sujeto, con chequeo de fuga.
- [x] Entrenamiento completo sobre LSA64, validado con leave-one-subject-out (10 folds, accuracy por sujeto y por clase). Ver `docs/PROXIMOS_PASOS.md`.
- [x] **Modelo dinámico (BiLSTM) servido en producción**: `ModeloLSE` delega en un adaptador según la extensión (`.joblib`/`.pt`) y `SesionTraduccion` acumula la ventana temporal por conexión.
- [x] **Línea base no neuronal sobre LSA64** (`ml/baseline_rf.py`): Random Forest con el mismo protocolo LOSO, 78,2 % ± 7,5 % contra 79,8 % ± 8,9 % de la BiLSTM, con comparación pareada (`ml/comparar_modelos.py`).
- [x] **Regularización validada con LOSO completo**: `--dropout 0.4 --aug-frame-drop 0.30` da 81,7 % ± 7,9 %, subiendo el piso y bajando la dispersión. Es la configuración del modelo que se sirve.
- [x] **Documento de la tesina** (`docs/tesina/`): 119 páginas en Markdown por capítulo, con figuras generadas desde los reportes y build a Word/PDF. Ver `docs/tesina/PLAN.md` para las tareas y decisiones abiertas.
- [ ] **Promover el resultado principal a 81,7 %** en la tesina y el anteproyecto, si la configuración regularizada queda como definitiva (sección 14.6.3).
- [ ] **Dataset propio real.** Sigue pendiente para las señas estáticas: hace falta capturar cada seña en **al menos 2 sesiones distintas** (idealmente con más de un sujeto). Con una sola sesión por seña, el split agrupado deja clases enteras fuera del entrenamiento y las métricas no significan nada — `ml/train.py` ahora lo detecta y aborta con un mensaje explicando el problema.
- [ ] **Cerrar la brecha con el tiempo real**: el modelo se entrenó con señas completas a 30 fps y en la app recibe ventanas deslizantes. Medida y reducida el 28/11/2026 —de 12,0 % a 68,4 % punta a punta, pasando a ventana de 15 cuadros a 15 fps con buffer 3 (`ml/reports/tiempo_real_video04_*.json`)—, pero sigue abierta: falta medirla con personas que no estén en LSA64.
- [ ] **Recuperar secuencias descartadas**: MediaPipe no detecta manos en el 24–42 % de los frames según la persona, y esa retención es lo que más explica la variación entre sujetos (r = 0,68). Probar `min_hand_detection_confidence` más bajo y `RunningMode.VIDEO`.
- [ ] Deploy efectivo en Render/Railway/GCP (la imagen está lista y CORS ya es configurable; falta publicarla).
- [ ] Validación de usabilidad con usuarios reales de LSA.

**Nota sobre MediaPipe:** el prototipo de escritorio original usaba
`mediapipe.solutions.hands` (API legacy). Esa API ya no está disponible en los
paquetes de `mediapipe` actuales de PyPI, así que este proyecto usa la API
soportada (`mediapipe.tasks.vision.HandLandmarker`), que requiere el paso 0
de descarga del modelo descripto arriba. Ver el comentario al inicio de
`common/features.py` para el detalle completo.

Ver `docs/ARQUITECTURA.md` para el detalle de cada decisión de diseño y los
experimentos sugeridos para la sección de resultados de la tesina.

El documento de la tesina (borrador completo, Word/PDF) se genera desde
`docs/tesina/` — ver `docs/tesina/README.md` y el plan de trabajo en
`docs/tesina/PLAN.md`.

## Licencia

El código de este repositorio se publica bajo la licencia **MIT** (ver
[`LICENSE`](LICENSE)).

**Ojo con lo que la MIT NO cubre**, porque no es nuestro:

- **LSA64**, el conjunto de datos con el que se entrenó el modelo, se distribuye
  bajo **Creative Commons BY-NC-SA 4.0** (atribución, no comercial, compartir
  igual) por el Instituto de Investigación en Informática LIDI de la UNLP. Los
  videos no están en este repositorio: se bajan aparte.
- **El modelo entrenado** (`backend/models/*.pt`) sí está versionado acá, pero es
  una obra derivada de esos videos, así que hereda los términos de esa licencia:
  **no se puede usar comercialmente**. La MIT alcanza al código que lo entrena y
  lo sirve, no a los pesos.
- **MediaPipe** (Apache 2.0) y el resto de las dependencias conservan cada una la
  suya.

Dicho de otra forma: el código se puede reusar para lo que sea; el modelo, sólo
para usos no comerciales y citando a LSA64.
