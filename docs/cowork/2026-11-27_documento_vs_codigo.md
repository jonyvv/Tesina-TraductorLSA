# Sesión 27/11/2026 — Auditoría del documento contra el código

Qué se hizo: leer `Tesina-TraductorLSA.docx` (la copia de Drive, modificada el 27/11 23:25) y verificar, una por una, las afirmaciones comprobables contra el repositorio: rutas de archivos, nombres de clases y constantes, hiperparámetros, cifras de los reportes y parámetros del cliente y del backend.

Método: las cifras se compararon contra `ml/reports/*.json`, `backend/models/modelo_lsa64_lstm.json`, el checkpoint `.pt` (cargado con PyTorch) y el código. Los conteos de pruebas salen de `pytest --collect-only`. Todo lo que figura abajo como «coincide» se verificó; lo que no se pudo verificar está listado aparte.

**Veredicto corto: el documento es sólido en los números y está atrasado en el estado del trabajo.** Ninguna cifra de resultados resultó inventada ni mal copiada: las tablas 14, 16, 17 y 18 y los análisis por clase coinciden dígito por dígito con los reportes. Lo que está distinto es otra cosa: hay mediciones y corridas en el repositorio que el documento todavía declara como pendientes o como no concluyentes, un conteo de pruebas que quedó viejo, y un reporte citado que fue sobrescrito.

---

## 1. Diferencias que hay que corregir

### 1.1 Tabla 13: son 132 pruebas, no 116

Cada fila de la tabla coincide exactamente con el conteo real, pero faltan dos archivos que existen en el repositorio:

| Archivo | Pruebas | En la Tabla 13 |
|---|---|---|
| `tests/test_cors.py` | 9 | falta |
| `ml/tests/test_baseline_rf.py` | 7 | falta |

116 + 9 + 7 = 132, que es lo que colecta `pytest tests ml/tests`. Hay que agregar las dos filas y cambiar el total y el párrafo de §13.1. Lo que verifica cada una: `test_cors.py`, la restricción de orígenes en HTTP y la validación del encabezado `Origin` en el WebSocket (lo que §13.2 ya describe en prosa); `test_baseline_rf.py`, la línea base de bosque aleatorio de §14.7.1.

### 1.2 §10.3 contradice a §14.3 sobre el modelo servido

§10.3 cierra con «En el reparto único, la mejor época fue la 11 y el entrenamiento se detuvo en la 19». El modelo que hoy está en `backend/models/`:

| | §10.3 | `modelo_lsa64_lstm.json` | §14.3 |
|---|---|---|---|
| Mejor época | 11 | **19** | 19 |
| Detención | 19 | **27** | 27 |
| Exactitud de prueba | — | **83,95 %** | 83,95 % |
| Dropout / descarte de cuadros | 0,2 / — | **0,4 / 0,30** | definitiva |

El 11/19 es del modelo anterior a la regularización (el de 81,25 %). §14.3 ya informa bien 19/27 y 83,95 %, así que el documento se contradice internamente. Hay que actualizar la última oración de §10.3.

> **Nota posterior (28/11/2026).** El modelo servido se reentrenó sobre la extracción con seguimiento de video, así que la columna del medio cambió: **16 / 24 / 86,90 %**, con el reparto en 2185/291/626. Los mismos hiperparámetros y la misma semilla. Detalle y comparación emparejada en `2026-11-27_umbrales_deteccion.md`, sección 5. La contradicción de §10.3 sigue en pie; lo que cambió es contra qué cifras hay que corregirla.

(En §10.7.1, en cambio, el 0,8125 / época 11 / detención 19 **está bien**: ahí describe el experimento de las glosas, que es anterior. Conviene aclarar en esa oración que es la configuración de referencia, para que no se lea como el modelo actual.)

### 1.3 La Tabla 11 no es la configuración del modelo que se informa

La Tabla 11 («configuración de referencia») coincide con los valores por defecto del código, así que no está mal. Pero el resultado principal del trabajo (81,7 %) y el modelo servido (83,95 %) usan dropout 0,4 y descarte de cuadros 0,30, y eso sólo aparece en §14.6.3. Falta una columna o una tabla con la **configuración definitiva**, que es la que el lector va a querer copiar.

### 1.4 §14.7.1 cita un reporte que fue sobrescrito

El documento dice: «los reportes quedan en `ml/reports/baseline_rf_loso.json` y `ml/reports/comparacion_bilstm_rf.json`».

- `baseline_rf_loso.json` sigue bien: 78,2 % ± 7,5, 500 árboles, 552 características. Coincide con la Tabla 18.
- `comparacion_bilstm_rf.json` **ya no contiene esa comparación**. El commit `35d169e` (#entrenamiento-por-gpu) lo sobrescribió, y hoy tiene BiLSTM-v2 contra BiLSTM-v1 (83,4 % contra 81,0 %, McNemar p = 0,00018).

Las cifras pareadas que informa §14.7.1 —p = 0,04, 488 discordantes, 267 contra 221, 75,5 % de predicciones idénticas— **no son rastreables a ningún reporte actual**, lo que choca con la convención del propio proyecto. Hay que volver a correr `python ml/comparar_modelos.py` para la BiLSTM de referencia contra el bosque y guardarlo con un nombre que no se pise (por ejemplo `comparacion_bilstm_rf_v1.json`), o bien recalcularlo desde las predicciones de `loso_lsa64.json` y `baseline_rf_loso.json`.

### 1.5 La v2 **sí** mejora con el protocolo completo

> Nota posterior (misma sesión): el hallazgo de abajo quedó en segundo lugar. La extracción con detección mejorada (§9.10) da **88,0 % ± 4,8** con la v1, bastante por encima del 83,4 % de la v2 sobre el caché viejo. Las dos mejoras son independientes y todavía no se probaron juntas. Ver `2026-11-27_umbrales_deteccion.md`.

Esto es lo más importante del informe en cuanto al texto del Capítulo 14. §14.6.2 concluye que la v2 no mejora (64,26 % contra 64,70 %, cribado de dos sujetos), §14.6.3 dice que «distinguir ambas requiere evaluar v2 con el LOSO completo» y §14.9 repite que «la primera prueba de agregarlo no dio resultado, pero la prueba fue parcial». Esa evaluación completa ya está hecha:

| Reporte | Representación | Aumentación | Media LOSO (10 particiones) |
|---|---|---|---|
| `loso_do40_fd30.json` (el oficial, CPU) | v1 | — | 81,68 % ± 7,92 |
| `loso_ref_gpu.json` | v1 | — | 81,01 % ± 6,13 |
| **`loso_v2_gpu.json`** | **v2** | — | **83,36 % ± 7,16** |
| `loso_v1_aug_gpu.json` | v1 | ruido 0,01 + escala 0,2 | 79,53 % ± 7,99 |
| `loso_v2_aug_gpu.json` | v2 | ruido 0,01 + escala 0,2 | 81,69 % ± 8,62 |

Los cuatro son `parcial: false`, 10 particiones, 2862 predicciones. Y `comparacion_v2_rf2.json` compara la v2 contra un bosque sobre v2: 83,4 % contra 80,6 %, Wilcoxon p = 0,008, McNemar p = 0,00014 — mucho más fuerte que la comparación de v1.

Es decir: agregar la ubicación de la muñeca sube 1,7 puntos sobre el número oficial, y 2,4 puntos contra la misma configuración corrida en el mismo equipo (`loso_ref_gpu`). **Hay que reescribir §14.6.2, el cierre de §14.6.3 y el tercer punto de §14.9**, y decidir si la v2 pasa a ser la configuración definitiva (lo que arrastra el resumen, el Capítulo 5, §9.6 y el backend, que hoy rechaza un modelo v2 a propósito).

### 1.6 La aumentación está medida y el documento no la informa

§10.5 documenta `--aug-noise` y `--aug-time-scale` y promete que «los resultados de estas técnicas se presentan en la sección 14.6». §14.6 sólo informa dropout, descarte de cuadros y v2. Los dos reportes `*_aug_gpu` de la tabla de arriba muestran que ruido + escala temporal **empeoran** en las dos representaciones (−1,5 y −1,7 puntos). Es un resultado negativo del mismo tipo que el de la grilla temporal de §14.6.1, que el capítulo trata bien: conviene informarlo en lugar de dejar la promesa sin cumplir.

### 1.7 El documento no menciona que se entrenó en GPU

§7 (decisiones de infraestructura) dice «Entrenamiento local en lugar de Google Colab. La red tiene menos de 300 000 parámetros y cada modelo se entrena en pocos minutos en una CPU». El código elige GPU cuando hay una (`ml/lsa64/fitting.py:160`, `ml/lsa64/training.py:349`), hay cuatro LOSO completos corridos así (18–22 minutos contra los 53 de CPU que informa §14.2) y dos reportes de comparación de equipos (`_bench_cpu.json`, `_bench_gpu.json`). No es un error —la afirmación sigue siendo cierta— pero el documento describe un pipeline sólo-CPU que ya no es el que produjo varios de los números del repositorio.

### 1.8 Anexo C.5 no reproduce los resultados que informa el documento

Los comandos tal como están producen la configuración **de referencia**, no la definitiva:

- `python ml/train_lsa64.py --labels-map ml/lsa64_labels.json` entrena con dropout 0,2 y sin descarte de cuadros → el modelo de 81,25 %, no el servido. Desde el 28/11/2026 además le faltan `--cache .lsa64_cache/features_video_conf04.npz --detection-confidence 0.4 --running-mode VIDEO`: sin eso no reproduce el modelo que hoy sirve el backend (86,90 %), porque toma el caché viejo. Y si se pasa `--cache features_video_conf04.npz` **sin** los dos flags del detector, el caché se considera incompatible y se re-extrae 53 minutos encima: los flags son claves invalidantes.
- `python ml/evaluate_loso.py` da 79,8 % y escribe `ml/reports/loso_lsa64.json`, que es justamente el reporte de referencia. El resultado principal (81,7 %) está en `loso_do40_fd30.json`.

Faltan `--dropout 0.4 --aug-frame-drop 0.30` en los dos comandos, y el nombre del reporte que cita el anexo. Tal como está, alguien que siga la guía obtiene otros números que los publicados.

### 1.9 Estado real de los nueve PENDIENTE

| Sección | PENDIENTE | Estado real en el repositorio |
|---|---|---|
| §9.10 | umbrales y modo VIDEO | **medido, y con LOSO**: 338 → 98 descartes, 241 secuencias recuperadas, y la exactitud independiente del sujeto sube de 81,7 % ± 7,9 a **88,0 % ± 4,8** (`loso_video_conf04.json`). Texto en `2026-11-27_umbrales_deteccion.md` |
| §14.8.2 | brecha con el tiempo real | **medido**: `tiempo_real_{ventanas,span,tolerancia}.json` → 83,95 % con la seña completa contra 12,0 % en la app, 55,6 % la mejor configuración. Texto en `2026-11-25_brecha_tiempo_real.md`. **Rehecho el 28/11/2026** con el modelo nuevo (`tiempo_real_{video04,imagen06}_*.json`): 86,9 % / 28,8 % / 68,7 %, con fragmento redactado en `2026-11-27_umbrales_deteccion.md` sección 6 |
| §14.8.1 | latencia en tres escenarios | **parcial**: el cómputo del servidor está medido (24,0 ms por cuadro, 94 % detección, techo de 41,7 cuadros/s). Falta la latencia de punta a punta desde el navegador |
| §14.2 | repetir los análisis sobre la corrida regularizada | **se puede hacer ya**: `loso_do40_fd30.json` tiene el por-clase y las predicciones. Cambia bastante: mediana 84,0 % (contra 81,4 %), Burlarse 37,0 % (contra 14,8 %), 5 clases bajo 60 % (contra 8) |
| Anexo A | figura con señas de ejemplo | **insumo listo**: `docs/cowork/fichas_senas/` (4 hojas, 20 señas) |
| §13.1.3 | pruebas automáticas en cada envío | **sin hacer**: no hay `.github/` en el repositorio |
| §13.4 | despliegue | sin hacer |
| §14.4.2 y §14.7.2 | mirar los videos de los pares confundidos | sin hacer |

---

## 2. Lo que se verificó y coincide

Esto es lo que **no** hay que tocar. Se comprobó contra el código o los reportes, no por lectura:

**Anexo B, completo.** Los 290 880 parámetros se verificaron cargando el checkpoint (`sum(numel)` = 290 880), con el desglose 137 216 por dirección y 16 448 en la capa lineal. El código citado textualmente en B.2 es idéntico a `common/models/lsa64.py`. Los 13 campos de la Tabla 21 son exactamente las claves del `.pt`, con sus valores (v1, 138, 128, 2, 120, 8, 2014/256/592).

**Tabla 14 (las 10 particiones del LOSO).** Las 10 filas coinciden con `loso_do40_fd30.json`: secuencias de entrenamiento y de prueba, mejor época y exactitud de cada partición, media, desvío, mínimo, máximo, sujeto peor (S03) y mejor (S07), y el 81,8 % agrupado.

**§14.4 (análisis por clase).** Mediana 81,4 %, 34 clases ≥ 80 %, 18 ≥ 90 %, 8 < 60 %, las cuatro perfectas (Rojo, Cajón, Agua, Dónde) y las ocho peores con sus porcentajes exactos (Burlarse 14,8 %, Hombre 47,8 %, Aparecer 48,7 %, Comida 48,8 %, Aceptar 52,1 %, Aprender 54,0 %, Fideos 54,0 %, Paciencia 59,1 %).

**§14.6.1 Tabla 16** (79,8 / 76,5 y desvíos 8,9 / 6,4), **§14.6.2** (64,70 / 66,56 / 66,38 / 64,26) y **§14.6.3** (Wilcoxon p = 0,13, McNemar p = 0,004, 346 discordantes, 200 contra 146, 6 mejoras contra 3): exactos.

**§9.10.** Retención 58,5 %–75,7 % por persona, 338 videos descartados, 2862 secuencias, Paciencia 22 y Hombre 23: recalculados desde el caché.

**§10.2.** Reparto 2014/256/592, con los sujetos 03 y 08 en entrenamiento (que es lo que §10.6.1 usa como argumento).

**Capítulo 11 completo.** `LSA_MODEL_PATH` y el orden de prioridad, `/health`, `/model/info`, `/ws/translate`, los estáticos montados en la raíz, `run_in_threadpool`, el `threading.Lock` del preprocesador, el búfer de 10 con mínimo de 5 votos, los dos umbrales en 0,6, la ventana tomada de `min_seq_len` del checkpoint (8), y los dos adaptadores con sus nombres (`SklearnJoblibAdapter`, `TorchCheckpointAdapter`).

**Capítulo 12.** 960 × 720 ideal, 8 cuadros por segundo por defecto, canvas de 480 px, JPEG 0,7, tope de 2 cuadros en vuelo (`MAX_FRAMES_EN_VUELO`), 30 muestras para promediar las métricas y el backoff de 500 ms a 8000 ms.

**§13.3 y Anexo C.** `python:3.12-slim`, PyTorch de CPU desde su propio índice, `EXPOSE 8000`, `PORT`, la URL del repositorio, `common/download_model.py` → `common/models/hand_landmarker.task`, y los scripts `build.js` / `postproceso.ps1`.

**Todas las rutas citadas en el documento existen** (38 archivos verificados, entre ellos los seis módulos del backend de la Tabla 9, las diez pruebas de la Tabla 13 y los reportes).

## 3. Lo que no se pudo verificar

- Tamaño y tiempo de construcción de la imagen (2,74 GB, 3 min 42 s): requiere construir.
- Contrastes de color de la Tabla 12 (mínimo 4,93:1) y los criterios WCAG.
- Anexo A (vocabulario de las 64 señas) contra los videos.
- Todo lo de §13.4 (despliegue), que el propio documento declara pendiente.
