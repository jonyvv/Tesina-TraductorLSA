# Sesiones 27-28/11/2026 — Umbral de detección y modo de seguimiento de MediaPipe

Qué se hizo: cerrar el `PENDIENTE` de §9.10 del Capítulo 9 («probar umbrales de detección más bajos y el modo VIDEO de MediaPipe, que usa seguimiento entre cuadros, y medir cuántas secuencias se recuperan»).

No hubo que medir de cero: el barrido de configuraciones estaba en `ml/reports/deteccion_barrido.json` y la re-extracción completa con la mejor configuración estaba en `.lsa64_cache/features_video_conf04.npz`. Lo que faltaba era contar las secuencias recuperadas y desglosarlas por sujeto y por clase.

Procedencia de las cifras:

- Barrido acotado: `ml/reports/deteccion_barrido.json`, generado por `ml/medir_deteccion.py`.
- Re-extracción completa: metadatos de `.lsa64_cache/features_lsa64.npz` (oficial, modo IMAGE, umbral 0,6) y `.lsa64_cache/features_video_conf04.npz` (modo VIDEO, umbral 0,4).
- Retención por sujeto y por clase, y el conteo de secuencias recuperadas: recalculadas leyendo los dos cachés y contando los cuadros con la bandera de presencia activa (índices 0 y 69 del vector v1), con el mismo criterio de descarte del entrenamiento (`min_seq_len = 8`).

---

## 1. Barrido acotado (64 videos, una repetición de cada seña, sujeto 01)

4098 cuadros por configuración, `frame_step = 2`. «Racha» es la cantidad máxima de cuadros **consecutivos** con detección, que es lo que decide si una ventana de N cuadros llega a llenarse.

| Modo | Umbral | Cuadros con manos | Videos con racha ≥ 8 | Videos con racha ≥ 22 |
|---|---|---|---|---|
| IMAGE | 0,6 (oficial) | 66,1 % | 84,4 % | 71,9 % |
| IMAGE | 0,4 | 73,3 % | 89,1 % | 78,1 % |
| IMAGE | 0,2 | 75,5 % | 90,6 % | 82,8 % |
| VIDEO | 0,6 | 80,0 % | 93,8 % | 85,9 % |
| VIDEO | 0,4 | 83,8 % | 95,3 % | 89,1 % |

Las dos variables empujan en el mismo sentido y el modo pesa más que el umbral: bajar el umbral de 0,6 a 0,4 en IMAGE suma 7,2 puntos de cuadros con detección; dejar el umbral en 0,6 y pasar a VIDEO suma 13,9.

## 2. Re-extracción completa (3200 videos, VIDEO + 0,4)

| | Oficial (IMAGE 0,6) | VIDEO 0,4 |
|---|---|---|
| Retención global de cuadros | 69,9 % | 89,5 % |
| Retención por sujeto (rango) | 58,5 % – 75,7 % | 85,9 % – 92,3 % |
| Videos descartados | 338 (10,6 %) | 98 (3,1 %) |
| Secuencias utilizables | 2862 | 3102 |
| Costo de extracción (8 procesos) | 47 min | 53 min |

**241 secuencias recuperadas y 1 perdida** (2862 + 241 − 1 = 3102). El sujeto con peor detección pasa de 58,5 % a 85,9 % de retención, así que la re-extracción también achica la dispersión entre personas, que es el factor más asociado con la exactitud según §14.5.

## 3. Dónde se recupera más

La recuperación se concentra en las clases que más habían perdido:

| Seña | Oficial | VIDEO 0,4 |
|---|---|---|
| Burlarse | 27 | 46 |
| Hombre | 23 | 42 |
| Bailar | 34 | 47 |
| Paciencia | 22 | 35 |
| Mujer | 36 | 49 |
| Darse cuenta | 29 | 41 |
| Nacer | 27 | 39 |

Las que peor quedan con la configuración nueva son Paciencia (35/50) y Cajón (36/50). Ninguna clase queda por debajo de lo que tenía.

## 4. La retención no era exactitud, pero esta vez lo fue

La objeción obvia era que un umbral más bajo admite detecciones más débiles y que el modo VIDEO puede seguir informando una mano cuya geometría ya se degradó, de modo que más cuadros no implica mejores cuadros. Se corrió el LOSO completo para responderlo (`ml/reports/loso_video_conf04.json`, 10 particiones, `parcial: false`, 3102 predicciones, 16,7 min en la GPU):

| | Oficial (IMAGE 0,6) | VIDEO 0,4 |
|---|---|---|
| Exactitud LOSO | 81,68 % ± 7,92 | **88,04 % ± 4,80** |
| Mínimo (sujeto) | 66,7 % (S03) | 79,6 % (S03) |
| Máximo (sujeto) | 91,8 % (S07) | 93,8 % (S05) |
| Clases bajo 60 % | 5 | **0** |
| Mediana por clase | 84,0 % | 89,9 % |

Mejoran 9 de los 10 sujetos, y las ganancias más grandes caen justo en los dos que el Capítulo 14 identifica como difíciles: S03 +12,9 puntos (66,7 → 79,6) y S08 +12,2 (70,5 → 82,7). El único que baja es S07, −2,5.

| Sujeto | Oficial | VIDEO 0,4 | Dif. |
|---|---|---|---|
| S01 | 86,4 % | 86,4 % | 0,0 |
| S02 | 84,0 % | 92,1 % | +8,1 |
| S03 | 66,7 % | 79,6 % | +12,9 |
| S04 | 87,2 % | 91,9 % | +4,7 |
| S05 | 88,3 % | 93,8 % | +5,5 |
| S06 | 78,7 % | 84,7 % | +6,0 |
| S07 | 91,8 % | 89,2 % | −2,5 |
| S08 | 70,5 % | 82,7 % | +12,2 |
| S09 | 82,6 % | 93,1 % | +10,5 |
| S10 | 80,7 % | 87,0 % | +6,2 |
| **Media ± desvío** | **81,7 % ± 7,9** | **88,0 % ± 4,8** | **+6,4** |

### 4.1 Las dos objeciones metodológicas, resueltas

**El conjunto de prueba cambió** (3102 contra 2862 secuencias), así que la media global no compara dos mediciones sobre la misma población. Restringiendo las dos corridas a las **2861 secuencias comunes** (reconstruyendo la correspondencia entre predicciones y videos desde el orden del caché, que coincide con los `n_test` de cada partición en los dos reportes):

- Oficial: **81,82 %** → VIDEO 0,4: **88,64 %** (+6,8 puntos).
- De las 469 secuencias en que las dos corridas difieren, la nueva acierta 332 y la vieja 137. McNemar exacto: p ≈ 1 × 10⁻¹⁹.
- Las 241 secuencias recuperadas se clasifican al 80,9 %, es decir **cerca de la media vieja y por debajo de la nueva**: no son aciertos regalados, y de hecho bajan un poco la media global (88,04 % global contra 88,64 % sobre las comunes).

**El equipo cambió**: esta corrida usó la GPU (RTX 3050, 16,7 min) y el 81,7 % oficial es de CPU (53 min). La comparación en el mismo equipo es contra `loso_ref_gpu.json` (misma configuración, caché viejo, GPU): 81,01 % → 88,04 %, **+7,0 puntos**. El dispositivo no explica la mejora.

Conclusión: los cuadros recuperados son útiles, y la mejora es la más grande medida en todo el trabajo —más de tres veces el +1,9 de la regularización y el +1,7 de la v2—. Además **baja el desvío entre personas de 7,9 a 4,8**, que era el defecto estructural del resultado principal: ya no hay ninguna clase por debajo del 60 % ni ninguna persona por debajo del 79 %.

## 5. El modelo servido, reentrenado (28/11/2026)

Reentrenamiento de la BiLSTM servida sobre el caché nuevo, con los mismos hiperparámetros, la misma semilla y el mismo reparto de sujetos que el modelo oficial. El comando:

    .venv-ml\Scripts\python ml\train_lsa64.py --cache .lsa64_cache\features_video_conf04.npz --detection-confidence 0.4 --running-mode VIDEO --labels-map ml\lsa64_labels.json --dropout 0.4 --aug-frame-drop 0.3 --epochs 40 --patience 8 --hidden-size 128 --batch-size 8 --seed 42

Antes de sobrescribir, el modelo anterior quedó guardado como `backend/models/modelo_lsa64_lstm.imagen06.pt` y su `.json`. El backend carga solo `modelo_lsa64_lstm.pt`, así que la copia no interfiere.

| | Oficial (IMAGE 0,6) | Nuevo (VIDEO 0,4) |
|---|---|---|
| Exactitud en prueba | 83,95 % | **86,90 %** |
| Mejor exactitud en validación | 83,98 % | **90,72 %** |
| Mejor época / épocas corridas | 19 / 27 | 16 / 24 |
| Reparto (train/val/test) | 2014 / 256 / 592 | 2185 / 291 / 626 |
| Sujetos de prueba | S01, S02 | S01, S02 |
| Fugas entre particiones | ninguna | ninguna |

El reparto es el mismo en sujetos y distinto en tamaño: las secuencias recuperadas se suman a las tres particiones.

**Comparación emparejada.** Igual que con el LOSO, el conjunto de prueba no es el mismo, así que se evaluó cada modelo con el caché de la extracción con la que fue entrenado y se restringió la comparación a los videos presentes en los dos caché (cada caché se post-procesa igual que en el entrenamiento —descarte de cuadros sin mano y `min_seq_len = 8`—, se filtra a los sujetos de prueba y se emparejan los videos por nombre de archivo; la predicción se toma con `BiLSTMClassifier` y el `label_classes` de cada checkpoint. El script quedó fuera del repositorio: falta agregarlo como `ml/comparar_checkpoints.py`. Validación de que la medición es correcta: las medias globales que devuelve coinciden dígito a dígito con el `test_accuracy` del `.json` de cada modelo).

| | Viejo | Nuevo | Dif. |
|---|---|---|---|
| Global, cada uno sobre su prueba (592 / 626) | 83,95 % | 86,90 % | +2,95 |
| Restringido a los 592 videos comunes | 83,95 % | **87,16 %** | +3,21 |
| S01 (n = 286) | 87,4 % | 86,7 % | −0,7 |
| S02 (n = 306) | 80,7 % | **87,6 %** | +6,9 |

De los 592 videos comunes, 97 son discordantes: 58 los acierta solo el modelo nuevo y 39 solo el viejo. **McNemar exacto: p = 0,067.** Las 34 secuencias recuperadas se reconocen al 82,4 %, otra vez por debajo de la media nueva. No se perdió ninguna secuencia que el caché viejo tuviera.

**El p = 0,067 hay que decirlo.** Sobre una sola partición con dos personas de prueba, +3,2 puntos no alcanza significación al 5 %: 97 discordantes es poca evidencia, y S01 incluso baja medio punto. Esto no debilita el resultado del LOSO —ahí hay 2861 secuencias, 469 discordantes y p ≈ 1 × 10⁻¹⁹—, sino que muestra por qué el LOSO es el número defendible y la partición única no. El patrón además es el mismo en las dos mediciones: en el LOSO S01 quedó en +0,0 y S02 en +8,1, igual que acá.

**Verificación del backend.** Con el checkpoint nuevo en su lugar, `GET /health` responde `modelo_cargado: true`, `modelo: modelo_lsa64_lstm.pt`, 64 clases y `listo_para_traducir: true`; `GET /model/info` informa `feature_version: v1`, `ventana_inferencia: 8` y umbral 0,6. El 86,9 % de la comparación se obtuvo con la misma clase que usa el backend (`BiLSTMClassifier` + `label_classes` del checkpoint), así que la correspondencia índice → nombre es correcta de punta a punta.

**Dos detalles técnicos que conviene saber.**

- El caché `features_video_conf04.npz` guarda los **nombres** de las señas en `labels`, no los identificadores canónicos `clase_NN` como el caché viejo (se extrajo pasando `--labels-map`). Por eso el `LabelEncoder` queda ordenado alfabéticamente por nombre y el `label_classes` del checkpoint nuevo empieza en «Aceptar» en lugar de «Opaco». No afecta la exactitud más allá del ruido —`ml/lsa64/training.py` mide ese efecto en 0,34 puntos sobre datos idénticos— ni la inferencia, porque el checkpoint viaja con su propia lista de clases y el frontend solo usa su longitud. Pero **contradice la convención del repositorio** de que el caché guarde el id canónico, y hay que tenerlo en cuenta si se compara por clase entre los dos caché: hay que emparejar por el número de clase del nombre del archivo, no por la etiqueta.
- `.venv-backend` está **vacío** (no tiene fastapi, torch, mediapipe ni uvicorn). El backend se corre con `.venv-ml`, que tiene todo. No es un problema nuevo ni afecta a nada, pero cualquier instrucción del documento que diga levantar el backend con `.venv-backend` no funciona como está.

## 6. La grilla de tiempo real, rehecha (28/11/2026)

La brecha de §14.8.2 se había medido con el modelo viejo, y su causa principal —la ventana que se reinicia ante cada cuadro sin mano— es justamente lo que esta extracción arregla. Así que se rehízo.

**Decisión metodológica.** Los tres reportes viejos (`tiempo_real_{ventanas,span,tolerancia}.json`) los generó una versión anterior del evaluador, con bloques y claves distintos, así que no se comparan celda a celda con confianza. En lugar de eso se corrió **la misma versión del script sobre las dos extracciones**, con las mismas celdas: cada número nuevo tiene su par exacto. Validación de que el banco está bien calibrado: la corrida vieja reproduce 84,0 % con la seña completa y **12,0 % exactos** en la celda de la aplicación, que es la cifra publicada.

Reportes: `ml/reports/tiempo_real_{video04,imagen06}_{span,app,buffer,mejor}.json`. Los tres viejos quedan intactos.

### 6.1 La condición real de la aplicación

Ventana de 8 cuadros (la del backend), voto mayoritario, umbral 0,6, tolerancia de 1 cuadro.

| cps | Buffer | Viejo | Nuevo | Dif. |
|---|---|---|---|---|
| 7,5 | 3 | 30,9 % | 56,6 % | +25,7 |
| 7,5 | 5 | 24,7 % | 50,1 % | +25,5 |
| 7,5 | 8 | 14,9 % | 33,7 % | +18,9 |
| 7,5 | **10 (el del backend)** | **12,0 %** | **28,8 %** | **+16,8** |
| 15 | 3 | 49,2 % | 60,8 % | +11,5 |
| 15 | 5 | 45,3 % | 61,2 % | +15,9 |
| 15 | 10 | 35,0 % | 51,8 % | +16,8 |

Con tolerancia 0 en lugar de 1 cuadro los números a 7,5 cps son idénticos —un solo cuadro de gracia no alcanza para nada— y a 15 cps bajan entre 1 y 3 puntos. Está en los reportes `_buffer`.

### 6.2 Por qué mejora: no clasifica mejor, llega a clasificar

Esto es lo importante y es contraintuitivo. En la celda de la aplicación:

| | Viejo | Nuevo |
|---|---|---|
| Exactitud por ventana | 65,1 % | **62,5 %** |
| Señas que llegan a emitir algo | 13,1 % | **36,9 %** |
| Señas que nunca completan una ventana | 35,9 % | **11,3 %** |
| Punta a punta | 12,0 % | **28,8 %** |

La exactitud por ventana **baja** 2,6 puntos: las ventanas nuevas incluyen cuadros que antes se descartaban, que son detecciones más débiles, y cada decisión individual es un poco más difícil. Lo que explica la mejora es el otro factor: las señas que nunca llenan la ventana pasan de 35,9 % a 11,3 %. Es exactamente el mecanismo que §14.8.2 había diagnosticado, ahora con la causa intervenida y el efecto medido.

### 6.3 Las mejores configuraciones

| Configuración | Viejo | Nuevo |
|---|---|---|
| Mejor combinación de §14.8.2 (15 cps, tolerancia 5 cuadros, voto repetido, buffer 3) | **55,6 %** | 61,8 % |
| La misma con buffer 5 | 55,3 % | **62,6 %** |
| 15 cps, ventana 15, buffer 3 (tolerancia 200 ms) | 47,1 % | **68,4 %** |
| 30 cps, ventana 30, buffer 5 (tolerancia 200 ms) | 49,5 % | **68,7 %** |

El mejor punta a punta de toda la grilla pasa de **55,6 % a 68,7 %**. Y cambia de lugar: con la extracción vieja la ventana corta era obligatoria porque las largas no se llenaban nunca; con la nueva, la ventana de un segundo deja de ser un problema y pasa a ser la mejor opción. El resultado contraintuitivo de §14.8.2 («alargar la ventana empeora») sigue siendo cierto en los extremos —a 2 s de ventana el punta a punta todavía cae— pero el óptimo se corrió de 0,53 s a 1,0 s.

**Cuidado con el 68,7 %: no es desplegable.** Es a 30 cps, y la sección 5 de `2026-11-25_brecha_tiempo_real.md` midió que el `HandLandmarker` compartido bajo cerrojo fija un techo de 41,7 cuadros/s para todo el backend, así que 30 cps no entra ni con un cliente y medio. La buena noticia es que **no hace falta**: a 15 cps, con ventana de 15 cuadros (1 s) y buffer 3, el punta a punta es **68,4 %**, a tres décimas del máximo de la grilla y con la mitad de los cuadros. Ésa es la configuración a proponer: 15 cps, ventana 1 s, buffer 3.

Lo que cambió, entonces, no es sólo el número: es que **la ventana de un segundo pasó a ser viable**. Con la extracción vieja, a 15 cps y ventana 15, el 27,4 % de las señas no completaba nunca una ventana y el punta a punta era 47,1 %; con la nueva, ese 27,4 % cae a 8,3 % y el punta a punta sube a 68,4 %. La ventana larga deja de ser la trampa que era.

### 6.4 La población otra vez, y una cota en lugar de una excusa

El conjunto es 626 secuencias contra 592: las 34 recuperadas entran en la evaluación. El simulador no permite restringir la población, así que se acota el efecto por los dos extremos: suponiendo que las 34 extra fueran **todas correctas** (el caso más desfavorable para la comparación) y suponiendo que fueran **todas falladas**.

| Celda | Viejo | Nuevo | Cota sobre las 592 comunes |
|---|---|---|---|
| Aplicación (7,5 cps, ventana 8, buffer 10) | 12,0 % | 28,8 % | 24,7 % – 30,4 % |
| Mejor combinación vieja (buffer 3) | 55,6 % | 61,8 % | 59,6 % – 65,4 % |
| 30 cps, ventana 30, buffer 5 | 49,5 % | 68,7 % | 66,9 % – 72,6 % |

En las tres, el extremo más desfavorable queda muy por encima del valor viejo. La conclusión no depende del cambio de población.

### 6.5 Los valores por defecto del sistema, cambiados (28/11/2026)

El servidor y el cliente pasaron a la configuración medida como óptima **y** desplegable: 15 cps, ventana de 15 cuadros (1 s), buffer de suavizado 3.

| | Antes | Ahora |
|---|---|---|
| Ventana de inferencia | 8 (la del `min_seq_len` del checkpoint) | **15** |
| Buffer de suavizado | 10 (mínimo 5 votos) | **3** (mínimo 3 votos) |
| Tasa de envío del cliente | 8 cps | **15 cps** |
| Punta a punta medido | 28,8 % | **68,4 %** |

Qué se tocó:

- `backend/app/traductor_service.py`: dos constantes nuevas, `VENTANA_INFERENCIA = 15` y `TAM_BUFFER_SUAVIZADO = 3`, con la medición citada en el comentario. `TraductorService` toma `ventana_inferencia` por parámetro y la resuelve así: **el `min_seq_len` del checkpoint es un piso, no la ventana a usar** (es el largo mínimo con que se entrenó, no una recomendación), así que la ventana efectiva es `max(piso, configurada)`. Con un modelo estático se ignora, porque ahí la ventana no existe.
- `backend/app/main.py`: `LSA_VENTANA_INFERENCIA` y `LSA_BUFFER_SUAVIZADO` permiten moverlos sin tocar código, igual que `LSA_MODEL_PATH`. Y `/model/info` ahora informa la ventana **efectiva** y no la del checkpoint: el cliente la usa para no interpretar el arranque como un error, y con el cambio habría informado 8 cuando la real es 15.
- `frontend/app.js` y `frontend/index.html`: tasa por defecto y valor inicial del control, de 8 a 15. El máximo del control ya era 15, así que no hubo que ampliarlo.
- `tests/test_traductor_service.py`: la prueba del modelo dinámico usaba una ventana de 4 y el default nuevo la subía a 15, así que ahora la pasa explícita. Se agregaron tres pruebas del mecanismo nuevo: que la configurada manda sobre la del checkpoint, que la del checkpoint es un piso y que un modelo estático la ignora.

Verificado contra la aplicación levantada: `/model/info` informa `ventana_inferencia: 15`, el servicio queda con buffer 3 y mínimo de 3 votos (el mismo criterio `max(3, buffer // 2)` que usa el simulador, así que el sistema y la medición coinciden), y la sesión arma la ventana de 15. Las 69 pruebas pasan.

**Un efecto secundario que conviene mirar.** El control de frecuencia del cliente va de 2 a 15 cps, y bajarlo ahora cuesta más que antes: con la ventana de 15 cuadros, a 2 cps un segundo de seña son 2 cuadros y la ventana tarda 7,5 s en llenarse. El texto de ayuda dice sólo que menos cuadros reducen el uso de CPU. Habría que agregar que por debajo de unos 10 cps el reconocimiento se degrada, pero es un cambio de interfaz y no se hizo.

## 7. Defaults de extracción y el script de la comparación (28/11/2026)

Los dos cambios de código que quedaban. El segundo es trivial; el primero tenía dos trampas que conviene dejar escritas.

### 7.1 Hay DOS defaults de modo, no uno

La idea era «el default pasa a VIDEO con umbral 0,4». El umbral sí: `DEFAULT_DETECTION_CONFIDENCE` es 0,4 y lo toman la extracción **y** el backend, que es lo correcto, porque el modelo servido se entrenó con 0,4 y detectar en vivo con 0,6 sería alimentarlo con otra distribución.

El modo no se podía cambiar igual. `Preprocesador.__init__` llama a `new_hands_detector()` sin modo, así que toma el default de la librería; y `HandDetector.process()` **levanta `ValueError` si está en modo VIDEO y no recibe `timestamp_ms`**, que es justo como lo llama el backend. Cambiar `DEFAULT_RUNNING_MODE` a VIDEO habría roto la aplicación en el primer cuadro de cada conexión. Y aunque se le pasara el timestamp, seguiría estando mal: un detector en modo VIDEO es **estado de un stream** —lo dice el docstring de `process()`— y el backend comparte un solo `HandLandmarker` entre todas las conexiones detrás de un cerrojo, así que el tracker de un cliente contaminaría al de otro.

Así que hay dos constantes, con el motivo escrito al lado:

| | Valor | Quién lo usa |
|---|---|---|
| `DEFAULT_DETECTION_CONFIDENCE` | **0,4** | extracción y backend |
| `DEFAULT_RUNNING_MODE` | IMAGE | uso en vivo: backend y captura |
| `EXTRACTION_RUNNING_MODE` | **VIDEO** | `ml/extract_features.py`, `train_lsa64.py`, `evaluate_loso.py`, `LSA64TrainingConfig`, `lsa64/extract.py` |

**Esto deja una diferencia real entre entrenamiento y servicio**, y hay que decirla: el modelo se entrenó con características extraídas en modo VIDEO y el backend las extrae en modo IMAGE. El umbral ya coincide, el modo no. Es la razón por la que el 68,4 % de la sección 6 **no se va a observar tal cual en la aplicación**: esa cifra se midió reproduciendo el stream sobre el caché, que está extraído en modo VIDEO. Para obtenerlo en vivo haría falta darle a cada conexión su propio detector en modo VIDEO con timestamps, que es un cambio de arquitectura del backend (memoria por conexión, y el cerrojo compartido deja de tener sentido). Es la mejor candidata a trabajo futuro que deja esta sesión, y es concreta y acotada, no una línea vaga.

### 7.2 El default de caché apuntaba al caché viejo

`DEFAULT_CACHE_NAME` era `features_lsa64.npz`, que es el de la extracción vieja. Con los defaults nuevos, `python ml/train_lsa64.py` sin flags lo habría encontrado incompatible (umbral y modo son claves invalidantes) y **lo habría re-extraído encima**: 53 minutos de MediaPipe y la línea base del documento perdida, en silencio.

Ahora `DEFAULT_CACHE_NAME` es `features_video_conf04.npz`, el caché de la extracción definitiva. Verificado: con la configuración por defecto, el caché por defecto no tiene **ninguna** incompatibilidad, y el viejo da las dos esperadas (`0.6` contra `0.4`, `IMAGE` contra `VIDEO`) pero ya no es el archivo al que apuntan los comandos.

Dos consecuencias:

1. Un comando sin flags ahora reproduce los números publicados nuevos. Reproducir los viejos exige pasar `--cache .lsa64_cache/features_lsa64.npz --detection-confidence 0.6 --running-mode IMAGE`, que es lo que corresponde y lo que los reportes viejos registran en su campo `cache`.
2. **Queda una trampa que no toqué**: si alguien pasa explícitamente `--cache` apuntando a un caché incompatible, `load_features` sigue re-extrayendo encima sin preguntar. Lo correcto sería que se negara y pidiera `--refresh-cache` explícito. Es un cambio de comportamiento en `ml/lsa64/training.py` y no se hizo.

### 7.3 `ml/comparar_checkpoints.py`

La comparación emparejada de la sección 5 ahora vive en el repositorio, con reporte en `ml/reports/comparacion_checkpoints.json`. Sin argumentos compara el modelo servido contra `modelo_lsa64_lstm.imagen06.pt`, cada uno con el caché de su propia extracción.

Reproduce las cifras de la sección 5: 83,95 % y 86,90 % globales, 83,95 % → 87,16 % sobre las 592 comunes, 97 discordantes (58 y 39), p = 0,067, 34 recuperadas al 82,4 %, ninguna perdida. Que las medias globales coincidan dígito a dígito con el `test_accuracy` de cada `.json` es la validación de que mide lo que dice medir.

Es el complemento de `ml/comparar_modelos.py`, que compara dos reportes LOSO sobre el **mismo** caché; éste compara dos checkpoints sobre extracciones **distintas**, que es un problema diferente: hay que emparejar los videos por nombre de archivo y llevar las etiquetas al número de clase, porque un caché guarda `clase_NN` y el otro el nombre de la seña.

### 7.4 Lo que se rompió, que era la idea

Cambiar los defaults hizo fallar seis pruebas, y las seis estaban bien al fallar:

- **`tests/test_traductor_service.py`** (2): el modelo de secuencias falso usaba una ventana de 4 y el default nuevo se la subía a 15. Ahora la pasa explícita, y se agregaron tres pruebas del mecanismo (la configurada manda, la del checkpoint es un piso, un modelo estático la ignora).
- **`ml/tests/test_lsa64_training.py`** (4) y **`ml/tests/test_lsa64_labels_map.py`** (1): armaban cachés sintéticos con `build_meta()` sin pasar el detector, y `build_meta` usa los valores **legados** (0,6 / IMAGE) para poder leer cachés viejos sin esas claves. Con los defaults nuevos esos cachés pasaron a ser incompatibles y el `load_features` se iba a re-extraer, que es exactamente el comportamiento que hay que tener. Ahora pasan los defaults actuales, así que no vuelven a desincronizarse.

Estado: 69 pruebas del backend y 59 de `ml/` en verde.

---

# Fragmento para §9.10 (reemplaza el `PENDIENTE`)

Redactado en la voz del documento. Revisar antes de pegar.

Para distinguir qué parte de esa pérdida proviene de los videos y qué parte de la configuración del detector, se midieron los dos parámetros que la gobiernan. El primero es el umbral de confianza mínima de detección, que la extracción oficial fija en 0,6, por encima del valor por defecto de la biblioteca. El segundo es el modo de ejecución: en modo de imagen cada cuadro se procesa de forma aislada, mientras que en modo de video MediaPipe mantiene un seguimiento entre cuadros y continúa la mano una vez que la encontró. El modo de imagen fue la elección inicial por ser el más simple, pero un video —y una cámara web— es exactamente el caso para el que existe el modo de video.

La comparación se hizo primero sobre un subconjunto acotado y estratificado: una repetición de cada una de las 64 señas, realizadas por la misma persona (64 videos, 4098 cuadros), porque repetir la extracción completa para cada configuración habría costado varias horas y la diferencia entre configuraciones ya se observa con una muestra por clase. Además de la proporción de cuadros con manos detectadas, se midió la racha máxima de cuadros consecutivos con detección, que es lo que determina si una ventana de N cuadros llega a llenarse alguna vez (sección 14.8.2). La Tabla 11 resume el barrido.

Las dos variables actúan en el mismo sentido, y el modo de ejecución pesa más que el umbral: bajar el umbral de 0,6 a 0,4 en modo de imagen agrega 7,2 puntos de cuadros con detección, mientras que mantener el umbral en 0,6 y pasar al modo de video agrega 13,9.

Con la mejor configuración del barrido —modo de video y umbral 0,4— se volvió a extraer el conjunto completo. La retención global pasó de 69,9 % a 89,5 %, y el rango entre personas se angostó de 58,5 %–75,7 % a 85,9 %–92,3 %: la persona con peor detección pasó de 58,5 % a 85,9 %. Los videos descartados por no alcanzar ocho cuadros con manos detectadas bajaron de 338 (10,6 %) a 98 (3,1 %): se recuperaron 241 secuencias y se perdió una, con lo que el conjunto utilizable pasa de 2862 a 3102 secuencias. La recuperación es mayor justamente donde la pérdida era mayor: "Burlarse" pasa de 27 a 46 videos conservados, "Hombre" de 23 a 42 y "Paciencia" de 22 a 35. El costo de la extracción es comparable: 53 minutos frente a 47, con los mismos ocho procesos.

El resultado indica que la mayor parte de la pérdida documentada en esta sección no estaba en los videos, sino en la configuración del detector: tratar cada cuadro como una imagen aislada descarta manos que el seguimiento temporal conserva.

Que los cuadros recuperados sean más no implica que sean útiles: un umbral más bajo admite detecciones más débiles y el seguimiento puede continuar informando una mano cuya geometría ya se degradó. Para determinarlo se repitió la validación independiente del sujeto sobre la extracción nueva, con los mismos hiperparámetros y la misma semilla, y el efecto sobre la exactitud se presenta en la sección 14.6.4.

**Tabla 11.** Efecto del umbral de detección y del modo de ejecución de MediaPipe sobre un subconjunto de 64 videos (una repetición de cada seña, un solo sujeto). «Racha» es la cantidad máxima de cuadros consecutivos con detección.

| Modo | Umbral | Cuadros con manos | Videos con racha ≥ 8 | Videos con racha ≥ 22 |
|---|---|---|---|---|
| Imagen | 0,6 | 66,1 % | 84,4 % | 71,9 % |
| Imagen | 0,4 | 73,3 % | 89,1 % | 78,1 % |
| Imagen | 0,2 | 75,5 % | 90,6 % | 82,8 % |
| Video | 0,6 | 80,0 % | 93,8 % | 85,9 % |
| Video | 0,4 | 83,8 % | 95,3 % | 89,1 % |

---

# Fragmento para una sección nueva §14.6.4

Redactado en la voz del documento. Revisar antes de pegar.

**14.6.4 Mejorar la detección en lugar del clasificador**

La sección 9.10 mostró que volver a extraer las características con el modo de video y un umbral de 0,4 recupera 241 secuencias y eleva la retención de cuadros de 69,9 % a 89,5 %. Para medir el efecto de esa recuperación sobre el reconocimiento se repitió la validación independiente del sujeto sobre la extracción nueva, con la configuración definitiva, los mismos hiperparámetros y la misma semilla.

La exactitud independiente del sujeto pasa de 81,7 % ± 7,9 % a 88,0 % ± 4,8 %. Mejoran nueve de las diez personas, y las dos ganancias mayores corresponden a las dos personas que el resto del capítulo identifica como difíciles: S03 sube 12,9 puntos (de 66,7 % a 79,6 %) y S08, 12,2 (de 70,5 % a 82,7 %). Ninguna persona queda por debajo del 79 % y ninguna clase por debajo del 60 %, cuando con la extracción anterior había cinco. La mediana por clase sube de 84,0 % a 89,9 %.

Como el conjunto de prueba no es el mismo —las 241 secuencias recuperadas se incorporan a la evaluación—, la comparación se repitió restringida a las 2861 secuencias presentes en las dos extracciones: 81,8 % frente a 88,6 %. De las 469 secuencias en que las dos configuraciones difieren, la nueva acierta 332 y la anterior 137 (McNemar, p < 0,001). Las secuencias recuperadas, por su parte, se reconocen con una exactitud de 80,9 %, inferior a la media de la nueva configuración, de modo que su incorporación no infla el resultado sino que lo modera.

El modelo que sirve el sistema se reentrenó sobre esta extracción, con los mismos hiperparámetros y la misma semilla: su exactitud en la partición de prueba pasa de 83,95 % a 86,90 %, y la de validación de 83,98 % a 90,72 %. Sobre los 592 videos que las dos extracciones comparten, la diferencia es de 3,2 puntos y no alcanza significación estadística (McNemar, p = 0,067), lo que era previsible: una partición única con dos personas de prueba no tiene poder para detectar un efecto de ese tamaño. Es justamente la razón por la que el resultado que se informa es el de la validación independiente del sujeto.

La mejora es la mayor medida en todo el trabajo: más de tres veces la que aportó la regularización (sección 14.6.3), y a diferencia de aquélla reduce también la dispersión entre personas, de 7,9 a 4,8 puntos. El resultado confirma, ahora con una medición y no con una conjetura, la conclusión de la sección 14.9: con esta representación el factor limitante era la calidad de la detección y no la capacidad del clasificador.

---

# Fragmento para agregar al final de §14.8.2

Redactado en la voz del documento. Revisar antes de pegar. Va después del párrafo que cierra con el 55,6 %.

Todas las cifras anteriores de esta sección se midieron con el modelo entrenado sobre la extracción original. Como la causa principal de la brecha es que la ventana se reinicia ante cada cuadro sin detección, la extracción con seguimiento de video descrita en la sección 9.10 interviene directamente sobre ella, de modo que la medición se repitió por completo con el modelo reentrenado, ejecutando el mismo simulador sobre las dos extracciones para que cada celda tenga su par.

En la configuración actual de la aplicación la exactitud de punta a punta pasa de 12,0 % a 28,8 %, sin modificar el servidor ni el cliente. La mejora no proviene de que el modelo clasifique mejor cada ventana: la exactitud por ventana en esa condición incluso disminuye, de 65,1 % a 62,5 %, porque las ventanas ahora incorporan cuadros cuya detección es más débil. Lo que cambia es la proporción de señas que alcanzan a completar una ventana, que pasa de 64,1 % a 88,7 %, y con ella la proporción de señas sobre las que el sistema llega a emitir una traducción, de 13,1 % a 36,9 %. La cifra confirma el diagnóstico de esta sección por intervención sobre su causa, y no sólo por correlación.

La mejor configuración medida asciende de 55,6 % a 68,7 %, y se desplaza: con la extracción original la ventana corta era obligatoria, porque las ventanas largas no llegaban a completarse; con la extracción nueva el óptimo se corre de media ventana de segundo a una ventana de un segundo. El máximo absoluto de la grilla se obtiene a treinta cuadros por segundo, pero esa frecuencia excede el techo de cómputo del servidor establecido en la sección 14.8.1 y no es realizable; a quince cuadros por segundo, con una ventana de un segundo y un buffer de suavizado de tres, la exactitud de punta a punta es de 68,4 %, equivalente en la práctica y la mitad de costosa. Es la configuración que el sistema adopta: el servidor usa una ventana de quince cuadros y un buffer de suavizado de tres, y el cliente envía a quince cuadros por segundo. El resultado contraintuitivo que se señaló más arriba sigue siendo válido en el extremo —con una ventana de dos segundos el 53,4 % de las señas todavía no llega a completarla, y la exactitud de punta a punta se queda en 39,0 %— pero deja de dominar el rango útil de configuraciones.

Como la extracción nueva recupera secuencias que antes se descartaban, el conjunto evaluado pasa de 592 a 626 señas y las dos mediciones no se hacen sobre la misma población. El efecto se acota por los extremos: aun suponiendo que las 34 señas recuperadas se reconocieran todas correctamente —el supuesto más desfavorable para la comparación—, la configuración de la aplicación quedaría en 24,7 % y la mejor configuración en 59,6 %, ambas muy por encima de los valores anteriores.

---

# Fragmento para §15 (trabajo futuro)

Redactado en la voz del documento. Revisar antes de pegar. Reemplaza la línea «Evaluar el modo de seguimiento de video de MediaPipe, otros umbrales de confianza y la recuperación de los videos descartados», que ya está hecha (secciones 9.10 y 14.6.4), y la acción (a) de §14.8.2, que también.

**Un detector de manos por conexión, en modo de seguimiento de video**

La mejora de mayor efecto medido en este trabajo consistió en extraer las características con el modo de seguimiento de video de MediaPipe, que aprovecha la continuidad entre cuadros en lugar de tratar cada uno de forma aislada (sección 9.10). El modelo que el sistema sirve fue entrenado con características extraídas de ese modo, pero el servidor las extrae en modo de imagen, de manera que entrenamiento y servicio no operan sobre la misma configuración del detector.

La razón es arquitectónica y no se resolvió en este trabajo. Un detector en modo de video mantiene estado entre cuadros: requiere marcas de tiempo estrictamente crecientes y sigue a la mano de una secuencia determinada. El servidor, en cambio, comparte una única instancia del detector entre todas las conexiones, protegida por un cerrojo, porque la biblioteca no es segura para hilos y porque el costo de memoria de una instancia por cliente no se había evaluado. Con una instancia compartida, los cuadros de dos usuarios simultáneos alimentarían el mismo seguimiento, y el estado de uno contaminaría la predicción del otro.

La consecuencia es cuantificable. La medición de la sección 14.8.2 reproduce la condición de la aplicación sobre las características ya extraídas, de modo que la exactitud de punta a punta de 68,4 % que allí se informa supone un detector operando en modo de video. Es, por lo tanto, un techo: la aplicación, tal como está, extrae en modo de imagen y queda por debajo de esa cifra.

El trabajo pendiente consiste en dar a cada conexión su propio detector en modo de seguimiento de video, lo que implica tres cosas: asignar y liberar una instancia por sesión, propagar la marca de tiempo del cuadro desde el cliente, y medir el costo de memoria y de cómputo por conexión para establecer cuántos clientes simultáneos admite el servidor. Resuelto eso, el cerrojo global deja de ser necesario, porque cada conexión opera sobre su propia instancia. Es una modificación acotada, con un criterio de éxito definido —acercar la exactitud observada en la aplicación al 68,4 % medido— y es la continuación natural de este trabajo.

---

# Fragmentos para el Capítulo 10 y §14.3 / §14.5 (versión del documento del 03/12/2026)

Leído de nuevo el `.docx`. La paginación corrió un lugar hacia atrás —se sacó el Abstract—, así que la página 66 ya no es §9.10 sino **§10.2 Reparto de los datos**, con §10.3 arrancando en la 67. Lo que sigue es texto listo para pegar, con la cifra vieja arriba para que sea fácil de ubicar.

### §10.2 — última oración del «Reparto único» (página 66)

> Con la semilla 42, el entrenamiento usa ~~2014~~ secuencias, la validación ~~256~~ y la prueba ~~592~~.

**Reemplazar por:**

Con la semilla 42, el entrenamiento usa 2185 secuencias, la validación 291 y la prueba 626.

### §10.3 — última oración (página 67)

> En el reparto único, el modelo servido tuvo su mejor época en la ~~19~~ y se detuvo en la ~~27~~ (sección 14.3).

**Reemplazar por:**

En el reparto único, el modelo servido tuvo su mejor época en la 16 y se detuvo en la 24 (sección 14.3).

### Tabla 11 — dos filas nuevas

Van al final, después de «Semilla». La columna de referencia es la extracción original, con la que se midieron el 79,8 % y el 81,25 %.

| Hiperparámetro | Referencia | Definitiva (modelo servido) |
|---|---|---|
| Umbral de detección de MediaPipe | 0,6 | 0,4 |
| Modo de ejecución de MediaPipe | Imagen (cada cuadro aislado) | Video (seguimiento entre cuadros) |

Con estas dos filas, la Tabla 11 pasa a describir de verdad la configuración definitiva: hasta ahora las dos columnas sólo se diferenciaban en el clasificador, y la diferencia mayor estaba en la extracción.

### §14.3 — los dos párrafos de la curva

**Reemplazar el primer párrafo por:**

La Figura 14 muestra la evolución del entrenamiento del modelo servido (reparto único, semilla 42, ya con la configuración definitiva de la sección 14.6.3). La pérdida de entrenamiento desciende de forma sostenida, de 2,48 en la primera época a 0,15 en la última, mientras que la exactitud de validación alcanza su mejor valor en la época 16 (90,7 %) y después oscila alrededor del 88 %, sin volver a superarlo, hasta que la detención temprana corta el entrenamiento en la época 24.

**Y la última oración de la sección por:**

El modelo servido obtuvo una exactitud de prueba de 86,90 % sobre las personas S01 y S02, coherente con el resultado LOSO de esas dos personas (86,4 % y 92,1 %). Sobre el mismo reparto, el modelo entrenado con la extracción anterior obtenía 83,95 %, y el anterior a la regularización, 81,25 %.

Hay que rehacer la Figura 14 con la curva nueva: está en el campo `history` de `backend/models/modelo_lsa64_lstm.json`.

**Nota sobre el párrafo del medio, el del sobreajuste.** Sigue siendo correcto y conviene conservarlo, pero la brecha que describe se achicó: antes era una pérdida de 0,12 contra un 80 % de validación, ahora es 0,15 contra un 88 %. Y su última oración —«por qué el margen que queda está en las características antes que en el clasificador»— pasa de ser una anticipación a estar demostrada: cambiar las características, sin tocar el clasificador, dio la mejora más grande del trabajo.

### §14.5 — párrafo para agregar al final

Es, para mi gusto, el lugar donde lo medido rinde más. La sección dice hoy que la correlación entre retención y exactitud es de 0,62 y que «con 10 personas, la correlación es sugestiva pero no concluyente». Eso ya no es todo lo que se puede afirmar: se intervino sobre la causa y se midió el efecto.

**Agregar al final de §14.5:**

La asociación se verificó después por intervención, que es un argumento más fuerte que la correlación. Al volver a extraer las características con el modo de seguimiento de video y un umbral de detección menor (sección 9.10), la retención media sube de 69,9 % a 89,5 %, y la exactitud independiente del sujeto pasa de 81,7 % a 88,0 % con el mismo clasificador, los mismos hiperparámetros y la misma semilla (sección 14.6.4). Las dos mayores ganancias corresponden exactamente a las dos personas que esta sección identifica como las de peor detección: S03 mejora 12,9 puntos y S08, 12,2. Modificar deliberadamente la variable asociada produjo el efecto previsto en las personas previstas, de modo que la relación entre retención y exactitud no es solamente una correlación observada sobre diez casos.

# Consecuencias en el resto del documento

1. **Numeración.** La tabla nueva cae antes de la actual Tabla 11 (hiperparámetros, §10), así que corre en uno todas las tablas siguientes y el índice de tablas. Con títulos automatizados en Word se reenumera solo.
2. **§15 (trabajo futuro).** La línea «Evaluar el modo de seguimiento de video de MediaPipe, otros umbrales de confianza y la recuperación de los videos descartados» ya no es un pendiente: la medición está y el modelo servido se reentrenó (sección 5). Conviene sacarla y dejar en su lugar las dos cosas que sí quedaron pendientes: el detector por conexión en modo de seguimiento de video, para el que hay un fragmento redactado más abajo, y «Combinar el seguimiento de video con la variante v2 del vector de características, que no se probaron juntas».
3. **§10.3 y §14.3 (partición única).** El 83,95 % del modelo servido pasa a 86,90 %, y con él la mejor exactitud en validación (83,98 % → 90,72 %), la mejor época (19 → 16) y los tamaños del reparto (2014/256/592 → 2185/291/626). Si se cita la cifra nueva hay que citar también su McNemar (p = 0,067, sección 5): sobre una sola partición la mejora no alcanza significación, y eso es un argumento a favor del LOSO como resultado principal, no en contra de la mejora.
4. **§14.8.2** ya cita 338 → 98 y 2862 → 3102 (ver `2026-11-25_brecha_tiempo_real.md`). Las cifras coinciden; no hay que tocar nada ahí.
5. **El cambio de valores por defecto (sección 6.5) desactualiza seis lugares del documento.** Son las frases que describen cómo funciona el sistema, y ahora funciona distinto:
   - **§6.2** (HTTP y REST): «Con ocho cuadros por segundo, ese costo se multiplica». El argumento sigue valiendo, y más: son quince.
   - **§9.2** (muestreo temporal): «el cliente web envía, por defecto, 8 cuadros por segundo» → quince.
   - **§11.5** (la ventana temporal): «La longitud de la ventana se toma del propio modelo: es la longitud mínima de secuencia con que fue entrenado, 8 cuadros». Ya no: el `min_seq_len` del checkpoint pasó a ser un piso y la ventana efectiva es de 15 cuadros, configurable por `LSA_VENTANA_INFERENCIA`. La oración siguiente —que llama a esta elección «la principal limitación conocida de la integración en tiempo real»— es justamente la que esta sesión dejó de ser cierta.
   - **§12.2** (captura y envío): «de 8 cuadros por segundo por defecto, ajustable por el usuario» → quince.
   - **§14.8.2**: «El cliente envía, por defecto, 8 cuadros por segundo. Una seña de un segundo ocupa 30 cuadros en el entrenamiento y 8 en la aplicación: el modelo la ve "acelerada" casi cuatro veces» → quince cuadros, y el factor pasa de casi cuatro a exactamente dos. Y «la sesión clasifica una ventana deslizante de los últimos 8 cuadros» → quince.
   - **§14.8.2**, las tres acciones previstas: la (a) —«alinear la frecuencia, enviando a 15 cuadros por segundo»— **está hecha**. La (b), reemplazar la ventana fija por una segmentación según la presencia de las manos, sigue pendiente y ahora es menos urgente. La (c), medir con personas que no estén en LSA64, sigue pendiente y ahora es la más importante de las tres.
   - El `PENDIENTE` de **§14.8.1** sobre latencia pide medirla «a 8 y 15 cuadros por segundo». Conviene dejarlo así: 8 ya no es el valor por defecto, pero sigue siendo un punto de comparación válido del control de frecuencia.

# Qué queda pendiente

0. **Darle a cada conexión su propio detector en modo VIDEO** (sección 7.1). Es lo más importante que queda, y es nuevo: el modelo se entrena con características extraídas en modo VIDEO y el backend las extrae en modo IMAGE, porque un detector VIDEO es estado de un stream y hoy hay uno solo compartido entre todas las conexiones. Mientras eso siga así, el 68,4 % de la sección 6 es un techo medido en simulación y no lo que va a dar la aplicación. Implica memoria por conexión y repensar el cerrojo compartido. **Decidido el 28/11/2026: no se implementa, se documenta como trabajo futuro**, y hay un fragmento redactado para §15 más abajo.

1. **Decidir si el 88,0 % pasa a ser el resultado principal de la tesina.** Es la decisión de fondo que abre esta medición, y arrastra el resumen, los objetivos, la Tabla 3 del Capítulo 5 (donde el 88,0 % queda por encima del 74,22 % de Marais y más cerca del 98,53 % de Akdag), §14.2, §14.9 y las conclusiones. A favor: mismo protocolo, misma semilla, 10 particiones completas, y el efecto se sostiene en la comparación restringida. En contra: sobre la partición única la mejora no alcanza significación (p = 0,067, sección 5), así que el argumento se apoya enteramente en el LOSO.
2. ~~**Reentrenar el modelo servido**~~ **hecho el 28/11/2026** (sección 5): el backend sirve la BiLSTM entrenada sobre el caché nuevo, 86,9 % en la partición de prueba contra 83,95 %. Los defaults de extracción también se cambiaron (sección 7).
3. **Combinar con la v2.** La v2 sobre el caché viejo da 83,4 % (`loso_v2_gpu.json`) y la detección mejorada da 88,0 % sobre v1: las dos mejoras son independientes y no se probaron juntas. Requiere una extracción v2 en modo VIDEO (≈ 53 min) y un LOSO (≈ 17 min en GPU).
4. ~~**Rehacer la grilla de tiempo real**~~ **hecho el 28/11/2026** (sección 6): 12,0 % → 28,8 % en la condición de la aplicación y 55,6 % → 68,7 % en la mejor configuración, sin tocar el backend. Los valores por defecto del servidor y del cliente **ya se cambiaron** a 15 cps, ventana de 15 cuadros y buffer 3 (sección 6.5), así que el sistema sirve la configuración de 68,4 %.
