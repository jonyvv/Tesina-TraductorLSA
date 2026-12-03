# Sesión 24-25/11/2026 — La brecha entre el entrenamiento y el tiempo real

Qué se hizo: medir, por primera vez, cómo se comporta el modelo servido en la condición de la aplicación y no en la del LOSO. El resultado cierra (parcialmente) el `[[PENDIENTE]]` de §14.8.2 del Capítulo 14.

Todo lo que sigue sale de `ml/reports/tiempo_real_*.json`, `ml/reports/deteccion_barrido.json` y los scripts `ml/evaluar_tiempo_real.py`, `ml/medir_deteccion.py`, `ml/medir_costo_frame.py`.

---

## 1. El hallazgo principal

| Condición | Exactitud |
|---|---|
| Seña completa, ~30 cps (la del LOSO y del split único) | **84,0 %** |
| Condición actual de la aplicación (ventana de 8 cuadros, 8 cps, buffer 10) | **12,0 %** |
| Mejor configuración medida (15 cps, tolerancia a huecos, buffer 3) | **55,6 %** |

El 84,0 % se midió sobre los sujetos 01 y 02 (los de prueba del modelo servido) y reproduce exactamente el `test_accuracy` de 83,95 % que registra `backend/models/modelo_lsa64_lstm.json`. Eso valida el banco de pruebas antes de degradarlo.

> **Nota posterior (28/11/2026).** Las tres cifras de esta tabla son del modelo entrenado sobre la extracción original, que ya no es el que sirve el backend. Con la extracción en modo video y umbral 0,4 (ver `2026-11-27_umbrales_deteccion.md`, secciones 5 y 6) pasan a **86,9 % / 28,8 % / 68,7 %**, medidas con el mismo script sobre las dos extracciones para que cada celda tenga su par. El diagnóstico de esta nota —la pérdida es de cobertura, no de clasificación— queda confirmado por intervención: la exactitud por ventana incluso baja de 65,1 % a 62,5 %, y lo que mejora es que las señas que nunca completan una ventana caen de 35,9 % a 11,3 %. Lo que cambió de fondo es el óptimo: ya no hace falta la ventana corta, y la de un segundo pasa a ser la mejor. El resto del análisis de esta nota sigue en pie.

**La pérdida no es de clasificación, es de cobertura.** Cada ventana individual se clasifica bien el 65,1 % de las veces, pero solo el 13,1 % de las señas llega a producir alguna salida. Cuando el sistema se anima a emitir una etiqueta, acierta el 91,3 %.

## 2. Las tres causas, por tamaño

1. **La ventana se reinicia ante cualquier cuadro sin manos** (`backend/app/traductor_service.py:93`). MediaPipe pierde la mano en el 25,5 % de los cuadros de los sujetos de prueba, y a 8 cps solo el 66 % de las señas llega a acumular 8 cuadros consecutivos con detección: un tercio no produce ni una sola predicción, con el modelo que sea.
2. **El suavizado está dimensionado para otra frecuencia.** Buffer de 10 con mínimo 5 y estabilidad ≥0,6 pide unas 6 decisiones coincidentes; una seña de 2 s a 8 cps son ~16 cuadros, de los que los primeros 7 se gastan llenando la ventana. Bajar el buffer a 3, sin tocar nada más, lleva el 12,0 % a 30,9 %.
3. **El tramo temporal es corto.** Lo que determina la exactitud por ventana es el tiempo que cubre, no la cantidad de cuadros: 8 cuadros son 0,27 s a 30 cps (52,4 %) y 1,07 s a 8 cps (65,1 %).

## 3. El resultado contraintuitivo

Alargar la ventana hasta el largo con que se entrenó **empeora** el sistema. A 30 cps:

| Ventana | Tramo | Exactitud por ventana | Señas que nunca la llenan | Exactitud punta a punta |
|---|---|---|---|---|
| 15 | 0,5 s | 55,9 % | 6,2 % | **54,4 %** |
| 30 | 1,0 s | 71,9 % | 26,5 % | 49,5 % |
| 45 | 1,5 s | 85,2 % | 50,2 % | 38,5 % |
| 60 | 2,0 s | 91,1 % | 76,7 % | **18,9 %** |

Una ventana de 2 s necesita 60 cuadros *consecutivos con detección*, y eso casi nunca ocurre. Tolerar huecos evita el reinicio pero no aporta el cuadro que falta.

Esto descarta el arreglo intuitivo (alinear la ventana con el largo de entrenamiento) y explica por qué el óptimo está en ventana corta y frecuencia alta.

## 4. La detección es el techo

Barrido sobre 64 videos, una repetición por clase, sujeto 01:

| Confianza | Modo | Cuadros con mano | Racha mediana |
|---|---|---|---|
| 0,6 | IMAGE (lo que se usó) | 66,1 % | 30 |
| 0,4 | IMAGE | 73,3 % | 36 |
| 0,6 | **VIDEO** | 80,0 % | 44 |
| **0,4** | **VIDEO** | **83,8 %** | **46** |

`RunningMode.IMAGE` detecta cada cuadro aislado; `VIDEO` mantiene un seguimiento entre cuadros. El proyecto usaba IMAGE en todos lados, lo que además vuelve inoperante el parámetro `min_tracking_confidence`. VIDEO es más barato en tiempo, no más caro.

**Re-extracción completa con 0,4 + VIDEO** (53,2 min, 3200 videos): los descartes bajaron de **338 a 98** y las secuencias utilizables subieron de **2862 a 3102**. Son 240 videos recuperados, y son justamente los que el modelo nunca pudo aprender.

La racha mediana pasa de 30 a 46 cuadros (de 1,0 s a 1,5 s), que es el régimen donde la exactitud por ventana medía 85,2 %. Queda por confirmar cuánto de esos 25 puntos se vuelve cobrable: es la medición pendiente.

## 5. Costo del servidor

Con cuadros comprimidos como los manda el cliente (480 px, JPEG 0,7):

| Etapa | Media | p95 |
|---|---|---|
| Decodificar JPEG | 0,34 ms | 0,41 ms |
| **MediaPipe + características** | **23,97 ms** | 28,64 ms |
| BiLSTM (ventana 8 / 60) | 1,22 / 5,78 ms | 1,65 / 6,43 ms |

El 94 % del costo es la detección. Como el `HandLandmarker` se comparte entre todas las conexiones bajo un cerrojo (`backend/app/preprocesador.py:45`), eso fija un techo de **41,7 cuadros/s para todo el backend**: 20,9 por cliente con dos conexiones, 10,4 con cuatro. Por eso 30 cps no es viable y 15 sí.

## 6. Modo de falla observado en uso real

Al probar contra el backend: se hace la seña, se traduce bien, y a los pocos segundos la etiqueta se corrompe a otra. La causa es que la ventana sigue deslizándose sobre el **movimiento de retirada** de la mano y lo clasifica como otra seña.

Esto explica una diferencia que aparecía en todas las grillas sin explicación: quedarse con la etiqueta **más votada** de la seña le gana a quedarse con la **última** por hasta 9 puntos, y la diferencia crece con la frecuencia. La última suele ser la de la retirada.

## 7. Verificación del guante

Los 10 sujetos de LSA64 señan con guante rosa: ~1 % de píxeles magenta saturado por cuadro en todos (umbral HSV H∈[140,175], S>100, V>80). El Capítulo 14 ya lo menciona cualitativamente en §14.8.2; ahora está cuantificado. El modelo nunca vio una mano desnuda.

---

# Fragmentos para el Capítulo 14

Redactados en la voz del documento. Revisar y editar antes de pegar.

## Para reemplazar el `[[PENDIENTE]]` de §14.8.2

Los tres aspectos se midieron reproduciendo la condición de la aplicación sobre las secuencias de prueba: se submuestrea cada seña a la frecuencia del cliente, se arma la ventana deslizante con el mismo criterio que la sesión y se aplica el mismo suavizado por voto mayoritario. Sobre los dos sujetos reservados para prueba, el modelo alcanza 84,0 % de exactitud clasificando la seña completa —la condición del entrenamiento— y 12,0 % en la condición de la aplicación.

La diferencia no se explica por errores de clasificación. Cada ventana individual se clasifica correctamente el 65,1 % de las veces; lo que falla es la cobertura: solo el 13,1 % de las señas llega a producir una salida. Dos mecanismos lo provocan. El primero es que la ventana se reinicia ante cualquier cuadro sin manos detectadas, y a 8 cuadros por segundo una seña rara vez acumula ocho cuadros consecutivos con detección. El segundo es que el buffer de suavizado exige más decisiones coincidentes de las que caben en los dos segundos que dura una seña a esa frecuencia.

Alargar la ventana hasta el largo con que se entrenó no resuelve el problema, sino que lo agrava: con una ventana de dos segundos cada decisión acierta el 91,1 %, pero el 76,7 % de las señas no llega a completarla nunca, y la exactitud de punta a punta cae al 18,9 %. La mejor configuración medida mantiene la ventana corta y aumenta la frecuencia: 15 cuadros por segundo, tolerancia a interrupciones breves de la detección y un buffer de suavizado de tres, con lo que la exactitud de punta a punta asciende a 55,6 %.

El factor limitante resultó ser la detección de manos. Con la configuración original —umbral de confianza 0,6 y modo de imagen aislada— una cuarta parte de los cuadros queda sin detección. Volver a extraer el conjunto con umbral 0,4 y modo de video, que mantiene un seguimiento entre cuadros, redujo los videos descartados de 338 a 98 y elevó las secuencias utilizables de 2862 a 3102.

Estas cifras provienen de una simulación sobre los videos de LSA64 y constituyen una cota superior del desempeño en vivo: no incluyen la compresión del cliente, la iluminación doméstica ni la latencia de red, y suponen que cada seña está segmentada de antemano.

## Para §14.8.1 (cómputo del servidor; red y latencia total siguen pendientes)

El servidor consume 24,0 ms por cuadro, de los cuales el 94 % corresponde a la detección de manos y la construcción de características; la clasificación con la red insume entre 1,2 y 5,8 ms según el largo de la ventana. Como el detector se comparte entre todas las conexiones mediante un cerrojo, ese costo fija un techo de 41,7 cuadros por segundo para el servidor completo, que se reparte entre los clientes conectados: dos clientes simultáneos no pueden superar los 20,9 cuadros por segundo cada uno.

## Para el cierre del Capítulo 14, reemplazando la última oración

La principal limitación del sistema es la diferencia entre las condiciones del entrenamiento y las del uso en tiempo real, cuantificada en la sección 14.8.2: 84,0 % con la seña completa frente a 12,0 % en la condición actual de la aplicación, con una mejor configuración medida de 55,6 %.

---

# Qué queda pendiente

1. **Prueba en vivo** (punto (c) del `[[PENDIENTE]]` original): 20 señas frente a la cámara, con la mano saliendo del cuadro entre una y otra. Las fichas están en `fichas_senas/`. Anotar por separado cuántas no muestran nada y cuántas muestran la seña equivocada.
2. **Reentrenar** sobre `.lsa64_cache/features_video_conf04.npz` y rehacer la grilla. El modelo nuevo va a un `.pt` aparte; el servido no se toca hasta decidirlo.
3. **Medir las tres políticas de emisión**: última etiqueta, etiqueta más votada, y separación por ausencia de mano.
4. **Decidir el valor de la ventana en el backend.** Hoy se deriva de `min_seq_len`, que es un filtro de descarte del entrenamiento y no un tamaño de ventana. Debe ser configuración explícita.
5. **Desfasaje de versiones**: el entorno local tiene MediaPipe 0.10.35 y la imagen Docker resuelve 1.2.3. Todas las cifras de acá son con 0.10.35. O se fija la versión, o se aclara en el documento que son dos entornos.
