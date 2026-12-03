# Capítulo 14 — Resultados y evaluación

Este capítulo presenta los resultados de la evaluación del modelo y del sistema. Todos los números provienen de los reportes versionados en el repositorio (`ml/reports/` y `backend/models/modelo_lsa64_lstm.json`), y todas las figuras se generan a partir de ellos con un script (`docs/tesina/figuras/generar_figuras.py`), de modo que pueden reproducirse.

## 14.1 Por qué un único reparto no alcanza

La primera estimación del desempeño se obtuvo con el reparto único descripto en la sección 10.2: 7 personas para entrenar, 1 para validar y 2 para probar. Tres ejecuciones sobre datos prácticamente idénticos, con pequeñas variaciones de la configuración, dieron exactitudes de prueba de **86,05 %**, **78,55 %** y **81,25 %**. Una diferencia de 7,5 puntos entre ejecuciones casi iguales no permite afirmar nada: ni cuál es el desempeño del modelo ni si un cambio lo mejora.

El problema es el tamaño de la muestra: con dos personas en la prueba, la estimación depende fuertemente de quiénes sean esas dos personas. Este hallazgo motivó la incorporación del tercer objetivo específico —evaluar con un protocolo independiente del sujeto— y la adopción de la validación leave-one-subject-out como protocolo oficial de la tesina.

## 14.2 Resultado principal

Con la validación LOSO de 10 particiones (sección 10.6), sobre las 2862 secuencias de LSA64 que superan el filtrado y las 64 clases, el modelo en su configuración definitiva —con dropout 0,4 y descarte aleatorio de cuadros con probabilidad 0,30, que son las técnicas de regularización cuya elección se justifica en la sección 14.6— obtuvo:

> Exactitud independiente del sujeto: **81,7 % ± 7,9 %** (media ± desvío entre las 10 particiones).

La exactitud calculada sobre las 2862 predicciones agrupadas —cada secuencia predicha una vez por un modelo que nunca vio a esa persona— es de 81,8 %, prácticamente igual a la media de las particiones. La ejecución completa tardó 53 minutos.

**Qué queda afuera de esa cifra.** Las 2862 secuencias son las que superan el filtrado por detección de manos (sección 9.10): los otros 338 videos de LSA64 (10,6 %) no llegan a la entrada del clasificador porque MediaPipe no detecta manos en suficientes cuadros. El 81,7 % mide, por lo tanto, el modelo sobre las secuencias que el detector le entrega, y no el sistema completo. Los 2342 aciertos del LOSO sobre los 3200 videos del conjunto dan **73,2 %**, que es la cifra que corresponde si los videos descartados se cuentan como error, y la que hay que usar al comparar con un trabajo que clasifique los 3200 videos sin descartar ninguno (sección 14.7). Las dos se informan juntas en este capítulo: la primera mide el clasificador, la segunda la cadena detector más clasificador. La @tab:loso detalla cada partición y la @fig:loso-sujeto la representa gráficamente.

Tabla: Resultados por partición de la validación leave-one-subject-out. {#tab:loso}

| Persona de prueba | Persona de validación | Secuencias de entrenamiento | Secuencias de prueba | Mejor época | Exactitud |
|---|---|---|---|---|---|
| S01 | S02 | 2270 | 286 | 27 | 86,4 % |
| S02 | S03 | 2274 | 306 | 30 | 84,0 % |
| S03 | S04 | 2283 | 282 | 19 | 66,7 % |
| S04 | S05 | 2309 | 297 | 25 | 87,2 % |
| S05 | S06 | 2310 | 256 | 16 | 88,3 % |
| S06 | S07 | 2262 | 296 | 19 | 78,7 % |
| S07 | S08 | 2297 | 304 | 18 | 91,8 % |
| S08 | S09 | 2297 | 261 | 26 | 70,5 % |
| S09 | S10 | 2288 | 304 | 43 | 82,6 % |
| S10 | S01 | 2306 | 270 | 19 | 80,7 % |
| **Media ± desvío** | | | | | **81,7 % ± 7,9 %** |

![Exactitud por persona en la validación leave-one-subject-out. La línea indica la media y la banda, un desvío. En rojo, las personas por debajo de la media menos un desvío.](figuras/fig_loso_por_sujeto.png){ancho=14.5 #fig:loso-sujeto}

**Variación entre personas.** Entre la persona con mejor resultado (S07, 91,8 %) y la de peor resultado (S03, 66,7 %) hay 25 puntos. Las únicas dos personas por debajo de la media menos un desvío son S03 y S08, las mismas dos en las que el modelo ya fallaba antes de la regularización. S03 queda además 0,9 puntos por debajo del límite que la regla habitual de 1,5 veces el rango intercuartílico fija en 67,6 %, de modo que califica como valor atípico; no se la descarta, porque la causa está identificada —es una de las dos personas con peor detección de manos del conjunto (sección 14.5)— y excluirla sería ocultar justamente el caso que interesa. La variación es, por lo tanto, una propiedad del problema: el modelo funciona bien para la mayoría de las personas y notablemente peor para dos de ellas. Un número único, obtenido con un reparto que dejara a esas dos personas en el entrenamiento, habría ocultado este comportamiento.

**A qué ejecución corresponde cada análisis.** Todos los análisis de este capítulo —el error por clase (sección 14.4), la asociación con la calidad de la detección (sección 14.5) y la comparación con la línea base no neuronal (sección 14.7)— corresponden a esta configuración definitiva. La única excepción son los experimentos de la sección 14.6, que por su naturaleza comparan la configuración definitiva con la de referencia, sin regularización, que obtenía 79,8 % ± 8,9 %: esa sección aclara en cada caso qué se compara con qué.

## 14.3 Curva de entrenamiento y sobreajuste

La @fig:curva muestra la evolución del entrenamiento del modelo servido (reparto único, semilla 42, ya con la configuración definitiva de la sección 14.6.3). La pérdida de entrenamiento desciende de forma sostenida, de 2,73 en la primera época a 0,12 en la última, mientras que la exactitud de validación alcanza su mejor valor en la época 19 (84,0 %) y después oscila alrededor del 80 %, sin volver a superarlo, hasta que la detención temprana corta el entrenamiento en la época 27.

![Pérdida de entrenamiento y exactitud de validación por época del modelo servido. La línea punteada marca la mejor época, cuyos pesos se conservan.](figuras/fig_curva_entrenamiento.png){ancho=14 #fig:curva}

Es el patrón típico del sobreajuste (sección 2.3): a partir de cierto punto, el modelo sigue aprendiendo particularidades del conjunto de entrenamiento que no generalizan a la persona de validación. La detención temprana evita que el modelo empeore, pero no resuelve la causa. La brecha persiste incluso con la regularización adoptada —una pérdida de entrenamiento de 0,12 contra un 80 % de validación—, de modo que atacarla fue una mejora y no una solución: la sección 14.6 presenta las técnicas evaluadas, cuánto aportó cada una y por qué el margen que queda está en las características antes que en el clasificador.

El modelo servido obtuvo una exactitud de prueba de **83,95 %** sobre las personas S01 y S02, coherente con el resultado LOSO de esas dos personas (86,4 % y 84,0 %). El modelo anterior, sin regularización, obtenía 81,25 % sobre el mismo reparto.

## 14.4 Análisis por clase

La exactitud no es pareja entre las 64 señas. La @fig:por-clase ordena las clases según su exactitud en las predicciones agrupadas del LOSO. La mediana es 84,0 %; 40 clases alcanzan o superan el 80 % y 20 alcanzan o superan el 90 %, con tres reconocidas sin errores (Verde, Dulce de leche y Dónde). En el otro extremo, 5 clases quedan por debajo del 60 %.

![Exactitud por clase en las predicciones agrupadas del LOSO, ordenada de menor a mayor. En rojo, las clases por debajo de 60 %; en naranja, entre 60 % y 80 %. La línea punteada indica la exactitud global.](figuras/fig_accuracy_por_clase.png){ancho=13.5 #fig:por-clase}

Las clases con peor desempeño son Burlarse (37,0 %), Paciencia (45,5 %), Aprender (56,0 %), Opaco (58,0 %) y Fideos (58,0 %). Dos de ellas están entre las que más secuencias perdieron por falta de detección (sección 9.10): Paciencia conserva 22 de sus 50 videos y Burlarse, 27, así que están subrepresentadas en el entrenamiento. Las otras tres conservan sus 50: ahí el problema no son los datos sino la confusión con otra seña (sección 14.4.2).

### 14.4.1 Señas de una y dos manos

Las 42 señas de una mano alcanzan una exactitud de 83,2 % y las 22 señas bimanuales, de 79,4 %. La diferencia es esperable: en una seña bimanual hay dos manos que detectar en cada cuadro, y la probabilidad de perder alguna es mayor. De los 520 errores del LOSO, 160 confunden una seña de una mano con una de dos o viceversa.

### 14.4.2 Matriz de confusión

La @fig:confusion presenta la matriz de confusión de las 2862 predicciones agrupadas, normalizada por fila. La diagonal concentra la mayor parte de las predicciones; los errores se reparten de forma dispersa, con algunos pares que destacan.

![Matriz de confusión de las predicciones agrupadas del LOSO, normalizada por fila. Los números de los ejes corresponden a la numeración de LSA64 (ver el Anexo A).](figuras/fig_matriz_confusion.png){ancho=13.5 #fig:confusion}

La @tab:confusiones enumera los pares más confundidos.

Tabla: Pares de señas más confundidos en el LOSO. {#tab:confusiones}

| Seña real | Predicha como | Casos | Secuencias de la seña real |
|---|---|---|---|
| Aprender | Caramelo | 11 | 50 |
| Amarillo | Bañarse | 8 | 50 |
| Uruguay | Leche | 7 | 50 |
| Ninguno | Chicle | 7 | 50 |
| Ayudar | Agradecer | 7 | 47 |
| Opaco | Brillante | 6 | 50 |
| Opaco | Apagar | 6 | 50 |
| Colores | Aprender | 6 | 47 |
| Rosa | Argentina | 6 | 48 |
| Enemigo | Perfume | 6 | 40 |
| Hijo | Mujer | 6 | 44 |
| Lejos | Copiar | 6 | 50 |

Ningún par concentra una porción importante del error: el más frecuente, Aprender predicha como Caramelo, son 11 casos sobre 50 secuencias, y la confusión es simétrica, porque Caramelo se predice como Aprender en 6 de sus 46. Los doce pares de la tabla explican 82 de los 520 errores (el 16 %), que se reparten entre 240 pares distintos, 198 de ellos con tres casos o menos: el error no está concentrado en unas pocas parejas parecidas sino repartido en una cola larga de confusiones ocasionales. Según el análisis del modelo servido, las confusiones se concentran en señas que comparten configuración manual y difieren principalmente en la **ubicación**, precisamente el parámetro que la normalización respecto de la muñeca descarta (sección 9.6). [[PENDIENTE: verificar con los videos de LSA64, par por par, si las señas más confundidas comparten configuración y difieren en ubicación, e ilustrarlo con una figura.]]

## 14.5 Detección de manos y desempeño

La sección 9.10 mostró que la proporción de cuadros con manos detectadas varía entre personas. La @fig:retencion relaciona esa retención con la exactitud LOSO de cada persona.

![Relación entre la retención de cuadros con manos detectadas y la exactitud LOSO por persona.](figuras/fig_retencion_vs_accuracy.png){ancho=12.5 #fig:retencion}

La correlación es de **0,62**: las personas con peor detección tienden a obtener peor exactitud, y las dos personas con peor resultado, S03 y S08, son también las dos con peor retención (63,5 % y 58,5 %). Con 10 personas, la correlación es sugestiva pero no concluyente. La interpretación es consistente con el diseño del sistema: el clasificador sólo ve lo que MediaPipe detecta, y una persona cuyas manos se pierden en un tercio de los cuadros le entrega al modelo secuencias incompletas.

## 14.6 Experimentos de mejora

### 14.6.1 Hipótesis descartada: preservar la grilla temporal

**Hipótesis.** Al descartar los cuadros sin manos, la secuencia se comprime de forma irregular: un video de 44 cuadros muestreados puede quedar en 18. Se sospechaba que ese "salto" en el tiempo, y no sólo la pérdida de información, perjudicaba al modelo. Si así fuera, conservar los cuadros vacíos —con sus vectores en cero, manteniendo el ritmo original de la seña— debería mejorar el desempeño, especialmente en las personas con peor detección.

**Resultado.** La hipótesis resultó falsa. La @tab:grilla y la @fig:grilla comparan ambas representaciones con el mismo protocolo LOSO y el mismo caché.

Tabla: Comparación entre filtrar los cuadros sin manos y conservar la grilla temporal completa. {#tab:grilla}

| Persona | Retención | Cuadros filtrados | Grilla completa | Diferencia |
|---|---|---|---|---|
| S01 | 75,7 % | 86,4 % | 79,4 % | −7,0 |
| S02 | 73,7 % | 75,5 % | 72,9 % | −2,6 |
| S03 | 63,5 % | 63,1 % | 62,8 % | −0,4 |
| S04 | 68,3 % | 82,2 % | 80,1 % | −2,0 |
| S05 | 65,5 % | 87,1 % | 74,6 % | −12,5 |
| S06 | 73,7 % | 80,7 % | 75,7 % | −5,1 |
| S07 | 73,2 % | 89,5 % | 82,2 % | −7,2 |
| S08 | 58,5 % | 66,3 % | 72,8 % | +6,5 |
| S09 | 74,6 % | 85,5 % | 85,9 % | +0,3 |
| S10 | 69,7 % | 81,9 % | 78,9 % | −3,0 |
| **Media** | | **79,8 %** | **76,5 %** | **−3,3** |
| **Desvío** | | **8,9 %** | **6,4 %** | |

![Exactitud por persona con los cuadros sin manos filtrados (representación oficial) y con la grilla temporal completa.](figuras/fig_filtrado_vs_grilla.png){ancho=14.5 #fig:grilla}

Ocho de las diez personas empeoraron. El desvío baja, pero nivelando hacia abajo: el máximo cae de 89,5 % a 85,9 % mientras el mínimo se mantiene alrededor del 63 %. La correlación entre retención y exactitud apenas cambia (de 0,68 a 0,60, las dos medidas sobre la configuración de referencia que esta comparación enfrenta), lo que indica que rellenar con ceros no desacopla el desempeño de la calidad de la detección, que era el objetivo.

**Interpretación.** Lo que perjudica al modelo es que esos cuadros falten, y rellenarlos con ceros no lo compensa. Un vector en cero conserva la posición temporal pero no aporta información, y obliga a la red a dedicar capacidad a ignorar un tercio de su entrada; con un modelo que ya sobreajusta, el balance es negativo. La BiLSTM tolera la compresión irregular del tiempo mejor de lo que se suponía. Sólo la persona S08, la de peor retención, mejoró notablemente (+6,5), pero S05, con 65,5 % de retención, empeoró 12,5 puntos, de modo que no hay un patrón. **La representación con cuadros filtrados se mantiene como oficial**, y un relleno de los huecos sólo debería volver a evaluarse con un mecanismo distinto, como la interpolación o una máscara explícita.

### 14.6.2 Regularización y representación con ubicación

Para evaluar rápidamente las técnicas contra el sobreajuste se utilizó la evaluación parcial sobre las dos personas más difíciles, S03 y S08 (sección 10.6.1). La @fig:screening resume los resultados.

![Exactitud media sobre las personas S03 y S08 para la configuración de referencia y tres variantes.](figuras/fig_screening.png){ancho=12.5 #fig:screening}

- **Configuración de referencia**: 64,70 %.
- **Dropout 0,4** (en lugar de 0,2): 66,56 %, una mejora de 1,9 puntos, presente en las dos personas.
- **Descarte aleatorio de cuadros con probabilidad 0,30**: 66,38 %, una mejora de 1,7 puntos, también en las dos personas. Es la técnica que simula directamente a una persona con mala detección, el caso en que el modelo falla.
- **Representación v2 con la ubicación de la muñeca**: 64,26 %, sin mejora sobre estas dos personas. El LOSO completo, hecho después, cambió esta lectura (sección 14.6.4).

Estos resultados deben leerse con cautela: son dos particiones de diez y las diferencias son pequeñas. Indican qué variantes vale la pena confirmar, no que mejoren el modelo.

### 14.6.3 Confirmación con el LOSO completo: la regularización mejora

La combinación de las dos variantes prometedoras —dropout 0,4 y descarte aleatorio de cuadros con probabilidad 0,30— se evaluó con el protocolo completo de diez particiones, sobre el mismo caché y con la misma semilla.

> Exactitud independiente del sujeto con regularización: **81,7 % ± 7,9 %**, contra 79,8 % ± 8,9 % de la configuración de referencia.

Tabla: Efecto de la regularización (dropout 0,4 y descarte de cuadros 0,30) por persona, con el protocolo LOSO completo. {#tab:regularizacion}

| Persona de prueba | Referencia | Con regularización | Diferencia |
|---|---|---|---|
| S01 | 86,4 % | 86,4 % | 0,0 |
| S02 | 75,5 % | 84,0 % | +8,5 |
| S03 | 63,1 % | 66,7 % | +3,5 |
| S04 | 82,2 % | 87,2 % | +5,1 |
| S05 | 87,1 % | 88,3 % | +1,2 |
| S06 | 80,7 % | 78,7 % | −2,0 |
| S07 | 89,5 % | 91,8 % | +2,3 |
| S08 | 66,3 % | 70,5 % | +4,2 |
| S09 | 85,5 % | 82,6 % | −3,0 |
| S10 | 81,9 % | 80,7 % | −1,1 |
| **Media ± desvío** | **79,8 % ± 8,9 %** | **81,7 % ± 7,9 %** | **+1,9** |

La mejora es de 1,9 puntos y, a diferencia del experimento de la grilla temporal (sección 14.6.1), **no se consigue nivelando hacia abajo**: el mínimo sube de 63,1 % a 66,7 %, el máximo de 89,5 % a 91,8 % y el desvío baja de 8,9 a 7,9. Las dos personas más difíciles, S03 y S08, mejoran 3,5 y 4,2 puntos, que era el objetivo declarado al elegir estas técnicas.

Con el mismo par de pruebas pareadas que en la sección 14.7.1: Wilcoxon sobre las diez personas da p = 0,13 —con diez observaciones y seis mejoras contra tres empeoramientos, no alcanza—, y McNemar sobre las 2862 predicciones da **p = 0,004**: de las 346 secuencias en que las dos configuraciones difieren, la regularizada acierta 200 y la de referencia 146. La evidencia a nivel de muestra es más fuerte que la de la línea base no neuronal (p = 0,04), y en la dirección esperada.

La interpretación es coherente con el diagnóstico de la sección 14.3: el modelo sobreajustaba, y las dos técnicas atacan eso. El descarte aleatorio de cuadros, además, simula durante el entrenamiento exactamente la situación que el sistema sufre en la práctica —una persona cuyas manos se detectan mal (sección 14.5)—, lo que explica que las mayores ganancias caigan en las personas con peor retención.

**El modelo servido se reentrenó con esta configuración.** Sobre el reparto único de referencia obtiene 83,95 % de exactitud de prueba, frente al 81,25 % anterior; ese número arrastra la variabilidad del reparto único (sección 14.1) y se informa sólo por continuidad con el modelo anterior: el resultado defendible es el LOSO.

**Esta es la configuración definitiva del trabajo.** Se adopta como tal por tres razones: está medida con el mismo protocolo que la de referencia, mejora tanto la media como la dispersión, y es la que ya sirve el sistema. En consecuencia, el resultado principal que informa la tesina es el 81,7 % ± 7,9 % de la sección 14.2, y la configuración de referencia queda documentada en este capítulo como el punto de partida contra el cual se midieron las mejoras.

### 14.6.4 La representación con ubicación (v2) en el LOSO completo

La evaluación parcial de la sección 14.6.2 sólo miraba a S03 y S08, que fallan sobre todo por la detección de las manos. Con el LOSO completo y la configuración definitiva, v2 sí mejora: **83,4 % ± 7,2 %**, contra 81,0 % ± 6,1 % de v1, con mejora en ocho de las diez personas (McNemar p < 0,001; Wilcoxon p = 0,08). Ambas ejecuciones se hicieron en un segundo equipo, con GPU, y por la regla de la sección 10.4 se comparan entre sí y no con el 81,7 % de la sección 14.2. Con v2, además, la ventaja de la red sobre un bosque aleatorio con el mismo resumen es de 2,8 puntos, también consistente por persona (Wilcoxon p = 0,008), medida entre dos ejecuciones de ese segundo equipo. En ese mismo equipo, agregar ruido gaussiano y cambio de escala temporal empeoró ambas representaciones.

**v2 no se adoptó como resultado principal** por dos razones: el backend genera vectores v1 y rechaza un modelo v2 (sección 9.6), y v2 mide la posición de la muñeca respecto del encuadre, que en LSA64 es fijo pero con una cámara web cambia de persona a persona. Queda como la mejora con más respaldo para continuar el trabajo, idealmente con la ubicación expresada respecto del cuerpo. Los reportes son `ml/reports/loso_ref_gpu.json`, `loso_v2_gpu.json`, `comparacion_v2_v1.json` y `comparacion_v2_rf2.json`.

### 14.6.5 La nueva extracción (modo de video, umbral 0,4) en el LOSO completo

El barrido de la sección 9.10 mostró que el modo de video y un umbral de 0,4 recuperan 241 de los 338 videos descartados y llevan el conjunto utilizable de 2862 a 3102 secuencias. Eso es una mejora de la **retención**, no todavía de la **exactitud**: un umbral más bajo admite detecciones más débiles y el seguimiento temporal puede seguir informando una mano cuya geometría ya se degradó, de modo que las secuencias recuperadas podrían agregar ruido en lugar de información. La pregunta —si el modelo acierta más con el caché de 3102 secuencias que con el de 2862— se responde con una validación LOSO completa sobre el caché nuevo, con la configuración definitiva y en el mismo equipo, para que la comparación valga por la regla de la sección 10.4.

[[PENDIENTE (tarea M5 del plan): correr el LOSO completo sobre el caché de la nueva extracción (modo de video, umbral 0,4; 3102 secuencias) con la configuración definitiva, y completar acá la exactitud media ± desvío, la tabla por persona y la comparación pareada contra el 81,7 % ± 7,9 % de la sección 14.2. Hay que informar además la exactitud sobre los 3200 videos del conjunto, que con 98 descartados en lugar de 338 ya no es la misma proporción (sección 14.2).]]

## 14.7 Comparación con los antecedentes

La @tab:antecedentes del Capítulo 5 ubica el resultado propio respecto de la literatura. En el mismo protocolo —independiente del sujeto—, el 81,7 % queda **a la par** del 80,22 % de Marais et al. (2022a), que es el antecedente que comparte el enfoque de este trabajo —landmarks de MediaPipe y una red recurrente—; por encima del 74,22 % que el mismo grupo había obtenido partiendo de la imagen (Marais et al., 2022b); y claramente por debajo del 98,53 % de Akdag y Baykan (2024), obtenido con un modelo convolucional 3D sobre el video completo. El 99,4 % de Mindlin (2021) corresponde a un protocolo dependiente del sujeto y no es comparable.

La comparación tiene un límite que conviene explicitar, además del protocolo. Ninguno de esos trabajos informa cuántos videos descarta su extracción de características, mientras que acá el 81,7 % se mide sobre 2862 de los 3200 videos de LSA64 (sección 9.10). Contando los descartados como error, la cifra propia es **73,2 %** (sección 14.2), y es la que habría que enfrentar a un resultado medido sobre el conjunto completo. Con la cifra conservadora, el resultado propio queda por debajo del 80,22 % de Marais et al. (2022a) y no a la par; el documento informa las dos porque no hay forma de saber qué filtrado aplicaron los antecedentes.

### 14.7.1 Línea base no neuronal

Para justificar el uso de una red recurrente es necesario compararla con un modelo más simple. La comparación es contra la configuración definitiva de la red (sección 14.2), la del modelo servido. La línea base es un bosque aleatorio (sección 2.6) de 500 árboles entrenado sobre un resumen de cada secuencia —media, desvío, mínimo y máximo de cada característica, lo que convierte una secuencia de largo variable en un vector fijo de 552 valores—, evaluado con el mismo protocolo LOSO, sobre el mismo caché y con las mismas diez particiones. El bosque se entrena con las mismas ocho personas que la red: la persona de validación queda afuera aunque el bosque no la necesite, porque entrenarlo con nueve mediría el tamaño del conjunto y no el modelo.

El resumen estadístico descarta el orden temporal por construcción: dos secuencias con los mismos cuadros en distinto orden producen el mismo vector. Esa es exactamente la propiedad que la comparación busca medir.

Tabla: Comparación pareada entre la BiLSTM y la línea base de bosque aleatorio, por persona. {#tab:baseline}

| Persona de prueba | BiLSTM | Bosque aleatorio | Diferencia |
|---|---|---|---|
| S01 | 86,4 % | 85,7 % | +0,7 |
| S02 | 84,0 % | 77,8 % | +6,2 |
| S03 | 66,7 % | 63,1 % | +3,5 |
| S04 | 87,2 % | 81,1 % | +6,1 |
| S05 | 88,3 % | 82,8 % | +5,5 |
| S06 | 78,7 % | 74,0 % | +4,7 |
| S07 | 91,8 % | 86,8 % | +4,9 |
| S08 | 70,5 % | 72,4 % | −1,9 |
| S09 | 82,6 % | 84,5 % | −2,0 |
| S10 | 80,7 % | 73,7 % | +7,0 |
| **Media ± desvío** | **81,7 % ± 7,9 %** | **78,2 % ± 7,5 %** | **+3,5** |

![Exactitud por persona de la BiLSTM y de la línea base de bosque aleatorio (izquierda) y diferencia entre ambas (derecha). En naranja, las dos personas en que el bosque supera a la red.](figuras/fig_baseline_rf.png){ancho=15 #fig:baseline}

**La diferencia es de 3,5 puntos** (@fig:baseline). La BiLSTM gana en ocho de las diez personas y el bosque en dos. Como ambos modelos se evaluaron sobre las mismas particiones y las mismas 2862 secuencias, la comparación correcta es pareada, y se informan dos pruebas que responden preguntas distintas:

- **Wilcoxon pareado sobre las diez personas**: p = 0,02. A nivel de persona la diferencia es consistente: la red gana en ocho de las diez, y en las dos en que pierde lo hace por menos de dos puntos, con una dispersión de ±3,3 puntos entre personas.
- **McNemar sobre las 2862 predicciones agrupadas**: p < 0,001. Los dos modelos aciertan juntos en 2044 secuencias y fallan juntos en 322; de las 496 en que difieren, la BiLSTM acierta 298 y el bosque 198.

Los dos modelos producen **la misma predicción en el 76,2 % de las secuencias**. Por clase, la BiLSTM es mejor en 33, el bosque en 24 y empatan en 7.

**Interpretación.** Con esta representación, el orden temporal aporta poco. Un modelo tabular que sólo conoce la distribución de cada característica a lo largo de la seña —sin saber en qué orden ocurrieron los cuadros— alcanza el 95,7 % del desempeño de la red recurrente. Esto no invalida la elección de la BiLSTM, pero obliga a matizarla: la mayor parte de la información discriminante de LSA64, tal como la representa este sistema, está en *qué configuraciones de mano aparecen y en qué rango se mueven*, no en *en qué orden*.

### 14.7.2 Una explicación intuitiva que la medición no sostiene

Mirando las clases donde cada modelo gana aparece un patrón aparente. La BiLSTM aventaja al bosque sobre todo en Apagar (+42 puntos), Aceptar (+40), Aparecer (+36), Copiar (+32) y Atrapar (+18), que se leen como señas de trayectoria; el bosque gana en Opaco (−20), Comida (−20), Asado (−16), Fideos (−14) y Música (−12), que se leen como señas de una configuración más sostenida. La explicación se ofrece sola: el bosque pierde donde el recorrido *es* el significado.

Esa lectura es falsa, o al menos no se puede sostener con los datos. Para comprobarla se midió, sobre las mismas 2862 secuencias, cuánto se mueve cada seña, y se correlacionó con la ventaja de la red clase por clase. Se usaron dos definiciones de movimiento, porque el desplazamiento no lo es todo:

- **Recorrido de la muñeca**: la suma de los desplazamientos entre cuadros consecutivos, tomada de la representación v2, que es la única que conserva dónde está la mano (sección 9.6). Correlación con la ventaja de la BiLSTM: r = -0,21 (p = 0,09).
- **Cambio de configuración**: el cambio medio entre cuadros consecutivos del bloque de landmarks normalizados, es decir cuánto se deforma la mano aunque no se traslade. Correlación: r = -0,08 (p = 0,54).

Ninguna de las dos es significativa, y las dos apuntan en la dirección **contraria** a la esperada. Separando las clases en tercios por recorrido, el tercio que más se mueve muestra una ventaja media de +1,2 puntos para la red y el que menos se mueve, de +3,9 (Mann-Whitney en la dirección de la hipótesis: p = 0,87). Dos de las señas en que el bosque gana, Música y Asado, están entre las ocho de mayor recorrido, que es lo contrario de lo que la intuición predice.

La conclusión es que las diez señas citadas más arriba son los extremos de una distribución ruidosa, y que la narrativa de "trayectoria contra configuración" se construyó sobre ellas después de verlas. La pequeña ventaja de la BiLSTM existe, pero **no se explica por cuánto se mueve la seña**, y con los datos disponibles queda sin explicar.

Vale aclarar una limitación de la medición: el recorrido está en coordenadas del encuadre y no del cuerpo, y proviene de un caché distinto (v2) del que entrenó a los modelos (v1). Sobre el mismo dataset y las mismas clases alcanza para ordenar las señas de menos a más movimiento, que es lo que la correlación necesita, pero no es una medida fonológica de movimiento. El análisis se reproduce con `python ml/analizar_movimiento.py` y el reporte queda en `ml/reports/movimiento_por_clase.json`.

[[PENDIENTE (tarea M4 del plan): mirar los videos de los pares más confundidos sigue siendo útil, pero ya no para confirmar esta hipótesis —que quedó descartada— sino para describir en qué se parecen las señas que el sistema confunde.]]

La consecuencia práctica es que **el margen de mejora no está en hacer la red más grande**. Si una representación que ignora el tiempo llega a 78,2 %, el techo de este enfoque lo pone la calidad de las características —la detección de las manos (sección 14.5) y la ubicación descartada por la normalización (sección 9.6)—, no la capacidad del clasificador.

El experimento se reproduce con `python ml/baseline_rf.py` y la comparación con `python ml/comparar_modelos.py`; los reportes quedan en `ml/reports/baseline_rf_loso.json` y `ml/reports/comparacion_bilstm_rf.json`.

## 14.8 Desempeño en tiempo real

### 14.8.1 Latencia

La latencia se midió reproduciendo contra el servicio clips grabados de antemano, con una herramienta que replica la frecuencia de envío del cliente, su salteo de cuadros y su límite de dos cuadros sin respuesta. Reproducir un clip, en lugar de hacer la seña en cada corrida, es lo que vuelve comparables las mediciones: todas reciben los mismos datos. Las magnitudes son las del panel de rendimiento del cliente: el viaje completo de un cuadro, el cómputo que el backend informa en cada respuesta, y la diferencia entre ambos promedios, que incluye la red y la codificación.

Tabla: Latencia por cuadro, promedio de cuatro clips de una seña cada uno. {#tab:latencia}

| Escenario | Cuadros por segundo | Total | Servidor | Red |
|---|---|---|---|---|
| Servidor local (mismo equipo) | 8 | 30,7 ms | 28,6 ms | 2,1 ms |
| Servidor local (mismo equipo) | 15 | 28,1 ms | 26,3 ms | 1,8 ms |

La @tab:latencia muestra que **el costo es casi todo cómputo**: la red y la codificación aportan unos 2 ms sobre más de 28. La cifra por clip va de 26,6 a 34,6 ms, y la variación no es ruido: el modelo sólo corre en los cuadros con manos, así que un clip con la seña más larga gasta más por cuadro. En los dos casos la latencia queda muy por debajo del intervalo entre envíos —125 ms a 8 cuadros por segundo—, de modo que el sistema no acumula atraso.

[[PENDIENTE: completar la tabla con los escenarios "en la red local" y "desplegado", que requieren un segundo dispositivo y el servicio publicado (sección 13.4). Se miden con el mismo comando, cambiando la dirección del backend.]]

### 14.8.2 Brecha entre el entrenamiento y el uso en tiempo real

La exactitud del LOSO mide la capacidad del modelo para clasificar una seña completa, recortada de antemano, grabada en condiciones de laboratorio. El uso en la aplicación difiere de esa situación en tres aspectos, que constituyen la principal limitación conocida del sistema:

1. **Frecuencia de muestreo.** El modelo se entrenó con secuencias a 30 cuadros por segundo (sección 9.2). El cliente envía, por defecto, 8 cuadros por segundo. Una seña de un segundo ocupa 30 cuadros en el entrenamiento y 8 en la aplicación: el modelo la ve "acelerada" casi cuatro veces.
2. **Segmentación.** En el entrenamiento, cada secuencia es exactamente una seña, de principio a fin. En la aplicación no se sabe dónde empieza y termina una seña: la sesión clasifica, por omisión, una ventana deslizante de los últimos 8 cuadros con manos detectadas (sección 11.5), que puede contener el final de una seña, el comienzo de otra o una transición.
3. **Condiciones de captura.** LSA64 se grabó con fondo blanco, ropa negra, guantes de color e iluminación controlada. Una cámara web doméstica captura escenas más variadas.

Ninguno de estos aspectos se refleja en la cifra del LOSO, y es esperable que el desempeño percibido en la aplicación sea menor. Para reducir esta brecha se prevén dos acciones: (a) alinear la frecuencia, enviando a 15 cuadros por segundo o volviendo a entrenar con un muestreo equivalente al del cliente; y (b) reemplazar la ventana fija por una segmentación según la presencia de las manos, que acumule la seña completa y la clasifique al bajar las manos.

Las dos están implementadas y se eligen desde el panel de opciones del cliente (sección 11.5); la (a), sin reentrenar: con la seña completa, el servidor la remuestrea a la frecuencia del entrenamiento, así una seña de un segundo llega al modelo con 31 muestras y no con 9.

Las tres variantes se midieron con el procedimiento de la sección 14.8.1, sobre cuatro clips de una seña cada uno —Verde, Rojo, Agua y Dónde, entre las que el modelo reconoce mejor— ejecutados por uno de los autores. Como las tres reciben los mismos cuadros, la comparación aísla el efecto de la segmentación: una diferencia no se puede atribuir a que una seña haya salido mejor que otra.

Tabla: Las tres variantes de segmentación sobre los mismos cuatro clips. {#tab:modos-vivo}

| Variante | Cuadros por segundo | Latencia total | Señas acertadas |
|---|---|---|---|
| Ventana deslizante | 8 | 30,7 ms | 4 de 4 |
| Ventana deslizante | 15 | 28,1 ms | 4 de 4 |
| Seña completa | 8 | 25,5 ms | 1 de 4 |
| Seña completa | 15 | 24,3 ms | 1 de 4 |
| Seña completa, frecuencia alineada | 8 | 24,9 ms | 1 de 4 |
| Seña completa, frecuencia alineada | 15 | 24,4 ms | 1 de 4 |

El resultado de la @tab:modos-vivo es contrario a lo previsto: **la ventana deslizante acertó las ocho veces y la segmentación por seña sólo dos**, las dos de la misma seña. Alinear la frecuencia no cambió ningún acierto. Las dos acciones previstas para reducir la brecha no la redujeron en esta prueba.

Hay dos agravantes. Los errores son **confiados y sistemáticos** —"Aceptar" para Agua con 99 % de confianza, "Fideos" para Rojo con hasta 94 %—, y un error confiado es peor que una negativa, porque el cliente lo acumula en el texto sin señal de duda. Y el remuestreo, lejos de corregirlos, **subió la confianza de la respuesta equivocada**: Rojo pasó de 83 % a 94 %, lo esperable si el problema no es la frecuencia sino qué tramo de video se clasifica.

La causa se identificó con un segundo experimento sobre los mismos clips. Se repitió la medición recortando cada seña a su **núcleo** —quitando el 20 % inicial y el 20 % final del tramo con manos a la vista— y conservando el final del clip, con las manos ya bajas, que es lo que dispara el cierre. Con ese recorte la segmentación por seña pasó de 2 a **13 aciertos sobre 16**: Verde y Dónde con 100 % de confianza, Agua con 95 %, y sólo Rojo siguió fallando. El problema, entonces, no es clasificar la seña completa, sino **dónde la segmentación decide que la seña empieza y termina**: acumular desde que las manos aparecen hasta que bajan incorpora el movimiento de subir y bajar los brazos, que los videos de LSA64, recortados a la seña, no tienen. El recorte usó información que el sistema en vivo no posee —dónde estaba el núcleo—, de modo que no es una solución sino un diagnóstico: señala que la línea a seguir es un criterio de corte que descarte los extremos del tramo con manos, y no reentrenar ni cambiar el modelo.

Una asimetría acota la comparación: la ventana deslizante clasifica en cada cuadro y aplica el voto mayoritario de la sección 11.4.2, de modo que informa una seña recién cuando varias ventanas coinciden, mientras que la segmentación por seña decide una sola vez; parte de su ventaja puede venir de ahí. Y los números no autorizan a generalizar: son cuatro clases de sesenta y cuatro, una ejecución de cada una y una sola persona, ajena al conjunto de datos. Lo que sí sostienen es la decisión de ingeniería: **el modo por omisión sigue siendo la ventana deslizante**. Los reportes, con el detalle cuadro por cuadro, están en `ml/reports/tiempo_real_local_*.json` y `ml/reports/tiempo_real_nucleo_*.json`.

Medir la brecha de manera concluyente requiere probar el sistema con personas usuarias de LSA ajenas al conjunto de datos, una prueba que no forma parte de este trabajo (sección 1.5).

## 14.9 Discusión

Los resultados permiten extraer algunas conclusiones sobre el modelo y sobre el proceso.

**El protocolo de evaluación determina la cifra.** Con el mismo modelo y los mismos datos, Marais et al. (2022) pasan de 97 % a 74 % según se mezclen o no las personas entre entrenamiento y prueba (Capítulo 5). En este trabajo, un reparto único habría permitido informar 86 % eligiendo, sin malicia, la ejecución más favorable. La cifra que se informa, 81,7 % ± 7,9 %, es menor, pero es la que corresponde al uso real del sistema: reconocer a personas que el modelo nunca vio.

**La calidad de la detección es el principal factor limitante.** La exactitud por persona se asocia con la retención de cuadros, las clases con peor desempeño son en buena medida las que más datos perdieron, y las señas bimanuales, con dos manos que detectar, funcionan peor. El barrido de la sección 9.10 confirmó la primera mitad de esa hipótesis: bastó cambiar el modo de ejecución de MediaPipe y bajar el umbral para llevar la retención de 69,9 % a 89,5 % y recuperar 241 de los 338 videos descartados, de modo que la pérdida estaba en la configuración del detector y no en los videos. Lo que todavía no está medido es la segunda mitad —si esas secuencias recuperadas mejoran la exactitud— y es la medición que la sección 14.6.5 deja planteada. Hasta tenerla, la afirmación de que mejorar la detección tiene más potencial que modificar la red sigue siendo una hipótesis con respaldo indirecto, no un resultado.

**La ubicación es información que falta.** Las confusiones apuntan a señas que difieren en la ubicación, y la representación v1 descarta ese parámetro por diseño. La evaluación parcial de v2 no mostró mejora, pero el LOSO completo sí: 2,4 puntos más, en ocho de diez personas (sección 14.6.4). La representación de la ubicación respecto del encuadre es, de todos modos, una aproximación, y por eso v2 no reemplazó a v1 en el sistema.

**El orden temporal aporta menos de lo esperado.** La línea base de bosque aleatorio, que descarta el tiempo por construcción, queda a 3,5 puntos de la BiLSTM y alcanza el 95,7 % de su desempeño (sección 14.7.1). La ventaja de la red es estadísticamente detectable tanto a nivel de muestra como de persona, pero ambos modelos coinciden en tres de cada cuatro predicciones. El resultado reorienta dónde buscar mejoras: en las características, no en el clasificador. La variante v2 apunta en la misma dirección: al agregar la ubicación, lo que mejora es la representación. Tampoco se encontró en qué tipo de seña se concentra esa ventaja: ni el desplazamiento de la mano ni el cambio de configuración la explican.

**La explicación intuitiva de la ventaja de la red no se sostuvo.** La lectura intuitiva de por qué la red le gana al bosque —las señas de trayectoria— encajaba con los ejemplos y resultó no tener respaldo al medirla sobre las 64 clases. Es la misma clase de error que la hipótesis de la grilla temporal, y en los dos casos lo que lo evitó fue convertir la intuición en un número.

**La hipótesis de la grilla temporal resultó falsa.** Era razonable, y haberla evaluado con un protocolo riguroso evitó adoptar un cambio que empeoraba el modelo en 3,3 puntos, y dejó documentado por qué no conviene volver a proponerlo en su forma simple.

## 14.10 Síntesis

El modelo alcanza una exactitud independiente del sujeto de 81,7 % ± 7,9 % sobre las 64 señas de LSA64 —73,2 % si se cuentan como error los 338 videos que el detector descarta—, con una variación entre personas que está asociada con la calidad de la detección de las manos. Corresponde a la configuración definitiva, que mejoró en 1,9 puntos el 79,8 % ± 8,9 % de la de referencia y es la del modelo servido. Las confusiones se concentran en señas que comparten configuración. Una línea base de bosque aleatorio que ignora el orden temporal alcanza 78,2 % ± 7,5 %, a 3,5 puntos de la red: con esta representación el tiempo aporta menos de lo esperado, y el margen de mejora está en las características antes que en el clasificador. Preservar la grilla temporal con ceros empeora el modelo. Agregar la ubicación de la muñeca (v2) lo mejora en 2,4 puntos, pero el sistema todavía no la usa (sección 14.6.4). La principal limitación del sistema es la diferencia entre las condiciones del entrenamiento y las del uso en tiempo real, que este trabajo describe pero no llega a cuantificar.
