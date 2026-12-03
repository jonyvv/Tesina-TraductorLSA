# Capítulo 5 — Reconocimiento automático de lengua de señas: estado del arte

El reconocimiento automático de lengua de señas es un área activa de investigación que combina visión por computadora, aprendizaje automático y lingüística. Este capítulo delimita el problema que aborda la tesina dentro del área, describe los principales conjuntos de datos y revisa los antecedentes específicos sobre la LSA, con especial atención a los protocolos de evaluación con que se obtuvieron sus resultados.

## 5.1 Tareas del área

Koller (2020) distingue, en su revisión cuantitativa del estado del arte, tres tareas de dificultad creciente:

- **Reconocimiento de señas aisladas.** Cada video contiene una única seña, con un comienzo y un final definidos, y el objetivo es clasificarla dentro de un vocabulario cerrado. Es la tarea que aborda esta tesina.
- **Reconocimiento continuo.** El video contiene una frase completa y el sistema debe producir la secuencia de señas, sin conocer dónde termina una y empieza la siguiente. Agrega el problema de la segmentación y de las transiciones entre señas, que modifican su forma.
- **Traducción.** El sistema debe producir una oración gramatical en la lengua oral, lo que implica resolver las diferencias de orden y estructura entre ambas lenguas. Camgöz et al. (2018) formularon este problema como traducción automática neuronal de extremo a extremo.

La distinción importa para dimensionar correctamente el alcance del sistema: reconocer 64 señas aisladas es un problema útil y no trivial, pero está lejos de la traducción de la LSA.

## 5.2 Conjuntos de datos

El progreso del área depende de conjuntos de datos públicos, costosos de construir. La @tab:datasets resume los conjuntos más relevantes para este trabajo.

Tabla: Conjuntos de datos de lengua de señas relevantes para el trabajo. {#tab:datasets}

| Conjunto | Lengua | Tipo | Clases | Personas | Videos / imágenes | Referencia |
|---|---|---|---|---|---|---|
| LSA64 | Argentina | Señas aisladas | 64 | 10 | 3200 videos | Ronchetti et al. (2016b) |
| LSA16 | Argentina | Configuraciones manuales | 16 | 10 | 800 imágenes | Ronchetti et al. (2016a) |
| WLASL | Americana | Señas aisladas | 2000 | 119 | 21 083 videos | Li et al. (2020) |
| AUTSL | Turca | Señas aisladas | 226 | 43 | 38 336 videos | Sincan y Keles (2020) |

### 5.2.1 LSA64

**LSA64** fue desarrollado por el Instituto de Investigación en Informática LIDI de la Universidad Nacional de La Plata y constituye el primer conjunto de datos público de LSA orientado al aprendizaje automático (Ronchetti et al., 2016b). Contiene 3200 videos de 64 señas de uso cotidiano, realizadas por 10 personas no expertas, diestras, con 5 repeticiones de cada seña. Las grabaciones se hicieron en 1920 × 1080 píxeles a 60 cuadros por segundo, con fondo blanco, vestimenta negra y guantes de colores para facilitar el seguimiento de las manos. De las 64 señas, 42 se realizan con una mano y 22 con ambas. Una versión ampliada de su descripción fue publicada posteriormente por los mismos autores (Ronchetti et al., 2023). Se distribuye bajo una licencia Creative Commons de uso no comercial, compatible con un trabajo académico.

LSA64 es el conjunto utilizado para entrenar y evaluar el modelo de señas de esta tesina. Su tamaño es modesto para los estándares del aprendizaje profundo —50 videos por seña—, lo que favorece los enfoques basados en el esqueleto (sección 4.2.2).

### 5.2.2 LSA16

**LSA16**, del mismo grupo de investigación, contiene 800 imágenes de 16 configuraciones manuales de la LSA realizadas por 10 personas (Ronchetti et al., 2016a). Las configuraciones manuales son las formas básicas que adopta la mano y se relacionan con las letras del alfabeto manual, aunque no son lo mismo: 16 configuraciones no cubren el abecedario. Se menciona aquí porque es la alternativa pública más cercana para el reconocimiento de configuraciones estáticas, un alcance que quedó fuera de este trabajo (sección 9.8).

## 5.3 Antecedentes sobre LSA64

La @tab:antecedentes resume los antecedentes revisados sobre LSA64. La columna de protocolo es la más importante: como se explicó en la sección 2.4.3, una cifra de exactitud no puede interpretarse sin saber si las personas de la prueba estaban o no en el entrenamiento.

Tabla: Resultados publicados sobre LSA64 según el protocolo de evaluación. {#tab:antecedentes}

| Trabajo | Entrada | Modelo | Protocolo | Exactitud |
|---|---|---|---|---|
| Mindlin (2021) | Video RGB, 128 × 128, 16 cuadros | Red convolucional 3D | Dependiente del sujeto (5 particiones aleatorias) | 99,4 % |
| Marais et al. (2022b) | Video RGB | InceptionV3 + GRU | Dependiente del sujeto | 97,03 % |
| Marais et al. (2022b) | Video RGB | InceptionV3 + GRU | Independiente del sujeto | 74,22 % |
| Marais et al. (2022a) | Landmarks de MediaPipe Holistic | LSTM | Independiente del sujeto | 80,22 % |
| Akdag y Baykan (2024) | Video RGB y fusión de características | Red R3(2+1)D | Independiente del sujeto | 98,53 % |
| Esta tesina | Landmarks de MediaPipe (138 valores por cuadro) | BiLSTM | Independiente del sujeto (LOSO, 10 particiones) | 81,7 % ± 7,9 % (73,2 % sobre los 3200 videos) |

Las cifras de la @tab:antecedentes se tomaron de los trabajos publicados y no son estrictamente homogéneas. Ninguno de ellos informa cuántos videos descarta su extracción de características, mientras que el 81,7 % de esta tesina se mide sobre las 2862 secuencias de LSA64 que superan el filtrado por detección de manos (sección 9.10); contando como error los 338 videos descartados, la exactitud sobre los 3200 videos del conjunto es de 73,2 % (sección 14.2). Las dos cifras se informan juntas cada vez que el resultado propio se compara con la literatura.

### 5.3.1 Mindlin (2021)

La tesina de licenciatura de Mindlin (2021), dirigida por Franco Ronchetti en la Universidad Nacional de La Plata, entrenó modelos convolucionales 3D, convolucionales recurrentes y recurrentes sobre LSA64, con distintos preprocesamientos del video, y alcanzó un 99,4 % de exactitud con el mejor de ellos. Es el antecedente que se citó en el anteproyecto de este trabajo. Una parte de esos experimentos se publicó también como artículo (Mindlin et al., 2021).

Al revisar su metodología se constató un dato que el anteproyecto omitía: la evaluación se realizó con validación cruzada de 5 particiones armadas tomando videos al azar de cada clase, y el propio autor aclara que esa separación no es independiente del sujeto. Es decir, las personas de la prueba también estaban en el entrenamiento. El 99,4 % mide, por lo tanto, la capacidad de reconocer señas de personas conocidas, y no es comparable con el resultado de esta tesina, que mide el desempeño sobre personas nuevas. El mismo trabajo concluye que, bajo ese protocolo, LSA64 ya no plantea un desafío para los modelos actuales, y propone como trabajo futuro el uso de datos con condiciones de grabación más cercanas al mundo real.

### 5.3.2 Marais et al. (2022a, 2022b)

El grupo de Marais, en la Universidad de Rhodes, publicó en 2022 dos trabajos sobre LSA64 que, tomados juntos, constituyen el antecedente más cercano a esta tesina.

El primero (Marais et al., 2022b) es el más directamente relacionado con el problema de evaluación. Con una misma arquitectura —una red convolucional InceptionV3 para extraer características de cada cuadro seguida de una red recurrente GRU—, compararon ambos protocolos sobre LSA64: 97,03 % dependiente del sujeto frente a 74,22 % independiente del sujeto. La caída de más de 20 puntos mide el optimismo que introduce mezclar personas entre entrenamiento y prueba.

El segundo (Marais et al., 2022a) cambia la representación de entrada y es, de todos los antecedentes revisados, **el que comparte el enfoque de esta tesina**: estimar la pose con MediaPipe Holistic y clasificar la secuencia de landmarks con una LSTM, en lugar de procesar la imagen. Bajo evaluación independiente del sujeto sobre LSA64 obtuvieron 80,22 %. El salto respecto de su propio trabajo anterior —de 74,22 % a 80,22 %— no vino, por lo tanto, de un clasificador mejor, sino de dejar de mirar los píxeles para mirar la geometría de las manos, que es la misma decisión de diseño que la sección 4.2.2 justifica para este trabajo.

### 5.3.3 Akdag y Baykan (2024)

Akdag y Baykan (2024) reportaron 98,53 % de exactitud independiente del sujeto sobre LSA64, con una red convolucional 3D que combina bloques residuales y convoluciones espaciotemporales separadas, operando sobre el video completo y fusionando distintas características. Es el mejor resultado independiente del sujeto encontrado. El costo es un modelo convolucional 3D sobre el video completo, cuyo cómputo por cuadro es muy superior al de un clasificador sobre landmarks. Este proyecto se propuso, en cambio, un sistema que responda en tiempo real sobre la CPU de un equipo de uso corriente y que pueda publicarse sin costo de infraestructura (sección 13.4), lo que descarta ese tipo de arquitectura.

### 5.3.4 Posicionamiento del resultado propio

El resultado de esta tesina, 81,7 % ± 7,9 %, queda **a la par** del antecedente que comparte su enfoque: el 80,22 % de Marais et al. (2022a), también con landmarks de MediaPipe, también con una red recurrente y también con evaluación independiente del sujeto. La lectura correcta no es, entonces, que este trabajo mejore ese resultado, sino que lo **reproduce de forma independiente**: la diferencia de 1,5 puntos queda muy dentro del desvío entre personas de la propia medición (± 7,9), y los dos trabajos no comparten ni el filtrado de los videos ni las particiones, de modo que no son directamente comparables. Respecto del otro trabajo del mismo grupo, el que parte de la imagen (Marais et al., 2022b), el resultado propio está 7,5 puntos por encima, consistente con la ventaja que esos autores midieron al pasar a la representación basada en landmarks.

La distancia con Akdag y Baykan (2024) se explica principalmente por la representación de entrada: el modelo propio no ve la imagen, sino sólo la geometría de las manos que entrega MediaPipe, y pierde la información de los cuadros donde el detector falla (sección 14.5). A cambio, el modelo tiene 290 880 parámetros, se entrena en pocos minutos sobre CPU y permite la inferencia en tiempo real en un servidor modesto. Se priorizó el equilibrio entre exactitud y viabilidad para una aplicación web accesible.

Lo que distingue a este trabajo de los tres antecedentes no es, por lo tanto, la exactitud, sino la integración del modelo en una aplicación web publicada que funciona con la cámara del dispositivo (sección 5.5) y el detalle con que se informa la evaluación: el protocolo, el desvío entre personas, la proporción de videos que el detector descarta y los errores metodológicos corregidos en el camino.

## 5.4 Aplicaciones existentes

Fuera del ámbito académico hay aplicaciones de reconocimiento de señas, casi todas para la Lengua de Señas Americana y el alfabeto manual, y diccionarios para aprender LSA. En la revisión hecha para el anteproyecto no se encontraron aplicaciones web que reconozcan señas de la LSA en tiempo real con la cámara del dispositivo.

## 5.5 Brecha que aborda el trabajo

Los trabajos sobre LSA revisados reportan resultados de clasificación sobre videos pregrabados, muchas veces con protocolos dependientes del sujeto, y no integran el modelo en un sistema utilizable. Esta tesina aporta:

1. Un modelo para las 64 señas de LSA64 evaluado con un protocolo independiente del sujeto (LOSO), con análisis por persona y por clase.
2. La integración de ese modelo en una aplicación web en tiempo real que usa la cámara del dispositivo.
3. La documentación de los errores metodológicos que inflan los resultados y de cómo detectarlos.
