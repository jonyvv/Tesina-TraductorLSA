# Capítulo 13 — Aseguramiento de la calidad y despliegue

Este capítulo describe las pruebas automatizadas del sistema, las consideraciones de seguridad y privacidad, y el empaquetado del sistema y el esquema con el que se publica en internet.

## 13.1 Pruebas automatizadas

El proyecto cuenta con **225 pruebas automatizadas** escritas con pytest, organizadas en dos carpetas: `tests/`, para el backend y el módulo compartido, y `ml/tests/`, para el pipeline de datos y entrenamiento de LSA64. Todas se ejecutan sin cámara, sin un modelo entrenado y, salvo las de integración, sin MediaPipe: utilizan **dobles de prueba** —objetos que imitan la interfaz de un componente real con un comportamiento controlado— y datos sintéticos. Esto permite ejecutarlas en cualquier máquina en menos de un minuto. La @tab:pruebas resume su distribución.

Tabla: Distribución de las pruebas automatizadas. {#tab:pruebas}

| Archivo | Pruebas | Qué verifica |
|---|---|---|
| `tests/test_features.py` | 21 | Invarianza a traslación y escala, posiciones fijas por mano, indicador de presencia, serialización de los puntos para el dibujo |
| `tests/test_modelo_lse.py` | 14 | Carga de modelos, rechazo de esquemas incompatibles, correspondencia entre columnas y clases |
| `tests/test_traductor_service.py` | 23 | Suavizado, separación de confianza y estabilidad, aislamiento entre sesiones, ventana temporal |
| `tests/test_backend_e2e.py` | 12 | Arranque de la aplicación, servicios HTTP, ida y vuelta de un cuadro por WebSocket, conexiones simultáneas, modo de segmentación |
| `tests/test_cors.py` | 9 | Orígenes permitidos: lectura de la variable de entorno, aceptación y rechazo del encabezado `Origin` en el WebSocket (sección 13.2) |
| `tests/test_segmentacion_senas.py` | 22 | Modo de seña completa: cierre al bajar las manos, tolerancia a cuadros sin detección, descarte de secuencias cortas, techo de cuadros, alineación de frecuencia |
| `tests/test_detector_modo_video.py` | 9 | Modo de seguimiento del detector: timestamps estrictamente crecientes, rechazo de un modo inválido, equivalencia del modo cuadro a cuadro (sección 9.10) |
| `ml/tests/test_lsa64_data.py` | 9 | Lectura de la nomenclatura de LSA64, etiqueta y persona de cada video, reparto por persona, guardado e invalidación del caché |
| `ml/tests/test_lsa64_training.py` | 9 | Uso del caché sin releer los videos, rechazo de cachés incompatibles, filtrado de cuadros vacíos, longitud mínima, detección de fuga |
| `ml/tests/test_lsa64_loso.py` | 8 | Una partición por persona, particiones completas y disjuntas, determinismo, detección de una fuga inyectada |
| `ml/tests/test_lsa64_augment.py` | 15 | Aumentación: identidad con las opciones apagadas, que no toque los cuadros vacíos ni el indicador de presencia, determinismo con semilla, sólo en entrenamiento |
| `ml/tests/test_lsa64_labels_map.py` | 6 | Que las glosas se apliquen al final sobre las etiquetas canónicas, conserven el orden y nunca lleguen al caché |
| `ml/tests/test_features_posicion.py` | 12 | Variante v2 del vector: índices derivados del ancho real, compatibilidad con v1 |
| `ml/tests/test_baseline_rf.py` | 7 | Resumen de secuencias de la línea base: largo y orden de los agregados, secuencias de un cuadro, que el resumen descarte el orden temporal |
| `ml/tests/test_lsa64_cache_detector.py` | 4 | Que un caché extraído con otro modo o umbral de detección se declare incompatible, y que los extraídos antes de que eso fuera configurable sigan sirviendo |
| `ml/tests/test_medir_tiempo_real.py` | 45 | Arnés de medición en tiempo real: formato del clip, salteo de cuadros, contrapresión y apareo de respuestas (sección 14.8) |
| **Total** | **225** | |

### 13.1.1 Pruebas de regresión

Varias de las pruebas son **pruebas de regresión**: reproducen un error real encontrado durante el desarrollo, fallan con el código defectuoso y pasan con el corregido. Cada una documenta, en su descripción, qué fallaba y por qué. Algunos ejemplos:

- Que un modelo rechazado por esquema incompatible no quede cargado (sección 11.7).
- Que el suavizado decaiga cuando la persona baja las manos (sección 11.4.2).
- Que dos conexiones simultáneas no compartan el búfer de suavizado (sección 8.6).
- Que la etiqueta de un video de LSA64 sea la seña y no la persona (sección 9.11).
- Que aplicar las glosas no cambie el índice de ninguna clase (sección 10.7.1).

### 13.1.2 Pruebas de integración

Las pruebas de `test_backend_e2e.py` levantan la aplicación completa con el cliente de pruebas de FastAPI y ejercitan los servicios reales: consultan `/health` y `/model/info`, verifican que se sirvan los archivos del cliente, envían un cuadro JPEG por WebSocket y validan la estructura de la respuesta, comprueban que un cuadro corrupto produzca un mensaje de error sin cerrar la conexión y que dos conexiones simultáneas no se interfieran. Requieren el archivo de pesos de MediaPipe; si no está, se omiten automáticamente en lugar de fallar.

### 13.1.3 Ejecución automática

Las pruebas no dependen de que alguien se acuerde de correrlas: un flujo de trabajo de **integración continua** (GitHub Actions; GitHub Inc., s.f.) las ejecuta en cada envío al repositorio y en cada solicitud de incorporación de cambios. Cada ejecución parte de un entorno de Linux limpio, instala las dependencias en las mismas versiones exactas que el entorno de desarrollo, descarga el archivo de pesos de MediaPipe —que no se versiona— y corre las 225 pruebas. La instalación replica dos decisiones del contenedor (sección 13.3), la distribución de PyTorch para CPU y la versión de OpenCV sin interfaz gráfica, para que el entorno donde se prueba no se aparte del que se despliega.

Una prueba omitida se considera un error: las de integración se omiten solas si falta una dependencia o el archivo de pesos (sección 13.1.2), lo que dejaría la ejecución en verde habiendo probado doce pruebas menos, así que el flujo verifica que ninguna se haya omitido y falla si alguna lo fue. Un segundo trabajo ejecuta los controles del propio documento: que toda referencia de la bibliografía esté citada, que toda cita tenga su entrada, que los términos del glosario aparezcan en negrita y que las referencias cruzadas apunten a secciones existentes.

### 13.1.4 Limitaciones de las pruebas

Las pruebas verifican la lógica del sistema, pero no la calidad del reconocimiento con personas reales frente a una cámara, que sólo puede evaluarse experimentalmente (Capítulo 14). Tampoco hay pruebas automatizadas del código JavaScript del cliente.

## 13.2 Seguridad y privacidad

- **Sin almacenamiento de video.** Los cuadros recibidos se decodifican, se procesan en memoria y se descartan. El servidor no guarda imágenes ni secuencias de los usuarios (requisito RNF-06).
- **Usuario sin privilegios.** El contenedor ejecuta la aplicación con un usuario sin privilegios de administrador, de modo que una eventual vulnerabilidad en una dependencia tenga un alcance limitado.
- **Carga de modelos.** El formato de PyTorch permite, en general, ejecutar código arbitrario al cargar un archivo de pesos. El backend sólo carga el modelo versionado en el propio repositorio, generado por los scripts del proyecto, y nunca archivos provistos por los usuarios.
- **Orígenes permitidos (CORS).** Durante el desarrollo, el servidor acepta solicitudes de cualquier origen. Para la versión desplegada se restringe al dominio de la aplicación mediante la variable de entorno `LSA_CORS_ORIGINS`, que se configura en el entorno del servicio sin modificar el código. La restricción se aplica en dos lugares, porque el middleware de CORS **no interviene en las conexiones WebSocket**: el navegador no aplica la política de mismo origen al abrirlas, de modo que el punto de acceso `/ws/translate` —donde ocurre todo el procesamiento— valida por su cuenta el encabezado `Origin` y rechaza la conexión antes de aceptarla si no coincide. Sin esa segunda validación, la restricción sólo alcanzaría a los puntos de acceso informativos y cualquier sitio podría consumir el modelo desde el navegador de sus visitantes, con el costo de cómputo que eso implica para el único equipo que lo sirve.
- **HTTPS.** Los navegadores sólo permiten el acceso a la cámara en contextos seguros (sección 6.4). Tanto el alojamiento estático de la interfaz como el túnel que expone el servicio proveen certificados válidos de forma automática (sección 6.6.3).

## 13.3 Contenedor

El sistema se empaqueta en una única imagen de Docker, definida en el `Dockerfile` de la raíz del repositorio, que sirve la API, el canal WebSocket y el cliente. Las decisiones principales son:

- **Imagen base liviana** (`python:3.12-slim`), con sólo las bibliotecas de sistema que MediaPipe requiere: GLib, y EGL y OpenGL ES, que su biblioteca nativa enlaza aunque la inferencia se haga en CPU. Se utiliza la versión de OpenCV sin interfaz gráfica, que no necesita las bibliotecas de ventanas. Como MediaPipe declara como dependencia la versión con interfaz gráfica, el `Dockerfile` la reemplaza por la otra después de instalar.
- **Versiones fijas.** MediaPipe, OpenCV, NumPy y PyTorch se instalan en las mismas versiones exactas que el entorno de entrenamiento. La primera construcción de la imagen, con versiones mínimas en lugar de exactas, instaló una versión mayor de MediaPipe distinta de la usada para extraer las características: el contenedor no llegó a arrancar, pero si lo hubiera hecho habría roto en silencio el requisito de preprocesamiento idéntico (RNF-08).
- **Dependencias en una capa propia.** El archivo de dependencias se copia e instala antes que el código. Docker reutiliza esa capa mientras las dependencias no cambien, de modo que modificar el código no obliga a reinstalar MediaPipe y PyTorch en cada construcción.
- **Modelo de MediaPipe descargado durante la construcción.** Si se descargara al arrancar, cada despliegue y cada reinicio del contenedor dependerían de que el servidor de Google sea accesible en ese momento. Descargándolo en la construcción, la imagen queda autocontenida.
- **Modelo entrenado incluido en la imagen.** El modelo se versiona junto con el código y se copia a la imagen; nunca se entrena en producción.
- **Versiones fijas.** MediaPipe, OpenCV, NumPy y PyTorch se instalan en las mismas versiones exactas que el entorno de entrenamiento. La primera construcción de la imagen, con versiones mínimas en lugar de exactas, instaló una versión mayor de MediaPipe distinta de la usada para extraer las características: el contenedor no llegó a arrancar, pero si lo hubiera hecho habría roto en silencio el requisito de preprocesamiento idéntico (RNF-08).
- **Bibliotecas gráficas que MediaPipe enlaza.** Su biblioteca nativa pide EGL y OpenGL ES aunque la inferencia se haga en CPU, de modo que la imagen las incluye. Como MediaPipe declara como dependencia la versión de OpenCV con interfaz gráfica, el `Dockerfile` fuerza la variante sin interfaz después de instalar: las dos proveen el mismo módulo y la que quedaba en disco necesitaba bibliotecas de ventanas que la imagen no tiene.
- **Puerto configurable.** El contenedor respeta la variable de entorno `PORT` y usa el 8000 en forma local, que es el que se expone a través del túnel (sección 13.4).

### 13.3.1 Tamaño de la imagen

PyTorch es necesario para servir la BiLSTM, pero la distribución por defecto incluye las bibliotecas de CUDA para GPU, que ocupan varios gigabytes y no se usan: la inferencia de una ventana de cuadros por vez se resuelve en CPU en pocos milisegundos. El `Dockerfile` instala la distribución sólo para CPU, desde el índice de paquetes correspondiente, antes que el resto de las dependencias, lo que reduce varios gigabytes la imagen y acorta su construcción y su arranque.

La imagen resultante pesa 2,77 GB, y 10,2 GB con la distribución que PyPI entrega por defecto. En esa variante la capa de dependencias de Python concentra 6,64 GB, de los que la mayor parte son trece paquetes `nvidia-*` y `triton` que el contenedor nunca ejecuta; con la rueda sólo para CPU esa misma capa queda en 1,75 GB. Los tamaños son los que informa `docker images`, es decir descomprimidos: es lo que ocupa en disco y lo que hay que desempaquetar en un arranque en frío. Comprimidos, que es lo que viaja al publicar o descargar la imagen, son 638 MB y 3,41 GB respectivamente. El contenedor responde al servicio de estado unos 15 segundos después de arrancar, el tiempo que tardan en cargarse el detector de manos y el modelo. Construirla desde cero, sin capas en caché, lleva 3 minutos y 42 segundos.

## 13.4 Despliegue

El requisito de costo (RNF-05) es publicar el sistema sin costo de infraestructura. La primera opción fue desplegar la imagen completa en la capa gratuita de una plataforma como servicio (sección 6.6.2), y se descartó por dos razones: el entorno de inferencia, aun con PyTorch para CPU, deja una imagen cercana a los límites de espacio de esas capas; y la suspensión por inactividad obliga a recargar el modelo y el detector al volver, de modo que la primera seña de cada sesión paga un arranque en frío, justamente cuando se la necesita.

El esquema adoptado separa las dos mitades (sección 6.6.3): la interfaz web se publica como sitio estático servido por HTTPS, y el servicio de inferencia —el contenedor de la sección 13.3— se ejecuta en una computadora de los autores, expuesto mediante un túnel con certificado TLS. El cliente puede apuntar a ese dominio porque la dirección del servicio se toma, en ese orden, del parámetro `backend` de la página, de la que el usuario haya guardado en el navegador o del archivo `config.js` que acompaña a la interfaz publicada; sin ninguna de las tres se usa el mismo origen que sirvió la página, que es el caso del desarrollo local. Como la capa gratuita de ngrok asigna a cada cuenta un dominio fijo, que no cambia al reiniciar el túnel, esa dirección se configura una sola vez.
### 13.4.1 El despliegue realizado

El sistema está publicado. La interfaz se sirve desde Vercel y el servicio de inferencia se expone con ngrok, en los dos casos dentro de la capa gratuita (@tab:direcciones):

Tabla: Direcciones públicas del sistema desplegado. {#tab:direcciones}

| Componente | Dirección pública |
|---|---|
| Interfaz web (sitio estático) | `https://frontend-theta-ten-45.vercel.app` |
| Servicio de inferencia (túnel TLS) | `https://freeing-harmless-senator.ngrok-free.dev` |

El procedimiento tiene cuatro pasos, y el orden importa porque cada uno necesita un dato del anterior:

1. **Publicar la interfaz** como sitio estático en Vercel, apuntando el proyecto a la carpeta del cliente. Son archivos estáticos sin compilación.
2. **Levantar el contenedor** con el dominio de la interfaz en la variable `LSA_CORS_ORIGINS` y el puerto 8001 del equipo: `docker run --rm -p 8001:8000 -e LSA_CORS_ORIGINS=<dominio de Vercel> traductor-lsa`. La variable no es opcional: sin el dominio exacto, el canal WebSocket se cierra con el código 1008 antes de aceptarse (sección 11.2), que es la protección descripta en esa sección y no una falla.
3. **Abrir el túnel** sobre ese puerto: `ngrok http 8001`. La capa gratuita asigna a cada cuenta un dominio fijo, que no cambia al reiniciar el túnel, de modo que la dirección se configura una sola vez.
4. **Abrir la interfaz apuntada al túnel**, con el parámetro `backend`. El cliente guarda esa dirección en el navegador, así que a partir de entonces se entra sin el parámetro.

### 13.4.2 Latencia medida contra el servicio publicado

La latencia se midió enviando 40 cuadros de un video de LSA64 por el canal WebSocket, a 15 cuadros por segundo y con la misma compresión que usa el cliente (480 píxeles de ancho, JPEG de calidad 0,7). El backend informa en cada respuesta su propio tiempo de cómputo, lo que permite separar las dos mitades del retardo.

Tabla: Latencia por cuadro contra el mismo contenedor, con y sin el túnel. El cómputo del servidor es el que informa el backend; la red es el resto del viaje de ida y vuelta. {#tab:latencia-despliegue}

| Escenario | Latencia total | Cómputo del servidor | Red |
|---|---|---|---|
| Servidor local, sin túnel | 24,3 ms (p95 30,0) | 21,7 ms (p95 27,6) | 2,6 ms |
| Desplegado, por el túnel TLS | 117,3 ms (p95 123,8) | 21,1 ms (p95 27,9) | 96,2 ms |

El cómputo del servidor es el mismo en los dos escenarios, como corresponde: es el mismo contenedor y el mismo modelo. Lo que agrega el despliegue son unos 94 milisegundos de red, que es el desvío de cada cuadro por los servidores del túnel. A 15 cuadros por segundo el intervalo de envío es de 67 milisegundos, de modo que la latencia desplegada es mayor que ese intervalo y el cliente mantiene el tope de cuadros en vuelo (sección 12.2) trabajando: el sistema sigue respondiendo, pero con un retardo perceptible de algo más de una décima de segundo.

Esos 117 milisegundos son, entonces, la latencia del sistema tal como está publicado: la partición en dos mitades no es un arreglo provisorio para mostrarlo, sino la arquitectura adoptada (sección 6.6.3), la que permite cumplir el requisito de costo. El escenario local no es una alternativa de despliegue sino el piso de la medición: sirve para aislar qué parte del retardo pone el cómputo y qué parte el túnel. La conclusión es que el retardo del esquema elegido está casi todo en la red, no en el reconocimiento, y que el margen para bajarlo está en acortar ese camino —no en hacer más rápido al modelo, que ya resuelve cada cuadro en unos 21 milisegundos.

### 13.4.3 Limitaciones del esquema

La disponibilidad queda atada a esa computadora y al túnel; la capa gratuita del túnel limita el tráfico mensual; y los usuarios simultáneos están limitados porque cada cuadro de cada conexión ejecuta MediaPipe en el servidor, con el techo de cómputo medido en la sección 14.8.1. Trasladar la detección al cliente (sección 8.8.1) es la vía para escalar.
