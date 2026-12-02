# Tareas pendientes — tablero de trabajo

_Armado el 1/12/2026 sobre los 16 pendientes que lista `python docs/tesina/build/verificar.py`._

**El despliegue, para que quede asentado:** el servicio de inferencia corre en el equipo de Jonatan,
expuesto por **ngrok** en cuanto él levanta el backend, y la interfaz está publicada en **Vercel**.
Las dos cosas en capa gratuita. Ése es el despliegue del proyecto —no hay otro planeado— y es el
esquema que ya describe la sección 13.4. Ver la tarea 2.

**Cómo se usa este archivo.** Es el tablero que vamos moviendo entre Leandro y Jonatan: una tarea
por bloque, con los pasos concretos, quién la hace y qué hueco del documento cierra. Se actualiza
acá mismo (es un `.md` en git): cuando una tarea se termina, se marca `[x]`, se escribe en una línea
qué dato salió y se completa el hueco del capítulo.

Los otros dos archivos siguen sirviendo para otra cosa, para no duplicar:

- **`PENDIENTES.md`** — inventario de los 16 huecos y las decisiones abiertas, agrupado por lo que
  los cierra. Es la foto del estado del documento.
- **`PLAN.md`** — historia del plan (septiembre a noviembre) y los hallazgos de la revisión del
  código. No se actualiza más; vale como registro.
- **`TAREAS_PENDIENTES.md`** (este) — el paso a paso de cada tarea.

**Dónde dice "puedo hacerlo yo"** es trabajo que puede hacer Claude en una sesión del repo: código,
scripts, recálculos sobre los reportes que ya están y redacción de los párrafos. Lo que no puede
hacer es todo lo que necesita una cámara, un teléfono, una cuenta, los videos de LSA64 en el disco
o una decisión de ustedes.

---

## 0. Qué hay que decidir antes (nos bloquea texto)

| # | Decisión | Quién | Por qué bloquea |
|---|---|---|---|
| **D-1** | **Título**: ¿se unifica con el del anteproyecto o se cambia el del anteproyecto? | Con el tutor | Cambia la carátula (`build/build.js`), el resumen y las citas internas. |
| **D-2** | ~~¿Cuál es la ejecución "definitiva"?~~ **Resuelta (2/12), estaba contestada en el propio documento**: el resultado principal de 14.2 son los 81,7 % ± 7,9 % de `loso_do40_fd30.json`, y la tabla de particiones de esa sección coincide persona por persona con ese reporte. `loso_ref_gpu.json` (81,0 % ± 6,1 %) es del segundo equipo, con GPU, y por la regla de 10.4 sólo se compara con las otras corridas de ese equipo. La tarea 5 se hizo sobre `loso_do40_fd30.json`. | — | — |
| **D-3** | **¿v2 (features con posición) pasa a ser el resultado principal?** 83,4 % ± 7,2 % contra 81,0 % de v1 en el mismo equipo. | Jonatan + tutor | Si es sí, las tareas 5, 6 y 7 se hacen sobre v2 y hay que reentrenar el `.pt` del backend y reescribir 14.2, 14.10, el resumen y las conclusiones. **Mi recomendación: no.** A esta altura el costo de reescritura es alto y v2 depende del encuadre de la cámara; conviene dejarlo como está hoy, medido y explicado en 14.6.4, y mencionarlo en trabajo futuro. |
| **D-4** | **Interlineado** (1,5 como está, o doble como pide el formato escaneado). | Con el tutor | Con doble el documento da ~144 páginas y se pasa del máximo de 120. |
| **D-5** | ~~Licencia del repositorio~~ **Resuelta (2/12): MIT.** | — | Hay `LICENSE`, el Anexo C y las conclusiones ya dicen "software libre bajo licencia MIT". **Ojo con el alcance**: el `.pt` versionado es obra derivada de LSA64 (CC BY-NC-SA 4.0) y conserva sus términos no comerciales, así que la MIT cubre el código y no los pesos. Está dicho en el Anexo C y detallado en el README. |

D-2 y D-3 conviene resolverlas en la misma charla, porque la segunda vuelve irrelevante a la primera.

---

## 1. Higiene del repositorio (antes de todo lo demás)

**Leandro · 20 min · no cierra ningún hueco, pero destraba el resto**

- [x] **Commitear los tres archivos sueltos** (hecho el 2/12, commit `97b8abc`). Eran arreglos
      reales que el despliegue necesita:
      - `Dockerfile`: agrega `libegl1` y `libgles2` (sin ellas el backend no arranca en el
        contenedor) y reinstala OpenCV sin interfaz gráfica después de MediaPipe.
      - `backend/requirements.txt`: fija `torch==2.12.1`.
      - `frontend/styles.css`: el globo de ayuda se cortaba por la izquierda en una sola columna.
- [ ] **Mergear `docs/tesina` a `test`** (26 commits adelante). Ojo: `mejoras/despliegue` **ya está
      contenida** en `docs/tesina`, así que esa rama no hay que mergearla aparte —`PENDIENTES.md` y
      `PLAN.md` dicen que sigue pendiente y eso ya no es cierto.
- [ ] **Jonatan: configurar su nombre en git.** 26 de los 40 commits figuran como `Your Name`:

      git config --global user.name "Jonatan Videla"
      git config --global user.email "<su mail>"

      Los commits viejos no se arreglan (reescribir la historia de una rama compartida es peor), pero
      de acá en adelante quedan con su nombre. Si el tribunal mira el repo, hoy parece que escribió
      una sola persona.

---

## 2. Despliegue: verificarlo y documentarlo

**Jonatan (su equipo y el túnel) + Leandro (Vercel y el documento) · 1 h · cierra 13.4 y el punto 5
de las conclusiones**

**El despliegue ya existe y es el que va a quedar**: el servicio de inferencia corre en el equipo de
Jonatan y queda expuesto por **ngrok** en cuanto él levanta el backend, y la interfaz está publicada
en **Vercel**. Las dos cosas en capa gratuita. Es exactamente el esquema que ya describe 13.4 —sitio
estático servido por HTTPS más el contenedor en una computadora de los autores detrás de un túnel
con certificado TLS—, así que **no hay nada que montar ni que reescribir en el capítulo**: falta
verificarlo de punta a punta y traer los datos que el hueco de 13.4 pide.

Pasos:

- [ ] 1. **Jonatan pasa tres datos**: el dominio fijo de su túnel de ngrok, si levanta el backend
      con el contenedor o con uvicorn directo (cambia el tiempo de arranque que se informa: el
      contenedor tarda ~15 s en responder `/health`) y el comando con el que levanta el túnel.
- [ ] 2. Poner ese dominio en `frontend/config.js` (`window.LSA_CONFIG.backend`) y volver a
      publicar en Vercel. Una sola vez, porque el dominio de la capa gratuita de ngrok no cambia al
      reiniciar el túnel.
- [ ] 3. **Jonatan arranca el backend con `LSA_CORS_ORIGINS` igual al dominio de Vercel.** Esto hay
      que hacerlo sí o sí, por dos razones: sin la variable el backend acepta **cualquier** origen
      (`origenes_permitidos` devuelve `*`), y 13.2 afirma que en la versión desplegada está
      restringido —si no se fija, el documento dice una cosa y el sistema hace otra, y eso es
      justamente lo que un jurado puede pedir ver—. Dos cuidados:
      - el valor va **con esquema y sin barra final** (`https://loquesea.vercel.app`), porque la
        comparación es exacta;
      - **los dominios de vista previa de Vercel son otros** (`...-git-....vercel.app`): si prueban
        desde uno de ésos, hay que agregarlo separado por coma o el WebSocket se rechaza antes de
        aceptarse. Ojo que el error no se ve como un problema de CORS: la conexión simplemente no
        abre, porque `/ws/translate` valida el `Origin` por su cuenta.
- [ ] 4. Abrir la página de Vercel **desde otra red** (datos del celular, por ejemplo) y comprobar,
      en este orden: que `/health` y `/model/info` devuelvan JSON y no el HTML de la página de aviso
      de ngrok, que la cámara arranque, que reconozca una seña y que el panel de métricas muestre
      valores. Si aparece el HTML de aviso, hay que mandar el encabezado
      `ngrok-skip-browser-warning` desde el cliente: **ese cambio lo hago yo**, avisame.
- [ ] 5. Anotar para 13.4: **la dirección pública de la interfaz** (la de Vercel), que el servicio
      corre en el equipo de uno de los autores expuesto por el túnel, el tiempo de arranque hasta
      que `/health` responde, y los cupos de las capas gratuitas que se están usando (ngrok: 1 GB de
      transferencia y 20.000 pedidos HTTP por mes).
- [ ] 6. **Para la mesa**: la disponibilidad depende de que el equipo de Jonatan esté prendido con el
      túnel arriba. El capítulo ya lo dice como limitación; lo que hay que hacer es coordinarlo el
      día de la defensa —backend y túnel levantados **antes** de entrar— y tener el plan B de servir
      todo desde la notebook en local, porque ahí el frontend lo sirve el mismo backend y CORS ni
      interviene.

**Puedo hacerlo yo:** redactar 13.4 y la conclusión 5 con los datos del punto 5, y el encabezado de
ngrok si hace falta. Lo que no: levantar el túnel en el equipo de Jonatan ni publicar en Vercel,
porque son sus cuentas.

## 3. Capturas de pantalla

**Leandro · 1 h · cierra 12.1, 12.7 y 7.1.2 · el teléfono necesita el backend de Jonatan prendido**

- [ ] **Captura con la cámara activa** (`figuras/cap_interfaz_camara.png`): esqueleto de la mano
      dibujado, una seña reconocida, el panel de métricas con valores y el texto acumulado. Sin
      otras personas de fondo. Las señas que el modelo reconoce mejor son **Verde, Dónde, Dulce de
      leche, Agua y Rojo**: conviene usar una de ésas para que la captura muestre un acierto.
- [ ] **Prueba en un teléfono real** contra la página de Vercel, con el túnel de Jonatan arriba
      (hace falta HTTPS: sin eso el navegador del teléfono no da acceso a la cámara, así que no
      sirve probar contra `localhost` desde el celular). Queda sólo la parte de la cámara: **el
      desborde ya se probó (2/12)** a 320, 360 y 400 px de ancho y no desborda a ninguno. En esa
      prueba apareció otra cosa: el cartel "Seña detectada" se superponía al texto del marco vacío a
      320 y 360 px, porque el HUD arrancaba visible con la cámara apagada. Corregido en
      `index.html`.
- [ ] **Captura del tablero de Trello** para 7.1.2.

**Puedo hacerlo yo:** insertar las figuras en los capítulos con su epígrafe, referencia cruzada y
entrada en el índice de figuras, y regenerar el documento.

---

## 4. Latencia en tiempo real

**Leandro · 1 h · cierra 14.8.1 · el escenario desplegado necesita a Jonatan prendido**

La tabla pide tres escenarios por dos frecuencias. Ya hay una medición: **local sin Docker, 8 fps:
23 ms total, 21 ms servidor, 2 ms red** (17/11).

**Ya no hace falta anotar números a mano del panel (2/12).** Hay un arnés que reproduce un clip
grabado contra el WebSocket y mide las seis combinaciones solo:

    python ml/grabar_clip.py --salida clips/verde.zip --sena Verde --segundos 6
    python ml/medir_tiempo_real.py --clip clips/verde.zip

Imprime las dos tablas (ésta y la de la tarea 8) y deja el detalle cuadro por cuadro en
`ml/reports/tiempo_real.json`. Mide lo mismo que el panel y calculado igual, más los percentiles.
El clip se graba **una vez** y sirve para los tres escenarios: lo que cambia entre uno y otro es
sólo el `--backend`, así que las tres filas comparan de verdad lo mismo.

- [ ] Grabar el clip (una seña, manos abajo al final) y correr el arnés una vez por escenario:
      sin `--backend` para el local, con la IP de la notebook desde otro dispositivo para la red
      local, y con la dirección del túnel para el desplegado. Si se prefiere el panel, los tres
      valores que muestra son los mismos y la tabla se completa igual.

      | Escenario | 8 fps | 15 fps |
      |---|---|---|
      | Servidor local (mismo equipo) | 23 / 21 / 2 ms | |
      | En la red local (otro dispositivo) | | |
      | Desplegado (Vercel → túnel → equipo de Jonatan) | | |

      El selector de fps está en la interfaz; el valor por defecto es 8.
- [ ] **El escenario desplegado hay que medirlo con Jonatan**, y el cómputo del servidor que salga
      va a ser el de **su** equipo, no el de la notebook donde se midió el local. Eso hay que
      aclararlo en 14.8.1 al presentar la tabla: si no, parece que los tres escenarios comparan la
      misma máquina y la columna del servidor no se puede leer.
- [ ] Anotar también si a 15 fps se acumulan envíos pendientes (el cliente los descarta a partir de
      un límite, justamente para que la latencia no crezca sin freno): si pasa, es un dato para el
      texto.

**Puedo hacerlo yo:** armar la tabla en 14.8.1 y redactar la lectura de los números una vez que
estén.

---

## 5. Que todo el capítulo 14 informe la misma ejecución

**Hecha el 2/12 · cerró 14.2 y rehizo 14.4, 14.5, 14.7 y el Anexo A**

**Buena noticia: no hay que reentrenar nada.** Los reportes guardan `accuracy_por_clase`,
`labels` y `predicciones` completas, así que el análisis por clase, la matriz de confusión, la
correlación con la retención y la comparación con la línea base se **recalculan** desde el JSON que
ya está en `ml/reports/`. Hoy `docs/tesina/figuras/generar_figuras.py` lee `loso_lsa64.json` (la
ejecución de referencia, 79,8 %) en las figuras de accuracy por clase, matriz de confusión y
retención; la regularizada (`loso_do40_fd30.json`, 81,7 %) sólo se usa en una.

Pasos:

- [x] 1. La ejecución definitiva es `loso_do40_fd30.json` (ver D-2).
- [x] 2. `fig_accuracy_por_clase`, `fig_matriz_confusion` y `fig_retencion_vs_accuracy` apuntan a
      ese reporte y las figuras están regeneradas. `fig_loso_por_sujeto` ya apuntaba ahí.
- [x] 3. Comparación con la línea base recalculada:

      python ml/comparar_modelos.py --a ml/reports/loso_do40_fd30.json --b ml/reports/baseline_rf_loso.json --nombre-a BiLSTM --nombre-b RandomForest --output ml/reports/comparacion_bilstm_rf.json

      Y, como 14.7.2 correlaciona esa misma ventaja con el movimiento de cada seña, también se
      rehízo con `ml/analizar_movimiento.py --movimiento-de <reporte>`, una opción nueva que reusa
      el movimiento ya medido en vez de pedir el caché v2 de 33 MB, que no se versiona.
- [x] 4. Texto actualizado: 14.2 (párrafo de a qué ejecución corresponde cada análisis, que era el
      hueco), 14.4, 14.4.1, 14.4.2 con su tabla de pares, 14.5, 14.6.1 y 14.6.4 con una aclaración
      cada una, 14.7.1 entero con su tabla y sus dos pruebas, 14.7.2 y el cierre del capítulo.
- [x] 5. **Y el Anexo A**, que informaba la exactitud por clase de la corrida vieja en sus 64 filas.
      Es la parte que no estaba en el pendiente y la que más fácil se pasaba por alto.
- [x] 6. Documento regenerado: 120 páginas, 35.077 palabras.

---

## 6. Los pares más confundidos, mirados en los videos

**Jonatan · 1–1,5 h · cierra 14.4.2, 14.7.2 y la figura del Anexo A**

Ojo con el enunciado, porque cambió: la hipótesis de que las señas confundidas "comparten
configuración y difieren en ubicación" **quedó descartada** por la medición de v2 (14.7.2). Mirar
los videos sigue sirviendo, pero para **describir** en qué se parecen las señas que el sistema
confunde, no para confirmar esa hipótesis.

Los pares, ya sobre la ejecución definitiva (tarea 5 hecha): **Aprender↔Caramelo** (11 y 6 casos),
**Amarillo→Bañarse** (8), **Uruguay→Leche** (7), **Ninguno→Chicle** (7), **Ayudar→Agradecer** (7) y
**Opaco**, que se reparte entre Brillante y Apagar (6 y 6). Ojo con una cosa al mirarlos: los 520
errores se reparten entre 240 pares distintos y los doce de la tabla explican sólo el 16 %, así que
estos pares son los más frecuentes, no "donde está el error".

- [ ] 1. Tener los videos de LSA64 en el disco (en `data/` no están; se pasan con `--dataset-dir`,
      `--dataset-archive` o `--download-url`).
- [ ] 2. Mirar los dos videos de cada par y escribir **una línea por par**: qué comparten (mano,
      forma, trayectoria) y en qué se diferencian.
- [ ] 3. Sacar un cuadro representativo de cada seña involucrada, para la figura.
- [ ] 4. Con eso se cierran los tres huecos de una vez: la descripción en 14.4.2 y 14.7.2, y la
      **figura del Anexo A** con señas de ejemplo de LSA64 — que hay que acompañar con la cita de la
      fuente y la licencia **CC BY-NC-SA 4.0**, como pide el anteproyecto.

**Puedo hacerlo yo:** el script que extrae los cuadros y arma la figura con sus epígrafes, y la
redacción de los párrafos a partir de las líneas del paso 2. Mirar los videos no, obviamente.

---

## 7. Retención: umbrales más bajos y modo VIDEO de MediaPipe

**Jonatan, con un cambio de código mío · 2 h + ~47 min de extracción · cierra 9.10**

Es la variable que más explica la diferencia entre personas (correlación 0,68 con la exactitud), así
que es el experimento con más chance de mover el número.

- [x] 1. **El código ya está** (2/12). `HandDetector` acepta `running_mode="image"` (lo de
      siempre) o `"video"`, y `ml/extract_features.py` tiene `--running-mode` y
      `--min-detection-confidence`. Los valores por omisión son los de hoy, así que una extracción
      sin esas opciones da exactamente lo mismo que antes. Tres detalles que conviene saber:
      - en modo VIDEO los cuadros llevan su momento dentro del video (se calcula con los cuadros por
        segundo que declara el archivo), porque MediaPipe lo necesita para seguir la mano;
      - **el detector se crea de nuevo para cada video** en modo VIDEO: arrastra el seguimiento, y
        reutilizarlo haría que los primeros cuadros de una seña busquen la mano donde estaba la del
        video anterior. Cuesta ~1 s por video sobre los ~2,5 s que tarda cada uno, así que la
        extracción completa pasa de ~47 min a ~65 min;
      - el caché guarda con qué modo y con qué umbral se extrajo, y `incompatibilities` avisa si se
        mezcla con otro. Los cachés viejos siguen sirviendo: no tienen esas claves y se leen como
        "modo IMAGE, umbral 0,6", que es con lo que se extrajeron.
- [ ] 2. Jonatan extrae con umbral 0,4 y 0,5 y con modo VIDEO, y cuenta **cuántas de las 338
      secuencias descartadas se recuperan** (el script imprime los descartes con su motivo):

      python ml/extract_features.py --dataset-dir <videos> --running-mode video --output .lsa64_cache/video.npz
      python ml/extract_features.py --dataset-dir <videos> --min-detection-confidence 0.4 --output .lsa64_cache/umbral04.npz

      Conviene una corrida de prueba con `--limit 20` antes de pagar la extracción entera.
- [ ] 3. Correr el LOSO con el caché nuevo y comparar contra la ejecución definitiva:

      python ml/evaluate_loso.py --cache <nuevo.npz> --dropout 0.4 --aug-frame-drop 0.30 --output ml/reports/loso_video_umbral.json
      python ml/comparar_modelos.py --a ml/reports/loso_video_umbral.json --b ml/reports/loso_do40_fd30.json --nombre-a "VIDEO 0,4" --nombre-b "Definitiva"

- [ ] 4. Si mejora, queda para 9.10 y para trabajo futuro; **reentrenar el modelo servido con esa
      configuración es decisión aparte**, porque arrastra el `.pt` del backend y los números del
      capítulo 14.

Mientras se toca eso: en `common/features.py`, `build_feature_vector` **pierde una mano sin avisar**
si MediaPipe etiqueta las dos como `Right` (pasa con oclusiones). Arreglarlo cambia las features y
obliga a reextraer, así que va en el mismo viaje que este experimento o no va.

---

## 8. La brecha con el uso en tiempo real

**(a) y (b) hechas el 2/12 · falta medirlas · cierra 14.8.2 · es el riesgo más grande para la demo**

El modelo se entrenó con señas **completas** a 30 fps y en vivo recibe **ventanas deslizantes de 8
cuadros a 8 fps**: ve las señas aceleradas y cortadas en cualquier punto. El 79,8 % del LOSO no dice
nada sobre cómo anda frente a la cámara. El texto ya lo declara como limitación y promete dos
acciones:

- [x] **(b) Segmentar por presencia de manos** — hecho. El backend tiene los dos modos y el cliente
      los ofrece en el panel de opciones ("Ventana deslizante" / "Seña completa"); cambiar de modo
      reconecta. En el modo nuevo acumula mientras haya manos, tolera dos cuadros sueltos sin
      detección antes de dar la seña por terminada, descarta lo más corto que el mínimo del
      entrenamiento y, si las manos no bajan nunca, clasifica al llegar a un techo de cuadros.
      Devuelve una predicción por seña y sostiene el resultado 1,5 s para que se alcance a leer.
      Se puede fijar por entorno (`LSA_MODO_SEGMENTACION=senas`) o por conexión (`?modo=senas`),
      así que los dos modos se comparan sin reiniciar el backend. 19 pruebas nuevas.
- [x] **(a) Alinear la frecuencia** — hecha, y sin reentrenar. Con la seña completa el servidor
      mide cuánto duró la seña y la remuestrea al largo que tendría a los 30 cuadros por segundo del
      entrenamiento: una seña de un segundo llega al modelo con 31 muestras en vez de 9. Tres cosas
      que conviene saber:
      - **la frecuencia se mide, no se pregunta**: cuenta la llegada de los cuadros al servidor, así
        que un cliente configurado en 15 fps que sólo logra 9 se remuestrea como 9, que es lo que el
        modelo ve de verdad;
      - **remuestrea repitiendo el cuadro más cercano, nunca interpolando**. El promedio de dos
        cuadros daría medio indicador de presencia, o sea un cuadro con una mano que no se detectó.
        Es el mismo criterio que ya usaba la aumentación por escala temporal, y ahora los dos usan
        la misma función (`remuestrear_secuencia` en `common/features.py`);
      - **rescata las señas cortas**: cuatro cuadros a 8 fps son 0,375 s, que al remuestrearse son
        12 muestras y ya pasan el mínimo de 8. Antes se descartaban, que era castigar al cliente por
        enviar despacio.
      Se prende con `LSA_REMUESTREO=1` o con `?remuestreo=1`, y está en el panel de opciones del
      cliente. Pedirlo con la ventana deslizante **se rechaza** en vez de ignorarse, para que no
      arruine una medición sin avisar. Reentrenar con un `frame_step` equivalente al del cliente
      sigue siendo decisión de Jonatan, pero ya no hace falta para cerrar (a).
- [ ] **Medir.** Las tres variantes (ventana deslizante, seña completa, seña completa con la
      frecuencia alineada) a 8 y a 15 fps. Eso es lo único que falta para cerrar 14.8.2, y **ya no
      necesita el despliegue**: alcanza con el backend local y una cámara.

      El arnés de la tarea 4 las mide juntas sobre **el mismo clip**, que es lo que hace que la
      comparación valga: frente a la cámara, cada corrida es otra seña a otra velocidad, así que la
      diferencia entre dos modos no se le puede atribuir al modo. Informa, por variante, la latencia
      con su p95, los descartes por contrapresión, qué señas reconoció con cuánta confianza y
      cuántos cuadros le llegaron al modelo contra cuántos se le pasaron (que es donde se ve si el
      remuestreo hizo algo).

          python ml/medir_tiempo_real.py --clip clips/verde.zip

      Conviene un clip por seña, de las que el modelo reconoce mejor (Verde, Dónde, Dulce de leche,
      Agua, Rojo), para no sacar conclusiones de una sola. El cliente sigue sirviendo para mirarlo a
      ojo: en el modo por seña la línea de estado muestra "Seña reconocida · 16 cuadros → 45".

Lo que falta es probarlo frente a una cámara: **nadie midió todavía si el modo por seña, con o sin
frecuencia alineada, anda mejor que la ventana deslizante**, y la tesina no afirma que lo haga. Es la primera pregunta que va a
aparecer en la mesa ("¿y en vivo cómo anda?"), así que conviene llegar con los dos modos probados.

---

## 9. Pruebas automáticas en cada push

**Hecha el 2/12 · cierra 13.1.3 · la primera corrida pasó**

- [x] 1. `.github/workflows/pruebas.yml`: en cada push y en cada pull request, Ubuntu limpio,
      Python 3.12, las bibliotecas de sistema que pide MediaPipe (`libegl1`, `libgles2`), PyTorch
      desde el índice de ruedas CPU y OpenCV sin interfaz gráfica —las mismas decisiones que el
      `Dockerfile`—, `python common/download_model.py` y `pytest tests ml/tests`.
      No instala `requirements-dev.txt` entero porque es un congelado del entorno de trabajo y
      arrastra matplotlib, pandas, seaborn, torchvision, torchaudio y sounddevice, que ninguna
      prueba importa; las versiones que sí importan (MediaPipe, OpenCV, NumPy) están fijas en
      `backend/requirements.txt`. Si una prueba nueva necesita otra cosa, se agrega ahí.
- [x] 2. **Una prueba salteada es un error.** Dos controles, porque hay dos formas de saltearse:
      antes de correr se verifica que estén `httpx2` (o `httpx`) y el archivo de MediaPipe, que es
      lo que saltea el módulo entero; y después se lee el reporte de pytest y la corrida falla si
      alguna prueba quedó salteada.
- [x] 3. Un segundo trabajo corre `verificar.py`: bibliografía citada, citas con entrada,
      glosario en negrita y referencias a secciones existentes. No necesita dependencias, así que
      avisa en segundos.
- [x] 4. 13.1.3 "Ejecución automática" escrita, y las limitaciones de las pruebas pasaron a 13.1.4.
- [x] 5. **Primera corrida verde**: los dos trabajos en 1 min 39 s, con "145 passed" y "ninguna
      prueba salteada" en el registro. Queda andando solo; si alguna corrida se pone en rojo, el
      registro de la pestaña Actions dice en qué paso.

---

## 10. Trámites y forma

**Los dos · 1–2 h**

- [ ] **Agradecimientos** — redacción final con palabras propias. Hoy hay un borrador. Es de
      ustedes: no lo escribo yo.
- [ ] **8.4, prototipo de escritorio** — citar de dónde salió (autor y repositorio) y agregarlo a la
      bibliografía. Esto lo tienen que contestar ustedes porque yo no sé de dónde salió, y es lo
      primero que puede preguntar un jurado si hay código de terceros sin citar. Con el dato,
      **la cita y la entrada en la bibliografía las hago yo**.
- [ ] **Anexo C** — la dirección de la carpeta compartida "Fuentes del proyecto" que exige la
      facultad (Leandro).
- [ ] **Decisiones D-1 a D-5** de la sección 0.

---

## 11. Después de cada cambio (siempre)

```bash
python docs/tesina/build/verificar.py
cd docs/tesina/build && node build.js && powershell -ExecutionPolicy Bypass -File postproceso.ps1
```

- `verificar.py` lista los pendientes que quedan y chequea bibliografía, glosario y referencias.
- `postproceso.ps1` **imprime la cantidad de páginas: hay que mirar ese número.** El documento está
  en 120, que es el máximo del rango 90–120, así que cualquier texto que se agregue puede volver a
  pasarse. Si se pasa, se recorta donde una página nueva arranca con dos o tres renglones.
- El Google Doc del Drive es una **copia** del `.docx`: los cambios se hacen en los `.md`, se
  regenera el Word y se sube como versión nueva del mismo archivo. Lo que se edite a mano en el
  Drive se pierde en la próxima regeneración.
- El PDF se sube con el nombre que pide la facultad: apellidos + fecha + versión
  (`ProvenzanoVidela<AAAAMMDD>v<NN>.pdf`). `postproceso.ps1` ya lo deja con ese nombre en
  `salida/`.

**Subir al Drive la versión del 2/12 — pendiente, lo tiene que hacer alguno de ustedes.** Yo no
puedo: no hay conector de Google Drive en la sesión. Son tres pasos y mantienen el mismo enlace, así
que lo que ya está compartido no se rompe:

1. En Drive, clic derecho sobre el archivo de la tesina → **Gestionar versiones** → *Subir nueva
   versión*, y elegir `docs/tesina/salida/Tesina-TraductorLSA.docx`.
2. Si en vez de eso editan el Google Doc a mano, **ese cambio se pierde** en la próxima
   regeneración: lo que vale son los `.md`.
3. El PDF con nombre de entrega queda en `docs/tesina/salida/ProvenzanoVidela20261202v01.pdf`.

---

## 12. Orden sugerido

1. **Decisiones D-2 y D-3** (Jonatan) y **D-1 y D-4** (con el tutor). Sin D-2 la tarea 5 no arranca.
2. **Tarea 1** (higiene) — 20 minutos. Los arreglos del `Dockerfile` le importan sobre todo a
   Jonatan, que es quien levanta el servicio: si lo corre con el contenedor, sin esos cambios no
   arranca.
3. **Tareas 2, 4 y 3 en una sola sentada con Jonatan**, que ahora entra en una tarde: el despliegue
   ya está arriba, así que es pedirle que levante el backend con `LSA_CORS_ORIGINS`, verificar de
   punta a punta, medir las seis latencias y sacar las capturas y la prueba del teléfono contra la
   página de Vercel, todo en la misma sesión.
4. **Tarea 5** (un solo capítulo 14) en paralelo, que no depende de nada de Leandro.
5. **Tarea 9** (CI) y la parte de código de la **7** las puedo ir haciendo mientras ustedes hacen lo
   de arriba.
6. **Tareas 6 y 7** (Jonatan, con los videos y la máquina con GPU).
7. **Tarea 8** (los dos) — la que más mueve la defensa; si el tiempo aprieta, sólo la opción (b).
8. **Tarea 10** en los huecos muertos, y la regeneración final.

---

## 13. Registro de lo que se fue cerrando

_Una línea por tarea terminada, con la fecha y el dato que salió. Se escribe acá antes de marcar
`[x]` arriba._

- **2/12 · La causa del fallo, encontrada.** Se repitió la medición recortando cada clip al
  núcleo de la seña (sacando el 20 % de cada punta del tramo con manos) más la cola con las manos
  abajo, que es lo que dispara el cierre. La segmentación por seña pasó de **2 a 13 aciertos sobre
  16**: Verde y Dónde al 100 %, Agua al 95 %, sólo Rojo sigue fallando. O sea que el problema no es
  clasificar la seña entera sino **dónde la segmentación decide que empieza y termina**: incluye el
  movimiento de subir y bajar los brazos, que LSA64 no tiene porque sus videos están recortados.
  El recorte usa información que el sistema en vivo no tiene, así que es un diagnóstico, no una
  solución: lo que queda es un criterio de corte que descarte los extremos. 14.8.2 y el punto 1 de
  trabajo futuro quedaron escritos con esto. Reportes en `ml/reports/tiempo_real_nucleo_*.json`;
  `ml/medir_tiempo_real.py --recortar` lo reproduce. 6 pruebas nuevas: **222 en total**.
- **2/12 · Tareas 4 y 8, medidas y escritas.** Cuatro clips de una seña cada uno (Verde, Rojo,
  Agua, Dónde), reproducidos en las seis combinaciones. **14.8.1** quedó escrita con la fila del
  escenario local: 30,7 ms a 8 cuadros por segundo y 28,1 a 15, de los cuales sólo ~2 son red. Y
  **14.8.2 quedó reescrita con un resultado contrario al previsto**: la ventana deslizante acertó
  8 de 8 y la segmentación por seña 2 de 8, con errores confiados (Agua → "Aceptar" 99 %, Rojo →
  "Fideos" 94 %); el remuestreo no corrigió ninguno y subió la confianza de la respuesta
  equivocada. Las dos acciones que la tesina proponía para cerrar la brecha no la cerraron. El
  modo por omisión sigue siendo la ventana deslizante, que es lo que el backend ya hacía. El punto
  1 de trabajo futuro de las conclusiones se reescribió en consecuencia. **Ojo: el documento quedó
  en 123 páginas**, tres por encima del máximo (ver más abajo). Faltan las filas "red local" y
  "desplegado" de 14.8.1, que necesitan un segundo dispositivo y el túnel.
- **2/12 · Primer intento de grabación, perdido (y lo que dejó).** El clip de "Verde" salió con
  6 cuadros a 0,99 por segundo y **todos negros** (brillo 1 a 4 sobre 255): la interfaz estaba
  abierta en el navegador con la cámara tomada, y en Windows la segunda aplicación que la pide
  abre igual, `read()` devuelve True y entrega negro. El backend no detectó manos en ningún
  cuadro, así que las seis combinaciones informaron lo mismo y la medición no valía. La toma se
  perdió entera. Ahora el grabador mide cuadros por segundo y brillo **antes** de la cuenta
  regresiva y se niega a grabar si no sirven (`--revisar` lo chequea sin grabar), y el medidor
  avisa arriba de las tablas si ningún cuadro tenía manos, si el clip es más lento que la
  frecuencia de envío o si la medición es toda calentamiento. 10 pruebas nuevas: **216 en
  total**. Lección para el día de la defensa: **la interfaz y el grabador no pueden usar la
  cámara al mismo tiempo.**
- **2/12 · Tareas 4 y 8 (la herramienta).** Arnés de medición en tiempo real:
  `ml/grabar_clip.py` graba un clip (de la cámara o de un video) con los cuadros ya codificados como
  los manda el cliente, y `ml/medir_tiempo_real.py` lo reproduce contra el WebSocket en las seis
  combinaciones de modo y frecuencia, imprime las tablas de 14.8.1 y 14.8.2 y deja el detalle en
  `ml/reports/tiempo_real.json`. Copia del cliente las tres cosas que cambian lo que el backend ve
  —frecuencia de envío, salteo de cuadros y contrapresión— y una prueba verifica cada una. 29
  pruebas nuevas, más 10 de los controles de abajo: **216 en total**, ninguna salteada. **Falta grabar el clip y correrlo**: eso
  necesita una cámara, pero ya no necesita el despliegue.
- **2/12 · Tarea 3 (parte).** Probado el ancho de la interfaz a 320, 360 y 400 px: no desborda.
  Apareció y se corrigió un defecto de estado inicial —el cartel "Seña detectada" tapaba el texto
  del marco vacío en pantallas angostas, porque el HUD arrancaba visible con la cámara apagada—.
  Queda la prueba con la cámara en un teléfono real, que sí necesita HTTPS.
- **2/12 · Tarea 1 (parte).** Commiteados los tres arreglos sueltos (`97b8abc`): el contenedor no
  arrancaba por `libegl1`/`libgles2` y por el OpenCV con interfaz gráfica que mete MediaPipe, y el
  globo de ayuda se cortaba en una sola columna. Queda mergear `docs/tesina` a `test` y que Jonatan
  configure su nombre en git.
- **2/12 · Tarea 9.** Integración continua andando en `.github/workflows/pruebas.yml`, con el
  control de pruebas salteadas y un segundo trabajo que corre los controles del documento. Cierra el
  hueco de 13.1.3. **Primera corrida verde** en 1 min 39 s: 145 pruebas, ninguna salteada.
- **2/12 · Tarea 7 (paso 1).** `HandDetector` acepta modo VIDEO y `ml/extract_features.py` tiene
  `--running-mode` y `--min-detection-confidence`; el caché registra las dos cosas y avisa si se
  mezclan extracciones. 13 pruebas nuevas: **145 en total**, ninguna salteada. El experimento (qué
  tanto sube la retención) sigue siendo de Jonatan.
- **2/12 · Tarea 5.** Todo el capítulo 14 informa ahora la ejecución definitiva (81,7 % ± 7,9 %).
  No hubo que reentrenar nada: salió de las predicciones guardadas en `ml/reports/`. Lo que cambió:
  mediana por clase 81,4 → 84,0 %, clases por debajo de 60 % de 8 a 5, correlación retención-
  exactitud 0,68 → 0,62, y la ventaja de la red sobre el bosque aleatorio de 1,6 a **3,5 puntos**,
  que ahora sí es consistente por persona (Wilcoxon p = 0,02 contra 0,20). La tabla de pares
  confundidos y las 64 filas del Anexo A se regeneraron. Cierra el hueco de 14.2.
- **2/12 · Tarea 8(b).** Segmentación por seña implementada en el backend y elegible desde el
  cliente, con 19 pruebas nuevas (164 en total). Documentada en 11.5 y en 14.8.2, donde el pendiente
  quedó reducido a medir. **Sin medir todavía**: hace falta una cámara.
- **2/12 · Tarea 8(a).** Alineación de frecuencia implementada: el servidor remuestrea la seña al
  largo que tendría a 30 cuadros por segundo, midiendo la frecuencia real de llegada. 13 pruebas
  nuevas (177 en total). Documentada en 11.5 y 14.8.2. **Sin medir todavía**, como la (b).
- **2/12 · Decisión D-5.** Licencia MIT para el código (`LICENSE`), con el alcance aclarado en el
  Anexo C y en el README: el modelo entrenado hereda los términos no comerciales de LSA64. Las
  conclusiones pasan de "repositorio público" a "software libre bajo licencia MIT".
- **2/12 · Documento regenerado** con 13.1.3 y la tabla de pruebas al día: **120 páginas** y 34.932
  palabras. Sigue justo en el máximo del rango. Tras la tarea 5: 120 páginas y 35.077 palabras.
  Tras el arnés (216 pruebas en 13.1 y su fila en la tabla): **120 páginas** y 35.263 palabras.
  Tras escribir 14.8.1 y 14.8.2 con lo medido: **123 páginas** y 35.996 palabras. Son 733
  palabras nuevas y **tres páginas de más**. **Decidido el 2/12: se deja en 123** y no se recorta
  texto de otro lado. El motivo es que el problema no es puntual: quedan 13 pendientes y varios
  suman páginas (las tres capturas, la figura del Anexo A, 13.4 y el punto 5 de las conclusiones),
  así que el documento no puede cerrar sus huecos y quedarse en 120. **Va a la consulta con el
  tutor junto con D-4** (el interlineado), que sigue sin respuesta y que con doble lo deja en ~144:
  son la misma conversación. Hasta que haya respuesta, no recortar por recortar.
  Esa fila nueva lo había pasado a 121, así que se recortó la frase de cierre de 13.1.1 —que
  repetía la definición de prueba de regresión del párrafo anterior—. Es la primera vez que se
  paga el costo que anticipa la decisión 1: con el documento en 120, cualquier agregado obliga a
  sacar algo.
