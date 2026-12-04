# 03/12/2026 — El modelo servido y los valores por defecto, puestos al día en el texto

Qué es esto: el texto para que el documento describa el sistema que está en el repositorio. El
`.docx` del 03/12/2026 describe el modelo servido anterior (§10.2, §10.3, §14.3) y la
configuración de tiempo real anterior (§9.2, §11.4.2, §11.5, §12.2, §14.8.1, §14.8.2). Las dos
cosas cambiaron el 28/11/2026 y el documento todavía no lo refleja.

**No regenera el `.docx`.** Son fragmentos para pegar y editar.

Va junto con `2026-12-03_correccion2_14.6.5.md`, que cubre la corrección 2 del tutor. Los
fragmentos de acá **no** son parte de esa corrección: son coherencia entre el documento y el
código. El texto base está en `2026-11-27_umbrales_deteccion.md`; acá está verificado contra los
archivos actuales y ajustado a cómo quedó redactada la V2.

## Procedencia de cada cifra

| Cifra | De dónde |
|---|---|
| 2185 / 291 / 626; mejor época 16; 24 épocas; validación 90,72 %; prueba 86,90 %; pérdida 2,48 → 0,15 | `backend/models/modelo_lsa64_lstm.json` (campos `split`, `best_epoch`, `epochs_corridas`, `best_val_accuracy`, `test_accuracy`, `history`) |
| 2014 / 256 / 592; mejor época 19; 27 épocas; validación 83,98 %; prueba 83,95 % | `backend/models/modelo_lsa64_lstm.imagen06.json` — es el modelo que el documento describe hoy |
| 87,2 % contra 83,95 % sobre las 592 secuencias comunes; 58 contra 39 discordantes; McNemar exacto p = 0,067 | `ml/reports/comparacion_checkpoints.json` |
| 86,4 % y 92,1 % de S01 y S02 en el LOSO nuevo | `ml/reports/loso_video_conf04.json` |
| Ventana de 15 cuadros, buffer de suavizado 3, cliente a 15 cps | `backend/app/traductor_service.py:65-66` y `frontend/app.js:64` |

---

## §10.2 — última oración del apartado «Reparto único»

Hoy dice que el entrenamiento usa 2014 secuencias, la validación 256 y la prueba 592.
**Reemplazar por:**

Con la semilla 42, el entrenamiento usa 2185 secuencias, la validación 291 y la prueba 626.

## §10.3 — última oración

Hoy dice que la mejor época fue la 19 y la detención, en la 27. **Reemplazar por:**

En el reparto único, el modelo servido tuvo su mejor época en la 16 y se detuvo en la 24
(sección 14.3).

## Tabla 14 — dos filas nuevas

Van al final, después de «Semilla». Hasta ahora las dos columnas de esa tabla sólo se
diferenciaban en el clasificador, y la diferencia mayor entre la configuración de referencia y
la definitiva estaba en la extracción.

| Hiperparámetro | Referencia | Definitiva (modelo servido) |
| :-: | :-: | :-: |
| Umbral de detección de MediaPipe | 0,6 | 0,4 |
| Modo de ejecución de MediaPipe | Imagen (cada cuadro aislado) | Video (seguimiento entre cuadros) |

## §14.3 — primer párrafo

**Reemplazar por:**

La Figura 14 muestra la evolución del entrenamiento del modelo servido (reparto único, semilla
42, con la configuración definitiva de la sección 14.6.3 y la extracción de la sección 14.6.5).
La pérdida de entrenamiento desciende de forma sostenida, de 2,48 en la primera época a 0,15 en
la última, mientras que la exactitud de validación alcanza su mejor valor en la época 16
(90,7 %) y después oscila alrededor del 88 %, sin volver a superarlo, hasta que la detención
temprana corta el entrenamiento en la época 24.

## §14.3 — segundo párrafo, el del sobreajuste

Se conserva: el patrón es el mismo. Sólo cambian los dos números del paréntesis, que hoy dicen
«una pérdida de entrenamiento de 0,12 contra un 80 % de validación». **Reemplazar esa cifra
por:** una pérdida de entrenamiento de 0,15 contra un 88 % de validación.

La última oración de ese párrafo —«por qué el margen que queda está en las características antes
que en el clasificador»— pasa de anticipar algo a remitir a un resultado: cambiar las
características, sin tocar el clasificador, dio la mejora mayor del trabajo (sección 14.6.5).
Conviene que remita ahí.

## §14.3 — última oración de la sección

**Reemplazar por:**

El modelo servido obtuvo una exactitud de prueba de 86,90 % sobre las personas S01 y S02,
coherente con el resultado LOSO de esas dos personas en la misma extracción (86,4 % y 92,1 %).
Sobre el mismo reparto, el modelo entrenado con la extracción anterior obtenía 83,95 %, y el
anterior a la regularización, 81,25 %. Restringida a las 592 secuencias que las dos extracciones
comparten, la diferencia entre los dos modelos servidos es de 3,2 puntos y no alcanza
significación estadística (McNemar exacto, p = 0,067): con una sola partición y dos personas de
prueba la medición no tiene poder para un efecto de ese tamaño, que es exactamente la razón por
la que el resultado que se informa es el de la validación independiente del sujeto.

## §14.5 — párrafo para agregar al final

Es donde la medición rinde más: la sección hoy dice que la correlación es de 0,62 y que «con 10
personas, la correlación es sugestiva pero no concluyente». Eso ya no es todo lo que se puede
afirmar, porque se intervino sobre la causa.

**Agregar al final de §14.5:**

La asociación se verificó después por intervención, que es un argumento más fuerte que la
correlación. Al volver a extraer las características con el modo de seguimiento de video y un
umbral de detección menor, la retención media sube de 69,9 % a 89,5 % (sección 9.10) y la
exactitud independiente del sujeto sube 7,0 puntos con el mismo clasificador, los mismos
hiperparámetros y la misma semilla (sección 14.6.5). Las dos mayores ganancias corresponden a
dos de las personas con peor detección del conjunto: S08 mejora 12,2 puntos y S03, 8,3.
Modificar deliberadamente la variable asociada produjo el efecto previsto en las personas
previstas, de modo que la relación entre retención y exactitud no es solamente una correlación
observada sobre diez casos.

---

## La Figura 14 hay que rehacerla, y hay que mirar las otras antes

La curva actual, `docs/tesina/figuras/fig_curva_entrenamiento.png`, es del 24/11 y corresponde
al modelo anterior. La función que la dibuja lee `backend/models/modelo_lsa64_lstm.json`, que ya
es el modelo nuevo, así que con regenerarla queda bien.

**El problema es que `docs/tesina/figuras/generar_figuras.py` no tiene forma de generar una sola
figura: su `main()` las rehace todas, diecisiete.** Y ahí hay algo que conviene revisar antes de
correrlo, porque no es un detalle de la figura sino de procedencia:

- `fig_loso_por_sujeto`, `fig_accuracy_por_clase`, `fig_matriz_confusion` y
  `fig_retencion_vs_accuracy` leen **`loso_lsa64.json`**, que es la corrida **de referencia**
  (79,8 % ± 8,9 %; mediana por clase 81,4 %; 34 clases sobre 80 %; 8 por debajo de 60 %).
- El texto y las tablas del Capítulo 14 informan la corrida **definitiva**, de
  `loso_do40_fd30.json` (81,7 % ± 7,9 %; mediana 84,0 %; 40 clases sobre 80 %; 5 por debajo de
  60 %).
- `fig_baseline_rf` lee `comparacion_bilstm_rf.json`, que —como anotó la sesión del 03/12— no
  compara la BiLSTM contra el bosque aleatorio sino v2 contra v1. La comparación que §14.7.1
  informa está en `comparacion_definitiva_rf.json`.

O sea: las Figuras 13, 15, 16, 17 y 20 se dibujan con reportes distintos de los que citan sus
propias tablas. Es el tipo de inconsistencia que un tribunal encuentra mirando una figura al
lado de una tabla. **No toqué el script** —es código y la decisión es de ustedes—, pero hay que
resolverlo antes de regenerar, porque regenerar con el script como está no arregla las figuras:
las vuelve a dibujar con el reporte equivocado.

---

## Los valores por defecto: seis lugares que describen un sistema que ya no existe

El 28/11 se cambiaron los valores por defecto del servidor y del cliente, con la grilla de
`ml/reports/tiempo_real_video04_*.json` como fundamento: ventana de 15 cuadros, buffer de
suavizado 3 y cliente a 15 cuadros por segundo. El documento sigue describiendo 8 cuadros por
segundo, ventana de 8 y buffer de 10. Son cambios de una palabra cada uno, pero son las frases
que explican cómo funciona el sistema:

| Dónde | Dice hoy | Tiene que decir |
|---|---|---|
| §9.2, última oración | «el cliente web envía, por defecto, 8 cuadros por segundo» | 15 cuadros por segundo |
| §11.4.2, segundo párrafo | «un voto mayoritario sobre las últimas 10 predicciones […] sólo se informa si el búfer tiene al menos 5 predicciones» | sobre las últimas 3 predicciones, y se informa con el búfer completo (el mínimo es `max(3, mitad del búfer)`) |
| §11.5, tercer párrafo | «La longitud de la ventana se toma del propio modelo: es la longitud mínima de secuencia con que fue entrenado, 8 cuadros» | El mínimo del modelo es un piso, no la ventana: la ventana efectiva es de 15 cuadros —un segundo a 15 cps—, configurable con `LSA_VENTANA_INFERENCIA`, y se eligió midiendo (sección 14.8.2) |
| §11.5, misma oración | «Esta elección es la principal limitación conocida de la integración en tiempo real» | Ya no: la ventana dejó de ser una herencia del entrenamiento y pasó a ser una decisión medida. La limitación principal es otra (ver abajo) |
| §12.2, primer párrafo | «de 8 cuadros por segundo por defecto, ajustable por el usuario» | 15 cuadros por segundo |
| §14.8.1, último párrafo | «muy por debajo del intervalo entre envíos —125 ms a 8 cuadros por segundo—» | 67 ms a 15 cuadros por segundo |
| §14.8.2, «Frecuencia de muestreo» | «El cliente envía, por defecto, 8 cuadros por segundo […] el modelo la ve "acelerada" casi cuatro veces» | 15 cuadros por segundo, y el factor pasa de casi cuatro a exactamente dos |
| §14.8.2, «Segmentación» | «una ventana deslizante de los últimos 8 cuadros con manos detectadas» | 15 cuadros |
| §14.8.2, las dos acciones previstas | «(a) alinear la frecuencia, enviando a 15 cuadros por segundo» como acción prevista | Está hecha: es el valor por defecto del cliente |

---

## Lo que no escribí, y por qué

**La grilla de tiempo real de §14.8.2.** La medición existe y es grande: en la configuración de
la aplicación la exactitud de punta a punta pasa de 12,0 % a 28,8 % con el modelo nuevo, y la
mejor configuración medida, de 55,6 % a 68,7 %; la que el sistema adopta hoy da 68,4 %. Está
redactada en `2026-11-27_umbrales_deteccion.md`, «Fragmento para agregar al final de §14.8.2».
No la pasé en limpio porque reescribe la sección entera, cambia el sentido de la Tabla 25 y
toca el Resumen y las conclusiones, que hoy dicen que el desempeño en vivo «no se cuantificó».
Esa frase sigue siendo cierta —son mediciones por simulación sobre LSA64, no en vivo— pero el
documento pasaría a tener una cifra de punta a punta donde hoy dice que no la tiene. Es una
decisión de los dos, no un arreglo.

**El techo del 68,4 %.** Si esa grilla entra, hay que decir también que es un techo: el modelo
servido se entrenó con características extraídas en modo de video y el servidor las extrae en
modo de imagen, porque hoy comparte una única instancia del detector entre todas las conexiones
(`common/features.py:94-107`). Mientras eso siga así, la aplicación queda por debajo de la cifra
simulada. Es la limitación principal del sistema en tiempo real, y reemplaza a la que §11.5
señala hoy. El fragmento para el futuro del proyecto está en
`2026-12-03_correccion2_14.6.5.md`.

---

## De dónde salen las cifras de §14.8, y con qué configuración se midieron

Los reportes que §14.8.2 cita existen y están versionados: son
`ml/reports/tiempo_real_local_{verde,rojo,agua,donde}.json` y
`tiempo_real_nucleo_{...}.json`, con el detalle cuadro por cuadro, en el commit `15926f3` de la
rama **`origin/docs/tesina`**. No están en `integracion/v3-tesina-despliegue`, que es la rama en
la que estamos: por eso no aparecen al listar `ml/reports/`. Lo mismo vale para el arnés que los
produjo (`ml/clip.py`, `ml/grabar_clip.py`, `ml/medir_tiempo_real.py`, commit `66f515e`) y para
`ml/tests/test_medir_tiempo_real.py` y `tests/test_segmentacion_senas.py`.

Las dos ramas tienen, cada una, mediciones de tiempo real que la otra no tiene: la grilla sobre
LSA64 (`tiempo_real_video04_*`, `tiempo_real_imagen06_*`) está sólo en la rama de integración y
los cuatro clips sólo en la de documentación. Nunca estuvieron juntas. El tutor ya pidió fusionar
a la rama principal todo lo que el documento describe, y este es el caso más concreto.

**Las cifras verifican.** Recalculadas desde los ocho reportes: Tabla 24 da 30,7 / 28,6 / 2,1 ms
a 8 cps y 28,1 / 26,3 / 1,8 a 15; el rango por clip va de 26,6 (Verde) a 34,6 ms (Rojo); las seis
latencias de la Tabla 25 coinciden hasta el décimo de milisegundo. El «4 de 4» de la ventana
deslizante también: en los ocho pasos las predicciones por cuadro fueron todas la seña correcta
(Agua 14/14 y 33/33, Dónde 11/11 y 27/27, Rojo 13/13 y 31/31, Verde 10/10 y 26/26), sin una sola
respuesta equivocada. Los errores confiados de la segmentación por seña están tal cual: Agua
→ «Aceptar» 0,98 y 0,99; Rojo → «Fideos» 0,83 → 0,91 → 0,90 → 0,94.

**Un detalle del recuento del núcleo.** El texto dice que la segmentación por seña «pasó de 2 a
13 aciertos sobre 16», y mezcla dos bases: el 2 cuenta sólo las dos variantes de seña completa
(2 sobre 8) y el 13, las cuatro (13 sobre 16). Sobre las 16 corridas, sin recorte son 4. Dos
formas de decirlo bien: «de 4 a 13 sobre 16», o «de 2 sobre 8 a 7 sobre 8» si se compara la
misma mitad. El sentido del resultado no cambia; el número sí.

**Lo que sí desajusta: con qué configuración se midió.** El commit de los clips no tiene detrás
ni `018a389` (ventana 15, búfer 3) ni `20068f3` (modelo reentrenado sobre la extracción en modo
video). Las Tablas 24 y 25 y el experimento del núcleo se midieron, entonces, con **ventana de 8
cuadros, búfer de 10 y el modelo anterior** (83,95 % de prueba), que es la configuración que el
documento describía antes de los cambios de esta sesión. Después de ellos, §14.8.2 dice que la
sesión clasifica «una ventana deslizante de los últimos 15 cuadros» y la Tabla 25 mide una de 8,
sin que el texto lo aclare.

No lo toqué porque es una afirmación sobre la procedencia de una medición ajena. Dos salidas:

1. **Volver a correrlo**, que es lo barato y lo exacto: el arnés toma la ventana y el búfer del
   servidor (`LSA_VENTANA_INFERENCIA`, `LSA_BUFFER_SUAVIZADO`), así que basta levantar el backend
   actual y repetir los ocho pasos sobre los mismos clips. **Pero los clips no están
   versionados** —en la rama hay sólo `clips/.gitkeep`— y los reportes dicen `origen = camara:0`,
   `fecha = 2026-12-02`: están en la máquina de Lean. Si los guardó, es media hora. Si no,
   regrabar cambia la entrada y rompe la comparabilidad con el experimento del núcleo.
2. **Decirlo en una oración**, al presentar la Tabla 25: que las tres variantes se midieron con
   la ventana de 8 cuadros y el modelo anterior, antes de adoptar la ventana de un segundo, y que
   la grilla sobre LSA64 —donde la ventana de 15 es la mejor de las medidas— apunta en el mismo
   sentido que el resultado de la tabla.

La segunda alcanza para que el capítulo sea honesto. La primera es la que deja la tabla
describiendo el sistema que se entrega.

---

## El PDF de entrega del 03/12/2026, y de qué fuente salió

`docs/tesina/salida/ProvenzanoVidela20261203v01.pdf` — 135 páginas, 40 847 palabras, con
marcadores de títulos. Subido a la carpeta «1ra entrega tesina» con el nombre que pide la
facultad, el de `build/postproceso.ps1`: apellidos + fecha + versión. Queda fuera de git, como
los anteriores (`salida/ProvenzanoVidela*.pdf` está en el `.gitignore`).

**Ojo con la fuente, porque hay dos y no dicen lo mismo.** Este PDF se exportó de
`docs/tesina/Tesina-TraductorLSA-V2-correcciones.docx`, que viene del `.docx` de Lean con las
correcciones aplicadas encima. **No** de `salida/Tesina-TraductorLSA.docx`, que es lo que arma
`build/build.js` a partir de `docs/tesina/capitulos/`. Esa segunda fuente está atrasada: no tiene
§14.6.5 escrita, ni los valores por defecto nuevos, ni la numeración con campos.

Si alguien corre `postproceso.ps1` tal cual, va a regenerar el PDF desde la fuente vieja y a
perder todo eso sin que falle nada. Antes de volver a usar ese pipeline hay que poner
`capitulos/` al día, o exportar desde el `.docx` corregido como se hizo acá.
