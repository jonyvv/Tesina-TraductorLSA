# Plan para la versión 03 de la tesina

_Armado el 7/12/2026 sobre los dos documentos nuevos del Drive (carpeta «1ra entrega tesina»):_

- **«Tesina Traductor LSA — Qué corregir para la versión 03.docx»** (7/12, Marcelo Palma):
  siete correcciones con el texto exacto de cada cambio y una lista de control.
- **«Seguimiento de correcciones — Tesina Traductor LSA (V2).xlsx»** (7/12): dos hojas,
  los 8 pendientes de la V2 y el estado de las 8 correcciones de la V1.

La buena noticia del seguimiento: de las 8 correcciones de la V1, **7 están resueltas**. La única
«mal resuelta» es la división del trabajo, y es la corrección 1 de esta tanda. El tutor dice que
con las siete hechas la tesina **queda lista para pedir la defensa**, y no vuelve a mencionar la
extensión ni el interlineado (las dos decisiones abiertas de `PENDIENTES.md`).

---

## 0. Antes de tocar nada: fijar la línea de base

**Quién:** Leandro. **Cuánto:** 15 minutos. **Bloquea todo lo demás.**

La V2 que se entregó **se armó con cambios sin commitear**. Hoy el árbol de trabajo tiene
modificados `README.md`, seis capítulos, `PENDIENTES.md`, `TAREAS_PENDIENTES.md`, la figura de la
curva de entrenamiento y el `.docx`/`.pdf` de salida; el último commit (`60e6c20`) todavía
describe el modelo de la V1. Eso en realidad **juega a favor** —media corrección 2 es revertir
esos cambios—, pero sólo si antes queda registrado qué fue lo entregado.

1. Commitear el árbol tal como está, con un mensaje del tipo
   `docs(tesina): la V2 tal como se entrego el 4/12`. Es el punto al que hay que volver para
   saber qué decía la V2.
2. Guardar el PDF entregado con su nombre: `docs/tesina/salida/ProvenzanoVidela20261204v01.pdf`
   (hoy es `Tesina-TraductorLSA.pdf`, y `TesinaLSA.pdf` es el mismo archivo duplicado).
3. Borrar los duplicados que quedaron sueltos: `TesinaLSA.pdf` y `Tesina-TraductorLSA-V2.2.docx`.

---

## 1. Corrección 1 — Anteproyecto y división del trabajo

**Quién:** Leandro. **Cuánto:** 1 hora. **Necesita un dato tuyo** (ver «Decisiones», D1).

| # | Qué | Dónde |
|---|---|---|
| 1.1 | Restituir el punto 10.1 en el documento «Anteproyecto» del Drive, con el texto exacto que da el tutor (red neuronal a Provenzano, aplicación web a Videla) | Drive |
| 1.2 | Revertir el commit `7a93854` («los roles de recursos humanos estaban invertidos»), que hizo en el repo el mismo cambio que hay que deshacer en el Drive | `docs/anteproyecto/anteproyecto.md` |
| 1.3 | Regenerar `anteproyecto-v3.docx` si el `.docx` del repo tiene que seguir al `.md` | `docs/anteproyecto/build.js` |
| 1.4 | Reemplazar la oración de la sección 7.2 por el texto que da el tutor, **más una oración con el motivo real de la inversión de roles y el mes en que pasó** | `docs/tesina/capitulos/16_cap07_metodologia.md:27` |
| 1.5 | Agregar la fila que da el tutor a la Tabla 1 (`{#tab:desvios}`) | `docs/tesina/capitulos/02_introduccion.md:64` |

La oración siguiente del párrafo de 7.2 («Más allá del reparto, las decisiones de alcance…») no se toca.

---

## 2. Corrección 2, paso 1 — Volver a servir el modelo de la V1

**Quién:** Jonatan (el servicio corre en su equipo), con Leandro en el backend. **Cuánto:** 1 hora.

El `.pt` de la V1 **ya está en el repo**, no hay que reentrenar nada:
`backend/models/modelo_lsa64_lstm.imagen06.pt` (el de 83,95 % sobre S01 y S02).

| # | Qué | Dónde |
|---|---|---|
| 2.1 | Servir el modelo `imagen06`: o se apunta `LSA_MODELO` a ese archivo, o se intercambian los `.pt`/`.json` | `backend/app/main.py:51-54` |
| 2.2 | **Bajar el umbral de detección del servidor de 0,4 a 0,6.** Hoy el servidor extrae en modo de imagen (bien) pero con umbral 0,4 (mal): es la otra mitad de la incoherencia que señala el tutor, y el documento no la menciona | `common/features.py:92` (`DEFAULT_DETECTION_CONFIDENCE`) |
| 2.3 | Verificar en `/model/info` que el servicio informa el modelo correcto, y correr la suite | `pytest` |

Ojo con 2.2: `DEFAULT_RUNNING_MODE` ya está en `IMAGE`, así que **el único valor que quedó del
barrido es el umbral**. Si se sirve el modelo de la V1 con umbral 0,4, la combinación sigue sin
estar evaluada.

---

## 3. Corrección 2, paso 2 — Los siete cambios (a–g) en las fuentes

**Quién:** Leandro. **Cuánto:** 2 horas.

Cinco de los siete son **deshacer** los cambios sin commitear del paso 0. Uno es editar un párrafo
y uno es texto nuevo.

| Cambio del tutor | Qué es en el repo | Dónde |
|---|---|---|
| **a** 2185/291/626 → 2014/256/592 | revertir | `22_cap10_modelo.md:23` |
| **b** borrar las dos filas de la Tabla 14 + nota al pie | revertir las dos filas y **agregar** la oración que da el tutor | `22_cap10_modelo.md:49-50` |
| **c** época 16/24 → 19/27 | revertir | `22_cap10_modelo.md:52` |
| **d** 14.3 completa + Figura 14 de la V1 | revertir los tres párrafos de 14.3 **y** la figura: `git checkout -- docs/tesina/figuras/fig_curva_entrenamiento.png` deja la de la V1 (la commiteada en `446ff11`) | `26_cap14_resultados.md:45-51` + `figuras/` |
| **e** sacar «—sobre la extracción de la sección 14.6.5, posterior a esta medición—» | revertir | `26_cap14_resultados.md`, último párrafo de 14.6.3 |
| **f** párrafo nuevo con el 86,90 % y el McNemar en 14.6.5 | **texto nuevo**, pero no hay que redactarlo: es casi textual el que hoy está en 14.3 y que (d) saca de ahí. Va antes del último párrafo de 14.6.5 | `26_cap14_resultados.md` |
| **g** sacar «y el modelo entrenado sobre la extracción anterior» | el párrafo «Una aclaración sobre la configuración…» **se queda**; se le edita esa frase | `26_cap14_resultados.md`, 14.8.2 |

**Lo que NO se revierte, aunque esté en el mismo diff sin commitear** (el tutor lo dice explícito,
y hay que tener cuidado de no barrerlo con un `git checkout` del capítulo entero):

- la sección **14.6.5** completa (tabla por persona, 88,0 % ± 4,8 %, 85,3 % sobre los 3200 videos);
- el párrafo nuevo de **14.5** («La asociación se verificó después por intervención…»);
- el **punto 2 del «Futuro del proyecto»** y los párrafos de **14.9** y **14.10** que se alinearon
  con 14.6.5;
- las líneas de `21_cap09`, `23_cap11` y `24_cap12` que dicen **15 cuadros por segundo** y
  **búfer de 3**: describen el cliente y el servidor, no el modelo, y siguen siendo ciertas.

---

## 4. Corrección 4 — La referencia a la «sección 15»

**Quién:** Leandro. **Cuánto:** 2 minutos.

Último párrafo de 14.6.5 (`26_cap14_resultados.md:214`): «(sección 15)» → «(apartado “Futuro del
proyecto”)».

---

## 5. Corrección 3 — La ventana de 15 cuadros y el búfer de 3

**Quién:** Leandro. **Cuánto:** 20 minutos por el camino corto, media jornada por el largo.
**Necesita una decisión tuya** (D2).

El tutor da dos caminos según si existe el reporte de esa medición. **Existe, pero no es el que él
imagina**: `ml/reports/tiempo_real_imagen06_span.json` y `tiempo_real_video04_span.json` miden
ventana y búfer, pero por **simulación** sobre las secuencias de S01 y S02 del conjunto, no con
alguien haciendo señas frente a la cámara. Su tabla pide «señas probadas / señas reconocidas /
quién las hizo», que es una prueba en vivo. Y, peor, **la simulación no respalda la frase que hay
que justificar**:

| Configuración (15 cps, modelo de la V1) | Exactitud final | Reporte |
|---|---|---|
| Ventana **8**, búfer 3 | **55,6 %** | `tiempo_real_imagen06_mejor.json` |
| Ventana **15**, búfer 3 | 47,1 % | `tiempo_real_imagen06_span.json` |

Con el modelo de la V1 —el que hay que volver a servir— **la ventana de 8 mide mejor que la de 15**.
El «más del doble» de la sección 11.5 sale de comparar la configuración vieja completa (ventana 8,
búfer 10, 8 cps) contra la nueva completa (ventana 15, búfer 3, 15 cps): lo que mejoró fueron los
cuadros por segundo y el búfer, **no la ventana**. El tutor tiene razón.

**Camino corto (recomendado):** tomar la rama «si no tienen el reporte» y hacer los dos cambios de
texto que él escribe, tal cual:

- `23_cap11_backend.md:92` (sección 11.5): sacar «Las dos longitudes se midieron… reconoce más del
  doble de las señas» y dejar sólo la frase de configuración por entorno.
- `23_cap11_backend.md:73` (sección 11.4.2): «El tamaño del búfer se eligió midiendo, junto con la
  longitud de la ventana (sección 14.8.2), y es configurable con…» → «El tamaño del búfer es
  configurable con…».

**Camino largo:** hacer la prueba en vivo que la tabla pide. Está el protocolo armado en
`docs/cowork/fichas_senas/` (20 señas, 6 cuadros cada una). Son dos pasadas de 20 señas —una con
ventana 8 y búfer 10, otra con ventana 15 y búfer 3— con el backend de Jonatan arriba. Da el dato
que falta, pero si confirma lo que dice la simulación, abre la pregunta de por qué se sirve la
ventana de 15 (ver D3).

---

## 6. Corrección 5 — Abstract en inglés

**Quién:** Leandro. **Cuánto:** 2 horas.

| # | Qué | Dónde |
|---|---|---|
| 6.1 | Capítulo nuevo `012_abstract.md`: traducción de los **cuatro párrafos** del Resumen, sin agregar ni quitar nada, y una línea `Keywords:` con las **ocho** palabras clave traducidas | `docs/tesina/capitulos/` |
| 6.2 | Registrarlo en el orden del documento, como `{ tipo: "front", archivo: "012_abstract.md" }` justo después de `01_resumen.md` | `docs/tesina/build/build.js:60` |
| 6.3 | Confirmar que sale en el índice general (el build lo arma, pero hay que mirarlo en el Word) | `salida/` |

---

## 7. Corrección 6 — El repositorio público

**Quién:** Jonatan (es el dueño del repo y el único que puede cambiar la rama por defecto) y
Leandro. **Cuánto:** 1 hora.

Lo que se ve hoy en `github.com/jonyvv/Tesina-TraductorLSA` y por qué el tutor dice que está viejo:

- **La rama por defecto es `test`**, con 14 commits y el README del prototipo. `main` sí está al
  día (43 commits, 3/12), pero no es la que se abre al entrar.
- `LICENSE` y `.github/workflows/pruebas.yml` **existen sólo en la rama `docs/tesina`**: no están
  ni en `main` ni en `test`.
- `docs/tesina` está **30 commits adelante** de `origin/main`.

| # | Qué | Quién |
|---|---|---|
| 7.1 | Mergear `docs/tesina` en `main` y pushear (eso lleva `LICENSE` y la integración continua) | Leandro |
| 7.2 | **Cambiar la rama por defecto de `test` a `main`** en Settings → General del repo | Jonatan |
| 7.3 | Verificar los seis puntos de la lista del tutor en la página de `main` | Leandro |
| 7.4 | README: agregar los dos resultados (81,7 % ± 7,9 % / 73,2 % y 88,0 % ± 4,8 % / 85,3 %), la cantidad de pruebas con el comando para correrlas, las dos direcciones públicas de la Tabla 17, el enlace al prototipo de Shadow026 y la licencia MIT (esta última ya está) | Leandro |
| 7.5 | **Confirmar que las pruebas son 225.** `grep -c "def test_"` da 219 funciones; con las parametrizadas probablemente colecte 225, pero hay que correr `pytest --collect-only -q` y poner el número real, en el README y en la tesina | Leandro |

Las direcciones para 7.4 salen de `25_cap13_calidad_y_despliegue.md:95-96`:
`https://frontend-theta-ten-45.vercel.app` y `https://freeing-harmless-senator.ngrok-free.dev`.

---

## 8. Armar el documento y exportar el PDF

**Quién:** Leandro. **Cuánto:** 1 hora. **Después de 1, 3, 4, 5 y 6.**

1. `node docs/tesina/build/build.js` y el `postproceso.ps1`.
2. `python docs/tesina/build/verificar.py` → tiene que dar **cero pendientes**.
3. Abrir el Word y **actualizar índices, numeración de tablas y referencias cruzadas** (es un paso
   manual que ya documentamos en el commit `2ce9f75`); revisar que la Figura 14 sea la de la V1 y
   que el Abstract esté en el índice.
4. Exportar el PDF **después del último guardado** —fue lo que falló en la V2— con el nombre
   `ProvenzanoVidelaAAAAMMDDv03.pdf` y la fecha del día.

---

## 9. Corrección 7 — La carpeta del Drive

**Quién:** Leandro y Jonatan. **Cuánto:** lo que tarde la presentación y el video.
**Es el paso más largo y el único con trabajo que todavía no existe.**

| Qué | Nombre exacto | Estado |
|---|---|---|
| PDF de la tesina, en la raíz | `ProvenzanoVidelaAAAAMMDDv03.pdf` | sale del paso 8 |
| Anteproyecto, en la raíz | `Anteproyecto` | sale del paso 1 |
| Subcarpeta | `Fuentes del proyecto` | el Word de la V03 con el mismo nombre que el PDF + el documento «Fuentes de la tesina — Traductor LSA» (ya está en el Drive, hay que moverlo) |
| Subcarpeta | `Presentación y video` | **no existe**: hay que hacer la presentación de la defensa (.pptx y .pdf) y grabar un video del sistema funcionando |
| Subcarpeta | `Versiones anteriores` | mover `Tesina-TraductorLSA-V1.docx`, `Tesina-TraductorLSA-v2.docx` y `ProvenzanoVidela20261204v01.pdf` |

En la raíz tiene que quedar **un solo PDF** de la tesina.

---

## 10. Cierre

**Quién:** Leandro. **Cuánto:** 30 minutos.

1. Recorrer la lista de control del documento del tutor, los diez puntos.
2. Verificar que la interfaz en Vercel y el túnel de Jonatan **responden ese día**.
3. Avisarle al tutor con el enlace a la carpeta, y en el mismo mensaje hacerle las preguntas que
   quedaron abiertas (ver abajo).
4. Actualizar `PENDIENTES.md` y `TAREAS_PENDIENTES.md`, y la nota del proyecto en el Cerebro.

---

## Decisiones que necesito de vos

| # | Decisión | Por qué |
|---|---|---|
| **D1** | **El motivo real de la inversión de roles y el mes en que pasó.** | El tutor deja ese texto entre corchetes; es el único dato del plan que no está en ningún archivo. |
| **D2** | Corrección 3: ¿camino corto (dos cambios de texto) o prueba en vivo con las 20 señas? | El camino corto es lo que él pide y son 20 minutos. El largo da el dato pero puede abrir D3. |
| **D3** | ¿Se vuelve también la ventana a 8 y el búfer a 10, o se sirve la de 15? | Con el modelo de la V1 restituido, la ventana de 8 mide 8,5 puntos mejor que la de 15 (55,6 % contra 47,1 %). El tutor no lo pidió —sólo pide sacar la afirmación— pero deja el sistema sirviendo una configuración que no es la mejor medida. Yo lo plantearía en el mensaje de entrega en lugar de cambiarlo por cuenta nuestra: cambiar la ventana arrastra texto en 11.4.2, 11.5 y 14.8.2. |
| **D4** | Presentación y video: ¿quién los hace y para cuándo? | Es lo único del plan que no es editar lo que ya existe, y condiciona la fecha de entrega. |
| **D5** | ¿Preguntamos de nuevo por la extensión y el interlineado? | El tutor pidió siete correcciones y dijo que con eso queda lista: parece que las 136 páginas no le molestan. El Abstract suma una página más. Si no decís nada, lo doy por cerrado y no lo menciono. |

## Lo que conviene contarle al tutor en el mensaje de entrega

- Que el reporte de la ventana **existe** (`tiempo_real_imagen06_span.json`), que es una simulación
  y no una prueba en vivo, y que **contradice** la frase que había que respaldar: con el modelo que
  él pide restituir, la ventana de 8 mide mejor que la de 15. Es más honesto que borrar la frase y
  callarse.
- Que además del modelo había un segundo desajuste que él no vio: el servidor extraía con umbral
  0,4 (paso 2.2).
- Que `main` no estaba vieja: la rama por defecto del repositorio era `test`.

---

## Orden sugerido

```
0 (línea de base)
├── 1  anteproyecto + 7.2 + Tabla 1          ← necesita D1
├── 2  modelo servido (Jonatan)              ← en paralelo con 1
├── 3  los siete cambios a–g
├── 4  referencia a la sección 15
├── 5  ventana y búfer                       ← necesita D2
├── 6  Abstract
└── 7  repositorio público (Jonatan 7.2)     ← en paralelo con 3-6
     └── 8  build + Word + PDF
          └── 9  carpeta del Drive           ← necesita D4
               └── 10 cierre y aviso
```

Lo único que no se puede adelantar es 8 (depende de 1, 3, 4, 5 y 6) y 9 (depende de 8).
