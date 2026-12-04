# Sesión 03/12/2026 — Las fuentes del repositorio contra el `.docx` y contra el código

Qué se hizo: comparar `docs/tesina/capitulos/` contra el texto del `.docx` (versión del 03/12/2026, leída desde Drive) y contra los reportes de `ml/reports/`, y poner las fuentes al día. **No se tocó ninguna figura ni leyenda**, y el `.docx` no se modificó: el acceso a ese archivo es de sólo lectura.

Método: 658 párrafos del `.docx` contra 573 de las fuentes, emparejados por similitud. Antes: 404 idénticos y 40 con cifras distintas. Después: 412 idénticos y 3 con cifras distintas que no son del código (referencias a secciones y una cita bibliográfica).

## 1. El diagnóstico: las fuentes estaban una iteración atrás

El `.docx` ya informa la **configuración definitiva** (dropout 0,4 y descarte de cuadros 0,30) como resultado principal; las fuentes todavía informaban la de referencia. La decisión estaba anotada como pendiente en el propio capítulo 14:

> PENDIENTE (decisión de los autores): si esta configuración queda como la definitiva, el resultado principal de la tesina pasa a ser 81,7 % ± 7,9 %…

Ese `PENDIENTE` ya no está en el `.docx`, y el documento informa 81,7 % en todas partes: la decisión está tomada. Se propagó en las fuentes y se eliminó el marcador. Es lo único que se borró; no se tocó ninguna otra cosa.

## 2. Lo que se cambió, y contra qué reporte se verificó

Cada cifra se verificó contra `ml/reports/`, no se copió del `.docx`.

| Dónde | Antes | Ahora | Verificado contra |
|---|---|---|---|
| Resumen, §14.2, §14.9, §14.10, Cap. 5, conclusiones | 79,8 % ± 8,9 % | **81,7 % ± 7,9 %** | `loso_do40_fd30.json` (0,8168 ± 0,0792) |
| §14.2, exactitud agrupada y duración | 79,9 %, 55 min | **81,8 %**, 53 min | ídem (0,8183; 3203 s) |
| §14.2, tabla LOSO completa | particiones de referencia | las diez de la definitiva | ídem, campo `folds` |
| §14.3, curva del modelo servido | 2,55 → 0,16; mejor época 11 (81,6 %); corte 19 | **2,73 → 0,12; mejor época 19 (84,0 %); corte 27** | `modelo_lsa64_lstm.imagen06.json` |
| §14.3, exactitud de prueba | 81,25 % | **83,95 %** | ídem |
| §14.4, mediana por clase | 81,4 %; 34 sobre 80 %; 18 sobre 90 %; 8 bajo 60 % | **84,0 %; 40; 20; 5** | `loso_do40_fd30.json`, `accuracy_por_clase` |
| §14.4.1, una mano / bimanuales | 81,9 % / 76,4 %; 574 errores, 170 cruzados | **83,2 % / 79,4 %; 520, 160** | recalculado sobre las predicciones del LOSO |
| §14.5, correlación retención-exactitud | 0,68 | **0,62** | recalculado: retención por sujeto del caché contra la exactitud por partición |
| §14.7.1, tabla y texto de la línea base | +1,6 puntos, 7 de 10 personas | **+3,5 puntos, 8 de 10** | `comparacion_definitiva_rf.json` (nuevo) |
| §14.7.1, pruebas pareadas | Wilcoxon p = 0,20; McNemar p = 0,04 (2021/353/488) | **p = 0,02; p < 0,001 (2044/322/496)** | ídem |
| §14.7.1, acuerdo y por clase | 75,5 %; 33/23/8 | **76,2 %; 33/24/7** | ídem |
| §14.7.1, interpretación | el bosque alcanza el 97,9 % | **95,7 %** | ídem |
| §14.7.2, correlaciones de movimiento | r = -0,21 (p = 0,10); r = -0,14 (p = 0,27); tercios −1,6 / +3,2; p = 0,94 | **p = 0,09; r = -0,08 (p = 0,54); +1,2 / +3,9; p = 0,87** | `movimiento_definitiva_rf.json` (nuevo) |
| §13.1, pruebas automatizadas | 116 | **135** | `pytest tests/ ml/tests/ --collect-only` |

## 3. Dos problemas de procedencia que la comparación destapó

**`comparacion_bilstm_rf.json` no compara la BiLSTM contra el bosque aleatorio.** Su contenido es `modelo_a: BiLSTM-v2` contra `modelo_b: BiLSTM-v1` (`loso_v2_gpu.json` contra `loso_ref_gpu.json`). El nombre del archivo dice otra cosa. La comparación que §14.7.1 informa no existía como reporte: se generó ahora como `comparacion_definitiva_rf.json`, con `ml/comparar_modelos.py --a loso_do40_fd30.json --b baseline_rf_loso.json`, y reproduce exactamente las cifras del `.docx` (3,48 puntos, 2044/322/298/198, 76,2 % idénticas). La procedencia de esa sección queda cerrada.

**`ml/analizar_movimiento.py` toma ese archivo por defecto.** Su `--comparacion` apunta a `comparacion_bilstm_rf.json`, de modo que el análisis de §14.7.2 —que busca dónde se concentra la ventaja de la red *sobre el bosque*— se calculó contra la comparación de v2 contra v1. Se volvió a correr con la comparación correcta y las cifras cambiaron, aunque no la conclusión: la ventaja sigue sin explicarse por cuánto se mueve la seña. **Queda por decidir si se corrige el default del script o se renombra el reporte**; es un cambio de código y no se hizo.

## 4. Una cifra del `.docx` que el código no sostiene

> El proyecto cuenta con **222 pruebas automatizadas**…

No hay 222. `pytest tests/ ml/tests/` recolecta y pasa **135**, y hay 133 funciones `test_` en los dos directorios. En las fuentes quedó 135; en el `.docx` hay que corregirlo a mano.

## 5. Lo que queda desfasado a propósito

Las fuentes y el `.docx` están ahora en el mismo estado: el de la configuración definitiva. **El código está más adelante que los dos**, porque el 28/11 se reentrenó el modelo servido sobre la extracción con seguimiento de video (ver `2026-11-27_umbrales_deteccion.md`). Propagar eso mueve el resultado principal a 88,0 % ± 4,8 y el modelo servido a 86,90 %, y es la decisión pendiente número 1 de esa nota. No se aplicó a medias a propósito: media propagación dejaría el capítulo 14 informando un LOSO de una extracción y un modelo servido de otra.

Los fragmentos para cuando se tome esa decisión ya están redactados: §10.2, §10.3, dos filas de la Tabla 11, §14.3 y §14.5 en la sección 8 de `2026-11-27_umbrales_deteccion.md`.

## 6. Diferencias que quedan y no son del código

Tres, todas menores: una referencia a «sección 14.6» que en el `.docx` es «14.6.4», un número de página en una cita de Ronchetti et al. (2016a) y la redacción de §14.9 sobre Marais et al., que en el `.docx` cita 97 % y 74 % y en las fuentes dice «cercanos al 99 % o en torno al 75 %». Ninguna depende del repositorio.
