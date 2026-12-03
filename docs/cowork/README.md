# Carpeta de trabajo para Claude / Cowork

Material de apoyo para redactar la tesina. **Nada de esto es texto final del documento**: son notas de sesión, cifras con su procedencia y fragmentos listos para pegar y editar.

El texto definitivo vive en `docs/tesina/capitulos/`, y el documento se arma desde ahí. Esta carpeta es insumo, no fuente.

## Qué hay

| Archivo | Qué es |
|---|---|
| `2026-11-25_brecha_tiempo_real.md` | Sesión del 24-25/11/2026: medición de la brecha entre el entrenamiento y el uso en tiempo real. Incluye fragmentos redactados para §14.8.1, §14.8.2 y el cierre del Capítulo 14. |
| `2026-11-27_umbrales_deteccion.md` | Sesiones del 27 y 28/11/2026: efecto del umbral de detección y del modo de seguimiento de MediaPipe sobre la retención de cuadros, el LOSO resultante (88,0 % ± 4,8), el reentrenamiento del modelo servido (86,9 %) y la grilla de tiempo real rehecha (12,0 % → 28,8 % en la condición de la app). Incluye los fragmentos redactados para §9.10, para una §14.6.4 nueva, para el final de §14.8.2 y para §15 (trabajo futuro: un detector por conexión en modo de seguimiento de video). |
| `2026-11-27_documento_vs_codigo.md` | Auditoría del 27/11/2026: cada afirmación comprobable del .docx contra el repositorio. Qué coincide, qué quedó atrasado y qué mediciones del repo todavía no están en el documento. |
| `2026-12-03_sincronizacion_fuentes.md` | Comparación de `docs/tesina/capitulos/` contra el `.docx` del 03/12/2026 y contra `ml/reports/`. Qué se puso al día en las fuentes, con qué reporte se verificó cada cifra, y dos problemas de procedencia que la comparación destapó. |
| `fichas_senas/` | Las 20 señas del protocolo de prueba en vivo, 6 cuadros cada una, extraídos de los videos de LSA64 (sujeto 01). Referencia para hacer las señas frente a la cámara; si se usan como figura, corresponde atribuir a LSA64 (Ronchetti et al., 2016). |

## Convenciones

- Toda cifra que aparezca acá tiene que poder rastrearse a un reporte en `ml/reports/` o a un script de `ml/`. Si una cifra no tiene de dónde salir, no se usa en el documento.
- Las mediciones por simulación se nombran como tales. No se presentan como mediciones en vivo.
