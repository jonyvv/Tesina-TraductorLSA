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
| `2026-12-03_correccion2_14.6.5.md` | Corrección 2 del tutor (la única bloqueante que la V2 dejó abierta): el texto para §14.6.5 con el LOSO de la extracción nueva (88,0 % ± 4,8; +7,0 puntos contra la corrida en el mismo equipo; 85,3 % sobre los 3200 videos), más los fragmentos para alinear §14.9, §14.10 y el punto 2 del futuro del proyecto. |
| `2026-12-03_modelo_servido_y_defaults.md` | El documento al día con el modelo que el backend sirve (86,90 %) y con los valores por defecto del 28/11: §10.2, §10.3, Tabla 14, §14.3, §14.5 y los seis lugares que describían 8 cps, ventana 8 y búfer 10. Incluye el problema de procedencia de las figuras y de dónde salen las cifras de §14.8, que se midieron en otra rama y con la configuración anterior. |
| `fichas_senas/` | Las 20 señas del protocolo de prueba en vivo, 6 cuadros cada una, extraídos de los videos de LSA64 (sujeto 01). Referencia para hacer las señas frente a la cámara; si se usan como figura, corresponde atribuir a LSA64 (Ronchetti et al., 2016). |

## Convenciones

- Toda cifra que aparezca acá tiene que poder rastrearse a un reporte en `ml/reports/` o a un script de `ml/`. Si una cifra no tiene de dónde salir, no se usa en el documento.
- Las mediciones por simulación se nombran como tales. No se presentan como mediciones en vivo.
