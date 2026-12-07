# Cómo se etiqueta

Una etiqueta dice, píxel por píxel (10 m), una de tres cosas:

| Valor | Significado |
|---|---|
| 0 | Con agua: el lote está bien regado en ese punto |
| 1 | Secón: punto seco dentro de un arrozal que se está regando |
| 255 | No se sabe o no aplica: fuera de arrozal, nube, o follaje que ya tapa el agua |

El modelo solo aprende de los píxeles 0 y 1. Todo lo que queda en 255 se ignora al
entrenar y al medir.

## Las cinco etapas

Es el mismo orden que usa el trabajo de referencia. Hoy solo está hecha la primera.

1. **Propuesta automática.** `python -m secones.etiquetar` marca agua y secones con
   índices espectrales. Nadie la ha mirado.
2. **Revisión técnica.** Una persona abre la propuesta sobre la imagen y corrige lo evidente.
3. **Confirmación en campo.** Alguien va al lote, o lo conoce, y dice si el secón es real.
   Tiene que ser a menos de 48 horas de la fecha de la imagen: un secón se riega y desaparece.
4. **Validación final.** Quien responde por el campo da el visto bueno.
5. **Consolidación.** `python -m secones.etiquetar --aplicar-revision` escribe `etiqueta.tif`.

## Cómo sale la propuesta

Primero se decide qué es arrozal, usando todas las fechas de la zona: un píxel es
arrozal si se inundó en alguna fecha (MNDWI > 0) y estuvo verde en otra (NDVI > 0,6).
Se saca el agua permanente y se rellenan los huecos, para que un secón rodeado de
agua quede dentro del lote.

Después, en cada fecha y solo dentro del arrozal:

- **Con agua** si MNDWI > 0.
- **Secón** si MNDWI < −0,10, el follaje todavía no tapa el suelo (NDVI < 0,5) y hay
  agua a menos de 50 m. Se descartan las líneas de un píxel de ancho (bordos) y las
  manchas de menos de 4 píxeles.
- **255** en cualquier otro caso.

Los umbrales están al inicio de `secones/etiquetas.py`. Son puntos de partida: no
están calibrados con datos de campo.

## Lo que la propuesta no puede saber

- **Lote sin regar o secón.** Un lote vecino que todavía no recibió agua se ve igual
  que un secón grande. La regla de los 50 m reduce el error, no lo elimina.
- **Etapa avanzada.** Cuando el cultivo cierra, el índice de agua deja de servir y la
  propuesta queda vacía. Para esa etapa las etiquetas tienen que venir de campo.
- **Bordos y caminos.** A 10 m se mezclan con el agua de los costados.
- **Bruma.** Una nube fina que no se descartó puede borrar agua o inventar secones.

## Cómo revisar en QGIS

1. Abre `bandas.tif` de la muestra (color natural: bandas 3, 2, 1) y encima
   `etiqueta_propuesta.geojson`.
2. Guarda una copia del GeoJSON como `etiqueta_revisada.geojson` en la misma carpeta.
3. En cada polígono cambia el campo `estado`:
   - `confirmada`: es un secón.
   - `rechazada`: tiene agua, la propuesta se equivocó.
   - Si dibujas uno que faltaba, ponle `agregada`.
   - Si lo dejas en `propuesta`, ese polígono no se usa para entrenar.
4. Llena `revisor`, `fecha_campo` (si hubo visita) y `nota`.
5. Corre `python -m secones.etiquetar --aplicar-revision`.

Al entrenar, una muestra con `etiqueta.tif` siempre gana sobre su propuesta. Las
propuestas sin revisar solo entran con `--permitir-propuestas`, que existe para
probar que el flujo corre de punta a punta.
