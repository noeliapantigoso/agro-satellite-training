# agro-satellite-training

Investigación de modelos de IA sobre imágenes satelitales para el agro peruano.
Primer caso: detectar **secones** en arroz con imágenes satelitales: zonas de un lote
que se quedaron sin lámina de agua mientras el resto se riega.

> **Estado: recién empezamos.** Son 8 recortes de un solo valle, con etiquetas
> automáticas que nadie ha revisado en campo. Los números de abajo sirven para ver
> que el flujo corre de punta a punta; todavía no miden si el modelo sirve.

La idea sigue el trabajo de Adecoagro y Eryx presentado en el Congreso Argentino de
AgroInformática 2026 ([Valdés-Castro et al.](https://revistas.unlp.edu.ar/JAIIO/article/view/22763)),
adaptado a lo que hay disponible para Perú: por ahora solo Sentinel-2, que es abierto.

## Qué hay

| Paso | Archivo | Qué hace |
|---|---|---|
| Extraer | `secones/extraer.py`, `fuentes.py` | Busca fechas de Sentinel-2 L2A en el archivo público de Google Cloud y baja solo el recorte de la zona |
| Limpiar | `secones/limpieza.py` | Pasa a reflectancia, enmascara nubes y sombras, descarta fechas con bruma, normaliza por banda |
| Índices | `secones/indices.py` | NDVI, NDWI, MNDWI, NDMI y seis más |
| Etiquetar | `secones/etiquetas.py`, `etiquetar.py` | Propone agua y secones con índices, exporta polígonos para revisar y aplica la revisión |
| Modelos | `secones/modelo.py` | U-Net chica en dos versiones: `temprano` (color natural) y `multimodal` (10 bandas, 10 índices y contexto) |
| Entrenar | `secones/entrenar.py` | Parches de 32 × 32, aumentos, validación en muestras apartadas |
| Medir | `secones/metricas.py` | Precisión, recall y F1 con tolerancia de 10 m |
| Predecir | `secones/predecir.py` | Deja la capa de predicción como GeoTIFF y como imagen |

El etiquetado tiene su propia explicación en [docs/ETIQUETADO.md](docs/ETIQUETADO.md).

## Las muestras

Ocho recortes de 2,56 × 2,56 km a 10 m por píxel, en el valle Chancay-Lambayeque,
campaña 2026. Están en `muestras/`, cada uno con sus bandas, su vista en color y su
propuesta de etiqueta.

| Zona | Fechas | Con agua (30 ene) | Secón propuesto (30 ene) |
|---|---|---|---|
| Ferreñafe | 30 ene, 19 feb, 5 abr, 25 abr | 82 ha | 3,7 ha en 13 polígonos |
| Mochumí | 30 ene, 19 feb | 114 ha | 0,1 ha en 1 polígono |
| Lambayeque | 30 ene, 19 feb | 15 ha | ninguno |

Entre el 21 de diciembre y el 25 de enero no se salvó ninguna fecha: todas tenían
nubes o bruma sobre la zona. Es justo la ventana en que se inunda, así que para
seguir el riego temprano Sentinel-2 solo no alcanza.

![Propuesta de etiqueta en Ferreñafe](muestras/ferrenafe_20260130/etiqueta_propuesta.png)

Ferreñafe, 30 de enero de 2026. Azul: con agua. Marrón: secón propuesto.

## Primer resultado

Entrenando con 7 recortes y validando con el de Ferreñafe del 19 de febrero:

| Modelo | Precisión | Recall | F1 |
|---|---|---|---|
| `temprano` (solo color) | 0,05 | 1,00 | 0,09 |
| `multimodal` | 0,87 | 1,00 | 0,93 |

Cómo leerlo:

- La validación tiene **37 píxeles de secón**. Con tan poco, un número cambia mucho
  de una corrida a otra.
- El `multimodal` sale alto porque las etiquetas se hicieron con un índice (MNDWI)
  que el modelo recibe como entrada. Aprende a copiar la regla, no a ver secones.
- El `temprano` solo ve color y marca secón casi en cualquier parte seca: a 10 m el
  color no alcanza para repetir lo que ve el infrarrojo de onda corta.

Los detalles de cada corrida quedan en `modelos/*.json`.

## Por qué ahora: El Niño Costero

La campaña que empieza coincide con un evento fuera de lo común. Según el
[Comunicado Oficial ENFEN N.° 21-2026](https://enfen.imarpe.gob.pe/comunicados/)
(30 de noviembre de 2026), está vigente la **Alerta de El Niño Costero**, con magnitud
extraordinaria prevista hasta febrero de 2027 y fuerte hasta mayo.

Las muestras que hay hoy son de enero a abril de 2026. Si se siguen las mismas zonas
durante la campaña 2026-27, los datos sirven para cosas que un año cualquiera no da:

- **Comparar los mismos lotes en dos campañas.** Mismo recorte, mismo sensor, mismas
  reglas: lo que cambie entre una y otra se puede medir píxel a píxel.
- **Tener ejemplos de condiciones raras.** Un modelo entrenado solo con años normales
  no ha visto lotes anegados por lluvia o desborde, siembras corridas ni áreas que se
  dejan sin sembrar. Estos eventos pasan pocas veces y casi no hay datos etiquetados.
- **Separar agua de riego de agua de lluvia o desborde.** Para la regla de índices las
  dos se ven igual. Es un caso difícil que conviene tener etiquetado desde ahora.
- **Mapear daño.** Con la imagen de antes y la de después se puede estimar qué
  superficie quedó inundada o se perdió.

Lo que complica: con El Niño hay más nubes en la costa norte, y ya en una campaña
sin alerta se perdieron cinco semanas seguidas de imágenes. Para aprovechar el
evento hay que sumar radar (Sentinel-1) antes de que pase.

Esto es un plan, no un resultado: todavía no hay ninguna muestra de la campaña 2026-27.

## Qué falta para que sea una prueba de verdad

1. **Etiquetas de campo.** Alguien que conozca los lotes tiene que confirmar o
   rechazar los polígonos, cerca de la fecha de la imagen.
2. **Límites de lote y fecha de riego.** Sin eso no se distingue un secón de un lote
   vecino que todavía no se regó.
3. **Más fechas tempranas.** Sumar radar (Sentinel-1), que ve agua a través de las nubes.
4. **Etapa avanzada.** Cuando el arroz cierra, la propuesta automática queda vacía.

## Cómo correrlo

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m secones.extraer --zona ferrenafe --desde 2026-01-10 --hasta 2026-05-31 --max 5
.venv/bin/python -m secones.etiquetar
.venv/bin/python -m secones.entrenar --modelo multimodal --permitir-propuestas --validar ferrenafe_20260219
.venv/bin/python -m secones.predecir --modelo modelos/multimodal.pt
.venv/bin/python -m pytest
```

Las zonas se definen en `secones/zonas.json` (centro del recorte y tile de Sentinel-2).
Extraer tarda alrededor de un minuto por fecha, y las fechas nubladas se descartan
después de leerlas.

## Datos

Contiene datos modificados de Copernicus Sentinel (2026), de acceso libre.
