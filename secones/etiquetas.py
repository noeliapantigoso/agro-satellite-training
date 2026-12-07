"""Etiquetado: propuesta automática por índices y aplicación de la revisión humana.

Clases de la etiqueta (un valor por píxel):
  0    con agua (bien regado)
  1    secón (seco dentro de un arrozal que se está regando)
  255  no se sabe o no aplica: fuera de arrozal, nube, o follaje que ya tapa el agua

La propuesta es solo la etapa 1 del flujo. No es verdad de campo: ver docs/ETIQUETADO.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import from_bounds
from rasterio.warp import transform_geom
from scipy import ndimage

from . import indices

AGUA, SECON, IGNORAR = 0, 1, 255

# Umbrales de la propuesta. Son puntos de partida, no valores calibrados en campo.
U_AGUA = 0.0        # MNDWI por encima: hay lámina de agua visible
U_SECO = -0.10      # MNDWI por debajo: claramente sin agua
U_FOLLAJE = 0.50    # NDVI por encima: el cultivo ya tapa el suelo, el índice no decide
U_VERDE = 0.60      # NDVI que debe alcanzar un arrozal en alguna fecha
CERCA_PX = 5        # un secón está a menos de 50 m de agua; más lejos es un lote sin regar
MIN_ARROZAL_PX = 20
MIN_SECON_PX = 4


def _quitar_chicos(mascara: np.ndarray, minimo: int) -> np.ndarray:
    rotulos, n = ndimage.label(mascara)
    if n == 0:
        return mascara
    tam = ndimage.sum(mascara, rotulos, range(1, n + 1))
    return np.isin(rotulos, 1 + np.flatnonzero(tam >= minimo))


def mascara_arrozal(serie: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Arrozal = píxel que se inundó en alguna fecha y estuvo verde en otra.

    `serie` es la lista de (reflectancia, valida) de todas las fechas de una zona.
    Se descarta el agua permanente (canales, reservorios) y se cierran los huecos
    para que un secón rodeado de agua quede dentro del lote.
    """
    agua = np.stack([(indices.uno(r, "MNDWI") > U_AGUA) & v for r, v in serie])
    verde = np.stack([(indices.uno(r, "NDVI") > U_VERDE) & v for r, v in serie])
    vistas = np.stack([v for _, v in serie]).sum(axis=0)
    permanente = (agua.sum(axis=0) == vistas) & (vistas > 1)
    arrozal = agua.any(axis=0) & verde.any(axis=0) & ~permanente
    arrozal = ndimage.binary_closing(arrozal, iterations=2)
    arrozal = ndimage.binary_fill_holes(arrozal) & ~permanente
    return _quitar_chicos(arrozal, MIN_ARROZAL_PX)


def proponer(refl: np.ndarray, valida: np.ndarray, arrozal: np.ndarray) -> np.ndarray:
    """Propuesta de etiqueta para una fecha."""
    mndwi = indices.uno(refl, "MNDWI")
    ndvi = indices.uno(refl, "NDVI")
    usable = arrozal & valida & (ndvi < U_FOLLAJE)
    agua = usable & (mndwi > U_AGUA)
    cerca_de_agua = ndimage.binary_dilation(agua, iterations=CERCA_PX)
    seco = usable & (mndwi < U_SECO) & cerca_de_agua
    seco = ndimage.binary_opening(seco)          # saca los bordos de un píxel de ancho
    seco = _quitar_chicos(seco, MIN_SECON_PX)
    etiqueta = np.full(refl.shape[1:], IGNORAR, dtype=np.uint8)
    etiqueta[agua] = AGUA
    etiqueta[seco] = SECON
    return etiqueta


def a_poligonos(etiqueta: np.ndarray, caja, crs) -> dict:
    """Polígonos de los secones propuestos, en WGS84, listos para revisar en QGIS."""
    alto, ancho = etiqueta.shape
    t = from_bounds(*caja, ancho, alto)
    elementos = []
    for i, (geom, _) in enumerate(features.shapes((etiqueta == SECON).astype(np.uint8),
                                                  mask=etiqueta == SECON, transform=t), start=1):
        area = float(np.sum(features.rasterize([geom], (alto, ancho), transform=t)) * 100)
        elementos.append({"type": "Feature", "geometry": transform_geom(crs, "EPSG:4326", geom),
                          "properties": {"id": i, "clase": "secon", "estado": "propuesta",
                                         "area_m2": area, "revisor": None,
                                         "fecha_campo": None, "nota": None}})
    return {"type": "FeatureCollection", "features": elementos}


def aplicar_revision(propuesta: np.ndarray, revision: dict, caja, crs) -> np.ndarray:
    """Convierte la propuesta en etiqueta definitiva según lo que marcó la revisión.

    estado del polígono:
      confirmada             se queda como secón
      rechazada              se vio en campo que tiene agua: pasa a 0
      agregada               secón que la propuesta no vio: pasa a 1
      propuesta (sin tocar)  nadie la miró: pasa a 255 y no se entrena con ella
    """
    alto, ancho = propuesta.shape
    t = from_bounds(*caja, ancho, alto)
    etiqueta = propuesta.copy()
    etiqueta[etiqueta == SECON] = IGNORAR
    destino = {"confirmada": SECON, "agregada": SECON, "rechazada": AGUA}
    for f in revision["features"]:
        valor = destino.get(f["properties"].get("estado"))
        if valor is None:
            continue
        geom = transform_geom("EPSG:4326", crs, f["geometry"])
        zona = features.rasterize([geom], (alto, ancho), transform=t).astype(bool)
        etiqueta[zona] = valor
    return etiqueta


def leer_etiqueta(carpeta: Path, permitir_propuestas: bool) -> tuple[np.ndarray, str] | None:
    """Etiqueta revisada si existe; si no, la propuesta solo cuando se permite."""
    for nombre, origen in (("etiqueta.tif", "revisada"), ("etiqueta_propuesta.tif", "propuesta")):
        ruta = carpeta / nombre
        if ruta.exists() and (origen == "revisada" or permitir_propuestas):
            with rasterio.open(ruta) as src:
                return src.read(1), origen
    return None


def guardar_poligonos(ruta: Path, coleccion: dict):
    ruta.write_text(json.dumps(coleccion, ensure_ascii=False) + "\n")
