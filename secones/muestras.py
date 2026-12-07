"""Formato en disco de una muestra y utilidades para leerla y dibujarla.

Cada muestra es una carpeta `muestras/<zona>_<fecha>/` con:
  bandas.tif     10 bandas, reflectancia x 10000 en uint16
  valida.tif     1 = píxel usable, 0 = nube, sombra o sin dato
  meta.json      zona, fecha, escena de origen, fracción válida
  rgb.png        vista en color natural
y, después de etiquetar, los archivos que describe docs/ETIQUETADO.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds

from .fuentes import BANDAS


def guardar_tif(ruta: Path, datos: np.ndarray, caja, crs, descripciones=None, nodata=None):
    if datos.ndim == 2:
        datos = datos[None]
    n, alto, ancho = datos.shape
    with rasterio.open(ruta, "w", driver="GTiff", count=n, height=alto, width=ancho,
                       dtype=datos.dtype, crs=crs, transform=from_bounds(*caja, ancho, alto),
                       compress="deflate", predictor=2 if datos.dtype.kind in "ui" else 1,
                       nodata=nodata) as dst:
        dst.write(datos)
        for i, d in enumerate(descripciones or [], start=1):
            dst.set_band_description(i, d)


def guardar(carpeta: Path, refl: np.ndarray, valida: np.ndarray, caja, crs, meta: dict):
    carpeta.mkdir(parents=True, exist_ok=True)
    guardar_tif(carpeta / "bandas.tif", np.round(refl * 10000).astype(np.uint16), caja, crs, BANDAS)
    guardar_tif(carpeta / "valida.tif", valida.astype(np.uint8), caja, crs)
    (carpeta / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    guardar_png(carpeta / "rgb.png", rgb(refl))


def guardar_png(ruta: Path, imagen: np.ndarray, escala: int = 3):
    """Las vistas se agrandan sin suavizar para que se distinga cada píxel de 10 m."""
    im = Image.fromarray(imagen)
    im.resize((im.width * escala, im.height * escala), Image.NEAREST).save(ruta)


def leer(carpeta: Path):
    """Devuelve (reflectancia float32, valida bool, meta, perfil rasterio)."""
    with rasterio.open(carpeta / "bandas.tif") as src:
        refl = src.read().astype(np.float32) / 10000.0
        perfil = {"crs": src.crs, "caja": tuple(src.bounds)}
    with rasterio.open(carpeta / "valida.tif") as src:
        valida = src.read(1).astype(bool)
    meta = json.loads((carpeta / "meta.json").read_text())
    return refl, valida, meta, perfil


def listar(raiz: Path) -> list[Path]:
    return sorted(p.parent for p in Path(raiz).glob("*/bandas.tif"))


def rgb(refl: np.ndarray, techo: float = 0.25) -> np.ndarray:
    """Color natural (B04, B03, B02) con un estirado fijo para que las fechas se comparen."""
    c = np.stack([refl[BANDAS.index(b)] for b in ("B04", "B03", "B02")], axis=-1)
    return (np.clip(c / techo, 0, 1) ** 0.8 * 255).astype(np.uint8)


def superponer(base: np.ndarray, etiqueta: np.ndarray) -> np.ndarray:
    """Pinta la etiqueta sobre la imagen: azul = con agua, marrón = secón."""
    salida = base.astype(np.float32).copy()
    for clase, color in ((0, (40, 110, 230)), (1, (190, 95, 20))):
        m = etiqueta == clase
        salida[m] = 0.45 * salida[m] + 0.55 * np.array(color, dtype=np.float32)
    return salida.astype(np.uint8)
