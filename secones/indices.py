"""Índices espectrales derivados de las diez bandas de Sentinel-2."""
from __future__ import annotations

import numpy as np

from .fuentes import BANDAS

INDICES = ["NDVI", "NDWI", "MNDWI", "NDMI", "NIR_SWIR", "CLOROFILA", "NDRE", "EVI", "BSI", "GNDVI"]


def _nd(a, b):
    return (a - b) / (a + b + 1e-6)


def calcular(refl: np.ndarray) -> np.ndarray:
    """Recibe (10, alto, ancho) en reflectancia y devuelve (10, alto, ancho) de índices."""
    b = {n: refl[i] for i, n in enumerate(BANDAS)}
    azul, verde, rojo, nir, swir = b["B02"], b["B03"], b["B04"], b["B08"], b["B11"]
    borde = b["B05"]
    idx = {
        "NDVI": _nd(nir, rojo),                       # vigor de la vegetación
        "NDWI": _nd(verde, nir),                      # agua libre (McFeeters)
        "MNDWI": _nd(verde, swir),                    # agua libre, aguanta mejor el follaje
        "NDMI": _nd(b["B8A"], swir),                  # humedad del dosel
        "NIR_SWIR": np.clip(nir / (swir + 1e-6), 0, 10) / 10,
        "CLOROFILA": np.clip(nir / (borde + 1e-6) - 1, 0, 10) / 10,   # CI de borde rojo
        "NDRE": _nd(nir, borde),
        "EVI": np.clip(2.5 * (nir - rojo) / (nir + 6 * rojo - 7.5 * azul + 1 + 1e-6), -1, 1),
        "BSI": _nd(swir + rojo, nir + azul),          # suelo desnudo
        "GNDVI": _nd(nir, verde),
    }
    return np.stack([idx[n] for n in INDICES]).astype(np.float32)


def uno(refl: np.ndarray, nombre: str) -> np.ndarray:
    return calcular(refl)[INDICES.index(nombre)]
