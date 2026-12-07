"""Limpieza: de números digitales a reflectancia, máscara de nubes y normalización."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Clases de la capa SCL de Sentinel-2 que no sirven para mirar el suelo.
SCL_MALAS = (0,   # sin dato
             1,   # saturado o defectuoso
             3,   # sombra de nube
             8,   # nube, probabilidad media
             9,   # nube, probabilidad alta
             10,  # cirro
             11)  # nieve
SCL_AGUA = 6


def a_reflectancia(dn: np.ndarray, linea_base: int) -> np.ndarray:
    """Reflectancia de superficie (0 a 1). Desde el procesador 04.00 los DN traen +1000."""
    desplazamiento = 1000 if linea_base >= 400 else 0
    r = (dn.astype(np.float32) - desplazamiento) / 10000.0
    return np.clip(r, 0.0, 1.0)


def mascara_valida(scl: np.ndarray, dn: np.ndarray | None = None, margen_px: int = 3) -> np.ndarray:
    """True donde el píxel se puede usar.

    Se agranda la zona mala `margen_px` píxeles porque el borde de la nube y de su
    sombra casi nunca queda bien clasificado.
    """
    mala = np.isin(scl, SCL_MALAS)
    if dn is not None:
        mala |= (dn == 0).any(axis=0)
    if margen_px:
        mala = ndimage.binary_dilation(mala, iterations=margen_px)
    return ~mala


def con_bruma(refl: np.ndarray, valida: np.ndarray, techo_azul: float = 0.07) -> bool:
    """La capa SCL deja pasar nube fina y bruma. Un campo limpio tiene mediana de azul
    (B02) cerca de 0,04; con bruma sube a 0,09. Se descarta la fecha entera."""
    return bool(valida.any() and np.median(refl[0][valida]) > techo_azul)


def fraccion_valida(valida: np.ndarray) -> float:
    return float(valida.mean())


def estadisticas(muestras: list[np.ndarray], validas: list[np.ndarray]) -> dict:
    """Media y desvío por canal, solo con píxeles válidos. Se guardan junto al modelo."""
    apilado = np.concatenate([m[:, v] for m, v in zip(muestras, validas)], axis=1)
    return {"media": apilado.mean(axis=1).tolist(),
            "desvio": (apilado.std(axis=1) + 1e-6).tolist()}


def normalizar(x: np.ndarray, est: dict) -> np.ndarray:
    media = np.asarray(est["media"], dtype=np.float32)[:, None, None]
    desvio = np.asarray(est["desvio"], dtype=np.float32)[:, None, None]
    return (x - media) / desvio
