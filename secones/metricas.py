"""Métricas píxel a píxel con tolerancia espacial.

Una detección cuenta como acierto si hay secón anotado a `radio_px` píxeles o menos,
y un secón anotado cuenta como encontrado si hay detección a esa distancia. Con
Sentinel-2 un píxel son 10 m, la tolerancia que usa el trabajo de referencia.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .etiquetas import IGNORAR, SECON


def con_tolerancia(prediccion: np.ndarray, verdad: np.ndarray, radio_px: int = 1) -> dict:
    """Devuelve los conteos para poder sumarlos entre imágenes antes de dividir."""
    sabe = verdad != IGNORAR
    pred = (prediccion == SECON) & sabe
    real = (verdad == SECON)
    if radio_px:
        forma = ndimage.generate_binary_structure(2, 2)
        real_ancha = ndimage.binary_dilation(real, forma, iterations=radio_px)
        pred_ancha = ndimage.binary_dilation(pred, forma, iterations=radio_px)
    else:
        real_ancha, pred_ancha = real, pred
    return {"pred": int(pred.sum()), "pred_ok": int((pred & real_ancha).sum()),
            "real": int(real.sum()), "real_ok": int((real & pred_ancha).sum()),
            "iguales": int(((prediccion == verdad) & sabe).sum()), "total": int(sabe.sum())}


def resumir(conteos: list[dict]) -> dict:
    s = {k: sum(c[k] for c in conteos) for k in conteos[0]} if conteos else {}
    if not s or not s["total"]:
        return {"precision": None, "recall": None, "f1": None, "accuracy": None, "pixeles": 0}
    p = s["pred_ok"] / s["pred"] if s["pred"] else 0.0
    r = s["real_ok"] / s["real"] if s["real"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "accuracy": round(s["iguales"] / s["total"], 3),
            "pixeles": s["total"], "pixeles_secon": s["real"]}
