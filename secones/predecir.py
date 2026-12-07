"""Aplica un modelo entrenado a las muestras y deja la capa de predicción.

  python -m secones.predecir --modelo modelos/temprano.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from . import etiquetas, limpieza, modelo, muestras
from .entrenar import predecir_imagen


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelo", required=True, type=Path)
    p.add_argument("--muestras", type=Path, default=Path("muestras"))
    a = p.parse_args()

    guardado = torch.load(a.modelo, map_location="cpu")
    cfg = guardado["configuracion"]
    disp = modelo.dispositivo()
    red = modelo.crear(cfg).to(disp)
    red.load_state_dict(guardado["pesos"])

    for carpeta in muestras.listar(a.muestras):
        refl, valida, meta, perfil = muestras.leer(carpeta)
        x = limpieza.normalizar(modelo.entrada(refl, cfg), guardado["estadisticas"])
        pred = predecir_imagen(red, x, modelo.contexto(meta), disp)
        pred = np.where(valida, pred, etiquetas.IGNORAR).astype(np.uint8)
        # El modelo solo aprendió a separar agua de secón dentro de arrozales:
        # fuera de la zona etiquetable la salida no significa nada.
        propuesta = carpeta / "etiqueta_propuesta.tif"
        if propuesta.exists():
            import rasterio
            with rasterio.open(propuesta) as src:
                pred[src.read(1) == etiquetas.IGNORAR] = etiquetas.IGNORAR
        muestras.guardar_tif(carpeta / f"prediccion_{cfg}.tif", pred, perfil["caja"],
                             perfil["crs"], nodata=etiquetas.IGNORAR)
        muestras.guardar_png(carpeta / f"prediccion_{cfg}.png",
                             muestras.superponer(muestras.rgb(refl), pred))
        print(f"  {carpeta.name}: {np.sum(pred == etiquetas.SECON) / 100:.1f} ha de secón")


if __name__ == "__main__":
    main()
