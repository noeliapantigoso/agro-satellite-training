"""Genera las propuestas de etiqueta, o aplica la revisión hecha en QGIS.

  python -m secones.etiquetar                      propuestas para todas las muestras
  python -m secones.etiquetar --aplicar-revision   etiqueta.tif a partir de etiqueta_revisada.geojson
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from . import etiquetas, muestras


def proponer_todo(raiz: Path):
    por_zona = defaultdict(list)
    for carpeta in muestras.listar(raiz):
        por_zona[json.loads((carpeta / "meta.json").read_text())["zona"]].append(carpeta)
    for zona, carpetas in por_zona.items():
        leidas = [muestras.leer(c) for c in carpetas]
        arrozal = etiquetas.mascara_arrozal([(r, v) for r, v, _, _ in leidas])
        print(f"{zona}: arrozal en {arrozal.mean():.0%} del recorte, con {len(carpetas)} fechas")
        for carpeta, (refl, valida, meta, perfil) in zip(carpetas, leidas):
            etiqueta = etiquetas.proponer(refl, valida, arrozal)
            muestras.guardar_tif(carpeta / "etiqueta_propuesta.tif", etiqueta, perfil["caja"],
                                 perfil["crs"], nodata=etiquetas.IGNORAR)
            poligonos = etiquetas.a_poligonos(etiqueta, perfil["caja"], perfil["crs"])
            etiquetas.guardar_poligonos(carpeta / "etiqueta_propuesta.geojson", poligonos)
            muestras.guardar_png(carpeta / "etiqueta_propuesta.png",
                                 muestras.superponer(muestras.rgb(refl), etiqueta))
            ha = lambda c: float((etiqueta == c).sum()) / 100
            meta["propuesta"] = {"agua_ha": ha(etiquetas.AGUA), "secon_ha": ha(etiquetas.SECON),
                                 "secones": len(poligonos["features"]),
                                 "generada": date.today().isoformat()}
            (carpeta / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
            print(f"  {carpeta.name}: {ha(0):.0f} ha con agua, {ha(1):.1f} ha de secón "
                  f"en {len(poligonos['features'])} polígonos")


def aplicar_revisiones(raiz: Path):
    import rasterio
    hechas = 0
    for carpeta in muestras.listar(raiz):
        revision = carpeta / "etiqueta_revisada.geojson"
        if not revision.exists():
            continue
        with rasterio.open(carpeta / "etiqueta_propuesta.tif") as src:
            propuesta, caja, crs = src.read(1), tuple(src.bounds), src.crs
        etiqueta = etiquetas.aplicar_revision(propuesta, json.loads(revision.read_text()), caja, crs)
        muestras.guardar_tif(carpeta / "etiqueta.tif", etiqueta, caja, crs, nodata=etiquetas.IGNORAR)
        print(f"  {carpeta.name}: {np.sum(etiqueta == 1) / 100:.1f} ha de secón confirmadas")
        hechas += 1
    print(f"{hechas} muestras con revisión aplicada")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--muestras", type=Path, default=Path("muestras"))
    p.add_argument("--aplicar-revision", action="store_true")
    a = p.parse_args()
    aplicar_revisiones(a.muestras) if a.aplicar_revision else proponer_todo(a.muestras)


if __name__ == "__main__":
    main()
