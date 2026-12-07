"""Extrae unas pocas muestras de Sentinel-2 para una zona.

Ejemplo:
  python -m secones.extraer --zona ferrenafe --desde 2026-01-15 --hasta 2026-04-30 --max 4
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from . import fuentes, limpieza, muestras

ZONAS = json.loads((Path(__file__).parent / "zonas.json").read_text())


def extraer(zona: str, desde: date, hasta: date, maximo: int, salida: Path,
            lado_m: float = 2560, minimo_valido: float = 0.8, separacion_dias: int = 10):
    z = ZONAS[zona]
    escenas = fuentes.listar_escenas(z["tile"], desde, hasta)
    print(f"{zona}: {len(escenas)} escenas entre {desde} y {hasta}")
    guardadas, ultima = 0, None
    for e in escenas:
        if guardadas >= maximo:
            break
        if ultima and (e.fecha - ultima).days < separacion_dias:
            continue
        recorte = fuentes.Recorte(e, z["lon"], z["lat"], lado_m)
        scl = recorte.scl()
        if limpieza.fraccion_valida(limpieza.mascara_valida(scl)) < minimo_valido:
            print(f"  {e.fecha} descartada por nubes", flush=True)
            continue
        dn = recorte.bandas()
        valida = limpieza.mascara_valida(scl, dn)
        fraccion = limpieza.fraccion_valida(valida)
        caja, crs = recorte.caja, recorte.crs
        refl = limpieza.a_reflectancia(dn, e.linea_base)
        if limpieza.con_bruma(refl, valida):
            print(f"  {e.fecha} descartada por bruma", flush=True)
            continue
        meta = {"zona": zona, "fecha": e.fecha.isoformat(), "escena": e.nombre,
                "satelite": e.satelite, "fraccion_valida": round(fraccion, 3),
                "lon": z["lon"], "lat": z["lat"], "lado_m": lado_m, "resolucion_m": 10,
                "fuente": "Contiene datos modificados de Copernicus Sentinel"}
        muestras.guardar(salida / f"{zona}_{e.fecha:%Y%m%d}", refl, valida, caja, crs, meta)
        print(f"  {e.fecha} guardada ({fraccion:.0%} válido)", flush=True)
        guardadas, ultima = guardadas + 1, e.fecha
    return guardadas


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zona", required=True, choices=sorted(ZONAS))
    p.add_argument("--desde", required=True, type=date.fromisoformat)
    p.add_argument("--hasta", required=True, type=date.fromisoformat)
    p.add_argument("--max", type=int, default=4, dest="maximo")
    p.add_argument("--salida", type=Path, default=Path("muestras"))
    p.add_argument("--separacion-dias", type=int, default=10)
    a = p.parse_args()
    extraer(a.zona, a.desde, a.hasta, a.maximo, a.salida, separacion_dias=a.separacion_dias)


if __name__ == "__main__":
    main()
