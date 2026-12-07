"""Búsqueda y lectura de Sentinel-2 L2A desde el archivo público de Google Cloud.

Bucket: gs://gcp-public-data-sentinel-2 (lectura anónima, sin costo de datos).
Se lee solo la ventana pedida de cada banda, no el mosaico entero.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import transform as transformar
from rasterio.windows import from_bounds

BUCKET = "gcp-public-data-sentinel-2"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
VSI = f"/vsicurl/https://storage.googleapis.com/{BUCKET}/"

# Las diez bandas que usa el modelo multiespectral, en este orden.
BANDAS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
RES_NATIVA = {"B02": 10, "B03": 10, "B04": 10, "B08": 10,
              "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20}

_NOMBRE = re.compile(r"(S2[ABC])_MSIL2A_(\d{8})T\d{6}_N(\d{4})_R\d{3}_T(\w{5})_")


@dataclass
class Escena:
    prefijo: str        # ruta de la carpeta .SAFE dentro del bucket
    satelite: str
    fecha: date
    linea_base: int     # versión del procesador (N0500 -> 500)
    tile: str

    @property
    def nombre(self) -> str:
        return self.prefijo.rstrip("/").split("/")[-1].removesuffix(".SAFE")


def _listar(prefijo: str, delimitador: str | None = None) -> tuple[list[str], list[str]]:
    """Devuelve (carpetas, archivos) bajo un prefijo, recorriendo todas las páginas."""
    carpetas, archivos, pagina = [], [], None
    while True:
        q = {"prefix": prefijo, "maxResults": "1000", "fields": "prefixes,items/name,nextPageToken"}
        if delimitador:
            q["delimiter"] = delimitador
        if pagina:
            q["pageToken"] = pagina
        with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(q)}", timeout=60) as r:
            d = json.load(r)
        carpetas += d.get("prefixes", [])
        archivos += [i["name"] for i in d.get("items", [])]
        pagina = d.get("nextPageToken")
        if not pagina:
            return carpetas, archivos


def listar_escenas(tile: str, desde: date, hasta: date) -> list[Escena]:
    """Escenas L2A de un tile MGRS (ej. '17MPN') entre dos fechas, ordenadas por fecha.

    Cuando una misma toma fue reprocesada queda solo la versión más reciente.
    """
    base = f"L2/tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/"
    por_toma: dict[tuple[str, date], Escena] = {}
    for anio in range(desde.year, hasta.year + 1):
        for sat in ("S2A", "S2B", "S2C"):
            carpetas, _ = _listar(f"{base}{sat}_MSIL2A_{anio}", "/")
            for c in carpetas:
                m = _NOMBRE.search(c)
                if not m:
                    continue
                f = date(int(m[2][:4]), int(m[2][4:6]), int(m[2][6:]))
                if desde <= f <= hasta:
                    e = Escena(c, m[1], f, int(m[3]), m[4])
                    clave = (e.satelite, e.fecha)
                    if clave not in por_toma or c > por_toma[clave].prefijo:
                        por_toma[clave] = e
    return sorted(por_toma.values(), key=lambda e: e.fecha)


def archivos_de_bandas(escena: Escena) -> dict[str, str]:
    """Ruta de cada banda (y de la capa de clasificación SCL) dentro de la escena."""
    _, archivos = _listar(escena.prefijo + "GRANULE/")
    rutas = {}
    for b in BANDAS:
        sufijo = f"_{b}_{RES_NATIVA[b]}m.jp2"
        rutas[b] = next(a for a in archivos if a.endswith(sufijo))
    rutas["SCL"] = next(a for a in archivos if a.endswith("_SCL_20m.jp2"))
    return rutas


def caja_utm(lon: float, lat: float, lado_m: float, crs) -> tuple[float, float, float, float]:
    """Caja cuadrada centrada en (lon, lat), alineada a la grilla de 20 m del tile."""
    xs, ys = transformar("EPSG:4326", crs, [lon], [lat])
    x0 = round((xs[0] - lado_m / 2) / 20) * 20
    y0 = round((ys[0] - lado_m / 2) / 20) * 20
    return x0, y0, x0 + lado_m, y0 + lado_m


# Sin estas opciones GDAL lista la carpeta entera y pide el archivo a pedacitos.
_GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2",
             GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
             CPL_VSIL_CURL_CHUNK_SIZE="1048576", GDAL_HTTP_MAX_RETRY="3")


def leer_ventana(ruta: str, caja, lado_px: int, vecino: bool = False) -> np.ndarray:
    """Lee la caja de una banda y la lleva a lado_px x lado_px (10 m por píxel)."""
    with rasterio.Env(**_GDAL), rasterio.open(VSI + ruta) as src:
        ventana = from_bounds(*caja, transform=src.transform)
        return src.read(1, window=ventana, out_shape=(lado_px, lado_px),
                        resampling=Resampling.nearest if vecino else Resampling.bilinear)


def crs_del_tile(tile: str) -> CRS:
    """UTM del tile MGRS: 327xx en el hemisferio sur, 326xx en el norte."""
    return CRS.from_epsg((32700 if tile[2] < "N" else 32600) + int(tile[:2]))


class Recorte:
    """Lectura en dos pasos: primero la capa SCL (liviana) para decidir si la fecha
    sirve, y solo entonces las diez bandas, en paralelo."""

    def __init__(self, escena: Escena, lon: float, lat: float, lado_m: float = 2560):
        self.escena = escena
        self.rutas = archivos_de_bandas(escena)
        self.crs = crs_del_tile(escena.tile)
        self.caja = caja_utm(lon, lat, lado_m, self.crs)
        self.lado_px = int(lado_m // 10)

    def scl(self) -> np.ndarray:
        return leer_ventana(self.rutas["SCL"], self.caja, self.lado_px, vecino=True)

    def bandas(self) -> np.ndarray:
        with ThreadPoolExecutor(len(BANDAS)) as hilos:
            return np.stack(list(hilos.map(
                lambda b: leer_ventana(self.rutas[b], self.caja, self.lado_px), BANDAS)))
