import numpy as np
import torch

from secones import etiquetas, indices, limpieza, metricas, modelo
from secones.fuentes import BANDAS


def _refl(alto=64, ancho=64, **bandas):
    r = np.full((len(BANDAS), alto, ancho), 0.1, dtype=np.float32)
    for nombre, valor in bandas.items():
        r[BANDAS.index(nombre)] = valor
    return r


def test_reflectancia_descuenta_el_desplazamiento():
    dn = np.array([[[1000, 2000]]], dtype=np.uint16)
    assert np.allclose(limpieza.a_reflectancia(dn, 511), [[[0.0, 0.1]]])
    assert np.allclose(limpieza.a_reflectancia(dn, 300), [[[0.1, 0.2]]])


def test_mascara_agranda_la_nube():
    scl = np.full((20, 20), 4, dtype=np.uint8)
    scl[10, 10] = 9
    valida = limpieza.mascara_valida(scl, margen_px=2)
    assert not valida[10, 12] and valida[10, 14]


def test_indices_distinguen_agua_de_vegetacion():
    agua = _refl(B03=0.08, B08=0.03, B11=0.01)
    verde = _refl(B03=0.06, B04=0.04, B08=0.45, B11=0.20)
    assert indices.uno(agua, "MNDWI").mean() > 0 > indices.uno(verde, "MNDWI").mean()
    assert indices.uno(verde, "NDVI").mean() > 0.6


def test_propuesta_marca_el_hueco_seco_dentro_del_lote_inundado():
    inundado = _refl(B03=0.08, B04=0.06, B08=0.05, B11=0.02)
    inundado[:, 28:36, 28:36] = _refl(8, 8, B03=0.10, B04=0.14, B08=0.20, B11=0.30)
    verde = _refl(B03=0.06, B04=0.04, B08=0.45, B11=0.20)
    todo = np.ones((64, 64), dtype=bool)
    arrozal = etiquetas.mascara_arrozal([(inundado, todo), (verde, todo)])
    etiqueta = etiquetas.proponer(inundado, todo, arrozal)
    assert (etiqueta[30:34, 30:34] == etiquetas.SECON).all()
    assert etiqueta[5, 5] == etiquetas.AGUA


def test_tolerancia_perdona_un_pixel_de_corrimiento():
    verdad = np.zeros((20, 20), dtype=np.uint8)
    verdad[5:10, 5:10] = 1
    pred = np.roll(verdad, 1, axis=1)
    estricta = metricas.resumir([metricas.con_tolerancia(pred, verdad, 0)])
    tolerante = metricas.resumir([metricas.con_tolerancia(pred, verdad, 1)])
    assert estricta["f1"] < 1.0 and tolerante["f1"] == 1.0


def test_metricas_ignoran_lo_no_etiquetado():
    verdad = np.full((10, 10), 255, dtype=np.uint8)
    verdad[0, 0] = 1
    pred = np.ones((10, 10), dtype=np.uint8)
    assert metricas.resumir([metricas.con_tolerancia(pred, verdad, 0)])["precision"] == 1.0


def test_los_dos_modelos_devuelven_una_clase_por_pixel():
    for nombre, cfg in modelo.CONFIGURACIONES.items():
        red = modelo.crear(nombre)
        salida = red(torch.zeros(2, cfg["canales"], 32, 32), torch.zeros(2, cfg["contexto"]))
        assert salida.shape == (2, 2, 32, 32)
