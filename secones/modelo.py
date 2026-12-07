"""Modelos de segmentación: una U-Net chica, con o sin datos de contexto del lote.

Dos configuraciones, como en el trabajo de referencia:
  temprano     3 canales (rojo, verde, azul). Para los primeros días de riego,
               cuando todavía se ve el suelo.
  multimodal   10 bandas + 10 índices, más un vector de contexto del lote que
               modula el fondo de la red. Para cuando el follaje tapa el agua.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import indices
from .fuentes import BANDAS

CONFIGURACIONES = {
    "temprano": {"canales": 3, "contexto": 0},
    "multimodal": {"canales": len(BANDAS) + len(indices.INDICES), "contexto": 3},
}


def entrada(refl: np.ndarray, configuracion: str) -> np.ndarray:
    """Arma los canales de entrada del modelo a partir de la reflectancia."""
    if configuracion == "temprano":
        return np.stack([refl[BANDAS.index(b)] for b in ("B04", "B03", "B02")])
    return np.concatenate([refl, indices.calcular(refl)])


def contexto(meta: dict) -> np.ndarray:
    """Vector de contexto del lote.

    Hoy solo sale de la fecha: época del año y días desde el 1 de diciembre, que se
    toma como arranque de campaña en la costa norte. Cuando haya datos de lote
    (fecha real de riego, variedad, tipo de riego) van acá.
    """
    from datetime import date
    f = date.fromisoformat(meta["fecha"])
    dia = f.timetuple().tm_yday
    inicio = date(f.year if f.month == 12 else f.year - 1, 12, 1)
    return np.array([np.sin(2 * np.pi * dia / 365), np.cos(2 * np.pi * dia / 365),
                     (f - inicio).days / 150], dtype=np.float32)


def _bloque(entra: int, sale: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(entra, sale, 3, padding=1, bias=False), nn.BatchNorm2d(sale), nn.ReLU(inplace=True),
        nn.Conv2d(sale, sale, 3, padding=1, bias=False), nn.BatchNorm2d(sale), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net de tres niveles. Con parches de 32 px el fondo queda en 4 x 4."""

    def __init__(self, canales: int, contexto: int = 0, clases: int = 2, ancho: int = 32):
        super().__init__()
        a = [ancho, ancho * 2, ancho * 4, ancho * 8]
        self.baja = nn.ModuleList([_bloque(canales, a[0]), _bloque(a[0], a[1]), _bloque(a[1], a[2])])
        self.fondo = _bloque(a[2], a[3])
        self.sube = nn.ModuleList([nn.ConvTranspose2d(a[i + 1], a[i], 2, stride=2) for i in (2, 1, 0)])
        self.une = nn.ModuleList([_bloque(a[i] * 2, a[i]) for i in (2, 1, 0)])
        self.salida = nn.Conv2d(a[0], clases, 1)
        # El contexto escala y desplaza los mapas del fondo (FiLM).
        self.modula = nn.Sequential(nn.Linear(contexto, 64), nn.ReLU(), nn.Linear(64, a[3] * 2)) \
            if contexto else None

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        saltos = []
        for bloque in self.baja:
            x = bloque(x)
            saltos.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.fondo(x)
        if self.modula is not None:
            escala, desplaza = self.modula(ctx).chunk(2, dim=1)
            x = x * (1 + escala[:, :, None, None]) + desplaza[:, :, None, None]
        for sube, une, salto in zip(self.sube, self.une, reversed(saltos)):
            x = une(torch.cat([sube(x), salto], dim=1))
        return self.salida(x)


def crear(configuracion: str) -> UNet:
    c = CONFIGURACIONES[configuracion]
    return UNet(c["canales"], c["contexto"])


def dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
