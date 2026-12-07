"""Entrena un modelo con las muestras etiquetadas y lo evalúa en muestras apartadas.

  python -m secones.entrenar --modelo temprano --permitir-propuestas
  python -m secones.entrenar --modelo multimodal --permitir-propuestas --validar lambayeque
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import etiquetas, limpieza, metricas, modelo, muestras

LADO = 32
PASO = 16


def cargar(raiz: Path, configuracion: str, permitir_propuestas: bool) -> list[dict]:
    datos = []
    for carpeta in muestras.listar(raiz):
        leida = etiquetas.leer_etiqueta(carpeta, permitir_propuestas)
        if leida is None:
            continue
        refl, valida, meta, _ = muestras.leer(carpeta)
        etiqueta, origen = leida
        etiqueta = np.where(valida, etiqueta, etiquetas.IGNORAR).astype(np.uint8)
        datos.append({"nombre": carpeta.name, "x": modelo.entrada(refl, configuracion),
                      "y": etiqueta, "valida": valida, "ctx": modelo.contexto(meta),
                      "origen": origen})
    return datos


def parches(datos: list[dict], minimo_etiquetado: float = 0.2):
    """Corta parches de 32 x 32 con solape y descarta los que casi no tienen etiqueta."""
    xs, ys, cs = [], [], []
    for d in datos:
        alto, ancho = d["y"].shape
        for i in range(0, alto - LADO + 1, PASO):
            for j in range(0, ancho - LADO + 1, PASO):
                y = d["y"][i:i + LADO, j:j + LADO]
                if (y != etiquetas.IGNORAR).mean() < minimo_etiquetado:
                    continue
                xs.append(d["x"][:, i:i + LADO, j:j + LADO])
                ys.append(y)
                cs.append(d["ctx"])
    return np.stack(xs), np.stack(ys), np.stack(cs)


def aumentar(x: torch.Tensor, y: torch.Tensor):
    """Espejos y giros de 90 grados: un secón no tiene orientación."""
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    return x.rot90(k, (-2, -1)), y.rot90(k, (-2, -1))


@torch.no_grad()
def predecir_imagen(red, x: np.ndarray, ctx: np.ndarray, disp) -> np.ndarray:
    """La red es convolucional, así que se le pasa el recorte entero de una vez."""
    red.eval()
    salida = red(torch.from_numpy(x[None]).to(disp), torch.from_numpy(ctx[None]).to(disp))
    return salida.argmax(1)[0].cpu().numpy().astype(np.uint8)


def evaluar(red, datos: list[dict], est: dict, disp) -> dict:
    conteos = [metricas.con_tolerancia(
        predecir_imagen(red, limpieza.normalizar(d["x"], est), d["ctx"], disp), d["y"])
        for d in datos]
    return metricas.resumir(conteos)


def entrenar(raiz: Path, configuracion: str, validar: list[str], permitir_propuestas: bool,
             epocas: int, salida: Path, semilla: int = 0) -> dict:
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    datos = cargar(raiz, configuracion, permitir_propuestas)
    if not datos:
        raise SystemExit("No hay muestras etiquetadas. Corre secones.etiquetar, o usa "
                         "--permitir-propuestas para probar con las propuestas sin revisar.")
    val = [d for d in datos if any(v in d["nombre"] for v in validar)]
    ent = [d for d in datos if d not in val]
    if not ent or not val:
        raise SystemExit("Hace falta al menos una muestra para entrenar y otra para validar.")

    est = limpieza.estadisticas([d["x"] for d in ent], [d["valida"] for d in ent])
    x, y, c = parches(ent)
    x = limpieza.normalizar(x, est)
    print(f"{configuracion}: {len(ent)} muestras para entrenar ({len(x)} parches), "
          f"{len(val)} para validar")

    disp = modelo.dispositivo()
    red = modelo.crear(configuracion).to(disp)
    cuenta = np.array([(y == etiquetas.AGUA).sum(), (y == etiquetas.SECON).sum()], dtype=np.float64)
    pesos = torch.tensor(cuenta.sum() / (2 * np.maximum(cuenta, 1)), dtype=torch.float32)
    perdida = nn.CrossEntropyLoss(weight=pesos.to(disp), ignore_index=etiquetas.IGNORAR)
    opt = torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt, ct = torch.from_numpy(x), torch.from_numpy(y).long(), torch.from_numpy(c)

    historia = []
    for epoca in range(1, epocas + 1):
        red.train()
        orden, total = torch.randperm(len(xt)), 0.0
        for k in range(0, len(orden), 64):
            lote = orden[k:k + 64]
            if len(lote) < 2:
                continue
            xb, yb = aumentar(xt[lote], yt[lote])
            opt.zero_grad()
            p = perdida(red(xb.to(disp), ct[lote].to(disp)), yb.to(disp))
            p.backward()
            opt.step()
            total += float(p) * len(lote)
        m = evaluar(red, val, est, disp)
        historia.append({"epoca": epoca, "perdida": round(total / len(xt), 4), **m})
        print(f"  época {epoca:2d}  pérdida {total / len(xt):.3f}  "
              f"precisión {m['precision']}  recall {m['recall']}  F1 {m['f1']}", flush=True)

    salida.mkdir(parents=True, exist_ok=True)
    torch.save({"configuracion": configuracion, "estadisticas": est, "pesos": red.state_dict()},
               salida / f"{configuracion}.pt")
    resumen = {
        "modelo": configuracion, "fecha": date.today().isoformat(),
        "etiquetas": sorted({d["origen"] for d in datos}),
        "entrenamiento": [d["nombre"] for d in ent], "validacion": [d["nombre"] for d in val],
        "parches": int(len(x)), "pixeles_agua": int(cuenta[0]), "pixeles_secon": int(cuenta[1]),
        "tolerancia_m": 10, "final": historia[-1], "historia": historia,
    }
    (salida / f"{configuracion}.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n")
    return resumen


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelo", required=True, choices=sorted(modelo.CONFIGURACIONES))
    p.add_argument("--muestras", type=Path, default=Path("muestras"))
    p.add_argument("--validar", nargs="+", default=["lambayeque"],
                   help="texto en el nombre de las muestras que se apartan para validar")
    p.add_argument("--permitir-propuestas", action="store_true",
                   help="entrenar también con propuestas sin revisar (solo para probar el flujo)")
    p.add_argument("--epocas", type=int, default=15)
    p.add_argument("--salida", type=Path, default=Path("modelos"))
    a = p.parse_args()
    entrenar(a.muestras, a.modelo, a.validar, a.permitir_propuestas, a.epocas, a.salida)


if __name__ == "__main__":
    main()
