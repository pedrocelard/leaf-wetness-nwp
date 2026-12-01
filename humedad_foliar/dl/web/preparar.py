"""Prepara lo que necesita el mapa web (actualizar.py) y no cambia de un día a otro: la rejilla de
Galicia, los puntos de 0,1° del modelo operativo y, para cada semilla de la GRU entrenada con todas
las estaciones, su normalización, los pesos de la parte recurrente y el vector de terreno que da su
codificador en cada píxel. Así GitHub Actions no necesita los parches (4,6 GB) ni la GPU.

    .venv/bin/python humedad_foliar/dl/web/preparar.py    # humedad_foliar/dl/web/modelo/modelo.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mapa  # noqa: E402

MODELO = "gru_nwp_arome_par1-3-9-27_cpre_c2023-2023-2024_cga2023-2023-2025_v2022_mg_d2017"
DEST = Path(__file__).resolve().parent / "modelo" / "modelo.npz"


def main(lote: int = 512) -> None:
    import torch
    import secuencia as sq
    R = mapa._rejilla()
    P = np.load(mapa.DIR / "parches.npy", mmap_mode="r")
    mods = mapa._modelos(MODELO)
    out = {k: R[k] for k in ("lat", "lon", "z", "i", "j", "forma", "la0", "lo0")}
    out["gruesa"] = np.array(mapa._gruesa(R))
    out["n_semillas"] = np.array(len(mods))
    for s, (m, media, desv, a) in enumerate(mods):
        assert a["arome"] and a["parche"] == "1-3-9-27"
        Z = []
        with torch.no_grad():
            for k in range(0, len(R["lat"]), lote):
                Z.append(m.cod(torch.from_numpy(np.asarray(P[k:k + lote])).to(sq.DISP)).float().cpu().numpy())
        out[f"s{s}_terreno"] = np.concatenate(Z).astype(np.float16)
        out[f"s{s}_media"], out[f"s{s}_desv"] = media.astype(np.float32), desv.astype(np.float32)
        for k, v in m.state_dict().items():
            if k.startswith(("rnn.", "sal.")):
                out[f"s{s}_{k}"] = v.float().cpu().numpy()
        print(f"semilla {s}: vector de terreno {out[f's{s}_terreno'].shape}", flush=True)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST, **out)
    print(DEST, f"{DEST.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
