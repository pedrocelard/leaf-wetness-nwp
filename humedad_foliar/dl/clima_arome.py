"""Climatología de AROME France HD (rejilla de 0,01°) para preentrenar el codificador de parches
de terreno (parche.py) en miles de puntos sin estación: la red aprende del terreno lo que el
modelo físico de 1,3 km hace con la temperatura, la humedad y el viento en cada sitio.

Fuente: archivo abierto de Open-Meteo en AWS (s3://openmeteo/data/meteofrance_arome_france_hd,
ficheros .om de 108 h con toda la rejilla). Solo 26/05/2023-31/12/2023: antes de cualquier año
de test, y no hay archivo anterior. Noche: 0-5 UTC; día: 11-15 UTC. Recorte: lat 41-52, lon -10-10.

Objetivos por celda (OBJETIVOS):
  hr_noche, f95_noche   HR media nocturna y fracción de horas nocturnas con HR >= 95
  dt_noche, dt_dia      T media menos su media en ~20 km (aire frío en los fondos, laderas cálidas)
  dhr_noche             HR nocturna menos su media en ~20 km
  amplitud              T de día menos T de noche (mayor en valles y lejos del mar)
  viento_noche          log1p del viento medio nocturno

    .venv/bin/python humedad_foliar/dl/clima_arome.py    # dl/cache/clima_arome.npz
"""
from __future__ import annotations

import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import comun_dl as c

URL = "https://openmeteo.s3.amazonaws.com/data/meteofrance_arome_france_hd/{}/chunk_{}.om"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_u_component_10m", "wind_v_component_10m"]
H_CHUNK = 108
CHUNKS = range(4334, 4383)  # 2023-05-26 a 2023-12-31
LAT0, LON0, PASO = 37.5, -12.0, 0.01  # esquina suroeste de la rejilla
NX = 2801
FIL, COL = slice(350, 1451), slice(200, 2201)  # lat 41-52, lon -10-10
OBJETIVOS = ["hr_noche", "f95_noche", "dt_noche", "dt_dia", "dhr_noche", "amplitud", "viento_noche"]
DIR = c.CACHE / "arome_om"
DEST = c.CACHE / "clima_arome.npz"


def _bajar(var: str, k: int):
    f = DIR / f"{var}_{k}.om"
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        for intento in range(5):
            try:
                urllib.request.urlretrieve(URL.format(var, k), tmp)
                break
            except Exception as ex:
                print(f"{var} {k}: {ex}; reintento", flush=True)
        tmp.rename(f)
    return f


def _leer(f) -> np.ndarray:
    import omfiles
    r = omfiles.OmFileReader(str(f))
    if len(r.shape) == 3:
        return r[FIL, COL, :]
    # formato antiguo (2023): rejilla aplanada por filas, (1791 * 2801, horas)
    x = r[FIL.start * NX:FIL.stop * NX, :].reshape(FIL.stop - FIL.start, NX, -1)
    return x[:, COL, :]


def main() -> None:
    from scipy.ndimage import uniform_filter
    DIR.mkdir(parents=True, exist_ok=True)
    forma = (FIL.stop - FIL.start, COL.stop - COL.start)
    S = {k: np.zeros(forma) for k in ("tn", "td", "hn", "f95", "vn")}
    nn = nd = 0
    with ThreadPoolExecutor(3) as ex:  # descargas por delante del cálculo
        fut = {(v, k): ex.submit(_bajar, v, k) for k in CHUNKS for v in VARS}
        for k in CHUNKS:
            hora = (k * H_CHUNK + np.arange(H_CHUNK)) % 24
            noche, dia = hora <= 5, (hora >= 11) & (hora <= 15)
            x = {v: _leer(fut[(v, k)].result()) for v in VARS}
            t, h = x["temperature_2m"], x["relative_humidity_2m"]
            ok = ~np.isnan(t).all((0, 1))  # horas presentes en el fichero
            noche, dia = noche & ok, dia & ok
            S["tn"] += np.nansum(t[..., noche], -1); S["td"] += np.nansum(t[..., dia], -1)
            S["hn"] += np.nansum(h[..., noche], -1); S["f95"] += (h[..., noche] >= 95).sum(-1)
            S["vn"] += np.nansum(np.hypot(x["wind_u_component_10m"][..., noche], x["wind_v_component_10m"][..., noche]), -1)
            nn += noche.sum(); nd += dia.sum()
            for v in VARS:
                fut[(v, k)].result().unlink()  # ~190 MB cada uno
            print(f"chunk {k} ({np.datetime64(k * H_CHUNK, 'h')}): {noche.sum()} h de noche, {dia.sum()} de día", flush=True)
    tn, td, hn = S["tn"] / nn, S["td"] / nd, S["hn"] / nn
    caja = (21, 27)  # ~23 x 22 km a 46°N
    Y = np.stack([hn, S["f95"] / nn, tn - uniform_filter(tn, caja, mode="nearest"),
                  td - uniform_filter(td, caja, mode="nearest"), hn - uniform_filter(hn, caja, mode="nearest"),
                  td - tn, np.log1p(S["vn"] / nn)]).astype(np.float32)
    np.savez_compressed(DEST, Y=Y, lat0=LAT0 + FIL.start * PASO, lon0=LON0 + COL.start * PASO, paso=PASO,
                        nombres=np.array(OBJETIVOS))
    for n, y in zip(OBJETIVOS, Y):
        print(f"{n:12s} media {np.nanmean(y):7.2f}  desv {np.nanstd(y):6.2f}")


def cargar():
    z = np.load(DEST)
    return z["Y"], float(z["lat0"]), float(z["lon0"]), float(z["paso"])


if __name__ == "__main__":
    main()
