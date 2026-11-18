"""Variables fijas del terreno de cada estación, calculables para cualquier parcela a partir del
modelo digital del terreno (Copernicus GLO-90, teselas abiertas en AWS) y de la altitud
media de la celda de cada modelo meteorológico (Open-Meteo con elevation=nan):

  dem                 altitud del punto (m)
  tpi_<r>             altitud del punto menos la media de un anillo de 16 puntos a r km
                      (r = 0,3, 1, 3, 10): negativo en fondos de valle, donde se acumula el aire
                      frío y húmedo de la noche
  pendiente, norte, este   pendiente (m/m) y orientación (componentes) a 0,3 km
  relieve_10          altitud máxima menos mínima en 10 km
  dist_mar            km hasta el primer punto de mar (altitud <= 0) en 16 direcciones, tope 100
  mar_20              fracción de puntos de mar a <= 20 km
  dif_ifs, dif_arome  altitud del punto menos la media de la celda del IFS (9 km) y de AROME

    .venv/bin/python humedad_foliar/dl/terreno.py      # dl/cache/terreno.json
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request

import numpy as np

import comun_dl as c

DEST = c.CACHE / "terreno.json"
DIR_DEM = c.CACHE / "dem"
RADIOS = (0.3, 1.0, 3.0, 10.0)
DIRS = 16
NOMBRES = ["dem", *[f"tpi_{r:g}" for r in RADIOS], "pendiente", "norte", "este", "relieve_10",
           "dist_mar", "mar_20", "dif_ifs", "dif_arome"]


def _pedir(url: str) -> dict:
    for intento in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as ex:
            print(f"  {ex}; reintento", flush=True)
            time.sleep(20 * (intento + 1))
    raise RuntimeError(url)


def _tesela(la: int, lo: int):
    """Tesela de 1° del DEM (descargada una vez); None si no existe (todo mar)."""
    n = (f"Copernicus_DSM_COG_30_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
         f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")
    f = DIR_DEM / f"{n}.tif"
    if not f.exists() and not (DIR_DEM / f"{n}.mar").exists():
        DIR_DEM.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(f"https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif", f)
        except urllib.error.HTTPError as ex:
            if ex.code not in (403, 404):
                raise
            (DIR_DEM / f"{n}.mar").touch()
    return f if f.exists() else None


def elevaciones(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Altitud del píxel más cercano; 0 en el mar (el DEM de Copernicus pone 0 en el mar)."""
    import rasterio
    out = np.zeros(len(lat))
    la_t, lo_t = np.floor(lat).astype(int), np.floor(lon).astype(int)
    for la, lo in set(zip(la_t, lo_t)):
        m = (la_t == la) & (lo_t == lo)
        f = _tesela(int(la), int(lo))
        if f is None:
            continue
        with rasterio.open(f) as r:
            z = r.read(1)
            fil, col = rasterio.transform.rowcol(r.transform, lon[m], lat[m])
            out[m] = z[np.clip(fil, 0, z.shape[0] - 1), np.clip(col, 0, z.shape[1] - 1)]
    return out


def desplazar(lat, lon, km, rumbo):
    """Punto a `km` en la dirección `rumbo` (radianes desde el norte), aproximación plana."""
    return lat + km * np.cos(rumbo) / 111.32, lon + km * np.sin(rumbo) / (111.32 * math.cos(math.radians(lat)))


def celda(lat, lon, modelo):
    j = _pedir(f"https://historical-forecast-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
               f"&hourly=temperature_2m&models={modelo}&start_date=2024-05-01&end_date=2024-05-01&elevation=nan")
    return float(j["elevation"])


def una(lat: float, lon: float) -> dict:
    rumbos = np.arange(DIRS) * 2 * np.pi / DIRS
    pla, plo = [lat], [lon]
    for r in RADIOS:
        a, b = desplazar(lat, lon, r, rumbos); pla += list(a); plo += list(b)
    pasos = np.arange(1, 101, 1.0)  # rayos hasta 100 km, cada km
    for rb in rumbos:
        a, b = desplazar(lat, lon, pasos, rb); pla += list(a); plo += list(b)
    z = elevaciones(np.array(pla), np.array(plo))
    z0, i = z[0], 1
    f = {"dem": z0}
    anillos = {}
    for r in RADIOS:
        anillos[r] = z[i:i + DIRS]; i += DIRS
        f[f"tpi_{r:g}"] = z0 - anillos[r].mean()
    a = anillos[RADIOS[0]]
    dzdn = (a[0] - a[DIRS // 2]) / (2 * RADIOS[0] * 1000)        # norte - sur
    dzde = (a[DIRS // 4] - a[3 * DIRS // 4]) / (2 * RADIOS[0] * 1000)  # este - oeste
    f["pendiente"] = math.hypot(dzdn, dzde)
    # orientación de la ladera (hacia donde baja): componentes norte y este
    f["norte"], f["este"] = (-dzdn / f["pendiente"], -dzde / f["pendiente"]) if f["pendiente"] > 1e-4 else (0.0, 0.0)
    rayos = z[i:].reshape(DIRS, len(pasos))
    cerca = np.concatenate([anillos[r] for r in RADIOS] + [rayos[:, :10].ravel()])
    f["relieve_10"] = float(cerca.max() - cerca.min())
    mar = rayos <= 0
    primero = [pasos[np.argmax(m)] if m.any() else 100.0 for m in mar]
    f["dist_mar"] = float(min(primero))
    f["mar_20"] = float(mar[:, pasos <= 20].mean())
    return {k: float(v) for k, v in f.items()}


def main() -> None:
    meta = json.loads((c.CACHE / "estaciones.json").read_text())
    hecho = json.loads(DEST.read_text()) if DEST.exists() else {}
    for sid, m in meta.items():
        if sid in hecho or m["horas_etiquetadas"] <= 0 or m["red"] == "ultramar":
            continue
        hecho[sid] = una(m["lat"], m["lon"])
        DEST.write_text(json.dumps(hecho, indent=1))
        print(f"{sid} {m['nombre'][:20]:20s} " + " ".join(f"{k}={v:.3g}" for k, v in hecho[sid].items()), flush=True)
    # altitud media de la celda de cada modelo (la API histórica puede ir lenta: va aparte)
    for sid, f in hecho.items():
        m = meta[sid]
        for k, modelo in (("dif_ifs", "ecmwf_ifs"), ("dif_arome", "meteofrance_arome_france_hd")):
            if k not in f:
                f[k] = f["dem"] - celda(m["lat"], m["lon"], modelo)
                DEST.write_text(json.dumps(hecho, indent=1))
        print(f"{sid} celdas: IFS {f['dif_ifs']:+.0f} m, AROME {f['dif_arome']:+.0f} m", flush=True)


def cargar(sid: str) -> np.ndarray:
    """Vector de NOMBRES (NaN si falta la estación)."""
    t = json.loads(DEST.read_text()).get(sid)
    return np.array([np.nan] * len(NOMBRES) if t is None else [t[k] for k in NOMBRES], np.float32)


if __name__ == "__main__":
    main()
