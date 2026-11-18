"""Modelo meteorológico operativo en el punto de cada estación, para estimar la humedad foliar de
una parcela SIN estación: ninguna medida local, solo lo que existe para cualquier punto del mapa.

Fuente: Open-Meteo Historical Forecast API. La serie une las primeras horas de cada pasada, así
que está disponible pocas horas después de la pasada, al contrario que ERA5. Open-Meteo corrige
la temperatura a la altitud del punto pedido.
  ifs    ECMWF IFS HRES 9 km, desde 2017 (pasadas cada 6 h)
  arome  Météo-France AROME France HD 1,5 km, desde el 13/11/2022 (cubre también Galicia)
  ifs_dir, arome_dir   solo la dirección del viento de cada modelo (descarga aparte)

    .venv/bin/python humedad_foliar/dl/nwp.py descargar [arome]   # dl/cache/nwp[_arome]/<sid>_<año>.json
    .venv/bin/python humedad_foliar/dl/nwp.py procesar [arome]    # dl/cache/nwp[_arome]/<sid>.npz
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np

import comun_dl as c

URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
VARS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "precipitation",
        "shortwave_radiation", "wind_speed_10m", "cloud_cover", "cloud_cover_low"]
VARS_DIR = ["wind_direction_10m"]
FUENTES = {  # modelo de Open-Meteo, primer día, carpeta, variables
    "ifs": ("ecmwf_ifs", "2017-01-01", c.CACHE / "nwp", VARS),
    "arome": ("meteofrance_arome_france_hd", "2022-11-13", c.CACHE / "nwp_arome", VARS),
    "ifs_dir": ("ecmwf_ifs", "2017-01-01", c.CACHE / "nwp_dir", VARS_DIR),
    "arome_dir": ("meteofrance_arome_france_hd", "2022-11-13", c.CACHE / "nwp_arome_dir", VARS_DIR),
}
DIR = FUENTES["ifs"][2]
INICIO = 2017


def _meta():
    return json.loads((c.CACHE / "estaciones.json").read_text())


def _descargar_una(fuente: str, sid: str, m: dict, anio: int, fin_e: str) -> None:
    modelo, ini, dir_, vars_ = FUENTES[fuente]
    dest = dir_ / f"{sid}_{anio}.json"
    fin = min(f"{anio}-12-31", fin_e)
    url = (f"{URL}?latitude={m['lat']}&longitude={m['lon']}&hourly={','.join(vars_)}"
           f"&models={modelo}&start_date={max(f'{anio}-01-01', ini)}&end_date={fin}&timezone=GMT&wind_speed_unit=ms")
    for intento in range(8):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                datos = r.read()
            json.loads(datos)["hourly"]  # a veces llega una respuesta vacía con código 200
            break
        except urllib.error.HTTPError as ex:  # 429: límite por minuto, hora o día
            espera = 3600 if ex.code == 429 and intento >= 2 else 60 * (intento + 1)
            print(f"{sid} {anio}: HTTP {ex.code}; espero {espera} s", flush=True)
            time.sleep(espera)
        except Exception as ex:
            print(f"{sid} {anio}: {ex}; reintento", flush=True)
            time.sleep(30 * (intento + 1))
    else:
        return
    dest.write_bytes(datos)
    print(f"{sid} {m['nombre']} {anio} descargado", flush=True)


def descargar(fuente: str = "ifs") -> None:
    """Una petición por estación y año; el servidor tarda ~30 s en cada una, así que van de una en una (el servidor limita las simultáneas) a la
    vez (muy por debajo del límite de 600 por minuto)."""
    from concurrent.futures import ThreadPoolExecutor
    _, ini, dir_, _ = FUENTES[fuente]
    dir_.mkdir(parents=True, exist_ok=True)
    tareas = []
    for sid, m in _meta().items():
        if m["horas_etiquetadas"] <= 0 or m["red"] == "ultramar":
            continue
        fin_e = str(np.load(c.CACHE / f"{sid}.npz")["hora"][-1].astype("datetime64[h]").astype("datetime64[D]"))
        a0 = max(int(ini[:4]), int(m["inicio"][:4]))
        tareas += [(fuente, sid, m, a, fin_e) for a in range(a0, int(fin_e[:4]) + 1)
                   if not (dir_ / f"{sid}_{a}.json").exists()]
    print(f"{len(tareas)} peticiones pendientes", flush=True)
    with ThreadPoolExecutor(1) as ex:
        list(ex.map(lambda t: _descargar_una(*t), tareas))


def procesar(fuente: str = "ifs") -> None:
    """Matriz (horas de la estación, variables de la fuente) alineada con su rejilla, y la altitud del punto
    según Open-Meteo (la de su modelo digital del terreno, a la que corrige la temperatura)."""
    _, ini, dir_, vars_ = FUENTES[fuente]
    for sid, m in _meta().items():
        fich = sorted(dir_.glob(f"{sid}_*.json"))
        if not fich:
            continue
        hora_e = np.load(c.CACHE / f"{sid}.npz")["hora"].astype("datetime64[h]").astype(np.int64)
        out = np.full((len(hora_e), len(vars_)), np.nan, np.float32)
        elev = np.nan
        for f in fich:
            j = json.loads(f.read_text())
            elev = j.get("elevation", elev)
            d = j["hourly"]
            h = np.array(d["time"], dtype="datetime64[h]").astype(np.int64)
            i = np.searchsorted(hora_e, h)
            ok = (i < len(hora_e)) & (hora_e[np.clip(i, 0, len(hora_e) - 1)] == h)
            for a, v in enumerate(vars_):
                x = np.array([np.nan if z is None else z for z in d[v]], np.float32)
                out[i[ok], a] = x[ok]
        np.savez_compressed(dir_ / f"{sid}.npz", X=out, elev=np.float32(elev))
        desde = hora_e >= np.datetime64(ini, "h").astype(np.int64)
        disp = ~np.isnan(out[:, 0]) & desde
        print(f"{sid} {m['nombre'][:20]:20s} {disp.sum() / max(desde.sum(), 1):6.1%} de horas "
              f"desde {ini}; altitud estación {m['alt']} m, punto {elev:.0f} m", flush=True)


def cargar(sid: str, fuente: str = "ifs"):
    """(X, altitud del punto) o None si no hay datos."""
    f = FUENTES[fuente][2] / f"{sid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return z["X"], float(z["elev"])


if __name__ == "__main__":
    {"descargar": descargar, "procesar": procesar}[sys.argv[1]](*sys.argv[2:])
