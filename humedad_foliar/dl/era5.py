"""ERA5-Land horario en el punto de cada estación (Copernicus CDS, conjunto de series temporales
`reanalysis-era5-land-timeseries`). Da a todas las estaciones las mismas variables, tengan o no
piranómetro o anemómetro, y añade la radiación de onda larga descendente, que no mide ninguna.

Requiere ~/.cdsapirc con la clave de CDS y la licencia de ERA5-Land aceptada en la web.

    .venv/bin/python humedad_foliar/dl/era5.py descargar   # crudo en dl/cache/era5/<sid>.zip|csv
    .venv/bin/python humedad_foliar/dl/era5.py procesar    # dl/cache/era5/<sid>.npz, alineado
                                                           # con las horas UTC de la estación
"""
from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import comun_dl as c

DIR = c.CACHE / "era5"
VARIABLES = ["2m_temperature", "2m_dewpoint_temperature", "skin_temperature",
             "surface_solar_radiation_downwards", "surface_thermal_radiation_downwards",
             "10m_u_component_of_wind", "10m_v_component_of_wind", "total_precipitation",
             "surface_pressure"]  # la serie temporal puntual no ofrece humedad del suelo
SIGMA = 5.670374e-8
# Estaciones costeras cuyo punto cae en una celda de mar de ERA5-Land: se usa la celda de tierra
# de al lado (desplazamiento en grados de latitud y longitud).
DESPLAZAR = {"34150002": (0.0, -0.15), "34337004": (0.1, 0.0)}
CANALES = ["e5_t", "e5_dpd", "e5_rs", "e5_rl", "e5_rl_neta", "e5_viento", "e5_lluvia",
           "e5_skt_t"]


def _meta():
    import json
    return json.loads((c.CACHE / "estaciones.json").read_text())


def descargar_una(sid: str, m: dict) -> str:
    import cdsapi
    dest = DIR / f"{sid}.raw"
    if dest.exists():
        return f"{sid} ya estaba"
    d = np.load(c.CACHE / f"{sid}.npz")["hora"]
    ini = str(d[0].astype("datetime64[h]").astype("datetime64[D]") - np.timedelta64(100, "D"))
    fin = str(d[-1].astype("datetime64[h]").astype("datetime64[D]"))
    dla, dlo = DESPLAZAR.get(sid, (0.0, 0.0))
    req = {"variable": VARIABLES, "location": {"longitude": m["lon"] + dlo, "latitude": m["lat"] + dla},
           "date": [f"{ini}/{fin}"], "data_format": "csv"}
    tmp = DIR / f"{sid}.part"
    cdsapi.Client(quiet=True).retrieve("reanalysis-era5-land-timeseries", req).download(str(tmp))
    tmp.rename(dest)
    return f"{sid} {ini}..{fin} descargado"


def descargar() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    meta = {s: m for s, m in _meta().items() if m["horas_etiquetadas"] > 0}
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda kv: _seguro(*kv), meta.items()):
            print(r, flush=True)


def _seguro(sid, m):
    try:
        return descargar_una(sid, m)
    except Exception as e:  # una estación fallida no para las demás
        return f"{sid} ERROR {type(e).__name__}: {e}"


def _leer_crudo(sid: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Une los CSV del zip (uno por grupo de variables): horas (datetime64[h]) y {variable: valor}."""
    raw = (DIR / f"{sid}.raw").read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        textos = [z.read(n).decode() for n in z.namelist() if n.endswith(".csv")]
    horas, vals = None, {}
    for txt in textos:
        lineas = txt.strip().splitlines()
        cab = lineas[0].split(",")
        filas = [l.split(",") for l in lineas[1:]]
        h = np.array([f[0] for f in filas], dtype="datetime64[h]")
        if horas is None:
            horas = h
        assert np.array_equal(h, horas), "las variables no comparten horas"
        for k, nom in enumerate(cab):
            if nom not in ("valid_time", "latitude", "longitude"):
                vals[nom] = np.array([float(f[k]) if f[k] else np.nan for f in filas])
    return horas, vals


def _desacumular(v: np.ndarray, horas: np.ndarray) -> np.ndarray:
    """ERA5-Land acumula radiación y lluvia desde las 00 UTC. Si la serie ya viene por horas (no
    crece a lo largo del día), se deja igual."""
    h = horas % 24
    dif = np.diff(v, prepend=np.nan)
    acumulada = np.nanmean(dif[h != 1] >= -1e-9) > 0.97 and np.nanmean(v[h == 0]) > 2 * np.nanmean(v[h == 1])
    if not acumulada:
        return v
    out = dif.copy()
    out[h == 1] = v[h == 1]  # el primer paso del día (01 UTC) es la propia acumulación
    return np.clip(out, 0, None)


def procesar() -> None:
    meta = _meta()
    for sid, m in meta.items():
        if not (DIR / f"{sid}.raw").exists():
            continue
        h_dt, v = _leer_crudo(sid)
        horas = h_dt.astype(np.int64)
        t2, td, skt = v["t2m"] - 273.15, v["d2m"] - 273.15, v["skt"] - 273.15
        rs = _desacumular(v["ssrd"], horas) / 3600
        rl = _desacumular(v["strd"], horas) / 3600
        u, w = v["u10"], v["v10"]
        tp = _desacumular(v["tp"], horas) * 1000
        X = np.column_stack([t2, t2 - td, rs, rl, rl - SIGMA * (t2 + 273.15) ** 4, np.hypot(u, w),
                             tp, skt - t2]).astype(np.float32)
        # alineado con la rejilla horaria de la estación
        hora_e = np.load(c.CACHE / f"{sid}.npz")["hora"].astype("datetime64[h]").astype(np.int64)
        out = np.full((len(hora_e), X.shape[1]), np.nan, np.float32)
        i = np.searchsorted(horas, hora_e)
        ok = (i < len(horas)) & (horas[np.clip(i, 0, len(horas) - 1)] == hora_e)
        out[ok] = X[i[ok]]
        np.savez_compressed(DIR / f"{sid}.npz", X=out)
        print(f"{sid} {m['nombre']}: {ok.mean():.1%} horas con ERA5; rs medio {np.nanmean(rs):.0f} W/m², "
              f"rl medio {np.nanmean(rl):.0f} W/m², lluvia {np.nansum(tp) / (len(tp) / 8766):.0f} mm/año")


def cargar(sid: str) -> np.ndarray:
    return np.load(DIR / f"{sid}.npz")["X"]


if __name__ == "__main__":
    {"descargar": descargar, "procesar": procesar}[sys.argv[1]]()
