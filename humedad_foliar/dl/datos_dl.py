"""Conjunto unificado para el artículo de aprendizaje profundo: AgroClim (Francia) + Galicia.

Cada estación se guarda en una rejilla horaria regular (huecos = NaN), con las mismas
variables en todas las redes, en `dl/cache/<sid>.npz`, y un `dl/cache/estaciones.json` con
los metadatos. Así los modelos no tienen que volver a leer los .tab ni los .xls.

Variables (float32, NaN si falta):
  t     temperatura (°C)
  hr    humedad relativa (%)
  lluvia (mm/h)
  viento (m/s)       Francia: vt. Galicia: solo donde el Excel lo trae
  rg    radiación global media de la hora (W/m²). AgroClim la da en J/cm² por hora
        (x 10000 / 3600); en Galicia solo Rus tiene piranómetro (columna promedio del Excel,
        que el parser de la app no lee y se extrae aquí aparte)
  lw    etiqueta: fracción de la hora con hoja mojada (0..1). Galicia: minutos / 60

Control de calidad (`qc`, uint8, bit a bit), con los mismos detectores que la app
(app/wetness/quality.py), marcados por día y SIN descartar nada (se decide al entrenar):
  1 hoja mojada con aire seco · 2 racha atascada en mojado · 4 racha atascada en seco
  8 higrómetro sospechoso

Hora: todo en UTC. AgroClim `heure` 1..24 se convierte como date_j + (heure - 1) h, igual que
en `agroclim.py` (el máximo de temperatura cae a las 13-14 h, coherente con UTC). El Excel de
FieldClimate de Galicia viene en hora local de Madrid (máximo a las 16-17 h), así que se pasa a
UTC; en el cambio de otoño la hora repetida se queda con la última lectura.

    .venv/bin/python humedad_foliar/dl/datos_dl.py [--solo-galicia]
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import sys
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.modules.data_import import excel_parser as xp  # noqa: E402
from app.modules.data_import.excel_parser import ImportedObservation, parse_excel  # noqa: E402
from app.wetness.quality import detect_suspect_ranges  # noqa: E402

HF = ROOT / "humedad_foliar"
AGRO_DIR = HF / "datos_agroclim"
GAL_DIRS = [HF / "datos", HF / "datos_2026"]
CACHE = Path(__file__).resolve().parent / "cache"

VARS = ["t", "hr", "lluvia", "viento", "rg", "lw"]
EPOCH = dt.datetime(1970, 1, 1)

GALICIA = {  # nombre, lat, lon (figura_mapa_estaciones.py). Altitud pendiente de FieldClimate.
    "00204103": ("Rus", 43.162, -8.638),
    "0120611C": ("Betán", 42.240, -7.714),
    "0310C23B": ("Inorde", 42.099, -7.726),
}

MADRID = ZoneInfo("Europe/Madrid")


def _hora(ts: dt.datetime) -> int:
    return int((ts - EPOCH).total_seconds() // 3600)


def _hora_utc_madrid(ts: dt.datetime) -> int:
    local = ts.replace(minute=0, second=0, microsecond=0, tzinfo=MADRID)
    return _hora(local.astimezone(dt.timezone.utc).replace(tzinfo=None))


def _bit(reason: str) -> int:
    """Bit del detector según el texto de app/wetness/quality.py."""
    if "aire muy baja" in reason:
        return 1
    if "pegada a 60" in reason:
        return 2
    if "sin mojadura" in reason:
        return 4
    if "Media de HR" in reason:
        return 8
    raise ValueError(f"motivo de QC desconocido: {reason}")


def _rejilla(horas: np.ndarray, columnas: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Coloca las filas en una rejilla horaria continua; duplicados: gana la última."""
    h0, h1 = int(horas.min()), int(horas.max())
    n = h1 - h0 + 1
    idx = horas - h0
    out = {}
    for k in VARS:
        a = np.full(n, np.nan, dtype=np.float32)
        v = columnas.get(k)
        if v is not None:
            a[idx] = v
        out[k] = a
    return np.arange(h0, h1 + 1, dtype=np.int64), out


def _qc(horas: np.ndarray, d: dict) -> np.ndarray:
    """Detectores de la app sobre la rejilla; máscara por hora."""
    obs = []
    for i in np.flatnonzero(~np.isnan(d["lw"]) | ~np.isnan(d["hr"])):
        ts = EPOCH + dt.timedelta(hours=int(horas[i]))
        f = lambda k: None if np.isnan(d[k][i]) else float(d[k][i])  # noqa: E731
        lw = f("lw")
        obs.append(ImportedObservation(timestamp=ts, temperature_c=f("t"),
                                       relative_humidity_pct=f("hr"), rainfall_mm=f("lluvia"),
                                       leaf_wetness_minutes=None if lw is None else lw * 60))
    qc = np.zeros(len(horas), dtype=np.uint8)
    if not obs:
        return qc
    dias = (horas // 24).astype(np.int64)  # día UTC de cada hora de la rejilla
    for r in detect_suspect_ranges(obs):
        d0 = (dt.datetime.combine(r.start, dt.time()) - EPOCH).days
        d1 = (dt.datetime.combine(r.end, dt.time()) - EPOCH).days
        qc[(dias >= d0) & (dias <= d1)] |= _bit(r.reason)
    return qc


def _num(x: str) -> float:
    x = x.strip()
    if not x:
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def leer_agroclim(path: Path) -> tuple[str, np.ndarray, dict]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        rd = csv.reader(fh, delimiter="\t")
        cab = next(rd)
        ix = {k: i for i, k in enumerate(cab)}
        horas, cols = [], {k: [] for k in ("t", "u", "rr", "vt", "rg", "h")}
        sid = None
        for c in rd:
            if len(c) < len(cab):
                c = c + [""] * (len(cab) - len(c))
            d, hr = c[ix["date_j"]].strip(), _num(c[ix["heure"]])
            if not d or np.isnan(hr):
                continue
            sid = sid or c[ix["station_id"]].strip()
            day = dt.date.fromisoformat(d)
            horas.append((day - EPOCH.date()).days * 24 + int(hr) - 1)
            for k in cols:
                cols[k].append(_num(c[ix[k]]) if k in ix else np.nan)
    horas = np.asarray(horas, dtype=np.int64)
    a = {k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}
    lw = a["h"]
    lw[(lw < 0) | (lw > 1)] = np.nan
    columnas = {"t": a["t"], "hr": a["u"], "lluvia": a["rr"], "viento": a["vt"],
                "rg": a["rg"] * (10000 / 3600), "lw": lw}
    return sid or path.stem.split("_")[1], horas, columnas


def radiacion_fieldclimate(path: str) -> dict[dt.datetime, float]:
    """Columna 'Radiación solar [W/m2]' / promedio del SpreadsheetML de FieldClimate."""
    raw = Path(path).read_bytes().lstrip(b"\xef\xbb\xbf")
    if not raw.lstrip().startswith((b"<?xml", b"<Workbook")):
        return {}
    filas = xp.ET.fromstring(raw).find("ss:Worksheet", xp._NS).find("ss:Table", xp._NS) \
        .findall("ss:Row", xp._NS)
    grupos = []
    for cell in filas[0].findall("ss:Cell", xp._NS):
        d = cell.find("ss:Data", xp._NS)
        grupos += [d.text if d is not None else None] * (int(cell.get(f"{{{xp._SS_NS}}}MergeAcross", "0")) + 1)
    subs = xp._row_values(filas[1])
    try:
        i_t = next(i for i, (g, s) in enumerate(zip(grupos, subs))
                   if "fecha" in xp._norm(g or "") + xp._norm(s or ""))
        i_r = next(i for i, (g, s) in enumerate(zip(grupos, subs))
                   if g and "radiaci" in xp._norm(g) and s and "promedio" in xp._norm(s))
    except StopIteration:
        return {}
    out = {}
    for fila in filas[2:]:
        v = xp._row_values(fila)
        if len(v) > max(i_t, i_r) and v[i_t] and v[i_r] not in (None, ""):
            ts, r = xp._parse_timestamp(v[i_t]), xp._to_float(v[i_r])
            if ts is not None and r is not None and 0 <= r <= 1400:  # el piranómetro de Rus
                out[ts] = r  # muere a mediados de 2022 y deja lecturas sueltas de hasta 5562
    return out


def leer_galicia(sid: str) -> tuple[np.ndarray, dict]:
    paths = []
    for d in GAL_DIRS:
        paths += sorted(glob.glob(str(d / f"{sid}_*.xls")) + glob.glob(str(d / f"{sid}_*.xlsx")))
    filas, rad = {}, {}
    for p in paths:  # 2026 va al final: si hay solape, gana el fichero más reciente
        for o in parse_excel(p):
            filas[_hora_utc_madrid(o.timestamp)] = o
        for ts, r in radiacion_fieldclimate(p).items():
            rad[_hora_utc_madrid(ts)] = r
    horas = np.asarray(sorted(filas), dtype=np.int64)
    g = lambda v: np.nan if v is None else v  # noqa: E731
    obs = [filas[h] for h in horas]
    lw = np.asarray([g(o.leaf_wetness_minutes) for o in obs], dtype=np.float32) / 60
    lw = np.clip(lw, 0, 1)
    columnas = {
        "t": np.asarray([g(o.temperature_c) for o in obs], dtype=np.float32),
        "hr": np.asarray([g(o.relative_humidity_pct) for o in obs], dtype=np.float32),
        "lluvia": np.asarray([g(o.rainfall_mm) for o in obs], dtype=np.float32),
        "viento": np.asarray([g(o.wind_speed_ms) for o in obs], dtype=np.float32),
        "rg": np.asarray([rad.get(int(h), np.nan) for h in horas], dtype=np.float32),
        "lw": lw,
    }
    return horas, columnas


def meta_agroclim() -> dict:
    out = {}
    with open(AGRO_DIR / "stations_meta.tab", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            k = {kk.split(" (")[0].strip(): v for kk, v in r.items()}
            out[k["STATION ID"].strip()] = {
                "nombre": k["City"].strip().strip('"'),
                "lat": float(k["Latitude"]), "lon": float(k["Longitude"]),
                "alt": float(k["Altitude"]),
                "reubicacion": k.get("Relocation date", "").strip().strip('"') or None,
            }
    return out


def guardar(sid: str, horas: np.ndarray, columnas: dict) -> dict:
    horas, d = _rejilla(horas, columnas)
    qc = _qc(horas, d)
    np.savez_compressed(CACHE / f"{sid}.npz", hora=horas, qc=qc, **d)
    lab = ~np.isnan(d["lw"])
    return {
        "inicio": str(EPOCH + dt.timedelta(hours=int(horas[0]))),
        "fin": str(EPOCH + dt.timedelta(hours=int(horas[-1]))),
        "horas_rejilla": int(len(horas)),
        "horas_etiquetadas": int(lab.sum()),
        "horas_qc": int((lab & (qc > 0)).sum()),
    }


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    meta = meta_agroclim()
    solo_galicia = "--solo-galicia" in sys.argv  # Francia ya en caché: no se vuelve a leer
    indice = CACHE / "estaciones.json"
    estaciones = json.loads(indice.read_text()) if solo_galicia and indice.exists() else {}
    for p in [] if solo_galicia else sorted(AGRO_DIR.glob("agroclim_*_hourly.tab")):
        sid, horas, cols = leer_agroclim(p)
        m = meta.get(sid, {})
        red = "ultramar" if sid.startswith("97") else "francia"
        estaciones[sid] = {"red": red, **m, **guardar(sid, horas, cols)}
        print(f"{sid} {red:8s} {estaciones[sid]['horas_etiquetadas']:>8d} h etiquetadas", flush=True)
    for sid, (nombre, lat, lon) in GALICIA.items():
        horas, cols = leer_galicia(sid)
        estaciones[sid] = {"red": "galicia", "nombre": nombre, "lat": lat, "lon": lon,
                           "alt": None, "reubicacion": None, **guardar(sid, horas, cols)}
        print(f"{sid} galicia  {estaciones[sid]['horas_etiquetadas']:>8d} h etiquetadas", flush=True)
    (CACHE / "estaciones.json").write_text(json.dumps(estaciones, indent=1, ensure_ascii=False))
    tot = sum(e["horas_etiquetadas"] for e in estaciones.values())
    print(f"\n{len(estaciones)} estaciones, {tot:,} horas etiquetadas")


if __name__ == "__main__":
    main()
