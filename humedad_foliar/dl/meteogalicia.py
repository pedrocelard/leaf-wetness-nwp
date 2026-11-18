"""Red de MeteoGalicia con humedad foliar (parámetro HF_SUM_2m, horas mojadas en la hora), en
datos abiertos: unas 50 estaciones, sobre todo de la red agraria (identificadores 190xx), con
serie horaria desde enero de 2024 en el servicio de históricos.

Servicio: mgrss/observacion/datosHorariosEstacions.action, como mucho 12 horas por petición,
hasta 6 estaciones separadas por comas. `instanteLecturaUTC` marca el FINAL de la hora (la
radiación tras el amanecer cae una hora después que en la rejilla de AgroClim), así que la hora
de la rejilla es el instante menos una hora. Solo se guardan medidas con código de validación 1.

    .venv/bin/python humedad_foliar/dl/meteogalicia.py descargar   # dl/cache/meteogalicia/<año-mes>.npz
    .venv/bin/python humedad_foliar/dl/meteogalicia.py procesar    # dl/cache/MG<id>.npz y estaciones.json
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import comun_dl as c
import datos_dl

BASE = "https://servizos.meteogalicia.gal/mgrss/observacion/"
DIR = c.CACHE / "meteogalicia"
INICIO = dt.datetime(2024, 1, 1)
HORAS = 12
LOTE = 6  # estaciones por petición: con 7 o más el servidor devuelve una página de error
PARAM = {  # variable de la rejilla: códigos por orden de preferencia
    "t": ["TA_AVG_1.5m"], "hr": ["HR_AVG_1.5m"], "lluvia": ["PP_SUM_1.5m"],
    "viento": ["VV_AVG_2m", "VV_AVG_10m"], "rg": ["RS_AVG_1.5m"], "lw": ["HF_SUM_2m"],
}


def _get(ruta: str) -> dict:
    for intento in range(6):
        try:
            req = urllib.request.Request(BASE + ruta, headers={"User-Agent": "curl/8.5.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except Exception as ex:  # el servidor devuelve una página HTML de error si algo falla
            print(f"{ruta[:90]}: {ex}; reintento", flush=True)
            time.sleep(20 * (intento + 1))
    raise RuntimeError(ruta)


def estaciones_hf() -> dict:
    """Estaciones que hoy dan humedad foliar, con coordenadas y altitud."""
    ult = _get("ultimos10minEstacionsMeteo.action")["listUltimos10min"]
    ids = {e["idEstacion"] for e in ult
           if any(m["codigoParametro"].startswith("HF_") for m in e["listaMedidas"])}
    out = {}
    for e in _get("listaEstacionsMeteo.action")["listaEstacionsMeteo"]:
        if e["idEstacion"] in ids:
            out[e["idEstacion"]] = {"nombre": e["estacion"], "lat": e["lat"], "lon": e["lon"],
                                    "alt": e["altitude"], "concello": e["concello"]}
    return out


def _bloque(ids: list[int], ini: dt.datetime) -> list[tuple[int, int, dict]]:
    """(estación, hora de la rejilla, {variable: valor}) de 12 horas desde `ini` (hora de la rejilla)."""
    f = (ini + dt.timedelta(hours=1)).strftime("%d/%m/%Y%%20%H:%M")
    d = _get(f"datosHorariosEstacions.action?dataIni={f}&numHoras={HORAS}&idEst={','.join(map(str, ids))}")
    out = []
    for L in d["listHorarios"]:
        for i in L["listaInstantes"]:
            h = datos_dl._hora(dt.datetime.fromisoformat(i["instanteLecturaUTC"])) - 1
            m = {x["codigoParametro"]: x["valor"] for x in i["listaMedidas"]
                 if x["lnCodigoValidacion"] == 1}
            v = {k: next((m[cod] for cod in cods if cod in m), np.nan) for k, cods in PARAM.items()}
            out.append((L["idEstacion"], h, v))
    return out


def _mes(ids: list[int], anio: int, mes: int) -> None:
    dest = DIR / f"{anio}-{mes:02d}.npz"
    ini = dt.datetime(anio, mes, 1)
    ahora = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    fin = min(dt.datetime(anio + mes // 12, mes % 12 + 1, 1), ahora - dt.timedelta(hours=HORAS))
    filas = []
    t = ini
    while t < fin:
        for k in range(0, len(ids), LOTE):
            filas += _bloque(ids[k:k + LOTE], t)
        t += dt.timedelta(hours=HORAS)
    sid = np.array([f[0] for f in filas], np.int32)
    hora = np.array([f[1] for f in filas], np.int64)
    X = np.array([[f[2][k] for k in PARAM] for f in filas], np.float32)
    completo = fin == dt.datetime(anio + mes // 12, mes % 12 + 1, 1)
    parcial = DIR / f"{anio}-{mes:02d}_parcial.npz"
    np.savez_compressed(dest if completo else parcial, sid=sid, hora=hora, X=X)
    if completo:
        parcial.unlink(missing_ok=True)
    print(f"{anio}-{mes:02d}: {len(filas)} filas, humedad foliar en {np.isfinite(X[:, -1]).sum()}", flush=True)


def descargar() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    est = estaciones_hf()
    (DIR / "estaciones.json").write_text(json.dumps(est, indent=1, ensure_ascii=False))
    ids = sorted(est)
    print(f"{len(ids)} estaciones con humedad foliar", flush=True)
    hoy = dt.datetime.now(dt.timezone.utc)
    meses = []
    a, m = INICIO.year, INICIO.month
    while (a, m) <= (hoy.year, hoy.month):
        if not (DIR / f"{a}-{m:02d}.npz").exists():
            meses.append((a, m))
        a, m = a + m // 12, m % 12 + 1
    with ThreadPoolExecutor(3) as ex:  # tres meses a la vez; cada petición tarda ~1 s
        for r in ex.map(lambda am: _mes(ids, *am), meses):
            pass


def procesar() -> None:
    est = {int(k): v for k, v in json.loads((DIR / "estaciones.json").read_text()).items()}
    partes = sorted(p for p in DIR.glob("20*.npz"))
    sid = np.concatenate([np.load(p)["sid"] for p in partes])
    hora = np.concatenate([np.load(p)["hora"] for p in partes])
    X = np.concatenate([np.load(p)["X"] for p in partes])
    X[X <= -9999] = np.nan
    indice = json.loads((c.CACHE / "estaciones.json").read_text())
    for i, m in est.items():
        s = sid == i
        if not s.any():
            continue
        lw = np.clip(X[s, -1], 0, 1)
        cols = {k: X[s, j] for j, k in enumerate(PARAM)}
        cols["lw"] = lw
        clave = f"MG{i}"
        indice[clave] = {"red": "meteogalicia", "nombre": m["nombre"], "lat": m["lat"], "lon": m["lon"],
                         "alt": m["alt"], "reubicacion": None, **datos_dl.guardar(clave, hora[s], cols)}
        print(f"{clave} {m['nombre'][:22]:22s} {indice[clave]['horas_etiquetadas']:>7d} h etiquetadas, "
              f"{indice[clave]['horas_qc']:>6d} con marca de calidad", flush=True)
    (c.CACHE / "estaciones.json").write_text(json.dumps(indice, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"descargar": descargar, "procesar": procesar}[sys.argv[1]]()
