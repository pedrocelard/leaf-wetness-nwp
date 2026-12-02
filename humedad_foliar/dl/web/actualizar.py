"""Mapa web de humedad foliar de Galicia: última semana, hora a hora. Lo ejecuta GitHub Actions cada
3 h, en CPU y sin más datos que modelo/modelo.npz (preparar.py) y lo que descarga de Open-Meteo.

Por píxel, lo mismo que mapa.py predecir: IFS y AROME de la Historical Forecast API en la rejilla de
0,1°, interpolados y corregidos a la altitud del píxel; la GRU de cada semilla con su vector de
terreno; la probabilidad es la media de las semillas. Se descargan 14 días y se publican los 7
últimos: la primera semana sirve de calentamiento de la red.

Donde AROME France HD no tiene dato (fuera de su dominio, en la Costa da Morte, o en un corte) se usa
HARMONIE-AROME de DMI, que cubre toda Galicia, sin radiación ni nubosidad total (AROME no las da y
la red no las vio). En los puntos de la rejilla vecinos a los que faltan, una mezcla progresiva de
los dos evita el salto (harmonie.py: sin reentrenar, en 2025 la GRU con HARMONIE acierta 83,3 % de
las horas frente a 83,9 % con AROME y 80,9 % solo con IFS).

    python humedad_foliar/dl/web/actualizar.py salida/             # salida/datos/*.gz y meta.json
    python humedad_foliar/dl/web/actualizar.py salida/ --cache ifs.npz arome.npz   # sin descargar

Ficheros (uint8, [hora][píxel], píxeles en el orden de la rejilla, gzip):
  p.bin.gz   probabilidad de mojado en % (255: sin dato)
  s.bin.gz   bit k = 1 si la semilla k da probabilidad >= 0,5
  hr.bin.gz  humedad relativa de AROME (o HARMONIE donde falta) en el píxel (%), 255 sin dato
  t.bin.gz   temperatura de AROME (o HARMONIE donde falta) en el píxel, (T + 30) x 4, 255 sin dato
  relleno.bin.gz  peso de HARMONIE en cada píxel x 100 (0: solo AROME), en la última hora
  mascara.bin.gz  1 en las celdas de la rejilla dentro de Galicia (filas desde el sur)
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MODELO = Path(__file__).resolve().parent / "modelo" / "modelo.npz"
URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
VARS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "precipitation",
        "shortwave_radiation", "wind_speed_10m", "cloud_cover", "cloud_cover_low"]
FUENTES = {"ifs": "ecmwf_ifs", "arome": "meteofrance_arome_france_hd", "harmonie": "dmi_harmonie_arome_europe"}
SIN_AROME = [4, 6]  # radiación y nubosidad total: vacías en AROME France HD
TRANSICION = 2  # puntos de 0,1° de mezcla alrededor de los que no tienen AROME
PASO, PASO_NWP = 0.01, 0.1
LOTE_NWP = 100  # pocas conexiones: desde GitHub, algunas se quedan colgadas al abrirse
DIAS, HORAS = 14, 168  # descargados, publicados


# ---------------------------------------------------------------- descarga

def descargar(fuente: str, pts: np.ndarray, ini: str, fin: str) -> dict:
    X, elev, hora = [], [], None
    for k in range(0, len(pts), LOTE_NWP):
        lote = pts[k:k + LOTE_NWP]
        url = (f"{URL}?latitude={','.join(f'{a * PASO_NWP:.1f}' for a, _ in lote)}"
               f"&longitude={','.join(f'{b * PASO_NWP:.1f}' for _, b in lote)}&hourly={','.join(VARS)}"
               f"&models={FUENTES[fuente]}&start_date={ini}&end_date={fin}&timezone=GMT&wind_speed_unit=ms")
        for intento in range(15):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    j = json.loads(r.read())
                assert isinstance(j, list) and len(j) == len(lote) and "hourly" in j[0]
                break
            except Exception as ex:  # 429: límite por minuto; lo demás, fallos pasajeros
                # (respuestas cortadas o 500 mientras Open-Meteo actualiza sus ficheros)
                print(f"{fuente} lote {k}: {ex}; reintento", flush=True)
                time.sleep(60 if "429" in str(ex) else min(10 + 5 * intento, 60))
        else:
            raise RuntimeError(f"{fuente}: no se pudo descargar el lote {k}")
        for o in j:
            d = o["hourly"]
            X.append(np.array([[np.nan if z is None else z for z in d[v]] for v in VARS], np.float32).T)
            elev.append(o["elevation"])
            hora = np.array(d["time"], dtype="datetime64[h]").astype(np.int64)
        time.sleep(15)  # cada punto cuenta como una petición: así quedan unas 400 por minuto (límite, 600)
    print(f"{fuente}: {len(X)} puntos x {len(hora)} horas", flush=True)
    return {"X": np.stack(X), "elev": np.array(elev, np.float32), "ij": pts, "hora": hora}


def rellenar(Ga: dict) -> dict:
    """AROME con HARMONIE donde falta: peso 1 en el punto y hora sin AROME, y en los TRANSICION
    puntos de alrededor (distancia de Chebyshev en la rejilla de 0,1°) un peso que baja hasta 0.
    Solo se descarga HARMONIE donde hace falta, para no pasar del límite diario de Open-Meteo."""
    falta = np.isnan(Ga["X"][..., 0])  # (puntos, horas)
    hay = falta.any(1)
    if not hay.any():
        Ga["relleno"] = np.zeros(len(Ga["ij"]), np.float32)
        return Ga
    ij = Ga["ij"]
    d = np.abs(ij[:, None, :] - ij[None, hay, :]).max(-1).min(1)  # distancia al punto más cercano sin AROME
    cerca = d <= TRANSICION
    dias = Ga["hora"].astype("datetime64[h]").astype("datetime64[D]")
    Gh = descargar("harmonie", ij[cerca], str(dias[0]), str(dias[-1]))
    h = np.searchsorted(Gh["hora"], Ga["hora"])
    Xh = Gh["X"][:, np.clip(h, 0, len(Gh["hora"]) - 1)]
    Xh[:, Gh["hora"][np.clip(h, 0, len(Gh["hora"]) - 1)] != Ga["hora"]] = np.nan
    Xh[..., SIN_AROME] = np.nan
    X = Ga["X"].copy()
    w = np.zeros(falta.shape, np.float32)
    w[cerca] = (1 - d[cerca] / (TRANSICION + 1))[:, None]
    w[falta] = 1.0
    Xa, Xc, wc = X[cerca], Xh, w[cerca]
    ok = np.isfinite(Xc)
    mezcla = np.where(ok, wc[..., None] * Xc + (1 - wc[..., None]) * np.nan_to_num(Xa), Xa)
    mezcla = np.where(np.isnan(Xa) & ok, Xc, mezcla)  # sin AROME: solo HARMONIE
    for k in SIN_AROME:
        mezcla[..., k] = Xa[..., k]
    X[cerca] = mezcla
    Ga["X"], Ga["relleno"] = X, w[:, -1]
    print(f"HARMONIE: {hay.sum()} puntos sin AROME, {cerca.sum()} con mezcla", flush=True)
    return Ga


# ---------------------------------------------------------------- entradas (como secuencia.py y mapa.py)

def _es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def _esquinas(ij: np.ndarray, M: dict, sel: np.ndarray):
    """Para cada píxel, los índices de las 4 esquinas de su celda de 0,1° y sus pesos bilineales."""
    pos = {tuple(p): k for k, p in enumerate(ij)}
    fi, fj = M["lat"][sel] / PASO_NWP, M["lon"][sel] / PASO_NWP
    i0, j0 = np.floor(fi + 1e-6).astype(int), np.floor(fj + 1e-6).astype(int)
    a, b = fi - i0, fj - j0
    for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
        yield np.array([pos[(x + di, y + dj)] for x, y in zip(i0, j0)]), w


def bilineal(v: np.ndarray, ij: np.ndarray, M: dict) -> np.ndarray:
    return sum(w * v[k] for k, w in _esquinas(ij, M, np.arange(len(M["lat"]))))


def en_pixeles(G: dict, M: dict, sel: np.ndarray) -> np.ndarray:
    """(píxeles, horas, variables) interpolado y corregido a la altitud del píxel (mapa._en_pixeles)."""
    X, zc = 0.0, 0.0
    for k, w in _esquinas(G["ij"], M, sel):
        X = X + w[:, None, None] * G["X"][k]
        zc = zc + w * G["elev"][k]
    X = X.astype(np.float32)
    dz = (M["z"][sel] - zc)[:, None]
    t = X[..., 0] - 0.0065 * dz
    td = np.minimum(X[..., 1] - 0.002 * dz, t)
    X[..., 0], X[..., 1] = t, td
    X[..., 2] = np.clip(100 * _es(td) / _es(t), 0, 100)
    return X


def met_nwp(X0: np.ndarray) -> list:
    """secuencia._met_nwp: t, hr, lluvia, td, t-td, déficit, viento, radiación, nubosidad total y baja."""
    t, td, hr = (X0[:, k].astype(float) for k in (0, 1, 2))
    return [t, hr, np.log1p(np.clip(X0[:, 3], 0, None)), td, t - td, _es(t) * (1 - np.clip(hr, 0, 100) / 100),
            X0[:, 5], np.log1p(np.clip(X0[:, 4], 0, None)), X0[:, 6], X0[:, 7]]


def elevacion_solar(hora: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """comun_dl.elevacion_solar: seno de la elevación solar a mitad de la hora (UTC)."""
    dias = (hora // 24).astype(float)
    doy = (dias - np.floor((dias + 0.5) / 365.2425) * 365.2425)
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    ang = np.radians(15.0 * ((hora % 24) + 0.5 + lon / 15.0 - 12.0))
    la = np.radians(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ang)


def entradas(Gi: dict, Ga: dict, M: dict, sel: np.ndarray, hora: np.ndarray):
    n, n_h = len(sel), len(hora)
    Xi, Xa = en_pixeles(Gi, M, sel), en_pixeles(Ga, M, sel)
    mi = [v.reshape(n, n_h) for v in met_nwp(Xi.reshape(-1, Xi.shape[-1]))]
    ma = [v.reshape(n, n_h) for v in met_nwp(Xa.reshape(-1, Xa.shape[-1]))]
    sol = np.stack([elevacion_solar(hora, la, lo) for la, lo in zip(M["lat"][sel], M["lon"][sel])])
    doy = 2 * np.pi * ((hora // 24) % 365.2425) / 365.2425
    rep = lambda v: np.broadcast_to(np.asarray(v, float)[:, None], (n, n_h))  # noqa: E731
    cero = rep(np.zeros(n))
    cols = [*mi[:6], sol, cero + np.sin(doy), cero + np.cos(doy), *mi[6:], rep(M["lat"][sel]), rep(M["lon"][sel]),
            rep(M["z"][sel]), *ma]
    return np.stack(cols, -1).astype(np.float32), Xa


# ---------------------------------------------------------------- red

def redes(M: dict):
    import torch
    import torch.nn as nn
    out = []
    for s in range(int(M["n_semillas"])):
        w = {k[len(f"s{s}_"):]: torch.from_numpy(v) for k, v in M.items() if k.startswith(f"s{s}_r") or
             k.startswith(f"s{s}_sal")}
        rnn = nn.GRU(w["rnn.weight_ih_l0"].shape[1], w["rnn.weight_hh_l0"].shape[1], 2, batch_first=True)
        sal = nn.Linear(w["sal.weight"].shape[1], 1)
        rnn.load_state_dict({k[4:]: v for k, v in w.items() if k.startswith("rnn.")})
        sal.load_state_dict({k[4:]: v for k, v in w.items() if k.startswith("sal.")})
        out.append((rnn.eval(), sal.eval(), M[f"s{s}_media"], M[f"s{s}_desv"], M[f"s{s}_terreno"].astype(np.float32)))
    return out


def probabilidades(M: dict, Gi: dict, Ga: dict, lote: int = 2048):
    """(semillas, píxeles, horas) de probabilidad, y HR y temperatura de AROME en cada píxel."""
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    hora = Gi["hora"]
    assert np.array_equal(hora, Ga["hora"])
    nets = redes(M)
    n_px, n_h = len(M["lat"]), len(hora)
    P = np.zeros((len(nets), n_px, n_h), np.float32)
    HR = np.zeros((n_px, n_h), np.float32)
    T = np.zeros((n_px, n_h), np.float32)
    t0 = time.time()
    for s in range(0, n_px, lote):
        sel = np.arange(s, min(n_px, s + lote))
        X, Xa = entradas(Gi, Ga, M, sel, hora)
        HR[sel], T[sel] = Xa[..., 2], Xa[..., 0]
        hueco = np.isnan(X)
        for k, (rnn, sal, media, desv, ter) in enumerate(nets):
            Z = np.concatenate([np.nan_to_num((X - media) / desv, nan=0.0), hueco,
                                np.broadcast_to(ter[sel][:, None, :], (len(sel), n_h, ter.shape[1]))], -1)
            with torch.no_grad():
                P[k, sel] = torch.sigmoid(sal(rnn(torch.from_numpy(Z.astype(np.float32)))[0]).squeeze(-1)).numpy()
        print(f"  {sel[-1] + 1}/{n_px} píxeles ({time.time() - t0:.0f} s)", flush=True)
    return P, HR, T


# ---------------------------------------------------------------- publicación

def _u8(x: np.ndarray, esc: float, des: float = 0.0) -> np.ndarray:
    y = np.clip(np.round((x + des) * esc), 0, 254)
    return np.where(np.isfinite(x), y, 255).astype(np.uint8)


def publicar(dest: Path, M: dict, hora: np.ndarray, P, HR, T, Ga: dict) -> None:
    d = dest / "datos"
    d.mkdir(parents=True, exist_ok=True)
    # última hora en la que AROME llega a casi tantos píxeles como en su mejor hora (algunos píxeles
    # de costa no tienen nunca dato); de ella hacia atrás, HORAS horas
    f = np.isfinite(T).mean(0)
    ok = f >= f.max() - 0.01
    fin = int(np.nonzero(ok)[0][-1]) + 1
    ini = fin - HORAS
    assert ini >= 48, "faltan horas de calentamiento"
    p = P[:, :, ini:fin]
    bits = sum(((p[k] >= 0.5).astype(np.uint8) << k) for k in range(len(p)))
    capas = {"p": _u8(p.mean(0), 100), "s": bits, "hr": _u8(HR[:, ini:fin], 1), "t": _u8(T[:, ini:fin], 4, 30)}
    for nom, v in capas.items():
        (d / f"{nom}.bin.gz").write_bytes(gzip.compress(np.ascontiguousarray(v.T).tobytes(), 9))
    rel = bilineal(Ga["relleno"], Ga["ij"], M)
    (d / "relleno.bin.gz").write_bytes(gzip.compress(_u8(rel, 100).tobytes(), 9))
    forma = tuple(int(x) for x in M["forma"])
    masc = np.zeros(forma, np.uint8)
    masc[M["i"], M["j"]] = 1
    (d / "mascara.bin.gz").write_bytes(gzip.compress(masc.tobytes(), 9))
    h0 = np.datetime64(int(hora[ini]), "h")
    meta = {"hora0": str(h0) + ":00Z", "horas": HORAS, "pixeles": len(M["lat"]), "filas": forma[0],
            "columnas": forma[1], "la0": float(M["la0"]), "lo0": float(M["lo0"]), "paso": PASO,
            "semillas": int(M["n_semillas"]), "generado": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"publicado: {meta['hora0']} + {HORAS} h en {d}", flush=True)


def main(args: list) -> None:
    dest = Path(args[0])
    M = dict(np.load(MODELO))
    if "--cache" in args:  # comprobación con descargas ya hechas (mapa.py nwp)
        k = args.index("--cache")
        Gi, Ga = (dict(np.load(f)) for f in args[k + 1:k + 3])
    else:
        hoy = dt.datetime.now(dt.timezone.utc).date()
        ini, fin = str(hoy - dt.timedelta(days=DIAS)), str(hoy)
        pts = M["gruesa"]
        Gi, Ga = (descargar(f, pts, ini, fin) for f in ("ifs", "arome"))
        if "--guardar" in args:
            np.savez(dest / "ifs.npz", **Gi), np.savez(dest / "arome.npz", **Ga)
    ahora = np.datetime64(dt.datetime.now(dt.timezone.utc).replace(tzinfo=None), "h").astype(np.int64)
    for G in (Gi, Ga):  # solo hasta la hora actual: lo posterior es predicción a futuro
        sel = G["hora"] <= ahora
        G["X"], G["hora"] = G["X"][:, sel], G["hora"][sel]
    Ga = rellenar(Ga)
    P, HR, T = probabilidades(M, Gi, Ga)
    publicar(dest, M, Gi["hora"], P, HR, T, Ga)


if __name__ == "__main__":
    main(sys.argv[1:])
