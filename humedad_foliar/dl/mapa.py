"""Mapa de humedad foliar de Galicia a unos 1 km, sin estaciones: el modelo de parcela sin estación
(secuencia.py --nwp ...) aplicado en cada píxel.

Entradas de cada píxel, las mismas que en una estación:
  - modelo operativo (IFS y, si el modelo lo usa, AROME) de Open-Meteo, como nwp.py, pero en una
    rejilla de 0,1°; en el píxel, interpolación bilineal y corrección a la altitud del píxel
    (temperatura -6,5 °C/km, punto de rocío -2 °C/km, HR recalculada), igual que Open-Meteo
    corrige la temperatura a la altitud del punto pedido
  - latitud, longitud y altitud del píxel (Copernicus GLO-90) y sus parches de terreno (parche.py)
    si el modelo los usa

    mapa.py rejilla                          # cache/mapa/rejilla.npz: píxeles dentro de Galicia
    mapa.py nwp ifs 2026-05-01 2026-09-30    # cache/mapa/nwp_ifs_<ini>_<fin>.npz (y arome)
    mapa.py espacial <nombre> 2026-09-30     # validación con los modelos que dejaron fuera cada estación
    mapa.py comparar <nombre> <ini>_<fin>_<desde>_<hasta> ...   # uniformidad espacial por época
    mapa.py parches                          # cache/mapa/parches.npz
    mapa.py predecir MODELO ini fin          # cache/mapa/lwd_<modelo>_<ini>_<fin>.npz: horas mojadas por día
    mapa.py figura MODELO ini fin            # resultados/dl/mapa_<modelo>_<ini>_<fin>.png

MODELO es el nombre de secuencia.py (sin _s<semilla>), entrenado con todas las estaciones
(sin --grupo); con varias semillas se promedia la probabilidad.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np

import comun_dl as c
import nwp

DIR = c.CACHE / "mapa"
CONTORNO = c.CACHE / "galicia_provincias.geojson"  # Natural Earth 10m, provincias de Galicia
PASO, PASO_NWP = 0.01, 0.1
CAJA = (41.75, 43.85, -9.35, -6.70)  # lat, lat, lon, lon
LOTE_NWP = 25  # puntos por petición a Open-Meteo


def _poligonos():
    from matplotlib.path import Path
    g = json.loads(CONTORNO.read_text())
    out = []
    for f in g["features"]:
        geo = f["geometry"]
        anillos = [geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]
        out += [Path(np.array(a[0])) for a in anillos]
    return out


def rejilla() -> None:
    import terreno
    DIR.mkdir(parents=True, exist_ok=True)
    la = np.arange(CAJA[0], CAJA[1] + 1e-9, PASO)
    lo = np.arange(CAJA[2], CAJA[3] + 1e-9, PASO)
    LO, LA = np.meshgrid(lo, la)
    dentro = np.zeros(LA.shape, bool)
    for p in _poligonos():
        dentro |= p.contains_points(np.column_stack([LO.ravel(), LA.ravel()])).reshape(LA.shape)
    i, j = np.nonzero(dentro)
    z = terreno.elevaciones(LA[i, j], LO[i, j])
    np.savez(DIR / "rejilla.npz", lat=LA[i, j], lon=LO[i, j], z=z.astype(np.float32), i=i, j=j,
             forma=np.array(LA.shape), la0=la[0], lo0=lo[0])
    print(f"{len(i)} píxeles en Galicia; altitud {np.nanmin(z):.0f}-{np.nanmax(z):.0f} m", flush=True)


def _rejilla():
    return dict(np.load(DIR / "rejilla.npz"))


def _gruesa(R):
    """Puntos de 0,1° que rodean a algún píxel (las cuatro esquinas de su celda)."""
    i0 = np.floor(R["lat"] / PASO_NWP + 1e-6).astype(int)
    j0 = np.floor(R["lon"] / PASO_NWP + 1e-6).astype(int)
    pares = {(a + da, b + db) for a, b in zip(i0, j0) for da in (0, 1) for db in (0, 1)}
    return sorted(pares)


def descargar_nwp(fuente: str, ini: str, fin: str) -> None:
    modelo, desde, _, vars_ = nwp.FUENTES[fuente]
    assert ini >= desde
    R = _rejilla()
    pts = _gruesa(R)
    print(f"{len(pts)} puntos de 0,1° para {fuente}", flush=True)
    dir_ = DIR / f"nwp_{fuente}_{ini}_{fin}"
    dir_.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(pts), LOTE_NWP):
        dest = dir_ / f"{k:05d}.json"
        if dest.exists():
            continue
        lote = pts[k:k + LOTE_NWP]
        url = (f"{nwp.URL}?latitude={','.join(f'{a * PASO_NWP:.1f}' for a, _ in lote)}"
               f"&longitude={','.join(f'{b * PASO_NWP:.1f}' for _, b in lote)}&hourly={','.join(vars_)}"
               f"&models={modelo}&start_date={ini}&end_date={fin}&timezone=GMT&wind_speed_unit=ms")
        for intento in range(10):
            try:
                with urllib.request.urlopen(url, timeout=600) as r:
                    datos = r.read()
                j = json.loads(datos)
                assert isinstance(j, list) and len(j) == len(lote) and "hourly" in j[0]
                break
            except urllib.error.HTTPError as ex:  # 429: límite por minuto, hora o día
                espera = 3600 if ex.code == 429 and intento >= 2 else 60 * (intento + 1)
                print(f"lote {k}: HTTP {ex.code}; espero {espera} s", flush=True)
                time.sleep(espera)
            except Exception as ex:
                print(f"lote {k}: {ex}; reintento", flush=True)
                time.sleep(30 * (intento + 1))
        else:
            raise RuntimeError(f"lote {k}")
        dest.write_bytes(datos)
        print(f"lote {k}/{len(pts)} descargado", flush=True)
    X, elev = [], []
    for k in range(0, len(pts), LOTE_NWP):
        for o in json.loads((dir_ / f"{k:05d}.json").read_text()):
            d = o["hourly"]
            X.append(np.array([[np.nan if z is None else z for z in d[v]] for v in vars_], np.float32).T)
            elev.append(o["elevation"])
            hora = np.array(d["time"], dtype="datetime64[h]").astype(np.int64)
    np.savez(DIR / f"nwp_{fuente}_{ini}_{fin}.npz", X=np.stack(X), elev=np.array(elev, np.float32),
             ij=np.array(pts), hora=hora)
    print(f"guardado: {len(X)} puntos x {len(hora)} horas", flush=True)


def parches() -> None:
    """Parches de terreno de cada píxel (parche.py), en paralelo."""
    from concurrent.futures import ProcessPoolExecutor
    import parche
    R = _rejilla()
    pts = np.column_stack([R["lat"], R["lon"]])
    trozos = np.array_split(np.arange(len(pts)), 300)
    P = []
    with ProcessPoolExecutor(6) as ex:
        for k, p in enumerate(ex.map(parche._varios, [pts[t] for t in trozos])):
            P.append(p)
            if k % 30 == 0:
                print(f"  {sum(len(x) for x in P)} parches", flush=True)
    np.save(DIR / "parches.npy", np.concatenate(P))


def _es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def _en_pixeles(G: dict, R: dict, sel: np.ndarray) -> np.ndarray:
    """(píxeles, horas, variables) del modelo operativo interpolado y corregido por altitud."""
    pos = {tuple(p): k for k, p in enumerate(G["ij"])}
    fi, fj = R["lat"][sel] / PASO_NWP, R["lon"][sel] / PASO_NWP
    i0, j0 = np.floor(fi + 1e-6).astype(int), np.floor(fj + 1e-6).astype(int)
    a, b = fi - i0, fj - j0
    X = 0.0
    zc = 0.0
    for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
        k = np.array([pos[(x + di, y + dj)] for x, y in zip(i0, j0)])
        X = X + w[:, None, None] * G["X"][k]
        zc = zc + w * G["elev"][k]
    X = X.astype(np.float32)
    dz = (R["z"][sel] - zc)[:, None]
    t = X[..., 0] - 0.0065 * dz
    td = np.minimum(X[..., 1] - 0.002 * dz, t)
    X[..., 0], X[..., 1] = t, td
    X[..., 2] = np.clip(100 * _es(td) / _es(t), 0, 100)
    return X


def _modelos(nombre: str):
    """Modelos de las semillas disponibles, con su normalización y argumentos."""
    import torch
    import secuencia as sq
    out = []
    for f in sorted((c.RESULTADOS / "secuencia").glob(f"{nombre}_s*.pt")):
        res = json.loads(f.with_suffix(".json").read_text())
        a = res["args"]
        nz = np.load(f.with_name(f.stem + "_norm.npz"))
        n_in = 2 * len(nz["media"]) + (1 if a["parche"] else 0)
        if a["parche"]:
            import parche
            m = sq.GRUParche(n_in, [None], parche.indices_escalas(a["parche"]), h=a["oculto"], dropout=a["dropout"])
        else:
            m = sq.GRU(n_in, h=a["oculto"], dropout=a["dropout"])
        m.load_state_dict(torch.load(f, map_location="cpu"))
        out.append((m.to(sq.DISP).eval(), nz["media"], nz["desv"], a))
    assert out, f"no hay modelos {nombre}_s*.pt"
    return out


def predecir(nombre: str, ini: str, fin: str, lote: int = 256) -> None:
    import torch
    import secuencia as sq
    R = _rejilla()
    mods = _modelos(nombre)
    a0 = mods[0][3]
    G = {"ifs": dict(np.load(DIR / f"nwp_ifs_{ini}_{fin}.npz"))}
    if a0["arome"]:
        G["arome"] = dict(np.load(DIR / f"nwp_arome_{ini}_{fin}.npz"))
    hora = G["ifs"]["hora"]
    P = np.load(DIR / "parches.npy", mmap_mode="r") if a0["parche"] else None
    n_px, n_h = len(R["lat"]), len(hora)
    dia = (hora - hora[0]) // 24
    n_d = int(dia[-1]) + 1
    lwd = np.zeros((n_px, n_d), np.float32)   # horas mojadas por día (probabilidad >= 0,5)
    pm = np.zeros((n_px, n_d), np.float32)    # probabilidad media del día
    lwd_m = np.zeros((len(mods), n_px, n_d), np.uint8)  # horas mojadas por día de cada semilla
    doy = 2 * np.pi * ((hora // 24) % 365.2425) / 365.2425
    trozo, ctx = sq.VENTANA * 4, sq.VENTANA
    t0 = time.time()
    for s in range(0, n_px, lote):
        sel = np.arange(s, min(n_px, s + lote))
        Xi = _en_pixeles(G["ifs"], R, sel)
        cols = []
        m = sq._met_nwp(Xi.reshape(-1, Xi.shape[-1]))
        m = [v.reshape(len(sel), n_h) for v in m]
        sol = np.stack([c.elevacion_solar(hora, la, lo) for la, lo in zip(R["lat"][sel], R["lon"][sel])])
        rep = lambda v: np.broadcast_to(np.asarray(v, float)[:, None], (len(sel), n_h))  # noqa: E731
        cols = [*m[:6], sol, rep(np.zeros(len(sel))) + np.sin(doy), rep(np.zeros(len(sel))) + np.cos(doy), *m[6:],
                rep(R["lat"][sel]), rep(R["lon"][sel]), rep(R["z"][sel])]
        if "arome" in G:
            Xa = _en_pixeles(G["arome"], R, sel)
            cols += [v.reshape(len(sel), n_h) for v in sq._met_nwp(Xa.reshape(-1, Xa.shape[-1]))]
        X = np.stack(cols, -1).astype(np.float32)
        p = np.zeros((len(sel), n_h), np.float32)
        for im, (modelo, media, desv, a) in enumerate(mods):
            pi = np.zeros((len(sel), n_h), np.float32)
            hueco = np.isnan(X)
            Z = np.concatenate([np.nan_to_num((X - media) / desv, nan=0.0), hueco], -1).astype(np.float32)
            if a["parche"]:
                modelo.P = torch.from_numpy(np.asarray(P[sel])).to(sq.DISP)
                Z = np.concatenate([Z, np.broadcast_to(np.arange(len(sel), dtype=np.float32)[:, None, None],
                                                       (len(sel), n_h, 1))], -1)
            Zt = torch.from_numpy(Z)  # en la GPU solo cada ventana
            with torch.no_grad(), torch.autocast(sq.DISP.type, dtype=torch.bfloat16):
                for h0 in range(0, n_h, trozo):
                    a_ = max(0, h0 - ctx)
                    z = torch.sigmoid(modelo(Zt[:, a_:min(n_h, h0 + trozo)].to(sq.DISP)).float())
                    pi[:, h0:min(n_h, h0 + trozo)] = z[:, h0 - a_:].cpu().numpy()
            p += pi
            for k in range(len(sel)):
                lwd_m[im, sel[k]] = np.bincount(dia, weights=(pi[k] >= 0.5).astype(float), minlength=n_d)
        p /= len(mods)
        for k in range(len(sel)):
            lwd[sel[k]] = np.bincount(dia, weights=(p[k] >= 0.5).astype(float), minlength=n_d)
            pm[sel[k]] = np.bincount(dia, weights=p[k], minlength=n_d) / np.bincount(dia, minlength=n_d)
        print(f"  {sel[-1] + 1}/{n_px} píxeles ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(DIR / f"lwd_{nombre}_{ini}_{fin}.npz", lwd=lwd, p=pm, lwd_m=lwd_m,
                        dia0=np.datetime64(int(hora[0]), "h").astype("datetime64[D]"))


def figura(nombre: str, ini: str, fin: str, desde: str = "2026-05-01") -> None:
    """Media de horas mojadas por día desde `desde` (la semana anterior es arranque de la GRU),
    con las estaciones de MeteoGalicia coloreadas con lo que midió su sensor en los mismos días,
    y la dispersión modelo (píxel de la estación) frente a sensor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = _rejilla()
    z = np.load(DIR / f"lwd_{nombre}_{ini}_{fin}.npz")
    d0 = int((np.datetime64(desde) - z["dia0"]).astype(int))
    media = z["lwd"][:, d0:].mean(1)
    img = np.full(tuple(R["forma"]), np.nan)
    img[R["i"], R["j"]] = media
    meta = json.loads((c.CACHE / "estaciones.json").read_text())
    h0 = (np.datetime64(desde, "h") - np.datetime64(0, "h")).astype(int)
    h1 = (np.datetime64(fin, "h") - np.datetime64(0, "h")).astype(int) + 24
    obs, mod, xy = [], [], []
    for sid, m in meta.items():
        if m["red"] != "meteogalicia":
            continue
        e = np.load(c.CACHE / f"{sid}.npz")
        h, lw = e["hora"], e["lw"]
        sel = (h >= h0) & (h < h1)
        dias = (h[sel] - h0) // 24
        ok = np.bincount(dias, weights=~np.isnan(lw[sel]), minlength=(h1 - h0) // 24)
        moj = np.bincount(dias, weights=np.nan_to_num(lw[sel]) >= c.WET, minlength=(h1 - h0) // 24)
        buenos = ok >= 20
        if buenos.sum() < 60:
            continue
        k = int(np.argmin((R["lat"] - m["lat"]) ** 2 + ((R["lon"] - m["lon"]) * 0.73) ** 2))
        obs.append(float((moj[buenos] * 24 / ok[buenos]).mean()))
        mod.append(float(z["lwd"][k, d0:][buenos[:z["lwd"].shape[1] - d0]].mean()))
        xy.append((m["lon"], m["lat"]))
    obs, mod, xy = np.array(obs), np.array(mod), np.array(xy)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    lims = (np.nanpercentile(media, 1), np.nanpercentile(media, 99))
    ext = (R["lo0"] - PASO / 2, R["lo0"] + PASO * (R["forma"][1] - 0.5),
           R["la0"] - PASO / 2, R["la0"] + PASO * (R["forma"][0] - 0.5))
    im = ax[0].imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=lims[0], vmax=lims[1],
                      aspect=1 / np.cos(np.radians(42.8)))
    for p in _poligonos():
        ax[0].plot(*p.vertices.T, color="k", lw=0.6)
    ax[0].scatter(xy[:, 0], xy[:, 1], c=obs, cmap="viridis", vmin=lims[0], vmax=lims[1],
                  edgecolor="k", s=75, lw=0.7, zorder=3)
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="horas mojadas por día (media)")
    ax[0].set_title(f"Modelo, {desde} a {fin}; círculos: sensor de MeteoGalicia")
    ax[1].scatter(obs, mod, s=18)
    a, b = min(obs.min(), mod.min()) - 0.5, max(obs.max(), mod.max()) + 0.5
    ax[1].plot([a, b], [a, b], "k--", lw=0.8)
    r = np.corrcoef(obs, mod)[0, 1]
    ax[1].set_title(f"{len(obs)} estaciones: r = {r:.2f}, sesgo {np.mean(mod - obs):+.2f} h, "
                    f"EAM {np.mean(np.abs(mod - obs)):.2f} h")
    ax[1].set_xlabel("sensor (h/día)"); ax[1].set_ylabel("modelo en el píxel (h/día)")
    dest = c.RESULTADOS / f"mapa_{nombre}_{desde}_{fin}.png"
    fig.tight_layout(); fig.savefig(dest, dpi=150)
    print(f"{dest}: r={r:.3f}, sesgo {np.mean(mod - obs):+.2f} h, EAM {np.mean(np.abs(mod - obs)):.2f} h", flush=True)


def _sensor_diario(e, h0: int, h1: int) -> np.ndarray:
    """Horas mojadas por día del sensor (NaN en días con < 20 horas evaluables)."""
    sel = (e.hora >= h0) & (e.hora < h1)
    lw = np.where(e.evaluable, e.lw, np.nan)[sel]
    d = (e.hora[sel] - h0) // 24
    n_d = (h1 - h0) // 24
    ok = np.bincount(d, weights=~np.isnan(lw), minlength=n_d)
    moj = np.bincount(d, weights=np.nan_to_num(lw) >= c.WET, minlength=n_d)
    return np.where(ok >= 20, moj * 24 / np.maximum(ok, 1), np.nan)


def comparar(nombre: str, *periodos: str) -> None:
    """Uniformidad espacial por época: mapa de cada periodo como anomalía relativa a la media de
    Galicia (misma escala), con los sensores encima, y correlación diaria entre pares de sensores
    según la distancia. Cada periodo es <ini>_<fin>_<desde>_<hasta>: el fichero lwd_<nombre>_<ini>_<fin>
    y los días que se promedian."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from techo import km
    R = _rejilla()
    E = c.cargar(("meteogalicia",))
    t0 = np.datetime64(0, "h")
    fig = plt.figure(figsize=(18, 6.4))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.045, 0.32, 0.95], wspace=0.08)
    cmap = plt.get_cmap("BrBG")
    ext = (R["lo0"] - PASO / 2, R["lo0"] + PASO * (R["forma"][1] - 0.5),
           R["la0"] - PASO / 2, R["la0"] + PASO * (R["forma"][0] - 0.5))
    colores = ["#2a78d6", "#eb6834"]
    axc = fig.add_subplot(gs[4])
    for k, per in enumerate(periodos):
        ini, fin, desde, hasta = per.split("_")
        z = np.load(DIR / f"lwd_{nombre}_{ini}_{fin}.npz")
        d0 = int((np.datetime64(desde) - z["dia0"]).astype(int))
        d1 = int((np.datetime64(hasta) - z["dia0"]).astype(int)) + 1
        media = z["lwd"][:, d0:d1].mean(1)
        rel = 100 * (media / media.mean() - 1)
        img = np.full(tuple(R["forma"]), np.nan)
        img[R["i"], R["j"]] = rel
        h0 = int((np.datetime64(desde, "h") - t0).astype(int))
        h1 = int((np.datetime64(hasta, "h") - t0).astype(int)) + 24
        S = {s: v for s, e in E.items() if np.sum(~np.isnan(v := _sensor_diario(e, h0, h1))) >= 0.6 * (h1 - h0) // 24}
        obs = np.array([np.nanmean(v) for v in S.values()])
        xy = np.array([(E[s].meta["lon"], E[s].meta["lat"]) for s in S])
        ax = fig.add_subplot(gs[k])
        im = ax.imshow(img, origin="lower", extent=ext, cmap=cmap, vmin=-60, vmax=60,
                       aspect=1 / np.cos(np.radians(42.8)))
        for p in _poligonos():
            ax.plot(*p.vertices.T, color="k", lw=0.5)
        ax.scatter(xy[:, 0], xy[:, 1], c=100 * (obs / obs.mean() - 1), cmap=cmap, vmin=-60, vmax=60,
                   edgecolor="k", s=55, lw=0.7, zorder=3)
        ax.set_title(f"{desde[:7]} a {hasta[:7]}: media {media.mean():.1f} h/día\n"
                     f"variación entre puntos: mapa {media.std() / media.mean():.0%}, "
                     f"sensores {obs.std() / obs.mean():.0%} ({obs.std():.1f} h)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        # correlación de las horas mojadas diarias entre pares de sensores, por distancia
        ss = list(S)
        par = []
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                x, y = S[ss[i]], S[ss[j]]
                m = ~np.isnan(x) & ~np.isnan(y)
                if m.sum() >= 30:
                    par.append((km(E[ss[i]].meta, E[ss[j]].meta), np.corrcoef(x[m], y[m])[0, 1]))
        par = np.array(par)
        bordes = np.array([0, 25, 50, 75, 100, 150, 200, 300])
        cen, med = [], []
        for lo, hi in zip(bordes[:-1], bordes[1:]):
            m = (par[:, 0] >= lo) & (par[:, 0] < hi)
            if m.sum() >= 10:
                cen.append((lo + hi) / 2); med.append(np.median(par[m, 1]))
        axc.plot(cen, med, color=colores[k], lw=2, marker="o", ms=6, label=f"{desde[:7]} a {hasta[:7]}")
    fig.colorbar(im, cax=fig.add_subplot(gs[2]), label="horas mojadas respecto a la media de Galicia (%)")
    axc.set_xlabel("distancia entre sensores (km)")
    axc.set_ylabel("correlación de las horas mojadas diarias (mediana)")
    axc.set_title("¿Se mojan los mismos días?", fontsize=10)
    axc.grid(color="#e4e3dd", lw=0.8); axc.set_axisbelow(True)
    axc.spines[["top", "right"]].set_visible(False)
    axc.set_ylim(0, 0.8)
    axc.legend(frameon=False, loc="lower left")
    dest = c.RESULTADOS / f"mapa_epocas_{nombre}.png"
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    print(dest, flush=True)


def espacial(nombre: str, fin: str, desde: str = "2026-05-01") -> None:
    """Validación espacial estricta del mapa: media de horas mojadas por día de cada estación de
    MeteoGalicia predicha por los modelos del grupo que la dejó fuera (`<nombre>_g*_s*_prob.npy`,
    media de semillas), frente a su sensor en los mismos días."""
    from contexto import grupos_estaciones
    E = c.cargar(("francia", "galicia", "ultramar", "meteogalicia"))
    off, o = {}, 0
    for sid, e in E.items():
        off[sid] = o; o += len(e.hora)
    grupo = grupos_estaciones(E)
    dir_ = c.RESULTADOS / "secuencia"
    P = {g: [np.load(f, mmap_mode="r") for f in sorted(dir_.glob(f"{nombre}_g{g}_s*_prob.npy"))] for g in range(5)}
    h0 = (np.datetime64(desde, "h") - np.datetime64(0, "h")).astype(int)
    h1 = (np.datetime64(fin, "h") - np.datetime64(0, "h")).astype(int) + 24
    obs, mod = [], []
    for sid, e in E.items():
        if e.red != "meteogalicia" or sid not in grupo or not P[grupo[sid]]:
            continue
        sel = (e.hora >= h0) & (e.hora < h1)
        p = np.mean([x[off[sid]:off[sid] + len(e.hora)][sel] for x in P[grupo[sid]]], 0)
        lw = e.lw[sel]
        dias = (e.hora[sel] - h0) // 24
        n_d = (h1 - h0) // 24
        ok = np.bincount(dias, weights=~np.isnan(lw), minlength=n_d)
        moj = np.bincount(dias, weights=np.nan_to_num(lw) >= c.WET, minlength=n_d)
        pm = np.bincount(dias, weights=np.nan_to_num(p) >= 0.5, minlength=n_d)
        hay = np.bincount(dias, weights=~np.isnan(p), minlength=n_d)
        buenos = (ok >= 20) & (hay >= 20)
        if buenos.sum() < 60:
            continue
        obs.append(float((moj[buenos] * 24 / ok[buenos]).mean()))
        mod.append(float((pm[buenos] * 24 / hay[buenos]).mean()))
    obs, mod = np.array(obs), np.array(mod)
    print(f"{nombre}: {len(obs)} estaciones, r = {np.corrcoef(obs, mod)[0, 1]:.3f}, sesgo {np.mean(mod - obs):+.2f} h, "
          f"EAM {np.mean(np.abs(mod - obs)):.2f} h", flush=True)


if __name__ == "__main__":
    orden, *resto = sys.argv[1:]
    {"rejilla": rejilla, "nwp": descargar_nwp, "parches": parches, "predecir": predecir,
     "figura": figura, "espacial": espacial, "comparar": comparar}[orden](*resto)
