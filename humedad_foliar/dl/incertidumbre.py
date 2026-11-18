"""Incertidumbre y regionalización del modelo de parcela sin estación en las 51 estaciones de
MeteoGalicia retenidas, juntando los tres pliegues por años (particiones g24, g25 y g de
sin_estacion.py, que guarda sin_estacion_<partición>_horario.npy y _diario.npz).

  fiabilidad   diagrama de fiabilidad de la probabilidad horaria (LightGBM, GRU, conjunto), Brier y ECE
  dispersion   ¿predice la dispersión entre miembros (3 semillas de la GRU y LightGBM) el error?
               por día y por estación
  region       error por estación frente a la distancia a la estación de entrenamiento más cercana
               y al terreno (terreno.py), con correlación de Spearman
  mapa         mapa de la dispersión entre semillas de las horas mojadas de la campaña
               (mapa.py predecir guarda lwd_m) junto a la distancia a la estación más cercana

    .venv/bin/python humedad_foliar/dl/incertidumbre.py fiabilidad|dispersion|region|mapa
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import spearmanr

import comun_dl as c

PLIEGUES = {"g24": 2024, "g25": 2025, "g": 2026}
AZUL, NARANJA, VERDE, AMARILLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TINTA, TINTA2, REJILLA = "#1f1f1e", "#5f5e58", "#e4e3dd"
MAPA = "gru_nwp_arome_par1-3-9-27_cpre_c2023-2023-2024_cga2023-2023-2025_v2022_mg_d2017"


def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA,
                         "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def _rejilla(ax):
    ax.grid(color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)


def _red(particion):
    return {s: x["red"] for s, x in json.loads((c.RESULTADOS / f"sin_estacion_{particion}.json").read_text()).items()}


def horario() -> dict[str, np.ndarray]:
    """Horas de test de MeteoGalicia de cada pliegue."""
    out = {}
    for p in PLIEGUES:
        h = np.load(c.RESULTADOS / f"sin_estacion_{p}_horario.npy")
        red = _red(p)
        out[p] = h[np.array([red.get(s) == "meteogalicia" for s in h["sid"]])]
    return out


def miembros(h):
    """(horas, miembros) probabilidades: las semillas de la GRU y LightGBM; y la del conjunto."""
    gru = h["gru"][:, ~np.isnan(h["gru"]).all(0)]
    return np.column_stack([gru, h["lgbm"]]), (h["lgbm"] + gru.mean(1)) / 2


def fiabilidad() -> None:
    plt = _estilo()
    H = horario()
    bordes = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].plot([0, 1], [0, 1], color=TINTA2, lw=1, ls="--")
    print(f"{'probabilidad':14s} {'pliegue':8s} {'Brier':>7s} {'ECE':>7s}")
    for nom, col in (("conjunto", AZUL), ("gru", NARANJA), ("lgbm", VERDE)):
        todos_p, todos_y = [], []
        for pl, h in H.items():
            M, pc = miembros(h)
            p = {"conjunto": pc, "gru": M[:, :-1].mean(1), "lgbm": h["lgbm"]}[nom]
            y = h["obs"].astype(float)
            todos_p.append(p); todos_y.append(y)
            print(f"{nom:14s} {PLIEGUES[pl]:<8d} {np.mean((p - y) ** 2):7.4f} {_ece(p, y, bordes):7.4f}")
        p, y = np.concatenate(todos_p), np.concatenate(todos_y)
        print(f"{nom:14s} {'todos':8s} {np.mean((p - y) ** 2):7.4f} {_ece(p, y, bordes):7.4f}")
        k = np.clip(np.digitize(p, bordes) - 1, 0, 9)
        xm = np.array([p[k == i].mean() for i in range(10)])
        ym = np.array([y[k == i].mean() for i in range(10)])
        ax[0].plot(xm, ym, color=col, lw=2, marker="o", ms=6,
                   label={"conjunto": "Conjunto GRU + LightGBM", "gru": "GRU (media de 3 semillas)",
                          "lgbm": "LightGBM"}[nom] + f", ECE {_ece(p, y, bordes):.3f}")
        if nom == "conjunto":
            n = np.bincount(k, minlength=10)
            ax[1].bar(bordes[:-1] + 0.05, n / n.sum() * 100, width=0.09, color=AZUL)
    ax[0].set_xlabel("probabilidad predicha de hoja mojada")
    ax[0].set_ylabel("frecuencia observada de hoja mojada")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_aspect("equal")
    ax[0].legend(frameon=False, loc="upper left", fontsize=9)
    ax[0].set_title("Fiabilidad de la probabilidad horaria", loc="left", color=TINTA)
    ax[1].set_xlabel("probabilidad predicha (conjunto)")
    ax[1].set_ylabel("horas (%)")
    ax[1].set_title("Reparto de las predicciones", loc="left", color=TINTA)
    for a in ax:
        _rejilla(a)
    fig.suptitle(f"51 estaciones de MeteoGalicia no vistas, 2024-2026 (validación cruzada por años)",
                 x=0.01, ha="left", color=TINTA2, fontsize=10)
    fig.tight_layout()
    dest = c.RESULTADOS / "fiabilidad_mg.png"
    fig.savefig(dest, dpi=150)
    print(dest)


def _ece(p, y, bordes):
    k = np.clip(np.digitize(p, bordes) - 1, 0, len(bordes) - 2)
    n = np.bincount(k, minlength=len(bordes) - 1)
    sp = np.bincount(k, weights=p, minlength=len(bordes) - 1)
    sy = np.bincount(k, weights=y, minlength=len(bordes) - 1)
    ok = n > 0
    return float(np.sum(np.abs(sp[ok] - sy[ok])) / n.sum())


def diario(h):
    """Por estación y día con >= 20 horas: horas mojadas del sensor, del conjunto y de cada miembro
    (escaladas a 24 h)."""
    M, pc = miembros(h)
    clave = np.char.add(h["sid"].astype("U12"), (h["hora"] // 24).astype("U8"))
    u, inv = np.unique(clave, return_inverse=True)
    n = np.bincount(inv)
    f = lambda w: np.bincount(inv, weights=w.astype(float)) * 24 / n  # noqa: E731
    obs, con = f(h["obs"]), f(pc >= 0.5)
    mie = np.column_stack([f(M[:, j] >= 0.5) for j in range(M.shape[1])])
    sid = h["sid"][np.unique(inv, return_index=True)[1]]
    ok = n >= 20
    return sid[ok], obs[ok], con[ok], mie[ok]


def dispersion() -> None:
    plt = _estilo()
    H = horario()
    S, O, C, D = [], [], [], []
    for pl, h in H.items():
        sid, obs, con, mie = diario(h)
        S.append(np.char.add(sid, f"@{pl}")); O.append(obs); C.append(con); D.append(mie.std(1))
        r = spearmanr(mie.std(1), np.abs(con - obs))
        print(f"{PLIEGUES[pl]}: {len(obs)} estaciones-día; Spearman dispersión-error diario {r.statistic:.2f}")
    sid, obs, con, dis = map(np.concatenate, (S, O, C, D))
    err = np.abs(con - obs)
    r = spearmanr(dis, err)
    print(f"todos: Spearman dispersión-error diario {r.statistic:.2f} (p={r.pvalue:.1e})")
    # tramos fijos: muchos días tienen dispersión 0 (todos los miembros dan las mismas horas)
    tramos = ["0", "0-0,5", "0,5-1", "1-2", "> 2"]
    k = np.digitize(dis, [1e-6, 0.5, 1, 2])
    print(f"{'dispersión (h)':16s} {'días':>6s} {'%':>5s} {'EAM h':>6s} {'<=2 h':>6s}")
    for i, t in enumerate(tramos):
        print(f"{t:16s} {np.sum(k == i):6d} {np.mean(k == i):5.0%} {err[k == i].mean():6.2f} {np.mean(err[k == i] <= 2):6.0%}")
    # por estación (sin el sufijo del pliegue): dispersión media frente a error medio
    est = np.array([s.split("@")[0] for s in sid])
    ue = np.unique(est)
    de = np.array([dis[est == s].mean() for s in ue])
    ee = np.array([err[est == s].mean() for s in ue])
    oe = np.array([obs[est == s].mean() for s in ue])
    r_e = spearmanr(de, ee)
    print(f"por estación ({len(ue)}): Spearman dispersión-error {r_e.statistic:.2f} (p={r_e.pvalue:.1e}); "
          f"con las horas mojadas medias del sensor {spearmanr(de, oe).statistic:.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].bar(np.arange(5), [err[k == i].mean() for i in range(5)], width=0.6, color=AZUL)
    ax[0].set_xticks(np.arange(5))
    ax[0].set_xticklabels([f"{t} h\n({np.mean(k == i):.0%})" for i, t in enumerate(tramos)])
    ax[0].set_xlabel("dispersión entre miembros: desviación de las horas mojadas del día (% de días)")
    ax[0].set_ylabel("error medio diario del conjunto (h)")
    ax[0].set_title(f"Por estación-día: Spearman {r.statistic:.2f}", loc="left", color=TINTA)
    ax[1].scatter(de, ee, s=36, color=AZUL, edgecolor="white", lw=0.8)
    ax[1].set_xlabel("dispersión media entre miembros (h)")
    ax[1].set_ylabel("error medio diario del conjunto (h)")
    ax[1].set_title(f"Por estación ({len(ue)}): Spearman {r_e.statistic:.2f}", loc="left", color=TINTA)
    for a in ax:
        _rejilla(a)
    fig.tight_layout()
    dest = c.RESULTADOS / "dispersion_mg.png"
    fig.savefig(dest, dpi=150)
    print(dest)


def _entorno():
    """Estaciones (como en sin_estacion.py), grupos y su terreno."""
    import nwp
    import terreno
    from contexto import grupos_estaciones
    E = c.cargar(("francia", "galicia", "ultramar", "meteogalicia"))
    grupo = grupos_estaciones(E)
    sids = [s for s in E if s in grupo and nwp.cargar(s) is not None]
    ter = {s: terreno.cargar(s) for s in sids}
    return E, grupo, sids, ter


def _dist_entrenamiento(E, grupo, sids, s):
    """km a la estación más cercana usada para entrenar los modelos que predicen s (otro grupo)."""
    from techo import km
    return min(km(E[s].meta, E[o].meta) for o in sids if grupo[o] != grupo[s])


def region() -> None:
    import terreno
    plt = _estilo()
    E, grupo, sids, ter = _entorno()
    fila = {}
    for p in PLIEGUES:
        z = np.load(c.RESULTADOS / f"sin_estacion_{p}_diario.npz")
        red = _red(p)
        for k in ("conjunto", "hr90", "vecino"):
            a = z[k][np.array([red.get(s) == "meteogalicia" for s in z[k]["sid"]])]
            for s in np.unique(a["sid"]):
                b = a[a["sid"] == s]
                fila.setdefault(s, {}).setdefault(k, []).append(b)
    est = sorted(fila)
    eam = lambda s, k: float(np.mean(np.abs(np.concatenate([b["pred"] - b["obs"] for b in fila[s][k]]))))  # noqa: E731
    cov = {
        "distancia a la estación de entrenamiento más cercana (km)": [_dist_entrenamiento(E, grupo, sids, s) for s in est],
        "altitud (m)": [E[s].meta["alt"] for s in est],
        "desnivel en 10 km (relieve_10, m)": [ter[s][terreno.NOMBRES.index("relieve_10")] for s in est],
        "posición topográfica a 1 km (tpi_1, m)": [ter[s][terreno.NOMBRES.index("tpi_1")] for s in est],
        "pendiente (m/m)": [ter[s][terreno.NOMBRES.index("pendiente")] for s in est],
        "distancia al mar (km)": [ter[s][terreno.NOMBRES.index("dist_mar")] for s in est],
        "|altitud − orografía de AROME| (m)": [abs(ter[s][terreno.NOMBRES.index("dif_arome")]) for s in est],
        "|altitud − orografía de IFS| (m)": [abs(ter[s][terreno.NOMBRES.index("dif_ifs")]) for s in est],
        "horas mojadas medias del sensor (h/día)": [float(np.mean(np.concatenate([b["obs"] for b in fila[s]["conjunto"]])))
                                                    for s in est],
    }
    err = np.array([eam(s, "conjunto") for s in est])
    gan_hr = np.array([eam(s, "hr90") for s in est]) - err
    tv = [s for s in est if "vecino" in fila[s]]
    gan_v = {s: eam(s, "vecino") - eam(s, "conjunto") for s in tv}
    print(f"{len(est)} estaciones; error medio diario del conjunto {err.mean():.2f} h "
          f"(mín {err.min():.2f}, máx {err.max():.2f})")
    print(f"{'covariable':58s} {'ρ error':>8s} {'p':>7s} {'ρ mejora/HR90':>14s} {'p':>7s} {'ρ mejora/vecino':>16s} {'p':>7s}")
    for nom, v in cov.items():
        v = np.array(v, float)
        r1, r2 = spearmanr(v, err), spearmanr(v, gan_hr)
        iv = [est.index(s) for s in tv]
        r3 = spearmanr(v[iv], [gan_v[s] for s in tv])
        print(f"{nom:58s} {r1.statistic:+8.2f} {r1.pvalue:7.3f} {r2.statistic:+14.2f} {r2.pvalue:7.3f} "
              f"{r3.statistic:+16.2f} {r3.pvalue:7.3f}")
    rel = err / np.array(cov["horas mojadas medias del sensor (h/día)"])
    for nom in list(cov)[:-1]:
        r = spearmanr(np.array(cov[nom], float), rel)
        print(f"  error relativo vs {nom}: ρ {r.statistic:+.2f} (p={r.pvalue:.3f})")
    d = np.array(cov["distancia a la estación de entrenamiento más cercana (km)"])
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 1e9)):
        m = (d >= lo) & (d < hi)
        if m.any():
            print(f"  distancia {lo:g}-{hi:g} km: {m.sum()} estaciones, error {err[m].mean():.2f} h, "
                  f"mejora sobre HR90 {gan_hr[m].mean():+.2f} h")
    dist = "distancia a la estación de entrenamiento más cercana (km)"
    iv = [est.index(s) for s in tv]
    DIST2 = "distancia a la estación de\nentrenamiento más cercana (km)"
    paneles = [  # (covariable, valores, respuesta, etiqueta de la respuesta)
        (DIST2, np.array(cov[dist]), err, "error medio diario del conjunto (h)"),
        ("posición topográfica a 1 km (tpi_1, m)\n(< 0: fondo de valle)",
         np.array(cov["posición topográfica a 1 km (tpi_1, m)"]), err, "error medio diario del conjunto (h)"),
        ("|altitud − orografía de IFS| (m)", np.array(cov["|altitud − orografía de IFS| (m)"]), gan_hr,
         "mejora sobre HR ≥ 90 % (h/día)"),
        (DIST2, np.array(cov[dist])[iv], np.array([gan_v[s] for s in tv]), "mejora sobre el sensor vecino (h/día)"),
    ]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
    for a, (nom, v, y, et) in zip(ax, paneles):
        r = spearmanr(v, y)
        a.scatter(v, y, s=34, color=AZUL, edgecolor="white", lw=0.8)
        if y is not err:
            a.axhline(0, color=TINTA2, lw=0.8)
        a.set_xlabel(nom)
        a.set_ylabel(et)
        a.set_title(f"Spearman {r.statistic:+.2f} (p = {r.pvalue:.2g}, n = {len(v)})", loc="left", color=TINTA,
                    fontsize=10)
        _rejilla(a)
    fig.suptitle(f"Error por estación, {len(est)} estaciones de MeteoGalicia no vistas, 2024-2026",
                 x=0.01, ha="left", color=TINTA2, fontsize=10)
    fig.tight_layout()
    dest = c.RESULTADOS / "region_mg.png"
    fig.savefig(dest, dpi=150)
    print(dest)


def mapa(ini: str = "2026-04-24", fin: str = "2026-09-30", desde: str = "2026-05-01") -> None:
    """Dispersión entre semillas de las horas mojadas medias de la campaña, y distancia de cada píxel
    a la estación con sensor más cercana (de las que entrenan el modelo del mapa)."""
    import mapa as mp
    plt = _estilo()
    R = mp._rejilla()
    z = np.load(mp.DIR / f"lwd_{MAPA}_{ini}_{fin}.npz")
    d0 = int((np.datetime64(desde) - z["dia0"]).astype(int))
    por_semilla = z["lwd_m"][:, :, d0:].astype(np.float32).mean(2)  # (semillas, píxeles)
    media = z["lwd"][:, d0:].mean(1)
    dis = por_semilla.std(0)
    meta = json.loads((c.CACHE / "estaciones.json").read_text())
    xy = np.array([(m["lat"], m["lon"]) for m in meta.values() if m["red"] in ("meteogalicia", "galicia")])
    la, lo = R["lat"][:, None], R["lon"][:, None]
    dist = 111 * np.hypot(la - xy[:, 0], (lo - xy[:, 1]) * np.cos(np.radians(42.8))).min(1)
    r = spearmanr(dist, dis)
    print(f"{len(dis)} píxeles: dispersión entre semillas media {dis.mean():.2f} h/día (p95 {np.quantile(dis, 0.95):.2f}); "
          f"relativa {np.mean(dis / media):.1%}; Spearman con la distancia a la estación más cercana {r.statistic:.2f}")
    for lo_, hi in ((0, 10), (10, 20), (20, 1e9)):
        m = (dist >= lo_) & (dist < hi)
        print(f"  {lo_:g}-{hi:g} km: {m.mean():.0%} de Galicia, dispersión {dis[m].mean():.2f} h/día")
    ext = (R["lo0"] - mp.PASO / 2, R["lo0"] + mp.PASO * (R["forma"][1] - 0.5),
           R["la0"] - mp.PASO / 2, R["la0"] + mp.PASO * (R["forma"][0] - 0.5))
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for a, v, et, cm in ((ax[0], dis, "dispersión entre semillas (h/día)", "Blues"),
                         (ax[1], dist, "distancia a la estación con sensor más cercana (km)", "Greys")):
        img = np.full(tuple(R["forma"]), np.nan)
        img[R["i"], R["j"]] = v
        im = a.imshow(img, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=np.nanpercentile(v, 99),
                      aspect=1 / np.cos(np.radians(42.8)))
        for p in mp._poligonos():
            a.plot(*p.vertices.T, color=TINTA, lw=0.5)
        a.scatter(xy[:, 1], xy[:, 0], s=10, color=NARANJA, edgecolor="white", lw=0.5, zorder=3)
        a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, shrink=0.75, label=et)
        a.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax[0].set_title(f"Incertidumbre del mapa, {desde[:7]} a {fin[:7]}", loc="left", color=TINTA)
    ax[1].set_title("Extrapolación: lejanía a los sensores", loc="left", color=TINTA)
    k = np.digitize(dist, [10, 20])  # más allá de 40 km solo quedan unos pocos píxeles
    ax[2].bar(np.arange(3), [dis[k == i].mean() for i in range(3)], width=0.6, color=AZUL)
    ax[2].set_xticks(np.arange(3))
    ax[2].set_xticklabels([f"{t}\n{np.mean(k == i):.0%}" for i, t in enumerate(["< 10 km", "10-20 km", "> 20 km"])])
    ax[2].set_ylabel("dispersión media entre semillas (h/día)")
    ax[2].set_xlabel("distancia al sensor más cercano (y % de Galicia)")
    ax[2].set_title(f"Spearman {r.statistic:.2f}", loc="left", color=TINTA)
    _rejilla(ax[2])
    fig.tight_layout()
    dest = c.RESULTADOS / f"mapa_incertidumbre_{desde}_{fin}.png"
    fig.savefig(dest, dpi=150)
    print(dest)


if __name__ == "__main__":
    orden, *resto = sys.argv[1:]
    {"fiabilidad": fiabilidad, "dispersion": dispersion, "region": region, "mapa": mapa}[orden](*resto)
