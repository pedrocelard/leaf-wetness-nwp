"""Tablas y figuras en inglés del artículo para Environmental Modelling & Software (parcela sin
estación en Galicia): las 51 estaciones de MeteoGalicia retenidas y los tres pliegues por años
(particiones g24, g25 y g de sin_estacion.py). Figuras en paper/figures_ems/ (pdf y png).

    .venv/bin/python humedad_foliar/dl/figuras_ems.py tablas
    .venv/bin/python humedad_foliar/dl/figuras_ems.py zona|mensual|incertidumbre|region|mapa|todas
    .venv/bin/python humedad_foliar/dl/figuras_ems.py ablacion <json de sin_estacion.py --semillas 0>
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

import comun_dl as c
import incertidumbre as inc

DEST = c.RESULTADOS.parents[2] / "paper" / "figures_ems"
PLIEGUES = inc.PLIEGUES
AZUL, NARANJA, VERDE, AMARILLO, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
TINTA, TINTA2, REJILLA = inc.TINTA, inc.TINTA2, inc.REJILLA
METODOS = {  # clave de sin_estacion.py: nombre en el artículo
    "hr90": "RH $\\geq$ 90 %", "cart": "CART", "balance": "Energy balance", "hr_cal": "Calibrated RH",
    "hr_cal_arome": "Calibrated RH (AROME)", "lgbm": "LightGBM (IFS)", "gru_nwp": "GRU (IFS)",
    "lgbm_todo": "LightGBM (full)", "gru_arome_par1-3-9-27_cpre": "GRU (full)", "conjunto": "Ensemble",
}
FIG = {"conjunto": ("Ensemble (proposed)", AZUL), "hr90": ("RH ≥ 90 %", NARANJA),
       "balance": ("Energy balance", VERDE), "vecino": ("Neighbour sensor", AMARILLO)}
MESES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _guardar(fig, nombre):
    DEST.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(DEST / f"{nombre}.{ext}", dpi=200, bbox_inches="tight")
    print(DEST / f"{nombre}.pdf")


def _filas(p):
    return {s: x for s, x in json.loads((c.RESULTADOS / f"sin_estacion_{p}.json").read_text()).items()
            if x["red"] == "meteogalicia"}


def _diario(p, k):
    z = np.load(c.RESULTADOS / f"sin_estacion_{p}_diario.npz")
    red = inc._red(p)
    a = z[k]
    return a[np.array([red.get(s) == "meteogalicia" for s in a["sid"]])]


def _mes(a):
    return a["dia"].astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12 + 1


def tablas() -> None:
    F = {p: _filas(p) for p in PLIEGUES}
    est = sorted(F["g"])
    print("Tabla principal: media por estación (acierto %, MCC, EAM diario h); última columna, todos los pliegues")
    for k, nom in METODOS.items():
        celdas, todo = [], {"acierto": [], "mcc": [], "lwd_mae": []}
        for p in PLIEGUES:
            v = [F[p][s][k] for s in est if k in F[p][s]]
            celdas.append(" & ".join([f"{100 * np.mean([x['acierto'] for x in v]):.1f}",
                                      f"{np.mean([x['mcc'] for x in v]):.3f}",
                                      f"{np.mean([x['lwd_mae'] for x in v]):.2f}"]))
            for m in todo:
                todo[m] += [x[m] for x in v]
        print(f"{nom:28s} & " + " & ".join(celdas) + f" & {100 * np.mean(todo['acierto']):.1f} & "
              f"{np.mean(todo['mcc']):.3f} & {np.mean(todo['lwd_mae']):.2f} \\\\")
    print("\nWilcoxon por estación (media de los 3 años), conjunto frente al método")
    media = lambda k, m: np.array([np.mean([F[p][s][k][m] for p in PLIEGUES]) for s in est])  # noqa: E731
    for k, nom in METODOS.items():
        if k == "conjunto":
            continue
        for m, sig in (("acierto", 1), ("lwd_mae", -1)):
            d = sig * (media("conjunto", m) - media(k, m))
            print(f"  {nom:28s} {m:8s} dif {np.mean(d) * (100 if m == 'acierto' else 1):+.2f}  "
                  f"gana {np.sum(d > 0)}/{len(d)}  p={wilcoxon(d).pvalue:.1e}")
    print("\nSensor vecino (horas comunes): acierto y EAM del vecino y del conjunto, por pliegue")
    for p in PLIEGUES:
        v = [x for x in F[p].values() if "vecino" in x]
        print(f"  {PLIEGUES[p]}: {len(v)} est.; vecino {100 * np.mean([x['vecino']['acierto'] for x in v]):.1f} "
              f"{np.mean([x['vecino']['lwd_mae'] for x in v]):.2f} h; conjunto "
              f"{100 * np.mean([x['conjunto@vecino']['acierto'] for x in v]):.1f} "
              f"{np.mean([x['conjunto@vecino']['lwd_mae'] for x in v]):.2f} h")
    tv = [s for s in est if all("vecino" in F[p][s] for p in PLIEGUES)]
    for m, sig in (("acierto", 1), ("lwd_mae", -1)):
        d = np.array([np.mean([sig * (F[p][s]["conjunto@vecino"][m] - F[p][s]["vecino"][m]) for p in PLIEGUES]) for s in tv])
        print(f"  todos ({len(tv)} est.) {m}: dif {np.mean(d) * (100 if m == 'acierto' else 1):+.2f}, "
              f"gana {np.sum(d > 0)}/{len(d)}, p={wilcoxon(d).pvalue:.1e}")
    print("\nPor época (todos los pliegues): EAM diario, mediana, días <= 2 h, sesgo")
    periodos = {"Year": range(1, 13), "May-Sep": range(5, 10), "Nov-Feb": (11, 12, 1, 2),
                "Mar-Apr": (3, 4), "Oct": (10,)}
    for k in ("conjunto", "lgbm_todo", "hr90", "balance", "vecino"):
        a = np.concatenate([_diario(p, k) for p in PLIEGUES])
        mes, e = _mes(a), a["pred"] - a["obs"]
        txt = []
        for nom, ms in periodos.items():
            sel = np.isin(mes, list(ms))
            txt.append(f"{nom} {np.abs(e[sel]).mean():.2f}/{np.mean(np.abs(e[sel]) <= 2):.0%}/{e[sel].mean():+.2f}")
        print(f"  {k:10s} " + "  ".join(txt))
    print("\nConjunto frente al vecino por época, mismos días, por estación (media de los 3 años)")
    for nom, ms in periodos.items():
        d = []
        for s in tv:
            dif = []
            for p in PLIEGUES:
                a, b = _diario(p, "conjunto"), _diario(p, "vecino")
                a, b = a[a["sid"] == s], b[b["sid"] == s]
                comunes, ia, ib = np.intersect1d(a["dia"], b["dia"], return_indices=True)
                sel = np.isin(_mes(a[ia]), list(ms))
                if sel.sum() >= 10:
                    dif.append(np.mean(np.abs(b[ib]["pred"] - b[ib]["obs"])[sel] - np.abs(a[ia]["pred"] - a[ia]["obs"])[sel]))
            if dif:
                d.append(np.mean(dif))
        d = np.array(d)
        print(f"  {nom:8s} mejora {d.mean():+.2f} h, gana {np.sum(d > 0)}/{len(d)}, p={wilcoxon(d).pvalue:.1e}")


def ablacion(ruta: str) -> None:
    f = {s: x for s, x in json.loads(open(ruta).read()).items() if x["red"] == "meteogalicia"}
    ref = "gru_arome_par1-3-9-27_cpre"
    for k in ("lgbm", "lgbm_todo", "gru_nwp", "gru_ter", "gru_par9_cpre", "gru_par1-3-9-27_cpre", "gru_arome",
              "gru_arome_ter", ref, "conjunto"):
        v = [x for x in f.values() if k in x]
        if not v:
            continue
        txt = f"{k:28s} {100 * np.mean([x[k]['acierto'] for x in v]):6.2f} {np.mean([x[k]['mcc'] for x in v]):.3f} " \
              f"{np.mean([x[k]['lwd_mae'] for x in v]):.2f}"
        if k != ref:
            d = np.array([x[ref]["acierto"] - x[k]["acierto"] for x in v])
            txt += f"   ref - método {100 * d.mean():+.2f} gana {np.sum(d > 0)}/{len(d)} p={wilcoxon(d).pvalue:.1e}"
        print(txt)


def zona() -> None:
    """Zona de estudio: relieve, estaciones de MeteoGalicia por grupo y las de FieldClimate."""
    import mapa as mp
    plt = inc._estilo()
    R = mp._rejilla()
    E, grupo, sids, _ = inc._entorno()
    img = np.full(tuple(R["forma"]), np.nan)
    img[R["i"], R["j"]] = R["z"]
    ext = (R["lo0"] - mp.PASO / 2, R["lo0"] + mp.PASO * (R["forma"][1] - 0.5),
           R["la0"] - mp.PASO / 2, R["la0"] + mp.PASO * (R["forma"][0] - 0.5))
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(img, origin="lower", extent=ext, cmap="Greys", vmin=-300, vmax=1800,
                   aspect=1 / np.cos(np.radians(42.8)))
    for p in mp._poligonos():
        ax.plot(*p.vertices.T, color=TINTA2, lw=0.6)
    cols = [AZUL, NARANJA, VERDE, AMARILLO, MAGENTA]
    for g in range(5):
        S = [s for s in sids if E[s].red == "meteogalicia" and grupo[s] == g]
        ax.scatter([E[s].meta["lon"] for s in S], [E[s].meta["lat"] for s in S], s=46, color=cols[g],
                   edgecolor="white", lw=0.9, zorder=3, label=f"Group {g + 1} ({len(S)})")
    S = [s for s in sids if E[s].red == "galicia"]
    ax.scatter([E[s].meta["lon"] for s in S], [E[s].meta["lat"] for s in S], s=70, marker="^", color=TINTA,
               edgecolor="white", lw=0.9, zorder=4, label="Other Galician stations (3)")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8.5,
              title="MeteoGalicia held-out groups", title_fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.7, label="elevation (m)", ticks=[0, 500, 1000, 1500])
    ax.set_xlabel("longitude (°)"); ax.set_ylabel("latitude (°)")
    ax.spines[["top", "right"]].set_visible(True)
    _guardar(fig, "fig_study_area")


def mensual() -> None:
    """Error medio diario por mes, juntando los tres años de test, y el sesgo del conjunto."""
    plt = inc._estilo()
    fig, ax = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, (et, col) in FIG.items():
        a = np.concatenate([_diario(p, k) for p in PLIEGUES])
        mes = _mes(a)
        y = [np.abs(a["pred"] - a["obs"])[mes == m].mean() for m in range(1, 13)]
        ax[0].plot(range(1, 13), y, color=col, lw=2.6 if k == "conjunto" else 1.8, marker="o", ms=5, label=et,
                   zorder=3 if k == "conjunto" else 2)
        if k == "conjunto":
            ax[1].plot(range(1, 13), [a["obs"][mes == m].mean() for m in range(1, 13)], color=TINTA, lw=2,
                       marker="o", ms=5, label="Sensor")
            ax[1].plot(range(1, 13), [a["pred"][mes == m].mean() for m in range(1, 13)], color=AZUL, lw=2,
                       marker="o", ms=5, label="Ensemble")
    # periodos de riesgo de los cultivos gallegos sensibles a la humedad foliar (meses inclusivos), anidados
    for et, m0, m1, col, yb in (("grapevine (downy mildew)", 4, 9, "#f6f5f1", 0.62), ("potato (late blight)", 5, 9, "#ebe9e1", 0.22)):
        ax[0].axvspan(m0 - 0.5, m1 + 0.5, color=col, zorder=0)
        ax[0].annotate("", xy=(m1 + 0.45, yb), xytext=(m0 - 0.45, yb),
                       arrowprops=dict(arrowstyle="<->", color=TINTA2, lw=1))
        ax[0].text(m0 - 0.4, yb + 0.07, et, fontsize=8.5, color=TINTA2, va="bottom")
    ax[0].set_title("(a) Daily LWD error by month and crop seasons", loc="left", color=TINTA, fontsize=10, pad=24)
    ax[1].set_title("(b) Observed and estimated wet hours", loc="left", color=TINTA, fontsize=10)
    ax[0].set_ylabel("daily LWD error (h)")
    ax[0].set_ylim(bottom=0)
    ax[0].legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax[1].set_ylabel("wet hours per day")
    ax[1].set_ylim(bottom=0)
    ax[1].legend(frameon=False, ncol=2, loc="lower left", fontsize=9)
    ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels(MESES)
    for a in ax:
        inc._rejilla(a)
    fig.tight_layout()
    _guardar(fig, "fig_monthly_error")


def incertidumbre() -> None:
    """Fiabilidad de la probabilidad horaria y error diario según el desacuerdo entre miembros."""
    plt = inc._estilo()
    H = inc.horario()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    bordes = np.linspace(0, 1, 11)
    ax[0].plot([0, 1], [0, 1], color=TINTA2, lw=1, ls="--")
    for nom, col, et in (("conjunto", AZUL, "Ensemble"), ("gru", NARANJA, "GRU (3 seeds)"), ("lgbm", VERDE, "LightGBM")):
        P, Y = [], []
        for h in H.values():
            M, pc = inc.miembros(h)
            P.append({"conjunto": pc, "gru": M[:, :-1].mean(1), "lgbm": h["lgbm"]}[nom]); Y.append(h["obs"].astype(float))
        p, y = np.concatenate(P), np.concatenate(Y)
        k = np.clip(np.digitize(p, bordes) - 1, 0, 9)
        ax[0].plot([p[k == i].mean() for i in range(10)], [y[k == i].mean() for i in range(10)], color=col, lw=2,
                   marker="o", ms=5, label=f"{et}: ECE {inc._ece(p, y, bordes):.3f}, Brier {np.mean((p - y) ** 2):.3f}")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_aspect("equal")
    ax[0].set_xlabel("predicted probability of wetness"); ax[0].set_ylabel("observed frequency of wetness")
    ax[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    ax[0].set_title("(a) Reliability of hourly probabilities", loc="left", color=TINTA, fontsize=10)
    dis, err = [], []
    for h in H.values():
        _, obs, con, mie = inc.diario(h)
        dis.append(mie.std(1)); err.append(np.abs(con - obs))
    dis, err = np.concatenate(dis), np.concatenate(err)
    tramos = ["0", "0–0.5", "0.5–1", "1–2", "> 2"]
    k = np.digitize(dis, [1e-6, 0.5, 1, 2])
    ax[1].bar(np.arange(5), [err[k == i].mean() for i in range(5)], width=0.6, color=AZUL)
    for i in range(5):
        ax[1].text(i, err[k == i].mean() + 0.06, f"{np.mean(err[k == i] <= 2):.0%} ≤ 2 h", ha="center",
                   fontsize=8.5, color=TINTA)
    ax[1].set_xticks(np.arange(5))
    ax[1].set_xticklabels([f"{t} h\n({np.mean(k == i):.0%} of days)" for i, t in enumerate(tramos)], fontsize=8.5)
    ax[1].set_xlabel("member spread (s.d. of daily wet hours across the four members)")
    ax[1].set_ylabel("daily LWD error of the ensemble (h)")
    r = spearmanr(dis, err)
    ax[1].set_title(f"(b) Error against member spread (Spearman {r.statistic:.2f})", loc="left", color=TINTA,
                    fontsize=10)
    for a in ax:
        inc._rejilla(a)
    fig.tight_layout()
    _guardar(fig, "fig_uncertainty")


def region() -> None:
    """Error por estación frente a la distancia a la estación de entrenamiento más cercana y al
    terreno, y mejora sobre RH >= 90 % y sobre el sensor vecino."""
    import terreno
    plt = inc._estilo()
    E, grupo, sids, ter = inc._entorno()
    fila = {}
    for p in PLIEGUES:
        for k in ("conjunto", "hr90", "vecino"):
            a = _diario(p, k)
            for s in np.unique(a["sid"]):
                fila.setdefault(s, {}).setdefault(k, []).append(a[a["sid"] == s])
    est = sorted(fila)
    eam = lambda s, k: float(np.mean(np.abs(np.concatenate([b["pred"] - b["obs"] for b in fila[s][k]]))))  # noqa: E731
    err = np.array([eam(s, "conjunto") for s in est])
    dist = np.array([inc._dist_entrenamiento(E, grupo, sids, s) for s in est])
    tpi = np.array([ter[s][terreno.NOMBRES.index("tpi_1")] for s in est])
    difi = np.array([abs(ter[s][terreno.NOMBRES.index("dif_ifs")]) for s in est])
    gan_hr = np.array([eam(s, "hr90") for s in est]) - err
    tv = [i for i, s in enumerate(est) if "vecino" in fila[s]]
    gan_v = np.array([eam(est[i], "vecino") - err[i] for i in tv])
    paneles = [("(a)", dist, err, "distance to the nearest\ntraining station (km)", "daily LWD error (h)"),
               ("(b)", tpi, err, "topographic position index, 1 km (m)\n(< 0: valley bottom)", "daily LWD error (h)"),
               ("(c)", difi, gan_hr, "|station elevation − IFS\ngrid-cell elevation| (m)", "gain over RH ≥ 90 % (h/day)"),
               ("(d)", dist[tv], gan_v, "distance to the nearest\ntraining station (km)", "gain over neighbour sensor (h/day)")]
    fig, ax = plt.subplots(2, 2, figsize=(10, 8.8))
    ax = ax.ravel()
    for a, (et, x, y, xl, yl) in zip(ax, paneles):
        r = spearmanr(x, y)
        a.scatter(x, y, s=34, color=AZUL, edgecolor="white", lw=0.8)
        if et in ("(c)", "(d)"):
            a.axhline(0, color=TINTA2, lw=0.8)
        a.set_xlabel(xl); a.set_ylabel(yl)
        a.set_title(f"{et} Spearman {r.statistic:+.2f}, p = {r.pvalue:.2g}, n = {len(x)}", loc="left",
                    color=TINTA, fontsize=10)
        inc._rejilla(a)
    fig.tight_layout()
    _guardar(fig, "fig_regionalisation")


def mapa(ini: str = "2026-04-24", fin: str = "2026-09-30", desde: str = "2026-05-01") -> None:
    """Mapa de la campaña 2026, dispersión entre semillas, y validación espacial: media de la campaña
    en cada estación predicha por los modelos que la dejaron fuera frente a su sensor."""
    import mapa as mp
    plt = inc._estilo()
    R = mp._rejilla()
    z = np.load(mp.DIR / f"lwd_{inc.MAPA}_{ini}_{fin}.npz")
    d0 = int((np.datetime64(desde) - z["dia0"]).astype(int))
    media = z["lwd"][:, d0:].mean(1)
    dis = z["lwd_m"][:, :, d0:].astype(np.float32).mean(2).std(0)
    a = _diario("g", "conjunto")
    dia0 = (np.datetime64(desde) - np.datetime64("1970-01-01")).astype(int)
    dia1 = (np.datetime64(fin) - np.datetime64("1970-01-01")).astype(int)
    a = a[(a["dia"] >= dia0) & (a["dia"] <= dia1)]
    E, _, _, _ = inc._entorno()
    S = [s for s in np.unique(a["sid"]) if np.sum(a["sid"] == s) >= 60]
    obs = np.array([a["obs"][a["sid"] == s].mean() for s in S])
    pre = np.array([a["pred"][a["sid"] == s].mean() for s in S])
    xy = np.array([(E[s].meta["lon"], E[s].meta["lat"]) for s in S])
    r = np.corrcoef(obs, pre)[0, 1]
    print(f"validación espacial: {len(S)} estaciones, r={r:.2f}, EAM {np.mean(np.abs(pre - obs)):.2f} h, "
          f"sesgo {np.mean(pre - obs):+.2f} h; mapa {media.mean():.2f} h/día, dispersión {dis.mean():.2f}")
    ext = (R["lo0"] - mp.PASO / 2, R["lo0"] + mp.PASO * (R["forma"][1] - 0.5),
           R["la0"] - mp.PASO / 2, R["la0"] + mp.PASO * (R["forma"][0] - 0.5))
    m = plt.figure(figsize=(12, 11.5)).subplot_mosaic([["a", "b"], ["c", "c"]], height_ratios=[1, 0.85])
    ax = [m["a"], m["b"], m["c"]]
    fig = ax[0].figure
    lims = (np.nanpercentile(media, 1), np.nanpercentile(media, 99))
    for i, (v, et, cm, vm) in enumerate(((media, "mean wet hours per day", "viridis", lims),
                                         (dis, "spread across seeds (h/day)", "Blues", (0, np.nanpercentile(dis, 99))))):
        img = np.full(tuple(R["forma"]), np.nan)
        img[R["i"], R["j"]] = v
        im = ax[i].imshow(img, origin="lower", extent=ext, cmap=cm, vmin=vm[0], vmax=vm[1],
                          aspect=1 / np.cos(np.radians(42.8)))
        for p in mp._poligonos():
            ax[i].plot(*p.vertices.T, color=TINTA, lw=0.5)
        if i == 0:
            ax[i].scatter(xy[:, 0], xy[:, 1], c=obs, cmap=cm, vmin=vm[0], vmax=vm[1], s=42, edgecolor="white",
                          lw=0.9, zorder=3)
        else:
            ax[i].scatter(xy[:, 0], xy[:, 1], s=10, color=NARANJA, edgecolor="white", lw=0.5, zorder=3)
        fig.colorbar(im, ax=ax[i], shrink=0.75, label=et)
        ax[i].set_xticks([]); ax[i].set_yticks([])
        ax[i].spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax[0].set_title("(a) Wet hours per day, May–Sep 2026\n(dots: sensors)", loc="left", color=TINTA, fontsize=10)
    ax[1].set_title("(b) Map uncertainty: spread across seeds", loc="left", color=TINTA, fontsize=10)
    lo, hi = min(obs.min(), pre.min()) - 0.5, max(obs.max(), pre.max()) + 0.5
    ax[2].plot([lo, hi], [lo, hi], color=TINTA2, lw=1, ls="--")
    ax[2].scatter(obs, pre, s=36, color=AZUL, edgecolor="white", lw=0.8)
    ax[2].set_xlim(lo, hi); ax[2].set_ylim(lo, hi); ax[2].set_aspect("equal")
    ax[2].set_xlabel("sensor (wet hours per day)"); ax[2].set_ylabel("held-out estimate (wet hours per day)")
    ax[2].set_title(f"(c) Seasonal mean at {len(S)} held-out stations\nr = {r:.2f}, MAE {np.mean(np.abs(pre - obs)):.2f} h",
                    loc="left", color=TINTA, fontsize=10)
    inc._rejilla(ax[2])
    fig.tight_layout()
    _guardar(fig, "fig_map")


if __name__ == "__main__":
    orden, *resto = sys.argv[1:]
    if orden == "todas":
        for f in (zona, mensual, incertidumbre, region, mapa):
            f()
    else:
        {"tablas": tablas, "ablacion": ablacion, "zona": zona, "mensual": mensual, "incertidumbre": incertidumbre,
         "region": region, "mapa": mapa}[orden](*resto)
