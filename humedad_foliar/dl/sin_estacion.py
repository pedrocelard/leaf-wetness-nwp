"""Parcela sin estación: humedad foliar solo con modelos operativos (nwp.py) y el terreno
(terreno.py), en estaciones retenidas (5 grupos de contexto.grupos_estaciones) y años de test.
Particiones:
  a  entrenamiento 2017-2021, validación 2022, test Francia 2023-2024 (Galicia: <= 2022, 2023, 2024-2025)
  b  entrenamiento 2017-2021 y 2023, validación 2022, test Francia 2024, Galicia 2024-2025: el
     entrenamiento ve AROME (desde noviembre de 2022)
  g  la b más la red de MeteoGalicia (meteogalicia.py, unas 50 estaciones con humedad foliar):
     entrenamiento 2024-2025, test 2026, en los mismos 5 grupos de estaciones retenidas
  g24, g25  validación cruzada por años: la g con test de MeteoGalicia 2024 o 2025 y entrenamiento
     con los otros dos años (secuencia.py --mg-test); Francia y FieldClimate no cambian
Compara, en las mismas horas:

  hr90         HR >= 90 % del modelo operativo
  hr_cal       umbral de HR calibrado en las estaciones y años de entrenamiento
  dpd_cal      t - td <= umbral calibrado
  lluvia_hr    lluvia > 0 o HR >= umbral calibrado
  cart         árbol CART publicado de Gleason et al. (1994), sin recalibrar
  balance      cubo de agua del balance de energía de una placa (balance.py), sin recalibrar;
               balance_ts: la placa más fría que el punto de rocío
  hr_cal_arome umbral de HR calibrado sobre AROME (partición b)
  lgbm         LightGBM con la hora y retardos del IFS
  lgbm_todo    LightGBM con IFS, AROME y terreno (partición b)
  gru_nwp      GRU de secuencia.py con --nwp (media de semillas); gru_ter, gru_arome y
               gru_arome_ter añaden --terreno y --arome
  techo        GRU con la meteorología de la propia estación (misma partición), lo que se pierde
  vecino       sensor de la estación más cercana a <= 25 km (solo donde la hay)

  --extra vto,par9_cpre  más variantes de la GRU por su sufijo de secuencia.py (gru_nwp_<sufijo>)
  --semillas 0           solo esas semillas en todas las variantes (cribado)
  --conjunto gru_arome   conjunto: media de las probabilidades de lgbm_todo y de esa GRU

    .venv/bin/python humedad_foliar/dl/sin_estacion.py [--particion b] [--sin-lgbm] [--extra ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import wilcoxon

import comun_dl as c
import nwp
from contexto import grupos_estaciones
from techo import km

DESDE = 2017
PARTICIONES = {  # Francia, Galicia, validación, sufijo de secuencia.py
    "a": ((2021, 2022, 2024), (2022, 2023, 2025), (), "_c2021-2022-2024"),
    "b": ((2023, 2023, 2024), (2023, 2023, 2025), (2022,), "_c2023-2023-2024_cga2023-2023-2025_v2022"),
    "g": ((2023, 2023, 2024), (2023, 2023, 2025), (2022,), "_c2023-2023-2024_cga2023-2023-2025_v2022_mg"),
    # validación cruzada por años en MeteoGalicia: test 2024 o 2025, entrenamiento con los otros dos
    "g24": ((2023, 2023, 2024), (2023, 2023, 2025), (2022,), "_c2023-2023-2024_cga2023-2023-2025_v2022_mgt2024"),
    "g25": ((2023, 2023, 2024), (2023, 2023, 2025), (2022,), "_c2023-2023-2024_cga2023-2023-2025_v2022_mgt2025"),
}
VARIANTES = {"gru_nwp": "gru_nwp", "gru_ter": "gru_nwp_ter", "gru_arome": "gru_nwp_arome",
             "gru_arome_ter": "gru_nwp_arome_ter", "techo": "gru_ampl_doshr_aum2_ctx_acot_ap0.2_dec"}
SEM = (0, 1, 2)
DIR = c.RESULTADOS / "secuencia"
GRUPOS = 5


def variables(e, X, alt):
    """Hora a hora del modelo operativo, con retardos y acumulados (para umbrales y LightGBM)."""
    t, td, hr, ll, rs, vi, nu, nb = (X[:, k].astype(float) for k in range(8))
    dpd = t - td

    def ret(v, k):
        o = np.full_like(v, np.nan); o[k:] = v[:-k]; return o

    def suma(v, k):
        cs = np.concatenate([[0], np.cumsum(np.nan_to_num(v))])
        o = np.full_like(v, np.nan); o[k - 1:] = cs[k:] - cs[:-k]; return o
    llovio = np.nan_to_num(ll) > 0.1
    desde = np.zeros(len(ll)); n = 72
    for i in range(len(ll)):
        n = 0 if llovio[i] else min(n + 1, 72); desde[i] = n
    doy = 2 * np.pi * ((e.hora // 24) % 365.2425) / 365.2425
    cols = {"t": t, "td": td, "hr": hr, "dpd": dpd, "lluvia": ll, "rs": rs, "viento": vi, "nubes": nu,
            "nubes_bajas": nb, "sol": c.elevacion_solar(e.hora, e.meta["lat"], e.meta["lon"]),
            "doy_s": np.sin(doy), "doy_c": np.cos(doy), "lat": np.full(len(t), e.meta["lat"]),
            "lon": np.full(len(t), e.meta["lon"]), "alt": np.full(len(t), alt), "h_desde_lluvia": desde}
    for k in (1, 2, 3, 6):
        for v in ("hr", "dpd", "rs", "viento"):
            cols[f"{v}_r{k}"] = ret(cols[v], k)
    for k in (3, 6, 12, 24):
        cols[f"lluvia_s{k}"] = suma(ll, k)
    cols["hr_s6"] = suma(hr, 6) / 6
    return np.column_stack(list(cols.values())).astype(np.float32)


def cart(x):
    """CART de Gleason et al. (1994) con los coeficientes publicados: mojada si t - td < 3,7 °C y
    (viento < 2,5 m/s y la ecuación 1 > 14,4674) o (viento >= 2,5 m/s, HR >= 87,5 % y la ecuación 2
    > 37). El viento es a 2 m: el de 10 m del modelo por el perfil logarítmico de la FAO-56."""
    t, hr, dpd = np.maximum(x[:, 0], 0), x[:, 2], x[:, 3]
    w = x[:, 6] * 4.87 / np.log(67.8 * 10 - 5.42)
    e1 = 1.6064 * np.sqrt(t) + 0.0036 * t ** 2 + 0.1531 * hr - 0.4599 * w * dpd - 0.0035 * t * hr
    e2 = 0.7921 * np.sqrt(t) + 0.0046 * hr - 2.3889 * w - 0.0390 * t * w + 1.0613 * w * dpd
    return (dpd < 3.7) & (((w < 2.5) & (e1 > 14.4674)) | ((w >= 2.5) & (hr >= 87.5) & (e2 > 37)))


def placa(x):
    """Canales del balance de la placa con el modelo operativo (onda larga estimada con la nubosidad)."""
    import balance
    t, td = x[:, 0].astype(float), x[:, 1].astype(float)
    ea = balance._es(td)
    rl = balance.onda_larga(t, ea, np.clip(x[:, 7] / 100, 0, 1))
    return balance.placa(t, ea, x[:, 5].astype(float), rl, x[:, 6].astype(float), x[:, 4].astype(float))


def umbral(x, y, cand, mayor=True):
    acc = [((x >= u) if mayor else (x <= u)) == y for u in cand]
    return cand[int(np.argmax([a.mean() for a in acc]))]


def main(args) -> None:
    import terreno
    fr, ga, val, suf = PARTICIONES[args.particion]
    global SEM
    if args.extra:
        VARIANTES.update({f"gru_{t}": f"gru_nwp_{t}" for t in args.extra.split(",")})
    if args.semillas:
        SEM = tuple(map(int, args.semillas.split(",")))
    c.CORTES["francia"] = c.CORTES["ultramar"] = fr
    c.CORTES["galicia"] = ga
    c.VALIDACION.update({r: val for r in c.CORTES})
    GRU = {k: f"{v}{suf}_d{DESDE}" for k, v in VARIANTES.items()}
    con_arome = args.particion in ("b", "g", "g24", "g25")
    if args.particion in ("g24", "g25"):
        c.TEST["meteogalicia"] = 2000 + int(args.particion[1:])
    E = c.cargar(("francia", "galicia", "ultramar") + (("meteogalicia",) if args.particion.startswith("g") else ()))
    off, o = {}, 0
    for sid, e in E.items():
        off[sid] = o; o += len(e.hora)
    grupo = grupos_estaciones(E)
    sids = [s for s in E if s in grupo and nwp.cargar(s) is not None]
    V, VA, Y, M = {}, {}, {}, {}
    for s in sids:
        e = E[s]
        X, alt = nwp.cargar(s)
        V[s] = variables(e, X, alt)
        Y[s] = e.lw >= c.WET
        b = e.bloque()
        hay = ~np.isnan(X[:, 0])
        if con_arome:  # AROME y terreno, para el umbral sobre AROME y LightGBM con todo
            ra = nwp.cargar(s, "arome")
            XA = ra[0] if ra is not None else np.full_like(X, np.nan)
            ter = np.broadcast_to(terreno.cargar(s), (len(X), len(terreno.NOMBRES)))
            VA[s] = np.column_stack([variables(e, XA, alt)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, *range(16, 37)]], ter])
        M[s] = {"entr": (b == 0) & (e.anio >= DESDE) & e.limpia & hay,
                "val": (b == 1) & e.limpia & hay,
                "test": (b == 2) & e.evaluable & hay}
    pred = {s: {} for s in sids}
    prob = {s: {} for s in sids}  # probabilidades de LightGBM con todo y de las GRU, para el conjunto
    for g in range(GRUPOS):
        prueba = [s for s in sids if grupo[s] == g]
        entr = [s for s in sids if grupo[s] != g]
        xe = np.concatenate([V[s][M[s]["entr"]] for s in entr])
        ye = np.concatenate([Y[s][M[s]["entr"]] for s in entr])
        sub = np.random.default_rng(g).random(len(ye)) < 0.3
        u_hr = umbral(xe[sub, 2], ye[sub], np.arange(70, 100.5, 0.5))
        u_dpd = umbral(xe[sub, 3], ye[sub], np.arange(0, 6.05, 0.1), mayor=False)
        u_ll = umbral(np.where(xe[sub, 4] > 0, 200, xe[sub, 2]), ye[sub], np.arange(70, 100.5, 0.5))
        print(f"grupo {g}: {len(prueba)} estaciones retenidas; umbrales HR {u_hr}, t-td {u_dpd:.1f}, "
              f"lluvia o HR {u_ll}", flush=True)
        u_hra = None
        if con_arome:
            ma = [M[s]["entr"] & ~np.isnan(VA[s][:, 0]) for s in entr]
            xa = np.concatenate([VA[s][m, 2] for s, m in zip(entr, ma)])
            u_hra = umbral(xa, np.concatenate([Y[s][m] for s, m in zip(entr, ma)]), np.arange(70, 100.5, 0.5))
            print(f"  umbral HR sobre AROME {u_hra} ({len(xa):,} horas de entrenamiento con AROME)", flush=True)
        lgb, lgb_t = None, None
        if not args.sin_lgbm:
            import lightgbm

            def ajustar(xe_, xv_, yv_):
                m_ = lightgbm.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=127,
                                             subsample=0.5, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
                m_.fit(xe_[sub], ye[sub], eval_set=[(xv_, yv_)],
                       callbacks=[lightgbm.early_stopping(50, verbose=False)])
                return m_
            xv = np.concatenate([V[s][M[s]["val"]] for s in entr])
            yv = np.concatenate([Y[s][M[s]["val"]] for s in entr])
            lgb = ajustar(xe, xv, yv)
            if con_arome:
                todo = lambda s: np.column_stack([V[s], VA[s]])  # noqa: E731
                lgb_t = ajustar(np.concatenate([todo(s)[M[s]["entr"]] for s in entr]),
                                np.concatenate([todo(s)[M[s]["val"]] for s in entr]), yv)
        for s in prueba:
            x = V[s]
            pred[s]["hr90"] = x[:, 2] >= 90
            pred[s]["hr_cal"] = x[:, 2] >= u_hr
            pred[s]["dpd_cal"] = x[:, 3] <= u_dpd
            pred[s]["lluvia_hr"] = (x[:, 4] > 0) | (x[:, 2] >= u_ll)
            pred[s]["cart"] = cart(x)
            b = placa(x)
            pred[s]["balance"] = b[:, 2] > 0.01
            pred[s]["balance_ts"] = b[:, 0] < 0
            if lgb is not None:
                pred[s]["lgbm"] = lgb.predict_proba(x)[:, 1] >= 0.5
            if u_hra is not None:
                pred[s]["hr_cal_arome"] = VA[s][:, 2] >= u_hra
            if lgb_t is not None:
                prob[s]["lgbm_todo"] = lgb_t.predict_proba(np.column_stack([x, VA[s]]))[:, 1]
                pred[s]["lgbm_todo"] = prob[s]["lgbm_todo"] >= 0.5
            for nom, pref in GRU.items():
                ps = [np.load(f)[off[s]:off[s] + len(E[s].hora)] for k in SEM
                      if (f := DIR / f"{pref}_g{g}_s{k}_prob.npy").exists()]
                if ps:
                    if nom == args.conjunto:
                        prob[s]["semillas"] = np.stack(ps)
                    prob[s][nom] = np.mean(ps, 0)
                    pred[s][nom] = prob[s][nom] >= 0.5
    if args.conjunto:  # media de las probabilidades de LightGBM con todo y de la GRU indicada
        for s in sids:
            if "lgbm_todo" in prob[s] and args.conjunto in prob[s]:
                pred[s]["conjunto"] = (prob[s]["lgbm_todo"] + prob[s][args.conjunto]) / 2 >= 0.5
    # sensor vecino (Francia, <= 25 km): su etiqueta en las horas comunes
    for s in sids:
        e = E[s]
        cerca = sorted((km(e.meta, E[o].meta), o) for o in sids if o != s and E[o].red == e.red)
        if not cerca or cerca[0][0] > 25:
            continue
        eo = E[cerca[0][1]]
        v = np.full(len(e.hora), np.nan)
        h0, h1 = max(e.hora[0], eo.hora[0]), min(e.hora[-1], eo.hora[-1])
        if h1 > h0:
            lw_o = np.where(eo.evaluable, eo.lw, np.nan)
            v[h0 - e.hora[0]:h1 - e.hora[0] + 1] = lw_o[h0 - eo.hora[0]:h1 - eo.hora[0] + 1]
        pred[s]["vecino"] = v  # NaN donde el vecino no tiene dato
    metodos = ["hr90", "cart", "balance", "balance_ts", "hr_cal", "dpd_cal", "lluvia_hr", "hr_cal_arome", "lgbm", "lgbm_todo", *VARIANTES, "conjunto"]
    filas = {}
    diario = {}  # método -> filas (estación, día, horas mojadas del sensor, del método)
    horario = []  # horas de test con las probabilidades del conjunto (incertidumbre.py)
    for s in sids:
        m = M[s]["test"] & (~np.isnan(VA[s][:, 0]) if con_arome else True)
        if m.sum() < 500:
            continue
        if "semillas" in prob[s] and "lgbm_todo" in prob[s]:
            h = np.zeros(m.sum(), [("sid", "U12"), ("hora", "i8"), ("obs", "?"), ("lgbm", "f4"),
                                   ("gru", "f4", (len(SEM),))])
            h["sid"], h["hora"], h["obs"], h["lgbm"] = s, E[s].hora[m], Y[s][m], prob[s]["lgbm_todo"][m]
            h["gru"] = np.nan
            h["gru"][:, :len(prob[s]["semillas"])] = prob[s]["semillas"][:, m].T
            horario.append(h)
        r = {}
        for k, p in pred[s].items():
            if k == "vecino":
                continue
            r[k] = acierto_y_lwd(E[s], Y[s], p, m)
            diario.setdefault(k, []).append(horas_dia(E[s], Y[s], p, m))
        if "vecino" in pred[s]:
            mv = m & ~np.isnan(pred[s]["vecino"])
            if mv.sum() >= 500:
                pv = np.nan_to_num(pred[s]["vecino"]) >= c.WET
                r["vecino"] = acierto_y_lwd(E[s], Y[s], pv, mv)
                diario.setdefault("vecino", []).append(horas_dia(E[s], Y[s], pv, mv))
                for k in ("hr_cal", *VARIANTES, "conjunto"):
                    if k in pred[s]:
                        r[f"{k}@vecino"] = acierto_y_lwd(E[s], Y[s], pred[s][k], mv)
        filas[s] = {"red": E[s].red, "nombre": E[s].meta["nombre"], **r}
    ref = args.ref or next(k for k in ("gru_arome_ter", "gru_arome", "gru_ter", "gru_nwp")
                           if all(k in x for x in filas.values()))
    imprimir(filas, metodos, ref, VARIANTES)
    (c.RESULTADOS / f"sin_estacion_{args.particion}.json").write_text(json.dumps(filas, indent=1))
    np.savez_compressed(c.RESULTADOS / f"sin_estacion_{args.particion}_diario.npz",
                        **{k: np.concatenate(v) for k, v in diario.items()})
    if horario:
        np.save(c.RESULTADOS / f"sin_estacion_{args.particion}_horario.npy", np.concatenate(horario))


def horas_dia(e, y, p, m):
    """(sid, día, horas mojadas del sensor, del método) por día con >= 20 horas evaluables, como
    registros con nombre; el día es el número de días desde 1970."""
    dia = (e.hora // 24)[m]
    u, inv = np.unique(dia, return_inverse=True)
    n = np.bincount(inv)
    hy = np.bincount(inv, weights=y[m].astype(float)) * 24 / n
    hp = np.bincount(inv, weights=p[m].astype(float)) * 24 / n
    ok = n >= 20
    out = np.zeros(ok.sum(), [("sid", "U12"), ("dia", "i4"), ("obs", "f4"), ("pred", "f4")])
    out["sid"], out["dia"], out["obs"], out["pred"] = e.sid, u[ok], hy[ok], hp[ok]
    return out


def acierto_y_lwd(e, y, p, m):
    """Acierto horario, MCC y error absoluto medio de las horas mojadas por día (días con >= 20
    horas evaluables)."""
    r = c.metricas(y[m], p[m])
    dia = (e.hora // 24)[m]
    u, inv = np.unique(dia, return_inverse=True)
    n = np.bincount(inv)
    hy = np.bincount(inv, weights=y[m].astype(float)) * 24 / n
    hp = np.bincount(inv, weights=p[m].astype(float)) * 24 / n
    ok = n >= 20
    return {"n": r["n"], "acierto": r["acierto"], "mcc": r["mcc"],
            "lwd_mae": float(np.abs(hy - hp)[ok].mean()) if ok.any() else np.nan}


def imprimir(filas, metodos, ref, variantes):
    for red in ("francia", "galicia", "meteogalicia"):
        f = {s: x for s, x in filas.items() if x["red"] == red}
        if not f:
            continue
        print(f"\n{red}: {len(f)} estaciones retenidas, test")
        print(f"  {'método':16s} {'acierto':>8s} {'MCC':>6s} {'LWD MAE h':>9s}   Wilcoxon: {ref} menos el método")
        for k in metodos:
            v = [x[k] for x in f.values() if k in x]
            if len(v) < len(f):
                continue
            n = np.array([x["n"] for x in v])
            acc = float(np.average([x["acierto"] for x in v], weights=n))
            mcc = float(np.mean([x["mcc"] for x in v]))
            mae = float(np.nanmean([x["lwd_mae"] for x in v]))
            w = ""
            if k != ref and red != "galicia" and all(ref in x for x in f.values()):
                d = [x[ref]["acierto"] - x[k]["acierto"] for x in f.values()]
                w = f"{np.mean(d) * 100:+.2f} p (p={wilcoxon(d).pvalue:.3g}, gana en {sum(z > 0 for z in d)}/{len(d)})"
            print(f"  {k:16s} {acc * 100:8.2f} {mcc:6.3f} {mae:9.2f}   {w}")
        con_v = [x for x in f.values() if "vecino" in x]
        if con_v:
            print(f"  en las {len(con_v)} estaciones con vecino a <= 25 km (horas comunes):")
            for k in ("vecino", "hr_cal@vecino", *[f"{v}@vecino" for v in (*variantes, "conjunto")]):
                v = [x[k] for x in con_v if k in x]
                if v:
                    n = np.array([x["n"] for x in v])
                    print(f"    {k:24s} acierto {np.average([x['acierto'] for x in v], weights=n) * 100:6.2f}  "
                          f"LWD MAE {np.nanmean([x['lwd_mae'] for x in v]):5.2f} h  ({len(v)} est.)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-lgbm", action="store_true")
    ap.add_argument("--extra", default="")
    ap.add_argument("--semillas", default="")
    ap.add_argument("--particion", default="a", choices=list(PARTICIONES))
    ap.add_argument("--ref", default="", help="método de referencia del Wilcoxon")
    ap.add_argument("--conjunto", default="", help="GRU que se promedia con lgbm_todo (p. ej. gru_arome_ter)")
    main(ap.parse_args())
