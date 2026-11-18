"""¿Ayuda el perfil de estación sin etiquetas (comun_dl.contexto_estacion)? LightGBM con retardos.

Variantes:
  base      : variables horarias con retardos
  ctx       : + perfil de los 90 días anteriores (sin etiquetas: vale en estaciones nuevas)
  armon     : HR armonizada por mapeo de cuantiles a la distribución francesa (sin etiquetas)
  armon_ctx : las dos cosas
  sid       : + identificador de estación (cota superior; solo en años retenidos, porque en
              una estación nueva no existe)

Regímenes:
  temporal  : todas las estaciones, entrenamiento / validación / test por años (comun_dl.CORTES)
  estaciones: 5 grupos de estaciones; se entrena con los años de entrenamiento de las demás y
              se evalúa en los años de test de las retenidas. Cada estación gallega cae en un
              grupo distinto.

Métricas sobre el test principal (todas las horas con etiqueta salvo sensor muerto): acierto y
MCC agregados por red y media por estación.

    .venv/bin/python humedad_foliar/dl/contexto.py [--ampliadas] [--variantes base,ctx,sid]
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np

import comun_dl as c

GRUPOS = 5
PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=255, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=44, seed=0, verbose=-1)


def grupos_estaciones(E: dict, semilla: int = 0) -> dict[str, int]:
    rng = np.random.default_rng(semilla)
    fr = [s for s, e in E.items() if e.red == "francia"]
    ga = [s for s, e in E.items() if e.red == "galicia"]
    rng.shuffle(fr)
    g = {s: i % GRUPOS for i, s in enumerate(fr)}
    g.update({s: i for i, s in enumerate(ga)})
    # MeteoGalicia aparte, para no mover los grupos de Francia y Galicia; una estación a menos de
    # 5 km de una de FieldClimate (Rus, Inorde) va al grupo de esta, para que no se vean entre sí.
    mg = sorted(s for s, e in E.items() if e.red == "meteogalicia")
    np.random.default_rng(100 + semilla).shuffle(mg)
    for i, s in enumerate(mg):
        g[s] = i % GRUPOS
        for o in ga:
            a, b = E[s].meta, E[o].meta
            if 111 * np.hypot(a["lat"] - b["lat"], (a["lon"] - b["lon"]) * np.cos(np.radians(a["lat"]))) < 5:
                g[s] = g[o]
    return g


def construir(E: dict, ampliadas: bool):
    sids = list(E)
    ref = c.cuantiles_referencia(E)
    X, Xa, Xc, y, b, est, lim = [], [], [], [], [], [], []
    for i, (sid, e) in enumerate(E.items()):
        bl = e.bloque()
        m = (bl >= 0) & (bl <= 2) & e.evaluable
        Xe, nb = c.variables_tabulares(e, ampliadas)
        Xae, _ = c.variables_tabulares(e, ampliadas, hr=c.hr_armonizada(e, ref))
        Xce, nc = c.contexto_estacion(e)
        X.append(Xe[m]); Xa.append(Xae[m]); Xc.append(Xce[m]); y.append(e.lw[m] >= c.WET)
        b.append(bl[m]); est.append(np.full(m.sum(), i)); lim.append(e.limpia[m])
    return dict(X=np.concatenate(X), Xa=np.concatenate(Xa), Xc=np.concatenate(Xc), y=np.concatenate(y),
                b=np.concatenate(b), est=np.concatenate(est), lim=np.concatenate(lim),
                sids=sids, red=np.array([E[s].red for s in sids]), nombres=nb + nc)


def matriz(D, variante):
    if variante == "base":
        return D["X"], {}
    if variante == "ctx":
        return np.column_stack([D["X"], D["Xc"]]), {}
    if variante == "armon":
        return D["Xa"], {}
    if variante == "armon_ctx":
        return np.column_stack([D["Xa"], D["Xc"]]), {}
    if variante == "sid":
        XX = np.column_stack([D["X"], D["est"].astype(np.float32)])
        return XX, dict(categorical_feature=[XX.shape[1] - 1])
    raise ValueError(variante)


def ajustar(XX, kw, D, tr, va):
    dtr = lgb.Dataset(XX[tr], D["y"][tr], **kw)
    dva = lgb.Dataset(XX[va], D["y"][va], reference=dtr, **kw)
    m = lgb.train(PARAMS, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def resumen(D, p, te):
    y, est = D["y"], D["est"]
    out = {"por_estacion": {}}
    for i in np.unique(est[te]):
        m = te & (est == i)
        out["por_estacion"][D["sids"][i]] = c.metricas(y[m], p[m])
    for red in ("francia", "galicia"):
        idx = [i for i in np.unique(est[te]) if D["red"][i] == red]
        m = te & np.isin(est, idx)
        if m.any():
            out[red] = c.metricas(y[m], p[m])
            out[red]["acierto_medio_est"] = float(np.mean(
                [out["por_estacion"][D["sids"][i]]["acierto"] for i in idx]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ampliadas", action="store_true")
    ap.add_argument("--variantes", default="base,ctx,sid",
                    help="variantes en años retenidos; en estaciones se omite sid")
    args = ap.parse_args()
    variantes = args.variantes.split(",")
    E = c.cargar(("francia", "galicia"))
    D = construir(E, args.ampliadas)
    res = {}
    # --- años retenidos
    tr, va, te = (D["b"] == 0) & D["lim"], (D["b"] == 1) & D["lim"], D["b"] == 2
    for v in variantes:
        XX, kw = matriz(D, v)
        m = ajustar(XX, kw, D, tr, va)
        p = m.predict(XX[te], num_iteration=m.best_iteration) >= 0.5
        pp = np.zeros(len(D["y"]), bool); pp[te] = p
        res[f"temporal_{v}"] = resumen(D, pp, te)
        r = res[f"temporal_{v}"]
        print(f"temporal  {v:5s} FR={r['francia']['acierto']:.4f} (est {r['francia']['acierto_medio_est']:.4f}) "
              f"GA={r['galicia']['acierto']:.4f} mcc_GA={r['galicia']['mcc']:.4f} árboles={m.best_iteration}",
              flush=True)
    # --- estaciones retenidas
    g = grupos_estaciones(E)
    grupo = np.array([g[s] for s in D["sids"]])[D["est"]]
    for v in [v for v in variantes if v != "sid"]:
        XX, kw = matriz(D, v)
        pp = np.zeros(len(D["y"]), bool)
        te_total = np.zeros(len(D["y"]), bool)
        for k in range(GRUPOS):
            fuera = grupo == k
            m = ajustar(XX, kw, D, (D["b"] == 0) & D["lim"] & ~fuera, (D["b"] == 1) & D["lim"] & ~fuera)
            te = (D["b"] == 2) & fuera
            pp[te] = m.predict(XX[te], num_iteration=m.best_iteration) >= 0.5
            te_total |= te
            print(f"  grupo {k} hecho ({m.best_iteration} árboles)", flush=True)
        res[f"estaciones_{v}"] = r = resumen(D, pp, te_total)
        print(f"estaciones {v:5s} FR={r['francia']['acierto']:.4f} (est {r['francia']['acierto_medio_est']:.4f}) "
              f"GA={r['galicia']['acierto']:.4f} mcc_GA={r['galicia']['mcc']:.4f}", flush=True)
        for i, sid in enumerate(D["sids"]):
            if D["red"][i] == "galicia":
                print(f"    {E[sid].meta['nombre']}: {r['por_estacion'][sid]['acierto']:.4f}")
    nombre = ("contexto" + ("_ampl" if args.ampliadas else "")
              + ("" if args.variantes == "base,ctx,sid" else "_" + args.variantes.replace(",", "-"))
              + ".json")
    (c.RESULTADOS / nombre).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
