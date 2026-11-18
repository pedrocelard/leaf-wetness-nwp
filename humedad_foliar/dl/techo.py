"""Techo entre sensores: ¿cuánto coinciden dos sensores reales cercanos en las mismas horas?

Para cada par de estaciones francesas a menos de DIST_MAX km, acierto mojada/seca de un sensor
tomado como "predicción" del otro, en las horas que ambos tienen limpias, en los años de test
(2022-2024) y en todos los años. Es la referencia de lo alcanzable: un estimador de la mojadura
de un sitio no debería esperar coincidir con su sensor más de lo que coincide el sensor de al
lado. Se compara con el acierto del modelo en esas mismas estaciones (si se pasa un fichero de
probabilidades de secuencia.py).

    .venv/bin/python humedad_foliar/dl/techo.py [resultados/dl/secuencia/<modelo>_prob.npy]
    .venv/bin/python humedad_foliar/dl/techo.py --zona <prob.npy> ...   # por distancia al cambio
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import comun_dl as c

DIST_MAX = 50.0


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def main() -> None:
    E = c.cargar(("francia",))
    sids = list(E)
    filas = []
    for i, a in enumerate(sids):
        for b in sids[i + 1:]:
            ea, eb = E[a], E[b]
            d = km(ea.meta, eb.meta)
            if d > DIST_MAX:
                continue
            h0, h1 = max(ea.hora[0], eb.hora[0]), min(ea.hora[-1], eb.hora[-1])
            if h1 <= h0:
                continue
            ia = slice(h0 - ea.hora[0], h1 - ea.hora[0] + 1)
            ib = slice(h0 - eb.hora[0], h1 - eb.hora[0] + 1)
            m = ea.limpia[ia] & eb.limpia[ib]
            wa, wb = ea.lw[ia] >= c.WET, eb.lw[ib] >= c.WET
            anio = ea.anio[ia]
            for conj, sel in (("todos", m), ("test", m & (anio >= 2022))):
                if sel.sum() < 2000:
                    continue
                r = c.metricas(wa[sel], wb[sel])
                filas.append({"a": a, "b": b, "km": round(d, 1),
                              "desnivel": abs((ea.meta["alt"] or 0) - (eb.meta["alt"] or 0)),
                              "conjunto": conj, **r})
    for conj in ("todos", "test"):
        f = [x for x in filas if x["conjunto"] == conj]
        print(f"\n{conj}: {len(f)} pares a menos de {DIST_MAX:.0f} km")
        for lim in (25, 50):
            g = [x for x in f if x["km"] <= lim]
            if g:
                ac = np.array([x["acierto"] for x in g])
                print(f"  <= {lim} km: {len(g)} pares, acierto medio {ac.mean():.4f} "
                      f"(mediana {np.median(ac):.4f}, rango {ac.min():.3f}-{ac.max():.3f}), "
                      f"MCC medio {np.mean([x['mcc'] for x in g]):.4f}")
        for x in sorted(f, key=lambda x: x["km"])[:10]:
            print(f"    {x['a']}-{x['b']} {x['km']:5.1f} km Δalt {x['desnivel']:4.0f} m "
                  f"acierto {x['acierto']:.4f} mcc {x['mcc']:.3f} n={x['n']}")
    (c.RESULTADOS / "techo.json").write_text(json.dumps(filas, indent=1))




def comparar_con_modelo(fichero_prob: str) -> None:
    """Acierto del modelo en las mismas horas que cada par (las limpias de ambos, test)."""
    E = c.cargar(("francia", "galicia", "ultramar"))  # mismo orden que secuencia.Datos
    off, o = {}, 0
    for sid, e in E.items():
        off[sid] = o
        o += len(e.hora)
    p = np.load(fichero_prob)
    assert len(p) == o, "las probabilidades no corresponden a este conjunto"
    filas = json.loads((c.RESULTADOS / "techo.json").read_text())
    res = []
    for x in filas:
        if x["conjunto"] != "test" or x["km"] > 25:
            continue
        ea, eb = E[x["a"]], E[x["b"]]
        h0, h1 = max(ea.hora[0], eb.hora[0]), min(ea.hora[-1], eb.hora[-1])
        ia = slice(h0 - ea.hora[0], h1 - ea.hora[0] + 1)
        ib = slice(h0 - eb.hora[0], h1 - eb.hora[0] + 1)
        m = ea.limpia[ia] & eb.limpia[ib] & (ea.anio[ia] >= 2022)
        acc = []
        for e, sl in ((ea, ia), (eb, ib)):
            pe = p[off[e.sid]:off[e.sid] + len(e.hora)][sl]
            acc.append(c.metricas((e.lw[sl] >= c.WET)[m], (pe >= 0.5)[m])["acierto"])
        res.append((x["km"], x["acierto"], float(np.mean(acc))))
        print(f"  {x['a']}-{x['b']} {x['km']:5.1f} km  sensor vecino {x['acierto']:.4f}  "
              f"modelo {np.mean(acc):.4f}")
    r = np.array(res)
    print(f"media: sensor vecino {r[:, 1].mean():.4f}  modelo {r[:, 2].mean():.4f}  "
          f"(el modelo gana en {(r[:, 2] > r[:, 1]).sum()} de {len(r)} pares)")


TRAMOS = [("0 h (hora del cambio)", 0, 0), ("1 h", 1, 1), ("2 h", 2, 2), ("3-6 h", 3, 6),
          ("7-12 h", 7, 12), ("> 12 h", 13, 10 ** 9)]


def distancia_cambio(y: np.ndarray) -> np.ndarray:
    """Horas hasta el cambio seco/mojado más cercano de la etiqueta (0 = hora junto al cambio)."""
    t = np.flatnonzero(np.diff(y.astype(np.int8)) != 0) + 0.5
    idx = np.arange(len(y))
    if not len(t):
        return np.full(len(y), 10 ** 9)
    k = np.searchsorted(t, idx)
    return (np.minimum(np.abs(idx - t[np.clip(k - 1, 0, len(t) - 1)]),
                       np.abs(idx - t[np.clip(k, 0, len(t) - 1)])) - 0.5).astype(int)


def zona_cambio(ficheros: list[str], km_max: float = 25.0) -> None:
    """Sensor vecino frente al modelo, por distancia al cambio de la etiqueta de la estación de
    referencia y en las horas parciales. Cada par cuenta en los dos sentidos (cada sensor es la
    referencia del otro). Horas limpias de ambos sensores en los años de test."""
    E = c.cargar(("francia", "galicia", "ultramar"))
    off, o = {}, 0
    for sid, e in E.items():
        off[sid] = o
        o += len(e.hora)
    ps = {Path(f).name.replace("_prob.npy", ""): np.load(f) for f in ficheros}
    filas = [x for x in json.loads((c.RESULTADOS / "techo.json").read_text())
             if x["conjunto"] == "test" and x["km"] <= km_max]
    acum = {k: {n: [0, 0] for n in ["vecino", *ps]} for k in [t[0] for t in TRAMOS] + ["parciales", "total"]}
    for x in filas:
        for ref, otro in ((x["a"], x["b"]), (x["b"], x["a"])):
            er, eo = E[ref], E[otro]
            h0, h1 = max(er.hora[0], eo.hora[0]), min(er.hora[-1], eo.hora[-1])
            ir = slice(h0 - er.hora[0], h1 - er.hora[0] + 1)
            io = slice(h0 - eo.hora[0], h1 - eo.hora[0] + 1)
            y = np.nan_to_num(er.lw[ir], nan=0.0)
            yb = y >= c.WET
            d = distancia_cambio(yb)
            m = er.limpia[ir] & eo.limpia[io] & (er.anio[ir] >= 2022)
            preds = {"vecino": eo.lw[io] >= c.WET}
            for n, p in ps.items():
                preds[n] = p[off[ref]:off[ref] + len(er.hora)][ir] >= 0.5
            sel = {"total": m, "parciales": m & (y > 0.05) & (y < 0.95)}
            for nom, a, b in TRAMOS:
                sel[nom] = m & (d >= a) & (d <= b)
            for k, sm in sel.items():
                for n, q in preds.items():
                    acum[k][n][0] += int((q[sm] == yb[sm]).sum())
                    acum[k][n][1] += int(sm.sum())
    print(f"{len(filas)} pares a <= {km_max:.0f} km, en los dos sentidos; acierto (%) por zona")
    print(f"{'zona':22s} {'horas':>8s} " + " ".join(f"{n[:28]:>28s}" for n in ["vecino", *ps]))
    tot = acum["total"]["vecino"][1]
    for k, v in acum.items():
        n_h = v["vecino"][1]
        print(f"{k:22s} {100 * n_h / tot:7.1f}% " + " ".join(
            f"{100 * a / max(b, 1):28.1f}" for a, b in v.values()))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if len(sys.argv) > 2 and sys.argv[1] == "--zona":
        zona_cambio(sys.argv[2:])
    elif len(sys.argv) > 1:
        comparar_con_modelo(sys.argv[1])
    else:
        main()
