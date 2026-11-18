"""Balance de energía de una placa horizontal (el sensor de hoja) con la meteorología de la estación
y la radiación y el viento de ERA5-Land. Da tres canales físicos para secuencia.py --balance:

  bal_ts_td  temperatura de equilibrio de la placa menos el punto de rocío (°C): por debajo de 0
             condensa. La placa se enfría por radiación de onda larga mucho antes que el aire,
             que es justo lo que marca el inicio del rocío al anochecer.
  bal_le     flujo latente potencial de la superficie mojada (Penman, W/m²): negativo = rocío,
             positivo = secado.
  bal_agua   agua sobre la placa (mm) de un balance horario: rocío + lluvia - evaporación,
             acotada a la capacidad de la placa.

    .venv/bin/python humedad_foliar/dl/balance.py   # acierto del cubo físico solo, por red
"""
from __future__ import annotations

import numpy as np

import comun_dl as c
import era5

SIGMA = 5.670374e-8
EPS, ALBEDO = 0.95, 0.2
D_HOJA = 0.05        # dimensión característica de la placa (m)
F_VIENTO = 0.6       # viento a la altura del sensor (~1 m) respecto al de 10 m
CAPACIDAD = 0.3      # mm de agua que retiene la placa
LAMBDA = 2.45e6      # J/kg
RHO_CP = 1200.0      # J m⁻³ K⁻¹
GAMMA = 0.066        # kPa/K
CANALES = ["bal_ts_td", "bal_le", "bal_agua"]


def _es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))  # kPa


def canales(e: c.Estacion) -> np.ndarray:
    X5 = era5.cargar(e.sid)
    t = e.t.astype(float)
    t = np.where(np.isnan(t), X5[:, 0], t)  # sin temperatura de la estación, la de ERA5
    hr = np.clip(e.hr.astype(float), 1, 100)
    ea = _es(t) * hr / 100
    ea = np.where(np.isnan(ea), _es(X5[:, 0] - X5[:, 1]), ea)
    rs, rl = X5[:, 2].astype(float), X5[:, 3].astype(float)
    lluvia = e.lluvia.astype(float)
    lluvia = np.where(np.isnan(lluvia), X5[:, 6], lluvia)
    return placa(t, ea, rs, rl, X5[:, 5].astype(float), lluvia)


def onda_larga(t, ea, nubes):
    """Onda larga incidente (W/m²) sin medirla: cielo despejado de Brutsaert (1975) y nubosidad
    (fracción 0-1) según Crawford y Duchon (1999)."""
    e_cd = 1.24 * (10 * ea / (t + 273.15)) ** (1 / 7)
    e_c = nubes + (1 - nubes) * e_cd
    return e_c * SIGMA * (t + 273.15) ** 4


def placa(t, ea, rs, rl, u10, lluvia) -> np.ndarray:
    """Canales bal_ts_td, bal_le y bal_agua a partir de temperatura (°C), presión de vapor (kPa),
    radiación solar e infrarroja incidentes (W/m²), viento a 10 m (m/s) y lluvia (mm/h)."""
    td = 237.3 * np.log(ea / 0.6108) / (17.27 - np.log(ea / 0.6108))
    u = np.maximum(F_VIENTO * u10, 0.2)
    tk = t + 273.15
    rn = (1 - ALBEDO) * rs + EPS * rl - EPS * SIGMA * tk ** 4  # neta isoterma
    # conductancia de capa límite para calor (m/s), placa con dos caras (Campbell y Norman)
    g_h = 2 * 1.4 * 0.135 * np.sqrt(u / D_HOJA) * 0.0224 * tk / 273.15
    g_r = 4 * EPS * SIGMA * tk ** 3 / RHO_CP  # conductancia radiativa (m/s)
    ts = t + rn / (RHO_CP * (g_h + g_r))
    delta = 4098 * _es(t) / (t + 237.3) ** 2
    le = (delta * rn + RHO_CP * (_es(t) - ea) * (g_h + g_r)) / (delta + GAMMA * (g_h + g_r) / g_h)
    agua = np.zeros(len(t))
    w = 0.0
    for i in range(len(t)):
        if not np.isnan(le[i]):
            w = min(CAPACIDAD, max(0.0, w - le[i] * 3600 / LAMBDA + (lluvia[i] if lluvia[i] > 0 else 0)))
        agua[i] = w
    return np.column_stack([ts - td, le, agua]).astype(np.float32)


def main() -> None:
    E = c.cargar(("francia", "galicia", "ultramar"))
    for red in ("francia", "galicia", "ultramar"):
        acc = {k: [0, 0] for k in ("agua>0.01", "ts<td", "hr>=90")}
        for sid, e in E.items():
            if e.red != red:
                continue
            X = canales(e)
            m = e.evaluable & (e.bloque() == 2)
            y = e.lw[m] >= c.WET
            for k, q in (("agua>0.01", X[m, 2] > 0.01), ("ts<td", X[m, 0] < 0), ("hr>=90", e.hr[m] >= 90)):
                acc[k][0] += int((q == y).sum()); acc[k][1] += len(y)
        print(red, "  ".join(f"{k} {a / max(n, 1):.4f}" for k, (a, n) in acc.items()), flush=True)


if __name__ == "__main__":
    main()
