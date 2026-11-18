"""Fallos sintéticos de sensores de humedad foliar, para medir la detección de sensores averiados.

Cada estación elegida (fracción FRAC de las de la red) recibe UN fallo en un periodo al azar
dentro de los años indicados. Tipos (episodio = racha seguida de horas con lw > 0):
  insensible    cada episodio se pierde (lw = 0) con probabilidad q (sensor que deja de detectar
                el rocío ligero, como la degradación real de AgroClim).
  deriva        como insensible, con q creciendo linealmente de 0 a q_max a lo largo del fallo.
  umbral        cada episodio pierde k horas al principio y k al final (placa sucia).
  secado_lento  cada episodio se alarga k horas (la placa retiene agua).
  fantasma      horas secas pasan a mojadas en bloques de 3 h, con una tasa p de horas secas.
  pegado_seco   lw = 0 en todo el periodo.
  pegado_mojado lw = 1 en todo el periodo.
Las horas sin dato siguen sin dato. Tras inyectar se recalculan las marcas de calidad que
dependen de la etiqueta (bits 16, 32 y 64), como haría la red con datos reales.

La misma semilla da siempre los mismos fallos (las líneas base los regeneran con inyectar()).
"""
from __future__ import annotations

import numpy as np

import comun_dl as c

TIPOS = ("insensible", "deriva", "umbral", "secado_lento", "fantasma", "pegado_seco", "pegado_mojado")
MAGNITUDES = {
    "insensible": (0.1, 0.2, 0.3, 0.5),
    "deriva": (0.3, 0.6),
    "umbral": (1, 2, 3),
    "secado_lento": (1, 2, 3),
    "fantasma": (0.05, 0.1, 0.2),
    "pegado_seco": (1,),
    "pegado_mojado": (1,),
}
DURACION_DIAS = {"pegado_seco": (15, 90), "pegado_mojado": (7, 45)}  # el resto, 60-365
FRAC = 0.4


def _episodios(lw: np.ndarray, a: int, z: int):
    """Inicio y fin (exclusivo) de cada racha con lw > 0 que empieza dentro de [a, z)."""
    m = np.nan_to_num(lw[a:z], nan=0.0) > 0
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1) + a, np.flatnonzero(d == -1) + a


def aplicar(lw: np.ndarray, tipo: str, mag, a: int, z: int, rng: np.random.Generator) -> np.ndarray:
    lw = lw.copy()
    hay = ~np.isnan(lw)
    if tipo in ("insensible", "deriva"):
        for i, f in zip(*_episodios(lw, a, z)):
            q = mag if tipo == "insensible" else mag * (i - a) / max(z - a, 1)
            if rng.random() < q:
                lw[i:f] = 0.0
    elif tipo == "umbral":
        for i, f in zip(*_episodios(lw, a, z)):
            lw[i:min(i + mag, f)] = 0.0
            lw[max(f - mag, i):f] = 0.0
    elif tipo == "secado_lento":
        for _, f in zip(*_episodios(lw, a, z)):
            g = min(f + mag, len(lw))
            lw[f:g] = 1.0
    elif tipo == "fantasma":
        seco = np.flatnonzero(np.nan_to_num(lw[a:z], nan=1.0) == 0) + a
        ini = seco[rng.random(len(seco)) < mag / 3]
        for i in ini:
            lw[i:min(i + 3, z)] = 1.0
    elif tipo == "pegado_seco":
        lw[a:z] = 0.0
    elif tipo == "pegado_mojado":
        lw[a:z] = 1.0
    lw[~hay] = np.nan
    return lw


def inyectar(E: dict, semilla: int, anios=(2019, 2024), redes=("francia",), frac: float = FRAC) -> list[dict]:
    """Modifica E en el sitio (lw y qc) y devuelve la lista de fallos."""
    rng = np.random.default_rng(10_000 + semilla)
    fallos = []
    for sid in sorted(E):
        e = E[sid]
        if e.red not in redes or rng.random() >= frac:
            continue
        cand = np.flatnonzero((e.anio >= anios[0]) & (e.anio <= anios[1]) & e.etiquetada
                              & (e.hora % 24 == 0))
        if len(cand) < 400:
            continue
        tipo = TIPOS[rng.integers(len(TIPOS))]
        mag = MAGNITUDES[tipo][rng.integers(len(MAGNITUDES[tipo]))]
        d0, d1 = DURACION_DIAS.get(tipo, (60, 365))
        dur = int(rng.integers(d0, d1 + 1)) * 24
        a = int(cand[rng.integers(len(cand))])
        z = min(a + dur, len(e.hora))
        antes = e.lw.copy()
        e.lw = aplicar(e.lw, tipo, mag, a, z, rng)
        cambio = (np.nan_to_num(antes) >= c.WET) != (np.nan_to_num(e.lw) >= c.WET)
        fallos.append({"sid": sid, "tipo": tipo, "mag": float(mag), "ini": int(e.hora[a]), "fin": int(e.hora[z - 1]) + 1,
                       "horas_cambiadas": int(cambio.sum())})
        e.qc = recalcular_qc(e)
    return fallos


def recalcular_qc(e) -> np.ndarray:
    """Marcas de calidad que dependen de la etiqueta, recalculadas tras el fallo: detectores de la
    app (bits 1, 2 y 4; el 8 es del higrómetro y no cambia) y fiabilidad (16, 32 y 64)."""
    from datos_dl import _qc
    app = _qc(e.hora, {"lw": e.lw, "t": e.t, "hr": e.hr, "lluvia": e.lluvia})
    return (e.qc & np.uint8(8)) | (app & np.uint8(7)) | c.fiabilidad(e)
