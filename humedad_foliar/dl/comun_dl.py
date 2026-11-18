"""Piezas comunes del artículo de aprendizaje profundo: carga, fiabilidad del sensor, partición
temporal y variables.

Fiabilidad del sensor (bits que se suman a `qc` de datos_dl.py, calculados por día con una
ventana centrada de VENTANA_DIAS):
  16 insensible : P(mojada | lluvia >= LLUVIA_MIN mm) < P_LLUVIA_MIN en una ventana de
                  VENTANA_LLUVIA días con al menos N_LLUVIA_MIN horas de lluvia. Con lluvia la
                  hoja tiene que estar mojada (mediana francesa 0,91 en los años buenos, 0,66 en
                  2012-2017). No depende del higrómetro, a diferencia de un criterio con HR >= 95:
                  los higrómetros gallegos marcan HR >= 95 % entre el 44 y el 69 % de las horas
                  (Francia, 21 %) y ese criterio confundía higrómetro saturado con sensor malo.
  32 fantasma   : P(mojada | HR < 80 % y sin lluvia) > P_SECO_MAX, con al menos N_SECO_MIN horas.
  64 constante  : la etiqueta no cambia en toda la ventana (sensor muerto o registrador vacío).

Partición temporal, con corte común dentro de cada red (las redes están a más de 800 km, sin
fuga meteorológica entre ellas):
  francia / ultramar : entrenamiento <= 2019, validación 2020-2021, test 2022-2024
  galicia            : entrenamiento <= 2022, validación 2023, test 2024-2025, final 2026
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
RESULTADOS = HERE.parents[0] / "resultados" / "dl"

WET = 0.5
VENTANA_DIAS = 31
LLUVIA_MIN, P_LLUVIA_MIN, N_LLUVIA_MIN, VENTANA_LLUVIA = 0.5, 0.6, 12, 61
P_SECO_MAX, N_SECO_MIN = 0.3, 100

CORTES = {  # red: (último año de entrenamiento, último de validación, último de test)
    "francia": (2019, 2021, 2024),
    "ultramar": (2019, 2021, 2024),
    "galicia": (2022, 2023, 2025),
    "meteogalicia": (2025, 2025, 2026),  # humedad foliar abierta desde 2024 (meteogalicia.py)
}
# Años de validación que sustituyen al tramo de CORTES (vacío salvo que se pida con --val). Con
# CORTES (2023, 2023, 2024) y VALIDACION {2022}: entrenamiento 2017-2021 y 2023, test 2024, para
# que el modelo vea AROME (desde noviembre de 2022) en el entrenamiento.
VALIDACION: dict[str, tuple] = {}
# Año de test fuera del orden temporal (validación cruzada por años): ese año es test y los demás
# entrenamiento, p. ej. {"meteogalicia": 2024} entrena con 2025-2026 y prueba 2024.
TEST: dict[str, int] = {}


class Estacion:
    def __init__(self, sid: str, meta: dict, d):
        self.sid, self.meta, self.red = sid, meta, meta["red"]
        self.hora = d["hora"]
        for k in ("t", "hr", "lluvia", "viento", "rg", "lw"):
            setattr(self, k, d[k])
        self.anio = self.hora.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
        self.qc = d["qc"] | fiabilidad(self)

    @property
    def etiquetada(self) -> np.ndarray:
        return ~np.isnan(self.lw)

    @property
    def limpia(self) -> np.ndarray:
        """Con etiqueta y sin ninguna marca de calidad: lo que se usa para entrenar."""
        return self.etiquetada & (self.qc == 0)

    @property
    def evaluable(self) -> np.ndarray:
        """Con etiqueta, salvo el sensor muerto (bit 64). Es el conjunto de test principal: las
        demás marcas usan la HR, y quitar esas horas del test eliminaría justo los casos
        difíciles (aire saturado con la hoja seca) y favorecería a los modelos de HR."""
        return self.etiquetada & ((self.qc & 64) == 0)

    def bloque(self) -> np.ndarray:
        """0 entrenamiento, 1 validación, 2 test, 3 final (Galicia 2026), -1 fuera."""
        e, v, t = CORTES[self.red]
        b = np.full(len(self.hora), -1, dtype=np.int8)
        b[self.anio <= e] = 0
        b[(self.anio > e) & (self.anio <= v)] = 1
        b[(self.anio > v) & (self.anio <= t)] = 2
        b[self.anio > t] = 3
        if self.red in TEST:
            b[:] = 0
            b[self.anio == TEST[self.red]] = 2
        for a in VALIDACION.get(self.red, ()):  # validación fuera del orden temporal
            b[self.anio == a] = 1
        return b


def _ventana(x: np.ndarray, dias: int = VENTANA_DIAS) -> np.ndarray:
    k = np.ones(dias)
    return np.convolve(x, k, mode="same")


def fiabilidad(e) -> np.ndarray:
    dia = (e.hora // 24) - e.hora[0] // 24
    n = int(dia[-1]) + 1
    lab = ~np.isnan(e.lw)
    wet = lab & (e.lw >= WET)
    llu = lab & (e.lluvia >= LLUVIA_MIN)
    seco = lab & (e.hr < 80) & ~(e.lluvia > 0)
    suma = lambda m: _ventana(np.bincount(dia, weights=m.astype(float), minlength=n))  # noqa: E731
    suma_ll = lambda m: _ventana(np.bincount(dia, weights=m.astype(float), minlength=n),  # noqa: E731
                                 VENTANA_LLUVIA)
    n_llu, w_llu = suma_ll(llu), suma_ll(llu & wet)
    n_seco, w_seco = suma(seco), suma(seco & wet)
    n_lab, w_lab = suma(lab), suma(wet)
    # Constante: ninguna hora mojada o todas mojadas, y además sin valores intermedios.
    inter = suma(lab & (e.lw > 0) & (e.lw < 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        insens = (n_llu >= N_LLUVIA_MIN) & (w_llu / n_llu < P_LLUVIA_MIN)
        fantasma = (n_seco >= N_SECO_MIN) & (w_seco / n_seco > P_SECO_MAX)
    constante = (n_lab >= 24 * 7) & (inter == 0) & ((w_lab == 0) | (w_lab == n_lab))
    bits = (insens * 16 + fantasma * 32 + constante * 64).astype(np.uint8)
    return bits[dia]


def cargar(redes=("francia", "galicia")) -> dict[str, Estacion]:
    meta = json.loads((CACHE / "estaciones.json").read_text())
    out = {}
    for sid, m in meta.items():
        if m["red"] in redes and m["horas_etiquetadas"] > 0:
            out[sid] = Estacion(sid, m, np.load(CACHE / f"{sid}.npz"))
    return out


# ---------------------------------------------------------------- variables

def punto_rocio(t, hr):
    a, b = 17.62, 243.12
    g = np.log(np.clip(hr, 1, 100) / 100) + a * t / (b + t)
    return b * g / (a - g)


def elevacion_solar(hora: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Seno de la elevación solar a mitad de la hora (UTC), fórmula de Cooper."""
    dias = (hora // 24).astype(float)
    doy = (dias - np.floor((dias + 0.5) / 365.2425) * 365.2425)  # aproximado, basta aquí
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    hsol = (hora % 24) + 0.5 + lon / 15.0
    ang = np.radians(15.0 * (hsol - 12.0))
    la = np.radians(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ang)


def _desplazar(x: np.ndarray, k: int) -> np.ndarray:
    y = np.full_like(x, np.nan)
    y[k:] = x[:-k]
    return y


def _suma_movil(x: np.ndarray, k: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0))])
    y = np.full(len(x), np.nan, dtype=np.float32)
    y[k - 1:] = c[k:] - c[:-k]
    return y


def _horas_desde(cond: np.ndarray) -> np.ndarray:
    out = np.empty(len(cond), dtype=np.float32)
    ult = -10_000
    for i, c in enumerate(cond):
        if c:
            ult = i
        out[i] = min(i - ult, 240)
    return out


VARS_COMUNES = ["t", "hr", "lluvia"]
VARS_AMPLIADAS = ["t", "hr", "lluvia", "viento", "rg"]


def variables_tabulares(e: Estacion, ampliadas: bool = False,
                        hr: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """Matriz de variables con retardos para los árboles (NaN donde falte). `hr` sustituye a la
    humedad medida (p. ej. la armonizada) y todo lo derivado se recalcula con ella."""
    t, ll = e.t.astype(float), e.lluvia.astype(float)
    hr = e.hr.astype(float) if hr is None else hr.astype(float)
    td = punto_rocio(t, hr)
    dpd = t - td
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    vpd = es * (1 - np.clip(hr, 0, 100) / 100)
    sol = elevacion_solar(e.hora, e.meta["lat"], e.meta["lon"])
    doy = 2 * np.pi * ((e.hora // 24) % 365.2425) / 365.2425
    cols = {"t": t, "hr": hr, "lluvia": ll, "td": td, "dpd": dpd, "vpd": vpd, "sol": sol,
            "doy_s": np.sin(doy), "doy_c": np.cos(doy)}
    if ampliadas:
        cols["viento"] = e.viento.astype(float)
        cols["rg"] = e.rg.astype(float)
    for k in (1, 2, 3, 6, 12, 24):
        for v in ("t", "hr", "dpd"):
            cols[f"{v}_l{k}"] = _desplazar(cols[v], k)
        cols[f"sol_l{k}"] = _desplazar(sol, k) if k <= 3 else None
    cols = {k: v for k, v in cols.items() if v is not None}
    cols["dhr1"] = hr - cols["hr_l1"]
    cols["dt1"] = t - cols["t_l1"]
    for k in (3, 6, 12, 24):
        cols[f"lluvia_s{k}"] = _suma_movil(ll, k)
    cols["h_desde_lluvia"] = _horas_desde(ll > 0)
    cols["h_desde_sat"] = _horas_desde(hr >= 95)
    nombres = list(cols)
    X = np.column_stack([np.asarray(cols[k], dtype=np.float32) for k in nombres])
    return X, nombres


# ---------------------------------------------------------------- contexto de estación

DIAS_CONTEXTO = 90


def contexto_estacion(e: Estacion, dias: int = DIAS_CONTEXTO) -> tuple[np.ndarray, list[str]]:
    """Perfil de la estación SIN etiquetas de mojadura: estadísticos de su propia meteorología
    en los `dias` días anteriores (causal: termina el día anterior). Describe cómo "ve" la
    humedad ese instrumento (cuánto tiempo pasa saturado, qué HR marca mientras llueve, cuánto
    baja por la tarde), que es lo que separa a los higrómetros gallegos de los franceses. Se
    puede calcular en cualquier estación, tenga o no sensor de mojadura."""
    dia = (e.hora // 24) - e.hora[0] // 24
    n = int(dia[-1]) + 1
    hr = e.hr.astype(float)
    ok = ~np.isnan(hr)
    llu = ok & (e.lluvia >= 0.5)
    t = e.t.astype(float)
    dpd = t - punto_rocio(t, hr)

    def diario(v, m):
        return (np.bincount(dia, weights=np.where(m, v, 0.0), minlength=n),
                np.bincount(dia, weights=m.astype(float), minlength=n))

    def maxmin(v, fn, ini):
        out = np.full(n, ini)
        getattr(fn, "at")(out, dia[ok], v[ok])
        return out, np.isfinite(out) & (out != ini)

    sumas = {
        "f_hr95": diario((hr >= 95).astype(float), ok),
        "f_hr99": diario((hr >= 99).astype(float), ok),
        "hr_media": diario(hr, ok),
        "hr2_media": diario(hr ** 2, ok),
        "hr_lluvia": diario(hr, llu),
        "f_lluvia": diario(llu.astype(float), ok),
        "t_media": diario(t, ok & ~np.isnan(t)),
        "dpd_media": diario(dpd, ok & ~np.isnan(dpd)),
    }
    mx, mmx = maxmin(hr, np.maximum, -np.inf)
    mn, mmn = maxmin(hr, np.minimum, np.inf)
    sumas["hr_max_dia"] = (np.where(mmx, mx, 0.0), mmx.astype(float))
    sumas["hr_min_dia"] = (np.where(mmn, mn, 0.0), mmn.astype(float))

    def ventana_pasada(x):
        c = np.concatenate([[0.0], np.cumsum(x)])
        idx = np.arange(n)
        a = np.clip(idx - dias, 0, None)
        return c[idx] - c[a]  # días [d - dias, d - 1]

    cols = {}
    for k, (s, m) in sumas.items():
        S, M = ventana_pasada(s), ventana_pasada(m)
        minimo = 24 * 20 if k not in ("hr_max_dia", "hr_min_dia", "hr_lluvia") else 10
        with np.errstate(invalid="ignore", divide="ignore"):
            cols[k] = np.where(M >= minimo, S / M, np.nan)
    cols["hr_desv"] = np.sqrt(np.clip(cols.pop("hr2_media") - cols["hr_media"] ** 2, 0, None))
    nombres = [f"ctx_{k}" for k in cols]
    X = np.column_stack([cols[k][dia] for k in cols]).astype(np.float32)
    return X, nombres


# ---------------------------------------------------------------- armonización de la HR

CUANTILES = np.linspace(0, 1, 201)


def cuantiles_referencia(E: dict) -> np.ndarray:
    """Distribución de la HR de la red francesa en su bloque de entrenamiento."""
    v = np.concatenate([e.hr[(e.bloque() == 0) & ~np.isnan(e.hr)] for e in E.values()
                        if e.red == "francia"])
    return np.quantile(v, CUANTILES)


def hr_armonizada(e: Estacion, ref: np.ndarray) -> np.ndarray:
    """Mapeo de cuantiles de la HR de la estación a la distribución de referencia, ajustado con
    la meteorología de su bloque de entrenamiento (sin etiquetas; en una estación nueva bastaría
    con su primer año de datos). Con valores repetidos (HR = 100 % muchas horas) se toma el
    cuantil medio del empate, para no mandar todo el empate al extremo."""
    m = (e.bloque() == 0) & ~np.isnan(e.hr)
    if m.sum() < 24 * 180:
        m = ~np.isnan(e.hr)
    propios = np.sort(e.hr[m].astype(float))
    x = e.hr.astype(float)
    ok = ~np.isnan(x)
    izq = np.searchsorted(propios, x[ok], side="left")
    der = np.searchsorted(propios, x[ok], side="right")
    q = (izq + der) / 2 / len(propios)
    out = np.full_like(x, np.nan)
    out[ok] = np.interp(q, CUANTILES, ref)
    return out


# ---------------------------------------------------------------- métricas

def metricas(y: np.ndarray, p: np.ndarray) -> dict:
    """y, p binarios (bool)."""
    tp = float((y & p).sum()); tn = float((~y & ~p).sum())
    fp = float((~y & p).sum()); fn = float((y & ~p).sum())
    n = tp + tn + fp + fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": int(n),
        "acierto": (tp + tn) / n,
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "frac_real": (tp + fn) / n,
        "frac_pred": (tp + fp) / n,
    }
