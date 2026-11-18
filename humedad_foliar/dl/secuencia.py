"""Marco común para los modelos de secuencia (GRU, LSTM, TCN, Transformer) sobre la partición
del artículo.

Entradas por hora (normalizadas con las medias y desviaciones del bloque de entrenamiento;
NaN -> 0 más un canal indicador de hueco): T, HR, log1p(lluvia), Td, T-Td, VPD, seno de la
elevación solar, día del año (seno, coseno) y, en la variante ampliada, viento y radiación.

Entrenamiento: ventanas de VENTANA horas tomadas al azar del bloque de entrenamiento; la pérdida
es la entropía cruzada binaria contra la etiqueta SUAVE (fracción de la hora mojada) en las
horas limpias de la ventana, salvo las CALENTAMIENTO primeras (sin historia suficiente).
Las etiquetas nunca son entrada: en validación y test se puede usar la meteorología previa,
aunque caiga en años de entrenamiento.

Causal por defecto (solo horas pasadas y la actual, como los árboles con retardos).

Perfil de estación (comun_dl.contexto_estacion), con --contexto:
  canal (por defecto): columnas de entrada más, junto a la meteorología.
  --film             : modula la red (FiLM, Perez et al. 2018): un MLP del perfil da escala y
                       desplazamiento de la proyección de entrada y del estado oculto. Empieza
                       como la red sin perfil (última capa a cero).
  --acotar           : cada rasgo del perfil pasa a su rango percentil en el entrenamiento
                       (0-1). Un perfil fuera del rango visto (los higrómetros gallegos) queda en
                       el borde en vez de extrapolar, como en los árboles.
--armonizar: HR horaria por mapeo de cuantiles a la distribución francesa (comun_dl.hr_armonizada,
             sin etiquetas). El perfil se sigue calculando con la HR original.
--dos-hr   : HR original Y armonizada (con su Td, T-Td y VPD) como canales: la red decide, con
             ayuda del perfil, de cuál fiarse en cada estación.
--aumentar K: K copias de cada estación francesa de entrenamiento con la HR deformada por un
             sesgo de higrómetro simulado (sesgar_hr: desplazamiento, compresión hacia la
             saturación y saturación prematura, como los higrómetros gallegos). Perfil y HR
             armonizada se recalculan con la HR deformada; la etiqueta es la real. Las copias solo
             se usan para entrenar y la mitad de cada lote sale de ellas.

Salida estructurada (zona de cambio seco/mojado), sobre la GRU:
  --crf : capa de estados seco/mojado (CRF lineal) con transiciones que dependen de la hora
          (las da la GRU). La predicción causal es la marginal filtrada p(estado_t | x_1..t); se
          entrena con la entropía cruzada de esa marginal más la verosimilitud de la secuencia
          de etiquetas, en la que las horas parciales (0.05 < lw < 0.95) y sin etiqueta limpia
          se marginalizan en vez de forzarse.
  --aux : cabezas auxiliares de inicio y fin de la mojadura (¿cambia el estado en esta hora?).

--era5: canales de ERA5-Land en el punto de la estación (era5.CANALES: T, T-Td, radiación solar,
        onda larga descendente y neta, viento, lluvia, T de superficie - T aire). Iguales para
        todas las estaciones, tengan o no piranómetro o anemómetro.

Cambios del modelo (sobre la GRU):
  --ruido-sensor L : capa de error del sensor por estación y año (falsos mojados a, falsos secos
                     b); la pérdida es contra a + (1 - a - b) p y se predice con p. L pesa el a
                     priori de sensor bueno. Guarda las tasas en <nombre>_ruido.npy.
  --apagar P       : apaga al azar sensores (lluvia, viento, radiación) en entrenamiento.
  --decaimiento    : último valor conocido y tiempo desde él de cada sensor (tipo GRU-D).
  --ema D          : selecciona y guarda la media móvil de los pesos.
  --oculto, --dropout : tamaño del estado y dropout entre capas.
  --preentrenar N  : N épocas autosupervisadas (reconstruir la meteorología oculta) con todas las
                     horas de entrenamiento, también sin etiqueta.
  --aux-met W      : tarea auxiliar, T y HR de la hora siguiente.

Parcela sin estación (--nwp), además de --arome y --terreno:
  --viento         : componentes u, v del viento (dirección de IFS y, con --arome, de AROME)
  --parche ESC     : parches de terreno de parche.py (ESC en km, p. ej. 9 o 1-3-9-27) por una red
                     convolucional; su vector entra en cada hora de la GRU (GRUParche)
  --parche-pre     : codificador preentrenado con la climatología AROME (parche.py preentrenar)
  --congelar       : codificador fijo (solo con --parche-pre)
  --parche-drop P  : al entrenar, el vector del terreno se anula entero con probabilidad P

    .venv/bin/python humedad_foliar/dl/secuencia.py --modelo gru [--ampliadas] [--contexto [--film] [--acotar]] [--semilla 0]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import comun_dl as c

VENTANA = 168
CALENTAMIENTO = 48
FUTURO = 24  # horas posteriores que ven los modelos no causales (bidireccionales)
DISP = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- datos

def _met_nwp(X0: np.ndarray) -> list:
    """t, hr, lluvia, td, t-td, déficit, viento, radiación, nubosidad total y baja."""
    t, td, hr = (X0[:, k].astype(float) for k in (0, 1, 2))
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return [t, hr, np.log1p(np.clip(X0[:, 3], 0, None)), td, t - td, es * (1 - np.clip(hr, 0, 100) / 100),
            X0[:, 5], np.log1p(np.clip(X0[:, 4], 0, None)), X0[:, 6], X0[:, 7]]


def entradas_nwp(e: c.Estacion, fuentes: str = "ifs") -> np.ndarray:
    """Parcela sin estación: solo modelos operativos (nwp.py) y lo fijo del lugar. Mismo orden
    que las variables ampliadas (t, hr, lluvia, td, t-td, déficit, sol, día, viento, radiación),
    más nubosidad total y baja, latitud, longitud y altitud. `fuentes` ("ifs", "ifs+arome",
    "ifs+terreno"...): AROME añade sus mismas 10 variables (hueco antes del 13/11/2022) y terreno
    las variables fijas de terreno.py."""
    import nwp
    n = len(e.hora)
    r = nwp.cargar(e.sid)  # ultramar no se descarga: queda sin datos (no entrena)
    X0 = r[0] if r is not None else np.full((n, len(nwp.VARS)), np.nan, np.float32)
    alt = r[1] if r is not None else np.nan  # del modelo del terreno: existe para cualquier parcela
    doy = 2 * np.pi * ((e.hora // 24) % 365.2425) / 365.2425
    m = _met_nwp(X0)
    cols = [*m[:6], c.elevacion_solar(e.hora, e.meta["lat"], e.meta["lon"]), np.sin(doy), np.cos(doy), *m[6:],
            np.full(n, e.meta["lat"]), np.full(n, e.meta["lon"]), np.full(n, alt)]
    if "arome" in fuentes:
        ra = nwp.cargar(e.sid, "arome")
        cols += _met_nwp(ra[0] if ra is not None else np.full((n, len(nwp.VARS)), np.nan, np.float32))
    if "terreno" in fuentes:
        import terreno
        cols += [np.full(n, v) for v in terreno.cargar(e.sid)]
    if "viento" in fuentes:  # de dónde viene el viento, como vector (u, v) hacia donde va
        for f, rv in (("ifs_dir", r), *((("arome_dir", ra),) if "arome" in fuentes else ())):
            d = nwp.cargar(e.sid, f)
            d = np.radians(d[0][:, 0]) if d is not None else np.full(n, np.nan)
            vel = rv[0][:, 5] if rv is not None else np.full(n, np.nan)
            cols += [-vel * np.sin(d), -vel * np.cos(d)]
    return np.column_stack(cols).astype(np.float32)


def entradas(e: c.Estacion, ampliadas: bool, contexto: bool = False, hr=None,
             hr_extra=None, con_era5: bool = False, con_balance: bool = False,
             con_nwp: str = "") -> np.ndarray:
    if con_nwp:
        return entradas_nwp(e, con_nwp)
    t = e.t.astype(float)
    hr = e.hr.astype(float) if hr is None else hr
    td = c.punto_rocio(t, hr)
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    doy = 2 * np.pi * ((e.hora // 24) % 365.2425) / 365.2425
    cols = [t, hr, np.log1p(np.clip(e.lluvia.astype(float), 0, None)), td, t - td,
            es * (1 - np.clip(hr, 0, 100) / 100),
            c.elevacion_solar(e.hora, e.meta["lat"], e.meta["lon"]), np.sin(doy), np.cos(doy)]
    if ampliadas:
        cols += [e.viento.astype(float), np.log1p(np.clip(e.rg.astype(float), 0, None))]
    if hr_extra is not None:
        td2 = c.punto_rocio(t, hr_extra)
        cols += [hr_extra, td2, t - td2, es * (1 - np.clip(hr_extra, 0, 100) / 100)]
    X = np.column_stack(cols).astype(np.float32)
    if con_era5:
        import era5
        X5 = era5.cargar(e.sid).copy()
        X5[:, 6] = np.log1p(np.clip(X5[:, 6], 0, None))  # lluvia
        X = np.column_stack([X, X5])
    if con_balance:
        import balance
        X = np.column_stack([X, balance.canales(e)])
    if contexto:  # el perfil va siempre al final (--acotar y FiLM lo buscan ahí)
        X = np.column_stack([X, c.contexto_estacion(e)[0]])
    return X


def rango_percentil(x: np.ndarray, ref: np.ndarray, n: int = 201) -> np.ndarray:
    """Rango percentil (0-1) de x en la distribución de ref; NaN se conserva."""
    q = np.nanquantile(ref, np.linspace(0, 1, n))
    q = np.maximum.accumulate(q + np.arange(n) * 1e-9)  # estrictamente creciente
    out = np.interp(x, q, np.linspace(0, 1, n)).astype(np.float32)
    out[np.isnan(x)] = np.nan
    return out


def sesgar_hr(hr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sesgo de higrómetro monótono y estacionario (deja intacto el orden de las horas, así que
    la HR armonizada apenas cambia: es lo que la red debe aprender a aprovechar)."""
    a, b = rng.uniform(-3, 15), rng.uniform(0.85, 1.1)
    x = 100 - b * (100 - hr) + a  # desplazamiento y compresión hacia la saturación
    if rng.random() < 0.8:  # saturación prematura: por encima de s se dispara a 100
        s, g = rng.uniform(84, 97), rng.uniform(1.5, 5)
        x = np.where(x > s, s + g * (x - s), x)
    return np.clip(x, 0, 100).astype(hr.dtype)


class Datos:
    """Todas las estaciones concatenadas, con desplazamientos para muestrear ventanas."""

    def __init__(self, E: dict, ampliadas: bool, contexto: bool = False, excluir=(), fuera=(),
                 acotar: bool = False, armonizar: bool = False, dos_hr: bool = False,
                 aumentar: int = 0, semilla: int = 0, con_era5: bool = False,
                 peso_trans: float = 0.0, con_balance: bool = False, todos_anios: bool = False,
                 todo_etiquetado: bool = False, periodo: str = "anio", con_nwp: str = ""):
        self.sids, xs, ys, ms, bs, ev, lim, reds, self.off = [], [], [], [], [], [], [], [], [0]
        anios, claves, etq = [], [], []
        assert not (armonizar and dos_hr)
        assert not (con_nwp and (contexto or aumentar or dos_hr or armonizar or con_era5 or con_balance)), \
            "--nwp no usa nada medido en la estación"
        ref = c.cuantiles_referencia(E) if armonizar or dos_hr else None
        n_ctx = 0
        lista = [(sid, e, e.red) for sid, e in E.items()]
        rng_a = np.random.default_rng(1000 + semilla)
        for sid, e in E.items():
            if e.red != "francia" or sid in fuera:
                continue
            for k in range(aumentar):
                e2 = copy.copy(e)
                e2.hr = sesgar_hr(e.hr, rng_a)
                lista.append((f"{sid}_aum{k}", e2, "aumentada"))
        self.n_orig = len(E)
        for sid, e, red in lista:
            self.sids.append(sid)
            ha = c.hr_armonizada(e, ref) if ref is not None else None
            xs.append(entradas(e, ampliadas, contexto, ha if armonizar else None, ha if dos_hr else None,
                               con_era5, con_balance, con_nwp))
            if contexto and not n_ctx:
                n_ctx = xs[-1].shape[1] - entradas(e, ampliadas, False, None, ha if dos_hr else None,
                                                   con_era5, con_balance).shape[1]
            ys.append(np.nan_to_num(e.lw, nan=0.0))
            lim.append(e.limpia); bs.append(e.bloque()); etq.append(e.etiquetada)
            ev.append(e.evaluable if red != "aumentada" else np.zeros(len(e.hora), bool))
            reds.append(np.full(len(e.hora), red))
            anios.append(e.anio)
            # sensor y año (las copias aumentadas comparten el sensor de su estación)
            mes = e.hora.astype("datetime64[h]").astype("datetime64[M]").astype(np.int64) % 12 + 1
            per = {"anio": e.anio, "mes": e.anio * 100 + mes, "comun": e.anio * 100 + mes}[periodo]
            k_est = 0 if periodo == "comun" else self.sids.index(sid.split("_aum")[0])
            claves.append(k_est * 1_000_000 + per.astype(np.int64))
            ms.append(np.full(len(e.hora), sid in fuera))
            self.off.append(self.off[-1] + len(e.hora))
        self.n_horas = self.off[self.n_orig]  # las copias aumentadas van detrás
        X = np.concatenate(xs)
        del xs
        self.b, self.lim, self.ev = np.concatenate(bs), np.concatenate(lim), np.concatenate(ev)
        self.red = np.concatenate(reds)
        # Estaciones retenidas (régimen de estaciones): fuera del entrenamiento y la validación,
        # y son las únicas que se evalúan en test. Sin retenidas, se evalúan todas.
        self.fuera = np.concatenate(ms)
        self.hay_fuera = bool(self.fuera.any())
        # Años excluidos del entrenamiento (p. ej. la degradación francesa de 2010-2018).
        self.etq = np.concatenate(etq)
        # Modo detección (todos_anios): se entrena con todos los años, sin validación ni test; es
        # un control de calidad retrospectivo del archivo. todo_etiquetado: todas las horas con
        # etiqueta, también las que marcan las reglas de calidad (que es lo que se quiere detectar).
        usar = self.etq if todo_etiquetado else self.lim
        entr = (((self.b >= 0) if todos_anios else (self.b == 0)) & (self.red != "ultramar") & ~self.fuera
                & ~np.isin(np.concatenate(anios), excluir))
        if acotar and n_ctx:
            for j in range(X.shape[1] - n_ctx, X.shape[1]):
                X[:, j] = rango_percentil(X[:, j], X[entr, j][::50])
        self.media = np.nanmean(X[entr], axis=0)
        self.desv = np.nanstd(X[entr], axis=0) + 1e-6
        hueco = np.isnan(X)
        X = np.nan_to_num((X - self.media) / self.desv, nan=0.0)
        self.X = torch.from_numpy(np.concatenate([X, hueco.astype(np.float32)], axis=1))
        if "parche" in con_nwp:  # índice de la estación (sin normalizar), para buscar su parche
            est = np.concatenate([np.full(self.off[i + 1] - self.off[i], i, np.float32) for i in range(len(self.sids))])
            self.X = torch.cat([self.X, torch.from_numpy(est)[:, None]], 1)
        self.y = torch.from_numpy(np.concatenate(ys).astype(np.float32))
        self.n_in = self.X.shape[1]
        self.claves, sy = np.unique(np.concatenate(claves), return_inverse=True)
        self.sy = torch.from_numpy(sy.astype(np.int64))
        self.n_sy = int(sy.max()) + 1
        # Columnas de sensores que pueden faltar (lluvia; viento y radiación en la variante
        # ampliada) y columnas meteorológicas medidas (las que se ocultan al preentrenar).
        self.nf = X.shape[1]
        self.cols_sensor = [2] + ([9, 10] if ampliadas else [])
        self.cols_met = [i for i in range(self.nf - n_ctx) if i not in (6, 7, 8)]
        # Columnas del perfil (valor normalizado e indicador de hueco), para FiLM.
        nf = X.shape[1]
        self.idx_ctx = ([*range(nf - n_ctx, nf)] + [*range(2 * nf - n_ctx, 2 * nf)]) if n_ctx else []
        # Inicios válidos de ventana: la ventana entera dentro de una estación y del bloque de
        # entrenamiento, y con al menos un 25 % de horas limpias tras el calentamiento.
        ok = (entr & usar).astype(np.int32)
        cum = np.concatenate([[0], np.cumsum(ok)])
        dentro = np.concatenate([[0], np.cumsum(entr.astype(np.int32))])
        inicios, todos = [], []
        for i in range(len(self.sids)):
            a, z = self.off[i], self.off[i + 1] - VENTANA
            if z <= a:
                continue
            s = np.arange(a, z)
            lleno = (dentro[s + VENTANA] - dentro[s]) == VENTANA
            limpias = cum[s + VENTANA] - cum[s + CALENTAMIENTO]
            inicios.append(s[lleno & (limpias >= 0.25 * (VENTANA - CALENTAMIENTO))])
            todos.append(s[lleno])
        self.inicios = np.concatenate(inicios)
        self.inicios_todos = np.concatenate(todos)  # sin exigir etiquetas (preentrenamiento)
        self.aum = self.inicios >= self.n_horas  # las copias se muestrean aparte (mitad del lote)
        peso = (entr & usar).astype(np.float32)
        if peso_trans:
            # Horas a <= 1 h de un cambio seco/mojado de la etiqueta (las dos horas del cambio y
            # la de cada lado) pesan 1 + peso_trans: castiga adelantar o alargar los episodios.
            yb = self.y.numpy() >= c.WET
            cambio = np.zeros(len(yb), np.int32)
            cambio[:-1] = yb[:-1] != yb[1:]
            cambio[np.array(self.off[1:]) - 1] = 0  # sin cambios entre estaciones
            cs = np.concatenate([[0], np.cumsum(cambio)])
            j = np.arange(len(yb))
            cerca = (cs[np.minimum(j + 2, len(yb))] - cs[np.maximum(j - 2, 0)]) > 0
            peso *= 1 + peso_trans * cerca
        self.peso = torch.from_numpy(peso)

    def lote(self, n: int, rng: np.random.Generator, futuro: int = 0):
        if self.aum.any():
            na = rng.binomial(n, 0.5)
            s = np.concatenate([rng.choice(self.inicios[~self.aum], n - na),
                                rng.choice(self.inicios[self.aum], na)])
        else:
            s = rng.choice(self.inicios, n)
        idx = torch.from_numpy(s[:, None] + np.arange(VENTANA)[None, :])
        self.ult_idx = idx
        x, y, w = self.X[idx], self.y[idx], self.peso[idx]
        w[:, :CALENTAMIENTO] = 0
        if futuro:  # las últimas horas no tienen futuro suficiente para un modelo no causal
            w[:, -futuro:] = 0
        return x.to(DISP, non_blocking=True), y.to(DISP), w.to(DISP)


# ---------------------------------------------------------------- modelos

class GRU(nn.Module):
    """n_aux > 0: salidas auxiliares (reconstrucción o meteorología de la hora siguiente), que
    quedan en self.aux_out tras cada pasada."""

    def __init__(self, n_in, h=128, capas=2, celda=nn.GRU, dropout=0.1, n_aux=0):
        super().__init__()
        self.rnn = celda(n_in, h, capas, batch_first=True, dropout=dropout)
        self.sal = nn.Linear(h, 1)
        self.aux = nn.Linear(h, n_aux) if n_aux else None
        self.aux_out = None

    def forward(self, x):
        z = self.rnn(x)[0]
        if self.aux is not None:
            self.aux_out = self.aux(z).float()
        return self.sal(z).squeeze(-1)


class GRUParche(nn.Module):
    """GRU con el vector de terreno que da el codificador convolucional (parche.py) desde los
    parches de la estación; la última columna de la entrada es el índice de la estación. El
    vector se añade a cada hora y, al entrenar, se anula entero con probabilidad p_bloque."""

    def __init__(self, n_in, sids, escalas, h=128, dropout=0.1, pre=False, congelar=False, p_bloque=0.2):
        super().__init__()
        import parche
        P = parche.cargar()
        vacio = np.zeros_like(next(iter(P.values())))
        self.register_buffer("P", torch.from_numpy(np.stack([P.get(s, vacio) for s in sids])), persistent=False)
        self.cod = parche.codificador(escalas)
        if pre:
            self.cod.load_state_dict(torch.load(c.CACHE / f"codificador_{parche.nombre_escalas(escalas)}.pt")["estado"])
        self.congelar, self.p_bloque = congelar, p_bloque
        if congelar:
            self.cod.requires_grad_(False)
        self.rnn = nn.GRU(n_in - 1 + self.cod.d, h, 2, batch_first=True, dropout=dropout)
        self.sal = nn.Linear(h, 1)

    def forward(self, x):
        if self.congelar:
            self.cod.eval()
        z = self.cod(self.P[x[:, 0, -1].long()]).float()
        if self.training and self.p_bloque:
            z = z * (torch.rand(z.shape[0], 1, device=z.device) > self.p_bloque)
        x = torch.cat([x[..., :-1], z[:, None, :].expand(-1, x.shape[1], -1)], -1)
        return self.sal(self.rnn(x)[0]).squeeze(-1)


class Entrada(nn.Module):
    """Preproceso de la ventana antes de la red, para sensores que faltan.

    apagar P: en entrenamiento, cada sensor de cols (lluvia, viento, radiación) se apaga con
              probabilidad P desde una hora al azar hasta el final de la ventana (valor 0 e
              indicador de hueco 1), como un sensor que se rompe o una estación sin él.
    decaimiento: a cada sensor se le añaden su último valor conocido y log1p(horas desde él)
              (escalado a 0-1), como la GRU-D (Che et al. 2018): la red sabe cuánto hace que
              falta y qué valía."""

    def __init__(self, red, cols, nf, apagar=0.0, decaimiento=False):
        super().__init__()
        self.red, self.apagar, self.decaimiento = red, apagar, decaimiento
        self.register_buffer("cols", torch.as_tensor(cols))
        self.register_buffer("hcols", torch.as_tensor(cols) + nf)
        self.causal = getattr(red, "causal", True)

    @staticmethod
    def n_extra(cols, decaimiento):
        return 2 * len(cols) if decaimiento else 0

    def forward(self, x):
        B, T, _ = x.shape
        if self.training and self.apagar > 0:
            k = len(self.cols)
            ini = torch.randint(0, T, (B, 1, k), device=x.device)
            on = torch.rand(B, 1, k, device=x.device) < self.apagar
            m = on & (torch.arange(T, device=x.device)[None, :, None] >= ini)
            x = x.clone()
            x[..., self.cols] = x[..., self.cols].masked_fill(m, 0.0)
            x[..., self.hcols] = x[..., self.hcols].masked_fill(m, 1.0)
        if self.decaimiento:
            v = x[..., self.cols]
            falta = x[..., self.hcols] > 0.5
            t = torch.arange(T, device=x.device)[None, :, None].expand_as(v)
            ult = torch.where(falta, torch.full_like(t, -1), t).cummax(1).values
            val = torch.gather(v, 1, ult.clamp(min=0)).masked_fill(ult < 0, 0.0)
            dt = torch.where(ult >= 0, t - ult, torch.full_like(t, T)).float()
            x = torch.cat([x, val, torch.log1p(dt) / math.log1p(T)], -1)
        return self.red(x)


class GRUFiLM(nn.Module):
    """GRU cuya entrada y salida modula el perfil de estación (FiLM). El perfil no entra como
    canal: solo escala y desplaza, h -> h * (1 + gamma) + beta."""

    def __init__(self, n_in, idx_ctx, h=128, capas=2, h_ctx=64):
        super().__init__()
        idx_ctx = torch.as_tensor(idx_ctx)
        resto = torch.as_tensor([i for i in range(n_in) if i not in set(idx_ctx.tolist())])
        self.register_buffer("i_ctx", idx_ctx)
        self.register_buffer("i_met", resto)
        self.ent = nn.Linear(len(resto), h)
        self.rnn = nn.GRU(h, h, capas, batch_first=True, dropout=0.1)
        self.film = nn.Sequential(nn.Linear(len(idx_ctx), h_ctx), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(h_ctx, 4 * h))
        nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
        self.sal = nn.Linear(h, 1)

    def forward(self, x):
        g1, b1, g2, b2 = self.film(x[..., self.i_ctx]).chunk(4, -1)
        z = F.gelu(self.ent(x[..., self.i_met]))
        z = self.rnn(z * (1 + g1) + b1)[0]
        return self.sal(z * (1 + g2) + b2).squeeze(-1)


class GRUEstructurada(nn.Module):
    """GRU con salida estructurada (--crf) y/o cabezas auxiliares de cambio (--aux)."""

    def __init__(self, n_in, h=128, capas=2, crf=False, aux=False, peso_aux=0.3):
        super().__init__()
        self.rnn = nn.GRU(n_in, h, capas, batch_first=True, dropout=0.1)
        self.sal = nn.Linear(h, 1)
        self.crf, self.aux, self.peso_aux = crf, aux, peso_aux
        if crf:
            # log-potenciales de transición [de seco, de mojado] x [a seco, a mojado], por hora
            self.trans = nn.Linear(h, 4)
            nn.init.zeros_(self.trans.weight)
            with torch.no_grad():
                self.trans.bias.copy_(torch.tensor([2.0, -2.0, -2.0, 2.0]))  # persistencia
        if aux:
            self.cambio = nn.Linear(h, 2)  # inicio, fin
        self._ult = None

    def forward(self, x):
        hdd = self.rnn(x)[0]
        e = self.sal(hdd).squeeze(-1).float()
        camb = self.cambio(hdd).float() if self.aux else None
        if not self.crf:
            self._ult = (camb, e, None)
            return e
        A = self.trans(hdd).float().view(*hdd.shape[:2], 2, 2)
        self._ult = (camb, e, A)
        with torch.autocast(x.device.type, enabled=False):
            alfa = self._adelante(e, A, None)
        return alfa[..., 1] - alfa[..., 0]  # logit de la marginal filtrada

    @staticmethod
    def _emis(e):
        return torch.stack([torch.zeros_like(e), e], -1)  # (B, T, 2)

    def _adelante(self, e, A, mascara):
        """Recursión hacia delante en log, como barrido asociativo (Hillis-Steele) de productos
        2x2 en el semianillo log: profundidad log2(T) en vez de T pasos secuenciales. Devuelve
        las alfas normalizadas por hora (marginal filtrada) y, con máscara (B, T, 2) de estados
        permitidos, también log Z."""
        E = self._emis(e)
        if mascara is not None:
            E = E.masked_fill(~mascara, -1e4)
        M = A[:, 1:] + E[:, 1:, None, :]  # M_t[i, j] = A_t[i, j] + E_t[j]
        d = 1
        while d < M.shape[1]:
            prev = torch.logsumexp(M[:, :-d, :, :, None] + M[:, d:, None, :, :], -2)
            M = torch.cat([M[:, :d], prev], 1)
            d *= 2
        a0 = E[:, 0]
        a = torch.cat([a0[:, None], torch.logsumexp(a0[:, None, :, None] + M, -2)], 1)
        lz = torch.logsumexp(a, -1, keepdim=True)
        alfas = a - lz
        return alfas if mascara is None else (alfas, lz[:, -1, 0])

    def perdida_extra(self, y, w):
        camb, e, A = self._ult
        extra = torch.zeros((), device=y.device)
        dura = (w > 0) & ((y <= 0.05) | (y >= 0.95))
        if self.crf:
            with torch.autocast(y.device.type, enabled=False):
                libre = torch.ones(*y.shape, 2, dtype=torch.bool, device=y.device)
                m = libre.clone()
                m[..., 0] &= ~(dura & (y >= 0.95))
                m[..., 1] &= ~(dura & (y <= 0.05))
                _, lz = self._adelante(e, A, libre)
                _, lzc = self._adelante(e, A, m)
                extra = extra + ((lz - lzc).sum() / dura.sum().clamp(min=1))
        if self.aux:
            yb = (y >= 0.5).float()
            ini = yb[:, 1:] * (1 - yb[:, :-1])
            fin = (1 - yb[:, 1:]) * yb[:, :-1]
            ww = (w[:, 1:] * w[:, :-1])
            z = camb[:, 1:]
            bce = F.binary_cross_entropy_with_logits(z, torch.stack([ini, fin], -1), reduction="none",
                                                     pos_weight=torch.tensor([5.0, 5.0], device=y.device))
            extra = extra + self.peso_aux * (bce.sum(-1) * ww).sum() / ww.sum().clamp(min=1)
        return extra


class BiGRU(nn.Module):
    """GRU bidireccional: NO causal, ve también las FUTURO horas siguientes. Para reconstruir la
    mojadura con unas horas de retraso (la decisión de tratamiento es diaria)."""
    causal = False

    def __init__(self, n_in, h=128, capas=2):
        super().__init__()
        self.rnn = nn.GRU(n_in, h, capas, batch_first=True, dropout=0.1, bidirectional=True)
        self.sal = nn.Linear(2 * h, 1)

    def forward(self, x):
        return self.sal(self.rnn(x)[0]).squeeze(-1)


class TCN(nn.Module):
    def __init__(self, n_in, h=128, niveles=7, k=3):
        super().__init__()
        self.ent = nn.Conv1d(n_in, h, 1)
        self.bloques = nn.ModuleList()
        for i in range(niveles):
            d = 2 ** i
            self.bloques.append(nn.ModuleList([nn.Conv1d(h, h, k, dilation=d),
                                               nn.Conv1d(h, h, k, dilation=d)]))
        self.k = k
        self.sal = nn.Conv1d(h, 1, 1)

    def forward(self, x):
        z = self.ent(x.transpose(1, 2))
        for c1, c2 in self.bloques:
            p = (self.k - 1) * c1.dilation[0]
            r = F.gelu(c1(F.pad(z, (p, 0))))
            r = c2(F.pad(r, (p, 0)))
            z = F.gelu(z + r)
        return self.sal(z).squeeze(1)


class Transformer(nn.Module):
    def __init__(self, n_in, d=128, cabezas=4, capas=4):
        super().__init__()
        self.ent = nn.Linear(n_in, d)
        capa = nn.TransformerEncoderLayer(d, cabezas, 4 * d, dropout=0.1, batch_first=True,
                                          norm_first=True)
        self.enc = nn.TransformerEncoder(capa, capas)
        self.sal = nn.Linear(d, 1)

    def forward(self, x):
        n = x.shape[1]
        pos = torch.arange(n, device=x.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.ent.out_features, 2, device=x.device)
                        * (-math.log(10000.0) / self.ent.out_features))
        pe = torch.zeros(n, self.ent.out_features, device=x.device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        mask = nn.Transformer.generate_square_subsequent_mask(n, device=x.device)
        return self.sal(self.enc(self.ent(x) + pe, mask=mask, is_causal=True)).squeeze(-1)


class AguaLatente(nn.Module):
    """Depósito latente de agua sobre la hoja, guiado por la física (tipo PGRNN, Jia et al.).

    W_t en [0, 1] (fracción de la capacidad de la hoja) evoluciona como un balance:
        W_t = clip(W_{t-1} + a_t * intercepción(lluvia) + b_t * condensación - c_t * evaporación)
    con términos físicos sencillos calculados de las variables SIN normalizar:
        condensación ~ softplus(k (d0 - (T - Td))): crece al acercarse T al punto de rocío
        evaporación  ~ VPD + g * max(sen elev. solar, 0): déficit de vapor y sol
    y tasas a_t, b_t, c_t >= 0 que da una GRU (la parte aprendida, que corrige lo que la física
    simplificada no sabe: nubosidad, viento, tipo de sensor...). La salida es un logit de W más
    un residuo pequeño de la GRU. El depósito da memoria e histéresis por construcción: la hoja
    sigue mojada hasta que el agua se evapora, en vez de tener que aprenderlo."""

    def __init__(self, n_in, media, desv, h=96, residuo=True):
        super().__init__()
        self.register_buffer("media", torch.as_tensor(media[:7], dtype=torch.float32))
        self.register_buffer("desv", torch.as_tensor(desv[:7], dtype=torch.float32))
        self.rnn = nn.GRU(n_in, h, 2, batch_first=True, dropout=0.1)
        self.tasas = nn.Linear(h, 3)
        nn.init.zeros_(self.tasas.weight)
        self.k = nn.Parameter(torch.tensor(2.0))
        self.d0 = nn.Parameter(torch.tensor(1.0))
        self.g = nn.Parameter(torch.tensor(1.0))
        self.escala = nn.Parameter(torch.tensor(8.0))
        self.umbral = nn.Parameter(torch.tensor(0.3))
        self.residuo = nn.Linear(h, 1) if residuo else None

    def forward(self, x):
        raw = x[..., :7] * self.desv + self.media  # T, HR, log1p(lluvia), Td, DPD, VPD, sol
        lluvia = torch.expm1(raw[..., 2].clamp(min=0))
        dpd = raw[..., 4].clamp(min=0)
        vpd = raw[..., 5].clamp(min=0)
        sol = raw[..., 6].clamp(min=0)
        z = self.rnn(x)[0].float()
        with torch.autocast(x.device.type, enabled=False):  # el balance, en float32
            return self._balance(z, lluvia, dpd, vpd, sol, x.device)

    def _balance(self, z, lluvia, dpd, vpd, sol, disp):
        a, b, c_ = F.softplus(self.tasas(z) + torch.tensor([0.0, -2.0, -1.0], device=disp)).unbind(-1)
        entra = a * (1 - torch.exp(-2 * lluvia)) + b * F.softplus(self.k * (self.d0 - dpd)) / self.k
        sale = c_ * (vpd + F.softplus(self.g) * sol)
        W = torch.zeros(z.shape[0], device=disp)
        ws = []
        for i in range(z.shape[1]):
            W = (W + entra[:, i] - sale[:, i]).clamp(0, 1)
            ws.append(W)
        W = torch.stack(ws, 1)
        logit = self.escala * (W - self.umbral)
        if self.residuo is not None:
            logit = logit + self.residuo(z).squeeze(-1)
        return logit


MODELOS = {
    "gru": lambda n: GRU(n),
    "lstm": lambda n: GRU(n, celda=nn.LSTM),
    "tcn": lambda n: TCN(n),
    "transformer": lambda n: Transformer(n),
    "bigru": lambda n: BiGRU(n),
    # FiLM necesita saber qué columnas son el perfil (se elige con --film, no con --modelo).
    # Los modelos físicos necesitan las medias y desviaciones para recuperar las unidades.
    "agua": lambda n, D: AguaLatente(n, D.media, D.desv),
    "agua_sin_residuo": lambda n, D: AguaLatente(n, D.media, D.desv, residuo=False),
}


# ---------------------------------------------------------------- inferencia y evaluación

@torch.no_grad()
def predecir(modelo, D: Datos, trozo=None) -> np.ndarray:
    """Probabilidad por hora en toda la serie de cada estación, con ventanas solapadas: cada
    trozo lleva VENTANA horas previas de contexto, igual que en entrenamiento."""
    modelo.eval()
    out = np.zeros(D.n_horas, dtype=np.float32)  # solo las estaciones reales
    # El transformer lleva posiciones absolutas: en inferencia ve EXACTAMENTE la longitud de
    # entrenamiento (CALENTAMIENTO de contexto + el resto de la ventana). Las recurrentes y la
    # TCN aceptan trozos más largos, con VENTANA horas de contexto.
    if isinstance(modelo, Transformer):
        trozo, ctx_h = VENTANA - CALENTAMIENTO, CALENTAMIENTO
    else:
        trozo, ctx_h = trozo or VENTANA * 4, VENTANA
    fut = 0 if getattr(modelo, "causal", True) else FUTURO
    trozos = []  # (inicio, inicio del contexto, fin de la salida, fin de la entrada)
    for i in range(D.n_orig):
        a, z = D.off[i], D.off[i + 1]
        for s in range(a, z, trozo):
            e = min(z, s + trozo)
            trozos.append((s, max(a, s - ctx_h), e, min(z, e + fut)))
    # Se agrupan por longitud para no rellenar: el relleno contaminaría la atención.
    por_largo: dict[int, list] = {}
    for t in trozos:
        por_largo.setdefault(t[3] - t[1], []).append(t)
    for L, grupo in por_largo.items():
        for k in range(0, len(grupo), 256):
            g = grupo[k:k + 256]
            xb = torch.stack([D.X[ctx:ei] for _, ctx, _, ei in g]).to(DISP)
            with torch.autocast(DISP.type, dtype=torch.bfloat16):
                p = torch.sigmoid(modelo(xb).float()).cpu().numpy()
            for j, (s, ctx, e, _) in enumerate(g):
                out[s:e] = p[j, s - ctx:e - ctx]
    modelo.train()
    return out


def bce_validacion(D: Datos, p: np.ndarray) -> float:
    """Entropía cruzada media de las dos redes en validación (etiqueta suave). Más estable que
    el MCC para elegir la época: Galicia aporta pocas horas de validación."""
    y = D.y.numpy()[:D.n_horas]
    q = np.clip(p, 1e-5, 1 - 1e-5)
    vals = []
    for red in ("francia", "galicia"):
        m = ((D.b == 1) & (D.red == red) & D.ev & ~D.fuera)[:D.n_horas]
        vals.append(float(-(y[m] * np.log(q[m]) + (1 - y[m]) * np.log(1 - q[m])).mean()))
    return float(np.mean(vals))


def evaluar(D: Datos, p: np.ndarray, bloque: int) -> dict:
    y = D.y.numpy()[:D.n_horas] >= c.WET
    res = {}
    for red in ("francia", "galicia", "ultramar", "meteogalicia"):
        m = (D.b == bloque) & (D.red == red) & D.ev
        if D.hay_fuera:
            m &= D.fuera if bloque >= 2 else ~D.fuera
        m = m[:D.n_horas]
        if m.any():
            res[red] = c.metricas(y[m], p[m] >= 0.5)
            ml = m & D.lim[:D.n_horas]
            res[red + "_limpio"] = c.metricas(y[ml], p[ml] >= 0.5)
    return res


# ---------------------------------------------------------------- entrenamiento

N_AUX = 3  # reconstrucción de T, HR y lluvia (preentrenamiento) o T y HR siguientes (aux)


def construir(args, D: Datos) -> nn.Module:
    """GRU (o la arquitectura de --modelo) con la capa de entrada de sensores si hace falta."""
    apagar, dec = getattr(args, "apagar", 0.0), getattr(args, "decaimiento", False)
    n_in = D.n_in + Entrada.n_extra(D.cols_sensor, dec)
    n_aux = N_AUX if getattr(args, "preentrenar", 0) or getattr(args, "aux_met", 0.0) else 0
    if getattr(args, "parche", ""):
        import parche
        assert args.modelo == "gru" and not (apagar or dec or n_aux)
        return GRUParche(D.n_in, D.sids, parche.indices_escalas(args.parche), h=args.oculto, dropout=args.dropout,
                         pre=args.parche_pre, congelar=args.congelar, p_bloque=args.parche_drop).to(DISP)
    if args.modelo == "gru":
        red = GRU(n_in, h=getattr(args, "oculto", 128), dropout=getattr(args, "dropout", 0.1), n_aux=n_aux)
    else:
        fab = MODELOS[args.modelo]
        red = fab(n_in, D) if args.modelo.startswith("agua") else fab(n_in)
    if apagar or dec:
        red = Entrada(red, D.cols_sensor, D.nf, apagar, dec)
    return red.to(DISP)


def perdida_siguiente(aux, x, D: Datos):
    """Tarea auxiliar: desde el estado de la hora t, T y HR (normalizadas) de la hora t + 1, en
    las horas con dato. Se calcula sobre la entrada sin apagar (la del lote)."""
    obj = x[:, 1:, [0, 1]]
    ok = (x[:, 1:, [D.nf, D.nf + 1]] < 0.5).float()
    ok[:, :CALENTAMIENTO] = 0
    err = (aux[:, :-1, :2] - obj) ** 2
    return (err * ok).sum() / ok.sum().clamp(min=1)


def preentrenar(modelo, nucleo, D: Datos, args, rng) -> None:
    """Preentrenamiento autosupervisado con todas las horas de entrenamiento, tengan o no
    etiqueta: se ocultan tramos de 1-6 h de la meteorología medida (valor 0, indicador de hueco 1)
    y la red, causal, reconstruye T, HR y lluvia de esas horas desde el pasado."""
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.preentrenar * args.pasos
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.05,
                                                anneal_strategy="cos")
    cm = torch.as_tensor(D.cols_met, device=DISP)
    print(f"preentrenamiento: {len(D.inicios_todos):,} inicios (con etiqueta: {len(D.inicios):,})", flush=True)
    for ep in range(args.preentrenar):
        t0, acum = time.time(), 0.0
        for _ in range(args.pasos):
            s = rng.choice(D.inicios_todos, args.lote)
            idx = torch.from_numpy(s[:, None] + np.arange(VENTANA)[None, :])
            x = D.X[idx].to(DISP)
            B, T, _ = x.shape
            # tramos ocultos: ~15 % de las horas, en bloques de 1-6 h
            ini = torch.rand(B, T, device=DISP) < 0.15 / 3.5
            largo = torch.randint(1, 7, (B, T), device=DISP)
            fin = torch.where(ini, torch.arange(T, device=DISP)[None] + largo, torch.zeros_like(largo))
            oculta = fin.cummax(1).values > torch.arange(T, device=DISP)[None]
            obj, ok = x[..., :3].clone(), (x[..., D.nf:D.nf + 3] < 0.5) & oculta[..., None]
            ok[:, :CALENTAMIENTO] = False
            xm = x.clone()
            m = oculta[..., None].expand(B, T, len(cm))
            xm[..., cm] = xm[..., cm].masked_fill(m, 0.0)
            xm[..., cm + D.nf] = xm[..., cm + D.nf].masked_fill(m, 1.0)
            with torch.autocast(DISP.type, dtype=torch.bfloat16):
                modelo(xm)
            okf = ok.float()
            loss = (((nucleo.aux_out - obj) ** 2) * okf).sum() / okf.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step(); sched.step()
            acum += loss.item()
        print(f"preépoca {ep} mse={acum / args.pasos:.4f} ({time.time() - t0:.0f} s)", flush=True)


def entrenar(args) -> None:
    torch.manual_seed(args.semilla)
    rng = np.random.default_rng(args.semilla)
    E = c.cargar(("francia", "galicia", "ultramar") + (("meteogalicia",) if args.mg else ()))
    excluir = []
    if args.excluir:
        a, z = map(int, args.excluir.split("-"))
        excluir = list(range(a, z + 1))
    if args.cortes:  # partición de Francia y ultramar (último año de entrenamiento, validación, test)
        cortes = tuple(map(int, args.cortes.split(",")))
        c.CORTES["francia"] = c.CORTES["ultramar"] = cortes
    if args.cortes_ga:
        c.CORTES["galicia"] = tuple(map(int, args.cortes_ga.split(",")))
    if args.val:  # años de validación fuera del orden temporal, en todas las redes
        v = tuple(map(int, args.val.split(",")))
        c.VALIDACION.update({r: v for r in c.CORTES})
    if args.mg_test:  # validación cruzada por años en MeteoGalicia
        assert args.mg, "--mg-test va con --mg"
        c.TEST["meteogalicia"] = args.mg_test
    fuentes = "+".join(k for k, si in (("ifs", args.nwp), ("arome", args.arome), ("terreno", args.terreno),
                                       ("viento", args.viento), ("parche", bool(args.parche))) if si)
    assert not (args.arome or args.terreno or args.viento or args.parche) or args.nwp, \
        "--arome, --terreno, --viento y --parche van con --nwp"
    assert not args.congelar or args.parche_pre, "--congelar es para el codificador preentrenado"
    if args.desde:  # sin entrenar con años anteriores (p. ej. sin modelo operativo antes de 2017)
        excluir += list(range(1980, args.desde))
    fuera = ()
    if args.grupo >= 0:
        from contexto import grupos_estaciones  # mismos 5 grupos que LightGBM
        fuera = {s for s, g in grupos_estaciones(E).items() if g == args.grupo}
    args.contexto = args.contexto or args.film
    fallos_inyectados = None
    if args.fallos >= 0:  # fallos sintéticos (fallos.py), para medir la detección
        import fallos
        anios = tuple(map(int, args.fallos_anios.split("-")))
        fallos_inyectados = fallos.inyectar(E, args.fallos, anios)
        print(f"{len(fallos_inyectados)} fallos sintéticos inyectados en {anios}", flush=True)
    D = Datos(E, args.ampliadas, args.contexto, excluir, fuera, args.acotar, args.armonizar,
              args.dos_hr, args.aumentar, args.semilla, args.era5, args.peso_trans, args.balance,
              args.deteccion, (args.deteccion and not args.solo_limpias) or args.todo_etiquetado,
              args.ruido_periodo, fuentes)
    print(f"{len(D.inicios):,} inicios de ventana, {D.n_in} canales", flush=True)
    fab = MODELOS[args.modelo]
    if args.film:
        assert args.modelo == "gru", "FiLM solo está implementado sobre la GRU"
        modelo = GRUFiLM(D.n_in, D.idx_ctx).to(DISP)
    elif args.crf or args.aux:
        assert args.modelo == "gru", "la salida estructurada solo está implementada sobre la GRU"
        modelo = GRUEstructurada(D.n_in, crf=args.crf, aux=args.aux).to(DISP)
    else:
        modelo = construir(args, D)
    print(f"{args.modelo}: {sum(p.numel() for p in modelo.parameters()):,} parámetros", flush=True)
    nucleo = modelo.red if isinstance(modelo, Entrada) else modelo
    if args.preentrenar:
        preentrenar(modelo, nucleo, D, args, rng)
    params = list(modelo.parameters())
    grupos_opt = [{"params": list(modelo.parameters())}]
    ruido = None
    if args.ruido_sensor:
        # Capa de error del sensor por estación y año: tasa de falsos mojados a y de falsos
        # secos b; la red predice la mojadura verdadera p y se entrena contra lo que mediría el
        # sensor, a + (1 - a - b) p. En validación y test se usa p (la salida limpia).
        ruido = nn.Embedding(D.n_sy, 2).to(DISP)
        nn.init.constant_(ruido.weight, -4.0)
        params += list(ruido.parameters())
        grupos_opt.append({"params": list(ruido.parameters()), "lr": args.lr * args.lr_ruido,
                           "weight_decay": 0.0})  # sin decaimiento hacia logit 0 (50 % de error)
        # Periodos consecutivos del mismo sensor (para la penalización de suavidad)
        k_est = D.claves // 1_000_000
        i_suave = torch.from_numpy(np.flatnonzero(k_est[1:] == k_est[:-1])).to(DISP)
    if hasattr(nucleo, "aux_out"):
        nucleo.aux_out = None  # sin grafo pendiente (deepcopy)
    ema = copy.deepcopy(modelo) if args.ema else None
    opt = torch.optim.AdamW(grupos_opt, lr=args.lr, weight_decay=1e-4)
    total = args.epocas * args.pasos
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g.get("lr", args.lr) for g in grupos_opt],
                                                total_steps=total, pct_start=0.05,
                                                anneal_strategy="cos")
    nombre = (f"{args.modelo}{'_ampl' if args.ampliadas else ''}{'_armon' if args.armonizar else ''}{'_era5' if args.era5 else ''}{'_bal' if args.balance else ''}{'_doshr' if args.dos_hr else ''}{f'_aum{args.aumentar}' if args.aumentar else ''}{'_crf' if args.crf else ''}{'_aux' if args.aux else ''}{'_ctx' if args.contexto and not args.film else ''}"
              f"{'_film' if args.film else ''}{'_acot' if args.acotar else ''}{f'_pt{args.peso_trans:g}' if args.peso_trans else ''}"
              f"{f'_rs{args.ruido_sensor:g}' if args.ruido_sensor else ''}{f'_lrr{args.lr_ruido:g}' if args.lr_ruido != 1 else ''}{f'_ap{args.apagar:g}' if args.apagar else ''}"
              f"{'_dec' if args.decaimiento else ''}{'_ema' if args.ema else ''}"
              f"{f'_h{args.oculto}' if args.oculto != 128 else ''}{f'_do{args.dropout:g}' if args.dropout != 0.1 else ''}"
              f"{f'_pre{args.preentrenar}' if args.preentrenar else ''}{f'_am{args.aux_met:g}' if args.aux_met else ''}"
              f"{f'_{args.ruido_periodo}' if args.ruido_periodo != 'anio' else ''}{f'_su{args.ruido_suave:g}' if args.ruido_suave else ''}"
              f"{'_det' if args.deteccion else ''}{'_limp' if args.solo_limpias else ''}{'_todo' if args.todo_etiquetado else ''}{f'_f{args.fallos}' if args.fallos >= 0 else ''}"
              f"{'_sin' + args.excluir if args.excluir else ''}{'_nwp' if args.nwp else ''}"
              f"{'_arome' if args.arome else ''}{'_ter' if args.terreno else ''}{'_vto' if args.viento else ''}"
              f"{'_par' + args.parche if args.parche else ''}{'_cpre' if args.parche_pre else ''}{'_cong' if args.congelar else ''}"
              f"{f'_pd{args.parche_drop:g}' if args.parche and args.parche_drop != 0.2 else ''}"
              f"{'_c' + args.cortes.replace(',', '-') if args.cortes else ''}"
              f"{'_cga' + args.cortes_ga.replace(',', '-') if args.cortes_ga else ''}"
              f"{'_v' + args.val.replace(',', '-') if args.val else ''}{'_mg' if args.mg else ''}{f't{args.mg_test}' if args.mg_test else ''}{f'_d{args.desde}' if args.desde else ''}"
              f"{f'_g{args.grupo}' if args.grupo >= 0 else ''}_s{args.semilla}")
    mejor, mejor_estado, paciencia = np.inf, None, 0
    for ep in range(args.epocas):
        t0, acum = time.time(), 0.0
        for _ in range(args.pasos):
            x, y, w = D.lote(args.lote, rng, 0 if getattr(modelo, "causal", True) else FUTURO)
            with torch.autocast(DISP.type, dtype=torch.bfloat16):
                z = modelo(x)
            if ruido is None:
                bce = F.binary_cross_entropy_with_logits(z.float(), y, reduction="none")
            else:
                ab = torch.sigmoid(ruido(D.sy[D.ult_idx].to(DISP)))
                q = ab[..., 0] + (1 - ab[..., 0] - ab[..., 1]) * torch.sigmoid(z.float())
                q = q.clamp(1e-6, 1 - 1e-6)
                bce = -(y * torch.log(q) + (1 - y) * torch.log(1 - q))
                bce = bce + args.ruido_sensor * ab.sum(-1)  # a priori: sensor bueno
            loss = (bce * w).sum() / w.sum().clamp(min=1)
            if ruido is not None and args.ruido_suave and len(i_suave):
                W = ruido.weight
                loss = loss + args.ruido_suave * ((W[i_suave + 1] - W[i_suave]) ** 2).sum(-1).mean()
            if hasattr(modelo, "perdida_extra"):
                loss = loss + modelo.perdida_extra(y, w)
            if args.aux_met:
                loss = loss + args.aux_met * perdida_siguiente(nucleo.aux_out, x, D)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), modelo.parameters()):
                        pe.lerp_(pm, 1 - args.ema)
            acum += loss.item()
        evaluado = ema if ema is not None else modelo
        if args.deteccion:  # sin validación: se queda el estado final
            print(f"época {ep:2d} pérdida={acum / args.pasos:.4f} ({time.time() - t0:.0f} s)", flush=True)
            if ep == args.epocas - 1:
                mejor_estado = {k: v.detach().clone() for k, v in evaluado.state_dict().items()}
                mejor_ruido = None if ruido is None else torch.sigmoid(ruido.weight.detach()).cpu().numpy()
            continue
        p = predecir(evaluado, D)
        va = evaluar(D, p, 1)
        crit = bce_validacion(D, p)
        print(f"época {ep:2d} pérdida={acum / args.pasos:.4f} val acierto FR={va['francia']['acierto']:.4f} "
              f"GA={va['galicia']['acierto']:.4f} bce_val={crit:.4f} ({time.time() - t0:.0f} s)",
              flush=True)
        if crit < mejor:
            mejor, paciencia = crit, 0
            mejor_estado = {k: v.detach().clone() for k, v in evaluado.state_dict().items()}
            mejor_ruido = None if ruido is None else torch.sigmoid(ruido.weight.detach()).cpu().numpy()
        else:
            paciencia += 1
            if paciencia >= args.paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    p = predecir(modelo, D)
    res = {"modelo": nombre, "val": evaluar(D, p, 1), "test": evaluar(D, p, 2),
           "final_2026": evaluar(D, p, 3), "args": vars(args)}
    for red in ("francia", "galicia", "ultramar", "meteogalicia"):
        r = res["test"].get(red)
        if r is None:
            continue
        print(f"TEST {red:9s} acierto={r['acierto']:.4f} mcc={r['mcc']:.4f} f1={r['f1']:.4f}")
    dir_ = c.RESULTADOS / ("deteccion" if args.deteccion or args.fallos >= 0 else "secuencia")
    dir_.mkdir(parents=True, exist_ok=True)
    if fallos_inyectados is not None:
        res["fallos"] = fallos_inyectados
    (dir_ / f"{nombre}.json").write_text(json.dumps(res, indent=1))
    torch.save(mejor_estado, dir_ / f"{nombre}.pt")
    np.savez(dir_ / f"{nombre}_norm.npz", media=D.media, desv=D.desv)  # para aplicarlo fuera (mapa.py)
    np.save(dir_ / f"{nombre}_prob.npy", p)
    if ruido is not None:  # tasas de error del sensor por estación y año (para inspección)
        np.save(dir_ / f"{nombre}_ruido.npy", mejor_ruido)
        np.save(dir_ / f"{nombre}_ruido_claves.npy", D.claves)
        (dir_ / f"{nombre}_sids.json").write_text(json.dumps(D.sids[:D.n_orig]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="gru", choices=list(MODELOS))
    ap.add_argument("--ampliadas", action="store_true")
    ap.add_argument("--contexto", action="store_true")
    ap.add_argument("--film", action="store_true", help="perfil por FiLM en vez de como canal")
    ap.add_argument("--armonizar", action="store_true", help="HR por mapeo de cuantiles")
    ap.add_argument("--dos-hr", action="store_true", help="HR original y armonizada")
    ap.add_argument("--aumentar", type=int, default=0, help="copias con sesgo de higrómetro")
    ap.add_argument("--era5", action="store_true", help="canales de ERA5-Land")
    ap.add_argument("--balance", action="store_true", help="balance de energía de la placa (balance.py)")
    ap.add_argument("--crf", action="store_true", help="salida estructurada seco/mojado")
    ap.add_argument("--aux", action="store_true", help="cabezas auxiliares de inicio y fin")
    ap.add_argument("--peso-trans", type=float, default=0.0,
                    help="peso extra de las horas a <= 1 h de un cambio seco/mojado")
    ap.add_argument("--acotar", action="store_true", help="perfil en rangos percentiles")
    ap.add_argument("--ruido-sensor", type=float, default=0.0,
                    help="capa de error del sensor por estación y año, con este peso a priori")
    ap.add_argument("--lr-ruido", type=float, default=1.0, help="multiplicador del lr de la capa de error")
    ap.add_argument("--ruido-periodo", default="anio", choices=["anio", "mes", "comun"],
                    help="periodo de la capa de error: año, mes, o mes común a todos los sensores")
    ap.add_argument("--ruido-suave", type=float, default=0.0,
                    help="penalización de cambios entre periodos consecutivos del mismo sensor")
    ap.add_argument("--deteccion", action="store_true",
                    help="control de calidad retrospectivo: todos los años y todas las horas etiquetadas")
    ap.add_argument("--todo-etiquetado", action="store_true",
                    help="entrenar también con las horas que marcan las reglas de calidad")
    ap.add_argument("--solo-limpias", action="store_true", help="en detección, solo horas sin marcas")
    ap.add_argument("--fallos", type=int, default=-1, help="semilla de fallos sintéticos (fallos.py)")
    ap.add_argument("--fallos-anios", default="2019-2024")
    ap.add_argument("--apagar", type=float, default=0.0, help="probabilidad de apagar cada sensor")
    ap.add_argument("--decaimiento", action="store_true", help="último valor y tiempo desde él (GRU-D)")
    ap.add_argument("--ema", type=float, default=0.0, help="media móvil de los pesos (p. ej. 0.999)")
    ap.add_argument("--oculto", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--preentrenar", type=int, default=0,
                    help="épocas de preentrenamiento autosupervisado (reconstruir meteo oculta)")
    ap.add_argument("--aux-met", type=float, default=0.0,
                    help="peso de la tarea auxiliar: T y HR de la hora siguiente")
    ap.add_argument("--grupo", type=int, default=-1,
                    help="grupo de estaciones retenidas (0-4, régimen de estaciones)")
    ap.add_argument("--excluir", default="", help="años excluidos del entrenamiento, p. ej. 2010-2018")
    ap.add_argument("--nwp", action="store_true", help="solo modelo operativo (nwp.py), sin estación")
    ap.add_argument("--cortes", default="", help="partición de Francia, p. ej. 2021,2022,2024")
    ap.add_argument("--desde", type=int, default=0, help="primer año de entrenamiento")
    ap.add_argument("--arome", action="store_true", help="con --nwp: añade AROME HD 1,5 km")
    ap.add_argument("--terreno", action="store_true", help="con --nwp: variables fijas de terreno.py")
    ap.add_argument("--viento", action="store_true", help="con --nwp: viento como vector u, v")
    ap.add_argument("--parche", default="", help="con --nwp: parches de terreno (km), p. ej. 9 o 1-3-9-27")
    ap.add_argument("--parche-pre", action="store_true", help="codificador de parches preentrenado")
    ap.add_argument("--congelar", action="store_true", help="codificador preentrenado fijo")
    ap.add_argument("--parche-drop", type=float, default=0.2, help="probabilidad de anular el vector del terreno")
    ap.add_argument("--cortes-ga", default="", help="partición de Galicia, p. ej. 2023,2023,2025")
    ap.add_argument("--mg", action="store_true",
                    help="añade la red de MeteoGalicia (meteogalicia.py; entrenamiento 2024-2025, test 2026)")
    ap.add_argument("--mg-test", type=int, default=0,
                    help="año de test de MeteoGalicia (los demás, entrenamiento), p. ej. 2024")
    ap.add_argument("--val", default="", help="años de validación, p. ej. 2022 (con --cortes 2023,2023,2024)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--pasos", type=int, default=1000)
    ap.add_argument("--lote", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--paciencia", type=int, default=6)
    entrenar(ap.parse_args())


if __name__ == "__main__":
    main()
