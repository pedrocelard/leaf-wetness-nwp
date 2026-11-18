"""Parches de terreno alrededor de un punto, como imágenes de varias capas para una red
convolucional: el entorno entero (¿alto, fondo de valle, ladera, llano, cerca del mar, bosque?)
en vez de unos pocos resúmenes (terreno.py).

Cada parche es una rejilla de LADO x LADO píxeles centrada en el punto, de L km de lado
(ESCALAS), guardada con MARGEN píxeles más por lado para recortes al azar al entrenar. Capas:
  rel        altitud menos la del centro (m), del DEM Copernicus GLO-90 (interpolación bilineal)
  pendiente  pendiente (m/m) en la escala del píxel
  norte, este   orientación de la ladera (componentes hacia donde baja; 0 en llano)
  mar        altitud <= 0 en el DEM (el mar está a 0)
  arbol, hierba, cultivo, urbano, agua, desnudo   fracciones de cobertura de ESA WorldCover 2021
             (10 m, leído a ~33 m y agregado a 100 m una vez por tesela de 3°)
Los rasters se suavizan con una media de ventana del tamaño del píxel antes de muestrear (si no,
en las escalas grandes cada píxel sería un punto suelto en vez de la media de su superficie).

    .venv/bin/python humedad_foliar/dl/parche.py estaciones   # dl/cache/parches.npz
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

import comun_dl as c
import terreno

ESCALAS = (1, 3, 9, 27)  # km de lado
LADO, MARGEN = 32, 4
N = LADO + 2 * MARGEN
CAPAS = ["rel", "pendiente", "norte", "este", "mar", "arbol", "hierba", "cultivo", "urbano", "agua", "desnudo"]
CLASES_WC = {"arbol": (10,), "hierba": (20, 30, 100), "cultivo": (40,), "urbano": (50,),
             "agua": (0, 80, 90, 95), "desnudo": (60, 70)}  # 0: sin dato, el mar abierto
DIR_WC = c.CACHE / "worldcover"
DEST = c.CACHE / "parches.npz"
URL_WC = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"


# ---------------------------------------------------------------- rasters en memoria

class _Teselas:
    """Teselas en memoria (las de un parche se repiten mucho entre puntos cercanos)."""

    def __init__(self, maximo=64):
        self.d, self.maximo = {}, maximo

    def get(self, clave, cargar):
        if clave not in self.d:
            if len(self.d) >= self.maximo:
                self.d.pop(next(iter(self.d)))
            self.d[clave] = cargar(clave)
        return self.d[clave]


def _suavizar(a: np.ndarray, s: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    return a if s <= 1 else uniform_filter(a, s, mode="nearest") if a.ndim == 2 else \
        np.stack([uniform_filter(x, s, mode="nearest") for x in a])


def _dem(clave):
    """(altitud, lat norte, lon oeste, paso lat, paso lon) de una tesela de 1°, suavizada con
    ventana s; None si es mar."""
    import rasterio
    la, lo, s = clave
    f = terreno._tesela(la, lo)
    if f is None:
        return None
    with rasterio.open(f) as r:
        t = r.transform
        return _suavizar(r.read(1).astype(np.float32), s), t.f, t.c, -t.e, t.a


def _wc(clave):
    """Fracciones de cobertura (len(CLASES_WC), 3000, 3000) uint8 (0-255) de una tesela de 3°."""
    la, lo, s = clave
    n = f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
    f = DIR_WC / f"{n}.npz"
    if not f.exists():
        import rasterio
        DIR_WC.mkdir(parents=True, exist_ok=True)
        try:
            with rasterio.open(URL_WC.format(n)) as r:
                a = r.read(1, out_shape=(9000, 9000))  # vista general de factor 4 (~33 m)
        except Exception as ex:  # tesela inexistente: mar abierto
            if "404" not in str(ex) and "not recognized" not in str(ex) and "No such" not in str(ex):
                raise
            a = np.zeros((9000, 9000), np.uint8)
        fr = np.stack([np.isin(a, v).reshape(3000, 3, 3000, 3).mean((1, 3)) for v in CLASES_WC.values()])
        np.savez_compressed(f, fr=(fr * 255).round().astype(np.uint8))
    fr = np.load(f)["fr"]
    return (_suavizar(fr.astype(np.float32), s) if s > 1 else fr), la + 3, lo, 3 / 3000, 3 / 3000


TES_DEM, TES_WC = _Teselas(24), _Teselas(6)  # ~1,3 GB por proceso


def _muestrear(lat, lon, tam, fab, cache, k=None, fuera=0.0, s=1):
    """Interpolación bilineal de un raster por teselas (de `tam` grados) en puntos sueltos, con
    el raster suavizado por una ventana de s celdas."""
    from scipy.ndimage import map_coordinates
    out = None
    la_t, lo_t = (np.floor(lat / tam) * tam).astype(int), (np.floor(lon / tam) * tam).astype(int)
    for la, lo in set(zip(la_t.ravel(), lo_t.ravel())):
        m = (la_t == la) & (lo_t == lo)
        r = cache.get((int(la), int(lo), s), fab)
        if r is None:
            if out is None:
                out = np.full(lat.shape if k is None else (k, *lat.shape), fuera, np.float32)
            continue
        a, n0, o0, dla, dlo = r
        fil = (n0 - lat[m]) / dla - 0.5
        col = (lon[m] - o0) / dlo - 0.5
        if out is None:
            out = np.full(lat.shape if a.ndim == 2 else (a.shape[0], *lat.shape), fuera, np.float32)
        if a.ndim == 2:
            out[m] = map_coordinates(a, [fil, col], order=1, mode="nearest")
        else:
            for j in range(a.shape[0]):
                out[j][m] = map_coordinates(a[j], [fil, col], order=1, mode="nearest") / 255.0
    return out


# ---------------------------------------------------------------- parches

def rejilla(lat0: float, lon0: float, km: float):
    """Coordenadas de la rejilla N x N (filas de norte a sur) de lado km * N / LADO."""
    d = (np.arange(N) - (N - 1) / 2) * km / LADO
    dy, dx = np.meshgrid(-d, d, indexing="ij")
    return lat0 + dy / 111.32, lon0 + dx / (111.32 * math.cos(math.radians(lat0))), km / LADO


def parche(lat0: float, lon0: float, km: float) -> np.ndarray:
    """(len(CAPAS), N, N) float32."""
    la, lo, paso = rejilla(lat0, lon0, km)
    s = max(1, int(round(paso / 0.09)) | 1)  # ventana impar de ~un píxel en celdas de ~90-100 m
    z = _muestrear(la, lo, 1, _dem, TES_DEM, s=s)
    z0 = _muestrear(np.array([lat0]), np.array([lon0]), 1, _dem, TES_DEM)[0]
    gn, ge = np.gradient(z, paso * 1000)  # filas hacia el sur, columnas hacia el este
    dzdn, dzde = -gn, ge
    pend = np.hypot(dzdn, dzde)
    con = pend > 1e-3
    norte = np.where(con, -dzdn / np.maximum(pend, 1e-9), 0)
    este = np.where(con, -dzde / np.maximum(pend, 1e-9), 0)
    wc = _muestrear(la, lo, 3, _wc, TES_WC, k=len(CLASES_WC), fuera=0.0, s=s)
    if wc.ndim == 2:  # todo fuera de teselas: mar
        wc = np.zeros((len(CLASES_WC), N, N), np.float32)
    mar = (z <= 0).astype(np.float32)
    wc[list(CLASES_WC).index("agua")] = np.maximum(wc[list(CLASES_WC).index("agua")], mar)
    return np.concatenate([np.stack([z - z0, pend, norte, este, mar]), wc]).astype(np.float32)


def parches(lat0: float, lon0: float) -> np.ndarray:
    """(len(ESCALAS), len(CAPAS), N, N) float16."""
    return np.stack([parche(lat0, lon0, km) for km in ESCALAS]).astype(np.float16)


def estaciones() -> None:
    meta = json.loads((c.CACHE / "estaciones.json").read_text())
    sids, P = [], []
    for sid, m in meta.items():
        if m["horas_etiquetadas"] <= 0 or m["red"] == "ultramar":
            continue
        sids.append(sid)
        P.append(parches(m["lat"], m["lon"]))
        p = P[-1][:, :, MARGEN:-MARGEN, MARGEN:-MARGEN].astype(np.float32)
        print(f"{sid} {m['nombre'][:20]:20s} relieve(máx-mín) " +
              " ".join(f"{km}km={p[i, 0].max() - p[i, 0].min():.0f}" for i, km in enumerate(ESCALAS)) +
              f"  bosque {p[-1, 5].mean():.2f} cultivo {p[-1, 7].mean():.2f} agua {p[-1, 9].mean():.2f}", flush=True)
    np.savez_compressed(DEST, sids=np.array(sids), P=np.stack(P))


def cargar() -> dict:
    """{sid: (len(ESCALAS), len(CAPAS), N, N) float16}."""
    z = np.load(DEST)
    return dict(zip(z["sids"].tolist(), z["P"]))


# ---------------------------------------------------------------- puntos al azar (preentrenamiento)

DEST_AL = c.CACHE / "parches_aleatorios.npz"
CAJA_AL = (41.6, 51.2, -9.3, 8.4)  # Francia y el norte de la península, dentro de AROME
ALT_MAX = 1500  # sin alta montaña: las parcelas de patata están por debajo


def _varios(pts):
    return np.stack([parches(la, lo) for la, lo in pts])


def aleatorios(n: int = 20000, semilla: int = 0) -> None:
    """Parches en n puntos de tierra al azar con su climatología AROME (clima_arome.py, media de
    las 3 x 3 celdas del punto), y la media y desviación de cada capa y escala."""
    from concurrent.futures import ProcessPoolExecutor
    import clima_arome
    n, semilla = int(n), int(semilla)
    Y, la0, lo0, paso = clima_arome.cargar()
    rng = np.random.default_rng(semilla)
    pts, objs = [], []
    while len(pts) < n:
        la = rng.uniform(CAJA_AL[0], CAJA_AL[1], 4 * n)
        lo = rng.uniform(CAJA_AL[2], CAJA_AL[3], 4 * n)
        z = _muestrear(la, lo, 1, _dem, TES_DEM)
        i, j = np.round((la - la0) / paso).astype(int), np.round((lo - lo0) / paso).astype(int)
        y = np.stack([Y[:, i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]).mean(0).T
        ok = (z > 0) & (z < ALT_MAX) & ~np.isnan(y).any(1)
        pts += list(zip(la[ok], lo[ok])); objs.append(y[ok])
    pts, Yp = np.array(pts[:n]), np.concatenate(objs)[:n]
    orden = np.lexsort((np.floor(pts[:, 1]), np.floor(pts[:, 0])))  # por tesela: caché caliente
    pts, Yp = pts[orden], Yp[orden]
    for la, lo in {(int(np.floor(a)), int(np.floor(b))) for a, b in pts}:  # teselas DEM antes de repartir
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                terreno._tesela(la + da, lo + db)
    for la, lo in {(int(np.floor(a / 3) * 3), int(np.floor(b / 3) * 3)) for a, b in pts}:
        for da in (-3, 0, 3):
            for db in (-3, 0, 3):
                _wc((la + da, lo + db, 1))
    print(f"{n} puntos; teselas listas", flush=True)
    trozos = np.array_split(np.arange(n), 200)
    with ProcessPoolExecutor(6) as ex:
        P = []
        for k, p in enumerate(ex.map(_varios, [pts[t] for t in trozos])):
            P.append(p)
            if k % 20 == 0:
                print(f"  {sum(len(x) for x in P)} parches", flush=True)
    P = np.concatenate(P)
    Pc = P[:, :, :, MARGEN:-MARGEN, MARGEN:-MARGEN].astype(np.float32)
    media, desv = Pc.mean((0, 3, 4)), Pc.std((0, 3, 4)) + 1e-3
    np.savez(DEST_AL, P=P, Y=Yp.astype(np.float32), pts=pts, media=media, desv=desv)
    print(f"guardado {DEST_AL} {P.shape}", flush=True)


def normalizacion():
    z = np.load(DEST_AL)
    return z["media"], z["desv"]


# ---------------------------------------------------------------- red

def codificador(escalas, d: int = 32, ancho: int = 32):
    """Red convolucional sobre los parches de las escalas elegidas (índices de ESCALAS): una rama
    por escala (3 convoluciones con paso 2, de 32 x 32 a 4 x 4, y una capa lineal sobre el mapa
    aplanado, que conserva dónde está cada cosa respecto al centro) y una capa que las une en un
    vector de d valores. Normaliza con la media y desviación de los puntos al azar."""
    import torch
    import torch.nn as nn

    class Codificador(nn.Module):
        def __init__(self):
            super().__init__()
            m, s = normalizacion()
            self.esc = list(escalas)
            self.register_buffer("media", torch.tensor(m[self.esc], dtype=torch.float32)[None, :, :, None, None])
            self.register_buffer("desv", torch.tensor(s[self.esc], dtype=torch.float32)[None, :, :, None, None])
            C = len(CAPAS)

            def rama():
                return nn.Sequential(
                    nn.Conv2d(C, ancho, 3, padding=1), nn.GroupNorm(4, ancho), nn.GELU(),
                    nn.Conv2d(ancho, ancho, 3, stride=2, padding=1), nn.GroupNorm(4, ancho), nn.GELU(),
                    nn.Conv2d(ancho, 2 * ancho, 3, stride=2, padding=1), nn.GroupNorm(4, 2 * ancho), nn.GELU(),
                    nn.Conv2d(2 * ancho, 2 * ancho, 3, stride=2, padding=1), nn.GroupNorm(4, 2 * ancho), nn.GELU(),
                    nn.Flatten(), nn.Linear(2 * ancho * 16, d), nn.GELU())
            self.ramas = nn.ModuleList([rama() for _ in self.esc])
            self.union = nn.Linear(d * len(self.esc), d)
            self.d = d

        def forward(self, P):
            """P: (B, len(ESCALAS), C, N, N); recorte al azar de LADO x LADO al entrenar, el central
            al evaluar."""
            P = (P[:, self.esc].float() - self.media) / self.desv
            B = P.shape[0]
            if self.training:
                o = torch.randint(0, 2 * MARGEN + 1, (B, 2), device=P.device)
            else:
                o = torch.full((B, 2), MARGEN, device=P.device)
            ar = torch.arange(LADO, device=P.device)
            fil, col = o[:, 0, None] + ar, o[:, 1, None] + ar
            P = P.permute(0, 3, 4, 1, 2)[torch.arange(B, device=P.device)[:, None, None], fil[:, :, None], col[:, None, :]]
            P = P.permute(0, 3, 4, 1, 2)  # (B, S, C, LADO, LADO)
            return self.union(torch.cat([r(P[:, k]) for k, r in enumerate(self.ramas)], -1))

    return Codificador()


def nombre_escalas(escalas) -> str:
    return "-".join(str(ESCALAS[i]) for i in escalas)


def indices_escalas(texto: str) -> list:
    """'9' o '1-3-9-27' (km) -> índices de ESCALAS."""
    return [ESCALAS.index(int(k)) for k in texto.split("-")]


def preentrenar(texto: str, epocas: int = 60, semilla: int = 0) -> None:
    """Codificador + cabeza lineal que predice la climatología AROME del punto (OBJETIVOS
    normalizados) desde sus parches. Validación: 1 de cada 10 teselas de 1°, fuera del
    entrenamiento. Guarda el codificador en cache/codificador_<escalas>.pt."""
    import torch
    import torch.nn as nn
    epocas, semilla = int(epocas), int(semilla)
    torch.manual_seed(semilla)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(DEST_AL)
    esc = indices_escalas(texto)
    P = torch.from_numpy(z["P"])
    Y = z["Y"]
    ym, ys = Y.mean(0), Y.std(0)
    Y = torch.from_numpy((Y - ym) / ys)
    tes = np.floor(z["pts"][:, 0]) * 1000 + np.floor(z["pts"][:, 1])
    val = np.isin(tes, np.unique(tes)[::10])
    iv, ie = np.flatnonzero(val), np.flatnonzero(~val)
    cod = codificador(esc).to(disp)
    cab = nn.Linear(cod.d, Y.shape[1]).to(disp)
    params = list(cod.parameters()) + list(cab.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    pasos = epocas * (len(ie) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=pasos, pct_start=0.05)
    rng = np.random.default_rng(semilla)
    mejor, estado = np.inf, None
    for ep in range(epocas):
        cod.train()
        for b in np.array_split(rng.permutation(ie), len(ie) // 128):
            loss = ((cab(cod(P[b].to(disp))) - Y[b].to(disp)) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        cod.eval()
        with torch.no_grad():
            pv = torch.cat([cab(cod(P[b].to(disp))).cpu() for b in np.array_split(iv, max(1, len(iv) // 512))])
        err = ((pv - Y[iv]) ** 2).mean(0).numpy()  # objetivos normalizados: 1 - err ~ R²
        if err.mean() < mejor:
            mejor, estado = err.mean(), {k: v.detach().cpu().clone() for k, v in cod.state_dict().items()}
            r2 = 1 - err
        if ep % 5 == 0 or ep == epocas - 1:
            print(f"época {ep:2d} entrenamiento {loss.item():.3f} validación {err.mean():.3f}", flush=True)
    import clima_arome
    print("R² en validación: " + " ".join(f"{n}={v:.2f}" for n, v in zip(clima_arome.OBJETIVOS, r2)), flush=True)
    torch.save({"estado": estado, "escalas": esc, "r2": r2.tolist()}, c.CACHE / f"codificador_{nombre_escalas(esc)}.pt")


if __name__ == "__main__":
    {"estaciones": estaciones, "aleatorios": aleatorios, "preentrenar": preentrenar}[sys.argv[1]](*sys.argv[2:])
