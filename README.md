# Leaf wetness at fields without a sensor

Code for the article *Leaf wetness duration at fields without a sensor: a regional model driven by
operational weather forecasts and terrain, with uncertainty and regionalisation analysis*
(submitted to Environmental Modelling & Software).

The model estimates hourly leaf wetness at any point of a region using only operational numerical
weather prediction (ECMWF IFS and Météo-France AROME France HD, retrieved from Open-Meteo) and a
description of the surrounding terrain (Copernicus GLO-90 and ESA WorldCover). It combines a causal
recurrent network (GRU) with a convolutional terrain encoder and a LightGBM model, and is evaluated
on 51 MeteoGalicia stations under spatial hold-out and leave-one-year-out validation (2024-2026).

## Layout

```
app/                         sensor data parsers and quality checks (FieldClimate Excel files)
humedad_foliar/dl/
  datos_dl.py                station data (AgroClim, FieldClimate) on a common hourly grid, with QC
  meteogalicia.py            download and preparation of the MeteoGalicia open data
  comun_dl.py                shared loading, sensor reliability flags and data split
  contexto.py                station groups for the spatial hold-out
  nwp.py                     IFS and AROME series at each station (Open-Meteo Historical Forecast API)
  terreno.py                 13 scalar terrain indices (Copernicus GLO-90)
  parche.py                  multi-scale terrain patches and pretraining of the terrain encoder
  clima_arome.py             AROME climatology used as the pretraining target
  balance.py, era5.py        energy balance of a flat plate (published baseline)
  secuencia.py               recurrent network: inputs, training and prediction
  sin_estacion.py            published and calibrated baselines, LightGBM, ensemble and evaluation
  techo.py, fallos.py        helpers imported by the above
  mapa.py                    1 km map of Galicia and its spatial validation
  incertidumbre.py           reliability, member spread and regionalisation analyses
  figuras_ems.py             tables and figures of the article
herramientas/                maintenance scripts (not needed to run the model)
```

Comments and command-line options are in Spanish. Several options of `secuencia.py` belong to other
experiments and are not used in the article; the ones used are listed below.

## Requirements

Python 3.12 and the packages in `requirements.txt`. Training was run on a Linux workstation with
64 GB of RAM and an NVIDIA GPU with 12 GB of memory. Each training process needs about 18 GB of RAM,
so at most two should run in parallel on such a machine.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

All commands are run from the repository root. Intermediate files go to `humedad_foliar/dl/cache/`,
results to `humedad_foliar/resultados/dl/` and the article figures to `paper/figures_ems/`.

## Data

| Data | Source | Access |
|---|---|---|
| MeteoGalicia hourly observations, including leaf wetness | MeteoGalicia open data service | Public, downloaded by `meteogalicia.py` |
| ECMWF IFS HRES and AROME France HD forecasts | Open-Meteo Historical Forecast API (CC BY 4.0) | Public, downloaded by `nwp.py` and `mapa.py` |
| AROME France HD gridded archive (2023) | Open-Meteo archive on AWS | Public, downloaded by `clima_arome.py` |
| Copernicus GLO-90 DEM | Copernicus / OpenTopography (AWS tiles) | Public, downloaded by `terreno.py` and `parche.py` |
| ESA WorldCover 10 m 2021 | ESA (AWS) | Public, downloaded by `parche.py` |
| AgroClim stations (France), training only | INRAE AgroClim | On request to the provider; place the `.tab` files in `humedad_foliar/datos_agroclim/` |
| FieldClimate stations (Galicia), training only | Station owners | On request; place the Excel exports in `humedad_foliar/datos/` and `humedad_foliar/datos_2026/` |

## Pipeline

1. Station data and MeteoGalicia:

   ```
   .venv/bin/python humedad_foliar/dl/datos_dl.py
   .venv/bin/python humedad_foliar/dl/meteogalicia.py descargar
   .venv/bin/python humedad_foliar/dl/meteogalicia.py procesar
   ```

2. Weather model inputs and terrain at the stations:

   ```
   .venv/bin/python humedad_foliar/dl/nwp.py descargar
   .venv/bin/python humedad_foliar/dl/nwp.py procesar
   .venv/bin/python humedad_foliar/dl/nwp.py descargar arome
   .venv/bin/python humedad_foliar/dl/nwp.py procesar arome
   .venv/bin/python humedad_foliar/dl/terreno.py
   .venv/bin/python humedad_foliar/dl/parche.py estaciones
   ```

3. Pretraining of the terrain encoder on the AROME climatology (20 000 random land points):

   ```
   .venv/bin/python humedad_foliar/dl/clima_arome.py
   .venv/bin/python humedad_foliar/dl/parche.py aleatorios 20000
   .venv/bin/python humedad_foliar/dl/parche.py preentrenar 1-3-9-27
   ```

4. Recurrent network (full version), for each held-out group `G` in 0-4, seed `S` in 0-2 and test
   year (2026 without `--mg-test`, 2024 and 2025 with it):

   ```
   .venv/bin/python humedad_foliar/dl/secuencia.py --modelo gru --nwp --arome \
       --parche 1-3-9-27 --parche-pre --cortes 2023,2023,2024 --cortes-ga 2023,2023,2025 \
       --val 2022 --mg --desde 2017 --grupo G --semilla S [--mg-test 2024|2025]
   ```

   The variants of the ablation drop `--arome` and/or the patch options, or replace the patches by
   `--terreno` (scalar indices).

5. Baselines, LightGBM, ensemble and evaluation, for each test year (partitions `g`, `g24`, `g25`):

   ```
   .venv/bin/python humedad_foliar/dl/sin_estacion.py --particion g \
       --extra arome_par1-3-9-27_cpre --conjunto gru_arome_par1-3-9-27_cpre
   ```

   The single-seed ablation of the article uses `--particion g --semillas 0
   --extra par9_cpre,par1-3-9-27_cpre,arome_par1-3-9-27_cpre`.

6. Regional map (network retrained on all stations, without `--grupo`, seeds 0-2):

   ```
   .venv/bin/python humedad_foliar/dl/mapa.py rejilla
   .venv/bin/python humedad_foliar/dl/mapa.py nwp ifs 2026-04-24 2026-09-30
   .venv/bin/python humedad_foliar/dl/mapa.py nwp arome 2026-04-24 2026-09-30
   .venv/bin/python humedad_foliar/dl/mapa.py parches
   .venv/bin/python humedad_foliar/dl/mapa.py predecir \
       gru_nwp_arome_par1-3-9-27_cpre_c2023-2023-2024_cga2023-2023-2025_v2022_mg_d2017 2026-04-24 2026-09-30
   .venv/bin/python humedad_foliar/dl/mapa.py espacial \
       gru_nwp_arome_par1-3-9-27_cpre_c2023-2023-2024_cga2023-2023-2025_v2022_mg_d2017 2026-09-30
   ```

7. Uncertainty, regionalisation and article figures:

   ```
   .venv/bin/python humedad_foliar/dl/incertidumbre.py fiabilidad
   .venv/bin/python humedad_foliar/dl/incertidumbre.py dispersion
   .venv/bin/python humedad_foliar/dl/incertidumbre.py region
   .venv/bin/python humedad_foliar/dl/incertidumbre.py mapa
   .venv/bin/python humedad_foliar/dl/figuras_ems.py todas
.venv/bin/python humedad_foliar/dl/figuras_ems.py tablas
   ```

## Web map of the last week

`humedad_foliar/dl/web/` publishes an interactive map of Galicia with the hourly leaf wetness
probability of the last 7 days, updated every 3 hours by GitHub Actions
(`.github/workflows/mapa.yml`) and served with GitHub Pages. It is a research prototype, not an
operational service.

- `preparar.py` (run once, on the machine with the trained models and the terrain patches) writes
  `modelo/modelo.npz`: the 1 km grid, the 0.1° forecast points and, for each of the three seeds of
  the network trained on all stations, its normalisation, the weights of the recurrent part and the
  terrain vector that its encoder gives at every pixel. The runner therefore needs neither the
  patches nor a GPU.
- `actualizar.py` (run by the workflow, CPU only, about 5 minutes) downloads 14 days of IFS and
  AROME from the Open-Meteo Historical Forecast API, runs the network on every pixel and writes the
  last 168 hours as compressed byte arrays in `datos/`. Where AROME France HD has no data (its domain ends
  over the Costa da Morte, or a run is missing), DMI HARMONIE-AROME is used, blended over two
  0.1° grid steps so that no seam appears. Each deployment replaces the previous one,
  so no older data are kept.
- `sitio/` is the static page (Leaflet): layers of hourly probability, wet hours per day,
  disagreement between seeds, and AROME relative humidity and temperature; a time slider; and the
  hourly series of any point clicked on the map.

```
.venv/bin/python humedad_foliar/dl/web/preparar.py
.venv/bin/python humedad_foliar/dl/web/actualizar.py salida/     # local test; then serve salida/ with sitio/
```

## Licence

MIT, see `LICENSE`.

## Citation

If you use this code, please cite the article (reference to be added on publication).
