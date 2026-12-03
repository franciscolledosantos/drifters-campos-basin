# drifters-campos-basin

Code and result tables for the manuscript *Low-cost drift forecasts for search and rescue and oil spills in the Campos Basin, Brazil* (Lledo dos Santos, Ferreira, Silva, Maciel and Poleto; submitted to *Regional Studies in Marine Science*, 2026).

Hourly Global Drifter Program trajectories (146 drifters, 2005–2022, 3,834 forecasts of 72 h) in the Campos Basin are forecast 24–72 h ahead with GLORYS12 surface currents and ERA5 10-m winds, a windage calibrated by drogue state, a persisted initial error with exponential decay, and hybrid models (ridge regression, LightGBM, MLP and a Transformer reading the drifter's last 24 h) that learn the residual velocity (drifter minus modelled current). Validation holds out whole drifters and, as a stricter test, whole years; HYCOM GOFS 3.1 currents are a sensitivity test.

Main result (drifters held out): the mean 72-h separation falls from 40.8 km with currents alone to 37.3 km with calibrated windage and to 31.8 km with the persisted error, which needs no learned model. The Transformer reaches 30.1 km, and a ridge regression given the same 24-h history comes within 0.6 km of it, so the gain comes from the recent track of the object rather than from the architecture.

## Versions

- **v2.0.0** (configuration of the manuscript): GLORYS12 + ERA5 winds; drifter- and year-held-out runs; tables with drifter-bootstrap confidence intervals and paired differences (`resultados/*_v3*`); hyperparameter-sensitivity runs (`scripts/sensibilidade_hiperparametros.py`, `resultados/Tabela_sensibilidade_hiperparametros.md`); final Figs. 1–4 (`figuras/Fig*_main.png`, made by `scripts/figuras_v5.py`); full chain in `rodar_v3_tudo.sh`.
- **v1.0.0**: earlier configuration with NCEP/NCAR winds (kept in `resultados/` and `figuras/supplementary/` for comparison).

## Layout

| Folder | Content |
|---|---|
| `scripts/` | Forcing loaders (`forcantes.py`), forecast experiments (`deriva.py`), persisted-residual/linear baselines and permutation importance (`baselines_residuo.py`), tables, figures, HYCOM download, manuscript fillers and builder; `gwbench/deriva.py` holds the generic tested routines (now part of the author's HidroML benchmark) (RK2 integration, separation, Liu–Weisberg skill, windage, residual model) |
| `resultados/` | Per-forecast separations of every model and fold (`resultados_deriva_glorys_ncep_v2.csv` drifter-held-out, `_cvano_v2` year-held-out, `resultados_deriva.csv` HYCOM), summary tables with bootstrap CIs (`tabela_principal*.csv`, `tabela_baselines_residuo*.csv`), paired differences, decay constants, permutation importance, fold composition, gain maps. Also the working folder for the forecast trajectories `res_traj*_fold*.npy` (not redistributed) |
| `figuras/` | Figs. 1–4 of the manuscript (`Fig*_main.png`); `supplementary/` holds the diagnostic figures of the HYCOM run and of the year-held-out run produced by `analise.py` |

## Pipeline

1. Download the raw data to the repository root (see **Data**): `gdp.csv`, `glorys/glorys_*.nc`, `wind/uwnd_<year>.nc`, `wind/vwnd_<year>.nc` and, for the sensitivity test, `hycom/<yyyymm>_z0.nc` (`python3 scripts/get_hycom.py old` and `... new`).
2. `scripts/forcantes.py` — loads GLORYS12, HYCOM, NCEP/NCAR (and optionally ERA5) fields and interpolates them in time and space (imported by the other scripts).
3. `scripts/deriva.py` (or `scripts/rodadas.sh`) — physical, persistence and hybrid forecasts with 10-fold drifter-grouped (`CV=drifter`) or year-grouped (`CV=year`) validation; `FORC=glorys|hycom`, `VENTO=ncep|era5` → `resultados/resultados_deriva<tag>.csv`, `resultados/res_traj<tag>_fold<k>.npy`.
4. `scripts/analise.py <tag>` — drifter-cluster bootstrap, summary table, gain map and diagnostic figures → `tabela_principal<tag>.csv`, `mapa_ganho<tag>.csv`, `figuras/Fig*_<tag>.png`.
5. `scripts/baselines_residuo.py` (or `scripts/rodar_revisao17.sh drifter|year`) — persisted-residual variants (no decay, exponential decay, 24-h mean), ridge with/without history, LightGBM on 120k pairs, permutation importance → `baselines_residuo*.csv`, `decaimento_T*.csv`, `importancia_permutacao_lgbm_hist*.csv`, `composicao_dobras_ano.csv`.
6. `scripts/tabela_revisao.py [_cvano]` — table rows and paired differences for the new baselines → `tabela_baselines_residuo*.csv`, `diferencas_pareadas*.csv`.
7. `scripts/figuras_revisao.py` (v1.0.0) and `scripts/figuras_v5.py` (v2.0.0) — final Figs. 1–4 (`figuras/Fig*_main.png`).

For v2.0.0 the whole GLORYS12 + ERA5 chain (main runs by drifter and by year, residual baselines and hyperparameter sensitivity) is run by `rodar_v3_tudo.sh`; `scripts/tabelas_v3.py` and `scripts/tabelas_md_v3.py` build the tables with confidence intervals.
8. `scripts/preencher_manuscrito.py`, `pos_preencher.py`, `build_od_docx.py` — fill the numbers into the manuscript source and build the submission .docx (manuscript source not included).

Run the scripts from any working directory: every path is resolved relative to the script's own location (`os.path.dirname(__file__)`).

Code comments and some file names are in Portuguese (`resultados` = results, `figuras` = figures, `deriva` = drift, `forcantes` = forcings, `cvano` = year-held-out validation).

## Data

- **Drifters**: NOAA/AOML Global Drifter Program, quality-controlled hourly product (Elipot et al. 2016; https://www.aoml.noaa.gov/phod/gdp/), e.g. through the AOML ERDDAP server (dataset `drifter_hourly_qc`), box 25–20°S, 42.5–38.5°W, 2005–2022, exported as CSV with columns `ID,time,latitude,longitude,ve,vn,err_lat,err_lon,drogue_lost_date` (ERDDAP units row kept as line 2) and saved as `gdp.csv` (≈14 MB, not included). NOAA data are freely available; the file is omitted because of its size and to keep the authoritative source.
- **GLORYS12V1**: Copernicus Marine Service, `GLOBAL_MULTIYEAR_PHY_001_030` (daily means, `uo`/`vo`, surface level, 2005–2021) and the operational analysis of the same system, `GLOBAL_ANALYSISFORECAST_PHY_001_024`, for June–December 2022 (https://marine.copernicus.eu; free registration). Subset to 26–19°S, 43.5–37.5°W and save as `glorys/glorys_2005_2021.nc`, `glorys/glorys_2021_2022.nc`.
- **HYCOM GOFS 3.1** (sensitivity test): https://www.hycom.org, retrieved with `scripts/get_hycom.py` from the THREDDS NCSS of tds.hycom.org into `hycom/`.
- **Winds**: NCEP/NCAR Reanalysis 1, 10-m `uwnd`/`vwnd`, 6-hourly Gaussian grid (Kalnay et al. 1996; NOAA PSL, https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html), one file per year as `wind/uwnd_<year>.nc`, `wind/vwnd_<year>.nc`, 2005–2022 (v1.0.0). ERA5 hourly 10-m wind (Hersbach et al. 2020; Copernicus Climate Change Service Climate Data Store) as `era5/era5_vento10m_<year>.nc`, used with `VENTO=era5` (v2.0.0, main configuration).

Raw input files are **not** redistributed in this repository; they are large and/or belong to third parties. Download them from the sources above and place them as described, or start from the derived tables in `resultados/`.

## Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23470307.svg)](https://doi.org/10.5281/zenodo.23470307)

All versions: https://doi.org/10.5281/zenodo.23470307 (concept DOI, resolves to the latest release). Version v1.0.0: https://doi.org/10.5281/zenodo.23470308.

## Citation

See `CITATION.cff`. Licence: MIT.
