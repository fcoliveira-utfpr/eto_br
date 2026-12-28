# Spatiotemporal validation of XGBoost for daily reference evapotranspiration with limited weather data in Brazil

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![Model](https://img.shields.io/badge/model-XGBoost-e0282b) ![Reference](https://img.shields.io/badge/reference-FAO--56%20Penman--Monteith-4f7cac) ![Status](https://img.shields.io/badge/status-in%20development-fdc02f)

Code, results and figures of the article in preparation on estimating daily reference evapotranspiration (ETo) across Brazil when solar radiation, humidity or wind speed are not measured, and on what the resulting error means for irrigation design.

**Keywords:** reference evapotranspiration · FAO-56 Penman-Monteith · XGBoost · whale optimization algorithm · chicken swarm optimization · spatiotemporal cross-validation · irrigation design · Brazil

> **Status.** All results below come from the development data (1961–2015). The test data (192 stations in new regions and the years 2016–2020) have not been opened yet, so these numbers are not the final ones.

**Contents:** [Questions](#questions) · [Data](#data) · [Methods](#methods) · [Results](#results-so-far) · [Figures](#figures) · [Repository](#repository-layout) · [Reproduce](#how-to-reproduce) · [Cite](#citation-and-credits) · [License](#license)

## Questions

The FAO-56 Penman-Monteith (PM) equation needs temperature, humidity, solar radiation and wind speed. Many places lack one or more of them. This study asks:

1. How accurately can XGBoost estimate daily ETo from incomplete data, at sites and in years it has never seen?
2. Is it better to train one national model or one model per climate, biome or cluster?
3. Does the hybrid WOA-CSO optimizer beat common hyperparameter searches?
4. How much does the error change the ETo used to design irrigation systems?

## Data

| Source | Use |
|---|---|
| INMET weather stations, 1961–2020 | training and evaluation: Tmax, Tmin, relative humidity (RH), solar radiation (Rs), wind speed at 2 m (u₂) |
| BR-DWGD (Xavier et al., 2022), 1991–2020 normals | climate description of each site and Köppen classes; never used as daily training data |
| Copernicus GLO-30 | elevation at about 30 m |
| IBGE biomes, Natural Earth | regions and map borders |

Only days with all five variables observed are used, never gap-filled values. After quality control, **5,058,479 station-days from 965 stations** remain (98.6% of the initial records). The count of records removed by each rule is in [`dados/qualidade.csv`](dados/qualidade.csv).

## Methods

<p align="center"><img src="figures/flowchart_01_framework.png" width="70%" alt="Framework of the study in four steps: data, scenarios and structures, hyperparameter search, evaluation"></p>

**Target.** Daily ETo from the FAO-56 PM equation with all five variables observed.

**Input scenarios.** All of them also receive extraterrestrial radiation and elevation. Coordinates and station codes are not used as inputs.

| Scenario | Measured variables | Inputs from previous days |
|---|---|---|
| T | Tmax, Tmin | yes |
| T + RH | Tmax, Tmin, RH | yes |
| T + RH + u₂ | Tmax, Tmin, RH, u₂ | yes |
| T + Rs | Tmax, Tmin, Rs | no |
| T + RH + Rs | Tmax, Tmin, RH, Rs | no |
| All | the five variables (control) | no |

**Benchmarks.** Hargreaves-Samani, Priestley-Taylor and PM with the missing variables estimated. The strongest one, *PM with normals*, uses the monthly climatological wind speed and a calibrated radiation coefficient.

**Model structures.** National model; national model with region as an input (Köppen climate, biome or k-means cluster); national model with climate normals; correction of the PM estimate; and one model per region.

**Hyperparameter search.** Grid, random, Bayesian, WOA, CSO and stage-wise WOA-CSO, each with 600 evaluations and five seeds (grid search is deterministic).

**Validation.** Stations are grouped into 3° × 3° blocks, so neighbouring stations never fall on both sides of a split.

| Type | What is new to the model | Rounds |
|---|---|---|
| Spatial | sites | 5 |
| Temporal | years | 5 |
| Spatiotemporal | sites and years | 25 |

<p align="center"><img src="figures/flowchart_03_cross_validation.png" width="85%" alt="Station blocks and periods used for training and validation in each type of cross-validation"></p>

**Design ETo (P80).** The largest 10-day mean ETo of each year, then the 80th percentile across years: a value not exceeded in four out of five years. Design crop evapotranspiration is ETc = Kc × P80. With a constant Kc, the percentage error is the same for any crop.

## Results so far

### Cross-validation

XGBoost before hyperparameter tuning; the same 674,930 records in the three types. RMSE in mm d⁻¹.

| Scenario | R² spatial | R² temporal | R² spatiotemporal | RMSE spatiotemporal (95% CI) | RMSE of PM with normals |
|---|---|---|---|---|---|
| T | 0.776 | 0.799 | 0.773 | 0.692 (0.667–0.719) | 0.818 |
| T + RH | 0.855 | 0.871 | 0.853 | 0.557 (0.537–0.579) | 0.687 |
| T + RH + u₂ | 0.913 | 0.916 | 0.911 | 0.434 (0.422–0.447) | 0.576 |
| T + Rs | 0.927 | 0.940 | 0.926 | 0.394 (0.357–0.433) | 0.457 |
| T + RH + Rs | 0.954 | 0.963 | 0.953 | 0.316 (0.281–0.353) | 0.319 |
| All | 0.999 | 0.999 | 0.999 | 0.051 (0.048–0.054) | 0 (is the reference) |

- New sites are harder to predict than new years.
- When all variables are measured, the PM equation should be used directly.

### Model structure

A single national model with climate normals had a lower error than one model per climate in the five scenarios with missing variables. In T + RH + Rs, the best option was to let XGBoost correct the PM estimate.

### Optimizers

RMSE of the internal validation (three spatial folds on a 199,710-record sample), mean of five seeds. These values are not comparable with the table above, which uses other records.

| Method | T | T + RH + Rs |
|---|---|---|
| Untuned XGBoost | 0.6961 | 0.2729 |
| Grid | 0.6903 | 0.2674 |
| Random | 0.6910 | 0.2679 |
| Bayesian | 0.6898 | 0.2677 |
| WOA | 0.6901 | 0.2681 |
| CSO | 0.6901 | 0.2672 |
| WOA-CSO | 0.6899 | 0.2675 |

Tuning reduced the RMSE by 0.9% (T) and 2.0% (T + RH + Rs). The six methods differed by at most 0.3%.

### Irrigation design

Error of the P80 design ETo at 202 stations with at least ten valid years, estimated by models that never saw the region of the station.

| Scenario | Mean error, PM with normals | Mean error, XGBoost | Mean absolute error, XGBoost | Mean absolute error with peak correction |
|---|---|---|---|---|
| T | −6.7% | −6.4% | 7.4% | 5.3% |
| T + RH | −5.2% | −3.7% | 5.8% | 5.1% |
| T + RH + u₂ | −3.5% | −2.1% | 2.8% | 2.2% |
| T + Rs | −3.4% | −2.1% | 4.3% | 4.2% |
| T + RH + Rs | −1.9% | −0.9% | 3.6% | 3.6% |

Missing variables lead to underestimated peaks. The correction multiplies P80 by a national factor (about 1.07 in scenario T), calculated without the stations being evaluated.

<p align="center"><img src="figures/result_15_design_eto.png" width="85%" alt="Error of the design ETo by input scenario and method"></p>

## Figures

All figures are in [`figures/`](figures/) (PNG, 300 dpi, in English).

| Files | Content |
|---|---|
| `map_01` to `map_04` | stations and partitions, Köppen climates, biomes and clusters, climate normals and ETo |
| `map_05`, `map_06` | RMSE by station and gain over PM |
| `flowchart_01` to `flowchart_03` | framework, choice of method by available data, types of cross-validation |
| `data_01` to `data_03` | correlations, ETo by climate and month, stations per year |
| `result_01`, `result_02` | PM against XGBoost, error distributions by climate |
| `result_03`, `result_04`, `result_13` | comparison of model structures |
| `result_05` | optimizers |
| `result_06` to `result_08` | Taylor diagrams, density scatter plots, daily series |
| `result_09`, `result_10` | SHAP values, effect of previous days |
| `result_11`, `result_12` | error by climate and month, constant wind of 2 m s⁻¹ |
| `result_14`, `result_15` | cross-validation types, design ETo (P80) |

## Repository layout

```
scripts/          steps of the study, in numerical order
  01_koppen.py               Köppen map from the 1991–2020 normals
  02_publicar_dem.py         30 m elevation tiles (runs on GitHub Actions)
  03_extrair.py              station records from Google Earth Engine
  04_qualidade.py            quality control and reference ETo
  05_particoes.py            regions, spatial blocks and test stations
  06_referencias.py          benchmark methods
  07_estrutura.py            model structures
  08_otimizar.py             hyperparameter search
  09_memoria.py              inputs from previous days
  10_vento2.py               constant wind of 2 m/s
  11_validacao_cruzada.py    spatial, temporal and spatiotemporal validation
  12_eto_projeto.py          design ETo (P80) and its error
  altitude.py                reads elevation for an area or for points
otimizacao/       WOA, CSO, WOA-CSO and the other optimizers
code/             figures and maps
figures/          figures of the article
dados/            result tables (CSV) and small inputs
tests/            tests of the optimizers
```

Code comments, file names and column names are in Portuguese.

### Result tables

| File in `dados/` | Content |
|---|---|
| `referencias.csv` | error of the benchmark methods |
| `estrutura.csv` | model structures, with 95% intervals |
| `otimizacao.csv` | optimizers |
| `validacao_cruzada.csv` | the three types of cross-validation |
| `eto_projeto.csv`, `eto_projeto_estacoes.csv` | design ETo error, overall and by station |
| `erros_estacao.csv`, `erros_grupo.csv` | error by station, climate, biome and month |
| `koppen_1991-2020.nc` | Köppen classes at 0.1° |

### Releases

| Release | Content |
|---|---|
| [`dem30-v1`](https://github.com/fcoliveira-utfpr/eto_br/releases/tag/dem30-v1) | elevation in 1° × 1° tiles (GeoTIFF, int16, m, EPSG:4326). `dem30_S26_W052.tif` covers 26° S to 25° S and 52° W to 51° W. It is a surface model: it includes tree canopy and buildings |
| [`treino-v1`](https://github.com/fcoliveira-utfpr/eto_br/releases/tag/treino-v1), [`treino-v2`](https://github.com/fcoliveira-utfpr/eto_br/releases/tag/treino-v2) | training sample of 199,710 records; v2 adds the previous days |
| [`otimizacao-v1`](https://github.com/fcoliveira-utfpr/eto_br/releases/tag/otimizacao-v1), [`otimizacao-v2`](https://github.com/fcoliveira-utfpr/eto_br/releases/tag/otimizacao-v2) | results of each hyperparameter search |

## How to reproduce

```bash
git clone https://github.com/fcoliveira-utfpr/eto_br.git
cd eto_br
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest

pytest -q tests                                       # optimizers
python code/graficos.py validacao eto_projeto         # figures from the published tables
```

A hyperparameter search can be repeated with the public sample (scenario, method, seed):

```bash
gh release download treino-v1 -R fcoliveira-utfpr/eto_br -D sample
python scripts/08_otimizar.py --rodar T WOA-CSO 1 --dados sample/treino_amostra.parquet --saida results
```

Scripts 03 to 07 and 09 to 12 need the full station table, which is not distributed here. Script 03 builds it from Google Earth Engine and requires access to the station asset. The normals come from BR-DWGD.

## Citation and credits

> Oliveira FC et al. Spatiotemporal validation of XGBoost for daily reference evapotranspiration with limited weather data in Brazil. In preparation.

- **Stations:** Instituto Nacional de Meteorologia (INMET).
- **Climate normals:** Xavier AC, Scanlon BR, King CW, Alves AI (2022) New improved Brazilian daily weather gridded data (1961–2020). *International Journal of Climatology* 42(16):8390–8404. https://doi.org/10.1002/joc.7731
- **Reference hybrid method:** Wu Z et al. (2027) Optimizing XGBoost with hybrid intelligent algorithm for reference crop evapotranspiration estimation across four climate zones in China. *Agricultural Water Management* 339:110987.
- **Biomes:** IBGE, through the geobr package. **Map borders:** Natural Earth (public domain).
- **Elevation:** produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved. The original values were rounded to whole metres.

## License

The code is released under the [MIT License](LICENSE). It does not cover third-party data (INMET, BR-DWGD, Copernicus, IBGE, Natural Earth), which keep the terms of their providers.
