# Regional LSTM vs. donor transfer for design floods in ungauged Peruvian basins

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24989958.svg)](https://doi.org/10.5281/zenodo.24989958)

Code, configuration files, result tables, and supplemental figures for the manuscript

> Pajuelo Solis, E. L. *Does Daily Skill Translate into Design Floods? A Leakage-Free Evaluation of Regional LSTM
> Networks against Donor Transfer in Ungauged Basins of Peru.* Manuscript prepared for the *Journal of Hydrologic
> Engineering* (ASCE).

The study trains a regional long short-term memory (LSTM) network on CAMELS-PE v2.0 and evaluates it in 95 ungauged
test basins with a spatial cross-validation in which no test basin shares drainage area with a training basin. Three
LSTM variants — the **baseline LSTM**, **E1 (peak-weighted loss)**, and **E2 (CMAL)**, a probabilistic output — are
compared with **donor transfer** (nearest donor and most similar donor) for daily streamflow and for design floods,
chiefly the 100-year flood (Q100, primary statistic; Q50 is a secondary check), in the 45 **frequency basins** (test
basins with at least 15 valid years of annual maxima). Design floods are evaluated before and after a cross-validated
**regional correction factor**, and all comparisons use paired tests with the Holm correction. A **spatiotemporal
validation** retrains the baseline LSTM without the observed streamflow of the hydrological years 2016–2017 (2017
coastal El Niño) and 2022–2023 (2023 Cyclone Yaku) in any basin and evaluates it in those years.

## Main results (from `results/tables/`)

- **Daily streamflow (95 basins):** median KGE 0.46–0.48 for the LSTM variants vs. 0.23 for donor transfer; the eight
  LSTM-vs-donor comparisons remain significant after the Holm correction (`07_holm_pruebas.csv`, family F1).
- **Uncorrected Q100 (45 basins, GEV):** every LSTM variant underestimates Q100 (median error −42% to −56%), whereas
  donors overestimate it (+33% to +59%). Neither E1 nor E2 reduced this bias.
- **Corrected Q100:** the regional correction factor removes the bias of all methods (median errors −8% to +4%).
  The corrected LSTM variants have lower median absolute errors than the corrected donors (31%–42% vs. 49%–52%), but
  none of these differences survives the Holm correction (family F2): the LSTM has not been shown to be better than
  donor transfer for design floods (`05_E1E2_summary.csv`, `07_holm_pruebas.csv`).
- **Spatiotemporal validation (2017 and 2023):** withholding these years from training did not change daily skill
  (paired KGE difference +0.002), so the spatial evaluation showed no sign of inflation from the shared climatic
  period. In those years the LSTM outperformed donors nationwide in most tests, but in the 49 Pacific basins no
  comparison was significant (family F4-Pac) (`08_temporal_holm.csv`).
- Analyses marked **exploratory (post hoc)** — the high daily quantiles of E2 in `07_expl_e2_cuantiles_altos.csv` and
  Fig. S3 — are not part of the preregistered comparisons.

## Contents

| Folder | Content |
|---|---|
| `src/` | Python modules (data preparation, training, evaluation, frequency analysis, statistics, figures). Comments are in Spanish. |
| `configs/` | NeuralHydrology templates: `base_lstm.yml` (baseline LSTM), `e1_nsepeak.yml` (E1), `e2_cmal.yml` and `e2_cmal_nan.yml` (E2), `base_temporal.yml` (spatiotemporal validation); `folds/` with the spatial folds; `runs/` with the input YAML of each run; `runs_executed/` with the exact `config.yml` saved by NeuralHydrology for each of the 60 runs used in the manuscript (baseline, E1, E2, and temporal; 5 folds × 3 seeds each). |
| `data/processed/` | Lists of training basins (104) and frequency basins. |
| `results/tables/` | All result tables (CSV) used in the manuscript. `manuscript/` holds the CSV behind Table 1 (`Table1a_data_summary.csv`) and Tables S1–S3 (`Table1b_static_attributes.csv`, `Table2_model_configuration.csv`, `Table3_main_results_holm.csv`); Table 2 (spatiotemporal validation) is built from `08_temporal_holm.csv`. File names keep the numbering of the first draft. |
| `results/verification/` | Automatic leakage check of the 15 temporal runs (no streamflow target of the held-out years was used). |
| `Supplemental_Materials.pdf` | Supplemental Materials of the manuscript as a single document: title page, Figs. S1–S9 with their captions, and Tables S1–S3 (added in v1.1.0; Table S3 since v1.2.0). |
| `results/figures/supplementary/` | Figs. S1–S9 as separate files (PDF and PNG). |
| `notebooks/` | Exploration and basin selection (`01_exploracion.ipynb`); Colab training (`02_entrenamiento_colab.ipynb`). Outputs were cleared. |
| `cloud/` | Scripts used to train E1 and E2 on a cloud GPU (RunPod). |
| `PROJECT_NOTES.md` | Design decisions referenced in the code (preregistered rules, test families, hardware). |

Not included: the raw CAMELS-PE data (download them from Zenodo, see below), trained model weights, and daily test
predictions (about 2 GB for the probabilistic model alone); weights and predictions are available from the author
upon reasonable request.

## Requirements

- Python 3.12 and an NVIDIA GPU for training (inference and all statistics run on CPU).
- Install PyTorch first, **with `--no-deps`**, from the PyTorch index that matches your CUDA driver, e.g.

  ```bash
  pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 --no-deps
  pip install -r requirements.txt
  ```

  Without `--no-deps`, pip may replace numpy with a version that breaks pandas 3.

## Data

1. Download **CAMELS-PE v2.0** from Zenodo (version DOI [10.5281/zenodo.23890227](https://doi.org/10.5281/zenodo.23890227);
   file `CAMELS-PE_v2.0.zip`, MD5 `f154cf9cc4e7869d348dfdf5afa6d247`) and unzip it unchanged into
   `data/raw/CAMELS-PE/`. CAMELS-PE is distributed by its authors under CC BY 4.0.
2. For the maps only, download the Natural Earth 1:50m admin-0 countries file
   (`ne_50m_admin_0_countries.zip`, public domain, <https://www.naturalearthdata.com>) into
   `data/external/natural_earth/`.

## How to reproduce

All commands are run from the repository root. Each step writes the tables listed next to it.

```bash
# 1. Convert CAMELS-PE to NeuralHydrology format (data/processed/nh/)
python -m src.preparar_neuralhydrology

# 2. Train and evaluate 5 folds x 3 seeds (resumable; about 46 min per run on an RTX 4060)
python -m src.entrenar_cv                                                    # baseline LSTM  -> 03_lstm_spatial_cv_metrics.csv
python -m src.entrenar_cv --base configs/e1_nsepeak.yml   --prefijo e1      # E1             -> 05_E1_spatial_cv_metrics.csv
python -m src.entrenar_cv --base configs/e2_cmal.yml      --prefijo e2      # E2             -> 05_E2_spatial_cv_metrics.csv
python -m src.entrenar_cv --base configs/base_temporal.yml --prefijo temp   # temporal LSTM  -> 08_temporal_spatial_cv_metrics.csv
# Two E2 runs were retrained with configs/e2_cmal_nan.yml after a non-finite loss (see PROJECT_NOTES.md).
# The temporal runs check automatically that no target of the held-out years is used (src/verificar_temporal.py).

# 3. Benchmarks, frequency analysis, and regional correction
python -m src.comparacion_fase3      # seed ensemble and donor benchmarks           -> 03_*.csv
python -m src.fase6_frecuencia       # Q50/Q100 of the baseline LSTM (GEV, Gumbel)  -> 06_*.csv
python -m src.fase5_e0               # regional correction factor, baseline LSTM    -> 05_E0_*.csv
python -m src.fase5_e1e2             # E1 and E2 with the same pipeline             -> 05_E1E2_*.csv

# 4. Holm correction, sensitivity, exploratory analysis, and interpretation
python -m src.fase7_estadistica      # Holm families F1-F3, record-length sensitivity, exploratory E2 quantiles -> 07_holm_pruebas.csv, 07_sens_tamano_muestra.csv, 07_expl_e2_cuantiles_altos.csv
python -m src.fase7_importancia      # grouped permutation importance (GPU, about 75 min)
python -m src.fase7_interpretacion   # attributes vs. error, importance, maps, hydrographs -> 07_fase7_*.csv

# 5. Spatiotemporal validation (2017 and 2023)
python -m src.fase4_temporal         # families F4 and F4-Pac, peak errors -> 08_temporal_*.csv, Figs. S7-S8

# 6. Manuscript figures and tables
python -m src.figuras_manuscrito     # Figs. 1-6, Figs. S1-S6, results/tables/manuscript/*.csv
```

The spatial folds in `configs/folds/`, the basin lists in `data/processed/`, and the `00_` and `01_` tables (data
availability, basin selection, flow_sim diagnostics) were produced in `notebooks/01_exploracion.ipynb` with
`src/validacion.py`. `08_temporal_anios_validos.csv` lists the basin-years accepted in the spatiotemporal validation,
fixed in the preregistration with the wet-season rule of `src/datos.py` (four wettest months with ≥ 90% of days
observed); it is an input of `src/fase4_temporal.py`.

### Figures

| Manuscript | File / script |
|---|---|
| Fig. 1 | `src/figuras_manuscrito.py` (`fig1_area_estudio`) |
| Figs. 2–3 | `src/figuras_manuscrito.py` (`fig4_cdf_kge`, `fig5_q100`) |
| Figs. 4–5 | `src/fase7_interpretacion.py` (`figura_atributos`, `figura_hidrogramas`), called from `src/figuras_manuscrito.py` |
| Fig. S1 | `FigS1_data_availability` — `src/figuras_manuscrito.py` (`fig3_disponibilidad`) |
| Fig. S2 | `FigS2_flow_sim_alpha_beta` — `src/figuras_manuscrito.py` (`figS1_flow_sim`) |
| Fig. S3 | `FigS3_workflow` — `src/figuras_manuscrito.py` (`fig2_esquema`) |
| Fig. S4 | `FigS4_sensitivity_record_length` — `src/figuras_manuscrito.py` (`figS2_sensibilidad`) |
| Figs. S5–S6 | `FigS5_temporal_hydrographs`, `FigS6_temporal_peak_error` — `src/fase4_temporal.py` |
| Fig. S7 | `FigS7_maps_kge_q100` — `src/fase7_interpretacion.py` (`figura_mapas`) |
| Fig. S8 | `FigS8_expl_e2_high_quantiles` (exploratory) — `src/figuras_manuscrito.py` (`figS3_cuantiles`) |
| Fig. S9 | `FigS9_q100_e2_mean_qcv` — `src/figuras_manuscrito.py` (`figS5_q100_resto`) |

Supplementary figures are numbered by first citation in the manuscript; the function names in `src/` keep the
numbering of the first draft.

## Hardware note

The baseline LSTM and the temporal LSTM were trained on an NVIDIA RTX 4060 Laptop GPU, E1 on an NVIDIA A40, and E2 on
the A40 (13 runs) and the RTX 4060 (2 runs). GPU computations are not bitwise deterministic, so reruns reproduce the
results statistically, not exactly.

## Citation

This repository is archived on Zenodo. The version cited in the manuscript is **v1.2.0**
(doi:[10.5281/zenodo.25015557](https://doi.org/10.5281/zenodo.25015557)); the badge above points to the concept DOI
(doi:[10.5281/zenodo.24989958](https://doi.org/10.5281/zenodo.24989958)), which always resolves to the latest version.
v1.1.0 (doi:[10.5281/zenodo.25013875](https://doi.org/10.5281/zenodo.25013875)) adds the Supplemental Materials as a single
document (`Supplemental_Materials.pdf`); code, configurations, and result tables are unchanged from v1.0.0
(doi:[10.5281/zenodo.24989959](https://doi.org/10.5281/zenodo.24989959)).
v1.2.0: Table 3 moved to the Supplemental Materials as Table S3; tables at ≥10 pt. The manuscript figures were
reformatted to the ASCE minimum text size (plain tick labels and slash units; formatting only, same data), so
`src/estilo.py`, `src/figuras_manuscrito.py`, and `src/fase7_interpretacion.py` changed accordingly.
See `CITATION.cff`. Please also cite CAMELS-PE: the dataset (Llauca et al., 2026, version 2.0,
doi:[10.5281/zenodo.23890227](https://doi.org/10.5281/zenodo.23890227)) and its description (Llauca et al., 2026,
Earth System Science Data Discussions, doi:[10.5194/essd-2026-386](https://doi.org/10.5194/essd-2026-386)).

## License

- Code: MIT License (see `LICENSE`).
- Result tables and figures (`results/`): Creative Commons Attribution 4.0 International (CC BY 4.0,
  <https://creativecommons.org/licenses/by/4.0/>).

The result tables and figures are derived from CAMELS-PE v2.0 (Llauca, H., Montesinos-Caceres, C.,
Gutierrez-Reynaga, M., and Lavado-Casimiro, W., 2026, doi:10.5281/zenodo.23890227), used under CC BY 4.0. The
CAMELS-PE data themselves are not redistributed here.
