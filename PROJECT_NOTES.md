# Project notes

Decisions referenced in the code comments (which are written in Spanish). The text states when each rule was fixed
relative to the results; analyses marked as exploratory (post hoc) are not part of the preregistered comparisons.

## Terminology
Baseline LSTM; E1 (peak-weighted loss); E2 (CMAL); temporal LSTM (spatiotemporal validation); donor transfer
(nearest donor, most similar donor); regional correction factor; frequency basins. Internal method names in the code
and tables (`Base LSTM (ensemble)`, `E1 nsepeak`, `E2 CMAL ...`, `single factor (CV)`) correspond to these terms.

## Data and basin selection
- CAMELS-PE v2.0 (136 gauges; daily data 1981–2025). Target: `flow_obs` (mm/d). `flow_sim` (PISCO-ARNOVIC v1.1) is
  used only as a *gauged reference*. According to the dataset authors, the model was calibrated at 43 gauges
  (1981–2020) and regionalized by similarity; no separate bias correction is described. In 121 of 136 basins its KGE
  components α and β lie within 1 ± 0.05, and the median |α − 1| is 0.014 over the full record but 0.063 before 2021
  and 0.143 after (101 basins), with deviations of opposite sign; this pattern is not explained by the available
  documentation.
- Training basins (104): ≥ 5 hydrological years with ≥ 90% of days observed, `reservoir_dor` ≤ 20%, `adh_ratio` ≤ 10%
  (`data/processed/cuencas_entrenamiento.csv`).
- Valid year for annual maxima: the four wettest months ≥ 90% observed and the whole year ≥ 70% observed.
  Frequency basins: test basins with ≥ 15 valid years (45 basins). Q100 is the primary design statistic; Q50 is a
  secondary check.

## Leakage-free spatial cross-validation
- Overlap = upstream/downstream relation (tree from `downstream_gauge_id`; agrees with the geometries in 355/355
  nested pairs). 47 units without shared area, 5 folds balanced by drainage region; the 9 main-stem gauges larger
  than 75,000 km² are excluded from the spatial cross-validation (`configs/folds/`). 0 leakage conflicts.

## Experiments
- Baseline LSTM: NSE* loss. E1: peak-weighted NSE*, w(F) = (1 + 9F⁴)/2.8 (`src/perdidas.py`). E2: CMAL head
  (3 asymmetric Laplace components, 100 samples/day). Same folds, seeds (42, 43, 44), and hyperparameters (fixed
  before training, not tuned); ensemble = mean of the three seeds.
- **Rule for E2 annual maxima (fixed before any E2 result was examined):** never take the annual maximum of a sampled
  trajectory. Evaluate three deterministic hydrographs: daily mean, daily median, and a daily quantile
  q ∈ {0.50, 0.75, 0.90} chosen by cross-validation across folds (the q whose uncorrected Q100 median error is
  closest to 0 in the other folds).
- Success criterion (fixed in advance): median Q100 error within ±25% without losing more than 0.05 of median daily KGE.
- Regional correction factor: median of ln(Q_mod/Q_obs) in the other four folds, per method and return period.
- **EXPLORATORY (post hoc):** daily quantiles q = 0.95, 0.975, 0.99 of E2 (`07_expl_e2_cuantiles_altos.csv`, Fig. S3).

## Statistical testing
- Families F1–F3 were defined before the Holm-adjusted p-values were computed:
  - F1 (primary, daily, 95 basins): each LSTM {baseline, E1, E2 mean, E2 median} vs each donor {nearest, most similar}.
  - F2 (primary, design, 45 basins): each corrected LSTM vs each corrected donor, |Q100 error|.
  - F3 (secondary): E1 and the three E2 hydrographs vs the baseline (daily KGE, uncorrected and corrected Q100).
- Holm is applied within each family, separately for the sign test and the Wilcoxon test (`src/fase7_estadistica.py`).

## Spatiotemporal validation (preregistered before training)
- The baseline configuration was retrained (`configs/base_temporal.yml`, prefix `temp`) with three training periods,
  01/01/1982–31/08/2016, 01/09/2017–31/08/2022, and 01/09/2023–31/12/2025, so that no streamflow target of the
  hydrological years 2016-09-01–2017-08-31 (2017 coastal El Niño) and 2022-09-01–2023-08-31 (2023 Cyclone Yaku) is
  used in any basin; these years enter only as inputs. `src/verificar_temporal.py` checks this automatically in every
  run (`results/verification/`).
- Evaluation only in the test basins of each fold and only in the two held-out years; a year counts in a basin if its
  four wettest months have ≥ 90% of days observed (`results/tables/08_temporal_anios_validos.csv`, fixed in the
  preregistration). Unit of analysis: the basin (mean of its valid years); 91 basins (49 Pacific, 35 Atlantic,
  7 Titicaca).
- Families: F4 (six tests, n = 91: temporal LSTM vs each donor in 1 − KGE and |peak error|, and vs the original
  baseline in both) and F4-Pac (the four donor tests in the 49 Pacific basins). One-sample sign test for peak
  underestimation (H-T2), outside the families.
- The paired KGE difference (temporal minus original baseline) is reported instead of comparing marginal medians.

## Hardware and software
- Baseline LSTM and temporal LSTM: NVIDIA RTX 4060 Laptop GPU (8 GB), torch 2.14.1+cu126.
- E1: NVIDIA A40 (cloud), torch 2.8.0+cu128. E2: A40 (13 runs) and RTX 4060 (2 runs retrained with
  `configs/e2_cmal_nan.yml` after a non-finite loss on the A40; 0 batches were skipped).
- GPU operations are not bitwise deterministic: reruns reproduce results statistically, not exactly.
- **numpy pitfall:** install torch with `--no-deps` from the PyTorch index; otherwise pip replaces numpy with a version
  that breaks pandas 3 (segmentation fault in `pd.date_range`).
