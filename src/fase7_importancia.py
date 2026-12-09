"""Fase 7B: importancia por permutación POR GRUPOS de entradas del modelo BASE (sin reentrenar).

Para cada fold k y cada semilla se carga runs/lstm_fold{k}_seed{s}_*/model_epoch030.pt y se predice en las
cuencas de prueba del fold con las entradas intactas (referencia) y con un grupo de entradas perturbado:
  - grupos dinámicos (series): cada serie del grupo se DESPLAZA en el tiempo de forma circular, con un
    desfase aleatorio por cuenca de entre 1 y N−1 años (el mismo para todas las variables del grupo, para no
    romper su relación física: p. ej. tmin y tmax siguen juntas). Así la variable conserva su distribución
    y su estacionalidad aproximada, pero pierde la sincronía con el caudal.
  - grupos estáticos (atributos): se PERMUTAN entre las cuencas de prueba del fold (todas las columnas del
    grupo con la misma permutación, para conservar la coherencia interna del grupo).
La perturbación se hace en una copia de los datos de entrada (data/processed/cache_07/perm/), con la misma
semilla aleatoria para las 3 semillas del modelo, de modo que se puede promediar sus predicciones (ensamble).
El escalado es el del entrenamiento (train_data_scaler.yml de cada corrida): no se toca.

Uso (desde la raíz del proyecto):
    python -m src.fase7_importancia --folds 0 --semillas 42      # estimación de tiempo
    python -m src.fase7_importancia                              # todo (reanudable: salta lo ya guardado)
Salida: data/processed/cache_07/perm_pred/fold{k}_seed{s}_{grupo}.parquet (fecha × cuenca)
"""
import argparse
import shutil
import time

import numpy as np
import pandas as pd
import xarray as xr

from src.corridas import N_FOLDS, SEMILLAS
from src.datos import RAIZ
from src.entrenar_cv import corrida_terminada

DATOS = RAIZ / "data" / "processed" / "nh"
CACHE = RAIZ / "data" / "processed" / "cache_07"
PRED = CACHE / "perm_pred"
SEMILLA_PERM = 2026

GRUPOS_DINAMICOS = {
    "Rainfall": ["prec_pisco"],
    "Temperature & energy": ["tmin", "tmax", "pet_pt", "srad", "vprp"],
}
GRUPOS_ESTATICOS = {
    "Climate attributes": ["p_mean", "pet_mean", "aridity", "p_seasonality", "high_prec_freq", "high_prec_dur",
                           "low_prec_freq", "low_prec_dur"],
    "Topography": ["log_area", "elev_mean", "slope_mean"],
    "Land cover": ["forest_perc", "agricul_perc", "non_forest_perc", "glacier_perc", "water_body_perc"],
    "Geology": ["geol_porosity", "geol_permeability", "carbonate_rocks_perc"],
    "Reservoirs": ["log_reservoir_n"],
}
GRUPOS = ["Reference"] + list(GRUPOS_DINAMICOS) + list(GRUPOS_ESTATICOS)


def slug(grupo):
    return grupo.lower().replace(" & ", "_").replace(" ", "_")


def preparar_datos(fold, grupo, prueba):
    """Escribe la copia perturbada de las entradas de las cuencas de prueba y devuelve su carpeta."""
    carpeta = CACHE / "perm" / f"fold{fold}_{slug(grupo)}"
    # La perturbación es determinista (semilla fija): si la copia ya está completa, se reutiliza.
    # (En Windows, borrar la carpeta puede fallar con "Access denied" si otro proceso la tuvo abierta.)
    listos = [carpeta / "attributes" / "camels_pe_attributes.csv"] + [carpeta / "time_series" / f"{g}.nc" for g in prueba]
    if all(f.exists() for f in listos):
        return carpeta
    (carpeta / "time_series").mkdir(parents=True, exist_ok=True)
    (carpeta / "attributes").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEMILLA_PERM + 100 * fold + GRUPOS.index(grupo))
    attrs = pd.read_csv(DATOS / "attributes" / "camels_pe_attributes.csv", dtype={"gauge_id": str})
    if grupo in GRUPOS_ESTATICOS:
        cols = GRUPOS_ESTATICOS[grupo]
        idx = attrs.index[attrs.gauge_id.isin(prueba)].to_numpy()
        # permutación sin puntos fijos (ninguna cuenca conserva sus propios atributos)
        while True:
            perm = rng.permutation(idx)
            if not np.any(perm == idx):
                break
        attrs.loc[idx, cols] = attrs.loc[perm, cols].to_numpy()
    attrs.to_csv(carpeta / "attributes" / "camels_pe_attributes.csv", index=False)
    for g in prueba:
        ds = xr.load_dataset(DATOS / "time_series" / f"{g}.nc")
        if grupo in GRUPOS_DINAMICOS:
            n = ds.sizes["date"]
            desfase = int(rng.integers(365, n - 365))
            for v in GRUPOS_DINAMICOS[grupo]:
                ds[v] = ds[v].roll(date=desfase, roll_coords=False)
        ds.to_netcdf(carpeta / "time_series" / f"{g}.nc")
    return carpeta


def predecir(run, datos, archivo_cuencas):
    """Predicción del modelo de la época 30 con otra carpeta de datos -> DataFrame fecha × cuenca."""
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config
    cfg = Config(run / "config.yml")
    cfg.update_config({"data_dir": str(datos), "test_basin_file": str(archivo_cuencas), "device": "cuda:0",
                       "num_workers": 0})
    tester = get_tester(cfg=cfg, run_dir=run, period="test", init_model=True)
    res = tester.evaluate(epoch=30, save_results=False, metrics=[])
    return pd.DataFrame({g: d["1D"]["xr"]["flow_obs_sim"].isel(time_step=0).to_series() for g, d in res.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
    p.add_argument("--semillas", type=int, nargs="*", default=SEMILLAS)
    a = p.parse_args()
    PRED.mkdir(parents=True, exist_ok=True)
    t_total = time.time()
    for fold in a.folds:
        archivo_cuencas = RAIZ / "configs" / "folds" / f"fold_{fold}_test.txt"
        prueba = archivo_cuencas.read_text().split()
        for grupo in GRUPOS:
            pendientes = [s for s in a.semillas if not (PRED / f"fold{fold}_seed{s}_{slug(grupo)}.parquet").exists()]
            if not pendientes:
                continue
            datos = DATOS if grupo == "Reference" else preparar_datos(fold, grupo, prueba)
            for s in pendientes:
                t0 = time.time()
                run = corrida_terminada(f"lstm_fold{fold}_seed{s}", 30)
                pred = predecir(run, datos, archivo_cuencas)
                pred.to_parquet(PRED / f"fold{fold}_seed{s}_{slug(grupo)}.parquet")
                print(f"fold {fold} seed {s} {grupo:22s} {time.time() - t0:5.0f} s", flush=True)
    print(f"TOTAL {(time.time() - t_total) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
