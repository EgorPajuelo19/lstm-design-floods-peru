"""Convierte CAMELS-PE v2.0 al formato GenericDataset de NeuralHydrology.

Estructura que genera (NeuralHydrology la lee con `dataset: generic`):

    data/processed/nh/
        time_series/<gauge_id>.nc        un netCDF por cuenca, dimensión 'date'
        attributes/camels_pe_attributes.csv   una fila por cuenca, columna 1 = gauge_id
    configs/folds/fold_<k>_train.txt     listas de cuencas por grupo espacial
    configs/folds/fold_<k>_test.txt
    configs/folds/temporal_only.txt      troncales (solo validación temporal)

Uso (desde la raíz del proyecto, local o Colab):
    python -m src.preparar_neuralhydrology
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.datos import CAMELS, RAIZ, cargar_atributos, cargar_serie

# --- Variables -------------------------------------------------------------------
ENTRADAS_DINAMICAS = ["prec_pisco", "tmin", "tmax", "pet_pt", "srad", "vprp"]
OBJETIVO = ["flow_obs"]

# Atributos que SÍ existen en una cuenca sin aforo (geografía, clima, suelo, cobertura,
# presas). NO se usa hydrological_signatures.csv (se calcula con caudal observado) ni
# hydrological_signatures_sim.csv (viene de flow_sim, que fue corregido con observaciones).
ARCHIVOS_ATRIBUTOS = [
    "climatic_indices.csv",
    "topographic_attributes.csv",
    "land_cover_attributes.csv",
    "geologic_attributes.csv",
    "soil_attributes.csv",
    "human_intervention_attributes.csv",
]
# Dentro de human_intervention, dos columnas se dividen entre el caudal anual OBSERVADO:
# tampoco existirían en una cuenca sin aforo.
ATRIBUTOS_CON_CAUDAL_OBSERVADO = ["reservoir_dor", "adh_ratio"]

# --- Rutas -------------------------------------------------------------------------
NH = RAIZ / "data" / "processed" / "nh"
CARPETA_FOLDS = RAIZ / "configs" / "folds"
LISTA_ENTRENAMIENTO = RAIZ / "data" / "processed" / "cuencas_entrenamiento.csv"
TABLA_FOLDS = RAIZ / "results" / "tables" / "01_spatial_folds_proposal.csv"


def escribir_series(ids, carpeta=NH / "time_series"):
    """Escribe un netCDF por cuenca con las entradas dinámicas y el objetivo."""
    carpeta.mkdir(parents=True, exist_ok=True)
    resumen = []
    for gid in ids:
        df = cargar_serie(gid, ENTRADAS_DINAMICAS + OBJETIVO).astype("float32")
        df.index.name = "date"  # NeuralHydrology espera la dimensión temporal 'date'
        # Las forzantes deben estar completas: si faltara un día, el LSTM no puede usar esa secuencia
        faltan = df[ENTRADAS_DINAMICAS].isna().sum().sum()
        if faltan:
            raise ValueError(f"{gid}: {faltan} valores faltantes en las forzantes")
        ds = xr.Dataset.from_dataframe(df)
        ds.attrs["source"] = "CAMELS-PE v2.0 (Llauca et al., 2026)"
        ds.to_netcdf(carpeta / f"{gid}.nc")
        resumen.append({"gauge_id": gid, "dias": len(df),
                        "dias_con_caudal": int(df[OBJETIVO[0]].notna().sum())})
    return pd.DataFrame(resumen)


def escribir_atributos(ids, carpeta=NH / "attributes"):
    """Une los atributos numéricos permitidos en un solo CSV (gauge_id como primera columna).

    Se guarda en un único archivo porque NeuralHydrology exige que, si hay varios CSV,
    no repitan nombres de columna. Se agregan dos transformaciones logarítmicas: el área y
    el número de presas tienen distribuciones muy asimétricas (de 100 a 900 000 km²).
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla = cargar_atributos(ARCHIVOS_ATRIBUTOS).set_index("gauge_id").loc[list(ids)]
    tabla = tabla.select_dtypes("number").drop(columns=ATRIBUTOS_CON_CAUDAL_OBSERVADO)
    tabla["log_area"] = np.log10(tabla["area"])
    tabla["log_reservoir_n"] = np.log10(1 + tabla["reservoir_n"])
    tabla.index.name = "gauge_id"
    tabla.to_csv(carpeta / "camels_pe_attributes.csv", float_format="%.6g")
    return tabla


def escribir_folds(carpeta=CARPETA_FOLDS):
    """Listas train/test por grupo espacial a partir de la propuesta aprobada en la Fase 1.

    - test del grupo k: cuencas 'cv' con fold == k
    - train del grupo k: el resto de cuencas 'cv' (las troncales NO entran: contienen
      a subcuencas que están en prueba, ver src/validacion.py)
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(TABLA_FOLDS)
    cv = folds[folds.rol_espacial == "cv"].copy()
    cv["fold"] = cv["fold"].astype(int)
    filas = []
    for k in sorted(cv.fold.unique()):
        prueba = sorted(cv.gauge_id[cv.fold == k])
        entrena = sorted(cv.gauge_id[cv.fold != k])
        assert not set(prueba) & set(entrena)
        (carpeta / f"fold_{k}_test.txt").write_text("\n".join(prueba) + "\n")
        (carpeta / f"fold_{k}_train.txt").write_text("\n".join(entrena) + "\n")
        filas.append({"fold": k, "n_train": len(entrena), "n_test": len(prueba)})
    troncales = sorted(folds.gauge_id[folds.rol_espacial == "temporal_only"])
    (carpeta / "temporal_only.txt").write_text("\n".join(troncales) + "\n")
    # Lista completa (104): útil para la validación temporal y para entrenar el modelo final
    todas = sorted(pd.read_csv(LISTA_ENTRENAMIENTO).gauge_id)
    (carpeta / "all_training_basins.txt").write_text("\n".join(todas) + "\n")
    return pd.DataFrame(filas)


def main():
    ids = pd.read_csv(LISTA_ENTRENAMIENTO).gauge_id.tolist()
    print(f"Cuencas a convertir: {len(ids)}")
    series = escribir_series(ids)
    print(f"netCDF escritos: {len(series)} | días con caudal (mediana): {series.dias_con_caudal.median():.0f}")
    attrs = escribir_atributos(ids)
    print(f"Atributos: {attrs.shape[1]} columnas numéricas -> {NH / 'attributes'}")
    print(escribir_folds().to_string(index=False))


if __name__ == "__main__":
    main()
