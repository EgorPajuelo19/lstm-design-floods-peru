"""Fase 3 (sin reentrenar): ensamble de semillas del LSTM y benchmarks sin aforo por cuenca donante.

1. Ensamble: promedia las predicciones de las 3 semillas por cuenca (runs/*/test/model_epoch030/)
   y recalcula NSE, KGE, PBIAS y FHV. Lo compara con la media de las métricas por semilla.
2. Benchmark sin aforo: cada cuenca de prueba recibe el caudal observado (mm/d) de una cuenca de
   ENTRENAMIENTO de su mismo fold (el mm/d ya es caudal escalado por área):
     (a) donante cercano  = menor distancia entre centroides de cuenca (km);
     (b) donante similar  = menor distancia euclidiana en los 20 atributos estáticos del LSTM,
                            estandarizados con la media y la desviación de las cuencas de entrenamiento.
   Los días sin dato del donante se rellenan con el siguiente donante de la lista (mismo criterio).
   Regla de cero fuga: los donantes salen solo de fold_k_train.txt y se verifica que ninguno comparta
   área (aguas arriba/abajo) con la cuenca de prueba.
3. flow_sim se incluye solo como "referencia con aforo" (ver PROJECT_NOTES.md).

Todas las métricas de una cuenca se calculan sobre los MISMOS días (observado y todos los modelos con dato).

Uso (desde la raíz del proyecto):  python -m src.comparacion_fase3
"""
import pickle

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from src.datos import CAMELS, RAIZ, cargar_estaciones, cargar_serie
from src.metricas import fhv, kge, nse, pbias
from src.validacion import construir_arbol, solapados

N_FOLDS = 5
INICIO, FIN = "1982-01-01", "2025-12-31"
TABLAS = RAIZ / "results" / "tables"
FIGURAS = RAIZ / "results" / "figures"
METRICAS = ["NSE", "KGE", "PBIAS", "FHV"]

# Nombres de los modelos en tablas y figuras (en inglés)
LSTM_ENS = "LSTM ensemble"
DON_CERCA = "Donor: nearest"
DON_SIMIL = "Donor: most similar"
FLOW_SIM = "flow_sim (gauged reference)"


def leer_folds():
    """Diccionario fold -> (lista de entrenamiento, lista de prueba)."""
    carpeta = RAIZ / "configs" / "folds"
    return {k: ((carpeta / f"fold_{k}_train.txt").read_text().split(),
                (carpeta / f"fold_{k}_test.txt").read_text().split()) for k in range(N_FOLDS)}


def leer_predicciones_lstm():
    """DataFrame largo: basin, seed, date, sim (predicciones del LSTM en las cuencas de prueba)."""
    partes = []
    for run in sorted((RAIZ / "runs").glob("lstm_fold*_seed*_*")):
        archivo = run / "test" / "model_epoch030" / "test_results.p"
        if not archivo.exists():
            continue
        semilla = int(run.name.split("_seed")[1].split("_")[0])
        with open(archivo, "rb") as f:
            res = pickle.load(f)
        for cuenca, d in res.items():
            s = d["1D"]["xr"]["flow_obs_sim"].isel(time_step=0).to_series()
            partes.append(pd.DataFrame({"basin": cuenca, "seed": semilla, "date": s.index, "sim": s.values}))
    return pd.concat(partes, ignore_index=True)


def atributos_estaticos():
    """Los 20 atributos estáticos del LSTM (configs/base_lstm.yml), por cuenca."""
    cfg = YAML().load((RAIZ / "configs" / "base_lstm.yml").read_text(encoding="utf-8"))
    tabla = pd.read_csv(RAIZ / "data" / "processed" / "nh" / "attributes" / "camels_pe_attributes.csv",
                        dtype={"gauge_id": str}).set_index("gauge_id")
    return tabla[list(cfg["static_attributes"])].astype(float)


def centroides_km():
    """Centroides de las cuencas en coordenadas proyectadas (km), para distancias geográficas."""
    cuencas = gpd.read_file(CAMELS / "04_geospatial" / "camels_pe_catchments.gpkg")
    # UTM 18S cubre el centro del Perú; el error de distancia entre cuencas es pequeño para ordenar vecinos
    c = cuencas.to_crs(32718).set_index("gauge_id").geometry.centroid
    return pd.DataFrame({"x": c.x / 1000, "y": c.y / 1000})


def ordenar_donantes(folds, estaciones):
    """Para cada cuenca de prueba, lista ordenada de donantes por cercanía y por similitud."""
    attrs = atributos_estaticos()
    xy = centroides_km()
    ancestros, descendientes = construir_arbol(estaciones)
    orden, filas = {}, []
    for k, (entrena, prueba) in folds.items():
        # Estandarizar con las cuencas de entrenamiento de este fold (no se usa información de prueba)
        media, desv = attrs.loc[entrena].mean(), attrs.loc[entrena].std()
        z = (attrs - media) / desv
        for g in prueba:
            prohibidas = solapados(g, ancestros, descendientes)
            candidatos = [h for h in entrena if h not in prohibidas]
            assert len(candidatos) == len(entrena), f"Fuga: {g} comparte área con el entrenamiento"
            d_geo = np.hypot(xy.loc[candidatos, "x"] - xy.loc[g, "x"], xy.loc[candidatos, "y"] - xy.loc[g, "y"])
            d_att = np.sqrt(((z.loc[candidatos] - z.loc[g]) ** 2).sum(axis=1))
            orden[g] = {DON_CERCA: d_geo.sort_values().index.tolist(),
                        DON_SIMIL: d_att.sort_values().index.tolist()}
            filas.append({"basin": g, "fold": k,
                          "donor_nearest": d_geo.idxmin(), "dist_km": round(d_geo.min(), 1),
                          "donor_similar": d_att.idxmin(), "attr_distance": round(d_att.min(), 3)})
    return orden, pd.DataFrame(filas)


def serie_donante(lista, caudales):
    """Caudal del primer donante; sus vacíos se rellenan con el siguiente, y así sucesivamente."""
    serie = caudales[lista[0]].copy()
    for h in lista[1:]:
        if not serie.isna().any():
            break
        serie = serie.fillna(caudales[h])
    frac_primero = caudales[lista[0]].notna().mean()
    return serie, frac_primero


def calcular(obs, sim):
    return {"NSE": nse(obs, sim), "KGE": kge(obs, sim), "PBIAS": pbias(obs, sim), "FHV": fhv(obs, sim)}


def main():
    estaciones = cargar_estaciones()
    region = estaciones.set_index("gauge_id").gauge_region
    folds = leer_folds()
    fold_de = {g: k for k, (_, prueba) in folds.items() for g in prueba}
    todas = sorted({g for e, p in folds.values() for g in e + p})
    frecuencia = set(pd.read_csv(RAIZ / "data" / "processed" / "cuencas_frecuencia.csv").gauge_id)

    print("Leyendo series observadas y flow_sim...")
    fechas = pd.date_range(INICIO, FIN, freq="D")
    obs_todas, fsim = {}, {}
    for g in todas:
        s = cargar_serie(g, ["flow_obs", "flow_sim"]).reindex(fechas)
        obs_todas[g], fsim[g] = s.flow_obs, s.flow_sim
    caudales = pd.DataFrame(obs_todas)

    print("Leyendo predicciones del LSTM...")
    pred = leer_predicciones_lstm()
    pred = pred.pivot_table(index="date", columns=["basin", "seed"], values="sim").reindex(fechas)
    semillas = sorted(pred.columns.get_level_values("seed").unique())

    print("Eligiendo donantes...")
    orden, donantes = ordenar_donantes(folds, estaciones)

    filas = []
    for g in sorted(fold_de):
        obs = caudales[g]
        sims = {f"LSTM seed {s}": pred[(g, s)] for s in semillas}
        sims[LSTM_ENS] = pred[g].mean(axis=1)          # ensamble = promedio de las predicciones
        for nombre in (DON_CERCA, DON_SIMIL):
            sims[nombre], frac = serie_donante(orden[g][nombre], caudales)
            donantes.loc[donantes.basin == g, f"{nombre}_first_donor_coverage"] = round(frac, 3)
        sims[FLOW_SIM] = fsim[g]
        # Mismos días para todos: observado y todos los modelos con dato
        mascara = obs.notna()
        for s in sims.values():
            mascara &= s.notna()
        for nombre, s in sims.items():
            filas.append({"basin": g, "fold": fold_de[g], "region": region[g],
                          "frequency_basin": g in frecuencia, "model": nombre,
                          "n_days": int(mascara.sum()), **calcular(obs[mascara], s[mascara])})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(TABLAS / "03_benchmark_metrics_by_basin.csv", index=False)
    donantes.to_csv(TABLAS / "03_donors.csv", index=False)

    # --- 1. Ensamble frente a la media por semilla --------------------------------------------
    por_semilla = (tabla[tabla.model.str.startswith("LSTM seed")]
                   .groupby("model")[METRICAS].median())
    ens = tabla[tabla.model == LSTM_ENS][METRICAS].median()
    comp = pd.DataFrame({"seeds_mean": por_semilla.mean(), "seeds_std": por_semilla.std(),
                         "ensemble": ens}).round(3)
    comp["ensemble_minus_seeds"] = (comp.ensemble - comp.seeds_mean).round(3)
    comp.index.name = "metric"
    comp.to_csv(TABLAS / "03_ensemble_vs_seeds.csv")
    print("\nEnsamble frente a semillas (mediana entre cuencas):\n", comp)

    # --- 3. Resumen por vertiente ---------------------------------------------------------------
    modelos = [LSTM_ENS, DON_CERCA, DON_SIMIL, FLOW_SIM]
    sub = tabla[tabla.model.isin(modelos)]
    grupos = {"All": sub, **{r: sub[sub.region == r] for r in ["Pacific", "Atlantic", "Titicaca"]},
              "Frequency basins": sub[sub.frequency_basin]}
    resumen = []
    for nombre_g, d in grupos.items():
        for m in modelos:
            x = d[d.model == m]
            resumen.append({"group": nombre_g, "model": m, "n_basins": len(x),
                            **{f"{c}_median": x[c].median() for c in METRICAS},
                            "KGE_p25": x.KGE.quantile(0.25), "KGE_p75": x.KGE.quantile(0.75),
                            "frac_KGE_gt_0": (x.KGE > 0).mean(), "frac_KGE_gt_0.5": (x.KGE > 0.5).mean()})
    resumen = pd.DataFrame(resumen).round(3)
    resumen.to_csv(TABLAS / "03_benchmark_summary_by_region.csv", index=False)
    print("\nResumen:\n", resumen[["group", "model", "n_basins", "KGE_median", "NSE_median",
                                   "PBIAS_median", "FHV_median", "frac_KGE_gt_0.5"]].to_string(index=False))

    # Victorias por cuenca del LSTM frente a cada donante
    piv = sub.pivot(index="basin", columns="model", values="KGE")
    for d in (DON_CERCA, DON_SIMIL):
        print(f"LSTM ensemble > {d}: {(piv[LSTM_ENS] > piv[d]).sum()}/{len(piv)} cuencas")

    # --- Figura: distribución acumulada del KGE --------------------------------------------------
    estilos = {LSTM_ENS: dict(color="#1f4e9c", lw=2.2),
               DON_CERCA: dict(color="#d9822b", lw=1.6),
               DON_SIMIL: dict(color="#2e8b57", lw=1.6),
               FLOW_SIM: dict(color="0.45", lw=1.4, ls="--")}
    paneles = ["All", "Pacific", "Atlantic", "Titicaca"]
    fig, ejes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, p in zip(ejes, paneles):
        d = grupos[p]
        for m in modelos:
            k = np.sort(d[d.model == m].KGE.values)
            y = np.arange(1, len(k) + 1) / len(k)
            ax.step(np.clip(k, -1, 1), y, where="post", label=m, **estilos[m])
        ax.set_xlim(-1, 1)
        ax.axvline(0, color="0.8", lw=0.8, zorder=0)
        ax.set_title(f"{p} (n = {d.basin.nunique()})")
        ax.set_xlabel("KGE (values < −1 shown at −1)")
        ax.grid(alpha=0.3)
    ejes[0].set_ylabel("Cumulative fraction of test basins")
    ejes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Spatial cross-validation (ungauged mode): KGE of daily streamflow", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURAS / f"03_kge_cdf_by_region.{ext}", dpi=300, bbox_inches="tight")
    print("\nGuardado: 03_benchmark_metrics_by_basin.csv, 03_donors.csv, 03_ensemble_vs_seeds.csv,"
          " 03_benchmark_summary_by_region.csv, 03_kge_cdf_by_region.png/pdf")


if __name__ == "__main__":
    main()
