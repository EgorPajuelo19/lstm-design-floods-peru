"""Fase 5: evaluación de E1 (pérdida nsepeak) y E2 (cabeza CMAL) con EXACTAMENTE el proceso del modelo base.

Pasos (los mismos de la Fase 3b, la Fase 6 y E0, en un solo script para que todos los modelos usen
las mismas cuencas, los mismos días y los mismos años):
  1. Hidrogramas diarios en las 95 cuencas de prueba (validación espacial, 5 grupos):
       - Base y E1: ensamble = promedio de las predicciones de las 3 semillas (como en la Fase 3b).
       - E2 (REGLA PREREGISTRADA, PROJECT_NOTES.md): de las 100 muestras de cada día se saca un hidrograma
         determinista por semilla y luego se promedian las 3 semillas:
           (a) media diaria; (b) mediana diaria; (c) cuantil diario q elegido por validación cruzada.
         NUNCA se toma el máximo anual de una trayectoria de muestras.
       - Donantes cercano y similar (src.comparacion_fase3, cero fuga).
  2. Métricas diarias (NSE, KGE, PBIAS, FHV) sobre los MISMOS días para todos los modelos (Fase 3b).
  3. Q50 y Q100 en las 45 cuencas de frecuencia: mismos años válidos del observado, máximo anual de cada
     modelo sobre todos los días del año, GEV y Gumbel por L-momentos, IC95 del observado por bootstrap
     de 1000 (Fase 6).
  4. Cuantil q de E2 por CV: para el grupo k se elige, entre Q_CANDIDATOS, el q cuyo Q100 (GEV, sin
     corregir) tiene el error relativo mediano más cercano a 0 en las OTRAS 4 grupos.
  5. Corrección de E0 con factor único por CV (mediana del log-ratio en las otras folds, por T).
     Para E2 cuantil (CV) la corrección del grupo k usa el hidrograma del q_k en las otras folds, de modo
     que nada de lo que se aplica al grupo k depende de sus cuencas (sin fuga anidada).
  6. Pruebas pareadas (src.estadistica.prueba_pareada) del |error| de Q50/Q100 contra (i) el modelo base
     con la misma corrección y (ii) cada donante corregido con el factor único; y del 1 − KGE diario
     contra el modelo base.

Salidas (results/tables/, prefijo 05_E1E2_):
  05_E1E2_daily_metrics_by_basin.csv, 05_E1E2_design_floods_by_basin.csv, 05_E1E2_e2_quantile_choice.csv,
  05_E1E2_summary.csv (tabla final), figura 05_E1E2_q100_vs_obs.png/pdf.

Uso (desde la raíz del proyecto):  python -m src.fase5_e1e2
                                   python -m src.fase5_e1e2 --permitir_incompleto   (prueba con < 15 corridas)
"""
import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comparacion_fase3 import DON_CERCA, DON_SIMIL, calcular, leer_folds, ordenar_donantes, serie_donante
from src.corridas import N_FOLDS, SEMILLAS
from src.datos import RAIZ, anio_hidrologico, cargar_estaciones, cargar_serie, maximos_anuales
from src.entrenar_cv import corrida_terminada
from src.estadistica import prueba_pareada
from src.fase6_frecuencia import COBERTURA_MIN
from src.frecuencia import bootstrap_cuantiles, cuantiles

TABLAS = RAIZ / "results" / "tables"
FIGURAS = RAIZ / "results" / "figures"
INICIO, FIN = "1982-01-01", "2025-12-31"
EPOCAS = 30
T = (50, 100)
DISTRIBUCIONES = ("GEV", "Gumbel")
DIST_REF = "GEV"                       # la corrección y las pruebas usan GEV, como E0
Q_CANDIDATOS = (0.50, 0.75, 0.90)      # niveles de cuantil diario de E2 (PROJECT_NOTES.md); 0.50 = mediana
METRICAS = ["NSE", "KGE", "PBIAS", "FHV"]

# Nombres de los métodos en las tablas (en inglés)
BASE = "Base LSTM (ensemble)"
E1 = "E1 nsepeak (ensemble)"
E2_MEDIA = "E2 CMAL mean (ensemble)"
E2_MEDIANA = "E2 CMAL median (ensemble)"
E2_CV = "E2 CMAL quantile q-CV (ensemble)"
METODOS = [BASE, E1, E2_MEDIA, E2_MEDIANA, E2_CV, DON_CERCA, DON_SIMIL]
CORRECCIONES = ["none", "single factor (CV)"]


def nombre_cuantil(q):
    return f"E2 CMAL q{q:.2f} (ensemble)"


# Hardware de entrenamiento (PROJECT_NOTES.md, "Corridas en RunPod"): se verifica con allow_subsequent_nan_losses
HW_LAPTOP = "RTX 4060 Laptop (local)"
HW_A40 = "A40 (RunPod)"


def hardware_corrida(prefijo, run):
    if prefijo == "lstm":
        return HW_LAPTOP
    cfg = (run / "config.yml").read_text(encoding="utf-8")
    # Las 2 corridas de E2 reentrenadas en la laptop son las únicas con allow_subsequent_nan_losses
    return HW_LAPTOP if "allow_subsequent_nan_losses" in cfg else HW_A40


def leer_experimento(prefijo, reducciones, permitir_incompleto=False):
    """Lee runs/<prefijo>_fold*_seed*/test/model_epoch030/test_results.p.

    reducciones: dict nombre -> función que pasa el DataArray (date, samples) a una serie diaria;
    para salidas deterministas (base, E1) se usa la serie tal cual con el nombre 'sim'.
    Devuelve dict nombre -> DataFrame (date × (basin, seed)) y la lista de hardware de las corridas.
    """
    salida = {r: [] for r in reducciones}
    hardware = {}
    for fold in range(N_FOLDS):
        for semilla in SEMILLAS:
            run = corrida_terminada(f"{prefijo}_fold{fold}_seed{semilla}", EPOCAS)
            archivo = None if run is None else run / "test" / f"model_epoch{EPOCAS:03d}" / "test_results.p"
            if archivo is None or not archivo.exists():
                if permitir_incompleto:
                    print(f"  AVISO: falta {prefijo}_fold{fold}_seed{semilla}")
                    continue
                raise FileNotFoundError(f"Falta la corrida {prefijo}_fold{fold}_seed{semilla}")
            hardware[(fold, semilla)] = hardware_corrida(prefijo, run)
            with open(archivo, "rb") as f:
                res = pickle.load(f)
            for cuenca, d in res.items():
                da = d["1D"]["xr"]["flow_obs_sim"].isel(time_step=0)
                for nombre, fn in reducciones.items():
                    s = fn(da).to_series()
                    s.name = (cuenca, semilla)
                    salida[nombre].append(s)
            del res
    return {n: pd.concat(p, axis=1) for n, p in salida.items()}, hardware


def resumen_hardware(hw):
    cuenta = pd.Series(hw).value_counts()
    if len(cuenta) == 1:
        return cuenta.index[0]
    detalle = [f"{h} {n}/{len(hw)}" for h, n in cuenta.items()]
    raras = [f"fold{f} seed{s}" for (f, s), h in hw.items() if h == cuenta.index[-1]]
    return " + ".join(detalle) + f" ({', '.join(raras)})"


def ensamble(pred, cuencas, fechas):
    """Promedio de las semillas por cuenca -> DataFrame date × basin."""
    return pd.DataFrame({g: pred[g].mean(axis=1) for g in cuencas}).reindex(fechas)


def maximos_por_anio(s, anios):
    hy = anio_hidrologico(s.index)
    maximo = s.groupby(hy).max()
    dias = s.groupby(hy).size()
    cob = s.notna().groupby(hy).sum() / np.where(dias.index % 4 == 0, 366, 365)
    return maximo.reindex(anios), cob.reindex(anios).fillna(0) >= COBERTURA_MIN


def metricas_q(x, col):
    """Mismas métricas de E0 (src.fase5_e0.metricas)."""
    e = (x[col] - x.Q_obs) / x.Q_obs
    dentro = (x[col] >= x.Q_obs_lo95) & (x[col] <= x.Q_obs_hi95)
    return {"n_basins": len(x), "median_rel_error": e.median(), "median_abs_rel_error": e.abs().median(),
            "pct_underestimated": 100 * (e < 0).mean(), "n_within_obs_ci95": int(dentro.sum()),
            "iqr_log_ratio": np.subtract(*np.log(x[col] / x.Q_obs).quantile([0.75, 0.25]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--permitir_incompleto", action="store_true")
    a = p.parse_args()

    estaciones = cargar_estaciones()
    region = estaciones.set_index("gauge_id").gauge_region
    folds = leer_folds()
    fold_de = {g: k for k, (_, prueba) in folds.items() for g in prueba}
    prueba_todas = sorted(fold_de)
    todas = sorted({g for e, pr in folds.values() for g in e + pr})
    frec = pd.read_csv(RAIZ / "data" / "processed" / "cuencas_frecuencia.csv").set_index("gauge_id")
    cuencas_frec = sorted(set(frec.index) & set(fold_de))
    area = frec.area
    fechas = pd.date_range(INICIO, FIN, freq="D")

    # --- 1. Hidrogramas ---------------------------------------------------------------------
    print("Leyendo observados...")
    caudales = pd.DataFrame({g: cargar_serie(g, ["flow_obs"]).flow_obs for g in todas})
    print("Leyendo base, E1 y E2 (E2: 15 archivos de ~140 MB)...")
    det = {"sim": lambda da: da}
    red_e2 = {"mean": lambda da: da.mean("samples"), "median": lambda da: da.median("samples")}
    for q in Q_CANDIDATOS:
        if q != 0.5:
            red_e2[f"q{q:.2f}"] = lambda da, q=q: da.quantile(q, dim="samples").drop_vars("quantile")
    base, hw_base = leer_experimento("lstm", det, a.permitir_incompleto)
    e1, hw_e1 = leer_experimento("e1", det, a.permitir_incompleto)
    e2, hw_e2 = leer_experimento("e2", red_e2, a.permitir_incompleto)

    hid = {BASE: ensamble(base["sim"], prueba_todas, fechas),
           E1: ensamble(e1["sim"], prueba_todas, fechas),
           E2_MEDIA: ensamble(e2["mean"], prueba_todas, fechas),
           E2_MEDIANA: ensamble(e2["median"], prueba_todas, fechas)}
    for q in Q_CANDIDATOS:
        hid[nombre_cuantil(q)] = hid[E2_MEDIANA] if q == 0.5 else ensamble(e2[f"q{q:.2f}"], prueba_todas, fechas)
    orden, _ = ordenar_donantes(folds, estaciones)
    caud_rango = caudales.reindex(fechas)
    for nombre in (DON_CERCA, DON_SIMIL):
        hid[nombre] = pd.DataFrame({g: serie_donante(orden[g][nombre], caud_rango)[0] for g in prueba_todas})
    hardware = {BASE: resumen_hardware(hw_base), E1: resumen_hardware(hw_e1)}
    for m in (E2_MEDIA, E2_MEDIANA, E2_CV):
        hardware[m] = resumen_hardware(hw_e2)
    for m in (DON_CERCA, DON_SIMIL):
        hardware[m] = "none (observed-flow transfer, no training)"
    candidatos = [nombre_cuantil(q) for q in Q_CANDIDATOS]

    # --- 3. Máximos anuales y Q50/Q100 (Fase 6) ------------------------------------------------
    print("Análisis de frecuencia en", len(cuencas_frec), "cuencas...")
    modelos_frec = [BASE, E1, E2_MEDIA, E2_MEDIANA] + candidatos + [DON_CERCA, DON_SIMIL]
    modelos_frec = list(dict.fromkeys(modelos_frec))          # la mediana y q0.50 son el mismo hidrograma
    filas_q = []
    for g in cuencas_frec:
        am_obs = maximos_anuales(caudales[g])
        anios = am_obs.index[am_obs.valido]
        tabla, ok = {"Observed": am_obs.qmax.reindex(anios)}, pd.Series(True, index=anios)
        for m in modelos_frec:
            serie = hid[m][g]
            # serie completa del modelo (también fuera de 1982–2025 no hay predicción: igual que en la Fase 6)
            tabla[m], cob = maximos_por_anio(serie, anios)
            ok &= cob
        am = pd.DataFrame(tabla).loc[anios[ok.values]]
        factor = area[g] / 86.4   # mm/d -> m3/s
        for m in am.columns:
            x = am[m].values * factor
            for dist in DISTRIBUCIONES:
                qv = cuantiles(x, T, dist)
                ic = bootstrap_cuantiles(x, T, dist) if m == "Observed" else np.full((len(T), 2), np.nan)
                for i, t in enumerate(T):
                    filas_q.append({"basin": g, "fold": fold_de[g], "region": region[g], "n_years": len(x),
                                    "model": m, "distribution": dist, "T": t, "Q": qv[i],
                                    "Q_lo95": ic[i, 0], "Q_hi95": ic[i, 1]})
    q = pd.DataFrame(filas_q)
    ref = q[q.model == "Observed"].set_index(["basin", "distribution", "T"])[["Q", "Q_lo95", "Q_hi95"]]
    ref.columns = ["Q_obs", "Q_obs_lo95", "Q_obs_hi95"]
    q = q[q.model != "Observed"].join(ref, on=["basin", "distribution", "T"])
    q["log_ratio"] = np.log(q.Q / q.Q_obs)

    # --- 4. Cuantil de E2 elegido por CV (Q100 GEV sin corregir, otras folds) -----------------
    sel = q[(q.distribution == DIST_REF) & (q["T"] == 100) & q.model.isin(candidatos)]
    eleccion, q_de_fold = [], {}
    for k in range(N_FOLDS):
        otras = sel[sel.fold != k]
        sesgo = otras.groupby("model").apply(lambda d: ((d.Q - d.Q_obs) / d.Q_obs).median(), include_groups=False)
        mejor = sesgo.abs().idxmin()
        q_de_fold[k] = mejor
        eleccion.append({"fold": k, "chosen": mejor, "n_basins_other_folds": otras.basin.nunique(),
                         **{f"median_rel_error_q100_other_folds[{m}]": v for m, v in sesgo.items()}})
    eleccion = pd.DataFrame(eleccion)
    eleccion.round(4).to_csv(TABLAS / "05_E1E2_e2_quantile_choice.csv", index=False)
    print(eleccion[["fold", "chosen"]].to_string(index=False))
    # Hidrograma compuesto: cada cuenca de prueba usa el cuantil elegido para su grupo
    hid[E2_CV] = pd.DataFrame({g: hid[q_de_fold[fold_de[g]]][g] for g in prueba_todas})

    # --- 5. Corrección con factor único (CV) ----------------------------------------------------
    partes = []
    for (dist, t), d in q.groupby(["distribution", "T"]):
        for m in METODOS:
            for k in range(N_FOLDS):
                # Para E2 q-CV, el método del grupo k es el hidrograma de su cuantil q_k (en todas las folds)
                m_k = q_de_fold[k] if m == E2_CV else m
                dm = d[d.model == m_k]
                prueba, entrena = dm[dm.fold == k], dm[dm.fold != k]
                r_hat = entrena.log_ratio.median()
                x = prueba.copy()
                x["method"] = m
                x["source_hydrograph"] = m_k
                x["single_factor_log"] = r_hat
                x["Q_none"] = x.Q
                x["Q_single factor (CV)"] = x.Q / np.exp(r_hat)
                partes.append(x)
    res = pd.concat(partes, ignore_index=True).drop(columns=["model", "Q", "log_ratio"])
    res["hardware"] = res.method.map(hardware)
    for c in CORRECCIONES:
        res[f"rel_error_{c}"] = (res[f"Q_{c}"] - res.Q_obs) / res.Q_obs
    res.to_csv(TABLAS / "05_E1E2_design_floods_by_basin.csv", index=False)

    # --- 2. Métricas diarias (mismos días para todos los modelos) -------------------------------
    print("Métricas diarias...")
    filas_d = []
    obs_rango = caudales.reindex(fechas)
    for g in prueba_todas:
        obs = obs_rango[g]
        mascara = obs.notna()
        for m in METODOS:
            mascara &= hid[m][g].notna()
        for m in METODOS:
            filas_d.append({"basin": g, "fold": fold_de[g], "region": region[g],
                            "frequency_basin": g in cuencas_frec, "method": m, "hardware": hardware[m],
                            "n_days": int(mascara.sum()), **calcular(obs[mascara], hid[m][g][mascara])})
    diaria = pd.DataFrame(filas_d)
    diaria.to_csv(TABLAS / "05_E1E2_daily_metrics_by_basin.csv", index=False)

    # --- 6. Tabla final -------------------------------------------------------------------------
    kge = diaria.pivot(index="basin", columns="method", values="KGE")
    kge_f = kge.loc[cuencas_frec]
    filas = []
    for t in T:
        d = res[(res.distribution == DIST_REF) & (res["T"] == t)]
        err = {(m, c): d[d.method == m].set_index("basin")[f"rel_error_{c}"] for m in METODOS for c in CORRECCIONES}
        for m in METODOS:
            dd = diaria[diaria.method == m]
            for c in CORRECCIONES:
                fila = {"T": t, "method": m, "correction": c, "hardware": hardware[m],
                        **{f"daily_{x}_median_95": dd[x].median() for x in METRICAS},
                        "daily_KGE_median_45freq": kge_f[m].median(),
                        **metricas_q(d[d.method == m], f"Q_{c}")}
                # Pruebas pareadas del |error| de Q_T
                comparaciones = {"vs_base": (BASE, c), "vs_similar_cf": (DON_SIMIL, "single factor (CV)"),
                                 "vs_nearest_cf": (DON_CERCA, "single factor (CV)")}
                for pref, clave in comparaciones.items():
                    if clave == (m, c):
                        continue
                    r = prueba_pareada(err[(m, c)], err[clave].reindex(err[(m, c)].index))
                    fila.update({f"{pref}_{k}": v for k, v in r.items() if k != "n"})
                # Prueba pareada del 1 - KGE diario contra el modelo base (95 cuencas)
                if m != BASE:
                    r = prueba_pareada(1 - kge[m], 1 - kge[BASE])
                    fila.update({f"daily_KGE_vs_base_{k}": v for k, v in r.items() if k != "n"})
                filas.append(fila)
    resumen = pd.DataFrame(filas)
    # Criterio de éxito de la Fase 5: |error mediano Q100| <= 25 % y KGE diario >= KGE base − 0.05
    kge_base = resumen.loc[resumen.method == BASE, "daily_KGE_median_95"].iloc[0]
    resumen["success_bias_within_25pct"] = resumen.median_rel_error.abs() <= 0.25
    resumen["success_kge_loss_le_0.05"] = resumen.daily_KGE_median_95 >= kge_base - 0.05
    resumen["method"] = pd.Categorical(resumen.method, METODOS, ordered=True)
    resumen = resumen.sort_values(["T", "method", "correction"]).round(4)
    resumen.to_csv(TABLAS / "05_E1E2_summary.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["method", "correction", "daily_KGE_median_95", "daily_FHV_median_95", "median_rel_error",
            "median_abs_rel_error", "pct_underestimated", "n_within_obs_ci95", "iqr_log_ratio",
            "vs_base_wins", "vs_base_p_sign", "vs_similar_cf_wins", "vs_similar_cf_p_sign",
            "vs_similar_cf_median_diff_pp", "vs_nearest_cf_wins", "vs_nearest_cf_p_sign"]
    print(resumen[resumen["T"] == 100][cols].to_string(index=False))

    # --- Figura: Q100 (GEV) contra observado, sin corregir y corregido ---------------------------
    d100 = res[(res.distribution == DIST_REF) & (res["T"] == 100)]
    colores = {"Pacific": "#d9822b", "Atlantic": "#1f4e9c", "Titicaca": "#2e8b57"}
    vals = d100[[f"Q_{c}" for c in CORRECCIONES] + ["Q_obs"]]
    lim = (vals.min().min() * 0.5, vals.max().max() * 2)
    fig, ejes = plt.subplots(2, len(METODOS), figsize=(3.0 * len(METODOS), 6.6), sharex=True, sharey=True)
    for j, m in enumerate(METODOS):
        x = d100[d100.method == m]
        for i, c in enumerate(CORRECCIONES):
            ax, col = ejes[i, j], f"Q_{c}"
            ax.errorbar(x.Q_obs, x[col], xerr=[x.Q_obs - x.Q_obs_lo95, x.Q_obs_hi95 - x.Q_obs],
                        fmt="none", ecolor="0.8", lw=0.6, zorder=1)
            for r, cl in colores.items():
                xr = x[x.region == r]
                ax.scatter(xr.Q_obs, xr[col], s=12, color=cl, label=r, zorder=2, edgecolor="white", lw=0.3)
            ax.plot(lim, lim, color="k", lw=0.8)
            for f in (1.25, 1 / 1.25):
                ax.plot(lim, [l * f for l in lim], color="0.6", lw=0.6, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
            mt = metricas_q(x, col)
            ax.text(0.03, 0.97, f"median {mt['median_rel_error']:+.0%}\n|median| {mt['median_abs_rel_error']:.0%}\n"
                    f"{mt['n_within_obs_ci95']}/{mt['n_basins']} in CI95", transform=ax.transAxes, va="top", fontsize=7)
            ax.grid(alpha=0.3, which="both", lw=0.4)
            if i == 0:
                ax.set_title(m.replace(" (ensemble)", "").replace("Donor: ", "Donor:\n"), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{'Uncorrected' if c == 'none' else 'Single factor (CV)'}\nQ100 (m³/s)", fontsize=8)
            if i == 1:
                ax.set_xlabel("Observed Q100 (m³/s)", fontsize=8)
    ejes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle(f"Q100 (GEV) in {d100.basin.nunique()} ungauged test basins — base, E1, E2 and donors; "
                 "grey bars: 95% CI of observed Q100; dotted: ±25%", y=1.0, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURAS / f"05_E1E2_q100_vs_obs.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Guardado: 05_E1E2_summary.csv, 05_E1E2_daily_metrics_by_basin.csv, 05_E1E2_design_floods_by_basin.csv,"
          " 05_E1E2_e2_quantile_choice.csv, 05_E1E2_q100_vs_obs.png/pdf")


if __name__ == "__main__":
    main()
