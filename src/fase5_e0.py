"""Fase 5, experimento E0 (sin entrenar): ensamble de cuantiles y corrección regional de Q50/Q100.

Parte de results/tables/06_design_floods_by_basin.csv (Fase 6, GEV por L-momentos).

1. Ensamble de cuantiles: Q_T de cada semilla (GEV ajustada a cada hidrograma) y su mediana.
   Se compara con el Q_T del hidrograma ensamble (promedio de las 3 semillas antes de ajustar).
2. Corrección regional con validación cruzada por grupos (cero fuga): para el grupo k se ajusta con
   las cuencas de frecuencia de los OTROS grupos, sobre r = log(Q_mod / Q_obs):
     (a) factor único:   r_hat = mediana(r)                      -> Q_corr = Q_mod / exp(r_hat)
     (b) regresión:      r_hat = b0 + b1*log_area + b2*aridity + b3*p_mean  (mínimos cuadrados)
   Se aplica al LSTM (hidrograma ensamble y ensamble de cuantiles) y a los dos donantes.
   Se ajusta por separado para cada periodo de retorno (50 y 100 años).
3. Métricas: error relativo mediano, error absoluto mediano, % subestimadas y n dentro del IC95 observado.

Uso (desde la raíz del proyecto):  python -m src.fase5_e0
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datos import RAIZ

TABLAS = RAIZ / "results" / "tables"
FIGURAS = RAIZ / "results" / "figures"
DIST = "GEV"
PREDICTORES = ["log_area", "aridity", "p_mean"]

LSTM_HID = "LSTM hydrograph ensemble"
LSTM_CUA = "LSTM quantile ensemble"
METODOS = [LSTM_HID, LSTM_CUA, "Donor: nearest", "Donor: most similar"]
CORRECCIONES = ["none", "single factor (CV)", "regression (CV)"]


def preparar():
    """Tabla larga basin × T × método con Q, Q_obs, IC95 observado, fold y predictores."""
    q = pd.read_csv(TABLAS / "06_design_floods_by_basin.csv")
    q = q[q.distribution == DIST]
    claves = ["basin", "T"]
    obs = q[q.model == "Observed"].set_index(claves)[["fold", "region", "Q", "Q_lo95", "Q_hi95"]]
    obs.columns = ["fold", "region", "Q_obs", "Q_obs_lo95", "Q_obs_hi95"]

    sem = q[q.model.str.startswith("LSTM seed")].pivot_table(index=claves, columns="model", values="Q")
    metodos = pd.DataFrame({
        LSTM_HID: q[q.model == "LSTM ensemble"].set_index(claves).Q,
        LSTM_CUA: sem.median(axis=1),            # mediana de los Q_T de las 3 semillas
        "Donor: nearest": q[q.model == "Donor: nearest"].set_index(claves).Q,
        "Donor: most similar": q[q.model == "Donor: most similar"].set_index(claves).Q,
    })
    largo = metodos.stack().rename("Q").reset_index().rename(columns={"level_2": "method"})
    largo = largo.join(obs, on=claves)

    attrs = pd.read_csv(RAIZ / "data" / "processed" / "nh" / "attributes" / "camels_pe_attributes.csv",
                        dtype={"gauge_id": str}).set_index("gauge_id")[PREDICTORES]
    largo = largo.join(attrs, on="basin")
    largo["log_ratio"] = np.log(largo.Q / largo.Q_obs)
    return largo


def corregir_cv(d):
    """Aplica las dos correcciones con validación cruzada por grupos a un método y un T."""
    d = d.copy()
    d["Q_single factor (CV)"] = np.nan
    d["Q_regression (CV)"] = np.nan
    coefs = []
    for k in sorted(d.fold.unique()):
        entrena, prueba = d[d.fold != k], d[d.fold == k]
        # (a) factor único: mediana del log-ratio en las otras folds
        r_hat = entrena.log_ratio.median()
        d.loc[prueba.index, "Q_single factor (CV)"] = prueba.Q / np.exp(r_hat)
        # (b) regresión lineal del log-ratio (predictores estandarizados con las folds de entrenamiento)
        mu, sd = entrena[PREDICTORES].mean(), entrena[PREDICTORES].std()
        X = np.column_stack([np.ones(len(entrena)), (entrena[PREDICTORES] - mu) / sd])
        b, *_ = np.linalg.lstsq(X, entrena.log_ratio.values, rcond=None)
        Xp = np.column_stack([np.ones(len(prueba)), (prueba[PREDICTORES] - mu) / sd])
        d.loc[prueba.index, "Q_regression (CV)"] = prueba.Q / np.exp(Xp @ b)
        coefs.append({"fold": k, "single_factor_log": r_hat, **dict(zip(["b0"] + PREDICTORES, b))})
    return d, coefs


def metricas(x, col):
    e = (x[col] - x.Q_obs) / x.Q_obs
    dentro = (x[col] >= x.Q_obs_lo95) & (x[col] <= x.Q_obs_hi95)
    return {"n_basins": len(x), "median_rel_error": e.median(), "median_abs_rel_error": e.abs().median(),
            "pct_underestimated": 100 * (e < 0).mean(), "n_within_obs_ci95": int(dentro.sum()),
            "iqr_log_ratio": np.subtract(*np.log(x[col] / x.Q_obs).quantile([0.75, 0.25]))}


REFERENCIAS = {"vs_similar_cf": ("Donor: most similar", "single factor (CV)"),
               "vs_nearest_cf": ("Donor: nearest", "single factor (CV)")}


def agregar_pruebas_pareadas(res, resumen):
    """Agrega a cada fila (T, método, corrección) la prueba pareada del error absoluto frente al
    donante similar y al donante cercano, ambos corregidos con el factor único (CV)."""
    from src.estadistica import prueba_pareada
    extra = []
    for _, fila in resumen.iterrows():
        d = res[res["T"] == fila["T"]]
        err = lambda m, c: d[d.method == m].set_index("basin").pipe(lambda x: (x[f"Q_{c}"] - x.Q_obs) / x.Q_obs)
        e = err(fila.method, fila.correction)
        out = {}
        for pref, (m_ref, c_ref) in REFERENCIAS.items():
            if (fila.method, fila.correction) == (m_ref, c_ref):
                continue
            r = err(m_ref, c_ref).reindex(e.index)
            out.update({f"{pref}_{k}": v for k, v in prueba_pareada(e, r).items() if k != "n"})
        extra.append(out)
    return pd.concat([resumen.reset_index(drop=True), pd.DataFrame(extra)], axis=1)


def main():
    largo = preparar()
    partes, coefs = [], []
    for (m, t), d in largo.groupby(["method", "T"]):
        dc, c = corregir_cv(d)
        partes.append(dc)
        coefs += [{"method": m, "T": t, **ci} for ci in c]
    res = pd.concat(partes)
    res = res.rename(columns={"Q": "Q_none"})
    res.to_csv(TABLAS / "05_E0_corrected_design_floods_by_basin.csv", index=False)
    pd.DataFrame(coefs).round(4).to_csv(TABLAS / "05_E0_correction_coefficients.csv", index=False)

    # --- Resumen ---------------------------------------------------------------------------
    filas = []
    for (m, t), d in res.groupby(["method", "T"]):
        for c in CORRECCIONES:
            filas.append({"T": t, "method": m, "correction": c, **metricas(d, f"Q_{c}")})
    resumen = pd.DataFrame(filas)
    # Prueba pareada contra cada donante corregido con el factor único (referencia del proyecto)
    resumen = agregar_pruebas_pareadas(res, resumen)
    resumen["method"] = pd.Categorical(resumen.method, METODOS, ordered=True)
    resumen["correction"] = pd.Categorical(resumen.correction, CORRECCIONES, ordered=True)
    resumen = resumen.sort_values(["T", "method", "correction"]).round(3)
    resumen.to_csv(TABLAS / "05_E0_summary.csv", index=False)

    por_region = []
    for (m, r), d in res[res["T"] == 100].groupby(["method", "region"]):
        for c in CORRECCIONES:
            por_region.append({"method": m, "region": r, "correction": c, **metricas(d, f"Q_{c}")})
    pd.DataFrame(por_region).round(3).to_csv(TABLAS / "05_E0_q100_summary_by_region.csv", index=False)

    pd.set_option("display.width", 220)
    print(resumen.to_string(index=False))

    # Ensamble de cuantiles frente a hidrograma ensamble, cuenca por cuenca
    q100 = res[res["T"] == 100].pivot(index="basin", columns="method", values="Q_none")
    print(f"\nQ100 ensamble de cuantiles / hidrograma ensamble: mediana "
          f"{(q100[LSTM_CUA] / q100[LSTM_HID]).median():.3f}; mayor en "
          f"{(q100[LSTM_CUA] > q100[LSTM_HID]).sum()}/{len(q100)} cuencas")

    # --- Figura: Q100 corregido contra observado (filas = método, columnas = corrección) -------
    d100 = res[res["T"] == 100]
    colores = {"Pacific": "#d9822b", "Atlantic": "#1f4e9c", "Titicaca": "#2e8b57"}
    vals = d100[[f"Q_{c}" for c in CORRECCIONES] + ["Q_obs"]]
    lim = (vals.min().min() * 0.5, vals.max().max() * 2)
    fig, ejes = plt.subplots(len(METODOS), 3, figsize=(11.5, 14.5), sharex=True, sharey=True)
    for i, m in enumerate(METODOS):
        x = d100[d100.method == m]
        for j, c in enumerate(CORRECCIONES):
            ax = ejes[i, j]
            col = f"Q_{c}"
            ax.errorbar(x.Q_obs, x[col], xerr=[x.Q_obs - x.Q_obs_lo95, x.Q_obs_hi95 - x.Q_obs],
                        fmt="none", ecolor="0.8", lw=0.7, zorder=1)
            for r, cl in colores.items():
                xr = x[x.region == r]
                ax.scatter(xr.Q_obs, xr[col], s=16, color=cl, label=r, zorder=2, edgecolor="white", lw=0.3)
            ax.plot(lim, lim, color="k", lw=0.8)
            for f in (1.25, 1 / 1.25):
                ax.plot(lim, [l * f for l in lim], color="0.6", lw=0.6, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
            mt = metricas(x, col)
            ax.text(0.03, 0.97, f"median {mt['median_rel_error']:+.0%}\n|median| {mt['median_abs_rel_error']:.0%}\n"
                    f"{mt['pct_underestimated']:.0f}% under\n{mt['n_within_obs_ci95']}/{mt['n_basins']} in CI95",
                    transform=ax.transAxes, va="top", fontsize=8)
            ax.grid(alpha=0.3, which="both", lw=0.4)
            if i == 0:
                ax.set_title(f"Correction: {c}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{m}\nQ100 (m³/s)", fontsize=9)
            if i == len(METODOS) - 1:
                ax.set_xlabel("Observed Q100 (m³/s)")
    ejes[-1, -1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("E0: Q100 (GEV) in 45 ungauged basins, uncorrected and with fold-wise regional correction\n"
                 "grey bars: 95% bootstrap CI of observed Q100; dotted: ±25% (success criterion)", y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURAS / f"05_E0_q100_corrected_vs_obs.{ext}", dpi=300, bbox_inches="tight")
    print("Guardado: 05_E0_summary.csv, 05_E0_corrected_design_floods_by_basin.csv, 05_E0_correction_coefficients.csv,"
          " 05_E0_q100_summary_by_region.csv, 05_E0_q100_corrected_vs_obs.png/pdf")


if __name__ == "__main__":
    main()
