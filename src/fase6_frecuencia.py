"""Fase 6: caudales de diseño Q50 y Q100 en las 45 cuencas de frecuencia (modo sin aforo).

Para cada cuenca de frecuencia que está en la validación espacial:
  1. Años válidos: los del caudal observado según src.datos.maximos_anuales (año hidrológico sep–ago).
     Cada modelo usa EXACTAMENTE esos años; su máximo anual se toma sobre TODOS los días del año
     (en una cuenca sin aforo el modelo da la serie completa: así se usaría en un expediente técnico).
  2. Gumbel y GEV por L-momentos -> Q50 y Q100, con IC95 por bootstrap (1000 remuestreos de años).
  3. Error relativo = (Q_modelo - Q_obs) / Q_obs, y si Q_modelo cae dentro del IC95 del Q_obs.

Modelos: Observed, LSTM ensemble, LSTM seed 42/43/44, Donor: nearest, Donor: most similar,
flow_sim (gauged reference). Los donantes son los mismos de src.comparacion_fase3 (cero fuga).

Uso (desde la raíz del proyecto):  python -m src.fase6_frecuencia
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comparacion_fase3 import (DON_CERCA, DON_SIMIL, FLOW_SIM, LSTM_ENS, leer_folds,
                                   leer_predicciones_lstm, ordenar_donantes, serie_donante)
from src.datos import RAIZ, anio_hidrologico, cargar_estaciones, cargar_serie, maximos_anuales
from src.frecuencia import bootstrap_cuantiles, cuantiles

TABLAS = RAIZ / "results" / "tables"
FIGURAS = RAIZ / "results" / "figures"
T = (50, 100)
OBS = "Observed"
COBERTURA_MIN = 0.95   # fracción mínima de días con dato del modelo en el año (si no, se descarta el año)


def main():
    estaciones = cargar_estaciones()
    region = estaciones.set_index("gauge_id").gauge_region
    folds = leer_folds()
    fold_de = {g: k for k, (_, prueba) in folds.items() for g in prueba}
    todas = sorted({g for e, p in folds.values() for g in e + p})
    frec = pd.read_csv(RAIZ / "data" / "processed" / "cuencas_frecuencia.csv").set_index("gauge_id")
    cuencas = sorted(set(frec.index) & set(fold_de))
    print(f"Cuencas de frecuencia en la validación espacial: {len(cuencas)}")
    area = frec.area   # km2, para pasar mm/d a m3/s

    # Series diarias completas (todo el registro, para los años hidrológicos sep–ago)
    caudales, fsim = {}, {}
    for g in todas:
        s = cargar_serie(g, ["flow_obs", "flow_sim"])
        caudales[g], fsim[g] = s.flow_obs, s.flow_sim
    caudales = pd.DataFrame(caudales)
    pred = leer_predicciones_lstm().pivot_table(index="date", columns=["basin", "seed"], values="sim")
    semillas = sorted(pred.columns.get_level_values("seed").unique())
    orden, _ = ordenar_donantes(folds, estaciones)

    filas_am, filas_q = [], []
    for g in cuencas:
        am_obs = maximos_anuales(caudales[g])
        anios = am_obs.index[am_obs.valido]
        modelos = {f"LSTM seed {s}": pred[(g, s)] for s in semillas}
        modelos[LSTM_ENS] = pred[g].mean(axis=1)
        modelos[DON_CERCA] = serie_donante(orden[g][DON_CERCA], caudales)[0]
        modelos[DON_SIMIL] = serie_donante(orden[g][DON_SIMIL], caudales)[0]
        modelos[FLOW_SIM] = fsim[g]

        # Máximo anual de cada modelo sobre todos los días de cada año; cobertura por año
        tabla = {OBS: am_obs.qmax}
        cobertura_ok = pd.Series(True, index=anios)
        for m, s in modelos.items():
            hy = anio_hidrologico(s.index)
            tabla[m] = s.groupby(hy).max()
            dias = s.groupby(hy).size()
            cob = s.notna().groupby(hy).sum() / np.where(dias.index % 4 == 0, 366, 365)
            cobertura_ok &= cob.reindex(anios).fillna(0) >= COBERTURA_MIN
        anios_usados = anios[cobertura_ok.values]
        am = pd.DataFrame(tabla).loc[anios_usados]
        for anio, fila in am.iterrows():
            filas_am.append({"basin": g, "hydro_year": anio, **fila.to_dict()})

        factor = area[g] / 86.4   # mm/d -> m3/s
        for m in am.columns:
            x = am[m].values * factor
            for dist in ("Gumbel", "GEV"):
                q = cuantiles(x, T, dist)
                ic = bootstrap_cuantiles(x, T, dist)
                for i, t in enumerate(T):
                    filas_q.append({"basin": g, "fold": fold_de[g], "region": region[g],
                                    "area_km2": area[g], "n_years": len(x), "model": m,
                                    "distribution": dist, "T": t, "Q": q[i],
                                    "Q_lo95": ic[i, 0], "Q_hi95": ic[i, 1]})
        print(f"{g}: {len(anios_usados)} años (válidos del observado: {len(anios)})")

    am = pd.DataFrame(filas_am)
    am.to_csv(TABLAS / "06_annual_maxima_mm_d.csv", index=False)
    q = pd.DataFrame(filas_q)

    # Error relativo e IC95 del observado
    ref = q[q.model == OBS].set_index(["basin", "distribution", "T"])[["Q", "Q_lo95", "Q_hi95"]]
    ref.columns = ["Q_obs", "Q_obs_lo95", "Q_obs_hi95"]
    q = q.join(ref, on=["basin", "distribution", "T"])
    q["rel_error"] = (q.Q - q.Q_obs) / q.Q_obs
    q["within_obs_ci95"] = (q.Q >= q.Q_obs_lo95) & (q.Q <= q.Q_obs_hi95)
    q.to_csv(TABLAS / "06_design_floods_by_basin.csv", index=False)

    # --- Resumen -----------------------------------------------------------------------------
    orden_modelos = [LSTM_ENS] + [f"LSTM seed {s}" for s in semillas] + [DON_CERCA, DON_SIMIL, FLOW_SIM]
    mod = q[q.model != OBS]
    resumen = (mod.groupby(["distribution", "T", "model"])
               .agg(n_basins=("basin", "nunique"),
                    median_rel_error=("rel_error", "median"),
                    median_abs_rel_error=("rel_error", lambda e: e.abs().median()),
                    pct_underestimated=("rel_error", lambda e: 100 * (e < 0).mean()),
                    n_within_obs_ci95=("within_obs_ci95", "sum"))
               .reset_index())
    resumen["model"] = pd.Categorical(resumen.model, orden_modelos, ordered=True)
    resumen = resumen.sort_values(["distribution", "T", "model"])
    resumen.round(3).to_csv(TABLAS / "06_design_floods_summary.csv", index=False)

    # Resumen por vertiente (Q100)
    por_region = (mod[mod["T"] == 100].groupby(["distribution", "region", "model"])
                  .agg(n=("basin", "nunique"), median_rel_error=("rel_error", "median"),
                       pct_underestimated=("rel_error", lambda e: 100 * (e < 0).mean()),
                       n_within_obs_ci95=("within_obs_ci95", "sum")).reset_index())
    por_region.round(3).to_csv(TABLAS / "06_q100_summary_by_region.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n", resumen.round(3).to_string(index=False))
    print("\n", por_region[por_region.distribution == "GEV"].round(3).to_string(index=False))

    # Ancho relativo del IC95 del observado (incertidumbre muestral)
    o = q[(q.model == OBS) & (q["T"] == 100)]
    for dist in ("Gumbel", "GEV"):
        d = o[o.distribution == dist]
        print(f"IC95 relativo del Q100 observado ({dist}): mediana "
              f"[{(d.Q_lo95 / d.Q - 1).median():+.0%}, {(d.Q_hi95 / d.Q - 1).median():+.0%}]")

    # --- Figura: Q100 modelo vs observado, log-log ----------------------------------------------
    colores = {"Pacific": "#d9822b", "Atlantic": "#1f4e9c", "Titicaca": "#2e8b57"}
    for dist in ("Gumbel", "GEV"):
        d = q[(q.distribution == dist) & (q["T"] == 100)]
        fig, ejes = plt.subplots(2, 4, figsize=(15, 7.6), sharex=True, sharey=True)
        lim = (d[["Q", "Q_obs"]].min().min() * 0.5, d[["Q", "Q_obs"]].max().max() * 2)
        for ax, m in zip(ejes.flat, orden_modelos):
            x = d[d.model == m]
            ax.errorbar(x.Q_obs, x.Q, xerr=[x.Q_obs - x.Q_obs_lo95, x.Q_obs_hi95 - x.Q_obs],
                        fmt="none", ecolor="0.8", lw=0.7, zorder=1)
            for r, c in colores.items():
                xr = x[x.region == r]
                ax.scatter(xr.Q_obs, xr.Q, s=18, color=c, label=r, zorder=2, edgecolor="white", lw=0.3)
            ax.plot(lim, lim, color="k", lw=0.8)
            ax.plot(lim, [l * 1.3 for l in lim], color="0.6", lw=0.6, ls=":")
            ax.plot(lim, [l / 1.3 for l in lim], color="0.6", lw=0.6, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
            e = x.rel_error
            titulo = m + (" (gauged ref.)" if m == FLOW_SIM else "")
            ax.set_title(f"{titulo.replace(' (gauged reference)', '')}\nmedian error {e.median():+.0%}, "
                         f"{(e < 0).mean():.0%} under, {x.within_obs_ci95.sum()}/{len(x)} in CI95", fontsize=9)
            ax.grid(alpha=0.3, which="both", lw=0.4)
        ejes.flat[-1].axis("off")
        ejes.flat[0].legend(fontsize=8, frameon=False, loc="upper left")
        for ax in ejes[1]:
            ax.set_xlabel("Observed Q100 (m³/s)")
        for ax in ejes[:, 0]:
            ax.set_ylabel("Model Q100 (m³/s)")
        fig.suptitle(f"Q100 ({dist}, L-moments) in {d.basin.nunique()} ungauged test basins — "
                     "grey bars: 95% bootstrap CI of observed Q100; dotted: ±30%", y=1.0)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIGURAS / f"06_q100_model_vs_obs_{dist.lower()}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print("Guardado: 06_annual_maxima_mm_d.csv, 06_design_floods_by_basin.csv, 06_design_floods_summary.csv, "
          "06_q100_summary_by_region.csv, 06_q100_model_vs_obs_{gumbel,gev}.png/pdf")


if __name__ == "__main__":
    main()
