"""Análisis 07_: Parte 1 (EXPLORATORIO: E2 con cuantiles altos), Parte 2 (sensibilidad al tamaño de muestra)
y Parte 3 (corrección de Holm por familias). No reentrena nada y no modifica las tablas 03_, 05_, 06_.

Parte 1 — EXPLORATORIO (post hoc): hidrogramas deterministas de E2 con q ∈ {0.95, 0.975, 0.99} de las 100
  muestras diarias (por semilla y luego promedio de las 3 semillas), junto con 0.50, 0.75 y 0.90 como contexto.
  Métricas diarias (95 cuencas, mismos días que la Fase 5) y Q100 GEV (45 cuencas) sin corregir y con factor CV.
  Nota: con 100 muestras, numpy interpola q0.99 en la posición 98.01 de 0–99, es decir, prácticamente la
  2.ª muestra más alta de cada día: es un estadístico ruidoso (depende de 1–2 muestras).
Parte 2 — Sensibilidad: comparación de Q100 en las cuencas de prueba con ≥10 y ≥20 años válidos de máximos
  anuales (regla de src.datos.maximos_anuales), recalculando el factor CV dentro de cada subconjunto.
Parte 3 — Holm dentro de las familias F1, F2 y F3 (definidas en PROJECT_NOTES.md antes de calcular), con los
  resultados principales (05_E1E2_daily_metrics_by_basin.csv y 05_E1E2_design_floods_by_basin.csv).

Uso (desde la raíz del proyecto):  python -m src.fase7_estadistica
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import fase7_comun as c
from src.comparacion_fase3 import DON_CERCA, DON_SIMIL, calcular
from src.estadistica import prueba_pareada
from src.fase5_e1e2 import BASE, E1, E2_CV, E2_MEDIA, E2_MEDIANA

TABLAS, FIGURAS = c.TABLAS, c.FIGURAS
ROTULO = "EXPLORATORY (post hoc)"
FASE5 = [BASE, E1, E2_MEDIA, E2_MEDIANA, DON_CERCA, DON_SIMIL]


def metricas_diarias(hid, metodos, mascara_metodos, obs, ctx):
    """Métricas diarias por cuenca sobre los días con observado y con dato en TODOS los mascara_metodos."""
    filas = []
    for g in ctx["prueba"]:
        o = obs[g].reindex(ctx["fechas"])
        m_ok = o.notna()
        for m in mascara_metodos:
            m_ok &= hid[m][g].notna()
        for m in metodos:
            filas.append({"basin": g, "method": m, **calcular(o[m_ok], hid[m][g].astype(float)[m_ok])})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
def parte1(hid, obs, ctx, cuencas_frec):
    qs = c.Q_TODOS
    nombres = [c.nombre_q(q) for q in qs]
    mascara = list(dict.fromkeys(FASE5 + nombres))
    diaria = metricas_diarias(hid, [BASE] + nombres, mascara, obs, ctx)
    kge = diaria.pivot(index="basin", columns="method", values="KGE")
    freq = c.corregir_factor_cv(c.frecuencia(hid, mascara, cuencas_frec, obs, ctx))
    d100 = freq[freq["T"] == 100]
    kge_base = diaria[diaria.method == BASE].KGE.median()
    filas = []
    for q, m in zip([np.nan] + list(qs), [BASE] + nombres):
        dd, x = diaria[diaria.method == m], d100[d100.model == m]
        fila = {"status": ROTULO if q in c.Q_EXPLORATORIOS else ("reference (base model)" if m == BASE
                                                                 else "preregistered grid (context)"),
                "method": m, "q": q, "n_basins_daily": dd.basin.nunique(),
                **{f"daily_{k}_median": dd[k].median() for k in ["KGE", "NSE", "PBIAS", "FHV"]},
                "daily_KGE_minus_base": dd.KGE.median() - kge_base}
        for col, et in (("Q_none", "uncorrected"), ("Q_cf", "single_factor_cv")):
            mt = c.metricas_resumen(x, col)
            fila.update({f"Q100_{et}_{k}": v for k, v in mt.items()})
        if m != BASE:
            r = prueba_pareada(1 - kge[m], 1 - kge[BASE])
            fila.update({"daily_KGE_vs_base_wins": r["wins"], "daily_KGE_vs_base_p_sign": r["p_sign"]})
        fila["meets_bias_25pct_uncorrected"] = abs(fila["Q100_uncorrected_median_rel_error"]) <= 0.25
        fila["meets_kge_loss_le_0.05"] = fila["daily_KGE_minus_base"] >= -0.05
        fila["meets_both_uncorrected"] = fila["meets_bias_25pct_uncorrected"] and fila["meets_kge_loss_le_0.05"]
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.insert(0, "note", "q0.99 with 100 samples ≈ 2nd-highest sample per day (noisy); "
                            "E2 hydrograph = daily quantile per seed, then mean of 3 seeds")
    tabla.round(4).to_csv(TABLAS / "07_expl_e2_cuantiles_altos.csv", index=False)

    # Figura: sesgo de Q100 y KGE diario contra q
    t = tabla[tabla.method != BASE]
    base = tabla[tabla.method == BASE].iloc[0]
    fig, ejes = plt.subplots(1, 2, figsize=(7.48, 3.0))
    ax = ejes[0]
    ax.axhspan(-25, 25, color="#cfe8cf", alpha=0.6, lw=0, label="±25% (success criterion)")
    ax.plot(t.q, 100 * t.Q100_uncorrected_median_rel_error, "o-", color="#0072B2", label="E2, uncorrected")
    ax.plot(t.q, 100 * t.Q100_single_factor_cv_median_abs_rel_error, "s--", color="#009E73",
            label="E2, single factor (CV): |error|")
    ax.axhline(100 * base.Q100_uncorrected_median_rel_error, color="0.4", ls=":", label="Base, uncorrected")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Daily quantile q of the 100 CMAL samples")
    ax.set_ylabel("Median Q100 error (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax = ejes[1]
    ax.plot(t.q, t.daily_KGE_median, "o-", color="#D55E00", label="E2")
    ax.axhline(base.daily_KGE_median, color="0.4", ls=":", label="Base")
    ax.axhline(base.daily_KGE_median - 0.05, color="0.4", ls="--", lw=0.8, label="Base − 0.05 (criterion)")
    ax.set_xlabel("Daily quantile q of the 100 CMAL samples")
    ax.set_ylabel("Median daily KGE (−)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    for ax in ejes:
        ax.axvspan(0.925, 1.0, color="0.92", zorder=0)
        ax.set_xlim(0.47, 1.0)
        ax.grid(alpha=0.3, lw=0.4)
        ax.text(0.962, ax.get_ylim()[1], "exploratory", ha="center", va="top", fontsize=6.5, color="0.35")
    fig.suptitle(f"{ROTULO}: E2 (CMAL) daily-quantile hydrographs, 45 basins (Q100) / 95 basins (KGE)", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURAS / f"07_expl_e2_cuantiles_altos.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return tabla


# ----------------------------------------------------------------------------------------------
def parte2(hid, obs, ctx, cuencas_frec):
    validos = c.anios_validos(obs, ctx["prueba"])
    subconjuntos = {">=10 valid years": sorted(validos[validos >= 10].index),
                    "45 frequency basins (main analysis)": cuencas_frec,
                    ">=20 valid years": sorted(validos[validos >= 20].index)}
    filas = []
    for nombre, cuencas in subconjuntos.items():
        r = c.corregir_factor_cv(c.frecuencia(hid, FASE5, cuencas, obs, ctx))
        d = r[r["T"] == 100]
        err = {(m, k): d[d.model == m].set_index("basin")[f"rel_error_{k}"] for m in FASE5 for k in ("none", "cf")}
        for m in FASE5:
            for k, col in (("none", "Q_none"), ("cf", "Q_cf")):
                fila = {"subset": nombre, "status": "sensitivity", "method": m,
                        "correction": "none" if k == "none" else "single factor (CV, refit in subset)",
                        "median_n_years": d[d.model == m].n_years.median(),
                        **c.metricas_resumen(d[d.model == m], col)}
                if k == "cf" and m in (BASE, E2_MEDIANA):
                    for pref, don in (("vs_similar_cf", DON_SIMIL), ("vs_nearest_cf", DON_CERCA)):
                        p = prueba_pareada(err[(m, "cf")], err[(don, "cf")].reindex(err[(m, "cf")].index))
                        fila.update({f"{pref}_{x}": v for x, v in p.items() if x != "n"})
                filas.append(fila)
    tabla = pd.DataFrame(filas).round(4)
    tabla.to_csv(TABLAS / "07_sens_tamano_muestra.csv", index=False)
    return tabla


# ----------------------------------------------------------------------------------------------
def holm(p):
    """p ajustados por Holm (1979) para un arreglo de p crudos (NaN se ignoran)."""
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    pv = p[ok]
    orden = np.argsort(pv)
    m = len(pv)
    acum, salida = 0.0, np.empty(m)
    for i, j in enumerate(orden):
        acum = max(acum, min(1.0, (m - i) * pv[j]))
        salida[j] = acum
    adj[ok] = salida
    return adj


def parte3():
    diaria = pd.read_csv(TABLAS / "05_E1E2_daily_metrics_by_basin.csv")
    diseno = pd.read_csv(TABLAS / "05_E1E2_design_floods_by_basin.csv")
    d100 = diseno[(diseno.distribution == "GEV") & (diseno["T"] == 100)]
    kge = diaria.pivot(index="basin", columns="method", values="KGE")
    e_none = d100.pivot(index="basin", columns="method", values="rel_error_none")
    e_cf = d100.pivot(index="basin", columns="method", values="rel_error_single factor (CV)")
    lstm = [BASE, E1, E2_MEDIA, E2_MEDIANA]
    filas = []

    def agregar(familia, a, b, estad, ea, eb):
        r = prueba_pareada(ea, eb.reindex(ea.index))
        filas.append({"family": familia, "method_A": a, "method_B": b, "statistic": estad, **r})

    for m in lstm:
        for don in (DON_CERCA, DON_SIMIL):
            agregar("F1 (primary, daily)", m, don, "1 - daily KGE (95 basins)", 1 - kge[m], 1 - kge[don])
    for m in lstm:
        for don in (DON_CERCA, DON_SIMIL):
            agregar("F2 (primary, design)", f"{m} [single factor CV]", f"{don} [single factor CV]",
                    "|Q100 rel. error| GEV (45 basins)", e_cf[m], e_cf[don])
    for m in (E1, E2_MEDIA, E2_MEDIANA, E2_CV):
        agregar("F3 (secondary, vs base)", m, BASE, "1 - daily KGE (95 basins)", 1 - kge[m], 1 - kge[BASE])
        agregar("F3 (secondary, vs base)", f"{m} [uncorrected]", f"{BASE} [uncorrected]",
                "|Q100 rel. error| GEV (45 basins)", e_none[m], e_none[BASE])
        agregar("F3 (secondary, vs base)", f"{m} [single factor CV]", f"{BASE} [single factor CV]",
                "|Q100 rel. error| GEV (45 basins)", e_cf[m], e_cf[BASE])
    t = pd.DataFrame(filas)
    for fam, idx in t.groupby("family").groups.items():
        t.loc[idx, "p_sign_holm"] = holm(t.loc[idx, "p_sign"])
        t.loc[idx, "p_wilcoxon_holm"] = holm(t.loc[idx, "p_wilcoxon"])
        t.loc[idx, "family_size"] = len(idx)
    t["A_better"] = t.median_diff_pp > 0
    t["survives_holm_sign_0.05"] = t.p_sign_holm < 0.05
    t["survives_holm_wilcoxon_0.05"] = t.p_wilcoxon_holm < 0.05
    t = t.rename(columns={"wins": "wins_A", "losses": "losses_A"})
    t.to_csv(TABLAS / "07_holm_pruebas.csv", index=False, float_format="%.6g")   # p sin redondear a 0
    return t


def main():
    ctx = c.contexto()
    obs = c.observados(ctx)
    hid = c.hidrogramas(ctx, obs)
    frec = pd.read_csv(c.RAIZ / "data" / "processed" / "cuencas_frecuencia.csv").set_index("gauge_id")
    cuencas_frec = sorted(set(frec.index) & set(ctx["fold_de"]))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    t1 = parte1(hid, obs, ctx, cuencas_frec)
    print("\n=== PARTE 1 (EXPLORATORIO) ===")
    print(t1[["method", "q", "daily_KGE_median", "daily_NSE_median", "daily_PBIAS_median", "daily_FHV_median",
              "daily_KGE_minus_base", "Q100_uncorrected_median_rel_error", "Q100_uncorrected_median_abs_rel_error",
              "Q100_single_factor_cv_median_abs_rel_error", "Q100_uncorrected_n_within_obs_ci95",
              "meets_both_uncorrected"]].round(3).to_string(index=False))
    t2 = parte2(hid, obs, ctx, cuencas_frec)
    print("\n=== PARTE 2 ===")
    print(t2[["subset", "method", "correction", "n_basins", "median_n_years", "median_rel_error",
              "median_abs_rel_error", "n_within_obs_ci95", "vs_similar_cf_wins", "vs_similar_cf_p_sign",
              "vs_similar_cf_p_wilcoxon", "vs_similar_cf_median_diff_pp", "vs_nearest_cf_wins",
              "vs_nearest_cf_p_sign", "vs_nearest_cf_p_wilcoxon", "vs_nearest_cf_median_diff_pp"]].to_string(index=False))
    t3 = parte3()
    print("\n=== PARTE 3 (Holm) ===")
    print(t3[["family", "method_A", "method_B", "wins_A", "losses_A", "median_diff_pp", "p_sign", "p_sign_holm",
              "p_wilcoxon", "p_wilcoxon_holm", "survives_holm_sign_0.05", "survives_holm_wilcoxon_0.05"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
