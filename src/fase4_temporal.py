"""Fase 4 — validación espacio-temporal (preregistrada y aprobada el 08/12/2026, ver PROJECT_NOTES.md).

El LSTM "temporal" se entrenó sin los caudales objetivo de los años hidrológicos 2016-09→2017-08
(El Niño costero) y 2022-09→2023-08 (ciclón Yaku) en NINGUNA cuenca (runs/temp_fold*_seed*,
verificación automática en src/verificar_temporal.py). Aquí se evalúa en las cuencas de prueba de cada
fold y solo en esos dos años, contra el base original, los dos donantes y flow_sim (referencia con aforo).

Reglas preregistradas que aplica este script:
  - año válido en una cuenca: >= 90 % de días observados en sus 4 meses húmedos
    (results/tables/08_temporal_anios_validos.csv);
  - métricas por cuenca-año sobre los días del año con observado y dato en TODOS los modelos: KGE, NSE,
    error relativo de pico = max(mod)/max(obs) − 1 (mismos días) y error de tiempo del pico (días);
  - unidad de análisis = la cuenca: promedio de sus años válidos (1 o 2);
  - F4 (n = 91, 6 pruebas) y F4-Pac (Pacífico, n = 49, 4 pruebas): prueba del signo y Wilcoxon,
    diferencia mediana con IC95 bootstrap (10 000, remuestreo de cuencas), Holm dentro de cada familia;
  - H-T2: prueba del signo de una muestra sobre el error de pico con signo (prueba única, fuera de F4);
  - H-T3: mediana de la diferencia pareada de KGE (temporal − base original), sin umbral;
  - por año y por vertiente: solo descriptivo (sin p).

Uso:  python -m src.fase4_temporal
Salidas: results/tables/08_temporal_*.csv y results/figures/08_temporal_*.{png,pdf}
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src import estilo
from src.comparacion_fase3 import DON_CERCA, DON_SIMIL
from src.datos import cargar_serie
from src.estadistica import prueba_pareada
from src.fase5_e1e2 import BASE, ensamble, leer_experimento
from src.fase7_comun import CACHE, FIGURAS, TABLAS, contexto, hidrogramas, observados
from src.fase7_estadistica import holm
from src.metricas import kge, nse

TEMP = "Temporal LSTM (ensemble)"
FSIM = "flow_sim (gauged reference)"
MODELOS = [TEMP, BASE, DON_CERCA, DON_SIMIL, FSIM]
ANIOS = {2017: ("2016-09-01", "2017-08-31"), 2023: ("2022-09-01", "2023-08-31")}
# Rótulos que se muestran en las figuras (terminología del manuscrito v2); solo se usan para dibujar
CORTO = {TEMP: "Temporal LSTM", BASE: "Baseline LSTM (all years)", DON_CERCA: "Nearest donor",
         DON_SIMIL: "Most similar donor", FSIM: "flow_sim (gauged)"}
COLOR = {TEMP: "#0072B2", BASE: "#56B4E9", DON_CERCA: "#E69F00", DON_SIMIL: "#D55E00", FSIM: "#999999"}
SEMILLA = 42


# ----------------------------------------------------------------------------- datos
def hidrogramas_temporal(ctx):
    """Ensamble (media de 3 semillas) del LSTM temporal, fecha × cuenca de prueba. Caché en cache_07/."""
    archivo = CACHE / "hidrogramas_temporal.parquet"
    if archivo.exists():
        return pd.read_parquet(archivo)
    pred, _ = leer_experimento("temp", {"sim": lambda da: da})
    h = ensamble(pred["sim"], ctx["prueba"], ctx["fechas"]).astype("float32")
    h.to_parquet(archivo)
    return h


def todos_los_hidrogramas(ctx):
    obs = observados(ctx)
    hid = hidrogramas(ctx, obs)      # base original y donantes (mismo caché que la Fase 7)
    fsim = pd.DataFrame({g: cargar_serie(g, ["flow_sim"]).flow_sim for g in ctx["prueba"]})
    return obs, {TEMP: hidrogramas_temporal(ctx), BASE: hid[BASE], DON_CERCA: hid[DON_CERCA],
                 DON_SIMIL: hid[DON_SIMIL], FSIM: fsim}


# ----------------------------------------------------------------------------- métricas
def metricas_cuenca_anio(ctx, obs, mods, validos):
    """Una fila por cuenca × año válido × modelo."""
    filas = []
    for _, v in validos.iterrows():
        g, hy = v.basin, int(v.hy)
        ini, fin = ANIOS[hy]
        o = obs[g].loc[ini:fin]
        tabla = pd.DataFrame({m: mods[m][g].reindex(o.index).astype(float) for m in MODELOS})
        ok = o.notna() & tabla.notna().all(axis=1)       # mismos días para todos los modelos
        o, tabla = o[ok], tabla[ok]
        dia_pico_obs = o.idxmax()
        for m in MODELOS:
            s = tabla[m]
            filas.append({"basin": g, "fold": ctx["fold_de"][g], "region": ctx["region"][g], "hy": hy,
                          "model": m, "n_days": int(ok.sum()), "KGE": kge(o, s), "NSE": nse(o, s),
                          "peak_obs_mm_d": o.max(), "peak_mod_mm_d": s.max(),
                          "peak_rel_error": s.max() / o.max() - 1,
                          "peak_timing_error_days": abs((s.idxmax() - dia_pico_obs).days)})
    d = pd.DataFrame(filas)
    d["abs_peak_rel_error"] = d.peak_rel_error.abs()
    d["one_minus_KGE"] = 1 - d.KGE
    return d


def promedio_por_cuenca(ca):
    """Unidad de análisis preregistrada: media de los años válidos de cada cuenca."""
    cols = ["KGE", "NSE", "one_minus_KGE", "peak_rel_error", "abs_peak_rel_error", "peak_timing_error_days"]
    c = ca.groupby(["basin", "fold", "region", "model"])[cols].mean().reset_index()
    n = ca.groupby(["basin", "model"]).hy.nunique().rename("n_valid_years")
    return c.join(n, on=["basin", "model"])


def ancho(c, col):
    """Tabla cuenca × modelo de una métrica."""
    return c.pivot(index="basin", columns="model", values=col)


def ic_mediana(x, n_boot=10_000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(SEMILLA)
    meds = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return np.quantile(meds, 0.025), np.quantile(meds, 0.975)


# ----------------------------------------------------------------------------- tablas
def tabla_resultados(ca, c):
    """Resumen descriptivo por alcance (todas, vertiente, año) y modelo: medianas con IC95 bootstrap."""
    filas = []
    alcances = [("All test basins", "basin", c)]
    for r in ("Pacific", "Atlantic", "Titicaca"):
        alcances.append((f"{r}", "basin", c[c.region == r]))
    for hy in ANIOS:
        alcances.append((f"Year {hy} (all regions)", "basin-year", ca[ca.hy == hy]))
        alcances.append((f"Year {hy} (Pacific)", "basin-year", ca[(ca.hy == hy) & (ca.region == "Pacific")]))
    for nombre, unidad, d in alcances:
        for m in MODELOS:
            x = d[d.model == m]
            fila = {"scope": nombre, "unit": unidad, "model": m, "n": len(x),
                    "inferential": nombre == "All test basins" or nombre == "Pacific"}
            for col in ("KGE", "NSE", "peak_rel_error", "abs_peak_rel_error", "peak_timing_error_days"):
                lo, hi = ic_mediana(x[col])
                fila.update({f"{col}_median": x[col].median(), f"{col}_ci95_lo": lo, f"{col}_ci95_hi": hi})
            fila["share_peaks_underestimated"] = (x.peak_rel_error < 0).mean()
            filas.append(fila)
    return pd.DataFrame(filas)


def pruebas_familia(c, familia, cuencas, comparaciones):
    filas = []
    for metrica, rival in comparaciones:
        w = ancho(c[c.basin.isin(cuencas)], metrica)
        r = prueba_pareada(w[TEMP], w[rival])
        filas.append({"family": familia, "comparison": f"{TEMP} vs {rival}", "metric": metrica,
                      "unit": "basin (mean of valid years)", **r})
    t = pd.DataFrame(filas)
    t["p_sign_holm"] = holm(t.p_sign)
    t["p_wilcoxon_holm"] = holm(t.p_wilcoxon)
    return t


def tabla_holm(c):
    todas = sorted(c.basin.unique())
    pac = sorted(c[c.region == "Pacific"].basin.unique())
    f4 = pruebas_familia(c, "F4 (primary, all regions)", todas,
                         [("one_minus_KGE", DON_CERCA), ("one_minus_KGE", DON_SIMIL),
                          ("abs_peak_rel_error", DON_CERCA), ("abs_peak_rel_error", DON_SIMIL),
                          ("one_minus_KGE", BASE), ("abs_peak_rel_error", BASE)])
    f4p = pruebas_familia(c, "F4-Pac (secondary, Pacific)", pac,
                          [("one_minus_KGE", DON_CERCA), ("one_minus_KGE", DON_SIMIL),
                           ("abs_peak_rel_error", DON_CERCA), ("abs_peak_rel_error", DON_SIMIL)])
    # H-T2: prueba única de una muestra (fuera de F4)
    e = ancho(c, "peak_rel_error")[TEMP].dropna()
    k, n = int((e < 0).sum()), int((e != 0).sum())
    ht2 = pd.DataFrame([{"family": "H-T2 (single test)", "comparison": f"{TEMP}: share of basins with peak underestimated",
                         "metric": "peak_rel_error (signed)", "unit": "basin (mean of valid years)", "n": len(e),
                         "wins": k, "losses": n - k, "p_sign": binomtest(k, n, 0.5).pvalue, "p_wilcoxon": np.nan,
                         "median_diff_pp": 100 * e.median(), "diff_ci95_lo_pp": 100 * ic_mediana(e)[0],
                         "diff_ci95_hi_pp": 100 * ic_mediana(e)[1],
                         "p_sign_holm": binomtest(k, n, 0.5).pvalue, "p_wilcoxon_holm": np.nan}])
    t = pd.concat([f4, f4p, ht2], ignore_index=True)
    t["survives_holm_sign_0.05"] = t.p_sign_holm < 0.05
    t["survives_holm_wilcoxon_0.05"] = t.p_wilcoxon_holm < 0.05
    return t


def tabla_descriptiva_pareada(ca, c):
    """Cuencas ganadas y diferencia mediana con IC95 por vertiente y por año (SIN p: descriptivo)."""
    filas = []
    grupos = [(r, "basin", c[c.region == r]) for r in ("Pacific", "Atlantic", "Titicaca")]
    grupos += [(f"Year {hy}", "basin-year", ca[ca.hy == hy].assign(basin=lambda x: x.basin)) for hy in ANIOS]
    for nombre, unidad, d in grupos:
        for metrica in ("one_minus_KGE", "abs_peak_rel_error"):
            w = d.pivot_table(index="basin", columns="model", values=metrica)
            for rival in (BASE, DON_CERCA, DON_SIMIL):
                r = prueba_pareada(w[TEMP], w[rival])
                filas.append({"scope": nombre, "unit": unidad, "metric": metrica, "comparison": f"{TEMP} vs {rival}",
                              "n": r["n"], "wins": r["wins"], "losses": r["losses"],
                              "median_diff_pp": r["median_diff_pp"], "diff_ci95_lo_pp": r["diff_ci95_lo_pp"],
                              "diff_ci95_hi_pp": r["diff_ci95_hi_pp"]})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- figuras
def elegir_cuencas_ejemplo(c, ca):
    """Regla fija (no por inspección visual): cuencas del Pacífico con ambos años válidos, ordenadas por el
    KGE medio del LSTM temporal; se toman las de los percentiles 25, 50 y 75."""
    ambos = ca[(ca.model == TEMP) & (ca.region == "Pacific")].groupby("basin").hy.nunique()
    cand = c[(c.model == TEMP) & c.basin.isin(ambos[ambos == 2].index)].sort_values("KGE").reset_index(drop=True)
    pos = [int(round(p * (len(cand) - 1))) for p in (0.75, 0.50, 0.25)]
    return [(cand.basin[i], q) for i, q in zip(pos, ("upper quartile", "median", "lower quartile"))]


def figura_hidrogramas(ctx, obs, mods, c, ca):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    estilo.aplicar()
    ejemplos = elegir_cuencas_ejemplo(c, ca)
    nombres = ctx["estaciones"].set_index("gauge_id").gauge_name
    fig, axs = plt.subplots(3, 2, figsize=(estilo.DOS_COL, 150 * estilo.MM), sharex="col")
    for i, (g, etiqueta) in enumerate(ejemplos):
        for j, hy in enumerate(ANIOS):
            ax = axs[i, j]
            ini, fin = ANIOS[hy]
            ax.plot(obs[g].loc[ini:fin], color="k", lw=1.1, label="Observed")
            for m in MODELOS:
                ax.plot(mods[m][g].loc[ini:fin], color=COLOR[m], lw=0.8,
                        ls=":" if m == FSIM else ("--" if m == BASE else "-"), label=CORTO[m])
            k = ca[(ca.basin == g) & (ca.hy == hy)].set_index("model")
            txt = (f"KGE {k.KGE[TEMP]:.2f} | peak {100 * k.peak_rel_error[TEMP]:+.0f} %"
                   if TEMP in k.index else "")
            ax.set_title(f"{nombres.get(g, g)} ({g}), HY {hy}\n{txt}", loc="left", fontsize=7.5)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(9, 12, 3, 6)))
            if j == 0:
                ax.set_ylabel(f"Q (mm d$^{{-1}}$)\n[{etiqueta}]")
            estilo.etiqueta_panel(ax, "abcdef"[2 * i + j])
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    estilo.guardar(fig, FIGURAS, "08_temporal_hidrogramas")
    return ejemplos


def figura_error_pico(c):
    import matplotlib.pyplot as plt
    estilo.aplicar()
    fig, axs = plt.subplots(1, 3, figsize=(estilo.DOS_COL, 75 * estilo.MM),
                            gridspec_kw={"width_ratios": [1, 1, 1]})
    paneles = [("All test basins", c, "peak_rel_error", "Relative peak error (%)", 100),
               ("Pacific", c[c.region == "Pacific"], "peak_rel_error", "Relative peak error (%)", 100),
               ("All test basins", c, "peak_timing_error_days", "Peak timing error (days)", 1)]
    rng = np.random.default_rng(SEMILLA)
    for ax, (titulo, d, col, ylab, esc), letra in zip(axs, paneles, "abc"):
        for i, m in enumerate(MODELOS):
            x = d[d.model == m]
            y = esc * x[col].values
            ax.boxplot(y[~np.isnan(y)], positions=[i], widths=0.55, showfliers=False,
                       medianprops={"color": "k"}, boxprops={"color": COLOR[m]}, whiskerprops={"color": COLOR[m]},
                       capprops={"color": COLOR[m]})
            for r in ("Pacific", "Atlantic", "Titicaca"):
                yr = esc * x[x.region == r][col].values
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(yr)), yr, s=4, color=estilo.COLOR_REGION[r],
                           alpha=0.7, lw=0, zorder=3, label=r if i == 0 else None)
        if col == "peak_rel_error":
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_ylim(-100, 250)
        else:
            ax.set_ylim(0, 120)
        ax.set_xticks(range(len(MODELOS)), [CORTO[m] for m in MODELOS], rotation=35, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(f"{titulo} (n = {d.basin.nunique()})", loc="left")
        estilo.etiqueta_panel(ax, letra)
    axs[0].legend(frameon=False, loc="upper left", markerscale=2)
    fig.tight_layout()
    estilo.guardar(fig, FIGURAS, "08_temporal_error_pico")


# ----------------------------------------------------------------------------- principal
def main():
    ctx = contexto()
    obs, mods = todos_los_hidrogramas(ctx)
    validos = pd.read_csv(TABLAS / "08_temporal_anios_validos.csv")
    validos = validos[validos.valid]
    ca = metricas_cuenca_anio(ctx, obs, mods, validos)
    c = promedio_por_cuenca(ca)
    ca.to_csv(TABLAS / "08_temporal_metricas_cuenca_anio.csv", index=False)
    c.to_csv(TABLAS / "08_temporal_metricas_cuenca.csv", index=False)
    res = tabla_resultados(ca, c)
    res.to_csv(TABLAS / "08_temporal_resultados.csv", index=False, float_format="%.6g")
    hol = tabla_holm(c)
    hol.to_csv(TABLAS / "08_temporal_holm.csv", index=False, float_format="%.6g")
    des = tabla_descriptiva_pareada(ca, c)
    des.to_csv(TABLAS / "08_temporal_descriptivo_pareado.csv", index=False, float_format="%.6g")
    # H-T3
    k = ancho(c, "KGE")
    d3 = (k[TEMP] - k[BASE]).dropna()
    print(f"H-T3: KGE temporal − base original, mediana {d3.median():+.3f} "
          f"[IC95 {ic_mediana(d3)[0]:+.3f}, {ic_mediana(d3)[1]:+.3f}], n = {len(d3)}")
    ej = figura_hidrogramas(ctx, obs, mods, c, ca)
    figura_error_pico(c)
    print("Cuencas de ejemplo:", ej)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(res[res.scope.isin(["All test basins", "Pacific"])][
        ["scope", "model", "n", "KGE_median", "KGE_ci95_lo", "KGE_ci95_hi", "peak_rel_error_median",
         "abs_peak_rel_error_median", "peak_timing_error_days_median", "share_peaks_underestimated"]].round(3))
    print(hol[["family", "comparison", "metric", "n", "wins", "losses", "p_sign", "p_wilcoxon", "median_diff_pp",
               "diff_ci95_lo_pp", "diff_ci95_hi_pp", "p_sign_holm", "p_wilcoxon_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
