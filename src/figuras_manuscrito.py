"""Parte 5: figuras y tablas finales del manuscrito (en inglés), con estándar de revista (src/estilo.py).

Lee SOLO tablas ya calculadas (03_, 05_E1E2_, 06_, 07_) y los cachés de data/processed/cache_07/; no recalcula
resultados. Salida: results/figures/manuscript/ (PDF vectorial + PNG 600 dpi) y results/tables/manuscript/ (CSV).
El índice FIGURAS_MANUSCRITO.md (en results/figures/manuscript/) se escribe al final.

Uso (desde la raíz del proyecto):  python -m src.figuras_manuscrito
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from ruamel.yaml import YAML

from src import estilo
from src import fase7_comun as c
from src import fase7_interpretacion as f7
from src.datos import CAMELS, RAIZ

FIG = RAIZ / "results" / "figures" / "manuscript"
TAB = RAIZ / "results" / "tables" / "manuscript"
T = RAIZ / "results" / "tables"
REGIONES = ["Pacific", "Atlantic", "Titicaca"]
COLOR_FOLD = ["#0077BB", "#33BBEE", "#009988", "#EE7733", "#CC3311"]   # Paul Tol "vibrant"
INDICE = []
# Texto que se MUESTRA en las figuras para cada método (terminología del manuscrito v2). Las claves internas
# (estilo.CORTO, estilo.COLOR_METODO, columnas de las tablas) no cambian: este diccionario solo traduce rótulos.
ETIQUETA = {"Base LSTM": "Baseline LSTM", "E1 nsepeak": "E1 (peak-weighted loss)",
            "E2 CMAL mean": "E2 (CMAL), daily mean", "E2 CMAL median": "E2 (CMAL), daily median",
            "E2 CMAL q-CV": "E2 (CMAL), CV quantile", "Donor: nearest": "Nearest donor",
            "Donor: most similar": "Most similar donor", "flow_sim": "flow_sim (gauged ref.)"}
# Títulos de panel de la Fig. de Q100: los nombres largos se parten en dos líneas (mismo texto)
TITULO_PANEL = {"E1 nsepeak": "E1\n(peak-weighted loss)", "E2 CMAL median": "E2 (CMAL),\ndaily median",
                "E2 CMAL mean": "E2 (CMAL),\ndaily mean", "E2 CMAL q-CV": "E2 (CMAL),\nCV quantile",
                "Donor: most similar": "Most similar\ndonor"}


def registrar(nombre, script, fuentes, mensaje):
    INDICE.append((nombre, script, fuentes, mensaje))


# ================================================================================================ Fig 1
def fig1_area_estudio():
    estilo.aplicar()
    cuencas, peru, paises, vertientes = f7.capas_mapa()
    folds = pd.read_csv(T / "01_spatial_folds_proposal.csv")
    gdf = cuencas.merge(folds[["gauge_id", "fold", "rol_espacial", "frecuencia"]], on="gauge_id", how="left")
    gdf = gdf.sort_values("area", ascending=False)
    frec_eval = set(pd.read_csv(T / "05_E1E2_design_floods_by_basin.csv").basin)
    gauges = gpd.read_file(CAMELS / "04_geospatial" / "camels_pe_gauges.gpkg").merge(
        folds[["gauge_id", "rol_espacial", "gauge_region"]], on="gauge_id")
    fig = plt.figure(figsize=(estilo.DOS_COL, 6.2))
    ax = fig.add_axes([0.06, 0.25, 0.42, 0.70])
    ax2 = fig.add_axes([0.56, 0.25, 0.42, 0.70])
    # (a) folds espaciales
    f7._base_mapa(ax, peru, paises, vertientes)
    gdf[gdf.rol_espacial == "not_used"].plot(ax=ax, color="#eeeeee", edgecolor="0.7", lw=0.2)
    gdf[gdf.rol_espacial == "temporal_only"].plot(ax=ax, color="#bdbdbd", edgecolor="0.5", lw=0.3, hatch="////")
    for k in range(5):
        gdf[(gdf.rol_espacial == "cv") & (gdf.fold == k)].plot(ax=ax, color=COLOR_FOLD[k], edgecolor="0.2", lw=0.25)
    h = [Patch(fc=COLOR_FOLD[k], ec="0.2", lw=0.3, label=f"Fold {k + 1} (n = {int(((folds.rol_espacial == 'cv') & (folds.fold == k)).sum())})")
         for k in range(5)]
    h += [Patch(fc="#bdbdbd", ec="0.5", hatch="////", label="Main stem > 75 000 km² (n = 9, not in spatial CV)"),
          Patch(fc="#eeeeee", ec="0.7", label="Not used (n = 32)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=7.5, frameon=False)
    ax.set_title("Spatial cross-validation folds (no shared drainage area)", loc="left")
    estilo.etiqueta_panel(ax, "a", x=-0.1)
    # (b) estaciones por vertiente y cuencas de frecuencia
    f7._base_mapa(ax2, peru, paises, vertientes)
    for r in REGIONES:
        g = gauges[gauges.gauge_region == r]
        usados = g[g.rol_espacial == "cv"]
        ax2.scatter(usados.geometry.x, usados.geometry.y, s=12, marker=estilo.MARCA_REGION[r],
                    color=estilo.COLOR_REGION[r], edgecolor="k", lw=0.3, zorder=3,
                    label=f"{r}: test gauge (n = {len(usados)})")
        otros = g[g.rol_espacial != "cv"]
        ax2.scatter(otros.geometry.x, otros.geometry.y, s=8, marker=estilo.MARCA_REGION[r], facecolor="none",
                    edgecolor=estilo.COLOR_REGION[r], lw=0.6, zorder=2)
    fe = gauges[gauges.gauge_id.isin(frec_eval)]
    ax2.scatter(fe.geometry.x, fe.geometry.y, s=40, facecolor="none", edgecolor="k", lw=0.7, zorder=4,
                label=f"Frequency basin (≥15 valid years, n = {len(fe)})")
    ax2.scatter([], [], s=8, marker="o", facecolor="none", edgecolor="0.4", lw=0.6, label="Gauge not in spatial CV")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, fontsize=7.5, frameon=False)
    ax2.set_title("Gauges by drainage region (136 CAMELS-PE gauges)", loc="left")
    estilo.etiqueta_panel(ax2, "b", x=-0.1)
    # recuadro: Sudamérica con el Perú
    ins = fig.add_axes([0.875, 0.775, 0.10, 0.17])
    paises.plot(ax=ins, color="#e0e0e0", edgecolor="white", lw=0.2)
    peru.plot(ax=ins, color="0.25")
    ins.set_xlim(-82, -34)
    ins.set_ylim(-56, 13)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_xlabel("")
    ins.set_ylabel("")
    ins.text(0.5, 0.02, "Peru", transform=ins.transAxes, ha="center", fontsize=7.5)
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    ins.set_facecolor("white")
    estilo.guardar(fig, FIG, "Fig01_study_area")
    registrar("Fig01_study_area", "src/figuras_manuscrito.py (fig1_area_estudio)",
              "01_spatial_folds_proposal.csv, 05_E1E2_design_floods_by_basin.csv, CAMELS-PE gpkg, Natural Earth 1:50m",
              "95 test basins in 5 spatial folds without shared drainage area; 45 of them have ≥15 years for design floods.")


# ================================================================================================ Fig 2
def fig2_esquema():
    estilo.aplicar()
    fig, ax = plt.subplots(figsize=(estilo.DOS_COL, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    cajas = [
        (1, 19, 17, 19, "#e8f1fa", "CAMELS-PE v2.0",
         "136 gauges|1981–2025|6 daily forcings|20 static attributes|(none from flow)"),
        (21, 19, 17, 19, "#e8f1fa", "Regional LSTM",
         "365-day input|Baseline: NSE* loss|E1: peak-weighted|E2: CMAL head"),
        (41, 19, 17, 19, "#fdf0e3", "Spatial CV|(no leakage)",
         "5 folds × 3 seeds|no shared area|95 test basins"),
        (61, 19, 17, 19, "#e9f5ee", "Frequency|analysis",
         "annual maxima|GEV, L-moments|Q50, Q100 + CI"),
        (81, 19, 17, 19, "#e9f5ee", "Regional|correction factor",
         "from other folds|paired tests|+ Holm"),
    ]
    for x, y, w, h, col, titulo, cuerpo in cajas:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=col, ec="0.3", lw=0.7))
        ax.text(x + w / 2, y + h - 1.6, titulo.replace("|", "\n"), ha="center", va="top", fontsize=8.5,
                fontweight="bold", linespacing=1.1)
        ax.text(x + w / 2, y + h - (8.6 if "|" in titulo else 5.6), cuerpo.replace("|", "\n"), ha="center", va="top",
                fontsize=7.5, linespacing=1.25)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.add_patch(FancyArrowPatch((x, 28.5), (x + 2.6, 28.5), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="0.2"))
    # Comparadores y evaluación
    ax.add_patch(FancyBboxPatch((21, 1.5), 37, 14, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec="0.5",
                                lw=0.7, ls="--"))
    ax.text(39.5, 14.0, "Ungauged benchmarks (same folds)", ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(39.5, 10.6, "Donor transfer (mm d$^{-1}$):\nnearest or most similar donor\nflow_sim: gauged reference only",
            ha="center", va="top", fontsize=7.5, linespacing=1.25)
    ax.add_patch(FancyArrowPatch((49.5, 16.2), (49.5, 18.6), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="0.4"))
    ax.add_patch(FancyBboxPatch((61, 1.5), 37, 14, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec="0.5", lw=0.7))
    ax.text(79.5, 14.0, "Evaluation", ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(79.5, 10.6, "Daily: KGE, NSE, PBIAS, FHV\n(95 basins)\nDesign: Q100 error (45 basins)",
            ha="center", va="top", fontsize=7.5, linespacing=1.25)
    ax.add_patch(FancyArrowPatch((89.5, 18.6), (89.5, 16.2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="0.4"))
    estilo.guardar(fig, FIG, "Fig02_workflow")
    registrar("Fig02_workflow", "src/figuras_manuscrito.py (fig2_esquema)", "— (diagram)",
              "Data → regional LSTM (base, E1, E2) → leak-free spatial CV → frequency analysis → CV regional correction, against donor benchmarks.")


# ================================================================================================ Fig 3
def fig3_disponibilidad():
    estilo.aplicar()
    ctx = c.contexto()
    obs = c.observados(ctx)
    est = ctx["estaciones"].set_index("gauge_id")
    folds = pd.read_csv(T / "01_spatial_folds_proposal.csv").set_index("gauge_id")
    frac = obs.loc["1981-01-01":"2025-12-31"].notna().groupby(obs.loc["1981-01-01":"2025-12-31"].index.year).mean().T
    cv = folds.index[folds.rol_espacial == "cv"]
    frac = frac.loc[[g for g in frac.index if g in cv]]
    inicio = frac.apply(lambda r: r[r > 0].index.min() if (r > 0).any() else 2100, axis=1)
    orden = sorted(frac.index, key=lambda g: (REGIONES.index(est.loc[g, "gauge_region"]), inicio[g]))
    frac = frac.loc[orden]
    fig = plt.figure(figsize=(estilo.DOS_COL, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 3.3], width_ratios=[40, 1], hspace=0.2, wspace=0.03)
    axt = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=axt)
    cax = fig.add_subplot(gs[1, 1])
    anios = frac.columns.values
    abajo = np.zeros(len(anios))
    for r in REGIONES:
        n = (frac.loc[[g for g in orden if est.loc[g, "gauge_region"] == r]] >= 0.5).sum().values
        axt.bar(anios, n, bottom=abajo, color=estilo.COLOR_REGION[r], width=0.85, label=r, ec="none")
        abajo += n
    axt.set_ylabel("Gauges with\n≥50% obs. (n)")
    axt.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper left")
    axt.tick_params(labelbottom=False)
    im = ax.imshow(frac.values, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="none",
                   extent=[anios[0] - 0.5, anios[-1] + 0.5, len(orden) - 0.5, -0.5])
    lim = 0
    for r in REGIONES:
        n = sum(est.loc[g, "gauge_region"] == r for g in orden)
        ax.axhline(lim + n - 0.5, color="k", lw=0.6)
        ax.text(anios[0] - 1.2, lim + n / 2, f"{r}\n(n = {n})", ha="right", va="center", fontsize=8)
        lim += n
    ax.set_yticks([])
    ax.set_xlabel("Calendar year")
    for x in (2017, 2023):
        ax.axvline(x, color="#D55E00", lw=0.6, ls="--")
        axt.axvline(x, color="#D55E00", lw=0.6, ls="--")
    axt.text(2017, axt.get_ylim()[1], "El Niño 2017", color="#D55E00", fontsize=7.5, ha="right", va="top")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Fraction of days with observed flow (−)")
    estilo.etiqueta_panel(axt, "a", x=-0.075)
    estilo.etiqueta_panel(ax, "b", x=-0.075, y=1.0)
    fig.subplots_adjust(left=0.12)
    estilo.guardar(fig, FIG, "Fig03_data_availability")
    registrar("Fig03_data_availability", "src/figuras_manuscrito.py (fig3_disponibilidad)",
              "CAMELS-PE flow_obs (cache_07/observados.parquet), 01_spatial_folds_proposal.csv",
              "Observed streamflow is concentrated after 2000, which rules out a classic temporal split and motivates spatial CV.")


# ================================================================================================ Fig 4
def fig4_cdf_kge():
    estilo.aplicar()
    d = pd.read_csv(T / "05_E1E2_daily_metrics_by_basin.csv")
    fs = pd.read_csv(T / "03_benchmark_metrics_by_basin.csv")
    fs = fs[fs.model == "flow_sim (gauged reference)"].rename(columns={"model": "method"})
    d = pd.concat([d, fs[["basin", "region", "method", "KGE"]]], ignore_index=True)
    d["short"] = d.method.map(estilo.CORTO)
    metodos = ["Base LSTM", "E1 nsepeak", "E2 CMAL median", "Donor: nearest", "Donor: most similar", "flow_sim"]
    fig, ejes = plt.subplots(1, 4, figsize=(estilo.DOS_COL, 2.45), sharey=True)
    for ax, (letra, grupo) in zip(ejes, zip("abcd", ["All"] + REGIONES)):
        x = d if grupo == "All" else d[d.region == grupo]
        for m in metodos:
            k = np.sort(x[x.short == m].KGE.values)
            if len(k) == 0:
                continue
            y = np.arange(1, len(k) + 1) / len(k)
            ls = "--" if m == "flow_sim" else ((0, (3, 1.5)) if m.startswith("Donor") else "-")
            ax.step(np.clip(k, -1, 1), y, where="post", color=estilo.COLOR_METODO[m], ls=ls,
                    lw=1.5 if m == "Base LSTM" else 1.0, label=ETIQUETA.get(m, m))
        ax.set_xlim(-1, 1)
        ax.axvline(0, color="0.8", lw=0.6, zorder=0)
        ax.set_title(f"{grupo} (n = {x.basin.nunique()})", loc="left")
        ax.set_xlabel("Daily KGE (−)")
        ax.grid(alpha=0.3, lw=0.4)
        estilo.etiqueta_panel(ax, letra, x=-0.03)
    ejes[0].set_ylabel("Cumulative fraction of basins (−)")
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7.5)
    fig.text(0.99, -0.23, "KGE < −1 plotted at −1", ha="right", fontsize=7.5, color="0.4")
    fig.tight_layout()
    estilo.guardar(fig, FIG, "Fig04_kge_cdf")
    registrar("Fig04_kge_cdf", "src/figuras_manuscrito.py (fig4_cdf_kge)",
              "05_E1E2_daily_metrics_by_basin.csv, 03_benchmark_metrics_by_basin.csv (flow_sim)",
              "All LSTM variants beat both ungauged donors in daily KGE in 69–77 of 95 basins (Holm-adjusted p ≤ 2e-5); Titicaca (n = 7) is the exception.")


# ================================================================================================ Fig 5
def fig5_q100(metodos=None, nombre="Fig05_q100_model_vs_obs", supl=False):
    estilo.aplicar()
    d = pd.read_csv(T / "05_E1E2_design_floods_by_basin.csv")
    d = d[(d.distribution == "GEV") & (d["T"] == 100)].copy()
    d["short"] = d.method.map(estilo.CORTO)
    metodos = metodos or ["Base LSTM", "E1 nsepeak", "E2 CMAL median", "Donor: nearest", "Donor: most similar"]
    cols = {"none": "Q_none", "cf": "Q_single factor (CV)"}
    v = d[["Q_none", "Q_single factor (CV)", "Q_obs"]]
    lim = (v.min().min() * 0.5, v.max().max() * 2)
    ancho = max(estilo.UNA_COL * 1.15, estilo.DOS_COL * len(metodos) / 5)
    fig, ejes = plt.subplots(2, len(metodos), figsize=(ancho, 3.75), sharex=True, sharey=True)
    for j, m in enumerate(metodos):
        x = d[d.short == m]
        for i, (k, col) in enumerate(cols.items()):
            ax = ejes[i, j]
            ax.errorbar(x.Q_obs, x[col], xerr=[x.Q_obs - x.Q_obs_lo95, x.Q_obs_hi95 - x.Q_obs], fmt="none",
                        ecolor="0.8", lw=0.5, zorder=1)
            for r in REGIONES:
                xr = x[x.region == r]
                ax.scatter(xr.Q_obs, xr[col], s=9, marker=estilo.MARCA_REGION[r], color=estilo.COLOR_REGION[r],
                           edgecolor="k", lw=0.2, zorder=2, label=r)
            ax.plot(lim, lim, color="k", lw=0.6)
            for f in (1.25, 1 / 1.25):
                ax.plot(lim, [l_ * f for l_ in lim], color="0.55", lw=0.5, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            e = (x[col] - x.Q_obs) / x.Q_obs
            dentro = ((x[col] >= x.Q_obs_lo95) & (x[col] <= x.Q_obs_hi95)).sum()
            ax.text(0.04, 0.96, f"bias {e.median():+.0%}\n|err| {e.abs().median():.0%}\nin CI {dentro}/{len(x)}",
                    transform=ax.transAxes, va="top", fontsize=7.5, linespacing=1.15)
            ax.grid(alpha=0.25, which="major", lw=0.4)
            ax.set_xticks([1e1, 1e2, 1e3, 1e4])
            ax.set_yticks([1e1, 1e2, 1e3, 1e4])
            # números normales en vez de 10^n: los exponentes saldrían a < 6 pt al tamaño de impresión (ASCE)
            ax.set_xticklabels(["10", "", "1,000", ""])   # en x, década sí y década no: "1,000" y "10,000" se tocaban
            ax.set_yticklabels(["10", "100", "1,000", "10,000"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(TITULO_PANEL.get(m, ETIQUETA.get(m, m)), fontsize=8, fontweight="bold")
                ax.plot([0.02, 0.12], [1.04, 1.04], transform=ax.transAxes, color=estilo.COLOR_METODO.get(m, "k"),
                        lw=3, clip_on=False, solid_capstyle="butt")
            if i == 1:
                ax.set_xlabel("Observed Q100 (m³/s)")
        ejes[0, j].tick_params(labelbottom=False)
    ejes[0, 0].set_ylabel("Uncorrected\nmodel Q100 (m³/s)")
    ejes[1, 0].set_ylabel("Corrected (CV)\nmodel Q100 (m³/s)")
    h, l = ejes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color="k", lw=0.6), Line2D([], [], color="0.55", lw=0.5, ls=":"),
          Line2D([], [], color="0.8", lw=1.5)]
    l += ["1:1", "±25%", "95% CI of observed Q100"]
    ancha = len(metodos) >= 4
    fig.legend(h, l, ncol=6 if ancha else 3, loc="lower center", bbox_to_anchor=(0.5, -0.05 if ancha else -0.12),
               frameon=False, fontsize=7.5)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    estilo.guardar(fig, FIG, nombre)
    if not supl:
        registrar(nombre, "src/figuras_manuscrito.py (fig5_q100)", "05_E1E2_design_floods_by_basin.csv",
                  "Uncorrected, all LSTMs underestimate Q100 by 42–56% while donors overestimate; the CV single factor "
                  "removes the bias but no method is significantly better than the corrected donors after Holm.")


# ================================================================================================ Fig 6 y 7
def fig6_interpretacion():
    s = pd.read_csv(T / "07_fase7_spearman_error_atributos.csv")
    rf = pd.read_csv(T / "07_fase7_rf_importancia.csv")
    cv = pd.read_csv(T / "07_fase7_rf_cv_r2.csv")
    archivo = T / "07_fase7_importancia_grupos.csv"
    imp = pd.read_csv(archivo) if archivo.exists() else None
    f7.figura_atributos(s, rf, cv, imp, carpeta=FIG, nombre="Fig06_interpretation")
    registrar("Fig06_interpretation", "src/fase7_interpretacion.py (figura_atributos), called from src/figuras_manuscrito.py",
              "07_fase7_spearman_error_atributos.csv, 07_fase7_rf_cv_r2.csv, 07_fase7_importancia_grupos.csv",
              "Daily skill drops in small, arid basins with frequent dry and intense-rain days, but attributes explain "
              "little out of sample (RF CV R² ≤ 0.08); the base LSTM relies mostly on rainfall timing (ΔKGE −0.34), "
              "then temperature/energy (−0.21) and climate attributes (−0.13).")


def fig7_hidrogramas():
    ctx = c.contexto()
    obs = c.observados(ctx)
    hid = c.hidrogramas(ctx, obs)
    frec = pd.read_csv(RAIZ / "data" / "processed" / "cuencas_frecuencia.csv").set_index("gauge_id")
    cuencas_frec = sorted(set(frec.index) & set(ctx["fold_de"]))
    nombres = ctx["estaciones"].set_index("gauge_id").gauge_name.to_dict()
    f7.figura_hidrogramas(f7.objetivos(), obs, hid, cuencas_frec, nombres, carpeta=FIG, nombre="Fig07_example_hydrographs")
    registrar("Fig07_example_hydrographs", "src/fase7_interpretacion.py (figura_hidrogramas), called from src/figuras_manuscrito.py",
              "cache_07/hidrogramas.parquet, 07_fase7_hidrogramas_cuencas.csv",
              "The LSTM reproduces seasonality and timing but flattens flood peaks, most visibly during the 2017 coastal El Niño.")


# ================================================================================================ Suplementarias
def figS1_flow_sim():
    estilo.aplicar()
    a = pd.read_csv(T / "01_flow_sim_alpha_beta.csv")
    fig, ejes = plt.subplots(1, 2, figsize=(estilo.DOS_COL, 3.0))
    ax = ejes[0]
    ax.add_patch(plt.Rectangle((0.95, 0.95), 0.1, 0.1, fc="#e8e8e8", ec="0.4", lw=0.6, zorder=0))
    for r in REGIONES:
        x = a[a.gauge_region == r]
        ax.scatter(x.alpha, x.beta, s=10, marker=estilo.MARCA_REGION[r], color=estilo.COLOR_REGION[r], edgecolor="k",
                   lw=0.2, label=f"{r} (n = {len(x)})")
    dentro = ((a.alpha - 1).abs() <= 0.05) & ((a.beta - 1).abs() <= 0.05)
    ax.set_xlabel("Variability ratio α = σ$_{sim}$/σ$_{obs}$ (−)")
    ax.set_ylabel("Bias ratio β = μ$_{sim}$/μ$_{obs}$ (−)")
    ax.set_title(f"flow_sim, full record: {dentro.sum()}/{len(a)} gauges inside 1 ± 0.05", loc="left")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.3, lw=0.4)
    estilo.etiqueta_panel(ax, "a", x=-0.12)
    ax = ejes[1]
    ok = a.dropna(subset=["alpha_pre2021", "alpha_post2021"])
    datos = [(a.alpha - 1).abs(), (ok.alpha_pre2021 - 1).abs(), (ok.alpha_post2021 - 1).abs()]
    nombres_p = ["Full record", "Before 2021", "2021–2025"]
    salto = chr(10)
    ax.boxplot(datos, tick_labels=[f"{n}{salto}(median {v.median():.3f})" for n, v in zip(nombres_p, datos)],
               showfliers=False, widths=0.4,
               medianprops=dict(color="#D55E00"))
    ax.set_ylabel("|α − 1| (−)")
    ax.set_title(f"Sub-period deviation (n = {len(ok)} gauges with both)", loc="left")
    ax.grid(alpha=0.3, lw=0.4, axis="y")
    estilo.etiqueta_panel(ax, "b", x=-0.12)
    fig.tight_layout()
    estilo.guardar(fig, FIG, "FigS1_flow_sim_alpha_beta")
    registrar("FigS1_flow_sim_alpha_beta", "src/figuras_manuscrito.py (figS1_flow_sim)", "01_flow_sim_alpha_beta.csv",
              "flow_sim matches observed volume and variability almost exactly over the full record but not in sub-periods: "
              "it is a gauged reference, not an ungauged benchmark.")


def figS2_sensibilidad():
    estilo.aplicar()
    t = pd.read_csv(T / "07_sens_tamano_muestra.csv")
    t["short"] = t.method.map(estilo.CORTO)
    orden = [">=10 valid years", "45 frequency basins (main analysis)", ">=20 valid years"]
    etiquetas = {o: f"{o.replace('>=', '≥').replace(' (main analysis)', '')}\n(n = {int(t[t.subset == o].n_basins.iloc[0])})"
                 for o in orden}
    metodos = ["Base LSTM", "E1 nsepeak", "E2 CMAL mean", "E2 CMAL median", "Donor: nearest", "Donor: most similar"]
    fig, ejes = plt.subplots(1, 2, figsize=(estilo.DOS_COL, 2.8), sharey=False)
    for ax, (k, et, letra) in zip(ejes, (("none", "Uncorrected: median bias (%)", "a"),
                                         ("single", "Corrected (CV): median |error| (%)", "b"))):
        x0 = np.arange(len(orden))
        for i, m in enumerate(metodos):
            x = t[(t.short == m) & t.correction.str.startswith(k)].set_index("subset").loc[orden]
            y = 100 * (x.median_rel_error if k == "none" else x.median_abs_rel_error)
            ax.plot(x0 + (i - 2.5) * 0.06, y, marker="o", color=estilo.COLOR_METODO[m], ms=3.5, lw=0.9,
                    ls="-" if not m.startswith("Donor") else (0, (3, 1.5)), label=ETIQUETA.get(m, m))
        ax.set_xticks(x0)
        ax.set_xticklabels([etiquetas[o] for o in orden], fontsize=7.5)
        ax.set_ylabel(et)
        ax.grid(alpha=0.3, lw=0.4)
        if k == "none":
            ax.axhline(0, color="k", lw=0.6)
        estilo.etiqueta_panel(ax, letra, x=-0.1)
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Sensitivity of Q100 (GEV) results to the minimum record length", fontsize=8.5)
    fig.tight_layout()
    estilo.guardar(fig, FIG, "FigS2_sensitivity_record_length")
    registrar("FigS2_sensitivity_record_length", "src/figuras_manuscrito.py (figS2_sensibilidad)", "07_sens_tamano_muestra.csv",
              "Corrected E2 median has the lowest median |error| with ≥15–20 years (29–31%), but ties the base with ≥10 years (36% vs 35%); corrected donors stay at 42–58%.")


def figS3_cuantiles():
    estilo.aplicar()
    t = pd.read_csv(T / "07_expl_e2_cuantiles_altos.csv")
    base = t[t.method == "Base LSTM (ensemble)"].iloc[0]
    t = t[t.method != "Base LSTM (ensemble)"]
    fig, ejes = plt.subplots(1, 2, figsize=(estilo.DOS_COL, 3.1))
    ax = ejes[0]
    ax.axhspan(-25, 25, color="#e3f1e3", lw=0, label="±25% criterion")
    ax.plot(t.q, 100 * t.Q100_uncorrected_median_rel_error, "o-", color=estilo.COLOR_METODO["E2 CMAL median"],
            label="E2 (CMAL), uncorrected bias")
    ax.plot(t.q, 100 * t.Q100_single_factor_cv_median_abs_rel_error, "s--", color="0.35",
            label="E2 (CMAL), corrected (CV) |error|")
    ax.axhline(100 * base.Q100_uncorrected_median_rel_error, color=estilo.COLOR_METODO["Base LSTM"], ls=":",
               label="Baseline LSTM, uncorrected bias")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Median Q100 error (%)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    estilo.etiqueta_panel(ax, "a", x=-0.1)
    ax = ejes[1]
    ax.plot(t.q, t.daily_KGE_median, "o-", color=estilo.COLOR_METODO["E2 CMAL median"], label="E2 (CMAL)")
    ax.axhline(base.daily_KGE_median, color=estilo.COLOR_METODO["Base LSTM"], ls=":", label="Baseline LSTM")
    ax.axhline(base.daily_KGE_median - 0.05, color=estilo.COLOR_METODO["Base LSTM"], ls="--", lw=0.7,
               label="Baseline − 0.05 (criterion)")
    ax.set_ylabel("Median daily KGE (−)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    estilo.etiqueta_panel(ax, "b", x=-0.1)
    for ax in ejes:
        ax.axvspan(0.925, 1.0, color="0.92", zorder=0)
        ax.set_xlim(0.47, 1.0)
        ax.set_xlabel("Daily quantile q of the 100 CMAL samples (−)")
        ax.grid(alpha=0.3, lw=0.4)
        ax.text(0.9625, 1.01, "exploratory", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color="0.35")
    fig.suptitle("EXPLORATORY (post hoc): E2 daily-quantile hydrographs (q ≤ 0.90 preregistered; q0.99 ≈ 2nd-highest of 100 samples)",
                 fontsize=8.5)
    fig.tight_layout()
    estilo.guardar(fig, FIG, "FigS3_expl_e2_high_quantiles")
    registrar("FigS3_expl_e2_high_quantiles", "src/figuras_manuscrito.py (figS3_cuantiles)", "07_expl_e2_cuantiles_altos.csv",
              "EXPLORATORY (post hoc): q ≥ 0.975 removes the uncorrected Q100 bias but destroys daily skill (KGE ≤ 0.03); no q meets both criteria.")


def figS4_mapas():
    f7.figura_mapas(f7.objetivos(), carpeta=FIG, nombre="FigS4_maps_kge_q100")
    registrar("FigS4_maps_kge_q100", "src/fase7_interpretacion.py (figura_mapas), called from src/figuras_manuscrito.py",
              "05_E1E2_daily_metrics_by_basin.csv, 05_E1E2_design_floods_by_basin.csv",
              "Daily skill is high in the Andean-Atlantic basins and low on the arid north/central Pacific coast and Titicaca.")


def figS5_q100_resto():
    fig5_q100(["E2 CMAL mean", "E2 CMAL q-CV"], nombre="FigS5_q100_e2_mean_qcv", supl=True)
    registrar("FigS5_q100_e2_mean_qcv", "src/figuras_manuscrito.py (fig5_q100)", "05_E1E2_design_floods_by_basin.csv",
              "Remaining preregistered E2 hydrographs (mean and CV-selected quantile), same layout as Fig. 5.")


# ================================================================================================ Tablas
def tabla1():
    folds = pd.read_csv(T / "01_spatial_folds_proposal.csv")
    att = pd.read_csv(RAIZ / "data" / "processed" / "nh" / "attributes" / "camels_pe_attributes.csv", dtype={"gauge_id": str})
    ctx = c.contexto()
    obs = c.observados(ctx)
    va = c.anios_validos(obs, ctx["prueba"])
    frec = set(pd.read_csv(T / "05_E1E2_design_floods_by_basin.csv").basin)
    cv = folds[folds.rol_espacial == "cv"].merge(att.drop(columns=["area"], errors="ignore"), on="gauge_id")
    filas = []
    for r in REGIONES + ["All"]:
        x = cv if r == "All" else cv[cv.gauge_region == r]
        q = lambda s: f"{s.median():.2f} [{s.quantile(0.1):.2f}–{s.quantile(0.9):.2f}]"
        filas.append({"Drainage region": r, "Test basins (spatial CV)": len(x),
                      "Design-flood basins (≥15 valid years)": int(x.gauge_id.isin(frec).sum()),
                      "Area (km²), median [P10–P90]": f"{x.area.median():,.0f} [{x.area.quantile(0.1):,.0f}–{x.area.quantile(0.9):,.0f}]",
                      "Mean precipitation (mm d⁻¹)": q(x.p_mean), "Aridity (−)": q(x.aridity),
                      "Mean elevation (m a.s.l.)": f"{x.elev_mean.median():,.0f}",
                      "Valid annual-maximum years, median [P10–P90]": (lambda v: f"{v.median():.0f} [{v.quantile(0.1):.0f}–{v.quantile(0.9):.0f}]")(va.reindex(x.gauge_id).astype(float))})
    pd.DataFrame(filas).to_csv(TAB / "Table1a_data_summary.csv", index=False)
    d = pd.read_csv(CAMELS / "01_metadata" / "data_dictionary.csv", encoding="utf-8-sig")
    d = d[d.file.isin(["climatic_indices.csv", "topographic_attributes.csv", "land_cover_attributes.csv",
                       "geologic_attributes.csv", "human_intervention_attributes.csv"])].drop_duplicates("variable").set_index("variable")
    filas = []
    for a, g in f7.GRUPO_ATRIBUTO.items():
        base = {"log_area": "area", "log_reservoir_n": "reservoir_n"}.get(a, a)
        desc = d.loc[base, "description"] if base in d.index else ""
        unidad = d.loc[base, "unit"] if base in d.index else ""
        if a == "log_area":
            desc, unidad = f"log10 of: {desc}", "log10(km²)"
        elif a == "log_reservoir_n":
            desc, unidad = f"log10(1 + n) of: {desc}", "−"
        filas.append({"Group": g, "Attribute": a, "Description": desc,
                      "Unit": unidad, "Source": d.loc[base, "source"] if base in d.index else ""})
    pd.DataFrame(filas).to_csv(TAB / "Table1b_static_attributes.csv", index=False)


def tabla2():
    y = YAML()
    cfg = y.load((RAIZ / "configs" / "base_lstm.yml").read_text(encoding="utf-8"))
    filas = [
        ("Model", "CudaLSTM (NeuralHydrology 1.13)"), ("Hidden size", cfg["hidden_size"]),
        ("Input sequence length (days)", cfg["seq_length"]), ("Initial forget-gate bias", cfg["initial_forget_bias"]),
        ("Output dropout", cfg["output_dropout"]), ("Optimizer", cfg["optimizer"]),
        ("Learning rate (epoch: value)", "; ".join(f"{k}: {v}" for k, v in cfg["learning_rate"].items())),
        ("Batch size", cfg["batch_size"]), ("Epochs (fixed, no early stopping)", cfg["epochs"]),
        ("Gradient clipping (norm)", cfg["clip_gradient_norm"]),
        ("Dynamic inputs", ", ".join(cfg["dynamic_inputs"])), ("Static attributes", f"{len(cfg['static_attributes'])} (Table 1b)"),
        ("Target", "flow_obs (mm d⁻¹)"), ("Training/test period", "1982–2025 (1981 as warm-up); spatial CV"),
        ("Spatial CV", "5 folds without shared drainage area; 3 seeds (42, 43, 44); ensemble = mean of seeds"),
        ("Base loss", "NSE* (basin-normalised MSE)"),
        ("E1 loss", "peak-weighted NSE*: w(F) = (1 + 9F⁴)/2.8, F = within-basin non-exceedance of observed flow"),
        ("E2 head / loss", "CMAL, 3 asymmetric Laplace components, NLL; 100 samples/day; negative samples clipped to 0"),
        ("E2 deterministic hydrographs (preregistered)", "daily mean, median, and quantile q∈{0.50,0.75,0.90} chosen by CV"),
        ("Hardware: base", "NVIDIA RTX 4060 Laptop (8 GB), torch 2.14.1+cu126"),
        ("Hardware: E1", "NVIDIA A40 (48 GB, RunPod), torch 2.8.0+cu128"),
        ("Hardware: E2", "A40 (13 runs) + RTX 4060 Laptop (2 runs re-trained after NaN loss; 0 skipped batches)"),
    ]
    pd.DataFrame(filas, columns=["Setting", "Value"]).to_csv(TAB / "Table2_model_configuration.csv", index=False)


def tabla3():
    s = pd.read_csv(T / "05_E1E2_summary.csv")
    h = pd.read_csv(T / "07_holm_pruebas.csv")
    s = s[s["T"] == 100]
    filas = []
    for _, r in s.iterrows():
        m = r.method
        fila = {"Method": estilo.CORTO.get(m, m), "Correction": "uncorrected" if r.correction == "none" else "single factor (CV)",
                "Hardware": r.hardware,
                "Daily KGE (median, 95)": round(r.daily_KGE_median_95, 3), "Daily NSE": round(r.daily_NSE_median_95, 3),
                "Daily FHV (%)": round(r.daily_FHV_median_95, 1),
                "Q100 median error (%)": round(100 * r.median_rel_error, 1),
                "Q100 median |error| (%)": round(100 * r.median_abs_rel_error, 1),
                "Q100 within obs. CI95 (n/45)": int(r.n_within_obs_ci95), "IQR log(Q/Qobs)": round(r.iqr_log_ratio, 2)}
        def busca(fam, a, b):
            x = h[(h.family.str.startswith(fam)) & (h.method_A == a) & (h.method_B == b)]
            return None if x.empty else x.iloc[0]
        if r.correction == "none":
            x = busca("F3", m, "Base LSTM (ensemble)")
            if x is not None:
                fila["Daily KGE vs base: wins, p_Holm (sign/Wilcoxon)"] = f"{int(x.wins_A)}/95, {x.p_sign_holm:.2g} / {x.p_wilcoxon_holm:.2g}"
            for don, et in (("Donor: nearest", "nearest"), ("Donor: most similar", "similar")):
                x = busca("F1", m, don)
                if x is not None:
                    fila[f"Daily KGE vs donor {et}: wins, p_Holm (sign/Wilcoxon)"] = \
                        f"{int(x.wins_A)}/95, {x.p_sign_holm:.1g} / {x.p_wilcoxon_holm:.1g}"
            x = busca("F3", f"{m} [uncorrected]", "Base LSTM (ensemble) [uncorrected]")
            if x is not None:
                fila["Q100 vs base: wins, p_Holm (sign/Wilcoxon)"] = f"{int(x.wins_A)}/45, {x.p_sign_holm:.2f} / {x.p_wilcoxon_holm:.2f}"
        else:
            for don, et in (("Donor: nearest", "nearest"), ("Donor: most similar", "similar")):
                x = busca("F2", f"{m} [single factor CV]", f"{don} [single factor CV]")
                if x is not None:
                    fila[f"Q100 vs corrected donor {et}: wins, Δ|err| pp [CI95], p_Holm (sign/Wilcoxon)"] = \
                        (f"{int(x.wins_A)}/45, {x.median_diff_pp:+.1f} [{x.diff_ci95_lo_pp:+.1f}, {x.diff_ci95_hi_pp:+.1f}], "
                         f"{x.p_sign_holm:.2f} / {x.p_wilcoxon_holm:.2f}")
            x = busca("F3", f"{m} [single factor CV]", "Base LSTM (ensemble) [single factor CV]")
            if x is not None:
                fila["Q100 vs base: wins, p_Holm (sign/Wilcoxon)"] = f"{int(x.wins_A)}/45, {x.p_sign_holm:.2f} / {x.p_wilcoxon_holm:.2f}"
        filas.append(fila)
    pd.DataFrame(filas).to_csv(TAB / "Table3_main_results_holm.csv", index=False)


# ================================================================================================ Índice
def escribir_indice():
    lineas = ["# Figures and tables of the manuscript", "",
              "Generated by `python -m src.figuras_manuscrito` (figures: PDF vector + PNG 600 dpi; widths 90 or 190 mm;",
              "sans-serif 7.5–9 pt; Okabe–Ito colours per method, Tol colours per drainage region).",
              "Source tables are in `results/tables/`. EXPLORATORY (post hoc) material is labelled as such.", "",
              "| Figure | Script | Source tables | Message |", "|---|---|---|---|"]
    for n, s, f, m in INDICE:
        lineas.append(f"| `{n}` | `{s}` | {f} | {m} |")
    lineas += ["", "| Table | Script | Source tables | Message |", "|---|---|---|---|",
               "| `Table1a_data_summary.csv` | `src/figuras_manuscrito.py (tabla1)` | 01_spatial_folds_proposal.csv, NH attributes, flow_obs | Test and design-flood basins by drainage region with climate and record length. |",
               "| `Table1b_static_attributes.csv` | `src/figuras_manuscrito.py (tabla1)` | CAMELS-PE data_dictionary.csv | The 20 static inputs (none derived from streamflow), units and sources. |",
               "| `Table2_model_configuration.csv` | `src/figuras_manuscrito.py (tabla2)` | configs/base_lstm.yml, PROJECT_NOTES.md | Hyperparameters, E1/E2 changes and hardware of every experiment. |",
               "| `Table3_main_results_holm.csv` | `src/figuras_manuscrito.py (tabla3)` | 05_E1E2_summary.csv, 07_holm_pruebas.csv | Main results (T = 100 y) with Holm-adjusted paired tests: daily wins survive, design-flood differences do not. |"]
    (FIG / "FIGURAS_MANUSCRITO.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    for f in (fig1_area_estudio, fig2_esquema, fig3_disponibilidad, fig4_cdf_kge, fig5_q100, fig6_interpretacion,
              fig7_hidrogramas, figS1_flow_sim, figS2_sensibilidad, figS3_cuantiles, figS4_mapas, figS5_q100_resto,
              tabla1, tabla2, tabla3):
        print("->", f.__name__, flush=True)
        f()
    escribir_indice()
    print("Listo:", FIG, TAB)


if __name__ == "__main__":
    main()
