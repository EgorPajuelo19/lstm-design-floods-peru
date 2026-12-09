"""Fase 7: interpretación (sin reentrenar). Partes 4A, 4B (resumen), 4C y 4D del encargo 07_.

4A ¿Dónde falla el modelo? Por cuenca, KGE diario (95 cuencas) y log(Q100_mod/Q100_obs) sin corregir (45 cuencas)
   del base y de E2 mediana, contra los 20 atributos estáticos del LSTM:
     - Spearman con IC95 por bootstrap de cuencas (2000 remuestreos, semilla 42);
     - random forest pequeño (300 árboles, min_samples_leaf = 5) con validación cruzada por los MISMOS 5 grupos
       espaciales (R² de CV con las predicciones fuera de grupo) e importancia por permutación en el grupo de prueba.
     El KGE se recorta a [−1, 1] para el random forest (Magunchal y otras cuencas con KGE muy negativo dominarían
     el error cuadrático); Spearman no lo necesita (usa rangos).
4B Resumen de la importancia por grupos (predicciones de src/fase7_importancia.py): caída del KGE diario y
   cambio de Q100 al perturbar cada grupo, con el ensamble de las 3 semillas (igual que el modelo base).
4C Mapas: KGE diario del base y error de Q100 corregido (factor CV) de E2 mediana, con las vertientes.
4D Hidrogramas de ejemplo: 3 cuencas (buena, típica y mala según el KGE del base, percentiles 90/50/10 de las
   45 cuencas de frecuencia) y un acercamiento a El Niño costero 2017 en una cuenca del Pacífico.

Uso:  python -m src.fase7_interpretacion            (4A, 4C, 4D; y 4B si ya existen las predicciones)
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from ruamel.yaml import YAML
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

from src import estilo
from src import fase7_comun as c
from src.comparacion_fase3 import DON_SIMIL
from src.datos import CAMELS, RAIZ, maximos_anuales
from src.fase5_e1e2 import BASE, E2_MEDIANA
from src.metricas import kge

TABLAS, FIGURAS = c.TABLAS, c.FIGURAS
MAGUNCHAL = "PE_472B2370"

NOMBRE_ATRIBUTO = {
    "p_mean": "Mean precipitation", "pet_mean": "Mean PET", "aridity": "Aridity (PET/P)",
    "p_seasonality": "Precip. seasonality", "high_prec_freq": "High-precip. frequency",
    "high_prec_dur": "High-precip. duration", "low_prec_freq": "Low-precip. frequency",
    "low_prec_dur": "Low-precip. duration", "log_area": "log10(area)", "elev_mean": "Mean elevation",
    "slope_mean": "Mean slope", "forest_perc": "Forest (%)", "agricul_perc": "Agriculture (%)",
    "non_forest_perc": "Non-forest veg. (%)", "glacier_perc": "Glacier (%)", "water_body_perc": "Water bodies (%)",
    "geol_porosity": "Porosity", "geol_permeability": "Permeability", "carbonate_rocks_perc": "Carbonate rocks (%)",
    "log_reservoir_n": "log10(1 + n reservoirs)",
}
GRUPO_ATRIBUTO = {**{a: "Climate" for a in ["p_mean", "pet_mean", "aridity", "p_seasonality", "high_prec_freq",
                                             "high_prec_dur", "low_prec_freq", "low_prec_dur"]},
                  **{a: "Topography" for a in ["log_area", "elev_mean", "slope_mean"]},
                  **{a: "Land cover" for a in ["forest_perc", "agricul_perc", "non_forest_perc", "glacier_perc",
                                               "water_body_perc"]},
                  **{a: "Geology" for a in ["geol_porosity", "geol_permeability", "carbonate_rocks_perc"]},
                  "log_reservoir_n": "Reservoirs"}


def atributos():
    cfg = YAML().load((RAIZ / "configs" / "base_lstm.yml").read_text(encoding="utf-8"))
    t = pd.read_csv(RAIZ / "data" / "processed" / "nh" / "attributes" / "camels_pe_attributes.csv",
                    dtype={"gauge_id": str}).set_index("gauge_id")
    return t[list(cfg["static_attributes"])].astype(float)


def objetivos():
    """DataFrame por cuenca con fold, región y los 4 errores a explicar."""
    diaria = pd.read_csv(TABLAS / "05_E1E2_daily_metrics_by_basin.csv")
    dis = pd.read_csv(TABLAS / "05_E1E2_design_floods_by_basin.csv")
    d100 = dis[(dis.distribution == "GEV") & (dis["T"] == 100)]
    out = diaria[diaria.method == BASE].set_index("basin")[["fold", "region"]].copy()
    out["KGE_base"] = diaria[diaria.method == BASE].set_index("basin").KGE
    out["KGE_E2median"] = diaria[diaria.method == E2_MEDIANA].set_index("basin").KGE
    for m, et in ((BASE, "base"), (E2_MEDIANA, "E2median")):
        x = d100[d100.method == m].set_index("basin")
        out[f"logQ100ratio_{et}"] = np.log(x.Q_none / x.Q_obs)
        out[f"Q100err_cf_{et}"] = x["rel_error_single factor (CV)"]
    return out


TARGETS = {"KGE_base": "Daily KGE, base LSTM", "KGE_E2median": "Daily KGE, E2 median",
           "logQ100ratio_base": "log(Q100 mod/obs), base", "logQ100ratio_E2median": "log(Q100 mod/obs), E2 median"}


# ------------------------------------------------------------------------------------------------- 4A
def parte4a():
    obj, att = objetivos(), atributos()
    rng = np.random.default_rng(42)
    filas_s, filas_rf, filas_cv = [], [], []
    for tg, etiqueta in TARGETS.items():
        d = obj[[tg, "fold"]].dropna().join(att)
        y = d[tg].values
        n = len(d)
        idx_boot = rng.integers(0, n, size=(2000, n))
        for a in att.columns:
            x = d[a].values
            rho = spearmanr(x, y).statistic
            boots = np.array([spearmanr(x[i], y[i]).statistic for i in idx_boot])
            filas_s.append({"target": tg, "target_label": etiqueta, "n_basins": n, "attribute": a,
                            "attribute_label": NOMBRE_ATRIBUTO[a], "group": GRUPO_ATRIBUTO[a], "spearman_rho": rho,
                            "ci95_lo": np.nanquantile(boots, 0.025), "ci95_hi": np.nanquantile(boots, 0.975),
                            "p_value": spearmanr(x, y).pvalue})
        # Random forest con CV por grupos espaciales
        yy = np.clip(y, -1, 1) if tg.startswith("KGE") else y
        X = d[att.columns].values
        pred = np.full(n, np.nan)
        imp = []
        for k in sorted(d.fold.unique()):
            tr, te = (d.fold != k).values, (d.fold == k).values
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, random_state=42)
            rf.fit(X[tr], yy[tr])
            pred[te] = rf.predict(X[te])
            pi = permutation_importance(rf, X[te], yy[te], n_repeats=30, random_state=42, scoring="r2")
            imp.append(pi.importances_mean)
        r2 = r2_score(yy, pred)
        filas_cv.append({"target": tg, "target_label": etiqueta, "n_basins": n, "cv_R2_spatial_folds": r2,
                         "KGE_clipped_to_minus1": tg.startswith("KGE")})
        imp = np.array(imp)
        for j, a in enumerate(att.columns):
            filas_rf.append({"target": tg, "target_label": etiqueta, "attribute": a,
                             "attribute_label": NOMBRE_ATRIBUTO[a], "group": GRUPO_ATRIBUTO[a],
                             "perm_importance_mean_drop_R2": imp[:, j].mean(), "perm_importance_sd_folds": imp[:, j].std(),
                             "cv_R2_model": r2})
    s = pd.DataFrame(filas_s)
    s["ci95_excludes_0"] = (s.ci95_lo > 0) | (s.ci95_hi < 0)
    s.round(4).to_csv(TABLAS / "07_fase7_spearman_error_atributos.csv", index=False)
    rf = pd.DataFrame(filas_rf)
    rf.round(4).to_csv(TABLAS / "07_fase7_rf_importancia.csv", index=False)
    cv = pd.DataFrame(filas_cv)
    cv.round(4).to_csv(TABLAS / "07_fase7_rf_cv_r2.csv", index=False)
    # Por vertiente y caso atípico
    reg = obj.groupby("region").agg(n=("KGE_base", "size"), KGE_base=("KGE_base", "median"),
                                    KGE_E2median=("KGE_E2median", "median"),
                                    n_Q100=("logQ100ratio_base", "count"),
                                    Q100_ratio_base=("logQ100ratio_base", lambda v: np.exp(v.median())),
                                    Q100_ratio_E2median=("logQ100ratio_E2median", lambda v: np.exp(v.median())),
                                    Q100err_cf_E2median=("Q100err_cf_E2median", "median"))
    reg.round(3).to_csv(TABLAS / "07_fase7_resumen_por_vertiente.csv")
    return s, rf, cv, reg, obj, att


def figura_atributos(s, rf, cv, imp_grupos=None, carpeta=FIGURAS, nombre="07_fase7_error_vs_atributos"):
    """(a) Spearman por atributo (4 objetivos) y (b) importancia por grupos de entradas (4B), si existe."""
    estilo.aplicar()
    orden = list(NOMBRE_ATRIBUTO.values())
    tg = list(TARGETS)
    corto = {"KGE_base": "Daily KGE|baseline", "KGE_E2median": "Daily KGE|E2 median",
             "logQ100ratio_base": "Q100 ratio|baseline", "logQ100ratio_E2median": "Q100 ratio|E2 median"}
    fig = plt.figure(figsize=(estilo.DOS_COL, 4.6))
    if imp_grupos is not None:
        gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 0.05, 0.95, 1.0], wspace=0.08)
        ax, cax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 0.05], wspace=0.08)
        ax, cax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    m = s.pivot(index="attribute_label", columns="target", values="spearman_rho").loc[orden, tg]
    sig = s.pivot(index="attribute_label", columns="target", values="ci95_excludes_0").loc[orden, tg]
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:+.2f}{'*' if sig.values[i, j] else ''}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.45 else "black")
    r2 = cv.set_index("target").cv_R2_spatial_folds
    salto = chr(10)
    ax.set_xticks(range(len(tg)))
    ax.set_xticklabels([corto[t].replace("|", salto) + f"{salto}n = {int(s[s.target == t].n_basins.iloc[0])}"
                        f"{salto}R²cv {r2[t]:.2f}" for t in tg], fontsize=7.5)
    ax.set_yticks(range(len(orden)))
    ax.set_yticklabels(orden, fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    for y0 in (7.5, 10.5, 15.5, 18.5):
        ax.axhline(y0, color="white", lw=1.5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Spearman ρ (−)")
    ax.set_title("Basin error vs. static attributes\n(* 95% CI excludes 0; R²cv: random forest, spatial folds)",
                 fontsize=8, loc="left")
    estilo.etiqueta_panel(ax, "a", x=-0.36)
    if imp_grupos is not None:
        ax2 = fig.add_subplot(gs[3])
        g = imp_grupos.sort_values("dKGE_median")
        y = np.arange(len(g))
        caida = -g.dKGE_median
        ax2.barh(y, caida, color=estilo.COLOR_METODO["Base LSTM"], height=0.6)
        ax2.errorbar(caida, y, xerr=[g.dKGE_p75 - g.dKGE_median, g.dKGE_median - g.dKGE_p25],
                     fmt="none", ecolor="0.3", lw=0.7, capsize=1.5)
        ax2.set_yticks(y)
        ax2.set_yticklabels(g.group, fontsize=8)
        ax2.set_xlabel("Drop in daily KGE when perturbed (−)\n(median of 95 test basins; bars: IQR)")
        ax2.axvline(0, color="k", lw=0.6)
        derecha = (-g.dKGE_p25).max()
        for yi, (_, fila) in zip(y, g.iterrows()):
            ax2.text(derecha + 0.03, yi, f"ΔQ100 {fila.Q100_change_median:+.0%}", va="center", ha="left", fontsize=7.5)
        ax2.set_xlim(min(0, caida.min()) - 0.02, derecha + 0.32)
        ax2.set_title("Grouped permutation importance\n(baseline LSTM, 3-seed ensemble)", fontsize=8, loc="left")
        estilo.etiqueta_panel(ax2, "b", x=-0.05)
    estilo.guardar(fig, carpeta, nombre)


# ------------------------------------------------------------------------------------------------- 4B
def parte4b(obs, ctx, cuencas_frec):
    """Resume data/processed/cache_07/perm_pred/: ΔKGE y cambio de Q100 por grupo (ensamble de 3 semillas)."""
    from src.fase7_importancia import GRUPOS, PRED, slug
    from src.frecuencia import cuantiles
    from src.fase5_e1e2 import maximos_por_anio
    filas = []
    ens = {}
    for grupo in GRUPOS:
        partes = []
        for k in range(5):
            semillas = [pd.read_parquet(f) for f in sorted(PRED.glob(f"fold{k}_seed*_{slug(grupo)}.parquet"))]
            if len(semillas) != 3:
                return None
            partes.append(sum(semillas) / 3)
        ens[grupo] = pd.concat(partes, axis=1).reindex(ctx["fechas"])
    ref = ens["Reference"]
    for g in ctx["prueba"]:
        o = obs[g].reindex(ctx["fechas"])
        k_ref = kge(o, ref[g])
        am = maximos_anuales(obs[g])
        anios = am.index[am.valido]
        for grupo in GRUPOS[1:]:
            fila = {"basin": g, "fold": ctx["fold_de"][g], "region": ctx["region"][g], "group": grupo,
                    "KGE_reference": k_ref, "KGE_perturbed": kge(o, ens[grupo][g])}
            fila["dKGE"] = fila["KGE_perturbed"] - k_ref
            if g in cuencas_frec:
                x_ref, ok1 = maximos_por_anio(ref[g], anios)
                x_per, ok2 = maximos_por_anio(ens[grupo][g], anios)
                ok = (ok1 & ok2).values
                q_ref = cuantiles(x_ref.values[ok], (100,), "GEV")[0]
                q_per = cuantiles(x_per.values[ok], (100,), "GEV")[0]
                fila["Q100_change"] = q_per / q_ref - 1
            filas.append(fila)
    t = pd.DataFrame(filas)
    t.round(4).to_csv(TABLAS / "07_fase7_importancia_grupos_por_cuenca.csv", index=False)
    res = t.groupby("group").agg(n_basins=("basin", "nunique"), dKGE_median=("dKGE", "median"),
                                 dKGE_p25=("dKGE", lambda v: v.quantile(0.25)),
                                 dKGE_p75=("dKGE", lambda v: v.quantile(0.75)),
                                 n_Q100_basins=("Q100_change", "count"),
                                 Q100_change_median=("Q100_change", "median"),
                                 Q100_abs_change_median=("Q100_change", lambda v: v.abs().median())).reset_index()
    res.insert(1, "type", res.group.map(lambda x: "dynamic (time-shifted)" if x in ("Rainfall", "Temperature & energy")
                                        else "static (permuted among test basins)"))
    res = res.sort_values("dKGE_median")
    res.round(4).to_csv(TABLAS / "07_fase7_importancia_grupos.csv", index=False)
    return res


# ------------------------------------------------------------------------------------------------- 4C
def capas_mapa():
    cuencas = gpd.read_file(CAMELS / "04_geospatial" / "camels_pe_catchments.gpkg")
    est = pd.read_csv(CAMELS / "01_metadata" / "stations.csv", dtype={"gauge_id": str})
    cuencas = cuencas.merge(est[["gauge_id", "gauge_region"]], on="gauge_id")
    cuencas["geometry"] = cuencas.geometry.simplify(0.01)
    paises = gpd.read_file(f"zip://{RAIZ / 'data' / 'external' / 'natural_earth' / 'ne_50m_admin_0_countries.zip'}")
    peru = paises[paises.ADMIN == "Peru"]
    vertientes = cuencas.dissolve("gauge_region").reset_index()
    return cuencas, peru, paises, vertientes


def _base_mapa(ax, peru, paises, vertientes):
    paises.plot(ax=ax, color="#f2f2f2", edgecolor="#bdbdbd", lw=0.4)
    peru.plot(ax=ax, color="white", edgecolor="0.35", lw=0.6)
    for r, col in estilo.COLOR_REGION.items():
        vertientes[vertientes.gauge_region == r].boundary.plot(ax=ax, color=col, lw=1.0)
    ax.set_xlim(-81.6, -68.4)
    ax.set_ylim(-18.6, 0.3)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel("Longitude (°)", fontsize=8)
    ax.set_ylabel("Latitude (°)", fontsize=8)


def figura_mapas(obj, carpeta=FIGURAS, nombre="07_fase7_mapas_kge_q100"):
    estilo.aplicar()
    cuencas, peru, paises, vertientes = capas_mapa()
    gdf = cuencas.merge(obj.reset_index().rename(columns={"basin": "gauge_id"}), on="gauge_id", how="left")
    gdf = gdf.sort_values("area", ascending=False)       # las grandes debajo, las pequeñas encima
    fig, ejes = plt.subplots(1, 2, figsize=(estilo.DOS_COL, 4.6))
    # (a) KGE diario del base
    ax = ejes[0]
    _base_mapa(ax, peru, paises, vertientes)
    otras = gdf[gdf.KGE_base.isna()]
    otras.plot(ax=ax, color="#d9d9d9", edgecolor="0.6", lw=0.2)
    limites = [-1, 0, 0.25, 0.5, 0.75, 1]
    cmap = ListedColormap(["#d7191c", "#fdae61", "#ffffbf", "#abd9e9", "#2c7bb6"])
    norm = BoundaryNorm(limites, cmap.N)
    gdf[gdf.KGE_base.notna()].assign(k=lambda d: d.KGE_base.clip(-1, 1)).plot(
        ax=ax, column="k", cmap=cmap, norm=norm, edgecolor="0.25", lw=0.25)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, ticks=limites)
    cb.set_label("Daily KGE, baseline LSTM (−) [values < −1 shown as −1]")
    ax.set_title(f"Daily KGE in {int(gdf.KGE_base.notna().sum())} ungauged test basins", loc="left")
    estilo.etiqueta_panel(ax, "a", x=-0.12)
    # (b) error de Q100 corregido de E2 mediana
    ax = ejes[1]
    _base_mapa(ax, peru, paises, vertientes)
    gdf[gdf.Q100err_cf_E2median.isna()].plot(ax=ax, color="#d9d9d9", edgecolor="0.6", lw=0.2)
    v = gdf[gdf.Q100err_cf_E2median.notna()].copy()
    v["e"] = 100 * v.Q100err_cf_E2median.clip(-1, 1.5)
    norm2 = TwoSlopeNorm(vmin=-100, vcenter=0, vmax=150)
    v.plot(ax=ax, column="e", cmap="PuOr", norm=norm2, edgecolor="0.25", lw=0.25)
    sm2 = plt.cm.ScalarMappable(cmap="PuOr", norm=norm2)
    cb2 = fig.colorbar(sm2, ax=ax, fraction=0.035, pad=0.02)
    cb2.set_label("Q100 error, E2 median + regional correction factor (%) [clipped at +150]")
    ax.set_title(f"Corrected Q100 error in {len(v)} frequency basins", loc="left")
    estilo.etiqueta_panel(ax, "b", x=-0.12)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col, lw=1.2, label=f"{r} drainage") for r, col in estilo.COLOR_REGION.items()]
    h.append(plt.Rectangle((0, 0), 1, 1, fc="#d9d9d9", ec="0.6", lw=0.3, label="Not evaluated"))
    ejes[0].legend(handles=h, loc="lower left", fontsize=7.5, frameon=True, framealpha=0.9)
    fig.tight_layout()
    estilo.guardar(fig, carpeta, nombre)


# ------------------------------------------------------------------------------------------------- 4D
def elegir_cuencas(obj, obs, cuencas_frec):
    k = obj.loc[cuencas_frec, "KGE_base"]
    elegidas = {}
    for etiqueta, p in (("Good", 0.9), ("Typical", 0.5), ("Poor", 0.1)):
        elegidas[etiqueta] = (k - k.quantile(p)).abs().idxmin()
    # El Niño costero 2017: cuenca del Pacífico (de las 45) con más días observados en ene–abr 2017
    pac = [g for g in cuencas_frec if obj.loc[g, "region"] == "Pacific"]
    cobertura = {g: obs[g].loc["2017-01-01":"2017-04-30"].notna().mean() for g in pac}
    cand = [g for g, v in cobertura.items() if v >= 0.95]
    # entre las que tienen datos, la de mayor pico observado en 2017 relativo a su Q100 observado (evento notable)
    ratio = {g: obs[g].loc["2017-01-01":"2017-04-30"].max() / obs[g].quantile(0.999) for g in cand}
    elegidas["El Niño 2017"] = max(ratio, key=ratio.get) if ratio else None
    return elegidas


def figura_hidrogramas(obj, obs, hid, cuencas_frec, nombres, carpeta=FIGURAS, nombre="07_fase7_hidrogramas"):
    estilo.aplicar()
    elegidas = elegir_cuencas(obj, obs, cuencas_frec)
    series = [("Observed", None), ("Base LSTM", BASE), ("E2 CMAL median", E2_MEDIANA), ("Donor: most similar", DON_SIMIL)]
    # texto mostrado en la leyenda (terminología del manuscrito v2); las claves de color no cambian
    rotulo = {"Base LSTM": "Baseline LSTM", "E2 CMAL median": "E2 (CMAL), daily median",
              "Donor: most similar": "Most similar donor"}
    filas = [e for e in ("Good", "Typical", "Poor") if elegidas.get(e)]
    zoom = elegidas.get("El Niño 2017")
    n = len(filas) + (1 if zoom else 0)
    fig, ejes = plt.subplots(n, 1, figsize=(estilo.DOS_COL, 1.75 * n + 0.3))
    info = []
    for i, et in enumerate(filas + (["El Niño 2017"] if zoom else [])):
        g = elegidas[et]
        ax = ejes[i]
        o = obs[g]
        if et == "El Niño 2017":
            ini, fin = pd.Timestamp("2016-12-01"), pd.Timestamp("2017-05-31")
        else:
            # ventana de 3 años hidrológicos centrada en el mayor pico observado dentro de 1982–2025
            pico = o.loc["1982-09-01":"2025-08-31"].idxmax()
            ini = pd.Timestamp(year=pico.year - (1 if pico.month < 9 else 0) - 1, month=9, day=1)
            fin = ini + pd.DateOffset(years=3) - pd.Timedelta(days=1)
        for etq, m in series:
            s = (o if m is None else hid[m][g].astype(float)).loc[ini:fin]
            ax.plot(s.index, s.values, color=estilo.COLOR_METODO[etq], lw=0.9 if m else 1.1,
                    ls="-" if m != DON_SIMIL else (0, (3, 1.5)), label=rotulo.get(etq, etq), zorder=3 if m is None else 2)
        kb = obj.loc[g, "KGE_base"]
        ke = obj.loc[g, "KGE_E2median"]
        titulo = f"{et}: {nombres.get(g, g)} ({g}, {obj.loc[g, 'region']}) — daily KGE baseline {kb:.2f}, E2 median {ke:.2f}"
        ax.set_title(titulo, loc="left", fontsize=8)
        ax.set_ylabel("Q (mm/d)")   # sin superíndice: ASCE pide texto >= 6 pt al tamaño de impresión
        ax.set_xlim(ini, fin)
        ax.grid(alpha=0.3, lw=0.4)
        info.append({"panel": et, "basin": g, "name": nombres.get(g, g), "region": obj.loc[g, "region"],
                     "KGE_base": kb, "KGE_E2median": ke, "window_start": ini.date(), "window_end": fin.date()})
        estilo.etiqueta_panel(ax, "abcd"[i], x=-0.045)
    # leyenda común bajo los paneles: dentro del panel (a) la tapaba el pico de 2020
    h, l = ejes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=7.5, frameon=False)
    estilo.guardar(fig, carpeta, nombre)
    pd.DataFrame(info).to_csv(TABLAS / "07_fase7_hidrogramas_cuencas.csv", index=False)
    return pd.DataFrame(info)


def main():
    pd.set_option("display.width", 220)
    ctx = c.contexto()
    obs = c.observados(ctx)
    hid = c.hidrogramas(ctx, obs)
    frec = pd.read_csv(RAIZ / "data" / "processed" / "cuencas_frecuencia.csv").set_index("gauge_id")
    cuencas_frec = sorted(set(frec.index) & set(ctx["fold_de"]))
    nombres = ctx["estaciones"].set_index("gauge_id").gauge_name.to_dict() \
        if "gauge_name" in ctx["estaciones"].columns else {}

    s, rf, cv, reg, obj, att = parte4a()
    print(cv.round(3).to_string(index=False))
    top = s[s.ci95_excludes_0].sort_values(["target", "spearman_rho"])
    print(top[["target", "attribute", "spearman_rho", "ci95_lo", "ci95_hi"]].round(3).to_string(index=False))
    print(rf.sort_values(["target", "perm_importance_mean_drop_R2"], ascending=[True, False])
          .groupby("target").head(5)[["target", "attribute", "perm_importance_mean_drop_R2"]].round(3).to_string(index=False))
    print(reg.round(3))
    print("Magunchal:", obj.loc[MAGUNCHAL].to_dict() if MAGUNCHAL in obj.index else "no está")
    print("Spearman log_area vs log_reservoir_n (95):",
          round(spearmanr(att.loc[obj.index, "log_area"], att.loc[obj.index, "log_reservoir_n"]).statistic, 3))
    if MAGUNCHAL in att.index:
        pct = (att.loc[obj.index] <= att.loc[MAGUNCHAL]).mean()
        print("Magunchal percentiles de atributos (entre las 95):", pct.round(2).to_dict())

    imp = parte4b(obs, ctx, cuencas_frec)
    if imp is not None:
        print(imp.round(3).to_string(index=False))
    figura_atributos(s, rf, cv, imp)
    figura_mapas(obj)
    print(figura_hidrogramas(obj, obs, hid, cuencas_frec, nombres).to_string(index=False))


if __name__ == "__main__":
    main()
