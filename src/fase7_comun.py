"""Piezas comunes de los análisis 07_ (exploratorios, sensibilidad, Holm e interpretación).

NO cambia nada de la Fase 5: reutiliza src/fase5_e1e2.py (lectura de corridas, ensamble de semillas,
máximos anuales con cobertura, métricas de Q_T), src/frecuencia.py (GEV por L-momentos, bootstrap)
y src/comparacion_fase3.py (donantes con cero fuga).

1. hidrogramas(): todos los hidrogramas diarios (fecha × cuenca) por método, en las 95 cuencas de prueba.
   La primera vez lee runs/ (los 15 test_results.p de E2 pesan ~2 GB) y guarda un caché en
   data/processed/cache_07/hidrogramas.parquet; después lee el caché (segundos).
2. frecuencia(): Q50/Q100 GEV y Gumbel por cuenca, con los MISMOS años para todos los métodos
   (años válidos del observado y cobertura >= 95 % de cada modelo, como en la Fase 6).
   Trabaja en mm/d: el error relativo, el IC95 por bootstrap y el log-ratio no dependen de la escala.
3. corregir_factor_cv(): factor único por CV (mediana del log-ratio en las OTRAS folds), igual que E0.
"""
import numpy as np
import pandas as pd

from src.comparacion_fase3 import DON_CERCA, DON_SIMIL, leer_folds, ordenar_donantes, serie_donante
from src.datos import RAIZ, cargar_estaciones, cargar_serie, maximos_anuales
from src.fase5_e1e2 import (BASE, E1, E2_MEDIA, E2_MEDIANA, FIN, INICIO, ensamble, leer_experimento,
                            maximos_por_anio, metricas_q, nombre_cuantil)
from src.frecuencia import bootstrap_cuantiles, cuantiles

TABLAS = RAIZ / "results" / "tables"
FIGURAS = RAIZ / "results" / "figures"
CACHE = RAIZ / "data" / "processed" / "cache_07"
# Cuantiles diarios de E2: los preregistrados (0.50, 0.75, 0.90) y los EXPLORATORIOS (0.95, 0.975, 0.99)
Q_TODOS = (0.50, 0.75, 0.90, 0.95, 0.975, 0.99)
Q_EXPLORATORIOS = (0.95, 0.975, 0.99)
T = (50, 100)


def nombre_q(q):
    """Nombre del hidrograma de E2 con cuantil diario q (0.975 no se redondea a 0.97)."""
    return nombre_cuantil(q) if q in (0.50, 0.75, 0.90) else f"E2 CMAL q{q:g} (ensemble)"


def contexto():
    """Diccionario con estaciones, folds, cuencas de prueba, fold de cada cuenca y región."""
    estaciones = cargar_estaciones()
    folds = leer_folds()
    fold_de = {g: k for k, (_, pr) in folds.items() for g in pr}
    return {"estaciones": estaciones, "folds": folds, "fold_de": fold_de,
            "prueba": sorted(fold_de),
            "todas": sorted({g for e, pr in folds.values() for g in e + pr}),
            "region": estaciones.set_index("gauge_id").gauge_region,
            "fechas": pd.date_range(INICIO, FIN, freq="D")}


def observados(ctx):
    """Caudal observado (mm/d), registro completo, todas las cuencas de entrenamiento y prueba."""
    archivo = CACHE / "observados.parquet"
    if archivo.exists():
        return pd.read_parquet(archivo)
    obs = pd.DataFrame({g: cargar_serie(g, ["flow_obs"]).flow_obs for g in ctx["todas"]})
    CACHE.mkdir(parents=True, exist_ok=True)
    obs.to_parquet(archivo)
    return obs


def hidrogramas(ctx, caudales):
    """dict método -> DataFrame (fecha 1982–2025 × cuenca de prueba). Usa el caché si existe."""
    archivo = CACHE / "hidrogramas.parquet"
    if archivo.exists():
        tabla = pd.read_parquet(archivo)
        hid = {m: tabla[m] for m in tabla.columns.get_level_values(0).unique()}
        # cachés antiguos: el nombre de q0.975 salía redondeado a "q0.97"
        if "E2 CMAL q0.97 (ensemble)" in hid:
            hid[nombre_q(0.975)] = hid.pop("E2 CMAL q0.97 (ensemble)")
        return hid
    prueba, fechas = ctx["prueba"], ctx["fechas"]
    det = {"sim": lambda da: da}
    red = {"mean": lambda da: da.mean("samples"), "median": lambda da: da.median("samples")}
    for q in Q_TODOS:
        if q != 0.5:
            red[f"q{q:.3f}"] = lambda da, q=q: da.quantile(q, dim="samples").drop_vars("quantile")
    print("Leyendo base, E1 y E2 desde runs/ (solo la primera vez)...")
    base, _ = leer_experimento("lstm", det)
    e1, _ = leer_experimento("e1", det)
    e2, _ = leer_experimento("e2", red)
    hid = {BASE: ensamble(base["sim"], prueba, fechas), E1: ensamble(e1["sim"], prueba, fechas),
           E2_MEDIA: ensamble(e2["mean"], prueba, fechas), E2_MEDIANA: ensamble(e2["median"], prueba, fechas)}
    for q in Q_TODOS:
        hid[nombre_q(q)] = hid[E2_MEDIANA] if q == 0.5 else ensamble(e2[f"q{q:.3f}"], prueba, fechas)
    # Semillas por separado del base (para la Fase 7 y los hidrogramas de ejemplo)
    for s in sorted(base["sim"].columns.get_level_values(1).unique()):
        hid[f"Base LSTM seed {s}"] = pd.DataFrame({g: base["sim"][(g, s)] for g in prueba}).reindex(fechas)
    orden, _ = ordenar_donantes(ctx["folds"], ctx["estaciones"])
    caud = caudales.reindex(fechas)
    for nombre in (DON_CERCA, DON_SIMIL):
        hid[nombre] = pd.DataFrame({g: serie_donante(orden[g][nombre], caud)[0] for g in prueba})
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.concat(hid, axis=1).astype("float32").to_parquet(archivo)
    return hid


def anios_validos(caudales, cuencas):
    """Número de años válidos de máximos anuales del observado (regla de src.datos.maximos_anuales)."""
    return pd.Series({g: int(maximos_anuales(caudales[g]).valido.sum()) for g in cuencas})


def frecuencia(hid, metodos, cuencas, caudales, ctx, distribuciones=("GEV",), n_boot=1000):
    """Tabla larga basin × método × distribución × T con Q (mm/d), Q_obs, IC95 del observado y log_ratio.

    Mismos años para todos los métodos de `metodos` (si un método tiene un año con < 95 % de días, ese
    año sale para todos). Para reproducir la Fase 5, `metodos` debe incluir los hidrogramas de la Fase 5.
    """
    filas = []
    for g in cuencas:
        am_obs = maximos_anuales(caudales[g])
        anios = am_obs.index[am_obs.valido]
        tabla, ok = {"Observed": am_obs.qmax.reindex(anios)}, pd.Series(True, index=anios)
        for m in metodos:
            tabla[m], cob = maximos_por_anio(hid[m][g].astype(float), anios)
            ok &= cob
        am = pd.DataFrame(tabla).loc[anios[ok.values]]
        for m in am.columns:
            x = am[m].values.astype(float)
            for dist in distribuciones:
                qv = cuantiles(x, T, dist)
                ic = bootstrap_cuantiles(x, T, dist, n_boot=n_boot) if m == "Observed" else np.full((len(T), 2), np.nan)
                for i, t in enumerate(T):
                    filas.append({"basin": g, "fold": ctx["fold_de"][g], "region": ctx["region"][g],
                                  "n_years": len(x), "model": m, "distribution": dist, "T": t,
                                  "Q": qv[i], "Q_lo95": ic[i, 0], "Q_hi95": ic[i, 1]})
    q = pd.DataFrame(filas)
    ref = q[q.model == "Observed"].set_index(["basin", "distribution", "T"])[["Q", "Q_lo95", "Q_hi95"]]
    ref.columns = ["Q_obs", "Q_obs_lo95", "Q_obs_hi95"]
    q = q[q.model != "Observed"].join(ref, on=["basin", "distribution", "T"])
    q["log_ratio"] = np.log(q.Q / q.Q_obs)
    return q


def corregir_factor_cv(q, n_folds=5):
    """Agrega Q_none, Q_cf (factor único CV, por método, distribución y T) y sus errores relativos."""
    partes = []
    for (_, _, _), d in q.groupby(["model", "distribution", "T"]):
        for k in range(n_folds):
            prueba, entrena = d[d.fold == k], d[d.fold != k]
            if prueba.empty:
                continue
            x = prueba.copy()
            x["single_factor_log"] = entrena.log_ratio.median()
            x["Q_none"] = x.Q
            x["Q_cf"] = x.Q / np.exp(x.single_factor_log)
            partes.append(x)
    r = pd.concat(partes, ignore_index=True)
    r["rel_error_none"] = (r.Q_none - r.Q_obs) / r.Q_obs
    r["rel_error_cf"] = (r.Q_cf - r.Q_obs) / r.Q_obs
    return r


def metricas_resumen(d, col):
    """Métricas de E0 (src.fase5_e1e2.metricas_q) sobre la columna `col` (Q_none o Q_cf)."""
    return metricas_q(d, col)
