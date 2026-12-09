"""Pruebas pareadas por cuenca entre dos métodos (convención del proyecto para toda comparación).

Para cada cuenca se compara el error absoluto de A con el de B (mismo conjunto de cuencas):
  - cuencas ganadas por A (|e_A| < |e_B|);
  - prueba del signo (binomial bilateral, sin empates) y Wilcoxon de rangos con signo;
  - diferencia mediana d = |e_B| - |e_A| en puntos porcentuales (positivo = A mejor), con IC95 por
    bootstrap de cuencas (percentiles, 10 000 remuestreos, semilla 42).
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


def prueba_pareada(err_a, err_b, n_boot=10_000, semilla=42):
    """err_a, err_b: errores relativos (o absolutos) por cuenca, alineados. Devuelve un dict."""
    a = np.abs(np.asarray(err_a, dtype=float))
    b = np.abs(np.asarray(err_b, dtype=float))
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = b - a                               # > 0: A tiene menor error absoluto
    gana, pierde = int((d > 0).sum()), int((d < 0).sum())
    p_signo = binomtest(gana, gana + pierde, 0.5).pvalue if gana + pierde > 0 else np.nan
    p_wil = wilcoxon(d[d != 0]).pvalue if (d != 0).sum() > 0 else np.nan
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    meds = np.median(d[idx], axis=1)
    return {"n": len(d), "wins": gana, "losses": pierde,
            "p_sign": p_signo, "p_wilcoxon": p_wil,
            "median_diff_pp": 100 * np.median(d),
            "diff_ci95_lo_pp": 100 * np.quantile(meds, 0.025),
            "diff_ci95_hi_pp": 100 * np.quantile(meds, 0.975)}


def tabla_pareada(errores, referencia, prefijo):
    """Compara cada columna de `errores` (DataFrame cuenca × método) con la columna `referencia`.

    Devuelve un DataFrame indexado por método con columnas '<prefijo>_<estadístico>'.
    """
    filas = {}
    for m in errores.columns:
        if m == referencia:
            continue
        filas[m] = prueba_pareada(errores[m], errores[referencia])
    return pd.DataFrame(filas).T.add_prefix(f"{prefijo}_")
