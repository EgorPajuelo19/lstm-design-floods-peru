"""Métricas de desempeño hidrológico (KGE, NSE, PBIAS).

Todas las funciones reciben dos arreglos (observado y simulado) y descartan
los pares donde alguno de los dos es NaN antes de calcular.
"""
import numpy as np


def _pares_validos(obs, sim):
    """Devuelve obs y sim solo en los días donde ambos tienen dato."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    mascara = ~(np.isnan(obs) | np.isnan(sim))
    return obs[mascara], sim[mascara]


def nse(obs, sim):
    """Nash-Sutcliffe Efficiency: 1 es perfecto; < 0 es peor que la media observada."""
    obs, sim = _pares_validos(obs, sim)
    if len(obs) < 2 or np.var(obs) == 0:
        return np.nan
    return 1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)


def kge(obs, sim, componentes=False):
    """Kling-Gupta Efficiency (Gupta et al., 2009).

    KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
      r     = correlación de Pearson (sincronía)
      alpha = std_sim / std_obs (variabilidad)
      beta  = media_sim / media_obs (sesgo de volumen)
    Con componentes=True devuelve (kge, r, alpha, beta).
    """
    obs, sim = _pares_validos(obs, sim)
    if len(obs) < 2 or obs.std() == 0 or obs.mean() == 0:
        return (np.nan,) * 4 if componentes else np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    valor = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return (valor, r, alpha, beta) if componentes else valor


def pbias(obs, sim):
    """Sesgo porcentual: positivo = el modelo sobreestima el volumen."""
    obs, sim = _pares_validos(obs, sim)
    if len(obs) == 0 or obs.sum() == 0:
        return np.nan
    return 100 * (sim.sum() - obs.sum()) / obs.sum()


def fhv(obs, sim, h=0.02):
    """Sesgo en el volumen de caudales altos, FHV (Yilmaz et al., 2008), en %.

    Ordena obs y sim por separado (curvas de duración) y compara el 2 % más alto
    de cada una. Negativo = el modelo subestima los picos. Misma definición que NeuralHydrology.
    """
    obs, sim = _pares_validos(obs, sim)
    if len(obs) == 0:
        return np.nan
    obs = np.sort(obs)[::-1]
    sim = np.sort(sim)[::-1]
    n = max(int(np.round(h * len(obs))), 1)
    obs_h, sim_h = obs[:n], sim[:n]
    if obs_h.sum() == 0:
        return np.nan
    return 100 * (sim_h.sum() - obs_h.sum()) / obs_h.sum()
