"""Análisis de frecuencia de máximos anuales: Gumbel y GEV por L-momentos (Hosking, 1990).

Por qué L-momentos: con 15–40 años de datos son más robustos que la máxima verosimilitud
(no fallan al converger y se afectan menos por un valor extremo aislado).

Convenciones:
  - Gumbel:  F(x) = exp(-exp(-(x - xi)/alpha))
  - GEV (convención de Hosking, k > 0 = cola acotada, k < 0 = cola pesada):
      x(F) = xi + alpha/k * (1 - (-ln F)^k)
  - Q_T = cuantil con probabilidad de no excedencia F = 1 - 1/T.
"""
import numpy as np

EULER = 0.5772156649


def l_momentos(x):
    """Primeros tres L-momentos muestrales: l1, l2 y t3 (L-asimetría)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    j = np.arange(n)  # posición 0..n-1 en la muestra ordenada de menor a mayor
    b0 = x.mean()
    b1 = np.sum(j / (n - 1) * x) / n
    b2 = np.sum(j * (j - 1) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2


def ajustar_gumbel(x):
    l1, l2, _ = l_momentos(x)
    alpha = l2 / np.log(2)
    return {"xi": l1 - EULER * alpha, "alpha": alpha}


def cuantil_gumbel(par, T):
    F = 1 - 1 / np.asarray(T, dtype=float)
    return par["xi"] - par["alpha"] * np.log(-np.log(F))


def ajustar_gev(x):
    """GEV por L-momentos con la aproximación de Hosking et al. (1985) para k."""
    from scipy.special import gamma
    l1, l2, t3 = l_momentos(x)
    c = 2 / (3 + t3) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2
    alpha = l2 * k / ((1 - 2 ** (-k)) * gamma(1 + k))
    xi = l1 - alpha * (1 - gamma(1 + k)) / k
    return {"xi": xi, "alpha": alpha, "k": k}


def cuantil_gev(par, T):
    F = 1 - 1 / np.asarray(T, dtype=float)
    return par["xi"] + par["alpha"] / par["k"] * (1 - (-np.log(F)) ** par["k"])


DISTRIBUCIONES = {"Gumbel": (ajustar_gumbel, cuantil_gumbel),
                  "GEV": (ajustar_gev, cuantil_gev)}


def cuantiles(x, T=(50, 100), dist="GEV"):
    ajustar, cuantil = DISTRIBUCIONES[dist]
    return cuantil(ajustar(x), np.asarray(T))


def bootstrap_cuantiles(x, T=(50, 100), dist="GEV", n_boot=1000, semilla=42, nivel=0.95):
    """IC por bootstrap no paramétrico (remuestreo de los años con reemplazo, percentiles).

    Devuelve un arreglo (len(T), 2) con los límites inferior y superior.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(semilla)
    muestras = np.empty((n_boot, len(T)))
    for b in range(n_boot):
        muestras[b] = cuantiles(rng.choice(x, size=len(x), replace=True), T, dist)
    a = (1 - nivel) / 2
    return np.nanquantile(muestras, [a, 1 - a], axis=0).T
