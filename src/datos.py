"""Carga de CAMELS-PE v2.0 y utilidades de disponibilidad de datos.

Rutas relativas a la raíz del proyecto (funciona igual en local y en Colab
siempre que se respete la estructura de carpetas).
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Raíz del proyecto = carpeta que contiene src/
RAIZ = Path(__file__).resolve().parents[1]
CAMELS = RAIZ / "data" / "raw" / "CAMELS-PE"

ARCHIVOS_ATRIBUTOS = [
    "climatic_indices.csv",
    "topographic_attributes.csv",
    "human_intervention_attributes.csv",
    "hydrological_signatures.csv",
    "land_cover_attributes.csv",
    "geologic_attributes.csv",
    "soil_attributes.csv",
]


def cargar_estaciones():
    """Metadatos de las 136 estaciones (stations.csv)."""
    return pd.read_csv(CAMELS / "01_metadata" / "stations.csv")


def cargar_diccionario():
    """Diccionario de variables (data_dictionary.csv)."""
    return pd.read_csv(CAMELS / "01_metadata" / "data_dictionary.csv", encoding="utf-8-sig")


def cargar_atributos(archivos=ARCHIVOS_ATRIBUTOS):
    """Une por gauge_id las tablas de atributos estáticos (una fila por cuenca).

    Si una columna se repite entre archivos se le agrega el nombre del archivo
    como prefijo para no perder información.
    """
    tabla = None
    for nombre in archivos:
        df = pd.read_csv(CAMELS / "02_attributes" / nombre)
        if tabla is None:
            tabla = df
            continue
        repetidas = [c for c in df.columns if c in tabla.columns and c != "gauge_id"]
        df = df.rename(columns={c: f"{Path(nombre).stem}_{c}" for c in repetidas})
        tabla = tabla.merge(df, on="gauge_id", how="outer")
    return tabla


def cargar_serie(gauge_id, columnas=None):
    """Serie diaria de una cuenca (03_timeseries/by_catchment/<gauge_id>.csv)."""
    ruta = CAMELS / "03_timeseries" / "by_catchment" / f"{gauge_id}.csv"
    usecols = None if columnas is None else ["date", *columnas]
    df = pd.read_csv(ruta, usecols=usecols, parse_dates=["date"])
    return df.set_index("date")


def anio_hidrologico(fechas):
    """Año hidrológico sep–ago, etiquetado con el año en que termina
    (p. ej. sep-2016 a ago-2017 -> 2017, que contiene El Niño costero 2017)."""
    fechas = pd.DatetimeIndex(fechas)
    return fechas.year + (fechas.month >= 9)


def meses_humedos(caudal, n=4):
    """Los n meses con mayor caudal medio observado (climatología de la estación)."""
    clim = caudal.groupby(caudal.index.month).mean()
    return list(clim.nlargest(n).index)


def maximos_anuales(caudal, umbral_humedo=0.90, umbral_anual=0.70, n_meses=4):
    """Serie de caudales máximos diarios anuales (año hidrológico sep–ago).

    Un año se acepta para el análisis de frecuencia si:
      - los n_meses más húmedos de la estación tienen >= umbral_humedo de días
        observados (ahí ocurre el pico, que es lo que no se puede perder), y
      - el año completo tiene >= umbral_anual de días observados.
    Devuelve un DataFrame con columnas: qmax, fecha_qmax, frac_anual, frac_humeda, valido.
    """
    caudal = caudal.copy()
    hy = anio_hidrologico(caudal.index)
    # Solo años hidrológicos completos en el calendario de la serie (>= 365 filas):
    # se descartan los extremos parciales (ene–ago 1981 y sep–dic 2025).
    filas = pd.Series(1, index=caudal.index).groupby(hy).sum()
    completos = filas[filas >= 365].index
    caudal = caudal[np.isin(hy, completos)]
    hy = anio_hidrologico(caudal.index)
    humedos = meses_humedos(caudal, n_meses)
    es_humedo = caudal.index.month.isin(humedos)

    frac_anual = caudal.notna().groupby(hy).mean()
    frac_humeda = caudal[es_humedo].notna().groupby(hy[es_humedo]).mean()
    qmax = caudal.groupby(hy).max()
    # Fecha del pico (NaT si el año no tiene ningún dato)
    fecha = caudal.groupby(hy).apply(lambda s: s.idxmax() if s.notna().any() else pd.NaT)

    salida = pd.DataFrame({
        "qmax": qmax,
        "fecha_qmax": fecha,
        "frac_anual": frac_anual,
        "frac_humeda": frac_humeda.reindex(qmax.index).fillna(0.0),
    })
    salida.index.name = "anio_hidrologico"
    salida["valido"] = (salida.frac_humeda >= umbral_humedo) & (salida.frac_anual >= umbral_anual)
    return salida
