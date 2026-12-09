"""Verificación AUTOMÁTICA de la validación espacio-temporal (Fase 4, preregistrada el 08/12/2026).

Comprueba, DENTRO de la corrida real de entrenamiento, que ningún caudal objetivo de los años de prueba
entra al entrenamiento:
  (1) en el arreglo de objetivos que NeuralHydrology guarda por cuenca (self._y), ningún valor no NaN cae
      en los años de prueba (esto cubre también la normalización y la desviación estándar de la pérdida NSE,
      que se calculan con los mismos datos);
  (2) ninguna muestra de la tabla de búsqueda (self.lookup_table) tiene su día objetivo en los años de prueba.
Si algo falla, lanza un error y la corrida se detiene antes de la primera época.

Funciona envolviendo BaseDataset._create_lookup_table: se activa solo cuando train_start_date es una lista
(configs/base_temporal.yml) y solo para el conjunto de entrenamiento. El resultado se guarda en
<carpeta de la corrida>/verificacion_temporal.json.
"""
import json

import numpy as np
import pandas as pd

# Años hidrológicos de prueba (preregistrados; no cambiar)
ANIOS_PRUEBA = [("2016-09-01", "2017-08-31"), ("2022-09-01", "2023-08-31")]


class FugaTemporalError(RuntimeError):
    """Hay caudales objetivo de los años de prueba en el conjunto de entrenamiento."""


def _en_prueba(fechas):
    """Máscara booleana: True si la fecha cae en algún año de prueba."""
    fechas = pd.DatetimeIndex(fechas)
    m = np.zeros(len(fechas), dtype=bool)
    for ini, fin in ANIOS_PRUEBA:
        m |= (fechas >= pd.Timestamp(ini)) & (fechas <= pd.Timestamp(fin))
    return m


def verificar_dataset(ds):
    """Revisa un dataset de entrenamiento de NeuralHydrology ya construido. Devuelve un resumen o lanza error."""
    freq = ds.frequencies[0]
    n_obj_prueba, dias_prueba_vistos, cuencas_mal = 0, 0, []
    for basin, y in ds._y.items():
        fechas = ds._dates[basin][freq]
        m = _en_prueba(fechas)
        dias_prueba_vistos += int(m.sum())
        n = int((~np.isnan(y[freq].numpy()[m])).sum())
        if n:
            cuencas_mal.append(basin)
            n_obj_prueba += n
    # Día objetivo de cada muestra = último paso de la secuencia (predict_last_n = 1)
    muestras_prueba = 0
    fechas_obj = []
    for basin, idx in ds.lookup_table.values():
        fechas_obj.append(ds._dates[basin][freq][idx[0]])
    fechas_obj = pd.DatetimeIndex(fechas_obj)
    muestras_prueba = int(_en_prueba(fechas_obj).sum())
    resumen = {
        "anios_prueba": ANIOS_PRUEBA,
        "cuencas": len(ds._y),
        "muestras_entrenamiento": len(ds.lookup_table),
        "primer_dia_objetivo": str(fechas_obj.min().date()),
        "ultimo_dia_objetivo": str(fechas_obj.max().date()),
        "dias_de_prueba_presentes_como_entrada": dias_prueba_vistos,
        "objetivos_no_nan_en_prueba": n_obj_prueba,
        "muestras_con_dia_objetivo_en_prueba": muestras_prueba,
        "cuencas_con_fuga": cuencas_mal,
        "aprobada": n_obj_prueba == 0 and muestras_prueba == 0,
    }
    if not resumen["aprobada"]:
        raise FugaTemporalError(f"FUGA TEMPORAL: {resumen}")
    return resumen


def activar():
    """Envuelve BaseDataset._create_lookup_table para verificar el conjunto de entrenamiento temporal."""
    from neuralhydrology.datasetzoo.basedataset import BaseDataset
    if getattr(BaseDataset._create_lookup_table, "_verifica_temporal", False):
        return
    original = BaseDataset._create_lookup_table

    def envuelta(self, xr):
        original(self, xr)
        if self.is_train and self.period == "train" and isinstance(self.cfg.train_start_date, list):
            resumen = verificar_dataset(self)
            print(f"  VERIFICACIÓN TEMPORAL OK: {resumen['muestras_entrenamiento']} muestras, "
                  f"0 objetivos en los años de prueba ({resumen['dias_de_prueba_presentes_como_entrada']} "
                  f"días de prueba solo como entrada)", flush=True)
            destino = self.cfg.run_dir / "verificacion_temporal.json"
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    envuelta._verifica_temporal = True
    BaseDataset._create_lookup_table = envuelta
