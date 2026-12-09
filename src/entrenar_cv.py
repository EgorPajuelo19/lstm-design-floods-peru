"""Entrena y evalúa las 15 corridas de la validación espacial (5 grupos × 3 semillas).

Es el equivalente local de notebooks/02_entrenamiento_colab.ipynb. Se puede interrumpir y
volver a lanzar: salta las corridas que ya guardaron el modelo de la última época.

Uso (desde la raíz del proyecto):
    python -m src.entrenar_cv                 # 30 épocas, GPU
    python -m src.entrenar_cv --folds 0 --semillas 42 --epocas 2   # prueba
    python -m src.entrenar_cv --base configs/e1_nsepeak.yml --prefijo e1   # experimento E1
    python -m src.entrenar_cv --base configs/e2_cmal.yml --prefijo e2      # experimento E2
    python -m src.entrenar_cv --base configs/e1_nsepeak.yml --prefijo e1 --folds 0 1 --semillas 42
                                              # subconjunto (varios procesos en paralelo, p. ej. RunPod)
    python -m src.entrenar_cv --prefijo e1 --solo_unir   # solo rehace la tabla con lo ya evaluado

La tabla de métricas se reconstruye SIEMPRE desde el disco (test_metrics.csv de cada corrida terminada,
en orden grupo -> semilla). Así, varios procesos que entrenan subconjuntos a la vez escriben la misma tabla
completa, sin pisarse, y su forma es idéntica a la de una sola corrida secuencial.
"""
import argparse
import os
import time
from datetime import datetime

import pandas as pd

from src.corridas import N_FOLDS, SEMILLAS, crear_config, entrenar, evaluar
from src.datos import RAIZ

TABLA_BASE = RAIZ / "results" / "tables" / "03_lstm_spatial_cv_metrics.csv"


def corrida_terminada(nombre, epocas):
    """Carpeta de una corrida previa que ya guardó el modelo de la última época (o None)."""
    for run in sorted((RAIZ / "runs").glob(f"{nombre}_*")):
        if (run / f"model_epoch{epocas:03d}.pt").exists():
            return run
    return None


def ruta_tabla(prefijo):
    if prefijo == "lstm":
        return TABLA_BASE
    if prefijo == "temp":   # validación espacio-temporal (Fase 4): tablas con prefijo 08_
        return RAIZ / "results" / "tables" / "08_temporal_spatial_cv_metrics.csv"
    return RAIZ / "results" / "tables" / f"05_{prefijo.upper()}_spatial_cv_metrics.csv"


def unir_tabla(prefijo, epocas):
    """Junta las métricas de prueba de todas las corridas terminadas del experimento (grupo -> semilla).

    Escribe primero un archivo temporal y luego lo reemplaza, para que dos procesos que terminan
    a la vez nunca dejen un CSV a medio escribir.
    """
    partes = []
    for fold in range(N_FOLDS):
        for semilla in SEMILLAS:
            run = corrida_terminada(f"{prefijo}_fold{fold}_seed{semilla}", epocas)
            archivo = None if run is None else run / "test" / f"model_epoch{epocas:03d}" / "test_metrics.csv"
            if archivo is None or not archivo.exists():
                continue
            m = pd.read_csv(archivo, dtype={"basin": str})
            m.insert(0, "seed", semilla)
            m.insert(0, "fold", fold)
            m["run_dir"] = run.name
            partes.append(m)
    if not partes:
        return None, 0
    tabla = ruta_tabla(prefijo)
    tabla.parent.mkdir(parents=True, exist_ok=True)
    tmp = tabla.with_suffix(f".tmp{os.getpid()}")
    pd.concat(partes).to_csv(tmp, index=False)
    os.replace(tmp, tabla)
    return tabla, len(partes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
    p.add_argument("--semillas", type=int, nargs="*", default=SEMILLAS)
    p.add_argument("--epocas", type=int, default=30)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=0)   # 0 es lo más estable en Windows
    p.add_argument("--base", default="configs/base_lstm.yml", help="plantilla YAML del experimento")
    p.add_argument("--prefijo", default="lstm", help="prefijo de las corridas: lstm (base), e1, e2...")
    p.add_argument("--solo_unir", action="store_true", help="no entrena: solo rehace la tabla de métricas")
    a = p.parse_args()
    base = RAIZ / a.base

    if a.solo_unir:
        tabla, n = unir_tabla(a.prefijo, a.epocas)
        print(f"Tabla con {n} corridas: {tabla}")
        return

    # Guardar pesos en la última época aunque no sea múltiplo de save_weights_every (p. ej. pruebas de
    # 2 épocas). Con 30 épocas y save_weights_every = 5 no cambia nada. No es un hiperparámetro del modelo.
    from ruamel.yaml import YAML
    cada = YAML().load(base.read_text(encoding="utf-8")).get("save_weights_every", 1)
    extra = {} if a.epocas % cada == 0 else {"save_weights_every": a.epocas}

    total = len(a.folds) * len(a.semillas)
    i = 0
    for fold in a.folds:
        for semilla in a.semillas:
            i += 1
            nombre = f"{a.prefijo}_fold{fold}_seed{semilla}"
            t0 = time.time()
            print(f"\n[{datetime.now():%Y-%m-%d %H:%M}] ({i}/{total}) {nombre}", flush=True)
            run = corrida_terminada(nombre, a.epocas)
            if run is None:
                cfg = crear_config(fold, semilla, base=base, nombre=nombre, epochs=a.epocas,
                                   device=a.device, num_workers=a.num_workers, **extra)
                run = entrenar(cfg)
            else:
                print(f"  ya entrenada en {run.name}: solo se evalúa", flush=True)
            metricas = evaluar(run, periodo="test")
            # Rehacer la tabla completa después de cada corrida (no se pierde nada si se interrumpe)
            TABLA, n = unir_tabla(a.prefijo, a.epocas)
            print(f"  NSE mediano={metricas.NSE.median():.3f} | KGE mediano={metricas.KGE.median():.3f} "
                  f"| {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M}] TERMINADO. Métricas ({n} corridas) en {TABLA}", flush=True)


if __name__ == "__main__":
    main()
