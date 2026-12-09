"""Crea, entrena y evalúa las corridas de NeuralHydrology a partir de configs/base_lstm.yml.

Cada corrida = (grupo espacial k, semilla). Se escribe un YAML propio en configs/runs/
para que cada resultado quede asociado a su configuración exacta.

Ejemplo (desde la raíz del proyecto):
    from src.corridas import crear_config, entrenar, evaluar
    cfg = crear_config(fold=0, semilla=42)
    run_dir = entrenar(cfg)
    evaluar(run_dir)
"""
from pathlib import Path

from ruamel.yaml import YAML

from src.datos import RAIZ

BASE = RAIZ / "configs" / "base_lstm.yml"
CARPETA_CORRIDAS = RAIZ / "configs" / "runs"
N_FOLDS = 5
SEMILLAS = [42, 43, 44]


def crear_config(fold, semilla=42, base=BASE, nombre=None, **cambios):
    """Escribe configs/runs/<nombre>.yml a partir de la plantilla y devuelve su ruta.

    cambios: cualquier clave del YAML que se quiera reemplazar (epochs=2, device="cpu"...).
    """
    yaml = YAML()
    with open(base, encoding="utf-8") as f:
        cfg = yaml.load(f)
    nombre = nombre or f"lstm_fold{fold}_seed{semilla}"
    cfg["experiment_name"] = nombre
    cfg["seed"] = semilla
    cfg["train_basin_file"] = f"configs/folds/fold_{fold}_train.txt"
    cfg["validation_basin_file"] = f"configs/folds/fold_{fold}_train.txt"
    cfg["test_basin_file"] = f"configs/folds/fold_{fold}_test.txt"
    for clave, valor in cambios.items():
        cfg[clave] = valor
    CARPETA_CORRIDAS.mkdir(parents=True, exist_ok=True)
    salida = CARPETA_CORRIDAS / f"{nombre}.yml"
    with open(salida, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)
    return salida


def entrenar(ruta_config, gpu=None):
    """Entrena con NeuralHydrology y devuelve la carpeta de la corrida (runs/<nombre>_<fecha>)."""
    from neuralhydrology.nh_run import start_run
    from neuralhydrology.utils.config import Config

    from src.perdidas import registrar
    registrar()   # habilita la pérdida propia 'nsepeak' (E1); no cambia nada con otras pérdidas

    from src.verificar_temporal import activar
    activar()     # solo actúa si train_start_date es una lista (Fase 4); detiene la corrida si hay fuga

    cfg = Config(Path(ruta_config))
    antes = set((RAIZ / cfg.run_dir).glob(f"{cfg.experiment_name}_*")) if (RAIZ / cfg.run_dir).exists() else set()
    start_run(config_file=Path(ruta_config), gpu=gpu)
    nuevas = set((RAIZ / cfg.run_dir).glob(f"{cfg.experiment_name}_*")) - antes
    return max(nuevas, key=lambda p: p.stat().st_mtime)


def evaluar(run_dir, periodo="test", epoca=None, gpu=None):
    """Evalúa la corrida en las cuencas de prueba; devuelve un DataFrame de métricas por cuenca."""
    import pandas as pd
    from neuralhydrology.nh_run import eval_run

    from src.perdidas import registrar
    registrar()
    run_dir = Path(run_dir)
    eval_run(run_dir=run_dir, period=periodo, epoch=epoca, gpu=gpu)
    carpeta = sorted((run_dir / periodo).glob("model_epoch*"))[-1]
    return pd.read_csv(carpeta / f"{periodo}_metrics.csv", dtype={"basin": str})
