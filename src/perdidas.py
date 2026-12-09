"""Pérdida propia para el experimento E1: NSE ponderado hacia los caudales altos ("nsepeak").

Fórmula (por lote de B muestras válidas, una predicción por muestra):

    L = (1/B) * Σ_i  w(F_i) * (ŷ_i − y_i)² / (σ_b(i) + ε)²

  - Es el NSE por cuenca de NeuralHydrology (Kratzert et al., 2019), donde σ_b es la desviación del caudal
    de la cuenca b y ε = 0.1, multiplicado por un peso w que depende del día.
  - F_i ∈ [0, 1] es el cuantil (probabilidad de no excedencia) del caudal OBSERVADO de ese día dentro
    de la serie de su propia cuenca. Se usan los percentiles 0..100 de cada cuenca de entrenamiento,
    y F es la fracción de percentiles por debajo de y_i.
  - Peso: w(F) = (1 + λ F^p) / (1 + λ/(p+1)), con λ = 9 y p = 4.
    El denominador es la media de (1 + λF^p) cuando F es uniforme, así que el peso medio es 1 y la escala
    de la pérdida (y el efecto de la tasa de aprendizaje) no cambia frente al modelo base.
    Valores: F = 0 -> 0.36; F = 0.5 -> 0.56; F = 0.9 -> 2.5; F = 0.99 -> 3.8; F = 1 -> 3.9.
    Un día de crecida (F > 0.9) pesa ~5–7 veces lo que un día mediano, y los estiajes pesan ~1/3.

Cero fuga: los percentiles salen solo de las cuencas que se cargan (las de entrenamiento al entrenar).
Las cuencas de prueba nunca entran en la pérdida de entrenamiento.

Cómo se conecta a NeuralHydrology sin modificar la librería:
  - registrar() reemplaza get_loss_obj y get_dataset en el entrenador y el evaluador: si cfg.loss es
    "nsepeak" usa esta pérdida y un GenericDataset que guarda los percentiles junto a σ_b; si no, todo
    queda igual. La llaman src.corridas.entrenar/evaluar.
  - NeuralHydrology rechaza claves desconocidas en el YAML, por eso λ y p son constantes de este módulo.
"""
import numpy as np
import torch

LAMBDA = 9.0
P = 4.0
N_PERCENTILES = 101   # percentiles 0, 1, ..., 100
NOMBRE = "nsepeak"


def peso(F, lam=LAMBDA, p=P):
    """w(F) normalizado a media 1 para F uniforme (sirve con numpy o torch)."""
    return (1 + lam * F ** p) / (1 + lam / (p + 1))


def _clases():
    """Crea las clases solo cuando se necesitan (evita importar NeuralHydrology al cargar src)."""
    from neuralhydrology.datasetzoo.genericdataset import GenericDataset
    from neuralhydrology.training.loss import MaskedNSELoss

    class GenericDatasetPicos(GenericDataset):
        """GenericDataset que además calcula σ_b y los percentiles del caudal normalizado por cuenca.

        Guarda en sample['per_basin_target_stds'] un tensor (1, 1 + 101): [σ_b, q0, q1, ..., q100].
        """

        def _load_data(self):
            # NeuralHydrology solo calcula σ_b si la pérdida se llama 'nse': lo forzamos aquí
            loss_original = self.cfg.loss
            self.cfg._cfg["loss"] = "nse"
            try:
                super()._load_data()
            finally:
                self.cfg._cfg["loss"] = loss_original

        def _create_lookup_table(self, xr):
            # xr ya está normalizado: los percentiles quedan en la misma escala que 'y' en la pérdida
            objetivo = self.cfg.target_variables[0]
            niveles = np.linspace(0, 1, N_PERCENTILES)
            for basin in self.basins:
                y = xr.sel(basin=basin)[objetivo].values
                if np.isfinite(y).sum() > 1:
                    q = np.nanquantile(y, niveles)
                else:
                    q = np.full(N_PERCENTILES, np.nan)
                std = self._per_basin_target_stds[basin][:, :1]
                self._per_basin_target_stds[basin] = torch.cat(
                    [std, torch.tensor(q, dtype=torch.float32).unsqueeze(0)], dim=1)
            super()._create_lookup_table(xr)

    class NSEPicos(MaskedNSELoss):
        """NSE por cuenca con peso w(F) por día (ver docstring del módulo)."""

        def _get_loss(self, prediction, ground_truth, **kwargs):
            mask = ~torch.isnan(ground_truth["y"])                 # [B, n, 1]
            y_hat = prediction["y_hat"][mask]
            y = ground_truth["y"][mask]
            extra = kwargs["per_basin_target_stds"]                # [B, 1, 1 + 101]
            n = prediction["y_hat"].shape[1]
            std = extra[:, :, :1].expand(-1, n, -1)[mask]
            q = extra[:, :, 1:].expand(-1, n, -1)[mask.squeeze(-1)]   # [M, 101]
            # F = fracción de percentiles de la cuenca por debajo del caudal observado del día
            F = (q < y.unsqueeze(-1)).float().mean(dim=-1)
            w = peso(F)
            return torch.mean(w * (y_hat - y) ** 2 / (std + self.eps) ** 2)

        @staticmethod
        def _subset_additional_data(additional_data, n_target):
            return additional_data   # un solo objetivo: se pasa completo [σ_b, percentiles]

    return GenericDatasetPicos, NSEPicos


_REGISTRADO = False


def registrar():
    """Conecta 'nsepeak' en el entrenador y el evaluador de NeuralHydrology (idempotente)."""
    global _REGISTRADO
    if _REGISTRADO:
        return
    import neuralhydrology.evaluation.tester as tester
    import neuralhydrology.training.basetrainer as basetrainer
    import neuralhydrology.utils.config as nhconfig

    GenericDatasetPicos, NSEPicos = _clases()

    def envolver_loss(original):
        def get_loss_obj(cfg):
            return NSEPicos(cfg) if cfg.loss.lower() == NOMBRE else original(cfg)
        return get_loss_obj

    def envolver_dataset(original):
        def get_dataset(cfg, is_train, period, basin=None, additional_features=None, id_to_int=None,
                        scaler=None):
            if cfg.loss.lower() == NOMBRE and cfg.dataset.lower() == "generic":
                return GenericDatasetPicos(cfg=cfg, is_train=is_train, period=period, basin=basin,
                                           additional_features=additional_features or [],
                                           id_to_int=id_to_int or {}, scaler=scaler or {})
            return original(cfg=cfg, is_train=is_train, period=period, basin=basin,
                            additional_features=additional_features or [], id_to_int=id_to_int or {},
                            scaler=scaler or {})
        return get_dataset

    for modulo in (basetrainer, tester):
        modulo.get_loss_obj = envolver_loss(modulo.get_loss_obj)
        modulo.get_dataset = envolver_dataset(modulo.get_dataset)
    _REGISTRADO = True
