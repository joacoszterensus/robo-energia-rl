"""Reglas de puntaje para priorizar reincidencia, factura baja y balance alto."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .historial import ConfigCriterio, CriterioActual, cargar_pueblo

_FACTURA = "consumo_facturado_kwh"
_PROMEDIO_FACTURA = "consumo_facturado_promedio_transformador_kwh"
_BALANCE = "balance_transformador_kwh"
_BALANCE_DISPONIBLE = "balance_disponible"
PERCENTIL_BALANCE = 90


@dataclass(frozen=True, kw_only=True)
class ConfigRegla(ConfigCriterio):
    """Pesos del criterio más los de factura y balance, con su escala en kWh."""

    peso_factura: float = 0.0
    peso_balance: float = 0.0
    escala_balance_kwh: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite([self.peso_factura, self.peso_balance]).all():
            raise ValueError("Los pesos de factura y balance deben ser finitos.")
        escala = self.escala_balance_kwh
        if not np.isfinite(escala) or escala < 0 or (self.peso_balance != 0 and escala == 0):
            raise ValueError("escala_balance_kwh debe ser finita y positiva si se usa el balance.")


class ReglaPuntaje(CriterioActual):
    """Suma los términos nuevos al criterio y conserva su forma de sortear casas."""

    config: ConfigRegla

    def __init__(
        self, nombres: tuple[str, ...], config: ConfigRegla, rng: np.random.Generator
    ) -> None:
        super().__init__(nombres, config, rng)
        if config.peso_factura:
            self._factura = nombres.index(_FACTURA)
            self._promedio_factura = nombres.index(_PROMEDIO_FACTURA)
        if config.peso_balance:
            self._balance = nombres.index(_BALANCE)
            self._balance_disponible = nombres.index(_BALANCE_DISPONIBLE)

    def _puntaje(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        puntaje = super()._puntaje(features)
        config = self.config
        if config.peso_factura:
            promedio = features[:, self._promedio_factura]
            proporcion = np.divide(
                features[:, self._factura], promedio, out=np.ones_like(promedio), where=promedio != 0,
            )
            puntaje += config.peso_factura * np.clip(1 - proporcion, 0, 1)
        if config.peso_balance:
            balance = np.clip(features[:, self._balance] / config.escala_balance_kwh, 0, 1)
            puntaje += config.peso_balance * features[:, self._balance_disponible] * balance
        return puntaje


def calcular_escala_balance(historial: Path, manifiesto: Mapping[str, Any]) -> float:
    """Percentil 90 de los balances disponibles en las fotos de entrenamiento."""
    nombres = manifiesto["features"]
    balance = nombres.index(_BALANCE)
    disponible = nombres.index(_BALANCE_DISPONIBLE)
    muestras = []
    for semilla in manifiesto["splits"]["entrenamiento"]:
        fotos = cargar_pueblo(historial / "entrenamiento" / f"pueblo_{semilla}.npz")["fotos"]
        muestras.append(fotos[balance][fotos[disponible] == 1])
    if not any(muestra.size for muestra in muestras):
        raise ValueError("No hay balances disponibles en las fotos de entrenamiento.")
    return float(np.percentile(np.concatenate(muestras), PERCENTIL_BALANCE))
