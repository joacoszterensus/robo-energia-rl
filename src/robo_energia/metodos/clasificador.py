"""Clasificación supervisada de visitas y políticas top-k para el pueblo."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from ..historial import cargar_pueblo
from ..pueblo import Observacion
from ..datos import Normalizador
from ..registro import cargar_config
from .comun import PoliticaSinRevisita

_CLASIFICADORES = {"logistica": LogisticRegression, "gbm": HistGradientBoostingClassifier}
VARIANTES = ("prob", "valor")


@dataclass(frozen=True)
class DatasetSupervisado:
    """Una fila por visita: features previas, si hubo hallazgo y el cobro en kWh."""

    features: NDArray[np.float32]
    hallazgo: NDArray[np.bool_]
    cobro_kwh: NDArray[np.float64]
    nombres_features: tuple[str, ...]


def armar_dataset(
    carpeta: str | Path, split: str, semillas: Sequence[int] | None = None,
) -> DatasetSupervisado:
    """Una fila por visita, con las features crudas previas de la casa inspeccionada.

    Hay sesgo de selección: solo tienen etiqueta las casas que el criterio actual
    decidió inspeccionar. `hallazgo` y `cobro_kwh` vienen del historial de visitas.
    """
    carpeta = Path(carpeta)
    manifiesto = cargar_config(carpeta / "manifiesto.yaml")
    semillas = manifiesto["splits"][split] if semillas is None else semillas
    if not semillas:
        raise ValueError(f"No hay pueblos pedidos para el split {split}.")
    visitas_semana = manifiesto["visitas_por_semana"]
    features, hallazgos, cobros = [], [], []
    for semilla in semillas:
        pueblo = cargar_pueblo(carpeta / split / f"pueblo_{semilla}.npz")
        semanas = pueblo["paso"] // visitas_semana
        # La casa elegida todavía está disponible: su marca semanal sigue en cero.
        features.append(pueblo["fotos"][:, semanas, pueblo["accion"]].T)
        hallazgos.append(pueblo["hallazgo"])
        cobros.append(pueblo["cobro_kwh"])
    return DatasetSupervisado(
        np.concatenate(features), np.concatenate(hallazgos), np.concatenate(cobros),
        tuple(manifiesto["features"]),
    )


def entrenar_clasificador(
    tipo: str, dataset: DatasetSupervisado, params: Mapping[str, Any], semilla: int,
    normalizador: Normalizador,
) -> LogisticRegression | HistGradientBoostingClassifier:
    """Ajusta p(hallazgo) sobre visitas, con normalización para la logística."""
    if not dataset.hallazgo.any() or dataset.hallazgo.all():
        raise ValueError("El entrenamiento necesita visitas con y sin hallazgo.")
    features = dataset.features
    if tipo == "logistica":
        features = normalizador.aplicar(features)
    return _CLASIFICADORES[tipo](random_state=semilla, **params).fit(features, dataset.hallazgo)


def entrenar_regresor(
    dataset: DatasetSupervisado, params: Mapping[str, Any], semilla: int,
) -> HistGradientBoostingRegressor:
    """Ajusta E[cobro en kWh | hallazgo, features] con los cobros conocidos."""
    conocidas = dataset.hallazgo & np.isfinite(dataset.cobro_kwh)
    if not conocidas.any():
        raise ValueError("Faltan cobros conocidos con hallazgo; generá un historial con cobro_kwh.")
    return HistGradientBoostingRegressor(random_state=semilla, **params).fit(
        dataset.features[conocidas], dataset.cobro_kwh[conocidas],
    )


@dataclass(frozen=True)
class PoliticaTopK:
    """Elige el mayor puntaje disponible; en empate gana el menor índice.

    El ambiente enmascara las elegidas, así que tres llamadas completan el top-3
    con el presupuesto semanal del pueblo. `valor` puntúa en kWh esperados.
    Con `indice_memoria`, aplica `PoliticaSinRevisita`: saltea las casas inspeccionadas
    sin hallazgo hace poco (memoria > 0), salvo que no quede ninguna otra.
    """

    clasificador: LogisticRegression | HistGradientBoostingClassifier
    variante: str = "prob"
    regresor: HistGradientBoostingRegressor | None = None
    normalizador: Normalizador | None = None
    indice_memoria: int | None = None

    def __post_init__(self) -> None:
        if self.variante not in VARIANTES:
            raise ValueError(f"Variante desconocida: {self.variante}; opciones: {VARIANTES}.")
        if self.variante == "valor" and self.regresor is None:
            raise ValueError("La variante valor necesita un regresor de energía.")

    def probabilidades(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        """Probabilidad de hallazgo por casa, a partir de features crudas."""
        if self.normalizador is not None:
            features = self.normalizador.aplicar(features)
        return self.clasificador.predict_proba(features)[:, 1]

    def elegir(self, obs: Observacion) -> int:
        """Elige la casa disponible de mayor puntaje (probabilidad, o probabilidad por kWh esperados)."""
        if self.indice_memoria is not None:
            return PoliticaSinRevisita(replace(self, indice_memoria=None), self.indice_memoria).elegir(obs)
        disponibles = np.flatnonzero(obs.disponibles)
        if not disponibles.size:
            raise ValueError("No hay casas disponibles.")
        features = obs.features[disponibles]
        puntajes = self.probabilidades(features)
        if self.variante == "valor":
            energia = np.maximum(self.regresor.predict(features), 0.0)
            puntajes = puntajes * energia
        return int(disponibles[np.argmax(puntajes)])
