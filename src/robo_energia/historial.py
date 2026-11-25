"""Historial offline de inspecciones generado con el criterio actual de la empresa (#7).

El criterio actual puntúa cada casa disponible con las señales que ve hoy un
inspector (denuncia, antecedente positivo, tasa de hallazgos de la zona y, si
existe, la memoria de inspecciones negativas) y elige con una softmax de
temperatura chica, más una fracción `epsilon` de visitas uniformes. Como la
elección es estocástica, la propensión exacta de cada visita queda registrada.

El historial se guarda por pueblo en un `.npz` comprimido con el estado
observable compacto (una foto de las features por semana) y las visitas
elegidas. La verdad del pueblo (quién roba) no se guarda.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .interfaces import Observacion
from .pueblo import NOMBRES_FEATURES, Pueblo

_NOMBRE_MEMORIA = "inspeccion_sin_hallazgo_reciente"
_ESCALA_TASA_ZONA = 0.05  # tasa de hallazgos de la zona que equivale a un punto de puntaje


@dataclass(frozen=True, kw_only=True)
class ConfigCriterio:
    """Pesos y ruido del criterio actual.

    El puntaje de una casa es `peso_denuncia·denuncia + peso_antecedente·antecedente
    + peso_zona·tasa_zona/0,05 − peso_memoria·memoria`. `temperatura` controla
    cuánto reparte entre casas de puntaje parecido; `epsilon` es la fracción de
    visitas elegidas uniformemente entre las disponibles.
    """

    peso_denuncia: float = 2.0
    peso_antecedente: float = 1.0
    peso_zona: float = 0.0
    peso_memoria: float = 2.0
    temperatura: float = 0.05
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        for nombre in ("peso_denuncia", "peso_antecedente", "peso_zona", "peso_memoria"):
            if not np.isfinite(getattr(self, nombre)):
                raise ValueError(f"{nombre} debe ser finito.")
        if not np.isfinite(self.temperatura) or self.temperatura <= 0:
            raise ValueError("temperatura debe ser finita y mayor que 0.")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon debe estar entre 0 y 1.")


class CriterioActual:
    """Criterio de comportamiento: softmax de puntajes mezclada con elección uniforme.

    `probabilidades` devuelve la propensión exacta de cada casa (suma 1, vale 0
    en las no disponibles). `elegir` sortea con ella y deja la propensión de la
    casa elegida en `ultima_prob`. Si falta la feature de memoria, su término
    es 0.
    """

    def __init__(
        self, nombres: tuple[str, ...], config: ConfigCriterio, rng: np.random.Generator
    ) -> None:
        self.config = config
        self._rng = rng
        self._denuncia = NOMBRES_FEATURES.index("denuncia_semana")
        self._antecedente = NOMBRES_FEATURES.index("antecedente_positivo")
        self._zona = NOMBRES_FEATURES.index("tasa_hallazgos_zona")
        self._memoria = nombres.index(_NOMBRE_MEMORIA) if _NOMBRE_MEMORIA in nombres else None
        self.ultima_prob = float("nan")

    def _softmax(self, obs: Observacion) -> NDArray[np.float64]:
        """Distribución de la parte softmax, con 0 en las casas no disponibles."""
        config = self.config
        disponibles = obs.disponibles
        if not disponibles.any():
            raise ValueError("No hay casas disponibles.")
        features = obs.features[disponibles].astype(np.float64)
        puntaje = (
            config.peso_denuncia * features[:, self._denuncia]
            + config.peso_antecedente * features[:, self._antecedente]
            + config.peso_zona * features[:, self._zona] / _ESCALA_TASA_ZONA
        )
        if self._memoria is not None:
            puntaje -= config.peso_memoria * features[:, self._memoria]
        pesos = np.exp((puntaje - puntaje.max()) / config.temperatura)
        distribucion = np.zeros(disponibles.size)
        distribucion[disponibles] = pesos / pesos.sum()
        return distribucion

    def probabilidades(self, obs: Observacion) -> NDArray[np.float64]:
        """Propensión de cada casa: `(1 − ε)·softmax + ε/n_disponibles`."""
        epsilon = self.config.epsilon
        uniforme = obs.disponibles / obs.disponibles.sum()
        probabilidades = (1 - epsilon) * self._softmax(obs) + epsilon * uniforme
        return probabilidades / probabilidades.sum()

    def elegir(self, obs: Observacion) -> int:
        probabilidades = self.probabilidades(obs)
        if self._rng.random() < self.config.epsilon:
            casa = int(self._rng.choice(np.flatnonzero(obs.disponibles)))
        else:
            softmax = self._softmax(obs)
            casa = int(self._rng.choice(softmax.size, p=softmax))
        self.ultima_prob = float(probabilidades[casa])
        return casa
