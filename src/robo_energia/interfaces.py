"""Contrato común del simulador, las políticas y el historial offline."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass
class Observacion:
    """Información disponible para elegir la próxima visita.

    `features` tiene forma `[n_casas, n_features]` y dtype `float32`.
    `disponibles` es una máscara booleana de forma `[n_casas]`; `True`
    indica que se puede visitar esa casa. El índice de cada casa empieza
    en cero y corresponde a su fila durante todo el episodio.
    `visitas_restantes` cuenta las visitas pendientes de la semana actual.
    """

    features: NDArray[np.float32]
    disponibles: NDArray[np.bool_]
    visitas_restantes: int


class Ambiente(Protocol):
    """Un episodio de inspecciones, con una visita por paso."""

    def reset(self, seed: int) -> Observacion:
        """Iniciar un episodio reproducible y devolver su observación inicial."""
        ...

    def step(self, casa: int) -> tuple[Observacion, float, float, bool, dict[str, Any]]:
        """Visitar una casa disponible y devolver `(obs, r, gamma, done, info)`.

        `obs` es la observación posterior a la visita. Las observaciones
        previas conservan sus valores al avanzar el ambiente. `r` usa la
        recompensa configurada para el episodio (simple en el pueblo v0).
        `gamma` es el descuento de este paso (1 dentro de la semana, 0,98
        al cambiar de semana en el pueblo). `done` marca el fin del episodio.
        `info` contiene datos auxiliares para diagnóstico y evaluación,
        incluida la información del simulador que requiera el oráculo.
        """
        ...


class Politica(Protocol):
    """Regla de decisión que recibe la observación del ambiente."""

    def elegir(self, obs: Observacion) -> int:
        """Devolver el índice de una casa disponible en `obs`."""
        ...


@dataclass
class Transicion:
    """Vista de una visita del dataset offline una vez cargada.

    `obs` y `siguiente_obs` corresponden al antes y después de `accion`.
    `r_simple` guarda la recompensa de detección y `r_economica`, la
    económica cuando se puede calcular. `prob_accion` es la probabilidad
    con la que el criterio de comportamiento eligió esa casa, condicionada
    a la información y las casas disponibles en ese paso. Usar `None` si
    se desconoce esa probabilidad o si falta la recompensa económica (v0).

    En el historial de #7 se guarda el estado crudo compacto por pueblo y
    semana (consumos, inspecciones, balance). Cada visita guarda su índice
    de paso, acción, recompensas, descuento, fin y propensión. Al cargar,
    se usan la semana y la posición del paso para reconstruir la máscara,
    el contexto de visitas y las features de #8 del antes y el después.
    """

    obs: Observacion
    accion: int
    r_simple: float
    r_economica: float | None
    gamma: float
    siguiente_obs: Observacion
    done: bool
    prob_accion: float | None
