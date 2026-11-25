"""Dataset offline en tensores y muestreo de lotes para los métodos."""

from collections.abc import Iterable
from dataclasses import dataclass, fields
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from .interfaces import Transicion


@dataclass
class Lote:
    """Lote de transiciones. B = tamaño del lote, N = casas, F = features."""

    casas: Tensor  # [B, N, F] float
    disponibles: Tensor  # [B, N] bool
    visitas: Tensor  # [B] float
    accion: Tensor  # [B] long
    recompensa: Tensor  # [B] float
    gamma: Tensor  # [B] float
    sig_casas: Tensor  # [B, N, F] float
    sig_disponibles: Tensor  # [B, N] bool
    sig_visitas: Tensor  # [B] float
    done: Tensor  # [B] float (1.0 en el último paso del episodio)

    def a(self, dispositivo: torch.device | str) -> "Lote":
        return Lote(**{c.name: getattr(self, c.name).to(dispositivo) for c in fields(self)})


class DatasetEntrenamiento(Protocol):
    """Lo que necesita `entrenar` de un dataset: el ancho de las features y el muestreo de lotes."""

    n_features: int

    def muestrear(self, n: int, generador: torch.Generator) -> Lote: ...


class DatasetOffline:
    """Apila transiciones con la misma cantidad de casas en tensores en memoria.

    `recompensa` elige `"simple"` o `"economica"`. Con la económica, todas las
    transiciones deben tenerla calculada.
    """

    def __init__(self, transiciones: Iterable[Transicion], recompensa: str = "simple") -> None:
        transiciones = list(transiciones)
        if not transiciones:
            raise ValueError("El dataset no tiene transiciones.")
        if recompensa not in ("simple", "economica"):
            raise ValueError("recompensa debe ser 'simple' o 'economica'.")
        if recompensa == "economica" and any(t.r_economica is None for t in transiciones):
            raise ValueError("Hay transiciones sin recompensa económica.")
        for t in transiciones:
            if not t.obs.disponibles[t.accion]:
                raise ValueError("Una acción del historial elige una casa no disponible.")

        def apilar(valores, dtype):
            return torch.from_numpy(np.stack(valores)).to(dtype)

        self.datos = Lote(
            casas=apilar([t.obs.features for t in transiciones], torch.float32),
            disponibles=apilar([t.obs.disponibles for t in transiciones], torch.bool),
            visitas=torch.tensor([t.obs.visitas_restantes for t in transiciones], dtype=torch.float32),
            accion=torch.tensor([t.accion for t in transiciones], dtype=torch.long),
            recompensa=torch.tensor(
                [t.r_simple if recompensa == "simple" else t.r_economica for t in transiciones],
                dtype=torch.float32,
            ),
            gamma=torch.tensor([t.gamma for t in transiciones], dtype=torch.float32),
            sig_casas=apilar([t.siguiente_obs.features for t in transiciones], torch.float32),
            sig_disponibles=apilar([t.siguiente_obs.disponibles for t in transiciones], torch.bool),
            sig_visitas=torch.tensor(
                [t.siguiente_obs.visitas_restantes for t in transiciones], dtype=torch.float32
            ),
            done=torch.tensor([t.done for t in transiciones], dtype=torch.float32),
        )
        self.n_features = self.datos.casas.shape[2]

    def __len__(self) -> int:
        return self.datos.accion.shape[0]

    def muestrear(self, n: int, generador: torch.Generator) -> Lote:
        """Lote de `n` transiciones con reposición."""
        indices = torch.randint(len(self), (n,), generator=generador)
        return Lote(**{c.name: getattr(self.datos, c.name)[indices] for c in fields(Lote)})
