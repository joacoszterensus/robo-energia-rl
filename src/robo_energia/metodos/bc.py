"""Behavioral cloning: máxima verosimilitud de las acciones del historial."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..datos import Lote
from ..redes import RedPolitica
from .comun import PoliticaGreedy, PoliticaMuestreada


@dataclass(frozen=True)
class ConfigBC:
    """Hiperparámetros de BC."""

    lr: float = 3e-4
    dim_oculta: int = 64


class BC:
    """Imita la acción del historial con una política Deep Sets."""

    def __init__(self, n_features: int, config: ConfigBC = ConfigBC(), dispositivo: str = "cpu") -> None:
        self.config = config
        self.dispositivo = dispositivo
        self.pi = RedPolitica(n_features, config.dim_oculta).to(dispositivo)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=config.lr)

    def actualizar(self, lote: Lote) -> dict[str, float]:
        """Un paso de entrenamiento con el lote; devuelve la pérdida y el acierto de la acción."""
        logits = self.pi.logits(lote.casas, lote.visitas, lote.disponibles)
        perdida = torch.nn.functional.cross_entropy(logits, lote.accion)
        self.opt.zero_grad()
        perdida.backward()
        self.opt.step()
        acierto = (logits.argmax(dim=-1) == lote.accion).float().mean()
        return {"perdida_pi": perdida.item(), "acierto_accion": acierto.item()}

    def politica(self, rng: np.random.Generator | None = None) -> PoliticaGreedy:
        """Política determinista: la casa disponible más probable según π."""
        return PoliticaGreedy(lambda casas, visitas: self.pi.red_puntajes(casas, visitas), self.dispositivo, rng)

    def politica_muestreada(self, rng: np.random.Generator, temperatura: float = 1.0) -> PoliticaMuestreada:
        """Política estocástica: sortea la casa con π(·|s) y el rng dado (`temperatura` = T de softmax(logits / T), #44)."""
        return PoliticaMuestreada(self.pi, rng, self.dispositivo, temperatura)

    def modulos(self) -> dict[str, nn.Module]:
        """Las redes que se guardan en el checkpoint."""
        return {"pi": self.pi}
