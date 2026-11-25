"""Behavioral cloning: máxima verosimilitud de las acciones del historial (#13)."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from ..datos import Lote
from ..redes import RedPolitica
from .comun import PoliticaGreedy, PoliticaMuestreada


@dataclass(frozen=True)
class ConfigBC:
    lr: float = 3e-4
    dim_oculta: int = 64


class BC:
    def __init__(self, n_features: int, config: ConfigBC = ConfigBC(), dispositivo: str = "cpu") -> None:
        self.config = config
        self.dispositivo = dispositivo
        self.pi = RedPolitica(n_features, config.dim_oculta).to(dispositivo)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=config.lr)

    def hiperparametros(self) -> dict:
        return {"metodo": "bc", **asdict(self.config)}

    def actualizar(self, lote: Lote) -> dict[str, float]:
        logits = self.pi.logits(lote.casas, lote.visitas, lote.disponibles)
        perdida = torch.nn.functional.cross_entropy(logits, lote.accion)
        self.opt.zero_grad()
        perdida.backward()
        self.opt.step()
        acierto = (logits.argmax(dim=-1) == lote.accion).float().mean()
        return {"perdida_pi": perdida.item(), "acierto_accion": acierto.item()}

    def politica(self) -> PoliticaGreedy:
        return PoliticaGreedy(lambda casas, visitas: self.pi.red_puntajes(casas, visitas), self.dispositivo)

    def politica_muestreada(self, rng: np.random.Generator) -> PoliticaMuestreada:
        """Política estocástica: sortea la casa con π(·|s) y el rng dado."""
        return PoliticaMuestreada(self.pi, rng, self.dispositivo)

    def modulos(self) -> dict[str, nn.Module]:
        return {"pi": self.pi}
