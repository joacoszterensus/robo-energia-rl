"""DQN offline sin correcciones.

Objetivo r + γ_t (1 − done) max_{a' disponible} Q_obj(s', a'). El máximo
recorre casas que el historial casi nunca eligió, así que se espera que
sobreestime el valor: es lo que mide E2 contra IQL.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from ..datos import Lote
from ..redes import RedQ
from .comun import PoliticaGreedy, actualizar_suave


@dataclass(frozen=True)
class ConfigDQN:
    """Hiperparámetros de DQN."""

    lr: float = 3e-4
    tasa_objetivo: float = 0.005
    dim_oculta: int = 64
    doble: bool = False


class DQNOffline:
    """DQN con red objetivo; con `doble` elige la acción siguiente con la red en línea."""

    def __init__(self, n_features: int, config: ConfigDQN = ConfigDQN(), dispositivo: str = "cpu") -> None:
        self.config = config
        self.dispositivo = dispositivo
        self.q = RedQ(n_features, config.dim_oculta).to(dispositivo)
        self.q_obj = RedQ(n_features, config.dim_oculta).to(dispositivo)
        self.q_obj.load_state_dict(self.q.state_dict())
        self.q_obj.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=config.lr)

    @torch.no_grad()
    def objetivo_q(self, lote: Lote) -> Tensor:
        """r + γ (1 − done) max_{a'} Q_obj(s′, a′) sobre las casas disponibles de s′."""
        if self.config.doble:
            elegida = self.q(lote.sig_casas, lote.sig_visitas).masked_fill(
                ~lote.sig_disponibles, -torch.inf
            ).argmax(dim=-1)
            # En el paso terminal no hay disponibles y argmax da 0; el `where` de abajo lo anula.
            max_sig = self.q_obj.puntaje_de(lote.sig_casas, lote.sig_visitas, elegida)
        else:
            q_sig = self.q_obj(lote.sig_casas, lote.sig_visitas)
            max_sig = q_sig.masked_fill(~lote.sig_disponibles, -torch.inf).amax(dim=-1)
        # En el paso terminal no hay disponibles (máximo −inf); con el final truncado done = 0 y todas las casas están disponibles.
        max_sig = torch.where(lote.done.bool(), torch.zeros_like(max_sig), max_sig)
        return lote.recompensa + lote.gamma * (1 - lote.done) * max_sig

    def actualizar(self, lote: Lote) -> dict[str, float]:
        """Un paso de entrenamiento con el lote; devuelve la pérdida y el Q medio."""
        objetivo = self.objetivo_q(lote)
        q = self.q.puntaje_de(lote.casas, lote.visitas, lote.accion)
        perdida = torch.nn.functional.smooth_l1_loss(q, objetivo)
        self.opt.zero_grad()
        perdida.backward()
        self.opt.step()
        actualizar_suave(self.q_obj, self.q, self.config.tasa_objetivo)
        return {"perdida_q": perdida.item(), "q_medio": q.mean().item()}

    def politica(self, rng: np.random.Generator | None = None) -> PoliticaGreedy:
        """Política determinista: argmax de Q sobre las casas disponibles."""
        return PoliticaGreedy(self.q, self.dispositivo, rng)

    @torch.no_grad()
    def estimar_valor(self, casas: Tensor, visitas: Tensor, accion: Tensor) -> dict[str, Tensor]:
        """Q(s, a) con la red en línea."""
        return {"q": self.q.puntaje_de(casas, visitas, accion)}

    def modulos(self) -> dict[str, nn.Module]:
        """Las redes que se guardan en el checkpoint."""
        return {"q": self.q}
