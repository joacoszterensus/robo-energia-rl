"""DQN offline sin correcciones (#13).

Objetivo r + γ_t (1 − done) max_{a' disponible} Q_obj(s', a'). El máximo
recorre casas que el historial casi nunca eligió, así que se espera que
sobreestime el valor: es lo que mide E2 contra IQL.
"""

from dataclasses import asdict, dataclass

import torch

from ..datos import Lote
from ..redes import RedQ
from .comun import PoliticaGreedy, actualizar_suave, q_de_accion


@dataclass(frozen=True)
class ConfigDQN:
    lr: float = 3e-4
    tasa_objetivo: float = 0.005
    dim_oculta: int = 64
    doble: bool = False


class DQNOffline:
    def __init__(self, n_features: int, config: ConfigDQN = ConfigDQN(), dispositivo: str = "cpu") -> None:
        self.config = config
        self.dispositivo = dispositivo
        self.q = RedQ(n_features, config.dim_oculta).to(dispositivo)
        self.q_obj = RedQ(n_features, config.dim_oculta).to(dispositivo)
        self.q_obj.load_state_dict(self.q.state_dict())
        self.q_obj.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=config.lr)

    def hiperparametros(self) -> dict:
        return {"metodo": "dqn", **asdict(self.config)}

    def actualizar(self, lote: Lote) -> dict[str, float]:
        with torch.no_grad():
            q_sig = self.q_obj(lote.sig_casas, lote.sig_visitas)
            if self.config.doble:
                elegida = self.q(lote.sig_casas, lote.sig_visitas).masked_fill(
                    ~lote.sig_disponibles, -torch.inf
                ).argmax(dim=-1)
                max_sig = q_de_accion(q_sig, elegida)
            else:
                max_sig = q_sig.masked_fill(~lote.sig_disponibles, -torch.inf).amax(dim=-1)
            # Al final del episodio no hay casas disponibles: el máximo es −inf.
            max_sig = torch.where(lote.done.bool(), torch.zeros_like(max_sig), max_sig)
            objetivo = lote.recompensa + lote.gamma * (1 - lote.done) * max_sig
        q = q_de_accion(self.q(lote.casas, lote.visitas), lote.accion)
        perdida = torch.nn.functional.smooth_l1_loss(q, objetivo)
        self.opt.zero_grad()
        perdida.backward()
        self.opt.step()
        actualizar_suave(self.q_obj, self.q, self.config.tasa_objetivo)
        return {"perdida_q": perdida.item(), "q_medio": q.mean().item()}

    def politica(self) -> PoliticaGreedy:
        return PoliticaGreedy(self.q, self.dispositivo)
