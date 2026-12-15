"""Implicit Q-Learning (Kostrikov, Nair y Levine, 2021) desde cero.

Tres piezas, ninguna evalúa Q en acciones fuera del historial:
1. V(s) por regresión expectil sobre Q_obj(s, a) de las acciones del historial.
   Con τ = 0,5 es la esperanza (≈ valor del comportamiento); con τ → 1 se
   acerca al máximo sobre las acciones con soporte en los datos.
2. Q(s, a) por TD hacia r + γ_t (1 − done) V(s'), con el γ propio de cada paso
   (con `truncar_final` el último paso trae done = 0 y bootstrapea con V de la foto final).
3. Política por regresión ponderada por la ventaja (AWR):
   peso = min(exp(β (Q_obj(s, a) − V(s))), peso_max).
Se usan dos Q y el mínimo de sus redes objetivo (clipped double Q).

Con `no_inspeccionar` (#60) hay una acción más, la N, con su cabeza en las redes. El historial no la tiene, así que
entrena con las transiciones contrafácticas (`DatasetHistorial(contrafacticas=True)`): Q(s, no) por TD con su s′
y V por expectil de max(Q_obj(s, a), Q_obj(s, no)).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from ..datos import Lote
from ..redes import RedPolitica, RedQ, RedV
from .comun import PoliticaGreedy, PoliticaMuestreada, actualizar_suave


@dataclass(frozen=True)
class ConfigIQL:
    """Hiperparámetros de IQL: `tau` del expectil, `beta` y `peso_max` del AWR."""

    tau: float = 0.7
    beta: float = 3.0
    peso_max: float = 100.0
    lr: float = 3e-4
    tasa_objetivo: float = 0.005
    dim_oculta: int = 64
    # #60: cabeza de no inspeccionar; entrena con las transiciones contrafácticas (DatasetHistorial(contrafacticas=True))
    no_inspeccionar: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.no_inspeccionar, bool):
            raise ValueError("no_inspeccionar debe ser booleano.")
        if not 0 < self.tau < 1:
            raise ValueError("tau debe estar en (0, 1).")
        if self.beta < 0 or self.peso_max <= 0:
            raise ValueError("beta debe ser ≥ 0 y peso_max > 0.")


def perdida_expectil(diferencia: Tensor, tau: float) -> Tensor:
    """Media de |τ − 1(d < 0)|·d², con d = objetivo − predicción."""
    peso = torch.where(diferencia < 0, 1 - tau, tau)
    return (peso * diferencia.square()).mean()


def pesos_awr(ventaja: Tensor, beta: float, peso_max: float) -> Tensor:
    """min(exp(β·A), peso_max), calculado sin overflow."""
    return torch.exp((beta * ventaja).clamp(max=torch.log(torch.tensor(peso_max)).item()))


class IQL:
    """IQL con dos Q (y sus redes objetivo), una V y una política AWR."""

    def __init__(
        self, n_features: int, config: ConfigIQL = ConfigIQL(), dispositivo: str = "cpu"
    ) -> None:
        self.config = config
        self.dispositivo = dispositivo
        h = config.dim_oculta
        no = config.no_inspeccionar
        self.q1, self.q2 = RedQ(n_features, h, no).to(dispositivo), RedQ(n_features, h, no).to(dispositivo)
        self.q1_obj, self.q2_obj = RedQ(n_features, h, no).to(dispositivo), RedQ(n_features, h, no).to(dispositivo)
        self.q1_obj.load_state_dict(self.q1.state_dict())
        self.q2_obj.load_state_dict(self.q2.state_dict())
        for red in (self.q1_obj, self.q2_obj):
            red.requires_grad_(False)
        self.v = RedV(n_features, h).to(dispositivo)
        self.pi = RedPolitica(n_features, h, no).to(dispositivo)
        self.opt_q = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=config.lr)
        self.opt_v = torch.optim.Adam(self.v.parameters(), lr=config.lr)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=config.lr)

    @torch.no_grad()
    def objetivo_q(self, lote: Lote) -> Tensor:
        """r + γ (1 − done) V(s′); con el final truncado (done = 0) bootstrapea con V de la foto final."""
        v_sig = self.v(lote.sig_casas, lote.sig_visitas)
        return lote.recompensa + lote.gamma * (1 - lote.done) * v_sig

    def _q_objetivo(self, lote: Lote) -> tuple[Tensor, Tensor | None]:
        """min(Q1_obj, Q2_obj) de la acción del lote y, con no_inspeccionar, el de no inspeccionar (None sin ella)."""
        if not self.config.no_inspeccionar:
            return torch.minimum(
                self.q1_obj.puntaje_de(lote.casas, lote.visitas, lote.accion),
                self.q2_obj.puntaje_de(lote.casas, lote.visitas, lote.accion),
            ), None
        if lote.sig_casas_no is None:
            raise ValueError("IQL con no_inspeccionar necesita las transiciones contrafácticas (contrafacticas=True).")
        q1, q1_no = self.q1_obj.puntaje_y_no(lote.casas, lote.visitas, lote.accion)
        q2, q2_no = self.q2_obj.puntaje_y_no(lote.casas, lote.visitas, lote.accion)
        return torch.minimum(q1, q2), torch.minimum(q1_no, q2_no)

    @torch.no_grad()
    def objetivo_q_no(self, lote: Lote) -> Tensor:
        """r_no + γ (1 − done) V(s′_no): la transición contrafáctica de no inspeccionar del mismo estado (#60)."""
        v_sig = self.v(lote.sig_casas_no, lote.sig_visitas_no)
        return lote.recompensa_no + lote.gamma * (1 - lote.done) * v_sig

    def _perdida_q(self, lote: Lote) -> Tensor:
        """TD de las dos Q; con no_inspeccionar suma el TD de Q(s, no) con su s′ contrafáctica."""
        objetivo = self.objetivo_q(lote)
        if not self.config.no_inspeccionar:
            q1 = self.q1.puntaje_de(lote.casas, lote.visitas, lote.accion)
            q2 = self.q2.puntaje_de(lote.casas, lote.visitas, lote.accion)
            return (q1 - objetivo).square().mean() + (q2 - objetivo).square().mean()
        objetivo_no = self.objetivo_q_no(lote)
        q1, q1_no = self.q1.puntaje_y_no(lote.casas, lote.visitas, lote.accion)
        q2, q2_no = self.q2.puntaje_y_no(lote.casas, lote.visitas, lote.accion)
        perdida = (q1 - objetivo).square().mean() + (q2 - objetivo).square().mean()
        return perdida + (q1_no - objetivo_no).square().mean() + (q2_no - objetivo_no).square().mean()

    def actualizar(self, lote: Lote) -> dict[str, float]:
        """Un paso de entrenamiento (V, Q y política) con el lote; devuelve las métricas."""
        c = self.config
        with torch.no_grad():
            q_obj, q_obj_no = self._q_objetivo(lote)
        objetivo_v = q_obj
        if q_obj_no is not None:
            # El salto tiene soporte en todos los estados (una transición exacta por estado): el máximo no extrapola.
            objetivo_v = torch.maximum(q_obj, q_obj_no)

        # 1. V: expectil de Q_obj(s, a) sobre las acciones del historial (y de no inspeccionar, si hay).
        v = self.v(lote.casas, lote.visitas)
        perdida_v = perdida_expectil(objetivo_v - v, c.tau)
        self.opt_v.zero_grad()
        perdida_v.backward()
        self.opt_v.step()

        # 2. Q: TD con V(s'); γ viene de cada transición.
        perdida_q = self._perdida_q(lote)
        self.opt_q.zero_grad()
        perdida_q.backward()
        self.opt_q.step()
        actualizar_suave(self.q1_obj, self.q1, c.tasa_objetivo)
        actualizar_suave(self.q2_obj, self.q2, c.tasa_objetivo)

        # 3. Política: AWR con la ventaja del paso 1.
        ventaja = q_obj - v.detach()
        pesos = pesos_awr(ventaja, c.beta, c.peso_max)
        logits = self.pi.logits(lote.casas, lote.visitas, lote.disponibles)
        log_probs = logits.log_softmax(dim=-1)
        log_prob = log_probs.gather(1, lote.accion.unsqueeze(1)).squeeze(1)
        perdida_pi = -(pesos * log_prob).mean()
        if q_obj_no is not None:
            pesos_no = pesos_awr(q_obj_no - v.detach(), c.beta, c.peso_max)
            perdida_pi = perdida_pi - (pesos_no * log_probs[:, -1]).mean()
        self.opt_pi.zero_grad()
        perdida_pi.backward()
        self.opt_pi.step()

        metricas = {
            "perdida_v": perdida_v.item(),
            "perdida_q": perdida_q.item(),
            "perdida_pi": perdida_pi.item(),
            "q_medio": q_obj.mean().item(),
            "v_medio": v.mean().item(),
            "ventaja_media": ventaja.mean().item(),
            "peso_medio": pesos.mean().item(),
            "frac_peso_recortado": (c.beta * ventaja >= torch.log(torch.tensor(c.peso_max))).float().mean().item(),
        }
        if q_obj_no is not None:
            metricas["q_no_medio"] = q_obj_no.mean().item()
            metricas["frac_no_mejor"] = (q_obj_no > q_obj).float().mean().item()
            metricas["peso_no_medio"] = pesos_no.mean().item()
        return metricas

    def politica(self, rng: np.random.Generator | None = None) -> PoliticaGreedy:
        """Política determinista: la casa disponible más probable según π."""
        return PoliticaGreedy(lambda casas, visitas: self.pi.red_puntajes(casas, visitas), self.dispositivo, rng)

    def politica_q(self, rng: np.random.Generator | None = None) -> PoliticaGreedy:
        """argmax de Q sobre las disponibles (diagnóstico; no es la política de IQL).

        Con `no_inspeccionar` también sobre no inspeccionar: devuelve `n_casas` si Q(s, no) supera a la mejor casa
        (el umbral aprendido de #60).
        """
        return PoliticaGreedy(self.q1, self.dispositivo, rng)

    def politica_muestreada(self, rng: np.random.Generator, temperatura: float = 1.0) -> PoliticaMuestreada:
        """Política estocástica: sortea la casa con π(·|s) y el rng dado (`temperatura` = T de softmax(logits / T), #44)."""
        return PoliticaMuestreada(self.pi, rng, self.dispositivo, temperatura)

    @torch.no_grad()
    def estimar_valor(self, casas: Tensor, visitas: Tensor, accion: Tensor) -> dict[str, Tensor]:
        """V(s) y min(Q1, Q2)(s, a) con las redes en línea."""
        return {
            "v": self.v(casas, visitas),
            "q": torch.minimum(
                self.q1.puntaje_de(casas, visitas, accion), self.q2.puntaje_de(casas, visitas, accion)
            ),
        }

    def modulos(self) -> dict[str, nn.Module]:
        """Las redes que se guardan en el checkpoint."""
        return {"q1": self.q1, "q2": self.q2, "v": self.v, "pi": self.pi}
