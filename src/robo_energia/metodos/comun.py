"""Piezas compartidas por los métodos offline: políticas de red, evaluación y entrenamiento."""

from collections.abc import Callable, Iterable
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from ..datos import DatasetEntrenamiento, Lote
from ..interfaces import Ambiente, Observacion, Politica
from ..redes import RedPolitica


class MetodoOffline(Protocol):
    def actualizar(self, lote: Lote) -> dict[str, float]: ...

    def politica(self) -> Politica: ...


def a_tensores(obs: Observacion, dispositivo: torch.device | str = "cpu") -> tuple[Tensor, Tensor, Tensor]:
    """Observación → (casas [1, N, F], visitas [1], máscara [1, N])."""
    casas = torch.from_numpy(obs.features).to(dispositivo, torch.float32).unsqueeze(0)
    visitas = torch.tensor([obs.visitas_restantes], dtype=torch.float32, device=dispositivo)
    mascara = torch.from_numpy(obs.disponibles).to(dispositivo).unsqueeze(0)
    return casas, visitas, mascara


class PoliticaGreedy:
    """Elige la casa disponible con mayor puntaje según `puntajes(casas, visitas)`."""

    def __init__(
        self, puntajes: Callable[[Tensor, Tensor], Tensor], dispositivo: torch.device | str = "cpu"
    ) -> None:
        self._puntajes = puntajes
        self._dispositivo = dispositivo

    @torch.no_grad()
    def elegir(self, obs: Observacion) -> int:
        casas, visitas, mascara = a_tensores(obs, self._dispositivo)
        puntajes = self._puntajes(casas, visitas).masked_fill(~mascara, -torch.inf)
        return int(puntajes.argmax(dim=-1).item())


class PoliticaMuestreada:
    """Sortea la casa con π(·|s) = softmax(logits) sobre las disponibles, con un rng propio."""

    def __init__(
        self, red: RedPolitica, rng: np.random.Generator, dispositivo: torch.device | str = "cpu"
    ) -> None:
        self._red = red
        self._rng = rng
        self._dispositivo = dispositivo

    @torch.no_grad()
    def elegir(self, obs: Observacion) -> int:
        casas, visitas, mascara = a_tensores(obs, self._dispositivo)
        logits = self._red.logits(casas, visitas, mascara)[0].double()
        probabilidades = logits.softmax(dim=-1).cpu().numpy()
        probabilidades = probabilidades / probabilidades.sum()
        return int(self._rng.choice(probabilidades.size, p=probabilidades))


class PoliticaSinRevisita:
    """Quita de las disponibles las casas inspeccionadas sin hallazgo hace poco (memoria > 0).

    Es la regla de "no volver a una casa limpia" que usaría una cooperativa, aplicable a
    cualquier política: si todas las disponibles tienen memoria, no filtra. Va por fuera de
    `PoliticaNormalizada`, así mira la feature cruda (la memoria se normaliza con identidad,
    de todos modos).
    """

    def __init__(self, politica: Politica, indice_memoria: int) -> None:
        self._politica = politica
        self._indice_memoria = indice_memoria

    def elegir(self, obs: Observacion) -> int:
        disponibles = np.flatnonzero(obs.disponibles)
        if not disponibles.size:
            raise ValueError("No hay casas disponibles.")
        limpias = obs.features[disponibles, self._indice_memoria] > 0
        if limpias.all():
            return self._politica.elegir(obs)
        permitidas = np.zeros_like(obs.disponibles)
        permitidas[disponibles[~limpias]] = True
        return self._politica.elegir(Observacion(obs.features, permitidas, obs.visitas_restantes))


def actualizar_suave(objetivo: nn.Module, red: nn.Module, tasa: float) -> None:
    """objetivo ← (1 − tasa)·objetivo + tasa·red."""
    with torch.no_grad():
        for p_obj, p in zip(objetivo.parameters(), red.parameters()):
            p_obj.lerp_(p, tasa)


def q_de_accion(q: Tensor, accion: Tensor) -> Tensor:
    """q [B, N], accion [B] → Q(s, a) [B]."""
    return q.gather(1, accion.unsqueeze(1)).squeeze(1)


def evaluar(
    crear_ambiente: Callable[[], Ambiente],
    crear_politica: Callable[[Ambiente], Politica],
    semillas: Iterable[int],
) -> dict[str, float]:
    """Corre un episodio por semilla y promedia retorno descontado y aciertos."""
    retornos, aciertos, visitas = [], 0, 0
    for semilla in semillas:
        ambiente = crear_ambiente()
        obs = ambiente.reset(int(semilla))
        politica = crear_politica(ambiente)
        retorno, descuento, done = 0.0, 1.0, False
        while not done:
            obs, r, gamma, done, info = ambiente.step(politica.elegir(obs))
            retorno += descuento * r
            descuento *= gamma
            aciertos += int(info["hallazgo"])
            visitas += 1
        retornos.append(retorno)
    return {
        "retorno": float(np.mean(retornos)),
        "retorno_std": float(np.std(retornos)),
        "aciertos_pct": 100 * aciertos / visitas,
    }


def entrenar(
    metodo: MetodoOffline,
    dataset: DatasetEntrenamiento,
    pasos: int,
    tam_lote: int,
    generador: torch.Generator,
    *,
    cada: int = 0,
    al_registrar: Callable[[int, dict[str, Any]], None] | None = None,
    dispositivo: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Loop de entrenamiento genérico. Cada `cada` pasos guarda el promedio de las métricas."""
    historia: list[dict[str, Any]] = []
    acumulado: dict[str, list[float]] = {}
    for paso in range(1, pasos + 1):
        metricas = metodo.actualizar(dataset.muestrear(tam_lote, generador).a(dispositivo))
        for clave, valor in metricas.items():
            acumulado.setdefault(clave, []).append(valor)
        if cada and (paso % cada == 0 or paso == pasos):
            fila = {"paso": paso, **{k: float(np.mean(v)) for k, v in acumulado.items()}}
            if al_registrar is not None:
                al_registrar(paso, fila)
            historia.append(fila)
            acumulado = {}
    return historia
