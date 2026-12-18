"""Piezas compartidas por los métodos offline: políticas de red, entrenamiento y evaluación."""

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..pueblo import Observacion, Politica
from ..redes import RedPolitica


def a_tensores(obs: Observacion, dispositivo: torch.device | str = "cpu") -> tuple[Tensor, Tensor, Tensor]:
    """Observación → (casas [1, N, F], visitas [1], máscara [1, N])."""
    casas = torch.from_numpy(obs.features).to(dispositivo, torch.float32).unsqueeze(0)
    visitas = torch.tensor([obs.visitas_restantes], dtype=torch.float32, device=dispositivo)
    mascara = torch.from_numpy(obs.disponibles).to(dispositivo).unsqueeze(0)
    return casas, visitas, mascara


SEMILLA_DESEMPATE = 20261126  # distinta de SEMILLA_MUESTREO (20261125)


def rng_desempate(semilla_modelo: int, semilla_pueblo: int) -> np.random.Generator:
    """Generador que sortea los empates de un modelo en un pueblo."""
    return np.random.default_rng([SEMILLA_DESEMPATE, semilla_modelo, semilla_pueblo])


def elegir_maximo(puntajes: np.ndarray, rng: np.random.Generator | None) -> int:
    """Índice del mayor puntaje; si hay empate lo sortea con `rng` (sin `rng`, gana el menor índice)."""
    mejor = int(np.argmax(puntajes))
    if rng is None:
        return mejor
    empatadas = np.flatnonzero(puntajes == puntajes[mejor])
    if empatadas.size <= 1:  # un NaN en el máximo deja `empatadas` vacío
        return mejor
    return int(rng.choice(empatadas))


class PoliticaGreedy:
    """Elige la casa disponible con mayor puntaje según `puntajes(casas, visitas)`.

    En empate sortea con `rng`; sin `rng` gana el menor índice.
    """

    def __init__(
        self, puntajes: Callable[[Tensor, Tensor], Tensor], dispositivo: torch.device | str = "cpu",
        rng: np.random.Generator | None = None,
    ) -> None:
        self._puntajes = puntajes
        self._dispositivo = dispositivo
        self._rng = rng

    @torch.no_grad()
    def elegir(self, obs: Observacion) -> int:
        casas, visitas, mascara = a_tensores(obs, self._dispositivo)
        puntajes = self._puntajes(casas, visitas)
        if puntajes.shape[-1] == mascara.shape[-1] + 1:
            # La última columna es no inspeccionar (#60): siempre se puede.
            mascara = torch.cat((mascara, torch.ones_like(mascara[:, :1])), dim=-1)
        puntajes = puntajes.masked_fill(~mascara, -torch.inf)[0].cpu().numpy()
        return elegir_maximo(puntajes, self._rng)

    @torch.no_grad()
    def puntajes_crudos(self, obs: Observacion) -> np.ndarray:
        """Puntajes antes de enmascarar, para aplicar reglas de evaluación sobre las casas."""
        casas, visitas, _ = a_tensores(obs, self._dispositivo)
        return self._puntajes(casas, visitas)[0].cpu().numpy()


class PoliticaMuestreada:
    """Sortea la casa con π(·|s) = softmax(logits / T) sobre las disponibles, con un rng propio.

    T = 1 (default) es la política que ajusta AWR y queda bit a bit igual que antes (x / 1,0 == x).
    T → 0 tiende a la greedy de π; T grande reparte más (#44). T es una perilla posterior, no el β de AWR.
    """

    def __init__(
        self, red: RedPolitica, rng: np.random.Generator, dispositivo: torch.device | str = "cpu",
        temperatura: float = 1.0,
    ) -> None:
        if not np.isfinite(temperatura) or temperatura <= 0:
            raise ValueError("La temperatura tiene que ser finita y mayor que 0.")
        self._red = red
        self._rng = rng
        self._dispositivo = dispositivo
        self._temperatura = float(temperatura)

    @torch.no_grad()
    def elegir(self, obs: Observacion) -> int:
        casas, visitas, mascara = a_tensores(obs, self._dispositivo)
        logits = self._red.logits(casas, visitas, mascara)[0].double() / self._temperatura
        probabilidades = logits.softmax(dim=-1).cpu().numpy()
        probabilidades = probabilidades / probabilidades.sum()
        return int(self._rng.choice(probabilidades.size, p=probabilidades))


class PoliticaSinRevisita:
    """Quita de las disponibles las casas inspeccionadas sin hallazgo hace poco (memoria > 0).

    Es la regla de "no volver a una casa limpia" que usaría una cooperativa, aplicable a
    cualquier política: si todas las disponibles tienen memoria, no filtra. Va por fuera de
    `PoliticaNormalizada`, así mira la feature cruda (la memoria se normaliza con identidad,
    de todos modos). Si la política interna devuelve `n_casas` (no inspeccionar, #60), lo deja pasar.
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


def evaluar(
    crear_ambiente: Callable[[], Any],
    crear_politica: Callable[[Any], Politica],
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
    metodo,
    dataset,
    pasos: int,
    tam_lote: int,
    generador: torch.Generator,
    *,
    cada: int = 0,
    al_registrar: Callable[[int, dict[str, Any]], None] | None = None,
    dispositivo: torch.device | str = "cpu",
    cada_checkpoint: int = 0,
    al_checkpoint: Callable[[int], None] | None = None,
) -> list[dict[str, Any]]:
    """Entrena `metodo` con lotes del dataset; cada `cada` pasos guarda el promedio de las métricas.

    Cada `cada_checkpoint` pasos (y al final) llama a `al_checkpoint(paso)`. El callback no toca el método
    ni el generador, así que entrenar con o sin checkpoints da el mismo modelo.
    """
    historia: list[dict[str, Any]] = []
    acumulado: dict[str, list[float]] = {}
    for paso in range(1, pasos + 1):
        metricas = metodo.actualizar(dataset.muestrear(tam_lote, generador).a(dispositivo))
        for clave, valor in metricas.items():
            acumulado.setdefault(clave, []).append(valor)
        if cada and (paso % cada == 0 or paso == pasos):
            fila = {"paso": paso}
            for clave, valores in acumulado.items():
                fila[clave] = float(np.mean(valores))
            if al_registrar is not None:
                al_registrar(paso, fila)
            historia.append(fila)
            acumulado = {}
        if cada_checkpoint and al_checkpoint is not None and (paso % cada_checkpoint == 0 or paso == pasos):
            al_checkpoint(paso)
    return historia
