"""Puntajes por casa para explicar una lista con IQL o BC."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from numpy.typing import NDArray

from .datos import Normalizador
from .metodos import cargar_modelo
from .metodos.comun import a_tensores
from .motivos import REFERENCIA, MotivoVisita, explicar_semana
from .pueblo import NOMBRE_FEATURE_MEMORIA, Observacion
from .redes import _PuntajesPorCasa

MODOS = ("greedy", "argmax_q")


class PuntuadorRed:
    """Fija el contexto de la foto real y permite puntuar filas crudas nuevas."""

    @torch.no_grad()
    def __init__(self, red: _PuntajesPorCasa, normalizador: Normalizador, obs: Observacion) -> None:
        self._red = red
        self._normalizador = normalizador
        self._dispositivo = next(red.parameters()).device
        normalizada = Observacion(normalizador.aplicar(obs.features), obs.disponibles, obs.visitas_restantes)
        casas, visitas, _ = a_tensores(normalizada, self._dispositivo)
        por_casa, self._contexto = red.resumen(casas, visitas)
        self.puntajes_reales = red._cabeza(por_casa, self._contexto)[0].cpu().numpy()

    @torch.no_grad()
    def puntajes(self, features: NDArray) -> NDArray:
        casas = torch.from_numpy(self._normalizador.aplicar(features)).to(self._dispositivo).unsqueeze(0)
        por_casa = self._red.resumen.phi(casas)
        return self._red._cabeza(por_casa, self._contexto)[0].cpu().numpy()


@dataclass(frozen=True)
class ModeloRed:
    """Red y normalizador del checkpoint, reutilizables entre semanas."""

    red: _PuntajesPorCasa
    normalizador: Normalizador
    modo: str

    @property
    def indice_memoria(self) -> int | None:
        nombres = self.normalizador.nombres
        if NOMBRE_FEATURE_MEMORIA in nombres:
            indice = nombres.index(NOMBRE_FEATURE_MEMORIA)
            if indice not in self.normalizador.indices_ocultos:
                return indice
        return None

    def puntajes_foto(self, obs: Observacion) -> NDArray:
        """Puntaje de cada casa con el pueblo entero como contexto: el mismo que usa la política."""
        return PuntuadorRed(self.red, self.normalizador, obs).puntajes_reales

    def explicar(self, obs: Observacion, *, n_referencia: int = REFERENCIA) -> list[MotivoVisita]:
        """Explica el top-k de casas, postergando las visitas recientes sin hallazgo."""
        if not obs.disponibles.any():
            return []
        puntuador = PuntuadorRed(self.red, self.normalizador, obs)
        indice = self.indice_memoria
        postergadas = None if indice is None else obs.features[:, indice] > 0
        return explicar_semana(
            puntuador, obs.features, self.normalizador.nombres, obs.disponibles, obs.visitas_restantes,
            n_referencia=n_referencia, postergadas=postergadas, puntajes_reales=puntuador.puntajes_reales,
        )


def cargar_modelo_red(ruta: Path, modo: str | None, nombres: Sequence[str]) -> ModeloRed:
    """Abre un checkpoint de IQL o BC y elige la red que puntúa las casas."""
    metodo, normalizador, meta = cargar_modelo(ruta, nombres_features=nombres)
    tipo = meta["tipo"]
    if tipo not in ("iql", "bc"):
        raise ValueError("Elegí un checkpoint de IQL o BC.")
    if modo is None:
        modo = "argmax_q" if tipo == "iql" else "greedy"
    if modo == "greedy":
        return ModeloRed(metodo.pi.red_puntajes, normalizador, modo)
    if modo == "argmax_q" and tipo == "iql":
        return ModeloRed(metodo.q1, normalizador, modo)
    raise ValueError(f"Modo {modo!r} inválido para {tipo}. Usá greedy o, para IQL, argmax_q.")
