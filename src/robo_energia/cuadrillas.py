"""Planificación semanal de visitas a partir de los puntajes de una política."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .motivos import Puntuador
from .pueblo import Observacion, no_inspeccionar

ESTRATEGIAS = ("libre", "zona", "barrido")


class PuntuadorDeFoto(Protocol):
    """Puntúa todas las casas mirando el pueblo entero (IQL y BC usan un resumen del pueblo como contexto)."""

    def puntajes_foto(self, obs: Observacion) -> NDArray: ...


@dataclass(frozen=True, kw_only=True)
class ConfigJornada:
    """SUPUESTOS de traslado y capacidad. Cada visita usa una unidad."""

    casas_por_transformador: int = 20
    transformadores_por_zona: int = 5
    presupuesto_jornada: int = 6
    costo_traslado: int = 1

    def __post_init__(self) -> None:
        for nombre in ("casas_por_transformador", "transformadores_por_zona", "presupuesto_jornada", "costo_traslado"):
            valor = getattr(self, nombre)
            minimo = 0 if nombre == "costo_traslado" else 1
            if type(valor) is not int or valor < minimo:
                raise ValueError(f"{nombre} debe ser un entero mayor o igual que {minimo}.")

    def transformador(self, casa: int) -> int:
        return casa // self.casas_por_transformador

    def zona(self, casa: int) -> int:
        return self.transformador(casa) // self.transformadores_por_zona

    def max_visitas(self, n_casas: int) -> int:
        """Concentrar las visitas en la menor cantidad posible de zonas."""
        casas_por_zona = self.casas_por_transformador * self.transformadores_por_zona
        # Cada bloque de visitas de una zona completa, salvo el último, paga un traslado.
        bloques, resto = divmod(self.presupuesto_jornada + self.costo_traslado, casas_por_zona + self.costo_traslado)
        return min(n_casas, bloques * casas_por_zona + max(0, resto - self.costo_traslado))


def cambios_de_zona(casas: Sequence[int], config: ConfigJornada) -> int:
    """Cuenta cada cambio entre visitas consecutivas, incluso si se vuelve a una zona."""
    return sum(
        config.zona(anterior) != config.zona(siguiente)
        for anterior, siguiente in zip(casas, casas[1:])
    )


def costo_plan(casas: Sequence[int], config: ConfigJornada) -> int:
    return len(casas) + config.costo_traslado * cambios_de_zona(casas, config)


@dataclass(frozen=True)
class PlanJornada:
    casas: tuple[int, ...]
    transformador_barrido: int | None = None


def _libre(
    ranking: list[int], config: ConfigJornada, presupuesto: int, lugares: int, zona_anterior: int | None,
) -> tuple[int, ...]:
    casas = []
    for casa in ranking[:lugares]:
        zona = config.zona(casa)
        costo = 1 + config.costo_traslado * (zona_anterior is not None and zona != zona_anterior)
        if costo > presupuesto:
            break
        casas.append(casa)
        presupuesto -= costo
        zona_anterior = zona
    return tuple(casas)


def _zona(
    ranking: list[int], puntajes: NDArray, config: ConfigJornada,
    presupuesto: int, lugares: int, zona_anterior: int | None,
) -> tuple[int, ...]:
    """Mochila de prefijos por zona. Cada zona elegida se visita en un solo bloque."""
    por_zona: dict[int, list[int]] = {}
    for casa in ranking:
        por_zona.setdefault(config.zona(casa), []).append(casa)

    if zona_anterior is None:
        # Se les carga un traslado a todos los bloques; se devuelve el de la primera zona.
        presupuesto += config.costo_traslado
    elif zona_anterior in por_zona:
        # Si se sigue en esta zona, el bloque tiene que salir primero.
        por_zona = {zona_anterior: por_zona.pop(zona_anterior), **por_zona}

    # (unidades usadas, cantidad de visitas) → (puntaje total, casas).
    mejores = {(0, 0): (0.0, ())}
    for zona, casas in por_zona.items():
        traslado = config.costo_traslado if zona != zona_anterior else 0
        opciones = [
            (cantidad + traslado, float(total), tuple(casas[:cantidad]))
            for cantidad, total in enumerate(np.cumsum(puntajes[casas[:lugares]], dtype=np.float64), 1)
            if cantidad + traslado <= presupuesto
        ]
        siguientes = mejores.copy()
        for (usadas, visitadas), (valor, plan) in mejores.items():
            for costo, puntaje, prefijo in opciones:
                clave = usadas + costo, visitadas + len(prefijo)
                if clave[0] <= presupuesto and clave[1] <= lugares:
                    anterior = siguientes.get(clave)
                    if anterior is None or valor + puntaje > anterior[0]:
                        siguientes[clave] = valor + puntaje, plan + prefijo
        mejores = siguientes
    return max(mejores.values(), key=lambda opcion: (opcion[0], len(opcion[1])))[1]


class PoliticaJornada:
    """Arma un plan con la foto del primer paso y emite sus acciones en orden."""

    def __init__(
        self, puntuador: Puntuador | PuntuadorDeFoto, nombres_features: Sequence[str], config: ConfigJornada,
        estrategia: str, *, umbral_barrido_kwh: float = 200, indice_memoria: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if estrategia not in ESTRATEGIAS:
            raise ValueError(f"Estrategia desconocida. Elegí entre {', '.join(ESTRATEGIAS)}.")
        if not np.isfinite(umbral_barrido_kwh) or umbral_barrido_kwh < 0:
            raise ValueError("El umbral de barrido debe ser finito y mayor o igual que cero.")
        self._puntuador = puntuador
        self._config = config
        self._estrategia = estrategia
        self._umbral = umbral_barrido_kwh
        self._indice_memoria = indice_memoria
        self._rng = rng
        self._columnas_balance = None
        if estrategia == "barrido":
            self._columnas_balance = (
                nombres_features.index("balance_transformador_kwh"),
                nombres_features.index("balance_disponible"),
            )
        self.plan = PlanJornada(())
        self._lugares = None

    def _transformador_barrido(self, obs: Observacion, candidatas: list[int]) -> int | None:
        if self._columnas_balance is None or not candidatas:
            return None
        indice_balance, indice_disponible = self._columnas_balance
        casas = np.asarray(candidatas)
        balances = obs.features[casas, indice_balance]
        califican = (obs.features[casas, indice_disponible] > 0) & (balances > self._umbral)
        if not califican.any():
            return None
        # El mayor balance disponible. Si empatan, el transformador de menor índice.
        mejor = casas[califican & (balances == balances[califican].max())].min()
        return self._config.transformador(int(mejor))

    def _armar_plan(self, obs: Observacion) -> PlanJornada:
        candidatas = np.flatnonzero(obs.disponibles)
        if not candidatas.size:
            return PlanJornada(())
        puntajes = np.empty(obs.disponibles.size)
        if hasattr(self._puntuador, "puntajes_foto"):
            puntajes[candidatas] = np.asarray(self._puntuador.puntajes_foto(obs))[candidatas]
        else:
            puntajes[candidatas] = self._puntuador.puntajes(obs.features[candidatas])
        if self._rng is not None:
            candidatas = self._rng.permutation(candidatas)
        ranking = candidatas[np.argsort(-puntajes[candidatas], kind="stable")]
        habilitadas, postergadas = ranking.tolist(), []
        if self._indice_memoria is not None:
            memoria = obs.features[ranking, self._indice_memoria] > 0
            if not memoria.all():
                habilitadas, postergadas = ranking[~memoria].tolist(), ranking[memoria].tolist()

        config = self._config
        transformador = self._transformador_barrido(obs, habilitadas)

        def elegir(casas: list[int], presupuesto: int, lugares: int, zona_anterior: int | None) -> tuple[int, ...]:
            if transformador is not None:
                casas = [casa for casa in casas if config.transformador(casa) == transformador]
            elif self._estrategia != "libre":
                return _zona(casas, puntajes, config, presupuesto, lugares, zona_anterior)
            return _libre(casas, config, presupuesto, lugares, zona_anterior)

        plan = elegir(habilitadas, config.presupuesto_jornada, obs.visitas_restantes, None)
        # Como en PoliticaSinRevisita, se permite volver a una casa con memoria
        # recién después de agotar todas las casas disponibles sin memoria.
        if postergadas and len(plan) == len(habilitadas) and len(plan) < obs.visitas_restantes:
            plan += elegir(
                postergadas, config.presupuesto_jornada - costo_plan(plan, config),
                obs.visitas_restantes - len(plan), config.zona(plan[-1]),
            )
        return PlanJornada(plan, transformador)

    def elegir(self, obs: Observacion) -> int:
        if self._lugares is None or obs.visitas_restantes >= self._lugares:
            self.plan = self._armar_plan(obs)
            self._lugares = obs.visitas_restantes
        turno = self._lugares - obs.visitas_restantes
        if turno < len(self.plan.casas):
            return self.plan.casas[turno]
        return no_inspeccionar(obs)
