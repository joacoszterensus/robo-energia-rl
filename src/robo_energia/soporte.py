"""Variantes de evaluación de las redes de Torch con el soporte del criterio (#63)."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from .datos import Normalizador
from .evaluacion import FabricaPolitica, evaluar_politicas, fabrica_de_pueblos, politicas_de_modelo, sin_estimador
from .historial import CriterioActual, criterio_sin_azar
from .metodos import cargar_modelo
from .metodos.clasificador import PoliticaTopK, variantes_de_soporte
from .metodos.comun import PoliticaGreedy, PoliticaSinRevisita, elegir_maximo, rng_desempate
from .pueblo import NOMBRE_FEATURE_MEMORIA, Observacion, Politica, Pueblo


@dataclass
class PoliticaConSoporte:
    greedy: PoliticaGreedy
    normalizador: Normalizador
    criterio: CriterioActual
    regla: str
    parametro: float
    rng: np.random.Generator

    def elegir(self, obs: Observacion) -> int:
        """Calcula πβ con las features crudas y puntúa con las normalizadas."""
        disponibles = np.flatnonzero(obs.disponibles)
        propension = self.criterio.probabilidades(obs)[disponibles]
        entrada = Observacion(self.normalizador.aplicar(obs.features), obs.disponibles, obs.visitas_restantes)
        puntajes = self.greedy.puntajes_crudos(entrada)
        if self.regla == "alfa":
            if self.parametro == 0:
                return int(disponibles[elegir_maximo(puntajes[disponibles], self.rng)])
            log_propension = np.log(propension, where=propension > 0, out=np.full_like(propension, -np.inf))
            ponderados = puntajes[disponibles] + self.parametro * log_propension
            return int(disponibles[elegir_maximo(ponderados, self.rng)])

        if self.regla == "top_n":
            n = min(int(self.parametro), disponibles.size)
            corte = np.partition(propension, -n)[-n]
        else:
            corte = min(self.parametro, propension.max())
        elegibles = disponibles[propension >= corte]
        if puntajes.size == obs.disponibles.size + 1:
            # Los filtros solo restringen casas. IQL con #60 también puede dejar pasar la visita.
            elegibles = np.append(elegibles, obs.disponibles.size)
        return int(elegibles[elegir_maximo(puntajes[elegibles], self.rng)])


def _fabrica_con_soporte(
    fabrica_greedy: Callable[[], PoliticaGreedy], normalizador: Normalizador, criterio: CriterioActual,
    semilla_modelo: int, regla: str, parametro: float, indice_memoria: int | None,
) -> FabricaPolitica:
    def crear(pueblo: Pueblo, semilla: int) -> Politica:
        politica = PoliticaConSoporte(
            fabrica_greedy(), normalizador, criterio, regla, parametro, rng_desempate(semilla_modelo, semilla),
        )
        if indice_memoria is not None and indice_memoria not in normalizador.indices_ocultos:
            return PoliticaSinRevisita(politica, indice_memoria)
        return politica

    return crear


def politicas_con_soporte(
    nombre: str, tipo: str, metodo, normalizador: Normalizador, semilla_modelo: int,
    criterio: CriterioActual, grilla: Mapping[str, Sequence[float]], indice_memoria: int | None = None,
    modos: Sequence[str] | None = None,
) -> tuple[dict[str, FabricaPolitica], dict[str, dict]]:
    """Greedy y argmax de Q de referencia, más sus variantes. Las Q solo llevan filtros.

    `modos` limita a `greedy` y/o `argmax_q` (IQL), para evaluar cada uno en el checkpoint de su corte.
    """
    disponibles = {"greedy": metodo.politica}
    if tipo == "iql":
        disponibles["argmax_q"] = metodo.politica_q
    modos = {modo: disponibles[modo] for modo in (modos or disponibles) if modo in disponibles}
    bases = politicas_de_modelo(nombre, tipo, metodo, normalizador, semilla_modelo, ["greedy"], indice_memoria)
    fabricas = {
        clave: fabrica for clave, (fabrica, _) in bases.items()
        if clave.removeprefix(f"{nombre}_").removesuffix("_sin_revisita") in modos
    }
    familias = {}
    variantes = variantes_de_soporte(grilla)
    for modo, fabrica_greedy in modos.items():
        for variante in variantes:
            regla, parametro = variante["soporte"], variante["parametro"]
            if regla == "alfa" and (tipo == "dqn" or modo == "argmax_q"):
                continue
            regla_y_valor = f"{regla}{parametro:g}"
            for sufijo in ("", "_sin_revisita") if indice_memoria is not None else ("",):
                clave = f"{nombre}_{modo}_{regla_y_valor}{sufijo}"
                fabricas[clave] = _fabrica_con_soporte(
                    fabrica_greedy, normalizador, criterio, semilla_modelo, regla, parametro,
                    indice_memoria if sufijo else None,
                )
                familias[clave] = {"familia": f"{nombre}_{modo}_{regla}{sufijo}", "soporte": regla, "parametro": parametro}
    return fabricas, familias


def evaluar_checkpoint_soporte(
    ruta: Path, modos: Sequence[str] | None, *, manifiesto: dict, semillas: Sequence[int],
    grilla: Mapping[str, Sequence[float]], hilos: int,
) -> tuple[list[dict], dict[str, dict]]:
    """Evalúa las variantes de un checkpoint en los mismos pueblos de validación (`modos=None`: todos)."""
    torch.set_num_threads(hilos)
    nombres = manifiesto["features"]
    metodo, normalizador, meta = cargar_modelo(ruta, "cpu", nombres_features=nombres)
    memoria = nombres.index(NOMBRE_FEATURE_MEMORIA) if NOMBRE_FEATURE_MEMORIA in nombres else None
    fabricas, familias = politicas_con_soporte(
        meta["nombre"], meta["tipo"], metodo, normalizador, meta["semilla"],
        criterio_sin_azar(manifiesto), grilla, memoria, modos,
    )
    metricas, _ = evaluar_politicas(
        fabrica_de_pueblos(manifiesto, "validacion"), semillas, sin_estimador(fabricas),
        {"semilla_modelo": meta["semilla"], "metodo": meta["nombre"], "paso": meta["pasos"], "checkpoint": str(ruta)},
    )
    print(f"Evaluado {ruta.parent.name}/{ruta.name}", flush=True)
    return metricas, familias


def rangos(puntajes: np.ndarray) -> np.ndarray:
    """Rango de cada puntaje en [0, 1]: la peor 0 y la mejor 1; los empates comparten el rango medio."""
    if puntajes.size == 1:
        return np.ones(1)
    return (rankdata(puntajes) - 1) / (puntajes.size - 1)


def promedio_de_rangos(puntajes_a: np.ndarray, puntajes_b: np.ndarray, peso_a: float) -> np.ndarray:
    """Promedio ponderado de los rangos de dos motores sobre las mismas casas (peso_a = 1 es solo el motor a)."""
    return peso_a * rangos(puntajes_a) + (1 - peso_a) * rangos(puntajes_b)


@dataclass
class PoliticaEnsamble:
    """Elige la casa de mayor promedio de rangos entre IQL (argmax de Q) y un clasificador (#78).

    Cada motor puntúa solo las casas disponibles; los empates del promedio los gana el menor índice.
    """

    iql: PoliticaGreedy
    normalizador: Normalizador
    clasificador: PoliticaTopK
    peso_iql: float = 0.5

    def elegir(self, obs: Observacion) -> int:
        disponibles = np.flatnonzero(obs.disponibles)
        if not disponibles.size:
            raise ValueError("No hay casas disponibles.")
        entrada = Observacion(self.normalizador.aplicar(obs.features), obs.disponibles, obs.visitas_restantes)
        puntajes_iql = self.iql.puntajes_crudos(entrada)[:obs.disponibles.size][disponibles]
        puntajes_clasificador = self.clasificador.puntajes(obs.features[disponibles])
        mezcla = promedio_de_rangos(puntajes_iql, puntajes_clasificador, self.peso_iql)
        return int(disponibles[elegir_maximo(mezcla, None)])


def fabrica_ensamble(
    metodo, normalizador: Normalizador, clasificador: PoliticaTopK, peso_iql: float, indice_memoria: int | None,
) -> FabricaPolitica:
    """Fábrica del ensamble con la regla sin revisita (si el checkpoint ve la memoria), como las demás."""

    def crear(pueblo: Pueblo, semilla: int) -> Politica:
        politica = PoliticaEnsamble(metodo.politica_q(), normalizador, clasificador, peso_iql)
        if indice_memoria is not None and indice_memoria not in normalizador.indices_ocultos:
            return PoliticaSinRevisita(politica, indice_memoria)
        return politica

    return crear
