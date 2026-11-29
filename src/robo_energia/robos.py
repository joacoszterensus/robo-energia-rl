"""Recetas de TDD2022 para series mensuales de consumo no negativo."""

import numpy as np
from numpy.typing import NDArray

_FACTOR = (0.1, 0.8)
_PROB_CORTE = 0.5
_DURACION_CORTE = (0.1, 0.6)
_FRECUENCIAS = np.array([51_083, 22_973, 44_349, 41_460])  # filas Theft1..Theft4 de df.csv
_PESOS = _FRECUENCIAS / _FRECUENCIAS.sum()


def h1(
    consumo: NDArray, rng: np.random.Generator, *, alfa: float | None = None,
) -> NDArray[np.float64]:
    """TDD2022 usa un único factor U(0,1; 0,8) para todo el tramo."""
    if alfa is None:
        alfa = rng.uniform(*_FACTOR)
    elif not _FACTOR[0] <= alfa <= _FACTOR[1]:
        raise ValueError("alfa debe estar entre 0,1 y 0,8.")
    return consumo * alfa


def h2(
    consumo: NDArray, rng: np.random.Generator, *,
    p_corte: float = _PROB_CORTE, duracion: tuple[float, float] = _DURACION_CORTE,
) -> NDArray[np.float64]:
    """TDD2022 usa cortes horarios; suponemos p=0,5 y d~U(0,1; 0,6) por mes.

    Suponemos que la fracción de energía omitida es la fracción de tiempo d.
    Con d=1 se omite todo el consumo del mes si hay corte.
    """
    desde, hasta = duracion
    if not 0 <= p_corte <= 1 or not 0 <= desde <= hasta <= 1:
        raise ValueError("La probabilidad y las duraciones de corte deben estar entre 0 y 1.")
    corte = rng.random(consumo.shape) < p_corte
    fraccion_omitida = rng.uniform(desde, hasta, size=consumo.shape)
    return consumo * (1 - fraccion_omitida * corte)


def h3(consumo: NDArray, rng: np.random.Generator) -> NDArray[np.float64]:
    """TDD2022 sortea U(0,1; 0,8) por hora; acá lo sorteamos por mes.

    Con sorteos horarios la suma mensual se concentraría cerca de 0,45 del total.
    """
    return consumo * rng.uniform(*_FACTOR, size=consumo.shape)


def h4(
    consumo: NDArray, consumo_tipico: float, rng: np.random.Generator,
) -> NDArray[np.float64]:
    """TDD2022 aplica U(0,1; 0,8) al promedio; acá usamos el típico de la casa.

    Sorteamos por mes y limitamos el resultado al consumo real de ese mes.
    """
    factura = consumo_tipico * rng.uniform(*_FACTOR, size=consumo.shape)
    return np.minimum(consumo, factura)


def sortear_tramo(
    consumo: NDArray, consumo_tipico: float, rng: np.random.Generator,
) -> tuple[NDArray[np.float64], float]:
    """Sortea la receta y devuelve facturas y fracción esperada en un mes típico."""
    receta = rng.choice(len(_PESOS), p=_PESOS)
    if receta == 0:
        alfa = rng.uniform(*_FACTOR)
        return h1(consumo, rng, alfa=alfa), alfa
    if receta == 1:
        fraccion_esperada = 1 - _PROB_CORTE * (sum(_DURACION_CORTE) / 2)
        return h2(consumo, rng), fraccion_esperada
    if receta == 2:
        return h3(consumo, rng), sum(_FACTOR) / 2
    # En el mes típico el tope de h4 nunca entra porque el factor es menor que 1.
    return h4(consumo, consumo_tipico, rng), sum(_FACTOR) / 2
