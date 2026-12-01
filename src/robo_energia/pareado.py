"""Diferencia pareada por pueblo entre dos políticas, con IC95 de Student.

Todas las políticas se evalúan en los mismos pueblos de test, así que la unidad
de análisis es el pueblo: se promedian las semillas de modelo dentro de cada
pueblo y se compara pueblo a pueblo. El intervalo refleja la variación entre
pueblos (n − 1 grados de libertad), que es mucho mayor que la que hay entre semillas.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t


def media_por_pueblo(metricas: pd.DataFrame | Sequence[Mapping[str, Any]], politica: str, metrica: str) -> dict[int, float]:
    """Valor de `metrica` de `politica` en cada pueblo, promediando las semillas de modelo."""
    filas = metricas.to_dict("records") if isinstance(metricas, pd.DataFrame) else metricas
    valores: dict[int, list[float]] = defaultdict(list)
    for fila in filas:
        if fila["politica"] == politica and np.isfinite(fila.get(metrica, np.nan)):
            valores[int(fila["semilla_pueblo"])].append(float(fila[metrica]))
    return {pueblo: float(np.mean(v)) for pueblo, v in valores.items()}


def diferencia_pareada(
    metricas: pd.DataFrame | Sequence[Mapping[str, Any]], politica_a: str, politica_b: str, metrica: str
) -> dict[str, float]:
    """Diferencia `a − b` de `metrica` sobre los pueblos comunes, con su IC95.

    Devuelve `media`, `ic95` (margen ±: t(0,975; n−1)·desvío/√n), `desvio` (muestral, ddof=1)
    y `n_pueblos`. Con un solo pueblo común, `desvio` e `ic95` son NaN.
    """
    a = media_por_pueblo(metricas, politica_a, metrica)
    b = media_por_pueblo(metricas, politica_b, metrica)
    comunes = sorted(set(a) & set(b))
    if not comunes:
        raise ValueError(f"No hay pueblos comunes entre '{politica_a}' y '{politica_b}' para '{metrica}'.")
    d = np.array([a[p] - b[p] for p in comunes])
    n = len(d)
    desvio = float(d.std(ddof=1)) if n > 1 else float("nan")
    ic95 = float(t.ppf(0.975, n - 1) * desvio / np.sqrt(n)) if n > 1 else float("nan")
    return {"media": float(d.mean()), "ic95": ic95, "n_pueblos": n, "desvio": desvio}
