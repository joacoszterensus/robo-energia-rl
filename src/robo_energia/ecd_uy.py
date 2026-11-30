"""Consumos mensuales de los hogares que dejó el preprocesamiento de ECD-UY."""

from functools import cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@cache
def cargar_consumos(carpeta: Path) -> dict[str, NDArray[np.float64]]:
    """Carga una matriz por grupo, con hogares por ID y meses en orden cronológico."""
    from pandas import read_parquet

    ruta_hogares = carpeta / "hogares.parquet"
    ruta_consumo = carpeta / "consumo_mensual.parquet"
    for ruta in (ruta_hogares, ruta_consumo):
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta el parquet procesado de ECD-UY: {ruta}")

    hogares = read_parquet(ruta_hogares, columns=["id", "grupo"]).sort_values("id")
    if not hogares["id"].is_unique:
        raise ValueError("Hay IDs de hogar repetidos en hogares.parquet de ECD-UY.")

    consumo = read_parquet(ruta_consumo, columns=["id", "mes", "kwh"])
    mensual = consumo.pivot(index="id", columns="mes", values="kwh").sort_index(axis="columns")
    matrices = {}
    for grupo, filas in hogares.groupby("grupo"):
        matriz = mensual.reindex(filas["id"]).to_numpy(dtype=np.float64)
        if not matriz.shape[1] or not np.isfinite(matriz).all():
            raise ValueError(f"Hay consumos mensuales faltantes o inválidos en el grupo '{grupo}' de ECD-UY.")
        matriz.setflags(write=False)
        matrices[grupo] = matriz
    return matrices
