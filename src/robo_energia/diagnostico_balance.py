"""Diagnóstico de los balances mensuales del pueblo sintético."""

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from .pueblo import Pueblo


def medir_balances(semilla: int, **parametros_pueblo: int | float | bool) -> list[dict]:
    """Devuelve una fila por mes y transformador, con índice de zona desde cero.

    El episodio avanza inspeccionando la primera casa disponible. La verdad
    del oráculo se usa para etiquetar las mediciones en la evaluación.
    """
    if not parametros_pueblo.get("usar_balance", False):
        raise ValueError("El diagnóstico requiere usar_balance=True.")

    pueblo = Pueblo(**parametros_pueblo)
    obs = pueblo.reset(semilla)
    config = pueblo.configuracion
    infractores_por_zona = pueblo.verdad_oraculo().reshape(
        config.n_transformadores, config.casas_por_transformador
    ).sum(axis=1)

    filas = []
    done = False
    while not done:
        casa = int(np.flatnonzero(obs.disponibles)[0])
        obs, _, _, done, info = pueblo.step(casa)
        for mes, balances in info["balances_cerrados_kwh"].items():
            for zona, balance in enumerate(balances):
                filas.append({
                    "semilla": semilla,
                    "mes": mes,
                    "transformador": zona,
                    "n_infractores": int(infractores_por_zona[zona]),
                    "balance_kwh": float(balance),
                })
    return filas


def graficar_balances(filas: list[dict]) -> Figure:
    """Compara distribuciones mensuales con los mismos intervalos de balance."""
    sin_infractores = [fila["balance_kwh"] for fila in filas if fila["n_infractores"] == 0]
    con_infractores = [fila["balance_kwh"] for fila in filas if fila["n_infractores"] > 0]
    if not sin_infractores or not con_infractores:
        raise ValueError("El gráfico requiere mediciones de transformadores con y sin infractores.")

    intervalos = np.histogram_bin_edges(sin_infractores + con_infractores, bins=36)
    figura, eje = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    for valores, etiqueta, color in (
        (sin_infractores, "Sin infractores", "#236b93"),
        (con_infractores, "Con infractores", "#b15119"),
    ):
        frecuencias, _ = np.histogram(valores, bins=intervalos)
        cantidad = format(len(valores), ",").replace(",", ".")
        eje.stairs(
            frecuencias / len(valores), intervalos, fill=True, linewidth=1.7,
            facecolor=to_rgba(color, 0.20), edgecolor=color,
            label=f"{etiqueta} (n = {cantidad})",
        )
    eje.axvline(0, color="#363d43", linestyle="--", linewidth=1.2, label="Balance cero")
    eje.set(
        title="Balance mensual por transformador",
        xlabel="Balance (kWh/transformador/mes)",
        ylabel="Mediciones dentro de cada grupo",
        ylim=(0, None),
    )
    eje.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    eje.set_axisbelow(True)
    eje.grid(axis="y", color="#e4e7ea")
    eje.spines[["top", "right"]].set_visible(False)
    eje.legend(frameon=False)
    return figura
