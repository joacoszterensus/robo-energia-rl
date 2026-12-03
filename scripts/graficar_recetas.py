"""Grafica un año sintético de un hogar y sus cuatro facturas alternativas."""

from pathlib import Path

import matplotlib
import numpy as np

from robo_energia.registro import crear_corrida
from robo_energia.pueblo import h1, h2, h3, h4

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def main() -> None:
    raiz = Path(__file__).resolve().parents[1]
    destino = raiz / "outputs" / "figures" / "recetas_robo.png"
    semilla, tipico, amplitud, sigma = 29, 250.0, 0.18, 0.15
    rng_base, rng_h1, rng_h2, rng_h3, rng_h4 = (
        np.random.default_rng(s) for s in np.random.SeedSequence(semilla).spawn(5)
    )
    meses = np.arange(1, 13)
    real = tipico * (1 + amplitud * np.cos(2 * np.pi * (meses - 1) / meses.size))
    real *= rng_base.lognormal(sigma=sigma, size=meses.size)

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    ax.plot(meses, real, label="Consumo real", color="#23303b", linewidth=2.8, zorder=5)
    for serie, etiqueta, color, marcador in (
        (h1(real, rng_h1), "h1 · factor fijo", "#1365a0", "o"),
        (h2(real, rng_h2), "h2 · cortes", "#a05005", "s"),
        (h3(real, rng_h3), "h3 · factor mensual", "#136b58", "^"),
        (h4(real, tipico, rng_h4), "h4 · consumo típico", "#854888", "D"),
    ):
        ax.plot(meses, serie, label=etiqueta, color=color, marker=marcador, markersize=4)
    ax.set(
        title="Recetas de robo con lectura mensual",
        xlabel="Mes del año",
        ylabel="Energía mensual (kWh)",
        xticks=meses,
        ylim=(0, None),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3, frameon=False)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=220)
    plt.close(fig)

    corrida = crear_corrida(
        "recetas_robo_figura",
        {
            "destino": str(destino.relative_to(raiz)), "meses": int(meses.size),
            "consumo_tipico_kwh": tipico, "amplitud_estacional": amplitud,
            "sigma_variacion": sigma, "recetas": ["h1", "h2", "h3", "h4"],
        },
        semilla=semilla,
        raiz=raiz / "runs",
    )
    print(destino.relative_to(raiz))
    print(f"Corrida de la figura: {corrida.relative_to(raiz)}")


if __name__ == "__main__":
    main()
