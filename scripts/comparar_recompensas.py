"""Compara IQL muestreada y las referencias a partir de las corridas de E6.

Pasá las carpetas de las corridas como argumentos. Si se repite una recompensa,
se usa la última corrida indicada. Las referencias salen de una sola corrida.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.registro import cargar_config  # noqa: E402

METRICAS = {
    "aciertos_pct": "Aciertos cada 100 visitas",
    "cobro_kwh_total": "Cobro (kWh)",
    "resultado_inspecciones_ars": "Resultado de inspecciones (ARS)",
    "recompensa_economica_total": "Resultado neto (ARS)",
    "pct_tramos_encontrados": "Tramos encontrados (%)",
}
REFERENCIAS = ("azar", "criterio", "oraculo")


def comparar(corridas: list[Path]) -> list[dict]:
    """Extrae medias e IC del resumen de cada recompensa y de las referencias."""
    por_recompensa = {cargar_config(ruta / "config.yaml")["recompensa"]: ruta for ruta in corridas}
    filas = []
    for recompensa, ruta in por_recompensa.items():
        with (ruta / "resumen.csv").open(encoding="utf-8", newline="") as archivo:
            resumen = {fila["politica"]: fila for fila in csv.DictReader(archivo)}
        politicas = ("iql_muestreada",) if filas else ("iql_muestreada", *REFERENCIAS)
        for politica in politicas:
            try:
                fila = resumen[politica]
                filas.append({
                    "recompensa": recompensa if politica == "iql_muestreada" else "",
                    "politica": politica, "corrida": str(ruta),
                    "n_semillas": fila["n_semillas"], "n_pueblos": fila["n_pueblos"],
                    **{f"{m}_{s}": fila[f"{m}_{s}"] for m in METRICAS for s in ("media", "ic95")},
                })
            except KeyError as error:
                raise ValueError(f"Falta {error} en {ruta / 'resumen.csv'}.") from error
    return sorted(filas, key=lambda fila: not fila["recompensa"])


def _numero(valor: float) -> str:
    return f"{valor:,.2f}".translate(str.maketrans(",.", ".,"))


def _celda(fila: dict, metrica: str) -> str:
    media, margen = float(fila[f"{metrica}_media"]), float(fila[f"{metrica}_ic95"])
    if math.isfinite(margen):
        return f"{_numero(media)} ± {_numero(margen)}"
    return _numero(media) if math.isfinite(media) else "—"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corridas", nargs="+", type=Path, help="carpetas con config.yaml y resumen.csv")
    args = parser.parse_args()
    try:
        filas = comparar(args.corridas)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print("Medias por episodio. Donde figura ±, indica el margen del IC del 95 % entre semillas.\n")
    print("| Recompensa o referencia | " + " | ".join(METRICAS.values()) + " |")
    print("|---|" + "---:|" * len(METRICAS))
    for fila in filas:
        nombre = fila["recompensa"] or fila["politica"]
        print("| " + " | ".join([nombre, *(_celda(fila, m) for m in METRICAS)]) + " |")

    destino = RAIZ / "outputs" / "results" / "e6_recompensa.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


if __name__ == "__main__":
    main()
