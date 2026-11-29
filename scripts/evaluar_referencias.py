"""Evalúa azar, criterio y oráculo en los pueblos de test de e005 con todas las métricas (#14).

Uso: python scripts/evaluar_referencias.py

Deja la corrida en `runs/<fecha>_referencias_e005/` y copia el resumen a
`outputs/results/referencias_e005.csv`.
"""

import csv
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import SEMILLA_AZAR, evaluar_politicas, pueblos_de_test, referencias, resumir  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402


def main() -> None:
    historial = Path("data/processed/historial/e005")
    manifiesto = cargar_config(RAIZ / historial / "manifiesto.yaml")
    crear, semillas = pueblos_de_test(manifiesto)
    politicas = {nombre: (fabrica, None) for nombre, fabrica in referencias(manifiesto).items()}
    config = {"historial": str(historial), "manifiesto": manifiesto, "politicas": list(politicas)}
    corrida = crear_corrida("referencias_e005", config, semilla=SEMILLA_AZAR, raiz=RAIZ / "runs")

    metricas, _ = evaluar_politicas(crear, semillas, politicas)
    guardar_metricas(corrida, metricas)
    resumen = resumir(metricas)
    with (corrida / "resumen.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resumen[0]))
        escritor.writeheader()
        escritor.writerows(resumen)
    destino = RAIZ / "outputs" / "results" / "referencias_e005.csv"
    shutil.copy(corrida / "resumen.csv", destino)
    print(f"Corrida: {corrida.relative_to(RAIZ)}  resumen: {destino.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
