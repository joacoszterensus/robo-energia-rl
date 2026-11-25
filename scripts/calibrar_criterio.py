"""Calibración del criterio actual y de la denuncia para el historial offline (#7).

Uso:
    python scripts/calibrar_criterio.py --config configs/historial.yaml
    python scripts/calibrar_criterio.py --config configs/historial.yaml --pueblos 5   # prueba rápida

Corre la grilla de `calibracion.grilla` con epsilon = 0 sobre los pueblos de
entrenamiento, aplica la regla de selección de la config y muestra la
combinación elegida. Deja `runs/<fecha>_calibracion_criterio/` con la config,
el commit y `metricas.csv` (una fila por combinación y pueblo), y copia la tabla
agregada a `outputs/results/calibracion_criterio.csv`.
"""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.historial import (  # noqa: E402
    calibrar,
    config_criterio_de,
    elegir_combinacion,
    parametros_pueblo,
    resumir_calibracion,
    semillas_split,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "historial.yaml"))
    parser.add_argument("--pueblos", type=int, help="usa solo los primeros n pueblos de entrenamiento")
    parser.add_argument("--procesos", type=int, default=8)
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    args = parser.parse_args()

    config = cargar_config(args.config)
    calibracion = config["calibracion"]
    rango = tuple(calibracion["rango"])
    semillas = semillas_split(config)["entrenamiento"][: args.pueblos]
    criterio = config_criterio_de(config)
    criterio = replace(criterio, epsilon=0.0)

    corrida = crear_corrida("calibracion_criterio", config, semilla=config["semillas"]["criterio"], raiz=RAIZ / "runs")
    print(f"Corrida: {corrida}")
    filas = calibrar(
        parametros_pueblo(config, RAIZ), calibracion["grilla"], semillas, criterio,
        semilla_criterio=config["semillas"]["criterio"], procesos=args.procesos,
    )
    guardar_metricas(corrida, filas)

    resumen = resumir_calibracion(filas, rango)
    elegida, cumple = elegir_combinacion(
        resumen, rango, calibracion["objetivo"], calibracion["minimo_pct_en_rango"]
    )
    for fila in resumen:
        fila["elegida"] = all(fila[k] == v for k, v in elegida.items())
    columnas = list(resumen[0])
    resumen.sort(key=lambda f: tuple(f[k] for k in columnas[: len(calibracion["grilla"])]))
    destino = corrida / "calibracion_criterio.csv"
    with destino.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(resumen)

    for fila in resumen:
        marca = "*" if fila["elegida"] else " "
        etiqueta = " ".join(f"{k}={fila[k]}" for k in list(calibracion["grilla"]))
        print(f"{marca} {etiqueta}  media {fila['media_aciertos']:5.1f}  en rango {fila['pct_en_rango']:5.1f} %")
    estado = "cumple la regla" if cumple else "NINGUNA CUMPLE: es la más cercana (provisoria)"
    print(f"\nElegida ({estado}): {elegida}")
    if not args.sin_copia:
        copia = RAIZ / "outputs" / "results" / "calibracion_criterio.csv"
        copia.parent.mkdir(parents=True, exist_ok=True)
        copia.write_bytes(destino.read_bytes())
        print(f"Tabla copiada a {copia.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
