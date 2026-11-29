"""Evalúa las reglas de puntaje y las referencias en los pueblos de test del historial.

Uso: python scripts/evaluar_reglas.py --historial data/processed/historial/e005

Guarda la corrida en `runs/<fecha>_reglas_<variante>/` y copia el resumen a
`outputs/results/reglas_<variante>.csv`.
"""

import argparse
import csv
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import (  # noqa: E402
    SEMILLA_AZAR, FabricaPolitica, evaluar_politicas, pueblos_de_test, referencias, resumir,
)
from robo_energia.historial import ConfigCriterio, CriterioActual  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402
from robo_energia.reglas import PERCENTIL_BALANCE, ConfigRegla, ReglaPuntaje, calcular_escala_balance  # noqa: E402


def fabrica_politica(config: ConfigCriterio, semilla_politica: int) -> FabricaPolitica:
    clase = ReglaPuntaje if isinstance(config, ConfigRegla) else CriterioActual
    return lambda pueblo, semilla: clase(
        pueblo.nombres_features, config, np.random.default_rng([semilla_politica, semilla])
    )


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--historial", type=Path, required=True, help="carpeta de la variante del historial")
    args = parser.parse_args(argv)

    historial = RAIZ / args.historial
    manifiesto = cargar_config(historial / "manifiesto.yaml")
    crear, semillas_pueblo = pueblos_de_test(manifiesto)
    semilla_criterio = int(manifiesto["semilla_criterio"])
    semillas_politica = list(range(semilla_criterio, semilla_criterio + 3))

    escala_balance = calcular_escala_balance(historial, manifiesto)
    criterio_e0 = replace(ConfigCriterio(**manifiesto["criterio"]), epsilon=0.0)
    reincidentes = ConfigRegla(**{**asdict(criterio_e0), "peso_antecedente": 2.0})
    factura = replace(reincidentes, peso_factura=2.0)
    balance = replace(factura, peso_balance=1.0, escala_balance_kwh=escala_balance)
    reglas = {
        "criterio_e0": criterio_e0, "regla_reincidentes": reincidentes,
        "regla_factura": factura, "regla_balance": balance,
    }
    refs = {nombre: (fabrica, None) for nombre, fabrica in referencias(manifiesto).items()}
    config = {
        "historial": str(args.historial), "manifiesto": manifiesto,
        "referencias": list(refs), "semilla_azar": SEMILLA_AZAR,
        "semillas_politica": semillas_politica, "percentil_balance": PERCENTIL_BALANCE,
        "reglas": {nombre: asdict(regla) for nombre, regla in reglas.items()},
    }
    corrida = crear_corrida(f"reglas_{historial.name}", config, semilla=semilla_criterio, raiz=RAIZ / "runs")

    metricas, _ = evaluar_politicas(crear, semillas_pueblo, refs)
    for semilla in semillas_politica:
        politicas = {nombre: (fabrica_politica(regla, semilla), None) for nombre, regla in reglas.items()}
        filas, _ = evaluar_politicas(crear, semillas_pueblo, politicas, {"semilla_modelo": semilla})
        metricas.extend(filas)

    guardar_metricas(corrida, metricas)
    resumen = resumir(metricas)
    ruta_resumen = corrida / "resumen.csv"
    with ruta_resumen.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resumen[0]))
        escritor.writeheader()
        escritor.writerows(resumen)
    destino = RAIZ / "outputs" / "results" / f"reglas_{historial.name}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ruta_resumen, destino)
    print(f"Corrida: {corrida.relative_to(RAIZ)}  resumen: {destino.relative_to(RAIZ)}")
    return corrida


if __name__ == "__main__":
    main()
