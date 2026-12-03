"""Evalúa las referencias y las reglas de puntaje en los pueblos de test del historial.

Uso:
    python scripts/evaluar_reglas.py --historial data/processed/historial/e005
    python scripts/evaluar_reglas.py --historial data/processed/historial/e005 --solo-referencias

Por defecto evalúa azar, criterio, oráculo y las reglas de puntaje, y deja la corrida en
`runs/<fecha>_reglas_<variante>/` con el resumen copiado a `outputs/results/reglas_<variante>.csv`.
Con --solo-referencias evalúa solo azar, criterio y oráculo, con todas las métricas, y deja
`runs/<fecha>_referencias_<variante>/` y `outputs/results/referencias_<variante>.csv`.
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
from robo_energia.historial import (  # noqa: E402
    PERCENTIL_BALANCE, ConfigCriterio, ConfigRegla, CriterioActual, ReglaPuntaje, calcular_escala_balance,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402


def fabrica_politica(config: ConfigCriterio, semilla_politica: int) -> FabricaPolitica:
    clase = ReglaPuntaje if isinstance(config, ConfigRegla) else CriterioActual
    return lambda pueblo, semilla: clase(
        pueblo.nombres_features, config, np.random.default_rng([semilla_politica, semilla])
    )


def sin_estimador(fabricas: dict) -> dict:
    """Arma el formato que espera `evaluar_politicas`: (fábrica, estimador de valor)."""
    politicas = {}
    for nombre, fabrica in fabricas.items():
        politicas[nombre] = (fabrica, None)
    return politicas


def armar_reglas(manifiesto: dict, escala_balance: float) -> dict:
    """El criterio sin exploración y las tres reglas, con los pesos fijados antes de correr."""
    criterio_e0 = replace(ConfigCriterio(**manifiesto["criterio"]), epsilon=0.0)
    reincidentes = ConfigRegla(**{**asdict(criterio_e0), "peso_antecedente": 2.0})
    factura = replace(reincidentes, peso_factura=2.0)
    balance = replace(factura, peso_balance=1.0, escala_balance_kwh=escala_balance)
    return {
        "criterio_e0": criterio_e0, "regla_reincidentes": reincidentes,
        "regla_factura": factura, "regla_balance": balance,
    }


def guardar_resumen(corrida: Path, metricas: list[dict], nombre_copia: str) -> None:
    """Guarda metricas.csv y resumen.csv en la corrida, copia el resumen a outputs/results y avisa."""
    guardar_metricas(corrida, metricas)
    resumen = resumir(metricas)
    ruta_resumen = corrida / "resumen.csv"
    with ruta_resumen.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resumen[0]))
        escritor.writeheader()
        escritor.writerows(resumen)
    destino = RAIZ / "outputs" / "results" / f"{nombre_copia}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ruta_resumen, destino)
    print(f"Corrida: {corrida.relative_to(RAIZ)}  resumen: {destino.relative_to(RAIZ)}")


def evaluar_solo_referencias(historial: Path, ruta: Path, manifiesto: dict) -> Path:
    crear, semillas_pueblo = pueblos_de_test(manifiesto)
    politicas = sin_estimador(referencias(manifiesto))
    config = {"historial": str(ruta), "manifiesto": manifiesto, "politicas": list(politicas)}
    corrida = crear_corrida(f"referencias_{historial.name}", config, semilla=SEMILLA_AZAR, raiz=RAIZ / "runs")

    metricas, _ = evaluar_politicas(crear, semillas_pueblo, politicas)
    guardar_resumen(corrida, metricas, f"referencias_{historial.name}")
    return corrida


def evaluar_con_reglas(historial: Path, ruta: Path, manifiesto: dict) -> Path:
    crear, semillas_pueblo = pueblos_de_test(manifiesto)
    semilla_criterio = int(manifiesto["semilla_criterio"])
    semillas_politica = list(range(semilla_criterio, semilla_criterio + 3))

    reglas = armar_reglas(manifiesto, calcular_escala_balance(historial, manifiesto))
    refs = sin_estimador(referencias(manifiesto))
    reglas_registradas = {}
    for nombre, regla in reglas.items():
        reglas_registradas[nombre] = asdict(regla)
    config = {
        "historial": str(ruta), "manifiesto": manifiesto,
        "referencias": list(refs), "semilla_azar": SEMILLA_AZAR,
        "semillas_politica": semillas_politica, "percentil_balance": PERCENTIL_BALANCE,
        "reglas": reglas_registradas,
    }
    corrida = crear_corrida(f"reglas_{historial.name}", config, semilla=semilla_criterio, raiz=RAIZ / "runs")

    metricas, _ = evaluar_politicas(crear, semillas_pueblo, refs)
    for semilla in semillas_politica:
        fabricas = {}
        for nombre, regla in reglas.items():
            fabricas[nombre] = fabrica_politica(regla, semilla)
        filas, _ = evaluar_politicas(crear, semillas_pueblo, sin_estimador(fabricas), {"semilla_modelo": semilla})
        metricas.extend(filas)

    guardar_resumen(corrida, metricas, f"reglas_{historial.name}")
    return corrida


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--historial", type=Path, required=True, help="carpeta de la variante del historial")
    parser.add_argument("--solo-referencias", action="store_true", help="solo azar, criterio y oráculo")
    args = parser.parse_args(argv)

    historial = RAIZ / args.historial
    manifiesto = cargar_config(historial / "manifiesto.yaml")
    if args.solo_referencias:
        return evaluar_solo_referencias(historial, args.historial, manifiesto)
    return evaluar_con_reglas(historial, args.historial, manifiesto)


if __name__ == "__main__":
    main()
