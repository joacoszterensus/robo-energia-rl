"""Evalúa las referencias y las reglas de puntaje en los pueblos de validación (o de test) del historial.

Uso:
    python scripts/evaluar_reglas.py --historial data/processed/historial/e005
    python scripts/evaluar_reglas.py --historial data/processed/historial/e005 --solo-referencias

Por defecto evalúa azar, criterio, criterio_e0 (sin azar), oráculo y las reglas de puntaje, y deja la
corrida en `runs/<fecha>_reglas_<variante>/` con el resumen copiado a `outputs/results/reglas_<variante>.csv`.
Con --solo-referencias evalúa solo azar, criterio, criterio_e0 y oráculo, con todas las métricas, y deja
`runs/<fecha>_referencias_<variante>/` y `outputs/results/referencias_<variante>.csv`.
`--split` elige validación (por defecto; las copias en outputs llevan el sufijo `_validacion`) o test.
"""

import argparse
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import (  # noqa: E402
    SEMILLA_AZAR, FabricaPolitica, evaluar_politicas, fabrica_de_pueblos, referencias, resumir, sin_estimador,
)
from robo_energia.historial import (  # noqa: E402
    PERCENTIL_BALANCE, ConfigCriterio, ConfigRegla, CriterioActual, ReglaPuntaje, calcular_escala_balance,
    splits_efectivos,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_csv, guardar_metricas  # noqa: E402


def fabrica_politica(config: ConfigCriterio, semilla_politica: int) -> FabricaPolitica:
    clase = ReglaPuntaje if isinstance(config, ConfigRegla) else CriterioActual
    return lambda pueblo, semilla: clase(
        pueblo.nombres_features, config, np.random.default_rng([semilla_politica, semilla])
    )


def armar_reglas(manifiesto: dict, escala_balance: float) -> dict:
    """Las tres reglas, con los pesos fijados antes de correr.

    Parten del criterio sin exploración (ε = 0), que ya es la referencia `criterio_e0` de `referencias`
    y por eso no se devuelve acá.
    """
    criterio_e0 = replace(ConfigCriterio(**manifiesto["criterio"]), epsilon=0.0)
    reincidentes = ConfigRegla(**{**asdict(criterio_e0), "peso_antecedente": 2.0})
    factura = replace(reincidentes, peso_factura=2.0)
    balance = replace(factura, peso_balance=1.0, escala_balance_kwh=escala_balance)
    return {"regla_reincidentes": reincidentes, "regla_factura": factura, "regla_balance": balance}


def sufijo_de_split(split: str) -> str:
    """Las copias en outputs/results de validación llevan `_validacion`; las de test, el nombre histórico."""
    return "_validacion" if split == "validacion" else ""


def guardar_resumen(corrida: Path, metricas: list[dict], nombre_copia: str) -> None:
    """Guarda metricas.csv y resumen.csv en la corrida, copia el resumen a outputs/results y avisa."""
    guardar_metricas(corrida, metricas)
    resumen = resumir(metricas)
    ruta_resumen = corrida / "resumen.csv"
    guardar_csv(ruta_resumen, resumen)
    destino = RAIZ / "outputs" / "results" / f"{nombre_copia}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ruta_resumen, destino)
    print(f"Corrida: {corrida.relative_to(RAIZ)}  resumen: {destino.relative_to(RAIZ)}")


def evaluar_solo_referencias(historial: Path, ruta: Path, manifiesto: dict, split: str) -> Path:
    crear = fabrica_de_pueblos(manifiesto, split)
    semillas_pueblo = splits_efectivos(manifiesto)[split]
    politicas = sin_estimador(referencias(manifiesto))
    config = {"historial": str(ruta), "split": split, "manifiesto": manifiesto, "politicas": list(politicas)}
    corrida = crear_corrida(f"referencias_{historial.name}", config, semilla=SEMILLA_AZAR, raiz=RAIZ / "runs")

    metricas, _ = evaluar_politicas(crear, semillas_pueblo, politicas)
    guardar_resumen(corrida, metricas, f"referencias_{historial.name}{sufijo_de_split(split)}")
    return corrida


def evaluar_con_reglas(historial: Path, ruta: Path, manifiesto: dict, split: str) -> Path:
    crear = fabrica_de_pueblos(manifiesto, split)
    semillas_pueblo = splits_efectivos(manifiesto)[split]
    semilla_criterio = int(manifiesto["semilla_criterio"])
    semillas_politica = list(range(semilla_criterio, semilla_criterio + 3))

    reglas = armar_reglas(manifiesto, calcular_escala_balance(historial, manifiesto))
    refs = sin_estimador(referencias(manifiesto))
    reglas_registradas = {}
    for nombre, regla in reglas.items():
        reglas_registradas[nombre] = asdict(regla)
    config = {
        "historial": str(ruta), "split": split, "manifiesto": manifiesto,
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

    guardar_resumen(corrida, metricas, f"reglas_{historial.name}{sufijo_de_split(split)}")
    return corrida


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--historial", type=Path, required=True, help="carpeta de la variante del historial")
    parser.add_argument(
        "--split", choices=["validacion", "test"], default="validacion", help="pueblos donde se evalúa",
    )
    parser.add_argument("--solo-referencias", action="store_true", help="solo las referencias (azar, criterio, criterio_e0, oráculo)")
    args = parser.parse_args(argv)

    historial = RAIZ / args.historial
    manifiesto = cargar_config(historial / "manifiesto.yaml")
    if args.solo_referencias:
        return evaluar_solo_referencias(historial, args.historial, manifiesto, args.split)
    return evaluar_con_reglas(historial, args.historial, manifiesto, args.split)


if __name__ == "__main__":
    main()
