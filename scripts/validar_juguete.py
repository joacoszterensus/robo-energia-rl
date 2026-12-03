"""Validación de IQL, BC y DQN offline en el pueblo de juguete.

Uso:
    python scripts/validar_juguete.py --config configs/juguete.yaml
    python scripts/validar_juguete.py --config configs/juguete.yaml --pasos 300   # prueba rápida

Por cada semilla genera el historial con el criterio de comportamiento, entrena cada método y
evalúa la política aprendida en episodios de test (semillas distintas a las del historial).
Agrega las referencias: azar, comportamiento, óptima observable y oráculo.

Deja `runs/<fecha>_juguete/` con config, semilla, commit, `metricas.csv` (evaluación final) y
`entrenamiento.csv` (curvas), y copia la tabla final a `outputs/results/juguete.csv`.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.datos import DatasetOffline  # noqa: E402
from robo_energia.juguete import (  # noqa: E402
    PoliticaComportamientoJuguete,
    PoliticaOptimaObservable,
    PuebloJuguete,
    generar_historial,
)
from robo_energia.metodos import crear_metodo  # noqa: E402
from robo_energia.metodos.comun import entrenar, evaluar  # noqa: E402
from robo_energia.pueblo import PoliticaAzar, PoliticaOraculo  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, fijar_semilla, guardar_csv, guardar_metricas  # noqa: E402

SEMILLA_TEST = 10_000  # los episodios de test usan semillas desde acá


def referencias_del_juguete(epsilon: float) -> dict:
    """Fábricas de las referencias: reciben el ambiente y devuelven la política."""
    return {
        "azar": lambda ambiente: PoliticaAzar(np.random.default_rng(0)),
        "comportamiento": lambda ambiente: PoliticaComportamientoJuguete(epsilon, np.random.default_rng(0)),
        "optima_observable": lambda ambiente: PoliticaOptimaObservable(np.random.default_rng(0)),
        "oraculo": lambda ambiente: PoliticaOraculo(ambiente.verdad_oraculo),
    }


def tipo_de_metodo(nombre: str) -> str:
    """Las variantes de IQL de la config (`iql_tau09`, ...) son todas del tipo iql."""
    if nombre.startswith("iql"):
        return "iql"
    return nombre


def anotar(filas: list[dict], semilla: int, nombre: str, resultado: dict) -> None:
    filas.append({"semilla": semilla, "politica": nombre, **resultado})
    print(f"  {nombre:<16} aciertos {resultado['aciertos_pct']:5.1f} %  retorno {resultado['retorno']:6.2f}")


def entrenar_y_evaluar(nombre: str, params: dict, dataset, semilla: int, ent: dict, semillas_test, curvas: list[dict]) -> dict:
    """Entrena un método, guarda su curva en `curvas` y devuelve su evaluación en test."""
    fijar_semilla(semilla)
    metodo = crear_metodo(tipo_de_metodo(nombre), params, dataset.n_features)
    historia = entrenar(
        metodo, dataset, ent["pasos"], ent["tam_lote"],
        torch.Generator().manual_seed(semilla), cada=ent["cada"],
    )
    for fila in historia:
        curvas.append({"semilla": semilla, "metodo": nombre, **fila})
    return evaluar(PuebloJuguete, lambda ambiente: metodo.politica(), semillas_test)


def mostrar_promedios(filas: list[dict]) -> None:
    print("\nPromedio sobre semillas (aciertos %, retorno):")
    nombres = []
    for fila in filas:
        if fila["politica"] not in nombres:
            nombres.append(fila["politica"])
    for nombre in nombres:
        aciertos, retornos = [], []
        for fila in filas:
            if fila["politica"] == nombre:
                aciertos.append(fila["aciertos_pct"])
                retornos.append(fila["retorno"])
        a, r = np.array(aciertos), np.array(retornos)
        print(f"  {nombre:<18} {a.mean():5.1f} ± {a.std():4.1f}   {r.mean():6.2f} ± {r.std():4.2f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "juguete.yaml"))
    parser.add_argument("--pasos", type=int, help="pisa entrenamiento.pasos (pruebas rápidas)")
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    args = parser.parse_args(argv)

    config = cargar_config(args.config)
    if args.pasos:
        config["entrenamiento"]["pasos"] = args.pasos
    ent, hist = config["entrenamiento"], config["historial"]
    semillas_test = range(SEMILLA_TEST, SEMILLA_TEST + config["episodios_test"])
    torch.set_num_threads(ent.get("hilos", torch.get_num_threads()))

    corrida = crear_corrida("juguete", config, semilla=config["semillas"][0])
    print(f"Corrida: {corrida}")
    filas, curvas = [], []
    referencias = referencias_del_juguete(hist["epsilon"])
    for semilla in config["semillas"]:
        print(f"Semilla {semilla}")
        for nombre, crear_politica in referencias.items():
            anotar(filas, semilla, nombre, evaluar(PuebloJuguete, crear_politica, semillas_test))

        dataset = DatasetOffline(generar_historial(hist["episodios"], hist["epsilon"], semilla))
        for nombre, params in config["metodos"].items():
            resultado = entrenar_y_evaluar(nombre, params, dataset, semilla, ent, semillas_test, curvas)
            anotar(filas, semilla, nombre, resultado)

    guardar_metricas(corrida, filas)
    guardar_csv(corrida / "entrenamiento.csv", curvas)
    mostrar_promedios(filas)

    if not args.sin_copia:
        destino = RAIZ / "outputs" / "results" / "juguete.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(corrida / "metricas.csv", destino)
        print(f"Tabla copiada a {destino.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
