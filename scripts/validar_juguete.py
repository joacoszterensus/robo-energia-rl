"""Validación de IQL, BC y DQN offline en el pueblo de juguete (#10, #12, #13).

Uso:
    python scripts/validar_juguete.py --config configs/juguete.yaml
    python scripts/validar_juguete.py --config configs/juguete.yaml --pasos 300   # prueba rápida

Por cada semilla genera el historial con el criterio de comportamiento, entrena
cada método y evalúa la política aprendida en episodios de test (semillas
distintas a las del historial). Agrega las referencias: azar, comportamiento,
óptima observable y oráculo.

Deja `runs/<fecha>_juguete/` con config, semilla, commit, `metricas.csv`
(evaluación final) y `entrenamiento.csv` (curvas), y copia la tabla final a
`outputs/results/juguete.csv`.
"""

import argparse
import csv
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
    PoliticaOraculoJuguete,
    PuebloJuguete,
    generar_historial,
)
from robo_energia.metodos import BC, IQL, ConfigBC, ConfigDQN, ConfigIQL, DQNOffline  # noqa: E402
from robo_energia.metodos.comun import entrenar, evaluar  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, fijar_semilla, guardar_metricas  # noqa: E402

SEMILLA_TEST = 10_000  # los episodios de test usan semillas desde acá


class _Azar:
    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def elegir(self, obs) -> int:
        return int(self._rng.choice(np.flatnonzero(obs.disponibles)))


def crear_metodo(nombre: str, params: dict, n_features: int):
    params = dict(params)
    if nombre == "bc":
        return BC(n_features, ConfigBC(**params))
    if nombre == "dqn":
        return DQNOffline(n_features, ConfigDQN(**params))
    if nombre.startswith("iql"):
        return IQL(n_features, ConfigIQL(**params))
    raise ValueError(f"Método desconocido: {nombre}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "juguete.yaml"))
    parser.add_argument("--pasos", type=int, help="pisa entrenamiento.pasos (pruebas rápidas)")
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    args = parser.parse_args()

    config = cargar_config(args.config)
    if args.pasos:
        config["entrenamiento"]["pasos"] = args.pasos
    ent, hist = config["entrenamiento"], config["historial"]
    semillas_test = range(SEMILLA_TEST, SEMILLA_TEST + config["episodios_test"])
    torch.set_num_threads(ent.get("hilos", torch.get_num_threads()))

    corrida = crear_corrida("juguete", config, semilla=config["semillas"][0])
    print(f"Corrida: {corrida}")
    filas, curvas = [], []

    def anotar(semilla, nombre, resultado):
        fila = {"semilla": semilla, "politica": nombre, **resultado}
        filas.append(fila)
        print(f"  {nombre:<16} aciertos {resultado['aciertos_pct']:5.1f} %  retorno {resultado['retorno']:6.2f}")

    referencias = {
        "azar": lambda a: _Azar(np.random.default_rng(0)),
        "comportamiento": lambda a: PoliticaComportamientoJuguete(hist["epsilon"], np.random.default_rng(0)),
        "optima_observable": lambda a: PoliticaOptimaObservable(np.random.default_rng(0)),
        "oraculo": PoliticaOraculoJuguete,
    }
    for semilla in config["semillas"]:
        print(f"Semilla {semilla}")
        for nombre, crear in referencias.items():
            anotar(semilla, nombre, evaluar(PuebloJuguete, crear, semillas_test))

        dataset = DatasetOffline(generar_historial(hist["episodios"], hist["epsilon"], semilla))
        for nombre, params in config["metodos"].items():
            fijar_semilla(semilla)
            metodo = crear_metodo(nombre, params, dataset.n_features)
            historia = entrenar(
                metodo, dataset, ent["pasos"], ent["tam_lote"],
                torch.Generator().manual_seed(semilla), cada=ent["cada"],
            )
            curvas += [{"semilla": semilla, "metodo": nombre, **fila} for fila in historia]
            anotar(semilla, nombre, evaluar(PuebloJuguete, lambda a: metodo.politica(), semillas_test))

    guardar_metricas(corrida, filas)
    with (corrida / "entrenamiento.csv").open("w", newline="", encoding="utf-8") as archivo:
        columnas = list(dict.fromkeys(k for fila in curvas for k in fila))
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(curvas)

    print("\nPromedio sobre semillas (aciertos %, retorno):")
    for nombre in dict.fromkeys(f["politica"] for f in filas):
        sel = [f for f in filas if f["politica"] == nombre]
        a = np.array([f["aciertos_pct"] for f in sel])
        r = np.array([f["retorno"] for f in sel])
        print(f"  {nombre:<18} {a.mean():5.1f} ± {a.std():4.1f}   {r.mean():6.2f} ± {r.std():4.2f}")

    if not args.sin_copia:
        destino = RAIZ / "outputs" / "results" / "juguete.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(corrida / "metricas.csv", destino)
        print(f"Tabla copiada a {destino.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
