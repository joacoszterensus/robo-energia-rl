"""Evalúa en validación BC, DQN e IQL con el soporte del criterio, sin reentrenar (#63).

Uso:
    python scripts/evaluar_soporte.py --corrida runs/<prod_e005> --corte --trabajos 3 --copia
"""

import argparse
import multiprocessing
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import resumir  # noqa: E402
from robo_energia.metodos.clasificador import SOPORTES, elegir_soporte, variantes_de_soporte  # noqa: E402
from robo_energia.pueblo import NOMBRE_FEATURE_MEMORIA  # noqa: E402
from robo_energia.registro import cargar_config, guardar_csv  # noqa: E402
from robo_energia.soporte import evaluar_checkpoint_soporte  # noqa: E402

CONFIG_GRILLA = RAIZ / "configs" / "clasificador_prod_e005.yaml"


def semillas_de_validacion(corrida: Path, config: dict) -> list[int]:
    """Respeta el límite de pueblos de la corrida, incluso si se puso por CLI."""
    semillas = config["splits_efectivos"]["validacion"]
    ruta = corrida / "metricas.csv"
    if ruta.exists():
        registradas = set(pd.read_csv(ruta, usecols=["semilla_pueblo"])["semilla_pueblo"])
        if registradas - set(semillas):
            raise ValueError("metricas.csv tiene pueblos fuera de la validación de la corrida (#62).")
        return [semilla for semilla in semillas if semilla in registradas]
    return semillas[:config.get("evaluacion", {}).get("pueblos_test")]


def tareas_del_corte(corrida: Path, finales: list[Path], con_memoria: bool) -> list[tuple[Path, tuple[str, ...]]]:
    """Checkpoint y modos a evaluar por método y semilla: cada modo en el corte de su política base.

    La base es `<m>_<modo>_sin_revisita` si la corrida tiene memoria y ese corte existe; si no, `<m>_<modo>`.
    Dos modos con el mismo corte comparten checkpoint (una sola tarea).
    """
    pasos = {fila["politica"]: int(fila["paso_elegido"]) for fila in pd.read_csv(corrida / "corte_validacion.csv").to_dict("records")}
    tareas = []
    for ruta in finales:
        metodo, semilla = ruta.stem.rsplit("_s", 1)
        por_paso: dict[int, list[str]] = {}
        for modo in ("greedy", "argmax_q"):
            base = f"{metodo}_{modo}"
            paso = pasos.get(f"{base}_sin_revisita") if con_memoria else None
            paso = pasos.get(base) if paso is None else paso
            if paso is not None:
                por_paso.setdefault(paso, []).append(modo)
        if not por_paso:
            raise ValueError(f"corte_validacion.csv no tiene corte para {metodo}.")
        for paso, modos in sorted(por_paso.items()):
            elegido = corrida / "checkpoints" / f"{metodo}_s{semilla}_p{paso:06d}.pt"
            if not elegido.exists():
                raise FileNotFoundError(f"No existe {elegido}.")
            tareas.append((elegido, tuple(modos)))
    return tareas


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corrida", type=Path, required=True, help="corrida de entrenar_pueblo.py")
    parser.add_argument(
        "--corte", action="store_true",
        help="evalúa cada modo (greedy, argmax_q) en el checkpoint del corte de su política base (corte_validacion.csv)",
    )
    parser.add_argument("--trabajos", type=int, help="procesos en paralelo (checkpoint por tarea)")
    parser.add_argument("--top-n", type=int, nargs="+", help="valores de top_n")
    parser.add_argument("--umbral", type=float, nargs="+", help="valores de umbral")
    parser.add_argument("--alfa", type=float, nargs="+", help="valores de alfa")
    parser.add_argument("--copia", action="store_true", help="copia las tablas a outputs/results")
    args = parser.parse_args(argv)

    config = cargar_config(args.corrida / "config.yaml")
    if config.get("evaluacion", {}).get("split", "validacion") != "validacion":
        parser.error("El soporte se elige solo en validación: el test no se mira para elegir (#62).")
    if "splits_efectivos" not in config:
        parser.error("Corrida vieja: entrenó con los 50 pueblos, su validación no vale.")
    trabajos = args.trabajos if args.trabajos is not None else config.get("trabajos", 1)
    if trabajos < 1:
        parser.error("--trabajos debe ser mayor que cero.")

    soporte = cargar_config(CONFIG_GRILLA)["soporte"]
    grilla = {regla: getattr(args, regla) or soporte[regla] for regla in SOPORTES}
    checkpoints = sorted((args.corrida / "modelos").glob("*.pt"))
    if not checkpoints:
        parser.error(f"No encontré checkpoints de Torch en {args.corrida / 'modelos'}.")
    manifiesto = cargar_config(RAIZ / config["historial"] / "manifiesto.yaml")
    tareas = [(ruta, None) for ruta in checkpoints]
    try:
        semillas = semillas_de_validacion(args.corrida, config)
        variantes = variantes_de_soporte(grilla)
        if len({v["nombre"] for v in variantes}) != len(variantes):
            raise ValueError("Hay parámetros de soporte repetidos o con el mismo nombre.")
        if args.corte:
            tareas = tareas_del_corte(args.corrida, checkpoints, NOMBRE_FEATURE_MEMORIA in manifiesto["features"])
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if not semillas:
        parser.error("La corrida no tiene pueblos de validación evaluados.")
    evaluar = partial(
        evaluar_checkpoint_soporte, manifiesto=manifiesto, semillas=semillas, grilla=grilla, hilos=config.get("hilos", 1),
    )
    rutas, modos = zip(*tareas)
    trabajos = min(trabajos, len(tareas))
    if trabajos == 1:
        resultados = list(map(evaluar, rutas, modos))
    else:
        with ProcessPoolExecutor(trabajos, mp_context=multiprocessing.get_context("spawn")) as pool:
            resultados = list(pool.map(evaluar, rutas, modos))

    metricas, familias = [], {}
    for filas, familias_checkpoint in resultados:
        metricas.extend(filas)
        familias.update(familias_checkpoint)
    resumen = resumir(metricas)
    tablas = {
        "soporte_metricas": metricas, "soporte_resumen": resumen,
        "soporte_validacion": elegir_soporte(resumen, familias),
    }
    for nombre, filas in tablas.items():
        ruta = args.corrida / f"{nombre}.csv"
        guardar_csv(ruta, filas)
        if args.copia:
            destino = RAIZ / "outputs" / "results"
            destino.mkdir(parents=True, exist_ok=True)
            prefijo = "soporte" if nombre == "soporte_resumen" else nombre
            shutil.copyfile(ruta, destino / f"{prefijo}_{args.corrida.name}.csv")
    print(f"Soporte evaluado en {len(semillas)} pueblos de validación. Tablas en {args.corrida}")
    return args.corrida


if __name__ == "__main__":
    main()
