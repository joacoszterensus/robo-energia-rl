"""Entrenamiento y evaluación de BC, DQN e IQL offline en el pueblo grande (#15).

Uso:
    python scripts/entrenar_pueblo.py --config configs/pueblo_e005.yaml
    python scripts/entrenar_pueblo.py --pasos 1000 --semillas 0 --sin-copia      # prueba corta
    python scripts/entrenar_pueblo.py --dispositivo cuda --trabajos 3 --hilos 2  # GCP, una semilla por proceso
    python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --sin-copia     # evalúa sin entrenar
    python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --sin-revisita  # suma las variantes *_sin_revisita

Por cada (método, semilla) entrena sobre el historial de entrenamiento con las features normalizadas
(estadísticas solo de ese split), guarda el checkpoint en `modelos/` y después evalúa SIEMPRE desde el
checkpoint, en vivo, en los pueblos de test del manifiesto: las referencias (azar, criterio, oráculo) y
las políticas aprendidas (greedy y muestreada de π; DQN solo greedy).

Deja `runs/<fecha>_pueblo_<variante>/` con config, normalizador.json, modelos/*.pt, entrenamiento.csv
(curvas y seg_por_paso), metricas.csv, valores.csv (E2: V y Q por paso contra el retorno real) y
resumen.csv, y copia el resumen a `outputs/results/pueblo_<variante>.csv`. La config puede indicar
un `nombre` para ambos destinos y usar `escala_recompensa: null` para calcular la escala al entrenar.
"""

import argparse
import csv
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import (  # noqa: E402
    evaluar_politicas, politicas_de_modelo, pueblos_de_test, referencias, resumir,
)
from robo_energia.historial import DatasetHistorial  # noqa: E402
from robo_energia.metodos.comun import entrenar  # noqa: E402
from robo_energia.metodos.fabrica import (  # noqa: E402
    cargar_modelo, crear_metodo, guardar_modelo, resolver_dispositivo,
)
from robo_energia.normalizacion import DatasetNormalizado, Normalizador  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, fijar_semilla, guardar_metricas  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "pueblo_e005.yaml"))
    parser.add_argument("--historial", help="carpeta del historial (pisa config.historial)")
    parser.add_argument("--pasos", type=int, help="pisa entrenamiento.pasos")
    parser.add_argument("--tam-lote", type=int, help="pisa entrenamiento.tam_lote")
    parser.add_argument("--dispositivo", choices=["auto", "cpu", "mps", "cuda"], help="pisa dispositivo")
    parser.add_argument("--hilos", type=int, help="hilos de torch por proceso")
    parser.add_argument("--trabajos", type=int, help="procesos en paralelo (método × semilla)")
    parser.add_argument("--semillas", type=int, nargs="+", help="pisa semillas")
    parser.add_argument("--metodos", nargs="+", help="nombres de la config a entrenar")
    parser.add_argument("--pueblos-test", type=int, help="solo los primeros K pueblos de test (pruebas)")
    parser.add_argument(
        "--sin-revisita", action="store_true",
        help="además evalúa cada política con la regla de no revisitar (pisa evaluacion.sin_revisita)",
    )
    parser.add_argument("--reevaluar", help="carpeta de una corrida: evalúa sus modelos/*.pt sin entrenar")
    parser.add_argument("--raiz-runs", default=str(RAIZ / "runs"))
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    return parser


def _ruta_historial(config: dict) -> Path:
    return RAIZ / config["historial"]  # una ruta absoluta se respeta tal cual


def entrenar_uno(tarea: dict) -> dict:
    """Entrena una (método, semilla) y guarda su checkpoint. Función de módulo: la usa el pool de procesos."""
    torch.set_num_threads(tarea["hilos"])
    nombre, semilla, dispositivo = tarea["nombre"], tarea["semilla"], tarea["dispositivo"]
    corrida = Path(tarea["corrida"])
    dataset = DatasetHistorial(
        tarea["historial"], "entrenamiento", tarea["recompensa"],
        escala_recompensa=tarea["escala_recompensa"],
    )
    normalizador = Normalizador.cargar(corrida / "normalizador.json")
    fijar_semilla(semilla)
    params = {k: v for k, v in tarea["params"].items() if k != "tipo"}
    metodo = crear_metodo(tarea["tipo"], params, dataset.n_features, dispositivo)
    pasos = tarea["pasos"]

    def mostrar(paso: int, fila: dict) -> None:
        detalle = "  ".join(f"{k} {v:.4g}" for k, v in fila.items() if k != "paso")
        print(f"[{nombre} s{semilla}] paso {paso}/{pasos}  {detalle}", flush=True)

    inicio = time.perf_counter()
    historia = entrenar(
        metodo, DatasetNormalizado(dataset, normalizador), pasos, tarea["tam_lote"],
        torch.Generator().manual_seed(semilla), cada=tarea["cada"], al_registrar=mostrar,
        dispositivo=dispositivo,
    )
    seg_por_paso = (time.perf_counter() - inicio) / pasos
    print(f"[{nombre} s{semilla}] listo: {seg_por_paso * 1000:.1f} ms por paso", flush=True)
    ruta = corrida / "modelos" / f"{nombre}_s{semilla}.pt"
    guardar_modelo(
        ruta, nombre=nombre, tipo=tarea["tipo"], params=params, metodo=metodo,
        normalizador=normalizador, nombres_features=dataset.nombres_features, semilla=semilla, pasos=pasos,
    )
    curvas = [{"metodo": nombre, "semilla": semilla, "seg_por_paso": seg_por_paso, **fila} for fila in historia]
    return {"curvas": curvas, "ruta": str(ruta), "seg_por_paso": seg_por_paso}


def _escribir_csv(ruta: Path, filas: list[dict]) -> None:
    columnas = list(dict.fromkeys(k for fila in filas for k in fila))
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def evaluar_corrida(
    corrida: Path, config: dict, manifiesto: dict, pueblos_test: int | None, sin_revisita: bool = False,
) -> list[dict]:
    """Evalúa las referencias (una vez) y cada `modelos/*.pt` en los pueblos de test del manifiesto."""
    crear, semillas = pueblos_de_test(manifiesto)
    pueblos_test = pueblos_test or config.get("evaluacion", {}).get("pueblos_test")
    if pueblos_test:
        semillas = semillas[:pueblos_test]
    modos = config.get("evaluacion", {}).get("modos", ["greedy", "muestreada"])
    sin_revisita = sin_revisita or config.get("evaluacion", {}).get("sin_revisita", False)

    metricas, _ = evaluar_politicas(crear, semillas, {n: (f, None) for n, f in referencias(manifiesto).items()})
    valores: list[dict] = []
    for ruta in sorted((corrida / "modelos").glob("*.pt")):
        metodo, normalizador, meta = cargar_modelo(ruta, "cpu")
        indice_memoria = None
        if sin_revisita:
            if "inspeccion_sin_hallazgo_reciente" not in meta["nombres_features"]:
                raise ValueError("El historial no tiene la memoria de inspección; --sin-revisita no aplica.")
            indice_memoria = list(meta["nombres_features"]).index("inspeccion_sin_hallazgo_reciente")
        politicas = politicas_de_modelo(
            meta["nombre"], meta["tipo"], metodo, normalizador, meta["semilla"], modos, indice_memoria
        )
        m, v = evaluar_politicas(
            crear, semillas, politicas, {"semilla_modelo": meta["semilla"], "metodo": meta["nombre"]}
        )
        metricas += m
        valores += v
        print(f"Evaluado {ruta.name}", flush=True)

    guardar_metricas(corrida, metricas)
    _escribir_csv(corrida / "valores.csv", valores)
    resumen = resumir(metricas)
    _escribir_csv(corrida / "resumen.csv", resumen)

    print(f"\nEvaluación en {len(semillas)} pueblos de test (media ± desvío entre semillas):")
    for fila in resumen:
        print(
            f"  {fila['politica']:<18} aciertos {fila['aciertos_pct_media']:5.1f} ± {fila['aciertos_pct_desvio_semillas']:4.1f} %"
            f"   retorno {fila['retorno_media']:6.2f} ± {fila['retorno_desvio_semillas']:4.2f}"
            f"   infractores {fila['infractores_distintos_media']:5.1f}"
        )
    return resumen


def main(argv: list[str] | None = None) -> Path:
    args = construir_parser().parse_args(argv)
    config = cargar_config(Path(args.reevaluar) / "config.yaml" if args.reevaluar else args.config)
    if args.historial:
        config["historial"] = args.historial
    if args.reevaluar:
        corrida = Path(args.reevaluar)
        manifiesto = yaml.safe_load((_ruta_historial(config) / "manifiesto.yaml").read_text(encoding="utf-8"))
        evaluar_corrida(corrida, config, manifiesto, args.pueblos_test, args.sin_revisita)
        return corrida

    ent = config["entrenamiento"]
    if args.pasos:
        ent["pasos"] = args.pasos
    if args.tam_lote:
        ent["tam_lote"] = args.tam_lote
    for clave in ("dispositivo", "hilos", "trabajos", "semillas"):
        if getattr(args, clave):
            config[clave] = getattr(args, clave)
    if args.metodos:
        desconocidos = set(args.metodos) - set(config["metodos"])
        if desconocidos:
            raise ValueError(f"Métodos que no están en la config: {sorted(desconocidos)}")
        config["metodos"] = {n: config["metodos"][n] for n in args.metodos}
    dispositivo = resolver_dispositivo(config.get("dispositivo", "auto"))
    historial = _ruta_historial(config)
    dataset = DatasetHistorial(
        historial, "entrenamiento", config["recompensa"],
        escala_recompensa=config.get("escala_recompensa", 1.0),
    )
    manifiesto = dataset.manifiesto
    config["escala_recompensa"] = dataset.escala_recompensa
    nombre_corrida = config.get("nombre", f"pueblo_{historial.name}")

    corrida = crear_corrida(
        nombre_corrida, {**config, "dispositivo_efectivo": dispositivo, "torch": str(torch.__version__)},
        semilla=config["semillas"][0], raiz=args.raiz_runs,
    )
    print(f"Corrida: {corrida}  dispositivo: {dispositivo}", flush=True)
    print(f"Recompensa: {config['recompensa']}  escala: {dataset.escala_recompensa:.10g}", flush=True)

    normalizador = Normalizador.ajustar(dataset.matriz_features(), dataset.nombres_features, config["normalizacion"])
    normalizador.guardar(corrida / "normalizador.json")
    del dataset

    tareas = [
        {
            "nombre": nombre, "tipo": params["tipo"], "params": params, "semilla": int(semilla),
            "historial": str(historial), "recompensa": config["recompensa"], "corrida": str(corrida),
            "escala_recompensa": config["escala_recompensa"],
            "pasos": ent["pasos"], "tam_lote": ent["tam_lote"], "cada": ent["cada"],
            "dispositivo": dispositivo, "hilos": config["hilos"],
        }
        for semilla in config["semillas"]
        for nombre, params in config["metodos"].items()
    ]
    if config.get("trabajos", 1) == 1:
        resultados = [entrenar_uno(tarea) for tarea in tareas]
    else:
        contexto = multiprocessing.get_context("spawn")  # necesario con CUDA y en macOS
        with ProcessPoolExecutor(config["trabajos"], mp_context=contexto) as pool:
            resultados = list(pool.map(entrenar_uno, tareas))
    _escribir_csv(corrida / "entrenamiento.csv", [fila for r in resultados for fila in r["curvas"]])

    evaluar_corrida(corrida, config, manifiesto, args.pueblos_test, args.sin_revisita)
    if not args.sin_copia:
        destino = RAIZ / "outputs" / "results" / f"{nombre_corrida}.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(corrida / "resumen.csv", destino)
        print(f"Resumen copiado a {destino.relative_to(RAIZ)}")
    return corrida


if __name__ == "__main__":
    main()
