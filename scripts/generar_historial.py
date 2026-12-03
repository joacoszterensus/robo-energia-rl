"""Genera el historial offline con el criterio actual, o calibra ese criterio con --calibrar.

Uso:
    python scripts/generar_historial.py --config configs/historial.yaml
    python scripts/generar_historial.py --config configs/historial.yaml --variantes e000 e020
    python scripts/generar_historial.py --config configs/historial.yaml --sobrescribir
    python scripts/generar_historial.py --config configs/historial.yaml --calibrar --pueblos 5

Por cada variante de la config deja en `data/processed/historial/<variante>/` un `.npz` por pueblo
en `entrenamiento/` y `test/`, el `manifiesto.yaml` y una copia de `config.yaml` con el commit de la
corrida. Los aciertos por pueblo quedan en `runs/<fecha>_historial_<variante>/metricas.csv`.
`data/processed/` no se versiona: la procedencia está en la corrida y en la copia de la config.

Con --calibrar corre la grilla de `calibracion.grilla` con epsilon = 0 sobre los pueblos de
entrenamiento, aplica la regla de selección de la config y muestra la combinación elegida. Deja
`runs/<fecha>_calibracion_criterio/` con la config, el commit, `metricas.csv` (una fila por combinación
y pueblo) y la tabla agregada, que copia a `outputs/results/calibracion_criterio.csv` (salvo --sin-copia).
"""

import argparse
import csv
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.historial import (  # noqa: E402
    calibrar,
    config_criterio_de,
    crear_manifiesto,
    elegir_combinacion,
    generar_pueblo,
    grupo_hogares_de_split,
    guardar_manifiesto,
    guardar_pueblo,
    parametros_pueblo,
    resumir_calibracion,
    semillas_split,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402

DESTINO = RAIZ / "data" / "processed" / "historial"


def generar_y_guardar(argumentos: tuple) -> dict:
    """Genera y guarda un pueblo; devuelve su fila de métricas."""
    (parametros, criterio, semilla_criterio, grupo, fuente), (variante, split, semilla) = argumentos
    arrays = generar_pueblo(parametros, criterio, semilla, semilla_criterio, grupo, fuente_consumos=fuente)
    ruta = DESTINO / variante / split / f"pueblo_{semilla}.npz"
    guardar_pueblo(ruta, arrays)
    return {
        "variante": variante,
        "split": split,
        "semilla": semilla,
        "visitas": int(arrays["hallazgo"].size),
        "aciertos_pct": 100 * float(arrays["hallazgo"].mean()),
        "prob_media": float(arrays["prob_accion"].mean()),
        "kb": round(ruta.stat().st_size / 1024, 1),
    }


def tareas_de_variante(parametros: dict, criterio, semilla_criterio: int, split: dict, manifiesto: dict, variante: str, fuente: str) -> list:
    """Una tarea por pueblo de cada split, con el grupo de hogares que le corresponde."""
    tareas = []
    for nombre, semillas in split.items():
        grupo = grupo_hogares_de_split(manifiesto["grupo_hogares"], nombre)
        comun = (parametros, criterio, semilla_criterio, grupo, fuente)
        for semilla in semillas:
            tareas.append((comun, (variante, nombre, semilla)))
    return tareas


def mostrar_aciertos(variante: str, filas: list[dict], split: dict) -> None:
    """Imprime los aciertos medios de cada split de la variante."""
    for nombre in split:
        aciertos = []
        for fila in filas:
            if fila["split"] == nombre:
                aciertos.append(fila["aciertos_pct"])
        print(
            f"{variante:<18} {nombre:<13} {len(aciertos):3d} pueblos  "
            f"aciertos medios {sum(aciertos) / len(aciertos):5.1f} %"
        )


def generar_historial(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    config = cargar_config(args.config)
    variantes = args.variantes or list(config["variantes"])
    desconocidas = set(variantes) - set(config["variantes"])
    if desconocidas:
        parser.error(f"Variantes desconocidas: {sorted(desconocidas)}")
    for variante in variantes:
        if (DESTINO / variante).exists() and not args.sobrescribir:
            parser.error(f"{DESTINO / variante} ya existe; usá --sobrescribir.")

    split = semillas_split(config)
    semilla_criterio = config["semillas"]["criterio"]
    fuente_base = config.get("fuente_consumos", "sintetica")
    with ProcessPoolExecutor(args.procesos) as pool:
        for variante in variantes:
            parametros = parametros_pueblo(config, RAIZ, variante)
            criterio = config_criterio_de(config, variante)
            fuente = config["variantes"][variante].get("fuente_consumos", fuente_base)
            manifiesto = crear_manifiesto(
                parametros, criterio, semilla_criterio, split, config.get("grupo_hogares"), fuente,
            )
            corrida = crear_corrida(
                f"historial_{variante}", {**config, "variante": variante}, semilla=semilla_criterio,
                raiz=RAIZ / "runs",
            )
            carpeta = DESTINO / variante
            if carpeta.exists():
                shutil.rmtree(carpeta)
            carpeta.mkdir(parents=True)
            tareas = tareas_de_variante(parametros, criterio, semilla_criterio, split, manifiesto, variante, fuente)
            filas = list(pool.map(generar_y_guardar, tareas, chunksize=2))
            guardar_manifiesto(carpeta, manifiesto)
            shutil.copy(corrida / "config.yaml", carpeta / "config.yaml")
            guardar_metricas(corrida, filas)
            mostrar_aciertos(variante, filas, split)
            print(f"  corrida: {corrida}")


def es_la_elegida(fila: dict, elegida: dict) -> bool:
    for clave, valor in elegida.items():
        if fila[clave] != valor:
            return False
    return True


def valores_de(fila: dict, claves: list) -> tuple:
    valores = []
    for clave in claves:
        valores.append(fila[clave])
    return tuple(valores)


def escribir_tabla(ruta: Path, resumen: list[dict]) -> None:
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resumen[0]))
        escritor.writeheader()
        escritor.writerows(resumen)


def mostrar_resumen(resumen: list[dict], grilla: dict) -> None:
    for fila in resumen:
        marca = "*" if fila["elegida"] else " "
        partes = []
        for clave in grilla:
            partes.append(f"{clave}={fila[clave]}")
        print(f"{marca} {' '.join(partes)}  media {fila['media_aciertos']:5.1f}  en rango {fila['pct_en_rango']:5.1f} %")


def calibrar_criterio(args: argparse.Namespace) -> None:
    config = cargar_config(args.config)
    calibracion = config["calibracion"]
    rango = tuple(calibracion["rango"])
    semillas = semillas_split(config)["entrenamiento"][: args.pueblos]
    criterio = replace(config_criterio_de(config), epsilon=0.0)
    semilla_criterio = config["semillas"]["criterio"]

    corrida = crear_corrida("calibracion_criterio", config, semilla=semilla_criterio, raiz=RAIZ / "runs")
    print(f"Corrida: {corrida}")
    filas = calibrar(
        parametros_pueblo(config, RAIZ), calibracion["grilla"], semillas, criterio,
        semilla_criterio=semilla_criterio, procesos=args.procesos,
    )
    guardar_metricas(corrida, filas)

    resumen = resumir_calibracion(filas, rango)
    elegida, cumple = elegir_combinacion(
        resumen, rango, calibracion["objetivo"], calibracion["minimo_pct_en_rango"]
    )
    for fila in resumen:
        fila["elegida"] = es_la_elegida(fila, elegida)
    columnas = list(resumen[0])
    claves_grilla = columnas[: len(calibracion["grilla"])]
    resumen.sort(key=lambda fila: valores_de(fila, claves_grilla))
    destino = corrida / "calibracion_criterio.csv"
    escribir_tabla(destino, resumen)

    mostrar_resumen(resumen, calibracion["grilla"])
    estado = "cumple la regla" if cumple else "NINGUNA CUMPLE: es la más cercana (provisoria)"
    print(f"\nElegida ({estado}): {elegida}")
    if not args.sin_copia:
        copia = RAIZ / "outputs" / "results" / "calibracion_criterio.csv"
        copia.parent.mkdir(parents=True, exist_ok=True)
        copia.write_bytes(destino.read_bytes())
        print(f"Tabla copiada a {copia.relative_to(RAIZ)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "historial.yaml"))
    parser.add_argument("--variantes", nargs="+", help="subconjunto de variantes (por defecto todas)")
    parser.add_argument("--sobrescribir", action="store_true", help="reemplazar variantes ya generadas")
    parser.add_argument("--procesos", type=int, default=8)
    parser.add_argument("--calibrar", action="store_true", help="calibrar el criterio en vez de generar el historial")
    parser.add_argument("--pueblos", type=int, help="con --calibrar: solo los primeros n pueblos de entrenamiento")
    parser.add_argument("--sin-copia", action="store_true", help="con --calibrar: no copiar a outputs/results")
    args = parser.parse_args(argv)

    if args.calibrar:
        calibrar_criterio(args)
    else:
        generar_historial(parser, args)


if __name__ == "__main__":
    main()
