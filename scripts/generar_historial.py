"""Generación del historial offline con el criterio actual (#7).

Uso:
    python scripts/generar_historial.py --config configs/historial.yaml
    python scripts/generar_historial.py --config configs/historial.yaml --variantes e000 e020
    python scripts/generar_historial.py --config configs/historial.yaml --sobrescribir

Por cada variante de la config deja en `data/processed/historial/<variante>/`
un `.npz` por pueblo en `entrenamiento/` y `test/`, el `manifiesto.yaml` y una
copia de `config.yaml` con el commit de la corrida. Los aciertos por pueblo
quedan en `runs/<fecha>_historial_<variante>/metricas.csv`. `data/processed/`
no se versiona: la procedencia está en la corrida y en la copia de la config.
"""

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.historial import (  # noqa: E402
    config_criterio_de,
    crear_manifiesto,
    generar_pueblo,
    grupo_hogares_de_split,
    guardar_manifiesto,
    guardar_pueblo,
    parametros_pueblo,
    semillas_split,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402

DESTINO = RAIZ / "data" / "processed" / "historial"


def _generar(argumentos: tuple) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "historial.yaml"))
    parser.add_argument("--variantes", nargs="+", help="subconjunto de variantes (por defecto todas)")
    parser.add_argument("--sobrescribir", action="store_true", help="reemplazar variantes ya generadas")
    parser.add_argument("--procesos", type=int, default=8)
    args = parser.parse_args()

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
            tareas = []
            for nombre, semillas in split.items():
                grupo = grupo_hogares_de_split(manifiesto["grupo_hogares"], nombre)
                comun = (parametros, criterio, semilla_criterio, grupo, fuente)
                tareas.extend((comun, (variante, nombre, semilla)) for semilla in semillas)
            filas = list(pool.map(_generar, tareas, chunksize=2))
            guardar_manifiesto(carpeta, manifiesto)
            shutil.copy(corrida / "config.yaml", carpeta / "config.yaml")
            guardar_metricas(corrida, filas)
            for nombre in split:
                aciertos = [f["aciertos_pct"] for f in filas if f["split"] == nombre]
                print(
                    f"{variante:<18} {nombre:<13} {len(aciertos):3d} pueblos  "
                    f"aciertos medios {sum(aciertos) / len(aciertos):5.1f} %"
                )
            print(f"  corrida: {corrida}")


if __name__ == "__main__":
    main()
