"""Evalúa el ensamble por promedio de rangos de IQL (argmax de Q) y el GBM, sin reentrenar (#78).

Uso, en validación:
    python scripts/evaluar_ensamble.py --corrida-iql runs/<prod_e005> --corrida-gbm runs/<clasificador_prod_e005> --copia
En test, una sola vez y con la config congelada del ensamble:
    python scripts/evaluar_ensamble.py --corrida-iql ... --corrida-gbm ... --split test --config configs/<congelada>.yaml
"""

import argparse
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluar_soporte import semillas_de_validacion  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    diferencia_pareada, evaluar_politicas, fabrica_de_pueblos, politicas_de_modelo, referencias, resumir, sin_estimador,
)
from robo_energia.metodos import cargar_modelo  # noqa: E402
from robo_energia.metodos.clasificador import fabrica_topk  # noqa: E402
from robo_energia.pueblo import NOMBRE_FEATURE_MEMORIA  # noqa: E402
from robo_energia.registro import cargar_config, guardar_csv, verificar_config_congelada  # noqa: E402
from robo_energia.soporte import fabrica_ensamble  # noqa: E402

ENSAMBLE = "ensamble_rangos_sin_revisita"
IQL_SOLO = "iql_argmax_q_sin_revisita"
GBM_SOLO = "clf_gbm_prob_sin_revisita"
REFERENCIA = "criterio_e0"
METRICAS = ("aciertos_pct", "infractores_distintos", "resultado_inspecciones_ars")
COMPARACIONES = (
    (ENSAMBLE, IQL_SOLO), (ENSAMBLE, GBM_SOLO), (ENSAMBLE, REFERENCIA), (IQL_SOLO, GBM_SOLO), (GBM_SOLO, REFERENCIA),
    (IQL_SOLO, REFERENCIA),
)


def ruta_de_iql(corrida: Path, semilla: int, paso: int | None) -> Path:
    """Checkpoint final de la semilla o el del corte `paso`."""
    if paso is None:
        return corrida / "modelos" / f"iql_s{semilla}.pt"
    return corrida / "checkpoints" / f"iql_s{semilla}_p{paso:06d}.pt"


def paso_del_corte(corrida: Path) -> int | None:
    """Paso elegido en validación para `iql_argmax_q_sin_revisita` (None si la corrida no tiene corte)."""
    ruta = corrida / "corte_validacion.csv"
    if not ruta.exists():
        return None
    for fila in pd.read_csv(ruta).to_dict("records"):
        if fila["politica"] == IQL_SOLO:
            return int(fila["paso_elegido"])
    raise ValueError(f"corte_validacion.csv no tiene corte para {IQL_SOLO}.")


def semillas_de_modelo(corrida_iql: Path, corrida_gbm: Path) -> list[int]:
    """Semillas con IQL y GBM entrenados: la `s` de uno se empareja con la `s` del otro."""
    iql, gbm = set(), set()
    for ruta in (corrida_iql / "modelos").glob("iql_s*.pt"):
        iql.add(int(ruta.stem.rsplit("_s", 1)[1]))
    for ruta in (corrida_gbm / "modelos").glob("gbm_s*.joblib"):
        gbm.add(int(ruta.stem.rsplit("_s", 1)[1]))
    return sorted(iql & gbm)


def evaluar_semilla(
    semilla: int, paso: int | None, corrida_iql: Path, corrida_gbm: Path, manifiesto: dict, semillas: list[int],
    peso_iql: float, split: str, politica_gbm: str,
) -> list[dict]:
    """Ensamble, IQL solo y GBM solo de la semilla `semilla`, en los mismos pueblos."""
    nombres = manifiesto["features"]
    ruta = ruta_de_iql(corrida_iql, semilla, paso)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}.")
    metodo, normalizador, meta = cargar_modelo(ruta, "cpu", nombres_features=nombres)
    memoria = nombres.index(NOMBRE_FEATURE_MEMORIA) if NOMBRE_FEATURE_MEMORIA in nombres else None
    clasificador = joblib.load(corrida_gbm / "modelos" / f"gbm_s{semilla}.joblib")[politica_gbm]
    solas = politicas_de_modelo("iql", "iql", metodo, normalizador, semilla, ["greedy"], memoria)
    fabricas = {
        ENSAMBLE: fabrica_ensamble(metodo, normalizador, clasificador, peso_iql, memoria),
        IQL_SOLO: solas[IQL_SOLO][0],
        GBM_SOLO: fabrica_topk(clasificador, semilla),
    }
    etiqueta = {"semilla_modelo": semilla, "metodo": "ensamble", "paso": meta["pasos"], "checkpoint": str(ruta)}
    metricas, _ = evaluar_politicas(fabrica_de_pueblos(manifiesto, split), semillas, sin_estimador(fabricas), etiqueta)
    print(f"Evaluada la semilla {semilla}", flush=True)
    return metricas


def tabla_pareada(metricas: list[dict]) -> list[dict]:
    """Diferencia a − b por pueblo de cada comparación y métrica, con IC95."""
    filas = []
    for a, b in COMPARACIONES:
        for metrica in METRICAS:
            d = diferencia_pareada(metricas, a, b, metrica)
            filas.append({
                "a": a, "b": b, "metrica": metrica, "dif": d["media"], "ic95": d["ic95"], "n_pueblos": d["n_pueblos"],
            })
    return filas


def agregar_hallazgos_por_infractor(resumen: list[dict]) -> None:
    """Hallazgos medios sobre infractores distintos medios, por política."""
    for fila in resumen:
        infractores = fila["infractores_distintos_media"]
        fila["hallazgos_por_infractor"] = fila["hallazgos_media"] / infractores if infractores else np.nan


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corrida-iql", type=Path, required=True, help="corrida de entrenar_pueblo.py")
    parser.add_argument("--corrida-gbm", type=Path, required=True, help="corrida de entrenar_clasificador.py")
    parser.add_argument("--paso", type=int, help="paso del checkpoint de IQL (default: el de corte_validacion.csv)")
    parser.add_argument("--politica-gbm", default="prob_sin_revisita", help="clave dentro de gbm_s<semilla>.joblib")
    parser.add_argument("--peso-iql", type=float, default=0.5, help="peso de IQL en el promedio de rangos (fijo, 0,5)")
    parser.add_argument("--split", choices=["validacion", "test"], default="validacion")
    parser.add_argument("--config", type=Path, help="config congelada y commiteada (obligatoria con --split test)")
    parser.add_argument("--copia", action="store_true", help="copia las tablas a outputs/results")
    args = parser.parse_args(argv)

    if not 0 <= args.peso_iql <= 1:
        parser.error("--peso-iql tiene que estar entre 0 y 1.")
    config = cargar_config(args.corrida_iql / "config.yaml")
    if "splits_efectivos" not in config:
        parser.error("Corrida vieja: entrenó con los 50 pueblos, su validación no vale.")
    if args.split == "test":
        if args.config is None or config.get("congelada") is not True:
            parser.error("En test hace falta --config congelada y una corrida de IQL de config congelada (#62).")
        try:
            verificar_config_congelada(args.config, cargar_config(args.config))
        except ValueError as error:
            parser.error(str(error))
    config_gbm = cargar_config(args.corrida_gbm / "config.yaml")
    if config_gbm["historial"] != config["historial"]:
        parser.error("Las dos corridas usan historiales distintos.")
    manifiesto = cargar_config(RAIZ / config["historial"] / "manifiesto.yaml")
    try:
        paso = args.paso if args.paso is not None else paso_del_corte(args.corrida_iql)
        if args.split == "validacion":
            semillas = semillas_de_validacion(args.corrida_iql, config)
        else:
            semillas = config["splits_efectivos"]["test"]
        modelos = semillas_de_modelo(args.corrida_iql, args.corrida_gbm)
        if not modelos or not semillas:
            raise ValueError("No hay semillas de modelo en común o pueblos para evaluar.")
        metricas = []
        for semilla in modelos:
            metricas.extend(evaluar_semilla(
                semilla, paso, args.corrida_iql, args.corrida_gbm, manifiesto, semillas, args.peso_iql, args.split,
                args.politica_gbm,
            ))
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
    referencia, _ = evaluar_politicas(
        fabrica_de_pueblos(manifiesto, args.split), semillas, sin_estimador({REFERENCIA: referencias(manifiesto)[REFERENCIA]}),
    )
    metricas.extend(referencia)
    resumen = resumir(metricas)
    agregar_hallazgos_por_infractor(resumen)
    tablas = {"ensamble_metricas": metricas, "ensamble_resumen": resumen, "ensamble_pareada": tabla_pareada(metricas)}
    for nombre, filas in tablas.items():
        ruta = args.corrida_iql / f"{nombre}_{args.split}.csv"
        guardar_csv(ruta, filas)
        if args.copia:
            destino = RAIZ / "outputs" / "results"
            destino.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ruta, destino / f"{nombre}_{args.corrida_iql.name}_{args.split}.csv")
    print(f"Ensamble evaluado en {len(semillas)} pueblos de {args.split} y {len(modelos)} semillas. Tablas en {args.corrida_iql}")
    return args.corrida_iql


if __name__ == "__main__":
    main()
