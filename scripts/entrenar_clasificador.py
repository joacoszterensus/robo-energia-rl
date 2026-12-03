"""Entrenamiento supervisado y evaluación en vivo del clasificador con top-k.

Uso:
    python scripts/entrenar_clasificador.py --config configs/clasificador_e005.yaml
    python scripts/entrenar_clasificador.py --historial data/processed/historial/e020
    python scripts/entrenar_clasificador.py --semillas 0 --pueblos-test 1 --sin-copia

`resumen.csv` usa las mismas columnas que `entrenar_pueblo.py`. En `clasificacion.csv`,
AUC y log-loss usan las visitas del historial y la precisión top-3 sale del simulador.
"""

import argparse
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.datos import Normalizador  # noqa: E402
from robo_energia.evaluacion import evaluar_politicas, pueblos_de_test, referencias, resumir, sin_estimador  # noqa: E402
from robo_energia.metodos.clasificador import (  # noqa: E402
    PoliticaTopK, armar_dataset, entrenar_clasificador, entrenar_regresor,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_csv, guardar_metricas  # noqa: E402


def metricas_de_clasificacion(politicas, dataset, pasos, visitas_semana: int) -> dict:
    """AUC y log-loss de p(hallazgo), y aciertos por visita de las tres primeras en vivo."""
    y = dataset.hallazgo
    prob = politicas["prob"].probabilidades(dataset.features)
    aciertos = {}
    for variante in politicas:
        aciertos[variante] = []
    for paso in pasos:
        if paso["paso"] % visitas_semana < 3:
            variante = paso["politica"].split("_", 2)[-1]  # clf_<modelo>_<variante>
            aciertos[variante].append(paso["r_simple"] > 0)  # +1 con hallazgo, −0,1 sin hallazgo
    metricas = {
        "n_visitas_historial": len(y),
        "n_hallazgos_historial": int(y.sum()),
        "auc": roc_auc_score(y, prob) if y.any() and not y.all() else float("nan"),
        "log_loss": log_loss(y, prob, labels=[False, True]),
    }
    for variante in politicas:
        metricas[f"precision_top3_{variante}"] = float(np.mean(aciertos[variante]))
    return metricas


def indice_de_memoria(nombres: tuple[str, ...]) -> int:
    """Columna de la memoria de inspección sin hallazgo; la variante sin revisita la necesita."""
    if "inspeccion_sin_hallazgo_reciente" not in nombres:
        raise ValueError("El historial no tiene la memoria de inspección; la variante sin revisita no aplica.")
    return nombres.index("inspeccion_sin_hallazgo_reciente")


def fabrica_fija(politica):
    """Fábrica que devuelve siempre la misma política ya entrenada."""
    return lambda pueblo, semilla: politica


def guardar_politicas(ruta: Path, clasificador, regresor, normalizador, memoria: int) -> dict:
    """Guarda las cuatro variantes de top-k y las vuelve a cargar: se evalúa siempre desde el archivo."""
    joblib.dump({
        "prob": PoliticaTopK(clasificador, normalizador=normalizador),
        "valor": PoliticaTopK(clasificador, "valor", regresor, normalizador),
        "prob_sin_revisita": PoliticaTopK(clasificador, normalizador=normalizador, indice_memoria=memoria),
        "valor_sin_revisita": PoliticaTopK(clasificador, "valor", regresor, normalizador, memoria),
    }, ruta)
    return joblib.load(ruta)


def correr(corrida: Path, config: dict, historial: Path, manifiesto: dict) -> None:
    splits = config["splits_efectivos"]
    entrenamiento = armar_dataset(historial, "entrenamiento", splits["entrenamiento"])
    evaluacion = {
        "validacion": armar_dataset(historial, "entrenamiento", splits["validacion"]),
        "test": armar_dataset(historial, "test", splits["test"]),
    }
    normalizador = Normalizador.ajustar(
        entrenamiento.features, entrenamiento.nombres_features, config["normalizacion"],
    )
    normalizador.guardar(corrida / "normalizador.json")
    modelos = corrida / "modelos"
    modelos.mkdir()

    crear, _ = pueblos_de_test(manifiesto)
    metricas, _ = evaluar_politicas(crear, splits["test"], sin_estimador(referencias(manifiesto)))
    clasificacion = []
    for semilla in config["semillas"]:
        regresor = entrenar_regresor(entrenamiento, config["regresor"], semilla)
        for tipo, params in config["clasificadores"].items():
            clasificador = entrenar_clasificador(tipo, entrenamiento, params, semilla, normalizador)
            # Solo la logística ve las features normalizadas; el GBM recibe las crudas.
            norm = normalizador if tipo == "logistica" else None
            ruta = modelos / f"{tipo}_s{semilla}.joblib"
            memoria = indice_de_memoria(entrenamiento.nombres_features)
            politicas = guardar_politicas(ruta, clasificador, regresor, norm, memoria)
            fabricas = {}
            for variante, politica in politicas.items():
                fabricas[f"clf_{tipo}_{variante}"] = fabrica_fija(politica)
            etiqueta = {"semilla_modelo": semilla, "metodo": tipo}
            for split, dataset in evaluacion.items():
                filas, pasos = evaluar_politicas(crear, splits[split], sin_estimador(fabricas), etiqueta)
                if split == "test":
                    metricas.extend(filas)
                clasificacion.append({
                    "modelo": tipo, "semilla_modelo": semilla, "split": split, "n_pueblos": len(splits[split]),
                    **metricas_de_clasificacion(politicas, dataset, pasos, manifiesto["visitas_por_semana"]),
                })
            print(f"Evaluado {ruta.name}", flush=True)

    guardar_metricas(corrida, metricas)
    guardar_csv(corrida / "clasificacion.csv", clasificacion)
    guardar_csv(corrida / "resumen.csv", resumir(metricas))


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "clasificador_e005.yaml"))
    parser.add_argument("--historial", help="carpeta del historial (pisa config.historial)")
    parser.add_argument("--pueblos-test", type=int, help="solo los primeros K pueblos de test (pruebas)")
    parser.add_argument("--semillas", type=int, nargs="+", help="pisa semillas")
    parser.add_argument("--raiz-runs", default=str(RAIZ / "runs"))
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    args = parser.parse_args(argv)

    config = cargar_config(args.config)
    if args.historial:
        config["historial"] = args.historial
    if args.semillas:
        config["semillas"] = args.semillas
    if not config["semillas"] or len(set(config["semillas"])) != len(config["semillas"]):
        parser.error("Indicá al menos una semilla y sin repetir.")
    if args.pueblos_test is not None:
        config["evaluacion"]["pueblos_test"] = args.pueblos_test
    n_test = config["evaluacion"]["pueblos_test"]
    if n_test is not None and n_test < 1:
        parser.error("pueblos_test debe ser mayor que cero.")

    historial = RAIZ / config["historial"]
    manifiesto = cargar_config(historial / "manifiesto.yaml")
    _, test = pueblos_de_test(manifiesto)
    entrenamiento = manifiesto["splits"]["entrenamiento"]
    n_val = min(config["pueblos_validacion"], len(entrenamiento) - 1)
    if n_val < 1 or not test:
        parser.error("Hacen falta pueblos separados para entrenamiento, validación y test.")
    config["splits_efectivos"] = {
        "entrenamiento": entrenamiento[:-n_val], "validacion": entrenamiento[-n_val:], "test": test[:n_test],
    }
    corrida = crear_corrida(
        f"clasificador_{historial.name}", {**config, "scikit_learn": sklearn.__version__},
        semilla=config["semillas"][0], raiz=args.raiz_runs,
    )
    print(f"Corrida: {corrida}", flush=True)
    with threadpool_limits(limits=config["hilos"]):
        correr(corrida, config, historial, manifiesto)
    if not args.sin_copia:
        destino = RAIZ / "outputs" / "results" / f"clasificador_{historial.name}.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(corrida / "resumen.csv", destino)
        print(f"Resumen copiado a {destino.relative_to(RAIZ)}")
    return corrida


if __name__ == "__main__":
    main()
