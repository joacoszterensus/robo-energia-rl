"""Compara las casas elegidas por cada política con las disponibles en cada paso.

Uso:
    python scripts/analizar_comportamiento.py --corrida runs/<corrida_torch> --clasificador runs/<corrida_clf>
    python scripts/analizar_comportamiento.py --corrida runs/<corrida_torch> --pueblos-test 2   # prueba corta

Vuelve a evaluar en vivo los checkpoints de la corrida de Torch (y, con --clasificador, el GBM y la
logística) en los mismos pueblos del split de la corrida (`evaluacion.split`; validación si no lo dice)
y con las mismas semillas, y registra las features de cada casa
elegida junto con la media de las casas disponibles en ese paso. Deja el detalle en la corrida de Torch,
una tabla y una figura con su nombre en `outputs/results/` y `outputs/figures/`, y `neto_semanal_<corrida>.csv`
con el resultado neto acumulado por semana.
"""

import argparse
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.analisis import comportamiento_a_markdown, neto_semanal, resumir_visitas  # noqa: E402
from robo_energia.datos import Normalizador  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    SEMILLA_AZAR, SEMILLA_MUESTREO, evaluar_comportamiento, fabrica_de_pueblos, politicas_de_modelo, referencias,
)
from robo_energia.historial import PUEBLOS_VALIDACION, splits_efectivos  # noqa: E402
from robo_energia.metodos import cargar_modelo  # noqa: E402
from robo_energia.metodos.clasificador import fabrica_topk  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida  # noqa: E402

VARIANTES_GBM = ("prob", "prob_sin_revisita")
# La logística por valor sin revisita es la mejor en plata en E1: entra para el neto semanal.
VARIANTES_LOGISTICA = ("valor_sin_revisita",)
NOTA = (
    "Los pares muestran la media de las visitas / la media de las casas disponibles en esos pasos. "
    "El balance usa los pasos con medición disponible. Casas distintas y hallazgos son medias por episodio.\n"
)


def graficar(resumen: pd.DataFrame, ruta: Path) -> None:
    """Dibuja barras agrupadas con tramas distinguibles en blanco y negro."""
    candidatas = [
        ("denuncia_pct", "Denuncia", "//"),
        ("antecedente_pct", "Antecedente", "\\\\"),
        ("memoria_sin_antecedente_pct", "Memoria sin antecedente", "xx"),
        ("revisitas_pct", "Revisitas", ".."),
        ("aciertos_pct", "Aciertos", ""),
    ]
    metricas = []
    for columna, etiqueta, trama in candidatas:
        if resumen[columna].notna().any():
            metricas.append((columna, etiqueta, trama))
    figura = Figure(figsize=(10, 2.4 + 0.64 * len(resumen)), layout="constrained")
    FigureCanvasAgg(figura)
    eje = figura.subplots()
    alto = 0.78 / len(metricas)
    posiciones = pd.RangeIndex(len(resumen)).to_numpy()
    for i, (columna, etiqueta, trama) in enumerate(metricas):
        eje.barh(
            posiciones + (i - (len(metricas) - 1) / 2) * alto,
            resumen[columna].astype(float), height=alto, label=etiqueta, hatch=trama,
            color="white" if trama else "0.25", edgecolor="black", linewidth=0.7,
        )
    eje.set_yticks(posiciones, resumen["politica"])
    eje.invert_yaxis()
    eje.set_xlim(0, 100)
    eje.xaxis.set_major_formatter(PercentFormatter(100))
    eje.set_xlabel("Visitas (%)")
    eje.set_axisbelow(True)
    eje.grid(axis="x", color="0.85")
    figura.legend(loc="outside lower center", ncols=3, frameon=False)
    figura.savefig(ruta, dpi=160)


def publicar(origen: Path, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(origen, destino)


def semilla_del_checkpoint(ruta: Path) -> int:
    """La semilla está al final del nombre: `gbm_s2.joblib` → 2."""
    return int(ruta.stem.rsplit("_s", 1)[1])


def evaluar_torch(crear, semillas, checkpoints, nombres, modos) -> list[dict]:
    visitas = []
    for ruta in checkpoints:
        metodo, normalizador, meta = cargar_modelo(ruta)
        if tuple(meta["nombres_features"]) != nombres or normalizador.nombres != nombres:
            raise ValueError(f"Las features de {ruta} no coinciden con las del pueblo.")
        politicas = politicas_de_modelo(meta["nombre"], meta["tipo"], metodo, normalizador, meta["semilla"], modos)
        fabricas = {}
        for nombre, (fabrica, _) in politicas.items():
            fabricas[nombre] = fabrica
        visitas.extend(evaluar_comportamiento(crear, semillas, fabricas, meta["semilla"]))
        print(f"Evaluado {ruta.name}", flush=True)
    return visitas


def evaluar_clasificador(crear, semillas, ruta: Path, variantes) -> list[dict]:
    politicas = joblib.load(ruta)
    modelo = ruta.stem.rsplit("_s", 1)[0]
    semilla_modelo = semilla_del_checkpoint(ruta)
    fabricas = {}
    for variante in variantes:
        fabricas[f"clf_{modelo}_{variante}"] = fabrica_topk(politicas[variante], semilla_modelo)
    with threadpool_limits(limits=1):
        visitas = evaluar_comportamiento(crear, semillas, fabricas, semilla_modelo)
    print(f"Evaluado {ruta.name}", flush=True)
    return visitas


def guardar_informes(corrida: Path, corrida_torch: Path, visitas: list[dict]) -> None:
    datos = pd.DataFrame(visitas)
    datos["semilla_modelo"] = datos["semilla_modelo"].astype("Int64")
    resumen = resumir_visitas(datos)
    tabla = comportamiento_a_markdown(resumen)
    datos.to_csv(corrida / "comportamiento.csv", index=False)
    resumen.to_csv(corrida / "resumen.csv", index=False)
    neto_semanal(datos).to_csv(corrida / "neto_semanal.csv", index=False)
    (corrida / "resumen.md").write_text(f"# Qué casas elige cada política\n\n{NOTA}\n{tabla}", encoding="utf-8")
    graficar(resumen, corrida / "comportamiento.png")

    nombre = f"comportamiento_{corrida_torch.name}"
    resultados = RAIZ / "outputs" / "results"
    publicar(corrida / "comportamiento.csv", corrida_torch / "comportamiento.csv")
    publicar(corrida / "resumen.csv", resultados / f"{nombre}.csv")
    publicar(corrida / "resumen.md", resultados / f"{nombre}.md")
    publicar(corrida / "comportamiento.png", RAIZ / "outputs" / "figures" / f"{nombre}.png")
    publicar(corrida / "neto_semanal.csv", resultados / f"neto_semanal_{corrida_torch.name}.csv")
    print(f"\n{NOTA}\n{tabla}", end="")


def buscar_modelos_del_clasificador(parser: argparse.ArgumentParser, carpeta: Path, nombres: tuple) -> tuple[Path, Path | None]:
    """El checkpoint del GBM y el de la logística (de la semilla más baja) de una corrida del clasificador."""
    gbm = min((carpeta / "modelos").glob("gbm_s*.joblib"), key=semilla_del_checkpoint, default=None)
    if gbm is None:
        parser.error(f"No encontré checkpoints del GBM en {carpeta / 'modelos'}.")
    logistica = min((carpeta / "modelos").glob("logistica_s*.joblib"), key=semilla_del_checkpoint, default=None)
    if Normalizador.cargar(carpeta / "normalizador.json").nombres != nombres:
        parser.error("Las features del clasificador no coinciden con las del pueblo.")
    return gbm, logistica


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corrida", type=Path, required=True, help="corrida con modelos de Torch")
    parser.add_argument("--clasificador", type=Path, help="corrida con los modelos del clasificador (GBM y logística)")
    parser.add_argument("--pueblos-test", type=int, help="solo los primeros K pueblos del split")
    args = parser.parse_args(argv)

    config = cargar_config(args.corrida / "config.yaml")
    manifiesto = cargar_config(RAIZ / config["historial"] / "manifiesto.yaml")
    evaluacion = config.get("evaluacion", {})
    split = evaluacion.get("split", "validacion")
    crear = fabrica_de_pueblos(manifiesto, split)
    semillas = splits_efectivos(manifiesto, config.get("pueblos_validacion", PUEBLOS_VALIDACION))[split]
    limite = args.pueblos_test if args.pueblos_test is not None else evaluacion.get("pueblos_test")
    if limite is not None and limite < 1:
        parser.error("--pueblos-test debe ser mayor que cero.")
    semillas = semillas[:limite]
    if not semillas:
        parser.error(f"El manifiesto no tiene pueblos de {split}.")
    modos = evaluacion.get("modos", ["greedy", "muestreada"])
    nombres = crear().nombres_features
    checkpoints = sorted((args.corrida / "modelos").glob("*.pt"))
    if not checkpoints:
        parser.error(f"No encontré checkpoints de Torch en {args.corrida / 'modelos'}.")

    gbm = logistica = None
    if args.clasificador is not None:
        gbm, logistica = buscar_modelos_del_clasificador(parser, args.clasificador, nombres)

    rutas_torch = []
    for ruta in checkpoints:
        rutas_torch.append(str(ruta))
    corrida = crear_corrida(
        f"comportamiento_{args.corrida.name}",
        {
            "historial": config["historial"],
            "manifiesto": manifiesto,
            "split": split,
            "semillas_pueblo": semillas,
            "modos": modos,
            "semilla_azar": SEMILLA_AZAR,
            "semilla_muestreo": SEMILLA_MUESTREO,
            "hilos_torch": config.get("hilos", 1),
            "checkpoints_torch": rutas_torch,
            "checkpoint_gbm": str(gbm) if gbm is not None else None,
            "variantes_gbm": list(VARIANTES_GBM) if gbm is not None else [],
            "checkpoint_logistica": str(logistica) if logistica is not None else None,
            "variantes_logistica": list(VARIANTES_LOGISTICA) if logistica is not None else [],
        },
        semilla=config["semilla"], raiz=RAIZ / "runs",
    )
    print(f"Corrida: {corrida}", flush=True)
    torch.set_num_threads(config.get("hilos", 1))
    visitas = evaluar_comportamiento(crear, semillas, referencias(manifiesto))
    visitas.extend(evaluar_torch(crear, semillas, checkpoints, nombres, modos))
    if gbm is not None:
        visitas.extend(evaluar_clasificador(crear, semillas, gbm, VARIANTES_GBM))
    if logistica is not None:
        visitas.extend(evaluar_clasificador(crear, semillas, logistica, VARIANTES_LOGISTICA))
    guardar_informes(corrida, args.corrida, visitas)
    return corrida


if __name__ == "__main__":
    main()
