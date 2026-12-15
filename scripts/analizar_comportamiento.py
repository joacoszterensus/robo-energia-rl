"""Compara las casas elegidas por cada política con las disponibles en cada paso.

Uso:
    python scripts/analizar_comportamiento.py --corrida runs/<corrida_torch> --clasificador runs/<corrida_clf>
    python scripts/analizar_comportamiento.py --corrida runs/<corrida_torch> --pueblos-test 2   # prueba corta
    python scripts/analizar_comportamiento.py --corrida runs/<prod_e005> --corte --temperaturas 0.5 2   # #44

Vuelve a evaluar en vivo los checkpoints de la corrida de Torch (y, con --clasificador, el GBM y la
logística) en los mismos pueblos del split de la corrida (`evaluacion.split`; validación si no lo dice)
y con las mismas semillas, y registra las features de cada casa
elegida junto con la media de las casas disponibles en ese paso. Deja el detalle en la corrida de Torch,
una tabla y una figura con su nombre en `outputs/results/` y `outputs/figures/`, y `neto_semanal_<corrida>.csv`
con el resultado neto acumulado por semana.

Greedy contra muestreada (#44): `--corte` evalúa, por método y semilla, el checkpoint del corte elegido en
validación para `<m>_muestreada` (`<m>_greedy` si no tiene muestreada), en vez de `modelos/`. `--temperaturas`
suma la muestreada con esas T, con el mismo rng que la oficial (T = 1), y escribe `temperaturas.csv` (diferencia
pareada contra T = 1). Siempre escribe `soporte_criterio.csv` (propensión del criterio, memoria y antecedente de las casas
elegidas) y `quintiles.csv` (aciertos en primeras visitas por quintil de factura relativa y de balance).
Las dos opciones solo valen en validación.
"""

import argparse
import math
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

from robo_energia.analisis import (  # noqa: E402
    comportamiento_a_markdown, metricas_por_episodio, neto_semanal, resumir_visitas, tabla_quintiles,
    tabla_soporte, tabla_temperaturas,
)
from robo_energia.datos import Normalizador  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    SEMILLA_AZAR, SEMILLA_MUESTREO, evaluar_comportamiento, fabrica_de_pueblos, nombre_muestreada, politicas_de_modelo, referencias,
)
from robo_energia.historial import ConfigCriterio  # noqa: E402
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


def checkpoints_del_corte(corrida: Path, finales: list[Path]) -> list[Path]:
    """Por cada `modelos/<m>_s<semilla>.pt`, el checkpoint del corte elegido en validación (#61, #44).

    Usa el paso de `<m>_muestreada` (la política oficial) o, si el método no la tiene, el de `<m>_greedy`: la
    greedy y todas las temperaturas se evalúan con la misma red.
    """
    pasos = {}
    for fila in pd.read_csv(corrida / "corte_validacion.csv").to_dict("records"):
        pasos[fila["politica"]] = int(fila["paso_elegido"])
    elegidos = []
    for ruta in finales:
        metodo, semilla = ruta.stem.rsplit("_s", 1)
        paso = pasos.get(f"{metodo}_muestreada", pasos.get(f"{metodo}_greedy"))
        if paso is None:
            raise ValueError(f"corte_validacion.csv no tiene corte para {metodo}.")
        elegido = corrida / "checkpoints" / f"{metodo}_s{semilla}_p{paso:06d}.pt"
        if not elegido.exists():
            raise FileNotFoundError(f"No existe {elegido}.")
        elegidos.append(elegido)
    return elegidos


def evaluar_torch(crear, semillas, checkpoints, nombres, modos, temperaturas, config_criterio) -> list[dict]:
    visitas = []
    for ruta in checkpoints:
        metodo, normalizador, meta = cargar_modelo(ruta, nombres_features=nombres)
        politicas = politicas_de_modelo(
            meta["nombre"], meta["tipo"], metodo, normalizador, meta["semilla"], modos, temperaturas=temperaturas,
        )
        fabricas = {}
        for nombre, (fabrica, _) in politicas.items():
            fabricas[nombre] = fabrica
        visitas.extend(evaluar_comportamiento(crear, semillas, fabricas, meta["semilla"], config_criterio))
        print(f"Evaluado {ruta.parent.name}/{ruta.name}", flush=True)
    return visitas


def evaluar_clasificador(crear, semillas, ruta: Path, variantes, config_criterio) -> list[dict]:
    politicas = joblib.load(ruta)
    modelo = ruta.stem.rsplit("_s", 1)[0]
    semilla_modelo = semilla_del_checkpoint(ruta)
    fabricas = {}
    for variante in variantes:
        fabricas[f"clf_{modelo}_{variante}"] = fabrica_topk(politicas[variante], semilla_modelo)
    with threadpool_limits(limits=1):
        visitas = evaluar_comportamiento(crear, semillas, fabricas, semilla_modelo, config_criterio)
    print(f"Evaluado {ruta.name}", flush=True)
    return visitas


def metodos_muestreados(datos: pd.DataFrame) -> list[str]:
    """Métodos con política muestreada (`<m>_muestreada`), en orden de aparición."""
    metodos = []
    for politica in datos["politica"].unique():
        if politica.endswith("_muestreada"):
            metodos.append(politica.removesuffix("_muestreada"))
    return metodos


def guardar_tablas_44(corrida: Path, corrida_torch: Path, datos: pd.DataFrame, temperaturas: list[float]) -> None:
    """Temperatura (con --temperaturas), soporte y quintiles de greedy contra muestreada (#44)."""
    metodos = metodos_muestreados(datos)
    comparadas = ["criterio_e0"]
    for metodo in metodos:
        comparadas.append(f"{metodo}_greedy")
        comparadas.append(f"{metodo}_muestreada")
    tablas = {"soporte_criterio": tabla_soporte(datos)}
    quintiles = []
    for columna in ("factura_relativa_zona", "balance"):
        if columna in datos and datos[columna].notna().any():
            quintiles.append(tabla_quintiles(datos, comparadas, columna))
    if quintiles:
        tablas["quintiles"] = pd.concat(quintiles, ignore_index=True)
    if temperaturas:
        tablas["temperaturas"] = tabla_temperaturas(metricas_por_episodio(datos), metodos, temperaturas)
    for nombre, tabla in tablas.items():
        tabla.to_csv(corrida / f"{nombre}.csv", index=False)
        publicar(corrida / f"{nombre}.csv", RAIZ / "outputs" / "results" / f"{nombre}_{corrida_torch.name}.csv")
    if "temperaturas" in tablas:
        print("\nTemperatura (diferencia pareada contra T = 1):")
        print(tablas["temperaturas"].to_string(index=False))


def guardar_informes(
    corrida: Path, corrida_torch: Path, visitas: list[dict], temperaturas: list[float], split: str
) -> None:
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
    if split != "test":
        guardar_tablas_44(corrida, corrida_torch, datos, temperaturas)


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
    parser.add_argument("--corte", action="store_true",
                        help="evalúa el checkpoint del corte elegido en validación (corte_validacion.csv) en vez de modelos/")
    parser.add_argument("--temperaturas", type=float, nargs="+", default=[],
                        help="temperaturas extra de la muestreada (#44); T = 1 es la oficial")
    args = parser.parse_args(argv)

    config = cargar_config(args.corrida / "config.yaml")
    manifiesto = cargar_config(RAIZ / config["historial"] / "manifiesto.yaml")
    evaluacion = config.get("evaluacion", {})
    split = evaluacion.get("split", "validacion")
    crear = fabrica_de_pueblos(manifiesto, split)
    if "splits_efectivos" not in config:
        parser.error("Corrida vieja: entrenó con los 50 pueblos, su validación no vale.")
    for temperatura in args.temperaturas:
        if not math.isfinite(temperatura) or temperatura <= 0:
            parser.error("Las temperaturas tienen que ser números finitos mayores que 0.")
    nombres_t = set()
    for temperatura in args.temperaturas:
        nombre_t = nombre_muestreada("x", temperatura)
        if nombre_t in nombres_t or (nombre_t.endswith("_t1") and temperatura != 1):
            parser.error(f"Temperatura repetida o indistinguible de 1 (nombre {nombre_t}): {temperatura}.")
        nombres_t.add(nombre_t)
    if split == "test" and (args.temperaturas or args.corte):
        parser.error("--temperaturas y --corte son de validación: el test no se mira para elegir (#62).")
    semillas = config["splits_efectivos"][split]
    limite = args.pueblos_test if args.pueblos_test is not None else evaluacion.get("pueblos_test")
    if limite is not None and limite < 1:
        parser.error("--pueblos-test debe ser mayor que cero.")
    semillas = semillas[:limite]
    if not semillas:
        parser.error(f"El manifiesto no tiene pueblos de {split}.")
    modos = evaluacion.get("modos", ["greedy", "muestreada"])
    if args.temperaturas and "muestreada" not in modos:
        parser.error("--temperaturas necesita el modo muestreada en evaluacion.modos.")
    nombres = crear().nombres_features
    checkpoints = sorted((args.corrida / "modelos").glob("*.pt"))
    if not checkpoints:
        parser.error(f"No encontré checkpoints de Torch en {args.corrida / 'modelos'}.")
    if args.corte:
        if not (args.corrida / "corte_validacion.csv").exists():
            parser.error(f"{args.corrida} no tiene corte_validacion.csv (entrenó sin cada_checkpoint).")
        try:
            checkpoints = checkpoints_del_corte(args.corrida, checkpoints)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
    config_criterio = ConfigCriterio(**manifiesto["criterio"])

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
            "corte": args.corte,
            "temperaturas": args.temperaturas,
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
    visitas = evaluar_comportamiento(crear, semillas, referencias(manifiesto), config_criterio=config_criterio)
    visitas.extend(evaluar_torch(crear, semillas, checkpoints, nombres, modos, args.temperaturas, config_criterio))
    if gbm is not None:
        visitas.extend(evaluar_clasificador(crear, semillas, gbm, VARIANTES_GBM, config_criterio))
    if logistica is not None:
        visitas.extend(evaluar_clasificador(crear, semillas, logistica, VARIANTES_LOGISTICA, config_criterio))
    guardar_informes(corrida, args.corrida, visitas, args.temperaturas, split)
    return corrida


if __name__ == "__main__":
    main()
