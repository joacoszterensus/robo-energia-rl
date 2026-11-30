"""Compara las casas elegidas por cada política con las disponibles (#21)."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.comportamiento import evaluar_comportamiento, neto_semanal  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    SEMILLA_AZAR, SEMILLA_MUESTREO, politicas_de_modelo, pueblos_de_test, referencias,
)
from robo_energia.metodos.fabrica import cargar_modelo  # noqa: E402
from robo_energia.normalizacion import Normalizador  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida  # noqa: E402

_VARIANTES_GBM = ("prob", "prob_sin_revisita")
# La logística por valor sin revisita es la mejor en plata en E1: entra para el neto semanal (#16).
_VARIANTES_LOGISTICA = ("valor_sin_revisita",)
_INDICADORES = ("denuncia", "antecedente", "memoria_sin_antecedente")


def resumir_visitas(visitas: pd.DataFrame) -> pd.DataFrame:
    """Promedia visitas por política y cuenta casas y hallazgos por episodio."""
    filas = []
    for politica, grupo in visitas.groupby("politica", sort=False):
        episodios = grupo.groupby(["semilla_modelo", "semilla_pueblo"], dropna=False)
        fila = {
            "politica": politica,
            "n_pueblos": grupo["semilla_pueblo"].nunique(),
            "n_semillas_modelo": grupo["semilla_modelo"].nunique(),
            "visitas": len(grupo),
        }
        for indicador in _INDICADORES:
            for prefijo in ("", "poblacion_"):
                columna = f"{prefijo}{indicador}"
                fila[f"{columna}_pct"] = 100 * grupo[columna].mean() if columna in grupo else None
        for feature in ("factura_relativa_zona", "balance", "cambio_consumo_propio"):
            if feature == "cambio_consumo_propio" and feature not in grupo:
                continue
            for columna in (feature, f"poblacion_{feature}"):
                fila[f"{columna}_media"] = grupo[columna].mean() if columna in grupo else None
        factura = grupo.get("factura_relativa_zona")
        fila["factura_relativa_zona_mediana"] = factura.median() if factura is not None else None
        fila["revisitas_pct"] = 100 * grupo["revisita"].mean()
        fila["casas_distintas_media"] = episodios["casa"].nunique().mean()
        fila["hallazgos_media"] = episodios["hallazgo"].sum().mean()
        fila["aciertos_pct"] = 100 * grupo["hallazgo"].mean()
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla_markdown(resumen: pd.DataFrame) -> str:
    """Arma la tabla con los pares visita y población en una sola columna."""
    columnas = [
        ("Política", ("politica",)),
        ("Denuncia (%)", ("denuncia_pct", "poblacion_denuncia_pct")),
        ("Antecedente (%)", ("antecedente_pct", "poblacion_antecedente_pct")),
        ("Memoria sin antecedente (%)", ("memoria_sin_antecedente_pct", "poblacion_memoria_sin_antecedente_pct")),
        ("Factura relativa (media)", ("factura_relativa_zona_media", "poblacion_factura_relativa_zona_media")),
        ("Factura relativa (mediana)", ("factura_relativa_zona_mediana",)),
        ("Balance (kWh)", ("balance_media", "poblacion_balance_media")),
        ("Revisitas (%)", ("revisitas_pct",)),
        ("Casas distintas", ("casas_distintas_media",)),
        ("Hallazgos", ("hallazgos_media",)),
        ("Aciertos (%)", ("aciertos_pct",)),
    ]
    if "cambio_consumo_propio_media" in resumen:
        columnas.insert(7, ("Cambio consumo propio", ("cambio_consumo_propio_media", "poblacion_cambio_consumo_propio_media")))

    def formatear(valor) -> str:
        if pd.isna(valor):
            return "—"
        return valor if isinstance(valor, str) else f"{valor:.2f}".replace(".", ",")

    lineas = [
        "| " + " | ".join(titulo for titulo, _ in columnas) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(columnas) - 1)) + " |",
    ]
    for fila in resumen.to_dict("records"):
        celdas = [" / ".join(formatear(fila[c]) for c in claves) for _, claves in columnas]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def graficar(resumen: pd.DataFrame, ruta: Path) -> None:
    """Dibuja barras agrupadas con tramas distinguibles en blanco y negro."""
    metricas = [
        ("denuncia_pct", "Denuncia", "//"),
        ("antecedente_pct", "Antecedente", "\\\\"),
        ("memoria_sin_antecedente_pct", "Memoria sin antecedente", "xx"),
        ("revisitas_pct", "Revisitas", ".."),
        ("aciertos_pct", "Aciertos", ""),
    ]
    metricas = [(c, etiqueta, trama) for c, etiqueta, trama in metricas if resumen[c].notna().any()]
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


def _copiar(origen: Path, destino: Path) -> None:
    """Publica el archivo completo en su destino."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    archivo = NamedTemporaryFile(dir=destino.parent, delete=False)
    temporal = Path(archivo.name)
    try:
        with archivo, origen.open("rb") as datos:
            shutil.copyfileobj(datos, archivo)
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)


def _semilla_gbm(ruta: Path) -> int:
    return int(ruta.stem.rsplit("_s", 1)[1])


def _evaluar_torch(crear, semillas, checkpoints, nombres, modos) -> list[dict]:
    visitas = []
    for ruta in checkpoints:
        metodo, normalizador, meta = cargar_modelo(ruta)
        if tuple(meta["nombres_features"]) != nombres or normalizador.nombres != nombres:
            raise ValueError(f"Las features de {ruta} no coinciden con las del pueblo de test.")
        politicas = politicas_de_modelo(meta["nombre"], meta["tipo"], metodo, normalizador, meta["semilla"], modos)
        fabricas = {nombre: fabrica for nombre, (fabrica, _) in politicas.items()}
        visitas.extend(evaluar_comportamiento(crear, semillas, fabricas, meta["semilla"]))
        print(f"Evaluado {ruta.name}", flush=True)
    return visitas


def _evaluar_clasificador(crear, semillas, ruta: Path, variantes) -> list[dict]:
    politicas = joblib.load(ruta)
    modelo = ruta.stem.rsplit("_s", 1)[0]
    fabricas = {
        f"clf_{modelo}_{variante}": (lambda pueblo, semilla, p=politicas[variante]: p)
        for variante in variantes
    }
    with threadpool_limits(limits=1):
        visitas = evaluar_comportamiento(crear, semillas, fabricas, _semilla_gbm(ruta))
    print(f"Evaluado {ruta.name}", flush=True)
    return visitas


def _guardar_informes(corrida: Path, corrida_torch: Path, visitas: list[dict]) -> None:
    datos = pd.DataFrame(visitas)
    datos["semilla_modelo"] = datos["semilla_modelo"].astype("Int64")
    resumen = resumir_visitas(datos)
    tabla = tabla_markdown(resumen)
    nota = (
        "Los pares muestran la media de las visitas / la media de las casas disponibles en esos pasos. "
        "El balance usa los pasos con medición disponible. Casas distintas y hallazgos son medias por episodio.\n"
    )
    datos.to_csv(corrida / "comportamiento.csv", index=False)
    resumen.to_csv(corrida / "resumen.csv", index=False)
    neto_semanal(datos).to_csv(corrida / "neto_semanal.csv", index=False)
    (corrida / "resumen.md").write_text(f"# Qué casas elige cada política\n\n{nota}\n{tabla}", encoding="utf-8")
    graficar(resumen, corrida / "comportamiento.png")

    nombre = f"comportamiento_{corrida_torch.name}"
    _copiar(corrida / "comportamiento.csv", corrida_torch / "comportamiento.csv")
    _copiar(corrida / "resumen.csv", RAIZ / "outputs" / "results" / f"{nombre}.csv")
    _copiar(corrida / "resumen.md", RAIZ / "outputs" / "results" / f"{nombre}.md")
    _copiar(corrida / "comportamiento.png", RAIZ / "outputs" / "figures" / f"{nombre}.png")
    _copiar(corrida / "neto_semanal.csv", RAIZ / "outputs" / "results" / f"neto_semanal_{corrida_torch.name}.csv")
    print(f"\n{nota}\n{tabla}", end="")


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrida", type=Path, required=True, help="corrida con modelos de Torch")
    parser.add_argument("--clasificador", type=Path, help="corrida con los modelos del clasificador (GBM y logística)")
    parser.add_argument("--pueblos-test", type=int, help="solo los primeros K pueblos de test")
    args = parser.parse_args(argv)

    config = cargar_config(args.corrida / "config.yaml")
    historial = RAIZ / config["historial"]
    manifiesto = cargar_config(historial / "manifiesto.yaml")
    crear, semillas = pueblos_de_test(manifiesto)
    evaluacion = config.get("evaluacion", {})
    limite = args.pueblos_test if args.pueblos_test is not None else evaluacion.get("pueblos_test")
    if limite is not None and limite < 1:
        parser.error("--pueblos-test debe ser mayor que cero.")
    semillas = semillas[:limite]
    if not semillas:
        parser.error("El manifiesto no tiene pueblos de test.")
    modos = evaluacion.get("modos", ["greedy", "muestreada"])
    nombres = crear().nombres_features
    checkpoints = sorted((args.corrida / "modelos").glob("*.pt"))
    if not checkpoints:
        parser.error(f"No encontré checkpoints de Torch en {args.corrida / 'modelos'}.")

    gbm = logistica = None
    if args.clasificador is not None:
        gbm = min((args.clasificador / "modelos").glob("gbm_s*.joblib"), key=_semilla_gbm, default=None)
        if gbm is None:
            parser.error(f"No encontré checkpoints del GBM en {args.clasificador / 'modelos'}.")
        logistica = min((args.clasificador / "modelos").glob("logistica_s*.joblib"), key=_semilla_gbm, default=None)
        if Normalizador.cargar(args.clasificador / "normalizador.json").nombres != nombres:
            parser.error("Las features del clasificador no coinciden con las del pueblo de test.")

    corrida = crear_corrida(
        f"comportamiento_{args.corrida.name}",
        {
            "historial": config["historial"],
            "manifiesto": manifiesto,
            "semillas_pueblo": semillas,
            "modos": modos,
            "semilla_azar": SEMILLA_AZAR,
            "semilla_muestreo": SEMILLA_MUESTREO,
            "hilos_torch": config.get("hilos", 1),
            "checkpoints_torch": [str(ruta) for ruta in checkpoints],
            "checkpoint_gbm": str(gbm) if gbm is not None else None,
            "variantes_gbm": list(_VARIANTES_GBM) if gbm is not None else [],
            "checkpoint_logistica": str(logistica) if logistica is not None else None,
            "variantes_logistica": list(_VARIANTES_LOGISTICA) if logistica is not None else [],
        },
        semilla=config["semilla"], raiz=RAIZ / "runs",
    )
    print(f"Corrida: {corrida}", flush=True)
    torch.set_num_threads(config.get("hilos", 1))
    visitas = evaluar_comportamiento(crear, semillas, referencias(manifiesto))
    visitas.extend(_evaluar_torch(crear, semillas, checkpoints, nombres, modos))
    if gbm is not None:
        visitas.extend(_evaluar_clasificador(crear, semillas, gbm, _VARIANTES_GBM))
    if logistica is not None:
        visitas.extend(_evaluar_clasificador(crear, semillas, logistica, _VARIANTES_LOGISTICA))
    _guardar_informes(corrida, args.corrida, visitas)
    return corrida


if __name__ == "__main__":
    main()
