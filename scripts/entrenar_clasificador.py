"""Entrenamiento supervisado y evaluación en vivo del clasificador con top-k.

Uso:
    python scripts/entrenar_clasificador.py --config configs/clasificador_e005.yaml
    python scripts/entrenar_clasificador.py --config configs/clasificador_prod_e005.yaml   # con soporte (#63)
    python scripts/entrenar_clasificador.py --historial data/processed/historial/e020
    python scripts/entrenar_clasificador.py --semillas 0 --pueblos-test 1 --sin-copia
    python scripts/entrenar_clasificador.py --config configs/<congelada>.yaml --split test   # test, una sola vez

Ajusta con los pueblos de ajuste del manifiesto (todos menos los últimos `pueblos_validacion` del split
`entrenamiento`), o con los primeros `pueblos_ajuste` si la config lo pide. Evalúa en validación por defecto.
`--split test` exige todos los pueblos de ajuste y una config con
`congelada: true`, commiteada y sin cambios (su hash queda en `hash_config`); una config congelada no se
pisa desde la línea de comandos.

`resumen.csv` usa las mismas columnas que `entrenar_pueblo.py`. En `clasificacion.csv`,
AUC y log-loss usan las visitas del historial y la precisión top-3 sale del simulador.
`empates.csv` cuenta qué tan seguido los puntajes empatan (el desempate se sortea con semilla).

Con un bloque `soporte` en la config (#63) agrega las variantes `clf_<tipo>_<base>_<top|umbral|alfa><valor>[_sin_revisita]`,
que se quedan en el soporte del criterio (su propensión con ε = 0), y en validación `soporte_validacion.csv` con
el valor elegido por familia (mayor `aciertos_pct`; en empate, el primero de la grilla). Sin `soporte` no cambia nada.

Con un bloque `no_inspeccionar` en la config (#60) agrega `clf_<tipo>_<base>_u<umbral>_sin_revisita`: la misma regla
sin revisita, que no inspecciona (acción `n_casas`) si el puntaje calibrado de la casa elegida no llega al umbral.
La calibración (Platt para `prob`, recta para `valor`) se ajusta en vivo en los pueblos de ajuste y queda en
`calibracion_umbral.csv`; el umbral se elige en validación (`curva_umbral.csv` y `umbral_validacion.csv`; empate:
el menor). Las políticas con umbral se guardan en `modelos/<tipo>_s<semilla>_umbral.joblib`. Sin el bloque no
cambia nada.
"""

import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.datos import Normalizador  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    diferencia_pareada, evaluar_politicas, fabrica_de_pueblos, referencias, resumir, sin_estimador,
)
from robo_energia.historial import ConfigCriterio, CriterioActual, carpeta_de_split, splits_efectivos  # noqa: E402
from robo_energia.metodos.clasificador import (  # noqa: E402
    PoliticaTopK, armar_dataset, elegir_soporte, entrenar_clasificador, entrenar_regresor, fabrica_topk,
    SOPORTES, medir_empates, variantes_de_soporte,
    OBJETIVOS_UMBRAL, UMBRAL_SIMPLE, ajustar_calibracion, curva_de_umbral, elegir_umbral, puntajes_en_vivo,
    tabla_de_calibracion, variantes_de_umbral,
)
from robo_energia.pueblo import ConfiguracionPueblo  # noqa: E402
from robo_energia.registro import (  # noqa: E402
    cargar_config, crear_corrida, guardar_csv, guardar_metricas, revisar_protocolo,
)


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


def criterio_sin_azar(manifiesto: dict) -> CriterioActual:
    """El criterio del historial con ε = 0 (#63): π del soporte, recalculada en vivo con lo que ve la cooperativa."""
    config = replace(ConfigCriterio(**manifiesto["criterio"]), epsilon=0.0)
    return CriterioActual(tuple(manifiesto["features"]), config, None)  # sin rng: solo se usan probabilidades


def guardar_politicas(
    ruta: Path, clasificador, regresor, normalizador, memoria: int, criterio=None, variantes=(),
    *, indices_ocultos: tuple[int, ...] = (),
) -> dict:
    """Guarda las variantes de top-k (con soporte si hay `variantes`) y las vuelve a cargar: se evalúa desde el archivo."""
    politicas = {
        "prob": PoliticaTopK(clasificador, normalizador=normalizador, indices_ocultos=indices_ocultos),
        "valor": PoliticaTopK(clasificador, "valor", regresor, normalizador, indices_ocultos=indices_ocultos),
        "prob_sin_revisita": PoliticaTopK(
            clasificador, normalizador=normalizador, indice_memoria=memoria, indices_ocultos=indices_ocultos,
        ),
        "valor_sin_revisita": PoliticaTopK(
            clasificador, "valor", regresor, normalizador, memoria, indices_ocultos=indices_ocultos,
        ),
    }
    for variante in variantes:
        for sufijo in ("", "_sin_revisita"):
            politicas[variante["nombre"] + sufijo] = replace(
                politicas[variante["base"] + sufijo], criterio=criterio,
                soporte=variante["soporte"], parametro_soporte=variante["parametro"],
            )
    joblib.dump(politicas, ruta)
    return joblib.load(ruta)


def familias_de_soporte(tipos, variantes) -> dict[str, dict]:
    """Para `elegir_soporte`: la familia (modelo, base, tipo de soporte y regla) de cada política con soporte."""
    familias = {}
    for tipo in tipos:
        for variante in variantes:
            for sufijo in ("", "_sin_revisita"):
                familias[f"clf_{tipo}_{variante['nombre']}{sufijo}"] = {
                    "familia": f"clf_{tipo}_{variante['base']}_{variante['soporte']}{sufijo}",
                    "soporte": variante["soporte"], "parametro": variante["parametro"],
                }
    return familias


def familias_de_umbral(tipos, variantes) -> dict[str, dict]:
    """Para `elegir_umbral` y `curva_de_umbral`: la familia y el umbral de cada política (la base sin umbral vale 0)."""
    familias = {}
    for tipo in tipos:
        for variante in variantes:
            familia = f"clf_{tipo}_{variante['base']}_sin_revisita"
            familias[familia] = {"familia": familia, "umbral": 0.0, "base": variante["base"], "tipo": tipo}
            politica = f"clf_{tipo}_{variante['nombre']}_sin_revisita"
            familias[politica] = {"familia": familia, "umbral": variante["umbral"], "base": variante["base"], "tipo": tipo}
    return familias


def evaluar_umbrales(modelos: Path, tipo: str, semilla: int, politicas: dict, variantes, contexto: dict) -> tuple[list, list]:
    """Calibra cada base en los pueblos de ajuste y evalúa las políticas con umbral (#60).

    Devuelve las métricas por episodio y las filas de `calibracion_umbral.csv`. Se evalúan aparte de las demás
    porque `precision_top3` cuenta un salto como fallo.
    """
    splits, split, manifiesto = contexto["splits"], contexto["split"], contexto["manifiesto"]
    nuevas = {}
    calibraciones = []
    bases = []
    for variante in variantes:
        if variante["base"] not in bases:
            bases.append(variante["base"])
    for base in bases:
        if base + "_sin_revisita" not in politicas:
            raise ValueError(f"La base {base} de no_inspeccionar no existe; revisá `bases` y `soporte`.")
        base_politica = politicas[base + "_sin_revisita"]
        x, y = puntajes_en_vivo(base_politica, fabrica_de_pueblos(manifiesto, "entrenamiento"), splits["entrenamiento"], semilla)
        calibracion = ajustar_calibracion(x, y, base_politica.variante)
        for fila in tabla_de_calibracion(x, y, calibracion, base_politica.variante):
            calibraciones.append({
                "modelo": tipo, "semilla_modelo": semilla, "base": base, "a": calibracion[0], "b": calibracion[1], **fila,
            })
        for variante in variantes:
            if variante["base"] == base:
                nuevas[variante["nombre"] + "_sin_revisita"] = replace(
                    base_politica, calibracion=calibracion, umbral_inspeccion=variante["umbral"],
                )
    ruta = modelos / f"{tipo}_s{semilla}_umbral.joblib"
    joblib.dump(nuevas, ruta)
    nuevas = joblib.load(ruta)
    fabricas = {}
    for nombre, politica in nuevas.items():
        fabricas[f"clf_{tipo}_{nombre}"] = fabrica_topk(politica, semilla)
    etiqueta = {"semilla_modelo": semilla, "metodo": tipo}
    filas, _ = evaluar_politicas(contexto["crear"], splits[split], sin_estimador(fabricas), etiqueta)
    return filas, calibraciones


def metricas_a_costo(metricas, costo: float, costo_actual: float) -> list[dict]:
    """Copia de las métricas por episodio como si la visita costara `costo`: el neto y cobro − costo son lineales en el costo."""
    copia = []
    for fila in metricas:
        nueva = dict(fila)
        ajuste = (costo_actual - costo) * fila["inspecciones"]
        nueva["recompensa_economica_total"] = fila["recompensa_economica_total"] + ajuste
        nueva["resultado_inspecciones_ars"] = fila["resultado_inspecciones_ars"] + ajuste
        copia.append(nueva)
    return copia


def fila_de_umbral(elegida: dict, criterio: str, costo, metricas, por_politica: dict, contexto: dict) -> dict:
    """Una fila de `umbral_validacion.csv`: el umbral elegido, sus medias y las diferencias pareadas (IC95)."""
    familia = contexto["familias"][elegida["politica"]]
    raiz = familia["base"].split("_")[0]
    config = contexto["config_pueblo"]
    teorico = UMBRAL_SIMPLE if raiz == "prob" else config.costo_visita / config.tarifa_kwh  # SUPUESTOS (#46)
    resumen = por_politica[elegida["politica"]]
    fila = {
        "familia": elegida["familia"], "criterio": criterio, "objetivo": elegida["objetivo"], "costo_visita": costo,
        "umbral_elegido": elegida["umbral_elegido"], "umbral_teorico": teorico, "politica": elegida["politica"],
        "valor": elegida["valor"], "n_umbrales": elegida["n_umbrales"],
    }
    for metrica in ("inspecciones", "hallazgos", "recompensa_total", "resultado_inspecciones_ars", "recompensa_economica_total"):
        fila[f"{metrica}_media"] = resumen[f"{metrica}_media"]
    if costo is not None:
        # Fila de sensibilidad: el neto, cobro − costo y sus pareadas están al costo `costo`, no al de la config.
        ajuste = (config.costo_visita - costo) * resumen["inspecciones_media"]
        fila["neto_a_costo_media"] = elegida["valor"]
        fila["resultado_inspecciones_ars_media"] = resumen["resultado_inspecciones_ars_media"] + ajuste
        fila["recompensa_economica_total_media"] = elegida["valor"]
        metricas = metricas_a_costo(metricas, costo, config.costo_visita)
    for contra, nombre in ((elegida["familia"], "base"), ("criterio_e0", "criterio_e0")):
        for metrica in ("hallazgos", "inspecciones", "aciertos_pct", "resultado_inspecciones_ars", "recompensa_economica_total"):
            try:
                pareada = diferencia_pareada(metricas, elegida["politica"], contra, metrica)
            except ValueError:
                pareada = {"media": float("nan"), "ic95": float("nan")}
            fila[f"dif_{metrica}_vs_{nombre}"] = pareada["media"]
            fila[f"ic95_{metrica}_vs_{nombre}"] = pareada["ic95"]
    return fila


def filas_de_umbral_validacion(metricas, resumen, familias, bloque: dict, manifiesto: dict) -> list[dict]:
    """El umbral elegido por familia: con el objetivo de la config y, para `valor`, con cobro − costo y con el neto a cada costo."""
    config_pueblo = ConfiguracionPueblo(**manifiesto["parametros"])
    contexto = {"familias": familias, "config_pueblo": config_pueblo}
    por_politica = {}
    for fila in resumen:
        por_politica[fila["politica"]] = fila
    objetivos = {**OBJETIVOS_UMBRAL, **(bloque.get("objetivos") or {})}
    filas = []
    for raiz, objetivo in objetivos.items():
        propias = {}
        for politica, familia in familias.items():
            if familia["base"].split("_")[0] == raiz:
                propias[politica] = familia
        for elegida in elegir_umbral(resumen, propias, objetivo):
            filas.append(fila_de_umbral(elegida, "objetivo", None, metricas, por_politica, contexto))
        if raiz != "valor":
            continue
        miope = elegir_umbral(resumen, propias, "resultado_inspecciones_ars")
        for elegida in miope:
            filas.append(fila_de_umbral(elegida, "cobro_menos_costo", None, metricas, por_politica, contexto))
        for costo in bloque.get("costos_sensibilidad", []):  # SUPUESTOS de costo por visita (ARS)
            sensibles = elegir_umbral(resumen, propias, "recompensa_economica_total", costo, config_pueblo.costo_visita)
            for elegida in sensibles:
                filas.append(fila_de_umbral(elegida, f"neto_costo_{costo:g}", costo, metricas, por_politica, contexto))
    return filas


def correr(corrida: Path, config: dict, historial: Path, manifiesto: dict, split: str) -> None:
    splits = config["splits_efectivos"]
    variantes = variantes_de_soporte(config.get("soporte"))
    criterio = criterio_sin_azar(manifiesto) if variantes else None
    variantes_umbral = variantes_de_umbral(config.get("no_inspeccionar"))
    entrenamiento = armar_dataset(historial, "entrenamiento", splits["entrenamiento"])
    evaluado = armar_dataset(historial, carpeta_de_split(split), splits[split])
    normalizador = Normalizador.ajustar(
        entrenamiento.features, entrenamiento.nombres_features, config["normalizacion"],
    )
    normalizador.guardar(corrida / "normalizador.json")
    modelos = corrida / "modelos"
    modelos.mkdir()

    crear = fabrica_de_pueblos(manifiesto, split)
    metricas, _ = evaluar_politicas(crear, splits[split], sin_estimador(referencias(manifiesto)))
    clasificacion = []
    empates = []
    calibraciones = []
    for semilla in config["semillas"]:
        regresor = entrenar_regresor(entrenamiento, config["regresor"], semilla, normalizador)
        for tipo, params in config["clasificadores"].items():
            clasificador = entrenar_clasificador(tipo, entrenamiento, params, semilla, normalizador)
            # Solo la logística ve las features normalizadas; el GBM recibe las crudas.
            norm = normalizador if tipo == "logistica" else None
            ruta = modelos / f"{tipo}_s{semilla}.joblib"
            memoria = indice_de_memoria(entrenamiento.nombres_features)
            politicas = guardar_politicas(
                ruta, clasificador, regresor, norm, memoria, criterio, variantes,
                indices_ocultos=normalizador.indices_ocultos,
            )
            fabricas = {}
            for variante, politica in politicas.items():
                fabricas[f"clf_{tipo}_{variante}"] = fabrica_topk(politica, semilla)
            etiqueta = {"semilla_modelo": semilla, "metodo": tipo}
            filas, pasos = evaluar_politicas(crear, splits[split], sin_estimador(fabricas), etiqueta)
            metricas.extend(filas)
            clasificacion.append({
                "modelo": tipo, "semilla_modelo": semilla, "split": split, "n_pueblos": len(splits[split]),
                **metricas_de_clasificacion(politicas, evaluado, pasos, manifiesto["visitas_por_semana"]),
            })
            sin_regla = {"prob": politicas["prob"], "valor": politicas["valor"]}
            filas_empates = medir_empates(sin_regla, historial, split, splits[split], manifiesto["visitas_por_semana"])
            for fila in filas_empates:
                empates.append({"modelo": tipo, "semilla_modelo": semilla, "split": split, **fila})
            if variantes_umbral:
                contexto = {"splits": splits, "split": split, "manifiesto": manifiesto, "crear": crear}
                filas, calibradas = evaluar_umbrales(modelos, tipo, semilla, politicas, variantes_umbral, contexto)
                metricas.extend(filas)
                calibraciones.extend(calibradas)
            print(f"Evaluado {ruta.name}", flush=True)

    guardar_metricas(corrida, metricas)
    guardar_csv(corrida / "clasificacion.csv", clasificacion)
    guardar_csv(corrida / "empates.csv", empates)
    resumen = resumir(metricas)
    guardar_csv(corrida / "resumen.csv", resumen)
    if variantes and split == "validacion":
        familias = familias_de_soporte(config["clasificadores"], variantes)
        guardar_csv(corrida / "soporte_validacion.csv", elegir_soporte(resumen, familias))
    if variantes_umbral:
        guardar_csv(corrida / "calibracion_umbral.csv", calibraciones)
    if variantes_umbral and split == "validacion":
        familias = familias_de_umbral(config["clasificadores"], variantes_umbral)
        guardar_csv(corrida / "curva_umbral.csv", curva_de_umbral(resumen, familias))
        filas = filas_de_umbral_validacion(metricas, resumen, familias, config["no_inspeccionar"], manifiesto)
        guardar_csv(corrida / "umbral_validacion.csv", filas)


def validar_protocolo(parser: argparse.ArgumentParser, args: argparse.Namespace, config: dict) -> None:
    """Aplica `revisar_protocolo` con las opciones que pisan la config."""
    pisadas = []
    if args.historial:
        pisadas.append("historial")
    if args.semillas:
        pisadas.append("semillas")
    if args.pueblos_test is not None:
        pisadas.append("pueblos_test")
    try:
        revisar_protocolo(config, args.config, args.split, pisadas)
    except ValueError as error:
        parser.error(str(error))


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "clasificador_e005.yaml"))
    parser.add_argument("--historial", help="carpeta del historial (pisa config.historial)")
    parser.add_argument(
        "--split", choices=["validacion", "test"], default="validacion",
        help="pueblos donde se evalúa; test solo con una config congelada y commiteada",
    )
    parser.add_argument(
        "--pueblos-test", type=int, help="solo los primeros K pueblos del split evaluado (pruebas; no vale con test)",
    )
    parser.add_argument("--semillas", type=int, nargs="+", help="pisa semillas")
    parser.add_argument("--raiz-runs", default=str(RAIZ / "runs"))
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    args = parser.parse_args(argv)

    config = cargar_config(args.config)
    validar_protocolo(parser, args, config)
    try:
        variantes_de_soporte(config.get("soporte"))
    except ValueError as error:
        parser.error(str(error))
    try:
        variantes_de_umbral(config.get("no_inspeccionar"))
    except ValueError as error:
        parser.error(str(error))
    if args.split == "test" and config.get("no_inspeccionar"):
        for umbrales in config["no_inspeccionar"].get("umbrales", {}).values():
            if len(umbrales) > 1:
                parser.error(
                    "En test cada lista de umbrales lleva un solo valor: el elegido en validación (umbral_validacion.csv).",
                )
    if args.split == "test" and config.get("soporte"):
        for tipo in SOPORTES:
            if len(config["soporte"].get(tipo, [])) > 1:
                parser.error(
                    "En test el soporte lleva un solo valor por tipo: el elegido en validación (soporte_validacion.csv).",
                )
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
    try:
        splits = splits_efectivos(
            manifiesto, config["pueblos_validacion"], pueblos_ajuste=config.get("pueblos_ajuste"),
        )
    except ValueError as error:
        parser.error(str(error))
    if n_test is not None:
        splits[args.split] = splits[args.split][:n_test]
    config["splits_efectivos"] = splits
    config["evaluacion"]["split"] = args.split
    nombre_corrida = config.get("nombre", f"clasificador_{historial.name}")
    corrida = crear_corrida(nombre_corrida, config, semilla=config["semillas"][0], raiz=args.raiz_runs)
    print(f"Corrida: {corrida}", flush=True)
    with threadpool_limits(limits=config["hilos"]):
        correr(corrida, config, historial, manifiesto, args.split)
    if not args.sin_copia:
        sufijo = "_validacion" if args.split == "validacion" else ""
        destino = RAIZ / "outputs" / "results" / f"{nombre_corrida}{sufijo}.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(corrida / "resumen.csv", destino)
        print(f"Resumen copiado a {destino.relative_to(RAIZ)}")
    return corrida


if __name__ == "__main__":
    main()
