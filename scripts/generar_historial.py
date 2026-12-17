"""Genera el historial offline con el criterio actual, o calibra (--calibrar, --calibrar-entrada) y barre denuncias.

Uso:
    python scripts/generar_historial.py --config configs/historial.yaml
    python scripts/generar_historial.py --config configs/historial.yaml --variantes e000 e020
    python scripts/generar_historial.py --config configs/historial.yaml --sobrescribir
    python scripts/generar_historial.py --config configs/historial.yaml --calibrar --pueblos 5
    python scripts/generar_historial.py --config configs/historial_produccion.yaml --calibrar-entrada
    python scripts/generar_historial.py --config configs/historial_produccion.yaml --barrido-denuncias

Por cada variante de la config deja en `data/processed/historial/<variante>/` un `.npz` por pueblo
en `entrenamiento/` y `test/`, el `manifiesto.yaml` y una copia de `config.yaml` con el commit de la
corrida. Los aciertos por pueblo quedan en `runs/<fecha>_historial_<variante>/metricas.csv`.
`data/processed/` no se versiona: la procedencia está en la corrida y en la copia de la config.

Con --calibrar corre la grilla de `calibracion.grilla` con epsilon = 0 sobre los pueblos de
ajuste (los 40 primeros de entrenamiento: desde #58 no entra la validación; `historial_produccion.yaml`).
Con `calibracion.pueblos: entrenamiento` usa los 50 de entrenamiento, como la tabla del 24/11
(`historial.yaml`). Aplica la regla de selección de la config y muestra la combinación elegida. Deja `runs/<fecha>_calibracion_criterio/` con la config, el
commit, `metricas.csv` (una fila por combinación y pueblo) y la tabla agregada, que copia a
`outputs/results/<calibracion.salida>.csv` (por defecto `calibracion_criterio`; salvo --sin-copia).

Con --calibrar-entrada corre el criterio de `calibracion_entrada.variante` con cada λ de la grilla
(`tasas`) sobre los pueblos de ajuste y aplica la regla de la config: prevalencia media y final en
objetivo ± tolerancia. Muestra la λ elegida y las referencias (azar, criterio, criterio_e0 y oráculo)
en 10 pueblos de ajuste. Deja `runs/<fecha>_calibracion_entrada/` con `metricas.csv`,
`calibracion_entrada.csv` y `referencias.csv`; copia las dos tablas a `outputs/results/`
(`calibracion_entrada.csv` y `prevalencia_referencias.csv`, o `<calibracion_entrada.salida>.csv` y
`<salida>_referencias.csv` si la config la trae; salvo --sin-copia).

Con --barrido-denuncias (#58) corre las 4 referencias que no se entrenan (azar, criterio con el ε de
`barrido_denuncias.variante`, criterio_e0 y oráculo) en los pueblos de validación, una vez por cada nivel
de denuncias de `barrido_denuncias.niveles`. Deja `runs/<fecha>_barrido_denuncias/` con `metricas.csv` y
`barrido_denuncias.csv`; copia la tabla a `outputs/results/barrido_denuncias_validacion.csv`
(salvo --sin-copia). No elige nada: solo muestra.
"""

import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import (  # noqa: E402
    evaluar_politicas,
    fabrica_de_pueblos,
    referencias,
    resumir,
    sin_estimador,
)
from robo_energia.historial import (  # noqa: E402
    calibrar,
    calibrar_entrada,
    config_criterio_de,
    crear_manifiesto,
    elegir_combinacion,
    elegir_tasa_entrada,
    generar_pueblo,
    grupo_hogares_de_split,
    guardar_manifiesto,
    guardar_pueblo,
    parametros_pueblo,
    resumir_calibracion,
    resumir_entrada,
    semillas_split,
    splits_efectivos,
)
from robo_energia.registro import cargar_config, crear_corrida, guardar_csv, guardar_metricas  # noqa: E402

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


def mostrar_resumen(resumen: list[dict], grilla: dict) -> None:
    for fila in resumen:
        marca = "*" if fila["elegida"] else " "
        partes = []
        for clave in grilla:
            partes.append(f"{clave}={fila[clave]}")
        print(f"{marca} {' '.join(partes)}  media {fila['media_aciertos']:5.1f}  en rango {fila['pct_en_rango']:5.1f} %")


def pueblos_de_ajuste(config: dict, cantidad: int | None) -> list[int]:
    """Semillas de ajuste (los primeros 40 del split entrenamiento); nunca validación ni test."""
    splits = splits_efectivos({"splits": semillas_split(config)})
    return splits["entrenamiento"][:cantidad]


def avisar_borde_superior(elegida: dict, grilla: dict) -> None:
    """Avisa si la combinación elegida tiene el valor máximo de alguna clave con más de un valor."""
    for clave, valores in grilla.items():
        # `elegir_combinacion` saca de la elegida la clave de variante (p. ej. efecto_vecinos).
        if clave not in elegida or len(valores) < 2:
            continue
        if elegida[clave] == max(valores):
            print(f"Está en el borde superior de la grilla en {clave}: ampliarla.")


def calibrar_criterio(args: argparse.Namespace) -> None:
    config = cargar_config(args.config)
    calibracion = config["calibracion"]
    rango = tuple(calibracion["rango"])
    if calibracion.get("pueblos") == "entrenamiento":
        # historial.yaml (#7): la tabla entregada el 24/11 usó los 50 de entrenamiento; se conserva para reproducirla.
        semillas = semillas_split(config)["entrenamiento"][: args.pueblos]
    else:
        semillas = pueblos_de_ajuste(config, args.pueblos)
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
    nombre = calibracion.get("salida", "calibracion_criterio")
    destino = corrida / f"{nombre}.csv"
    guardar_csv(destino, resumen)

    mostrar_resumen(resumen, calibracion["grilla"])
    estado = "cumple la regla" if cumple else "NINGUNA CUMPLE: es la más cercana (provisoria)"
    print(f"\nElegida ({estado}): {elegida}")
    avisar_borde_superior(elegida, calibracion["grilla"])
    if not args.sin_copia:
        copia = RAIZ / "outputs" / "results" / f"{nombre}.csv"
        copia.parent.mkdir(parents=True, exist_ok=True)
        copia.write_bytes(destino.read_bytes())
        print(f"Tabla copiada a {copia.relative_to(RAIZ)}")


def mostrar_entrada(resumen: list[dict], elegida: float, cumple: bool) -> None:
    for fila in resumen:
        marca = "*" if fila["tasa_entrada_ladrones"] == elegida else " "
        print(
            f"{marca} λ={fila['tasa_entrada_ladrones']:<8} media {fila['prevalencia_media_pct']:5.2f} %  "
            f"final {fila['prevalencia_final_pct']:5.2f} %  aciertos {fila['aciertos_pct']:5.1f} %"
        )
    estado = "cumple la regla" if cumple else "NINGUNA CUMPLE: provisoria"
    print(f"\nElegida ({estado}): λ = {elegida}")
    if elegida in (resumen[0]["tasa_entrada_ladrones"], resumen[-1]["tasa_entrada_ladrones"]):
        print("Está en el borde de la grilla: ampliarla.")


def calcular_referencias(config: dict, parametros: dict, criterio, ajuste: list[int], elegida: float) -> list[dict]:
    """Corre azar, criterio, criterio_e0 y oráculo con la λ elegida en 10 pueblos de ajuste."""
    semilla_criterio = config["semillas"]["criterio"]
    elegidos = {**parametros, "tasa_entrada_ladrones": elegida}
    manifiesto = crear_manifiesto(elegidos, criterio, semilla_criterio, semillas_split(config))
    filas, _ = evaluar_politicas(
        fabrica_de_pueblos(manifiesto, "entrenamiento"), ajuste[:10], sin_estimador(referencias(manifiesto))
    )
    return filas


def mostrar_referencias(filas: list[dict]) -> None:
    pueblos = set()
    for fila in filas:
        pueblos.add(fila["semilla_pueblo"])
    columnas = ("prevalencia_media_pct", "prevalencia_final_pct", "robo_kwh_total", "aciertos_pct")
    politicas = []
    for fila in filas:
        if fila["politica"] not in politicas:
            politicas.append(fila["politica"])
    print(f"\nReferencias en {len(pueblos)} pueblos de ajuste (media):")
    for politica in politicas:
        partes = []
        for columna in columnas:
            valores = []
            for fila in filas:
                if fila["politica"] == politica:
                    valores.append(fila[columna])
            partes.append(f"{columna} {sum(valores) / len(valores):10.2f}")
        print(f"  {politica:<12} " + "  ".join(partes))


def calibrar_entrada_ladrones(args: argparse.Namespace) -> None:
    config = cargar_config(args.config)
    calibracion = config["calibracion_entrada"]
    variante = calibracion["variante"]
    parametros = parametros_pueblo(config, RAIZ, variante)
    criterio = config_criterio_de(config, variante)
    semilla_criterio = config["semillas"]["criterio"]
    ajuste = pueblos_de_ajuste(config, args.pueblos)

    corrida = crear_corrida("calibracion_entrada", config, semilla=semilla_criterio, raiz=RAIZ / "runs")
    print(f"Corrida: {corrida}")
    filas = calibrar_entrada(parametros, calibracion["tasas"], ajuste, criterio, semilla_criterio, args.procesos)
    guardar_metricas(corrida, filas)

    resumen = resumir_entrada(filas)
    elegida, cumple = elegir_tasa_entrada(resumen, calibracion["objetivo"], calibracion["tolerancia"])
    for fila in resumen:
        fila["elegida"] = fila["tasa_entrada_ladrones"] == elegida
    guardar_csv(corrida / "calibracion_entrada.csv", resumen)
    mostrar_entrada(resumen, elegida, cumple)

    referencias_filas = calcular_referencias(config, parametros, criterio, ajuste, elegida)
    guardar_csv(corrida / "referencias.csv", referencias_filas)
    mostrar_referencias(referencias_filas)
    if not args.sin_copia:
        carpeta = RAIZ / "outputs" / "results"
        carpeta.mkdir(parents=True, exist_ok=True)
        salida = calibracion.get("salida")
        nombres = ("calibracion_entrada.csv", "prevalencia_referencias.csv")
        if salida is not None:
            nombres = (f"{salida}.csv", f"{salida}_referencias.csv")
        (carpeta / nombres[0]).write_bytes((corrida / "calibracion_entrada.csv").read_bytes())
        (carpeta / nombres[1]).write_bytes((corrida / "referencias.csv").read_bytes())
        print(f"Tablas copiadas a outputs/results/: {nombres[0]} y {nombres[1]}")


def mostrar_barrido(resumen: list[dict]) -> None:
    """Imprime por nivel y política las métricas de aciertos y denuncias (medias entre pueblos)."""
    columnas = (
        ("aciertos_pct_media", "aciertos"), ("pct_visitas_denunciadas_media", "% a denunciadas"),
        ("denuncias_por_mil_semana_media", "denuncias/mil/sem"), ("pct_denuncias_con_robo_media", "P(roba|den)"),
        ("prevalencia_media_pct_media", "prev. media"), ("prevalencia_final_pct_media", "prev. final"),
        ("robo_kwh_total_media", "kWh robados"), ("infractores_distintos_media", "infractores"),
        ("pct_hallazgos_conexion_directa_media", "% colgados"),
    )
    nivel_anterior = None
    for fila in resumen:
        if fila["nivel"] != nivel_anterior:
            print(f"\nNivel {fila['nivel']} (X supuesto = {fila['denuncias_por_mil_supuesto']} por mil por semana)")
            nivel_anterior = fila["nivel"]
        partes = []
        for clave, titulo in columnas:
            partes.append(f"{titulo} {fila[clave]:9.2f}")
        print(f"  {fila['politica']:<12} " + "  ".join(partes))


def barrer_denuncias(args: argparse.Namespace) -> None:
    config = cargar_config(args.config)
    barrido = config["barrido_denuncias"]
    variante = barrido["variante"]
    parametros = parametros_pueblo(config, RAIZ, variante)
    criterio = config_criterio_de(config, variante)
    semilla_criterio = config["semillas"]["criterio"]
    split = semillas_split(config)
    validacion = splits_efectivos({"splits": split})["validacion"]

    corrida = crear_corrida("barrido_denuncias", config, semilla=semilla_criterio, raiz=RAIZ / "runs")
    print(f"Corrida: {corrida}")
    inicio = time.perf_counter()
    filas, resumen = [], []
    for nivel, datos in barrido["niveles"].items():
        manifiesto = crear_manifiesto({**parametros, **datos["pueblo"]}, criterio, semilla_criterio, split)
        metricas, _ = evaluar_politicas(
            fabrica_de_pueblos(manifiesto, "validacion"), validacion,
            sin_estimador(referencias(manifiesto)), {"nivel": nivel},
        )
        filas.extend(metricas)
        for fila in resumir(metricas):
            resumen.append({"nivel": nivel, "denuncias_por_mil_supuesto": datos["denuncias_por_mil"], **fila})
    guardar_metricas(corrida, filas)
    guardar_csv(corrida / "barrido_denuncias.csv", resumen)
    mostrar_barrido(resumen)
    print(f"\n{time.perf_counter() - inicio:.0f} s")
    if not args.sin_copia:
        copia = RAIZ / "outputs" / "results" / "barrido_denuncias_validacion.csv"
        copia.parent.mkdir(parents=True, exist_ok=True)
        copia.write_bytes((corrida / "barrido_denuncias.csv").read_bytes())
        print(f"Tabla copiada a {copia.relative_to(RAIZ)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "historial.yaml"))
    parser.add_argument("--variantes", nargs="+", help="subconjunto de variantes (por defecto todas)")
    parser.add_argument("--sobrescribir", action="store_true", help="reemplazar variantes ya generadas")
    parser.add_argument("--procesos", type=int, default=8)
    parser.add_argument("--calibrar", action="store_true", help="calibrar el criterio en vez de generar el historial")
    parser.add_argument(
        "--calibrar-entrada", action="store_true",
        help="calibrar la tasa de entrada de ladrones (λ) con la regla de calibracion_entrada",
    )
    parser.add_argument(
        "--barrido-denuncias", action="store_true",
        help="correr las referencias en validación con cada nivel de barrido_denuncias",
    )
    parser.add_argument(
        "--pueblos", type=int, help="con --calibrar o --calibrar-entrada: solo los primeros n pueblos de ajuste"
    )
    parser.add_argument(
        "--sin-copia", action="store_true",
        help="con --calibrar, --calibrar-entrada o --barrido-denuncias: no copiar a outputs/results"
    )
    args = parser.parse_args(argv)

    if args.barrido_denuncias:
        barrer_denuncias(args)
    elif args.calibrar_entrada:
        calibrar_entrada_ladrones(args)
    elif args.calibrar:
        calibrar_criterio(args)
    else:
        generar_historial(parser, args)


if __name__ == "__main__":
    main()
