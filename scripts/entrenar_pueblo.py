"""Entrenamiento y evaluación de BC, DQN e IQL offline en el pueblo grande.

Uso:
    python scripts/entrenar_pueblo.py --config configs/pueblo_e005.yaml
    python scripts/entrenar_pueblo.py --pasos 1000 --semillas 0 --sin-copia      # prueba corta
    python scripts/entrenar_pueblo.py --dispositivo cuda --trabajos 3 --hilos 2  # GCP, una semilla por proceso
    python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --sin-copia     # evalúa sin entrenar
    python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --sin-revisita  # suma las variantes *_sin_revisita
    python scripts/entrenar_pueblo.py --config configs/<congelada>.yaml --split test   # test, una sola vez
    python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --split test    # solo corridas entrenadas con --split test

Por cada (método, semilla) entrena sobre los pueblos de ajuste (los primeros 40 del split `entrenamiento`
del manifiesto; los últimos 10 son la validación) con las features normalizadas (estadísticas solo de
esos pueblos). Con `pueblos_ajuste: N` usa solo los primeros N del ajuste. Guarda el checkpoint en
`modelos/` y después evalúa SIEMPRE desde el checkpoint, en vivo:
las referencias (azar, criterio, criterio sin azar, oráculo) y las políticas aprendidas (greedy y
muestreada de π; DQN solo greedy). Por defecto evalúa en los pueblos de validación (`--split validacion`).

El test se mira una sola vez: `--split test` exige todos los pueblos de ajuste y una config con
`congelada: true`, commiteada y sin cambios (su hash queda en `hash_config`). Una config congelada no se pisa
(`--historial`, `--pasos`, `--semillas`, `--pueblos-test`, `--sin-revisita`).

Deja `runs/<fecha>_pueblo_<variante>/` con config, normalizador.json, modelos/*.pt, entrenamiento.csv
(curvas y seg_por_paso), metricas.csv, valores.csv (E2: V y Q por paso contra el retorno real) y
resumen.csv, y copia el resumen a `outputs/results/pueblo_<variante>.csv` (con `_validacion` si el split
es validación). La config puede indicar un `nombre` para ambos destinos y usar `escala_recompensa: null`
para calcular la escala al entrenar (con los pueblos de ajuste).
`entrenamiento.truncar_final: true` trata el final del episodio como truncamiento (#59); por defecto es
terminal, como antes.
`entrenamiento.gamma_entre_semanas` y `gamma_dentro_semana` (null por defecto = el γ del historial) pisan el
γ del último paso de cada semana y el de los demás (#43).
`entrenamiento.cada_checkpoint: N` (null por defecto) guarda además un corte cada N pasos en
`checkpoints/<nombre>_s<semilla>_p<paso>.pt`; no cambia el modelo final. En test tiene que ser null.
`metodos.<m>.no_inspeccionar: true` (solo IQL, #60) entrena con las transiciones contrafácticas de no inspeccionar
y la cabeza de esa acción; una misma config puede traer el IQL con y sin ella. El corte de esas configs va por
`recompensa_total` o `recompensa_economica_total`: con saltos, los aciertos por inspección se inflan.
Cada método puede traer su propio `pasos` (pisa `entrenamiento.pasos`): así la config congelada para test
lleva el corte elegido en validación para cada método.
Con `--split validacion` y `checkpoints/`, evalúa todos los cortes en los mismos pueblos de validación y
escribe `cortes_metricas.csv`, `curva_validacion.csv` (resumen por paso) y `corte_validacion.csv`: por
política, el primer paso a `entrenamiento.corte.tolerancia` (0,5 puntos) o menos del máximo de
`corte.metrica` (`aciertos_pct`). Los cortes se evalúan sin estimador de valor. En test no se evalúan cortes.
"""

import argparse
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import yaml

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.datos import DatasetNormalizado, Normalizador  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    METRICA_CORTE, METRICAS_CORTE, TOLERANCIA_CORTE, elegir_corte, evaluar_politicas, fabrica_de_pueblos, politicas_de_modelo,
    referencias, resumir, resumir_por_paso, sin_estimador,
)
from robo_energia.historial import PUEBLOS_VALIDACION, DatasetHistorial, splits_efectivos  # noqa: E402
from robo_energia.metodos import (  # noqa: E402
    cargar_modelo, crear_metodo, guardar_modelo, resolver_dispositivo,
)
from robo_energia.metodos.comun import entrenar  # noqa: E402
from robo_energia.registro import (  # noqa: E402
    cargar_config, crear_corrida, fijar_determinismo, guardar_csv, guardar_metricas, revisar_protocolo,
)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(RAIZ / "configs" / "pueblo_e005.yaml"))
    parser.add_argument("--historial", help="carpeta del historial (pisa config.historial)")
    parser.add_argument("--pasos", type=int, help="pisa entrenamiento.pasos")
    parser.add_argument("--dispositivo", choices=["auto", "cpu", "mps", "cuda"], help="pisa dispositivo")
    parser.add_argument("--hilos", type=int, help="hilos de torch por proceso")
    parser.add_argument("--trabajos", type=int, help="procesos en paralelo (método × semilla)")
    parser.add_argument("--semillas", type=int, nargs="+", help="pisa semillas")
    parser.add_argument(
        "--split", choices=["validacion", "test"], default="validacion",
        help="pueblos donde se evalúa; test solo con una config congelada y commiteada",
    )
    parser.add_argument(
        "--pueblos-test", type=int, help="solo los primeros K pueblos del split evaluado (pruebas; no vale con test)",
    )
    parser.add_argument(
        "--sin-revisita", action="store_true",
        help="además evalúa cada política con la regla de no revisitar (pisa evaluacion.sin_revisita)",
    )
    parser.add_argument("--reevaluar", help="carpeta de una corrida: evalúa sus modelos/*.pt sin entrenar")
    parser.add_argument("--raiz-runs", default=str(RAIZ / "runs"))
    parser.add_argument("--sin-copia", action="store_true", help="no copiar a outputs/results")
    return parser


def entrenar_uno(tarea: dict) -> dict:
    """Entrena una (método, semilla) y guarda su checkpoint. Función de módulo: la usa el pool de procesos."""
    torch.set_num_threads(tarea["hilos"])
    nombre, semilla, dispositivo = tarea["nombre"], tarea["semilla"], tarea["dispositivo"]
    corrida = Path(tarea["corrida"])
    dataset = DatasetHistorial(
        tarea["historial"], "entrenamiento", tarea["recompensa"], semillas=tarea["semillas_ajuste"],
        escala_recompensa=tarea["escala_recompensa"], truncar_final=tarea["truncar_final"],
        gamma_entre_semanas=tarea["gamma_entre_semanas"], gamma_dentro_semana=tarea["gamma_dentro_semana"],
        contrafacticas=bool(tarea["params"].get("no_inspeccionar", False)),
    )
    normalizador = Normalizador.cargar(corrida / "normalizador.json")
    fijar_determinismo(semilla)
    metodo = crear_metodo(tarea["tipo"], tarea["params"], dataset.n_features, dispositivo)
    pasos = tarea["pasos"]
    cada_checkpoint = tarea["cada_checkpoint"]

    def guardar_corte(paso: int) -> None:
        guardar_modelo(
            corrida / "checkpoints" / f"{nombre}_s{semilla}_p{paso:06d}.pt", nombre=nombre, tipo=tarea["tipo"],
            params=tarea["params"], metodo=metodo, normalizador=normalizador,
            nombres_features=dataset.nombres_features, semilla=semilla, pasos=paso,
        )

    def mostrar(paso: int, fila: dict) -> None:
        detalle = []
        for clave, valor in fila.items():
            if clave != "paso":
                detalle.append(f"{clave} {valor:.4g}")
        print(f"[{nombre} s{semilla}] paso {paso}/{pasos}  {'  '.join(detalle)}", flush=True)

    inicio = time.perf_counter()
    historia = entrenar(
        metodo, DatasetNormalizado(dataset, normalizador), pasos, tarea["tam_lote"],
        torch.Generator().manual_seed(semilla), cada=tarea["cada"], al_registrar=mostrar,
        dispositivo=dispositivo, cada_checkpoint=cada_checkpoint or 0, al_checkpoint=guardar_corte,
    )
    seg_por_paso = (time.perf_counter() - inicio) / pasos
    print(f"[{nombre} s{semilla}] listo: {seg_por_paso * 1000:.1f} ms por paso", flush=True)
    ruta = corrida / "modelos" / f"{nombre}_s{semilla}.pt"
    guardar_modelo(
        ruta, nombre=nombre, tipo=tarea["tipo"], params=tarea["params"], metodo=metodo,
        normalizador=normalizador, nombres_features=dataset.nombres_features, semilla=semilla, pasos=pasos,
    )
    curvas = []
    for fila in historia:
        curvas.append({"metodo": nombre, "semilla": semilla, "seg_por_paso": seg_por_paso, **fila})
    return {"curvas": curvas, "ruta": str(ruta), "seg_por_paso": seg_por_paso}


def indice_de_memoria(nombres_features: list[str]) -> int:
    """Columna de la memoria de inspección; la regla de no revisitar la necesita."""
    if "inspeccion_sin_hallazgo_reciente" not in nombres_features:
        raise ValueError("El historial no tiene la memoria de inspección; --sin-revisita no aplica.")
    return list(nombres_features).index("inspeccion_sin_hallazgo_reciente")


def mostrar_resumen(resumen: list[dict], n_pueblos: int, split: str) -> None:
    print(f"\nEvaluación en {n_pueblos} pueblos de {split} (media ± desvío entre semillas):")
    for fila in resumen:
        print(
            f"  {fila['politica']:<18} aciertos {fila['aciertos_pct_media']:5.1f} ± {fila['aciertos_pct_desvio_semillas']:4.1f} %"
            f"   retorno {fila['retorno_media']:6.2f} ± {fila['retorno_desvio_semillas']:4.2f}"
            f"   infractores {fila['infractores_distintos_media']:5.1f}"
        )


def semillas_de_evaluacion(config: dict, split: str, pueblos_limite: int | None) -> list[int]:
    """Semillas de los pueblos del `split`, recortadas a los primeros K si hay un límite."""
    semillas = config["splits_efectivos"][split]
    pueblos_limite = pueblos_limite or config.get("evaluacion", {}).get("pueblos_test")
    if pueblos_limite:
        semillas = semillas[:pueblos_limite]
    return semillas


def evaluar_corrida(
    corrida: Path, config: dict, manifiesto: dict, split: str, pueblos_limite: int | None,
    sin_revisita: bool = False,
) -> list[dict]:
    """Evalúa las referencias (una vez) y cada `modelos/*.pt` en los pueblos del `split`."""
    crear = fabrica_de_pueblos(manifiesto, split)
    semillas = semillas_de_evaluacion(config, split, pueblos_limite)
    modos = config.get("evaluacion", {}).get("modos", ["greedy", "muestreada"])
    sin_revisita = sin_revisita or config.get("evaluacion", {}).get("sin_revisita", False)

    metricas, _ = evaluar_politicas(crear, semillas, sin_estimador(referencias(manifiesto)))
    valores: list[dict] = []
    for ruta in sorted((corrida / "modelos").glob("*.pt")):
        metodo, normalizador, meta = cargar_modelo(ruta, "cpu", nombres_features=manifiesto["features"])
        indice_memoria = None
        if sin_revisita:
            indice_memoria = indice_de_memoria(meta["nombres_features"])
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
    guardar_csv(corrida / "valores.csv", valores)
    resumen = resumir(metricas)
    guardar_csv(corrida / "resumen.csv", resumen)
    mostrar_resumen(resumen, len(semillas), split)
    return resumen


def evaluar_corte(tarea: dict) -> list[dict]:
    """Evalúa un checkpoint en los pueblos de validación, sin estimador de valor. Lo usa el pool de procesos."""
    torch.set_num_threads(tarea["hilos"])
    manifiesto = tarea["manifiesto"]
    metodo, normalizador, meta = cargar_modelo(Path(tarea["ruta"]), "cpu", nombres_features=manifiesto["features"])
    indice_memoria = None
    if tarea["sin_revisita"]:
        indice_memoria = indice_de_memoria(meta["nombres_features"])
    con_estimador = politicas_de_modelo(
        meta["nombre"], meta["tipo"], metodo, normalizador, meta["semilla"], tarea["modos"], indice_memoria
    )
    politicas = {}
    for nombre, (fabrica, _) in con_estimador.items():
        politicas[nombre] = (fabrica, None)
    metricas, _ = evaluar_politicas(
        fabrica_de_pueblos(manifiesto, "validacion"), tarea["semillas"], politicas,
        {"semilla_modelo": meta["semilla"], "metodo": meta["nombre"], "paso": meta["pasos"]},
    )
    return metricas


def evaluar_cortes(
    corrida: Path, config: dict, manifiesto: dict, semillas: list[int], sin_revisita: bool = False,
) -> list[dict]:
    """Evalúa todos los `checkpoints/*.pt` en validación y escribe la curva y el corte elegido (#61)."""
    rutas = sorted((corrida / "checkpoints").glob("*.pt"))
    if not rutas:
        return []
    evaluacion = config.get("evaluacion", {})
    tareas = []
    for ruta in rutas:
        tareas.append({
            "ruta": str(ruta), "hilos": config["hilos"], "modos": evaluacion.get("modos", ["greedy", "muestreada"]),
            "semillas": semillas, "manifiesto": manifiesto,
            "sin_revisita": sin_revisita or evaluacion.get("sin_revisita", False),
        })
    metricas = []
    for filas in correr_tareas(evaluar_corte, tareas, config.get("trabajos", 1)):
        metricas.extend(filas)
    corte = config["entrenamiento"].get("corte") or {}
    curva = resumir_por_paso(metricas)
    cortes = elegir_corte(curva, corte.get("metrica", METRICA_CORTE), corte.get("tolerancia", TOLERANCIA_CORTE))
    guardar_csv(corrida / "cortes_metricas.csv", metricas)
    guardar_csv(corrida / "curva_validacion.csv", curva)
    guardar_csv(corrida / "corte_validacion.csv", cortes)
    print("\nCorte elegido en validación (primer paso a la tolerancia del máximo):")
    for fila in cortes:
        print(
            f"  {fila['politica']:<18} paso {fila['paso_elegido']:>7} ({fila['valor_elegido']:.2f})"
            f"   máximo en {fila['paso_maximo']} ({fila['valor_maximo']:.2f})"
        )
    return cortes


def aplicar_opciones(config: dict, args: argparse.Namespace) -> None:
    """Pisa la config con las opciones de la línea de comandos."""
    if args.historial:
        config["historial"] = args.historial
    if args.pasos:
        config["entrenamiento"]["pasos"] = args.pasos
        for params in config["metodos"].values():
            if "pasos" in params:
                params["pasos"] = args.pasos
    for clave in ("dispositivo", "hilos", "trabajos", "semillas"):
        if getattr(args, clave):
            config[clave] = getattr(args, clave)


def validar_corte(corte) -> None:
    """`entrenamiento.corte` es null o {metrica, tolerancia}: se revisa antes de entrenar, no al evaluar."""
    if corte is None:
        return
    if not isinstance(corte, dict):
        raise ValueError("entrenamiento.corte debe ser null o un mapa con metrica y tolerancia.")
    metrica = corte.get("metrica", METRICA_CORTE)
    tolerancia = corte.get("tolerancia", TOLERANCIA_CORTE)
    if metrica not in METRICAS_CORTE:
        raise ValueError(f"entrenamiento.corte.metrica debe ser una de {METRICAS_CORTE}.")
    if isinstance(tolerancia, bool) or not isinstance(tolerancia, (int, float)) or tolerancia < 0:
        raise ValueError("entrenamiento.corte.tolerancia debe ser un número mayor o igual que 0.")


def armar_tareas(config: dict, historial: Path, corrida: Path, dispositivo: str) -> list[dict]:
    """Una tarea de entrenamiento por (semilla, método), sobre los pueblos de ajuste."""
    ent = config["entrenamiento"]
    truncar_final = ent.get("truncar_final", False)
    if not isinstance(truncar_final, bool):
        raise ValueError("entrenamiento.truncar_final debe ser booleano.")
    cada_checkpoint = ent.get("cada_checkpoint")
    if cada_checkpoint is not None and (
        isinstance(cada_checkpoint, bool) or not isinstance(cada_checkpoint, int) or cada_checkpoint <= 0
    ):
        raise ValueError("entrenamiento.cada_checkpoint debe ser null o un entero positivo.")
    validar_corte(ent.get("corte"))
    tareas = []
    for semilla in config["semillas"]:
        for nombre, params_config in config["metodos"].items():
            pasos = ent["pasos"]
            params = {}
            for clave, valor in params_config.items():
                if clave == "pasos":
                    pasos = valor
                else:
                    params[clave] = valor
            if isinstance(pasos, bool) or not isinstance(pasos, int) or pasos <= 0:
                raise ValueError(f"Los pasos de {nombre} deben ser un entero positivo.")
            if params.get("no_inspeccionar") and params["tipo"] != "iql":
                raise ValueError(f"{nombre}: no_inspeccionar solo vale para IQL (#60).")
            tareas.append({
                "nombre": nombre, "tipo": params["tipo"], "params": params, "semilla": int(semilla),
                "historial": str(historial), "recompensa": config["recompensa"], "corrida": str(corrida),
                "escala_recompensa": config["escala_recompensa"],
                "semillas_ajuste": config["splits_efectivos"]["entrenamiento"],
                "truncar_final": truncar_final,
                "cada_checkpoint": cada_checkpoint,
                "gamma_entre_semanas": ent.get("gamma_entre_semanas"),
                "gamma_dentro_semana": ent.get("gamma_dentro_semana"),
                "pasos": pasos, "tam_lote": ent["tam_lote"], "cada": ent["cada"],
                "dispositivo": dispositivo, "hilos": config["hilos"],
            })
    return tareas


def correr_tareas(funcion, tareas: list[dict], trabajos: int) -> list:
    """Corre `funcion` sobre las tareas de a una, o en `trabajos` procesos en paralelo."""
    if trabajos == 1:
        resultados = []
        for tarea in tareas:
            resultados.append(funcion(tarea))
        return resultados
    contexto = multiprocessing.get_context("spawn")  # necesario con CUDA y en macOS
    with ProcessPoolExecutor(trabajos, mp_context=contexto) as pool:
        return list(pool.map(funcion, tareas))


def evaluar_todo(corrida: Path, config: dict, manifiesto: dict, args: argparse.Namespace) -> None:
    """Evalúa los modelos finales y, en validación, también los cortes intermedios si los hay."""
    evaluar_corrida(corrida, config, manifiesto, args.split, args.pueblos_test, args.sin_revisita)
    if args.split == "validacion":
        semillas = semillas_de_evaluacion(config, "validacion", args.pueblos_test)
        evaluar_cortes(corrida, config, manifiesto, semillas, args.sin_revisita)


def opciones_que_pisan(args: argparse.Namespace) -> list[str]:
    """Opciones de la línea de comandos que cambian lo que dice la config (dispositivo e hilos no)."""
    pisadas = []
    for nombre in ("historial", "pasos", "semillas", "pueblos_test", "sin_revisita"):
        valor = getattr(args, nombre)
        if valor is not None and valor is not False:
            pisadas.append(nombre)
    return pisadas


def validar_protocolo(parser: argparse.ArgumentParser, args: argparse.Namespace, config: dict) -> None:
    """Aplica `revisar_protocolo`; al reevaluar no se verifica el archivo de config sino la corrida."""
    ruta_config = None if args.reevaluar else args.config
    try:
        revisar_protocolo(config, ruta_config, args.split, opciones_que_pisan(args))
    except ValueError as error:
        parser.error(str(error))


def main(argv: list[str] | None = None) -> Path:
    parser = construir_parser()
    args = parser.parse_args(argv)
    config = cargar_config(Path(args.reevaluar) / "config.yaml" if args.reevaluar else args.config)
    validar_protocolo(parser, args, config)
    aplicar_opciones(config, args)
    historial = RAIZ / config["historial"]  # una ruta absoluta se respeta tal cual
    manifiesto = yaml.safe_load((historial / "manifiesto.yaml").read_text(encoding="utf-8"))
    registrado = config.get("evaluacion", {}).get("split")
    if args.reevaluar and registrado is not None and registrado != args.split:
        parser.error(f"La corrida se evaluó en {registrado}: reevaluala con --split {registrado}.")
    config.setdefault("evaluacion", {})["split"] = args.split

    if args.reevaluar:
        if "splits_efectivos" not in config:
            parser.error("Corrida vieja: entrenó con los 50 pueblos, su validación no vale.")
        corrida = Path(args.reevaluar)
        evaluar_todo(corrida, config, manifiesto, args)
        return corrida

    try:
        splits = splits_efectivos(
            manifiesto, config.get("pueblos_validacion", PUEBLOS_VALIDACION), pueblos_ajuste=config.get("pueblos_ajuste"),
        )
    except ValueError as error:
        parser.error(str(error))
    config["splits_efectivos"] = splits

    dispositivo = resolver_dispositivo(config.get("dispositivo", "auto"))
    dataset = DatasetHistorial(
        historial, "entrenamiento", config["recompensa"], semillas=splits["entrenamiento"],
        escala_recompensa=config.get("escala_recompensa", 1.0),
    )
    config["escala_recompensa"] = dataset.escala_recompensa
    nombre_corrida = config.get("nombre", f"pueblo_{historial.name}")

    corrida = crear_corrida(
        nombre_corrida, {**config, "dispositivo_efectivo": dispositivo},
        semilla=config["semillas"][0], raiz=args.raiz_runs, dispositivo=dispositivo,
    )
    print(f"Corrida: {corrida}  dispositivo: {dispositivo}", flush=True)
    print(f"Recompensa: {config['recompensa']}  escala: {dataset.escala_recompensa:.10g}", flush=True)

    normalizador = Normalizador.ajustar(dataset.matriz_features(), dataset.nombres_features, config["normalizacion"])
    normalizador.guardar(corrida / "normalizador.json")
    del dataset

    tareas = armar_tareas(config, historial, corrida, dispositivo)
    resultados = correr_tareas(entrenar_uno, tareas, config.get("trabajos", 1))
    curvas = []
    for resultado in resultados:
        curvas.extend(resultado["curvas"])
    guardar_csv(corrida / "entrenamiento.csv", curvas)

    evaluar_todo(corrida, config, manifiesto, args)
    if not args.sin_copia:
        sufijo = "_validacion" if args.split == "validacion" else ""
        destino = RAIZ / "outputs" / "results" / f"{nombre_corrida}{sufijo}.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(corrida / "resumen.csv", destino)
        print(f"Resumen copiado a {destino.relative_to(RAIZ)}")
        for archivo in ("curva_validacion", "corte_validacion"):
            if (corrida / f"{archivo}.csv").exists():
                shutil.copy(corrida / f"{archivo}.csv", destino.parent / f"{nombre_corrida}_{archivo}.csv")
    return corrida


if __name__ == "__main__":
    main()
