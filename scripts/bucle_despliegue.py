"""Simula el despliegue y reentrenamiento por rondas (#47), solo en validación."""

import argparse
import multiprocessing
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from entrenar_pueblo import armar_tareas, entrenar_uno, indice_de_memoria  # noqa: E402
from robo_energia.datos import Normalizador, PoliticaNormalizada  # noqa: E402
from robo_energia.evaluacion import evaluar_politicas, fabrica_de_pueblos, referencias  # noqa: E402
from robo_energia.historial import (  # noqa: E402
    ConfigCriterio, DatasetHistorial, PoliticaConExploracion, cargar_pueblo, generar_pueblo,
    generar_pueblo_con_politica, grupo_hogares_de_split, guardar_manifiesto, guardar_pueblo,
    semillas_split, splits_efectivos,
)
from robo_energia.metodos import cargar_modelo, resolver_dispositivo  # noqa: E402
from robo_energia.metodos.clasificador import PoliticaTopK, armar_dataset, entrenar_clasificador  # noqa: E402
from robo_energia.metodos.comun import PoliticaSinRevisita  # noqa: E402
from robo_energia.ope import LogitCondicional  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, guardar_csv  # noqa: E402

CRITERIO = "criterio_e0"
METRICAS = ("aciertos_pct", "infractores_distintos", "recompensa_economica_total", "cobertura")
MODOS = {"iql": "argmax_q_sin_revisita", "gbm": "prob_sin_revisita"}


@dataclass(frozen=True)
class Brazo:
    estrategia: str
    epsilon: float
    control: str
    semilla: int

    @property
    def carpeta(self) -> str:
        return f"{self.estrategia}_{self.control}_e{self.epsilon:g}_s{self.semilla}"


def semillas_nuevas(config, manifiesto):
    """Reserva los mismos pueblos nuevos para todos los brazos, separados por ronda."""
    ocupadas = {s for semillas in manifiesto["splits"].values() for s in semillas}
    for ruta in sorted((RAIZ / "configs").glob("historial*.yaml")):
        for semillas in semillas_split(cargar_config(ruta)).values():
            ocupadas.update(semillas)
    nuevas = []
    inicio = config["inicio_semillas_nuevas"]
    cantidad = config["pueblos_por_ronda"]
    for ronda in range(config["rondas"]):
        semillas = list(range(inicio + ronda * cantidad, inicio + (ronda + 1) * cantidad))
        if ocupadas.intersection(semillas):
            raise ValueError("Las semillas nuevas se cruzan con un split existente.")
        nuevas.append(semillas)
    return nuevas


def archivos_historial(destino, base, semillas, manifiesto):
    """Comparte los episodios ya generados mediante enlaces y registra el split de ajuste local."""
    carpeta = destino / "entrenamiento"
    carpeta.mkdir(parents=True, exist_ok=True)
    for s in semillas:
        nombre = f"pueblo_{s}.npz"
        (carpeta / nombre).symlink_to(base / "entrenamiento" / nombre)
    guardar_manifiesto(destino, {**manifiesto, "splits": {"entrenamiento": semillas}})


def entrenar(tarea):
    config, estrategia, semilla, historial, semillas, destino = tarea
    with threadpool_limits(limits=config["hilos"]):
        if estrategia == "iql":
            cfg = config["iql"]
            dataset = DatasetHistorial(historial, semillas=semillas, recompensa=cfg["recompensa"])
            normalizador = Normalizador.ajustar(
                dataset.matriz_features(), dataset.nombres_features, cfg["normalizacion"],
            )
            del dataset
            destino.mkdir(parents=True, exist_ok=True)
            normalizador.guardar(destino / "normalizador.json")
            (tarea_iql,) = armar_tareas(
                {**cfg, "semillas": [semilla], "hilos": config["hilos"], "escala_recompensa": 1.0,
                 "splits_efectivos": {"entrenamiento": semillas}},
                historial, destino, config["dispositivo"],
            )
            return Path(entrenar_uno(tarea_iql)["ruta"])

        cfg = config["gbm"]
        dataset = armar_dataset(historial, "entrenamiento", semillas)
        normalizador = Normalizador.ajustar(dataset.features, dataset.nombres_features, cfg["normalizacion"])
        modelo = entrenar_clasificador("gbm", dataset, cfg["clasificadores"]["gbm"], semilla, normalizador)
        politica = PoliticaTopK(modelo, indices_ocultos=normalizador.indices_ocultos)
        destino.mkdir(parents=True, exist_ok=True)
        ruta = destino / "gbm.joblib"
        joblib.dump(politica, ruta)
        return ruta


def fabrica_politica(estrategia, ruta, nombres, dispositivo):
    """Las políticas argmax y top-k desempatan por índice para registrar propensiones exactas."""
    memoria = indice_de_memoria(nombres)
    if estrategia == "iql":
        metodo, normalizador, _ = cargar_modelo(ruta, dispositivo, nombres)
        return lambda pueblo, semilla: PoliticaSinRevisita(
            PoliticaNormalizada(metodo.politica_q(), normalizador), memoria,
        )
    politica = joblib.load(ruta)
    # PoliticaTopK.probabilidades puntúa hallazgos. La regla externa expone solo elegir().
    return lambda pueblo, semilla: PoliticaSinRevisita(politica, memoria)


def recolectar(tarea):
    config, brazo, modelo, destino, semillas, manifiesto = tarea
    with threadpool_limits(limits=config["hilos"]):
        torch.set_num_threads(config["hilos"])
        if brazo is None:
            criterio = ConfigCriterio(**manifiesto["criterio"])
            grupo = grupo_hogares_de_split(manifiesto["grupo_hogares"], "entrenamiento")
            for s in semillas:
                guardar_pueblo(destino / f"pueblo_{s}.npz", generar_pueblo(
                    manifiesto["parametros"], criterio, s, manifiesto["semilla_criterio"],
                    grupo, fuente_consumos=manifiesto["fuente_consumos"],
                ))
            return

        pueblo = fabrica_de_pueblos(manifiesto, "entrenamiento")()
        fabrica = fabrica_politica(brazo.estrategia, modelo, manifiesto["features"], config["dispositivo"])
        for s in semillas:
            guardar_pueblo(destino / f"pueblo_{s}.npz", generar_pueblo_con_politica(
                pueblo, fabrica, s, epsilon=brazo.epsilon, semilla_mezcla=config["semilla_mezcla"],
            ))


def ajustar_cobertura(tarea):
    config, historial, semillas, manifiesto = tarea
    semanas = manifiesto["semanas"]
    estratos = np.array_split(np.arange(semanas), min(semanas, config["cobertura"]["semanas_por_pueblo"]))
    n_features = len(manifiesto["features"])
    fotos = np.empty((len(semillas) * len(estratos), manifiesto["n_casas"], n_features))
    acciones = []
    for i, s in enumerate(semillas):
        pueblo = cargar_pueblo(historial / "entrenamiento" / f"pueblo_{s}.npz")
        rng = np.random.default_rng([config["semilla_mezcla"], s, 1])
        elegidas = [rng.choice(estrato) for estrato in estratos]
        fotos[i * len(estratos):(i + 1) * len(estratos)] = pueblo["fotos"].transpose(1, 2, 0)[elegidas]
        acciones.append(pueblo["accion"].reshape(semanas, -1)[elegidas])
    with threadpool_limits(limits=config["hilos"]):
        escala = fotos.reshape(-1, n_features)[::32].std(axis=0)
        escala[escala == 0] = 1
        fotos /= escala
        columnas = tuple(i for i, nombre in enumerate(manifiesto["features"]) if nombre != "visitada_esta_semana")
        modelo = LogitCondicional.ajustar(fotos, np.concatenate(acciones), epsilon=None, columnas=columnas)
    return LogitCondicional(modelo.coeficientes / escala, modelo.epsilon)


class PoliticaConCobertura:
    """Cuenta las acciones de la política que pasan el umbral en sus estados en vivo."""

    def __init__(self, politica, propension, umbral):
        self.politica = politica
        self.propension = propension
        self.umbral = umbral
        self.cubiertas = 0
        self.decisiones = 0

    def elegir(self, obs):
        accion = self.politica.elegir(obs)
        prob = self.propension.probabilidades(obs.features, obs.disponibles)[accion]
        self.cubiertas += int(prob > self.umbral)
        self.decisiones += 1
        return accion


def evaluar(tarea):
    config, estrategia, ruta, epsilons, propension, manifiesto, validacion = tarea
    episodios = {}

    def con_cobertura(nombre, fabrica):
        def crear(pueblo, semilla):
            politica = PoliticaConCobertura(fabrica(pueblo, semilla), propension, config["cobertura"]["umbral"])
            episodios[nombre, semilla] = politica
            return politica
        return crear

    with threadpool_limits(limits=config["hilos"]):
        torch.set_num_threads(config["hilos"])
        if estrategia == CRITERIO:
            politicas = {CRITERIO: referencias(manifiesto)[CRITERIO]}
        else:
            fabrica = fabrica_politica(estrategia, ruta, manifiesto["features"], config["dispositivo"])

            def con_epsilon(pueblo, semilla, epsilon):
                rng = np.random.default_rng([config["semilla_mezcla"], semilla])
                return PoliticaConExploracion(fabrica(pueblo, semilla), epsilon, rng)

            politicas = {e: (lambda pueblo, s, e=e: con_epsilon(pueblo, s, e)) for e in epsilons}
        filas, _ = evaluar_politicas(
            fabrica_de_pueblos(manifiesto, "validacion"), validacion,
            {nombre: (con_cobertura(nombre, f), None) for nombre, f in politicas.items()},
        )
    salida = defaultdict(dict)
    for fila in filas:
        e, s = fila["politica"], fila["semilla_pueblo"]
        politica = episodios[e, s]
        salida[e][s] = {
            **{m: fila[m] for m in METRICAS if m != "cobertura"},
            "cobertura": politica.cubiertas / politica.decisiones,
        }
    return dict(salida)


def filas_de_ronda(ronda, brazos, resultados, base, criterio, tamanos):
    filas = []
    for brazo in brazos:
        inicial = base[brazo.estrategia, brazo.semilla][brazo.epsilon]
        for pueblo, metricas in resultados[brazo].items():
            filas.append({
                "ronda": ronda, "estrategia": brazo.estrategia, "epsilon": brazo.epsilon,
                "control": brazo.control, "semilla_modelo": brazo.semilla, "semilla_pueblo": pueblo,
                "split": "validacion", "pueblos_historial": tamanos[brazo], **metricas,
                **{f"delta_{m}_criterio_e0": metricas[m] - criterio[pueblo][m] for m in METRICAS},
                **{f"delta_{m}_ronda_0": metricas[m] - inicial[pueblo][m] for m in METRICAS},
            })
    return filas


def guardar_salidas(filas, criterio, salida, figura, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    salida.parent.mkdir(parents=True, exist_ok=True)
    figura.parent.mkdir(parents=True, exist_ok=True)
    guardar_csv(salida, filas)
    grupos = defaultdict(list)
    for fila in filas:
        grupos[fila["estrategia"], fila["epsilon"], fila["control"], fila["ronda"]].append(fila)
    acierto_criterio = float(np.mean([f["aciertos_pct"] for f in criterio.values()]))
    lineas = [
        "# Despliegue simulado por rondas (#47)", "",
        f"Evaluación en validación. El criterio sin azar promedió {acierto_criterio:.2f} % de aciertos.",
        "Cada celda promedia pueblos y semillas de modelo. Las diferencias de aciertos son pareadas por pueblo.",
        f"Cobertura estimada con un logit condicional ajustado sobre hasta {config['cobertura']['semanas_por_pueblo']}"
        f" semanas por pueblo del historial acumulado (propensión > {config['cobertura']['umbral']:g}).",
        "Las referencias para las diferencias de cobertura en el CSV usan el historial inicial.", "",
        "| Ronda | Estrategia | ε política | Control | Aciertos % | Δ criterio (pp) | Δ ronda 0 (pp) |"
        " Infractores distintos | Neto (ARS) | Cobertura % |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    series = defaultdict(list)
    for (estrategia, epsilon, control, ronda), grupo in sorted(grupos.items(), key=lambda par: (par[0][-1], par[0][:-1])):
        columnas = (*METRICAS, "delta_aciertos_pct_criterio_e0", "delta_aciertos_pct_ronda_0")
        acierto, infractores, neto, cobertura, delta_criterio, delta_inicial = [
            np.mean([fila[m] for fila in grupo]) for m in columnas
        ]
        series[estrategia, epsilon, control].append((ronda, acierto, delta_criterio))
        lineas.append(
            f"| {ronda} | {estrategia} | {epsilon:g} | {control} | {acierto:.2f} | {delta_criterio:+.2f} |"
            f" {delta_inicial:+.2f} | {infractores:.2f} | {neto:,.0f} | {100 * cobertura:.2f} |"
        )
    lineas.extend(["", "## Primera ronda con menos aciertos que el criterio", ""])
    fig, ax = plt.subplots(figsize=(9, 5))
    for (estrategia, epsilon, control), serie in series.items():
        etiqueta = f"{estrategia}, ε = {epsilon:g}"
        if control != "propio":
            etiqueta += f" ({control})"
        ronda = next((r for r, _, delta in serie if delta < 0), None)
        cae = f"ronda {ronda}" if ronda is not None else "no cae en las rondas evaluadas"
        lineas.append(f"- {etiqueta} — {cae}.")
        ax.plot([r for r, _, _ in serie], [a for _, a, _ in serie],
                "-" if control == "propio" else ":", marker="o", label=etiqueta)
    ax.axhline(acierto_criterio, color="0.35", linestyle="--", label=CRITERIO)
    ax.set(xlabel="Ronda", ylabel="Aciertos (%)", xticks=range(config["rondas"] + 1))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figura, dpi=160)
    plt.close(fig)
    salida.with_suffix(".md").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def correr(config, salida, figura, raiz_runs):
    inicio = time.perf_counter()
    historial = RAIZ / config["historial"]
    manifiesto = cargar_config(historial / "manifiesto.yaml")
    splits = splits_efectivos(manifiesto, pueblos_ajuste=config.get("pueblos_ajuste"))
    ajuste, validacion = splits["entrenamiento"], splits["validacion"]
    if len(validacion) != 10 or set(ajuste + validacion).intersection(splits["test"]):
        raise ValueError("Hacen falta diez pueblos de validación separados del test.")
    nuevas = semillas_nuevas(config, manifiesto)
    config["dispositivo"] = resolver_dispositivo(config["dispositivo"])
    iql = cargar_config(RAIZ / config["config_iql"])
    config["iql"] = {
        "recompensa": iql["recompensa"], "normalizacion": iql["normalizacion"],
        "metodos": {"iql": {**iql["metodos"]["iql"], "pasos": config["pasos"]}},
        "entrenamiento": {**iql["entrenamiento"], "pasos": config["pasos"], "cada_checkpoint": None, "corte": None},
    }
    config["gbm"] = cargar_config(RAIZ / config["config_gbm"])
    corrida = crear_corrida(
        "bucle_despliegue", {**config, "splits_efectivos": splits, "semillas_por_ronda": nuevas},
        config["semillas"][0], raiz=raiz_runs, dispositivo=config["dispositivo"],
    )
    print(f"Corrida: {corrida}", flush=True)

    bases = [(estrategia, s) for estrategia in config["estrategias"] for s in config["semillas"]]
    propios = [Brazo(e, eps, "propio", s) for e, s in bases for eps in config["epsilons"]]
    produccion = [Brazo(e, 0.0, "produccion", s) for e, s in bases]
    congelados = [Brazo(e, 0.0, "congelado", s) for e, s in bases]
    brazos = propios + produccion + congelados
    historiales = {b: corrida / "historiales" / b.carpeta for b in propios}
    hist_prod = corrida / "historiales" / "produccion"
    for destino in (*historiales.values(), hist_prod):
        archivos_historial(destino, historial, ajuste, manifiesto)

    ronda = 0
    tiempos = []
    trabajos = config["trabajos"]
    contexto = multiprocessing.get_context("spawn")
    with (ProcessPoolExecutor(trabajos, mp_context=contexto) if trabajos > 1 else nullcontext()) as pool:
        def etapa(nombre, funcion, tareas):
            comienzo = time.perf_counter()
            resultados = list(map(funcion, tareas) if pool is None else pool.map(funcion, tareas))
            segundos = time.perf_counter() - comienzo
            tiempos.append({"ronda": ronda, "etapa": nombre, "segundos": segundos})
            print(f"Ronda {ronda} · {nombre}: {segundos:.2f} s", flush=True)
            return resultados

        modelos = etapa("entrenamiento", entrenar, [
            (config, e, s, historial, ajuste, corrida / "ronda_0" / f"{e}_s{s}")
            for e, s in bases
        ])
        (prop,) = etapa("cobertura", ajustar_cobertura, [(config, historial, ajuste, manifiesto)])
        epsilons = sorted({0.0, *config["epsilons"]})
        *iniciales, referencia = etapa("validación", evaluar, [
            (config, e, ruta, epsilons, prop, manifiesto, validacion)
            for (e, _), ruta in zip(bases, modelos)
        ] + [(config, CRITERIO, None, (), prop, manifiesto, validacion)])
        base = dict(zip(bases, iniciales))
        criterio = referencia[CRITERIO]
        vigentes = dict(zip(bases, modelos))
        modelos_propios = {b: vigentes[b.estrategia, b.semilla] for b in propios}
        resultados = {b: base[b.estrategia, b.semilla][b.epsilon] for b in brazos}
        tamanos = dict.fromkeys(brazos, len(ajuste))
        filas = filas_de_ronda(0, brazos, resultados, base, criterio, tamanos)

        acumuladas = list(ajuste)
        for ronda, semillas in enumerate(nuevas, 1):
            etapa("recolección criterio", recolectar, [
                (config, None, None, hist_prod / "entrenamiento", [s], manifiesto) for s in semillas
            ])
            etapa("recolección propia", recolectar, [
                (config, b, modelos_propios[b], historiales[b] / "entrenamiento", semillas, manifiesto)
                for b in propios
            ])
            acumuladas.extend(semillas)
            entrenados = propios + produccion
            carpetas = [historiales.get(b, hist_prod) for b in entrenados]
            carpetas_unicas = list(dict.fromkeys(carpetas))
            for carpeta in carpetas_unicas:
                guardar_manifiesto(carpeta, {**manifiesto, "splits": {"entrenamiento": acumuladas}})
            modelos = etapa("entrenamiento", entrenar, [
                (config, b.estrategia, b.semilla, carpeta, acumuladas, corrida / f"ronda_{ronda}" / b.carpeta)
                for b, carpeta in zip(entrenados, carpetas)
            ])
            modelos_propios = dict(zip(propios, modelos[:len(propios)]))
            ajustes = etapa("cobertura", ajustar_cobertura, [
                (config, carpeta, acumuladas, manifiesto) for carpeta in carpetas_unicas
            ])
            propensiones = dict(zip(carpetas_unicas, ajustes))
            evaluados = etapa("validación", evaluar, [
                (config, b.estrategia, ruta, [b.epsilon], propensiones[carpeta], manifiesto, validacion)
                for b, ruta, carpeta in zip(entrenados, modelos, carpetas)
            ])
            for b, evaluado in zip(entrenados, evaluados):
                resultados[b] = evaluado[b.epsilon]
                tamanos[b] = len(acumuladas)
            filas.extend(filas_de_ronda(ronda, brazos, resultados, base, criterio, tamanos))

    guardar_salidas(filas, criterio, salida, figura, config)
    total = time.perf_counter() - inicio
    tiempos.append({"ronda": "", "etapa": "total", "segundos": total})
    guardar_csv(corrida / "tiempos.csv", tiempos)
    print(f"{len(filas)} filas en {salida}. Total: {total:.2f} s", flush=True)
    return corrida


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RAIZ / "configs" / "bucle_despliegue.yaml")
    parser.add_argument("--historial", type=Path)
    parser.add_argument("--split", choices=("validacion", "test"))
    for nombre in ("rondas", "pueblos-por-ronda", "pueblos-ajuste", "pasos", "trabajos", "hilos"):
        parser.add_argument(f"--{nombre}", type=int)
    parser.add_argument("--dispositivo", choices=("cpu", "cuda", "mps", "auto"))
    parser.add_argument("--semillas", type=int, nargs="+")
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "results" / "bucle_despliegue.csv")
    parser.add_argument("--figura", type=Path, default=RAIZ / "outputs" / "figures" / "bucle_despliegue.png")
    parser.add_argument("--raiz-runs", type=Path, default=RAIZ / "runs")
    args = parser.parse_args(argv)
    config = cargar_config(args.config)
    if args.split == "test" or config.get("split", "validacion") != "validacion":
        parser.error("El bucle se evalúa solo en validación (#62).")
    for nombre in ("rondas", "pueblos_por_ronda", "pueblos_ajuste", "pasos", "trabajos", "hilos",
                   "dispositivo", "semillas", "historial"):
        valor = getattr(args, nombre)
        if valor is not None:
            config[nombre] = str(valor.resolve()) if nombre == "historial" else valor
    for nombre in ("rondas", "pueblos_por_ronda", "pasos", "trabajos", "hilos", "inicio_semillas_nuevas"):
        if type(config[nombre]) is not int or config[nombre] < 1:
            parser.error(f"{nombre} debe ser un entero positivo.")
    if config["estrategias"] != MODOS:
        parser.error(f"Las estrategias del bucle son {MODOS}.")
    for nombre, minimo, maximo in (("epsilons", 0, 1), ("semillas", 0, 2**32 - 1)):
        valores = config[nombre]
        if not valores or len(valores) != len(set(valores)) or not all(minimo <= v <= maximo for v in valores):
            parser.error(f"{nombre} debe tener valores distintos entre {minimo} y {maximo}.")
    cobertura = config["cobertura"]
    if type(cobertura["semanas_por_pueblo"]) is not int or cobertura["semanas_por_pueblo"] < 1:
        parser.error("cobertura.semanas_por_pueblo debe ser un entero positivo.")
    if not 0 <= cobertura["umbral"] < 1:
        parser.error("cobertura.umbral debe estar entre 0 inclusive y 1 exclusivo.")
    try:
        return correr(config, args.salida, args.figura, args.raiz_runs)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
