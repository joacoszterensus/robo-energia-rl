"""Compara jornadas de cuadrilla en los pueblos de validación de prod_e005."""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.cuadrillas import ConfigJornada, PoliticaJornada, cambios_de_zona, costo_plan  # noqa: E402
from robo_energia.evaluacion import diferencia_pareada, fabrica_de_pueblos, media_por_pueblo  # noqa: E402
from robo_energia.historial import CriterioActual, config_criterio_de, splits_efectivos  # noqa: E402
from robo_energia.metodos.comun import rng_desempate  # noqa: E402
from robo_energia.motivos import cargar_politica  # noqa: E402
from robo_energia.motivos_red import ModeloRed, cargar_modelo_red  # noqa: E402
from robo_energia.pueblo import Observacion  # noqa: E402
from robo_energia.registro import cargar_config, guardar_csv  # noqa: E402

MODELOS = RAIZ.parent / "elec-datos/runs/20261217T224627Z_datos46_base/modelos"
# IQL de un paso (γ = 0, #43), congelado: su Q se ajusta a la recompensa inmediata y da una probabilidad.
MODELOS_IQL = RAIZ / "runs/vm/20261218T160439Z_prod_e005_gamma0_fino_congelada/modelos"
# r_simple de pueblo.py: +1 con hallazgo y −0,1 sin hallazgo.
R_HALLAZGO, R_SIN_HALLAZGO = 1.0, -0.1
HISTORIAL = RAIZ / "data/processed/historial/prod_e005"
VARIANTES = {"logistica": "valor_sin_revisita", "gbm": "prob_sin_revisita"}
UMBRALES = (0, 100, 200, 400, 800)  # SUPUESTO: grilla en kWh del último mes cerrado.
METRICAS = ("visitas", "hallazgos", "cobro_kwh", "saldo_ars", "infractores_distintos")
OPERATIVAS = ("cambios_zona", "unidades_jornada", "jornadas_barridas")


class IQLComoProbabilidad:
    """Probabilidad de hallazgo estimada con la Q de IQL de un paso, con el cupo del historial como contexto.

    La mochila de `zona` suma puntajes, así que necesita un valor por visita. La Q de γ = 0.98 es valor futuro con
    una base común a todas las casas: la suma premia la cantidad de visitas. Con γ = 0 y la recompensa simple, la Q
    se ajusta por MSE a r_simple, así que Q ≈ 1,1·P − 0,1 y P̂ = (Q + 0,1) / 1,1, recortada a [0, 1].
    La red se entrenó con 3 lugares por semana; el cupo de la foto se recorta a 3 al puntuar (SUPUESTO).
    """

    indices_ocultos = ()

    def __init__(self, modelo: ModeloRed, cupo: int) -> None:
        self.modelo = modelo
        self.cupo = cupo
        self.indice_memoria = modelo.indice_memoria

    def puntajes_foto(self, obs: Observacion) -> np.ndarray:
        visitas = min(obs.visitas_restantes, self.cupo)
        q = self.modelo.puntajes_foto(Observacion(obs.features, obs.disponibles, visitas))
        return np.clip((q - R_SIN_HALLAZGO) / (R_HALLAZGO - R_SIN_HALLAZGO), 0.0, 1.0)


def revisar_iql_de_un_paso(modelos: Path) -> None:
    """La conversión a probabilidad solo vale para IQL con γ = 0 y la recompensa simple sin escalar."""
    config = cargar_config(modelos.parent / "config.yaml")
    entrenamiento = config["entrenamiento"]
    if (
        entrenamiento.get("gamma_entre_semanas") != 0 or entrenamiento.get("gamma_dentro_semana") != 0
        or config.get("recompensa") != "simple" or config.get("escala_recompensa", 1.0) != 1.0
    ):
        raise ValueError(f"{modelos.parent.name}: IQL tiene que ser de un paso (γ = 0) con la recompensa simple.")


def evaluar_pueblo(crear, politica, config: ConfigJornada, datos: dict) -> tuple[list[dict], dict]:
    pueblo = crear()
    obs = pueblo.reset(datos["semilla_pueblo"])
    jornadas = []
    infractores = set()
    done = False
    while not done:
        casas, hallados = [], set()
        cobro_kwh = saldo_ars = 0.0
        for _ in range(obs.visitas_restantes):
            obs, _, _, done, info = pueblo.step(politica.elegir(obs))
            if info["inspeccion"]:
                casas.append(info["casa"])
            if info["hallazgo"]:
                hallados.add(info["casa"])
            cobro_kwh += info["cobro_kwh"]
            saldo_ars += info["r_economica"]
        transformador = politica.plan.transformador_barrido if isinstance(politica, PoliticaJornada) else None
        costo = costo_plan(casas, config)
        if datos["estrategia"] != "referencia_3" and costo > config.presupuesto_jornada:
            raise RuntimeError("El plan ejecutado excedió el presupuesto de jornada.")
        jornadas.append({
            "nivel": "jornada", **datos, "semana": info["semana"],
            "visitas": len(casas), "hallazgos": len(hallados), "cobro_kwh": cobro_kwh,
            "saldo_ars": saldo_ars, "infractores_distintos": len(hallados),
            "cambios_zona": cambios_de_zona(casas, config), "unidades_jornada": costo,
            "jornadas_barridas": int(transformador is not None), "transformador_barrido": transformador,
        })
        infractores.update(hallados)

    totales = {metrica: sum(fila[metrica] for fila in jornadas) for metrica in METRICAS + OPERATIVAS}
    totales["infractores_distintos"] = len(infractores)
    return jornadas, {"nivel": "pueblo", **datos, "semanas": len(jornadas), **totales}


def resumir(pueblos: list[dict]) -> tuple[list[dict], list[dict]]:
    resumen, diferencias = [], []
    grupos = {fila["politica"]: fila for fila in pueblos}
    for politica, fila in grupos.items():
        claves = {clave: fila[clave] for clave in ("puntuador", "politica", "estrategia", "umbral_barrido_kwh")}
        medias = {
            metrica: float(np.mean(list(media_por_pueblo(pueblos, politica, metrica).values())))
            for metrica in METRICAS + OPERATIVAS
        }
        resumen.append({"nivel": "media_pueblo", **claves, "semanas": fila["semanas"], **medias})
        if fila["estrategia"] == "libre":
            continue
        comparadores = ["libre"]
        if fila["estrategia"] == "barrido":
            comparadores.append("zona")
        for comparador in comparadores:
            contra = f"{fila['puntuador']}/{comparador}"
            for metrica in METRICAS:
                diferencia = diferencia_pareada(pueblos, politica, contra, metrica)
                diferencias.append({
                    "nivel": "pareada", **claves, "contra": comparador, "metrica": metrica, **diferencia,
                })
    return resumen, diferencias


def escribir_md(
    destino: Path, resumen: list[dict], diferencias: list[dict], config: ConfigJornada,
    capacidad: int, pueblos: list[int], semillas_modelo: list[int], modelos: Path, modelos_iql: Path | None = None,
) -> None:
    def numero(valor: float, decimales: int = 1, *, signo: bool = False) -> str:
        return format(valor, f"{'+' if signo else ''},.{decimales}f").translate(str.maketrans(",.", ".,"))

    pares = {(fila["politica"], fila["contra"], fila["metrica"]): fila for fila in diferencias}

    def delta(politica: str, contra: str, metrica: str, decimales: int = 1) -> str:
        par = pares.get((politica, contra, metrica))
        if par is None:
            return "—"
        margen = numero(par["ic95"], decimales) if np.isfinite(par["ic95"]) else "s/d"
        return f"{numero(par['media'], decimales, signo=True)} ± {margen}"

    texto = [
        "# Cuadrillas por zona y barrido de transformador",
        "",
        f"Validación de `prod_e005`. Pueblos {', '.join(map(str, pueblos))}. "
        f"Semillas de los modelos {', '.join(map(str, semillas_modelo))}. "
        f"Modelos en `{modelos.parent.name}/{modelos.name}`"
        + (f" e IQL de un paso en `{modelos_iql.parent.name}/{modelos_iql.name}` (P̂ = (Q + 0,1) / 1,1, cupo 3)."
           if modelos_iql else "."),
        "",
        f"SUPUESTOS. {config.transformadores_por_zona} transformadores contiguos por zona, "
        f"{config.casas_por_transformador} casas por transformador, {config.presupuesto_jornada} unidades "
        f"por jornada, 1 por visita y {config.costo_traslado} por cambio de zona. "
        f"Las jornadas tienen {capacidad} lugares y la referencia sin restricciones tiene 3.",
        "",
        "Medias por pueblo en el episodio completo, con las semillas de modelo promediadas primero por pueblo. "
        "El saldo suma `r_economica` (cobro menos visitas y pérdida imputada al cierre de mes). "
        "Los IC95 son márgenes de diferencias pareadas por pueblo.",
        "",
        "| Puntuador | Estrategia | Visitas | Hallazgos | kWh cobrados | Saldo (ARS) | Infractores distintos | "
        "Cambios de zona por jornada | Jornadas barridas | Δ hallazgos vs. libre | Δ saldo vs. libre (ARS) | "
        "Δ saldo vs. zona (ARS) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fila in resumen:
        politica = fila["politica"]
        estrategia = politica.split("/", 1)[1]
        valores = [
            fila["puntuador"], estrategia, numero(fila["visitas"]), numero(fila["hallazgos"]),
            numero(fila["cobro_kwh"], 0), numero(fila["saldo_ars"], 0), numero(fila["infractores_distintos"]),
            numero(fila["cambios_zona"] / fila["semanas"], 2), numero(fila["jornadas_barridas"]),
            delta(politica, "libre", "hallazgos"), delta(politica, "libre", "saldo_ars", 0),
            delta(politica, "zona", "saldo_ars", 0),
        ]
        texto.append("| " + " | ".join(valores) + " |")
    texto += [
        "",
        "Las filas `barrido_N` barren si el balance del último mes cerrado supera N kWh. "
        "Las restantes métricas e IC95 están en el CSV, junto con las filas por jornada y por pueblo.",
    ]
    destino.write_text("\n".join(texto) + "\n", encoding="utf-8")


def correr(args: argparse.Namespace) -> None:
    manifiesto = cargar_config(args.historial / "manifiesto.yaml")
    semillas = splits_efectivos(manifiesto)["validacion"]
    if args.pueblos is not None:
        if not 1 <= args.pueblos <= len(semillas):
            raise ValueError(f"--pueblos debe estar entre 1 y {len(semillas)}.")
        semillas = semillas[:args.pueblos]
    if len(set(args.semillas_modelo)) != len(args.semillas_modelo) or min(args.semillas_modelo) < 0:
        raise ValueError("Las semillas de modelo deben ser distintas y no negativas.")
    if len(set(args.umbrales_barrido_kwh)) != len(args.umbrales_barrido_kwh):
        raise ValueError("Los umbrales del barrido deben ser distintos.")
    if any(not np.isfinite(u) or u < 0 for u in args.umbrales_barrido_kwh):
        raise ValueError("Los umbrales del barrido deben ser finitos y no negativos.")
    if args.salida.suffix != ".csv":
        raise ValueError("--salida debe apuntar a un archivo .csv.")

    parametros = manifiesto["parametros"]
    nombres = tuple(manifiesto["features"])
    config = ConfigJornada(
        casas_por_transformador=parametros["casas_por_transformador"],
        transformadores_por_zona=args.transformadores_por_zona,
        presupuesto_jornada=args.presupuesto_jornada, costo_traslado=args.costo_traslado,
    )
    capacidad = config.max_visitas(manifiesto["n_casas"])
    crear_jornada = fabrica_de_pueblos({
        **manifiesto, "parametros": {**parametros, "visitas_por_semana": capacidad},
    }, "validacion")
    crear_referencia = fabrica_de_pueblos({
        **manifiesto, "parametros": {**parametros, "visitas_por_semana": 3},
    }, "validacion")
    config_criterio = cargar_config(RAIZ / "configs/historial_produccion.yaml")
    criterio = CriterioActual(
        nombres, replace(config_criterio_de(config_criterio), epsilon=0), np.random.default_rng(0),
    )
    puntuadores = [("criterio", None, criterio)]
    for tipo, variante in VARIANTES.items():
        for semilla in args.semillas_modelo:
            modelo = cargar_politica(args.modelos / f"{tipo}_s{semilla}.joblib", variante, nombres)
            puntuadores.append((tipo, semilla, modelo))
    if args.modelos_iql is not None:
        revisar_iql_de_un_paso(args.modelos_iql)
        for semilla in args.semillas_modelo:
            modelo = cargar_modelo_red(args.modelos_iql / f"iql_s{semilla}.pt", "argmax_q", nombres)
            puntuadores.append(("iql", semilla, IQLComoProbabilidad(modelo, parametros["visitas_por_semana"])))

    estrategias = [("referencia_3", None), ("libre", None), ("zona", None)]
    estrategias += [("barrido", umbral) for umbral in args.umbrales_barrido_kwh]
    jornadas, pueblos = [], []
    inicio = time.monotonic()
    for semilla_pueblo in semillas:
        for tipo, semilla_modelo, puntuador in puntuadores:
            indice_memoria = None
            if semilla_modelo is not None and puntuador.indice_memoria not in puntuador.indices_ocultos:
                indice_memoria = puntuador.indice_memoria
            for estrategia, umbral in estrategias:
                brazo = estrategia if umbral is None else f"barrido_{str(float(umbral)).removesuffix('.0')}"
                rng = None if semilla_modelo is None else rng_desempate(semilla_modelo, semilla_pueblo)
                crear = crear_jornada
                if estrategia == "referencia_3":
                    crear = crear_referencia
                    if tipo == "iql":
                        # La lista de IQL sin restricciones: top-3 de la foto, sin traslados y sin revisitar.
                        politica = PoliticaJornada(
                            puntuador, nombres, replace(config, presupuesto_jornada=3, costo_traslado=0), "libre",
                            indice_memoria=indice_memoria, rng=rng,
                        )
                    elif semilla_modelo is not None:
                        politica = replace(puntuador, rng=rng)
                    else:
                        # Una jornada libre de tres lugares y traslado gratis da el top-3 del criterio.
                        politica = PoliticaJornada(
                            puntuador, nombres, replace(config, presupuesto_jornada=3, costo_traslado=0), "libre",
                        )
                else:
                    politica = PoliticaJornada(
                        puntuador, nombres, config, estrategia, indice_memoria=indice_memoria,
                        umbral_barrido_kwh=umbral if umbral is not None else 0, rng=rng,
                    )
                datos = {
                    "puntuador": tipo, "politica": f"{tipo}/{brazo}", "estrategia": estrategia,
                    "umbral_barrido_kwh": umbral, "semilla_modelo": semilla_modelo,
                    "semilla_pueblo": semilla_pueblo,
                }
                semanales, total = evaluar_pueblo(crear, politica, config, datos)
                jornadas.extend(semanales)
                pueblos.append(total)
        print(f"Pueblo {semilla_pueblo} listo ({time.monotonic() - inicio:.1f} s acumulados).", flush=True)

    resumen, diferencias = resumir(pueblos)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    guardar_csv(args.salida, jornadas + pueblos + resumen + diferencias)
    escribir_md(
        args.salida.with_suffix(".md"), resumen, diferencias, config, capacidad, semillas,
        args.semillas_modelo, args.modelos, args.modelos_iql,
    )
    print(f"{len(jornadas)} jornadas y {len(pueblos)} episodios en {args.salida}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historial", type=Path, default=HISTORIAL, help="carpeta del manifiesto prod_e005")
    parser.add_argument("--modelos", type=Path, default=MODELOS, help="carpeta con los modelos .joblib")
    parser.add_argument("--modelos-iql", type=Path, default=MODELOS_IQL, help="carpeta con iql_s<semilla>.pt")
    parser.add_argument("--sin-iql", action="store_const", const=None, dest="modelos_iql", help="sin IQL")
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs/results/cuadrillas.csv")
    parser.add_argument("--pueblos", type=int, help="usar los primeros N pueblos de validación para una prueba")
    parser.add_argument("--semillas-modelo", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--transformadores-por-zona", type=int, default=5)
    parser.add_argument("--presupuesto-jornada", type=int, default=6)
    parser.add_argument("--costo-traslado", type=int, default=1)
    parser.add_argument("--umbrales-barrido-kwh", type=float, nargs="+", default=UMBRALES)
    args = parser.parse_args(argv)
    try:
        with threadpool_limits(limits=1):
            correr(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
