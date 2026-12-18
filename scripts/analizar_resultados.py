"""Análisis de resultados del pueblo grande: figuras, diferencias pareadas y recompensas.

Uso:
    python scripts/analizar_resultados.py figuras
    python scripts/analizar_resultados.py figuras --corridas runs/<corrida> [runs/<otra> ...] --salida outputs
    python scripts/analizar_resultados.py pareada runs/<pueblo_e005> runs/<clasificador_e005>
    python scripts/analizar_resultados.py pareada runs/<prod_e005> runs/<clasificador_prod_e005> --corte --todos-los-clasificadores
    python scripts/analizar_resultados.py recompensas runs/<e6_simple> runs/<e6_cobro> runs/<e6_economica>
    python scripts/analizar_resultados.py iguales runs/<corrida_a> runs/<corrida_b>

`figuras` escribe en `<salida>/results/` resultados_pueblo.csv, tabla_aciertos.md y e2_sobreestimacion.csv,
y en `<salida>/figures/` las figuras (aciertos por historial, E3 vs τ, E4 vs ε, E2 valor vs retorno y
curvas de entrenamiento). Las figuras sin datos suficientes se saltean; una corrida sin resumen.csv se ignora.

`pareada` junta los `metricas.csv` de las corridas (las referencias que se repiten se cuentan una vez) y,
para cada política, da la media absoluta y la diferencia contra `--contra` (por defecto `criterio_e0`, el criterio sin azar, ε = 0) con su IC95 de
Student sobre los pueblos evaluados (se promedian antes las semillas de modelo de cada pueblo). Escribe `<salida>.csv`,
`<salida>.md` y, con una política IQL y clasificadores `clf_*_sin_revisita`,
`<salida>_iql_vs_clasificadores.csv` (aciertos, infractores distintos y resultado neto). `--corte` toma, para las
políticas con corte elegido en validación (IQL), las métricas de ese corte en vez del modelo final;
`--todos-los-clasificadores` compara también contra los `clf_*` sin la regla de no revisitar (#63).

`recompensas` compara IQL muestreada con cada recompensa (una corrida de E6 por recompensa; si se repite,
vale la última) y las referencias de la primera, y escribe `outputs/results/e6_recompensa.csv`.

`iguales` compara dos corridas (modelos, checkpoints y CSV sin las columnas de tiempo) y sale con error si
algo falta o difiere; sirve para verificar el determinismo en la misma máquina (#64).
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.registro import diferencias_entre_corridas  # noqa: E402
from robo_energia.analisis import (  # noqa: E402
    COMPARADOR_PRINCIPAL, REFERENCIAS, cargar_corrida, comparar_recompensas, formatear_tabla, juntar_metricas, pareada_a_markdown,
    recompensas_a_markdown, sobreestimacion, tabla_contra_clasificadores, tabla_markdown, tabla_pareada,
    tabla_resultados,
)
from robo_energia.registro import cargar_config, guardar_csv  # noqa: E402

DPI = 150
GRIS = "#9a9a9a"


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comandos = parser.add_subparsers(dest="comando", required=True)

    figuras = comandos.add_parser("figuras", help="tablas y figuras de las corridas del pueblo grande")
    figuras.add_argument("--corridas", nargs="+", help="carpetas de corridas (default: runs/*_pueblo_*)")
    figuras.add_argument("--salida", default=str(RAIZ / "outputs"))

    pareada = comandos.add_parser("pareada", help="diferencias pareadas por pueblo contra el criterio sin azar (ε = 0)")
    pareada.add_argument("corridas", nargs="+", help="carpetas de corridas con metricas.csv")
    pareada.add_argument("--contra", default=COMPARADOR_PRINCIPAL, help="política de referencia de las diferencias")
    pareada.add_argument("--iql", default="iql_muestreada", help="política que se compara con los clasificadores")
    pareada.add_argument("--salida", default=str(RAIZ / "outputs" / "results" / "e1_pareado"), help="ruta sin extensión")
    pareada.add_argument(
        "--corte", action="store_true",
        help="para las políticas con corte elegido en validación, usa las métricas de ese corte "
        "(cortes_metricas.csv) en vez del modelo final",
    )
    pareada.add_argument(
        "--todos-los-clasificadores", action="store_true",
        help="compara contra todos los clf_*, no solo los _sin_revisita",
    )

    recompensas = comandos.add_parser("recompensas", help="IQL muestreada con cada recompensa (E6)")
    recompensas.add_argument("corridas", nargs="+", type=Path, help="carpetas con config.yaml y resumen.csv")

    iguales = comandos.add_parser("iguales", help="compara dos corridas bit a bit (sin los tiempos)")
    iguales.add_argument("corridas", nargs=2, type=Path, help="las dos carpetas de corrida")
    return parser


# --- Figuras -----------------------------------------------------------------------------------------


def guardar_figura(fig, ruta: Path) -> None:
    fig.tight_layout()
    fig.savefig(ruta, dpi=DPI)
    plt.close(fig)
    print(f"Figura: {ruta}")


def figura_aciertos(tabla: pd.DataFrame, historial: str, destino: Path) -> None:
    datos = tabla[tabla["historial"] == historial].sort_values("aciertos_pct_media", ascending=False)
    colores = []
    for politica in datos["politica"]:
        colores.append(GRIS if politica in REFERENCIAS else "tab:blue")
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(datos) + 2), 4.5))
    ax.bar(datos["politica"], datos["aciertos_pct_media"], yerr=datos["aciertos_pct_desvio_semillas"],
           color=colores, capsize=3)
    ax.set(title=f"Aciertos por política ({historial})", ylabel="Aciertos (%)", xlabel="Política")
    ax.tick_params(axis="x", rotation=60)
    guardar_figura(fig, destino / f"aciertos_{historial}.png")


def figura_tau(tabla: pd.DataFrame, destino: Path) -> None:
    iql = tabla[(tabla["tipo"] == "iql") & tabla["modo"].isin(["greedy", "muestreada"]) & (tabla["epsilon"] == 0.05)]
    if iql["tau"].nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for (vecinos, modo), g in iql.groupby(["vecinos", "modo"]):
        g = g.sort_values("tau")
        etiqueta = f"{modo}, {'con' if vecinos else 'sin'} vecinos"
        ax.errorbar(g["tau"], g["aciertos_pct_media"], g["aciertos_pct_desvio_semillas"],
                    marker="o", capsize=3, label=etiqueta)
    ax.set(title="E3: aciertos de IQL según τ", xlabel="τ (expectil)", ylabel="Aciertos (%)")
    ax.legend()
    guardar_figura(fig, destino / "e3_tau.png")


def figura_epsilon(tabla: pd.DataFrame, destino: Path) -> None:
    con = tabla[tabla["vecinos"] & tabla["epsilon"].notna()]
    if con["epsilon"].nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    aprendidas = con[con["modo"].isin(["greedy", "muestreada"])]
    aprendidas = aprendidas[(aprendidas["tipo"] == "bc") | ((aprendidas["tipo"] == "iql") & (aprendidas["tau"] == 0.7))]
    for (tipo, modo), g in aprendidas.groupby(["tipo", "modo"]):
        g = g.sort_values("epsilon")
        nombre = "BC" if tipo == "bc" else "IQL (τ=0,7)"
        ax.errorbar(g["epsilon"], g["aciertos_pct_media"], g["aciertos_pct_desvio_semillas"],
                    marker="o", capsize=3, label=f"{nombre}, {modo}")
    crit = con[con["politica"] == "criterio"].sort_values("epsilon")
    ax.plot(crit["epsilon"], crit["aciertos_pct_media"], "k--", label="criterio")
    ax.set(title="E4: aciertos según la exploración ε del historial", xlabel="ε", ylabel="Aciertos (%)")
    ax.legend()
    guardar_figura(fig, destino / "e4_epsilon.png")


def figura_valor(corrida: dict, destino: Path) -> None:
    valores = corrida["valores"]
    if valores is None or not valores["q"].notna().any():
        return
    politicas = sorted(valores.loc[valores["q"].notna(), "politica"].unique())
    fig, ejes = plt.subplots(1, len(politicas), figsize=(5 * len(politicas), 4), squeeze=False)
    for ax, politica in zip(ejes[0], politicas):
        g = valores[valores["politica"] == politica].groupby("paso")[["q", "retorno_real_desde_t"]].mean()
        ax.plot(g.index, g["q"], label="Q estimado")
        ax.plot(g.index, g["retorno_real_desde_t"], label="retorno real")
        ax.set(title=politica, xlabel="Paso", ylabel="Valor")
        ax.legend()
    fig.suptitle(f"E2: valor estimado vs retorno real ({corrida['ruta'].name})")
    guardar_figura(fig, destino / f"e2_valor_{corrida['ruta'].name}.png")


def figura_curvas(corrida: dict, destino: Path) -> None:
    ent = corrida["entrenamiento"]
    if ent is None:
        return
    metricas = []
    for metrica in ("perdida_pi", "perdida_q", "perdida_v", "q_medio", "v_medio", "frac_peso_recortado"):
        if metrica in ent and ent[metrica].notna().any():
            metricas.append(metrica)
    if not metricas:
        return
    fig, ejes = plt.subplots(1, len(metricas), figsize=(4.5 * len(metricas), 4), squeeze=False)
    for ax, metrica in zip(ejes[0], metricas):
        for metodo, g in ent[ent[metrica].notna()].groupby("metodo"):
            g = g.groupby("paso")[metrica].mean()
            ax.plot(g.index, g.values, marker="o", label=metodo)
        ax.set(title=metrica, xlabel="Paso de entrenamiento", ylabel=metrica)
        ax.legend()
    fig.suptitle(f"Curvas de entrenamiento ({corrida['ruta'].name})")
    guardar_figura(fig, destino / f"curvas_{corrida['ruta'].name}.png")


def cargar_corridas(rutas: list[Path]) -> list[dict]:
    corridas = []
    for ruta in rutas:
        corrida = cargar_corrida(ruta)
        if corrida is None:
            print(f"Aviso: {ruta} no tiene resumen.csv, se ignora")
        else:
            corridas.append(corrida)
    return corridas


def tabla_de_sobreestimacion(corridas: list[dict]) -> pd.DataFrame:
    partes = []
    for corrida in corridas:
        if corrida["valores"] is not None:
            sobre = sobreestimacion(corrida["valores"])
            if len(sobre):
                partes.append(sobre.assign(historial=corrida["historial"], corrida=corrida["ruta"].name))
    if partes:
        return pd.concat(partes, ignore_index=True)
    return pd.DataFrame()


def analizar_figuras(args: argparse.Namespace) -> None:
    rutas = []
    if args.corridas:
        for ruta in args.corridas:
            rutas.append(Path(ruta))
        rutas.sort()
    else:
        rutas = sorted((RAIZ / "runs").glob("*_pueblo_*"))
    corridas = cargar_corridas(rutas)
    if not corridas:
        print("No hay corridas completas para analizar")
        return

    salida = Path(args.salida)
    resultados, figuras = salida / "results", salida / "figures"
    resultados.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)

    tabla = tabla_resultados(corridas)
    tabla.to_csv(resultados / "resultados_pueblo.csv", index=False)
    aciertos = formatear_tabla(tabla)
    (resultados / "tabla_aciertos.md").write_text(tabla_markdown(aciertos) + "\n", encoding="utf-8")
    sobre = tabla_de_sobreestimacion(corridas)
    sobre.to_csv(resultados / "e2_sobreestimacion.csv", index=False)

    for historial in tabla["historial"].unique():
        figura_aciertos(tabla, historial, figuras)
    figura_tau(tabla, figuras)
    figura_epsilon(tabla, figuras)
    for corrida in corridas:
        figura_valor(corrida, figuras)
        figura_curvas(corrida, figuras)

    print("\nAciertos (%), media ± desvío entre semillas:")
    print(tabla_markdown(aciertos))
    print("\nSobreestimación de Q (E2):")
    print(tabla_markdown(sobre.set_index("politica")) if len(sobre) else "(sin datos de valor)")


# --- Diferencias pareadas y recompensas --------------------------------------------------------------


def revisar_mismo_historial_y_split(rutas: list[Path]) -> None:
    """Corta si las corridas con `config.yaml` no usan el mismo historial y el mismo split de evaluación."""
    vistos = {}
    for ruta in rutas:
        if not (ruta / "config.yaml").exists():
            continue
        config = cargar_config(ruta / "config.yaml")
        vistos[str(ruta)] = (Path(config["historial"]).name, config.get("evaluacion", {}).get("split"))
    if len(set(vistos.values())) > 1:
        raise SystemExit(f"Las corridas no comparten historial y split de evaluación: {vistos}.")


def analizar_pareada(args: argparse.Namespace) -> Path:
    rutas = []
    for carpeta in args.corridas:
        rutas.append(Path(carpeta))
    revisar_mismo_historial_y_split(rutas)
    for ruta in rutas:
        if args.corte and (ruta / "cortes_metricas.csv").exists() and not (ruta / "corte_validacion.csv").exists():
            print(f"{ruta}: no tiene corte_validacion.csv, se usan sus métricas finales.")
    metricas = juntar_metricas(rutas, args.corte)
    tabla = tabla_pareada(metricas, args.contra)
    iql = None
    if args.iql in set(metricas["politica"]):
        iql = tabla_contra_clasificadores(metricas, args.iql, args.todos_los_clasificadores)
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida.with_suffix(".csv"), index=False)
    salida.with_suffix(".md").write_text(pareada_a_markdown(tabla, args.contra, iql, args.iql), encoding="utf-8")
    if iql is not None and len(iql):
        iql.to_csv(salida.with_name(salida.name + "_iql_vs_clasificadores.csv"), index=False)
    print(salida.with_suffix(".md").read_text(encoding="utf-8"))
    return salida.with_suffix(".md")


def analizar_recompensas(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        filas = comparar_recompensas(args.corridas)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(recompensas_a_markdown(filas))
    destino = RAIZ / "outputs" / "results" / "e6_recompensa.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    guardar_csv(destino, filas)


def main(argv: list[str] | None = None) -> None:
    parser = construir_parser()
    args = parser.parse_args(argv)
    if args.comando == "figuras":
        analizar_figuras(args)
    elif args.comando == "pareada":
        analizar_pareada(args)
    elif args.comando == "iguales":
        diferencias = diferencias_entre_corridas(*args.corridas)
        for diferencia in diferencias:
            print(f"Difiere: {diferencia}")
        if diferencias:
            raise SystemExit(1)
        print("Bit a bit iguales")
    else:
        analizar_recompensas(parser, args)


if __name__ == "__main__":
    main()
