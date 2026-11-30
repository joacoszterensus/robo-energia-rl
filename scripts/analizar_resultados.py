"""Análisis de resultados del pueblo grande (E1-E4): tablas y figuras desde las corridas de `runs/`.

Uso:
    python scripts/analizar_resultados.py
    python scripts/analizar_resultados.py --corridas runs/<corrida> [runs/<otra> ...] --salida outputs

Escribe en `<salida>/results/` resultados_pueblo.csv, tabla_aciertos.md y e2_sobreestimacion.csv, y en
`<salida>/figures/` las figuras (aciertos por historial, E3 vs τ, E4 vs ε, E2 valor vs retorno y curvas
de entrenamiento). Las figuras sin datos suficientes se saltean. Una corrida sin resumen.csv se ignora.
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

from robo_energia.analisis import (  # noqa: E402
    REFERENCIAS, cargar_corrida, formatear_tabla, sobreestimacion, tabla_resultados,
)

DPI = 150
GRIS = "#9a9a9a"


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corridas", nargs="+", help="carpetas de corridas (default: runs/*_pueblo_*)")
    parser.add_argument("--salida", default=str(RAIZ / "outputs"))
    return parser


def _guardar(fig, ruta: Path) -> None:
    fig.tight_layout()
    fig.savefig(ruta, dpi=DPI)
    plt.close(fig)
    print(f"Figura: {ruta}")


def _tabla_md(tabla: pd.DataFrame) -> str:
    try:
        return tabla.to_markdown()
    except ImportError:
        cols = [tabla.index.name or "", *map(str, tabla.columns)]
        lineas = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lineas += ["| " + " | ".join([str(i), *map(str, f)]) + " |" for i, f in zip(tabla.index, tabla.values)]
        return "\n".join(lineas)


def figura_aciertos(tabla: pd.DataFrame, historial: str, destino: Path) -> None:
    datos = tabla[tabla["historial"] == historial].sort_values("aciertos_pct_media", ascending=False)
    colores = [GRIS if p in REFERENCIAS else "tab:blue" for p in datos["politica"]]
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(datos) + 2), 4.5))
    ax.bar(datos["politica"], datos["aciertos_pct_media"], yerr=datos["aciertos_pct_desvio_semillas"],
           color=colores, capsize=3)
    ax.set(title=f"Aciertos por política ({historial})", ylabel="Aciertos (%)", xlabel="Política")
    ax.tick_params(axis="x", rotation=60)
    _guardar(fig, destino / f"aciertos_{historial}.png")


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
    _guardar(fig, destino / "e3_tau.png")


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
    _guardar(fig, destino / "e4_epsilon.png")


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
    _guardar(fig, destino / f"e2_valor_{corrida['ruta'].name}.png")


def figura_curvas(corrida: dict, destino: Path) -> None:
    ent = corrida["entrenamiento"]
    if ent is None:
        return
    metricas = [m for m in ("perdida_pi", "perdida_q", "perdida_v", "q_medio") if m in ent and ent[m].notna().any()]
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
    _guardar(fig, destino / f"curvas_{corrida['ruta'].name}.png")


def main(argv: list[str] | None = None) -> None:
    args = construir_parser().parse_args(argv)
    rutas = sorted(Path(r) for r in args.corridas) if args.corridas else sorted((RAIZ / "runs").glob("*_pueblo_*"))
    corridas = []
    for ruta in rutas:
        corrida = cargar_corrida(ruta)
        if corrida is None:
            print(f"Aviso: {ruta} no tiene resumen.csv, se ignora")
        else:
            corridas.append(corrida)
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
    (resultados / "tabla_aciertos.md").write_text(_tabla_md(aciertos) + "\n", encoding="utf-8")

    sobre = []
    for corrida in corridas:
        if corrida["valores"] is not None:
            s = sobreestimacion(corrida["valores"])
            if len(s):
                sobre.append(s.assign(historial=corrida["historial"], corrida=corrida["ruta"].name))
    sobre = pd.concat(sobre, ignore_index=True) if sobre else pd.DataFrame()
    sobre.to_csv(resultados / "e2_sobreestimacion.csv", index=False)

    for historial in tabla["historial"].unique():
        figura_aciertos(tabla, historial, figuras)
    figura_tau(tabla, figuras)
    figura_epsilon(tabla, figuras)
    for corrida in corridas:
        figura_valor(corrida, figuras)
        figura_curvas(corrida, figuras)

    print("\nAciertos (%), media ± desvío entre semillas:")
    print(_tabla_md(aciertos))
    print("\nSobreestimación de Q (E2):")
    print(_tabla_md(sobre.set_index("politica")) if len(sobre) else "(sin datos de valor)")


if __name__ == "__main__":
    main()
