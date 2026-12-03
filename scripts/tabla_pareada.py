"""Tabla de E1 con diferencias pareadas por pueblo contra el criterio (#42).

Uso:
    python scripts/tabla_pareada.py runs/<pueblo_e005> runs/<clasificador_e005>
    python scripts/tabla_pareada.py runs/<a> runs/<b> --contra criterio --salida outputs/results/e1_pareado

Junta los `metricas.csv` de las corridas (las referencias que se repiten se cuentan una vez) y, para cada
política, da la media absoluta y la diferencia contra `--contra` con su IC95 de Student sobre los pueblos
de test (n − 1 grados de libertad; se promedian antes las semillas de modelo de cada pueblo) en aciertos,
infractores distintos, % de tramos de robo encontrados y demora con censura (tramo no encontrado = 104
semanas; solo si las corridas tienen esa columna). Escribe `<salida>.csv`, `<salida>.md` y, con una política
IQL y clasificadores `clf_*_sin_revisita`, `<salida>_iql_vs_clasificadores.csv`.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import diferencia_pareada, media_por_pueblo  # noqa: E402

METRICAS = {
    "aciertos_pct": ("Aciertos (%)", "puntos"),
    "infractores_distintos": ("Infractores distintos", "casas"),
    "pct_tramos_encontrados": ("Tramos de robo encontrados (%)", "puntos"),
    "semanas_hasta_encontrar_censurada": ("Demora censurada (semanas)", "semanas"),
}


def juntar_metricas(carpetas: list[Path]) -> pd.DataFrame:
    """Concatena los metricas.csv; una fila repetida (referencias) se queda una sola vez."""
    tablas = []
    for carpeta in carpetas:
        ruta = Path(carpeta) / "metricas.csv"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}.")
        tablas.append(pd.read_csv(ruta))
    metricas = pd.concat(tablas, ignore_index=True)
    if "semilla_modelo" not in metricas:
        metricas["semilla_modelo"] = np.nan
    return metricas.drop_duplicates(["politica", "semilla_modelo", "semilla_pueblo"], keep="first")


def _con_datos(metricas: pd.DataFrame, politica: str, metrica: str) -> bool:
    return metrica in metricas and bool(media_por_pueblo(metricas, politica, metrica))


def tabla_pareada(metricas: pd.DataFrame, contra: str = "criterio") -> pd.DataFrame:
    """Una fila por política: media absoluta y diferencia contra `contra` ± IC95 por métrica."""
    if contra not in set(metricas["politica"]):
        raise ValueError(f"La política de referencia '{contra}' no está en las métricas.")
    metricas_usadas = [m for m in METRICAS if _con_datos(metricas, contra, m)]
    filas = []
    for politica in dict.fromkeys(metricas["politica"]):
        fila: dict = {"politica": politica}
        for m in metricas_usadas:
            propios = media_por_pueblo(metricas, politica, m)
            fila[f"{m}_media"] = float(np.mean(list(propios.values()))) if propios else np.nan
            if politica == contra or not propios:
                fila.update({f"{m}_dif": np.nan, f"{m}_ic95": np.nan})
                continue
            d = diferencia_pareada(metricas, politica, contra, m)
            fila.update({f"{m}_dif": d["media"], f"{m}_ic95": d["ic95"]})
            fila["n_pueblos"] = d["n_pueblos"]
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla_contra_clasificadores(metricas: pd.DataFrame, politica: str) -> pd.DataFrame:
    """`politica` menos cada clasificador sin revisita, por pueblo."""
    clasificadores = [p for p in dict.fromkeys(metricas["politica"]) if p.startswith("clf_") and p.endswith("_sin_revisita")]
    filas = []
    for clasificador in clasificadores:
        fila: dict = {"contra": clasificador}
        for m in ("aciertos_pct", "infractores_distintos"):
            d = diferencia_pareada(metricas, politica, clasificador, m)
            fila.update({f"{m}_dif": d["media"], f"{m}_ic95": d["ic95"]})
            fila["n_pueblos"] = d["n_pueblos"]
        filas.append(fila)
    return pd.DataFrame(filas)


def _num(x: float, signo: bool = False) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{x:+.1f}".replace(".", ",") if signo else f"{x:.1f}".replace(".", ",")


def _celda(media: float, dif: float, ic: float) -> str:
    if not np.isfinite(dif):
        return _num(media)
    texto = f"{_num(media)} ({_num(dif, True)} ± {_num(ic)})"
    return texto


def a_markdown(tabla: pd.DataFrame, contra: str, iql: pd.DataFrame | None, politica_iql: str) -> str:
    metricas = [m for m in METRICAS if f"{m}_media" in tabla]
    n = int(tabla["n_pueblos"].dropna().iloc[0]) if tabla["n_pueblos"].notna().any() else 0
    lineas = [
        f"Media absoluta y, entre paréntesis, diferencia contra `{contra}` ± IC95 pareado por pueblo "
        f"(t de {n - 1} gl sobre {n} pueblos de test; semillas promediadas dentro de cada pueblo).",
        "",
        "| Política | " + " | ".join(METRICAS[m][0] for m in metricas) + " |",
        "|---|" + "---:|" * len(metricas),
    ]
    for _, f in tabla.iterrows():
        celdas = [_celda(f[f"{m}_media"], f[f"{m}_dif"], f[f"{m}_ic95"]) for m in metricas]
        lineas.append(f"| `{f['politica']}` | " + " | ".join(celdas) + " |")
    if "semanas_hasta_encontrar_censurada" not in metricas:
        lineas += ["", "La demora con censura no se muestra: las corridas no tienen la columna `semanas_hasta_encontrar_censurada`."]
    if iql is not None and len(iql):
        lineas += [
            "", f"`{politica_iql}` menos cada clasificador con la regla de no revisitar (diferencia ± IC95 pareado):", "",
            "| Contra | Aciertos (puntos) | Infractores distintos |", "|---|---:|---:|",
        ]
        for _, f in iql.iterrows():
            lineas.append(
                f"| `{f['contra']}` | {_num(f['aciertos_pct_dif'], True)} ± {_num(f['aciertos_pct_ic95'])} "
                f"| {_num(f['infractores_distintos_dif'], True)} ± {_num(f['infractores_distintos_ic95'])} |"
            )
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corridas", nargs="+", help="carpetas de corridas con metricas.csv")
    parser.add_argument("--contra", default="criterio", help="política de referencia de las diferencias")
    parser.add_argument("--iql", default="iql_muestreada", help="política que se compara con los clasificadores")
    parser.add_argument("--salida", default=str(RAIZ / "outputs" / "results" / "e1_pareado"), help="ruta sin extensión")
    args = parser.parse_args(argv)

    metricas = juntar_metricas([Path(c) for c in args.corridas])
    tabla = tabla_pareada(metricas, args.contra)
    iql = tabla_contra_clasificadores(metricas, args.iql) if args.iql in set(metricas["politica"]) else None
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida.with_suffix(".csv"), index=False)
    salida.with_suffix(".md").write_text(a_markdown(tabla, args.contra, iql, args.iql), encoding="utf-8")
    if iql is not None and len(iql):
        iql.to_csv(salida.with_name(salida.name + "_iql_vs_clasificadores.csv"), index=False)
    print(salida.with_suffix(".md").read_text(encoding="utf-8"))
    return salida.with_suffix(".md")


if __name__ == "__main__":
    main()
