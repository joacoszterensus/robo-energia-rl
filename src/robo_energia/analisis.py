"""Funciones puras para leer y resumir las corridas del pueblo grande."""

import re
from pathlib import Path

import pandas as pd
import yaml

REFERENCIAS = ("azar", "criterio", "oraculo")
MODOS = ("greedy", "muestreada", "argmax_q")
TAU_POR_DEFECTO = 0.7


def _leer_csv(ruta: Path) -> pd.DataFrame | None:
    return pd.read_csv(ruta) if ruta.exists() else None


def cargar_corrida(ruta: str | Path) -> dict | None:
    """Leer config y CSVs de una corrida; None si no tiene `resumen.csv` (corrida incompleta)."""
    ruta = Path(ruta)
    resumen = _leer_csv(ruta / "resumen.csv")
    if resumen is None:
        return None
    config = yaml.safe_load((ruta / "config.yaml").read_text(encoding="utf-8")) or {}
    historial = Path(str(config.get("historial", ""))).name
    coincide = re.search(r"e(\d{3})", historial)
    return {
        "ruta": ruta,
        "historial": historial,
        "epsilon": int(coincide.group(1)) / 100 if coincide else None,
        "vecinos": "sin_vecinos" not in historial,
        "metodos": config.get("metodos", {}),
        "resumen": resumen,
        "metricas": _leer_csv(ruta / "metricas.csv"),
        "valores": _leer_csv(ruta / "valores.csv"),
        "entrenamiento": _leer_csv(ruta / "entrenamiento.csv"),
    }


def info_politica(politica: str, metodos: dict) -> dict:
    """Separar `nombre_metodo` y `modo` de una política, con `tipo` y `tau` (solo IQL)."""
    if politica in REFERENCIAS:
        return {"nombre_metodo": politica, "modo": None, "tipo": None, "tau": None}
    nombre, modo = politica, None
    for candidato in MODOS:
        if politica.endswith("_" + candidato):
            nombre, modo = politica[: -len(candidato) - 1], candidato
            break
    tipo = metodos.get(nombre, {}).get("tipo")
    tau = float(metodos[nombre].get("tau", TAU_POR_DEFECTO)) if tipo == "iql" else None
    return {"nombre_metodo": nombre, "modo": modo, "tipo": tipo, "tau": tau}


def tabla_resultados(corridas: list[dict]) -> pd.DataFrame:
    """Concatenar los resúmenes con metadatos; las referencias quedan una sola vez por historial."""
    partes = []
    for corrida in corridas:
        tabla = corrida["resumen"].copy()
        filas_info = []
        for politica in tabla["politica"]:
            filas_info.append(info_politica(politica, corrida["metodos"]))
        info = pd.DataFrame(filas_info, index=tabla.index)
        tabla = pd.concat([tabla, info], axis=1)
        tabla.insert(0, "vecinos", corrida["vecinos"])
        tabla.insert(0, "epsilon", corrida["epsilon"])
        tabla.insert(0, "historial", corrida["historial"])
        partes.append(tabla)
    if not partes:
        return pd.DataFrame()
    # Si una (historial, política) aparece en varias corridas, queda la de la última corrida de la lista
    # (las carpetas empiezan con la fecha, así que ordenadas por nombre es la más reciente). Las
    # referencias se repiten en cada corrida del mismo historial y son idénticas.
    todo = pd.concat(partes, ignore_index=True).drop_duplicates(["historial", "politica"], keep="last")
    es_ref = todo["politica"].isin(REFERENCIAS)
    return pd.concat([todo[es_ref], todo[~es_ref]], ignore_index=True).sort_values(
        ["historial"], kind="stable", ignore_index=True
    )


def _orden_politicas(politicas) -> list[str]:
    """Primero las referencias que estén, después el resto en orden alfabético."""
    presentes = set(politicas)
    refs = []
    for referencia in REFERENCIAS:
        if referencia in presentes:
            refs.append(referencia)
    return refs + sorted(presentes - set(REFERENCIAS))


def formatear_tabla(tabla: pd.DataFrame, metrica: str = "aciertos_pct") -> pd.DataFrame:
    """Pivote política × historial con celdas "media ± desvío entre semillas" (1 decimal)."""
    texto = tabla[f"{metrica}_media"].map("{:.1f}".format) + " ± " + tabla[f"{metrica}_desvio_semillas"].map("{:.1f}".format)
    pivote = pd.DataFrame({"politica": tabla["politica"], "historial": tabla["historial"], "celda": texto})
    pivote = pivote.pivot(index="politica", columns="historial", values="celda").fillna("")
    return pivote.loc[_orden_politicas(pivote.index)]


def sobreestimacion(valores: pd.DataFrame) -> pd.DataFrame:
    """Sesgo de Q (y de V) contra el retorno real, por (política, método); desvío entre semillas de modelo."""
    datos = valores[valores["q"].notna()].copy()
    datos["sesgo"] = datos["q"] - datos["retorno_real_desde_t"]
    tiene_v = datos["v"].notna().any()
    if tiene_v:
        datos["sesgo_v"] = datos["v"] - datos["retorno_real_desde_t"]
    filas = []
    for (politica, metodo), grupo in datos.groupby(["politica", "metodo"], sort=True):
        paso0 = grupo[grupo["paso"] == 0]
        por_semilla = grupo.groupby("semilla_modelo")["sesgo"].mean()
        fila = {
            "politica": politica,
            "metodo": metodo,
            "q_medio": grupo["q"].mean(),
            "retorno_real_medio": grupo["retorno_real_desde_t"].mean(),
            "sesgo": grupo["sesgo"].mean(),
            "sesgo_paso0": paso0["sesgo"].mean() if len(paso0) else float("nan"),
            "sesgo_desvio_semillas": float(por_semilla.std(ddof=1)) if len(por_semilla) > 1 else 0.0,
        }
        if tiene_v:
            fila["v_medio"] = grupo["v"].mean()
            fila["sesgo_v"] = grupo["sesgo_v"].mean()
        filas.append(fila)
    return pd.DataFrame(filas)


def neto_semanal(visitas: pd.DataFrame) -> pd.DataFrame:
    """Resultado neto acumulado por semana: media entre pueblos de cada semilla y después entre semillas.

    `visitas` es la tabla que devuelve `evaluar_comportamiento` (como DataFrame).
    """
    datos = visitas.copy()
    datos["semilla_modelo"] = datos["semilla_modelo"].astype("Int64").fillna(-1)
    claves = ["politica", "semilla_modelo", "semilla_pueblo"]
    por_semana = datos.groupby(claves + ["semana"], sort=False)["r_economica"].sum().reset_index()
    por_semana["neto_acumulado"] = por_semana.groupby(claves, sort=False)["r_economica"].cumsum()
    por_semilla = por_semana.groupby(["politica", "semilla_modelo", "semana"], sort=False)["neto_acumulado"].mean()
    resumen = por_semilla.groupby(["politica", "semana"], sort=False).agg(["mean", "std", "count"]).reset_index()
    resumen.columns = [
        "politica", "semana", "neto_acumulado_ars_media", "neto_acumulado_ars_desvio_semillas", "n_semillas",
    ]
    resumen["neto_acumulado_ars_desvio_semillas"] = resumen["neto_acumulado_ars_desvio_semillas"].fillna(0.0)
    return resumen
