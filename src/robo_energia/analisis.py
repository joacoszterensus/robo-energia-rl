"""Funciones puras para leer y resumir las corridas del pueblo grande."""

import csv
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .evaluacion import diferencia_pareada, media_por_pueblo, nombre_muestreada
from .pueblo import NOMBRE_FEATURE_MEMORIA
from .registro import cargar_config

REFERENCIAS = ("azar", "criterio", "criterio_e0", "oraculo")
COMPARADOR_PRINCIPAL = "criterio_e0"  # el criterio sin azar (ε = 0): lo que haría una cooperativa
MODOS = ("greedy", "muestreada", "argmax_q")
TAU_POR_DEFECTO = 0.7
INDICADORES_COMPORTAMIENTO = ("denuncia", "antecedente", "memoria_sin_antecedente")
METRICAS_PAREADAS = {
    "aciertos_pct": ("Aciertos (%)", "puntos"),
    "infractores_distintos": ("Infractores distintos", "casas"),
    "pct_tramos_encontrados": ("Tramos de robo encontrados (%)", "puntos"),
    "semanas_hasta_encontrar_censurada": ("Demora censurada (semanas)", "semanas"),
    "hallazgos": ("Hallazgos", "casas"),  # #60: las tres solo aparecen si la referencia tiene datos
    "inspecciones": ("Inspecciones", "visitas"),
    "recompensa_economica_total": ("Resultado neto (ARS)", "ARS"),
    "resultado_inspecciones_ars": ("Resultado de inspecciones (ARS)", "ARS"),
}
METRICAS_CONTRA_CLASIFICADORES = (
    "aciertos_pct", "infractores_distintos", "recompensa_economica_total",
    "hallazgos", "inspecciones", "resultado_inspecciones_ars",
)
METRICAS_RECOMPENSA = {
    "aciertos_pct": "Aciertos cada 100 inspecciones",
    "cobro_kwh_total": "Cobro (kWh)",
    "resultado_inspecciones_ars": "Resultado de inspecciones (ARS)",
    "recompensa_economica_total": "Resultado neto (ARS)",
    "pct_tramos_encontrados": "Tramos encontrados (%)",
}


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


def tabla_markdown(tabla: pd.DataFrame) -> str:
    """Tabla en Markdown; sin `tabulate` instalado la arma a mano."""
    try:
        return tabla.to_markdown()
    except ImportError:
        columnas = [tabla.index.name or "", *map(str, tabla.columns)]
        lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
        for indice, fila in zip(tabla.index, tabla.values):
            lineas.append("| " + " | ".join([str(indice), *map(str, fila)]) + " |")
        return "\n".join(lineas)


# --- Diferencias pareadas por pueblo contra una política de referencia (E1) --------------------------


def metricas_en_corte(carpeta: Path, metricas: pd.DataFrame) -> pd.DataFrame:
    """Cambia las filas del modelo final por las del corte elegido en validación (#63).

    Para cada política de `corte_validacion.csv` toma, de `cortes_metricas.csv`, las filas de su
    `paso_elegido`. Sin esos archivos devuelve `metricas` igual.
    """
    ruta_corte = Path(carpeta) / "corte_validacion.csv"
    if not ruta_corte.exists():
        return metricas
    corte = pd.read_csv(ruta_corte)
    cortes = pd.read_csv(Path(carpeta) / "cortes_metricas.csv")
    resultado = metricas[~metricas["politica"].isin(corte["politica"])]
    tablas = [resultado]
    for _, fila in corte.iterrows():
        elegidas = cortes[(cortes["politica"] == fila["politica"]) & (cortes["paso"] == fila["paso_elegido"])]
        if elegidas.empty:
            raise ValueError(
                f"{carpeta}: cortes_metricas.csv no tiene {fila['politica']} en el paso {fila['paso_elegido']}."
            )
        tablas.append(elegidas)
    return pd.concat(tablas, ignore_index=True)


def juntar_metricas(carpetas: list[Path], en_corte: bool = False) -> pd.DataFrame:
    """Concatena los metricas.csv; una fila repetida (referencias) se queda una sola vez.

    Con `en_corte`, las políticas con corte elegido en validación usan las métricas de ese corte.
    """
    tablas = []
    for carpeta in carpetas:
        ruta = Path(carpeta) / "metricas.csv"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}.")
        tabla = pd.read_csv(ruta)
        if en_corte:
            tabla = metricas_en_corte(carpeta, tabla)
        tablas.append(tabla)
    metricas = pd.concat(tablas, ignore_index=True)
    if "semilla_modelo" not in metricas:
        metricas["semilla_modelo"] = np.nan
    return metricas.drop_duplicates(["politica", "semilla_modelo", "semilla_pueblo"], keep="first")


def _con_datos(metricas: pd.DataFrame, politica: str, metrica: str) -> bool:
    return metrica in metricas and bool(media_por_pueblo(metricas, politica, metrica))


def tabla_pareada(metricas: pd.DataFrame, contra: str = COMPARADOR_PRINCIPAL) -> pd.DataFrame:
    """Una fila por política: media absoluta y diferencia contra `contra` ± IC95 por métrica."""
    if contra not in set(metricas["politica"]):
        raise ValueError(f"La política de referencia '{contra}' no está en las métricas.")
    metricas_usadas = []
    for metrica in METRICAS_PAREADAS:
        if _con_datos(metricas, contra, metrica):
            metricas_usadas.append(metrica)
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


def tabla_valor_datos(corridas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """#46: media por pueblo y diferencia contra el criterio del brazo y la misma política de base.

    Cada IC95 es el margen ± de la diferencia, sobre los pueblos comunes. Si una política no
    tiene par en base, quedan vacías la diferencia y el IC95 para esa comparación.
    """
    if "base" not in corridas:
        raise ValueError("Falta la corrida del brazo base.")
    base = corridas["base"]
    metricas_usadas = ("aciertos_pct", "infractores_distintos")
    for brazo, metricas in corridas.items():
        faltan = {"politica", "semilla_pueblo", *metricas_usadas} - set(metricas)
        if faltan:
            raise ValueError(f"{brazo}: faltan columnas en metricas.csv: {', '.join(sorted(faltan))}.")
        if "criterio" not in set(metricas["politica"]):
            raise ValueError(f"{brazo}: falta la política criterio en metricas.csv.")
    filas = []
    for brazo, metricas in corridas.items():
        for politica in _orden_politicas(metricas["politica"]):
            fila = {"brazo": brazo, "politica": politica}
            for metrica in metricas_usadas:
                propias = media_por_pueblo(metricas, politica, metrica)
                fila[f"{metrica}_media"] = float(np.mean(list(propias.values()))) if propias else np.nan
                for sufijo, tabla, referencia in (("criterio", metricas, "criterio"), ("base", base, politica)):
                    otras = media_por_pueblo(tabla, referencia, metrica)
                    diferencia = {"media": np.nan, "ic95": np.nan, "n_pueblos": 0}
                    if propias.keys() & otras.keys():
                        diferencia = diferencia_pareada(metricas, politica, referencia, metrica, metricas_b=tabla)
                    fila[f"{metrica}_dif_{sufijo}"] = diferencia["media"]
                    fila[f"{metrica}_ic95_{sufijo}"] = diferencia["ic95"]
                    fila[f"{metrica}_n_pueblos_{sufijo}"] = diferencia["n_pueblos"]
            filas.append(fila)
    return pd.DataFrame(filas)


def tabla_contra_clasificadores(metricas: pd.DataFrame, politica: str, todos: bool = False) -> pd.DataFrame:
    """`politica` menos cada clasificador (con `todos`, también los sin la regla; si no, solo `_sin_revisita`), por pueblo."""
    filas = []
    for clasificador in dict.fromkeys(metricas["politica"]):
        if not clasificador.startswith("clf_"):
            continue
        if not todos and not clasificador.endswith("_sin_revisita"):
            continue
        fila: dict = {"contra": clasificador}
        for m in METRICAS_CONTRA_CLASIFICADORES:
            if not (_con_datos(metricas, politica, m) and _con_datos(metricas, clasificador, m)):
                continue
            d = diferencia_pareada(metricas, politica, clasificador, m)
            fila.update({f"{m}_dif": d["media"], f"{m}_ic95": d["ic95"]})
            fila["n_pueblos"] = d["n_pueblos"]
        filas.append(fila)
    return pd.DataFrame(filas)


def _num(x: float, signo: bool = False) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{x:+.1f}".replace(".", ",") if signo else f"{x:.1f}".replace(".", ",")


def _celda_pareada(media: float, dif: float, ic: float) -> str:
    if not np.isfinite(dif):
        return _num(media)
    return f"{_num(media)} ({_num(dif, True)} ± {_num(ic)})"


def pareada_a_markdown(tabla: pd.DataFrame, contra: str, iql: pd.DataFrame | None, politica_iql: str) -> str:
    metricas = []
    for metrica in METRICAS_PAREADAS:
        if f"{metrica}_media" in tabla:
            metricas.append(metrica)
    titulos = []
    for metrica in metricas:
        titulos.append(METRICAS_PAREADAS[metrica][0])
    n = int(tabla["n_pueblos"].dropna().iloc[0]) if tabla["n_pueblos"].notna().any() else 0
    lineas = [
        f"Media absoluta y, entre paréntesis, diferencia contra `{contra}` ± IC95 pareado por pueblo "
        f"(t de {n - 1} gl sobre {n} pueblos evaluados; semillas promediadas dentro de cada pueblo).",
        "",
        "| Política | " + " | ".join(titulos) + " |",
        "|---|" + "---:|" * len(metricas),
    ]
    for _, f in tabla.iterrows():
        celdas = []
        for m in metricas:
            celdas.append(_celda_pareada(f[f"{m}_media"], f[f"{m}_dif"], f[f"{m}_ic95"]))
        lineas.append(f"| `{f['politica']}` | " + " | ".join(celdas) + " |")
    if "semanas_hasta_encontrar_censurada" not in metricas:
        lineas += ["", "La demora con censura no se muestra: las corridas no tienen la columna `semanas_hasta_encontrar_censurada`."]
    if iql is not None and len(iql):
        neto = "recompensa_economica_total_dif" in iql
        encabezado = "| Contra | Aciertos (puntos) | Infractores distintos |" + (" Resultado neto (M ARS) |" if neto else "")
        lineas += [
            "", f"`{politica_iql}` menos cada clasificador comparado (diferencia ± IC95 pareado):", "",
            encabezado, "|---|---:|---:|" + ("---:|" if neto else ""),
        ]
        for _, f in iql.iterrows():
            linea = (
                f"| `{f['contra']}` | {_num(f['aciertos_pct_dif'], True)} ± {_num(f['aciertos_pct_ic95'])} "
                f"| {_num(f['infractores_distintos_dif'], True)} ± {_num(f['infractores_distintos_ic95'])} |"
            )
            if neto:
                linea += f" {_num(f['recompensa_economica_total_dif'] / 1e6, True)} ± {_num(f['recompensa_economica_total_ic95'] / 1e6)} |"
            lineas.append(linea)
    return "\n".join(lineas) + "\n"


# --- IQL muestreada con cada recompensa contra las referencias (E6) ----------------------------------


def _filas_de_recompensa(recompensa: str, ruta: Path, con_referencias: bool) -> list[dict]:
    """Las filas de IQL muestreada de una corrida y, si corresponde, las de las referencias."""
    resumen = {}
    with (ruta / "resumen.csv").open(encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            resumen[fila["politica"]] = fila
    politicas = ["iql_muestreada"]
    if con_referencias:
        politicas += REFERENCIAS
    filas = []
    for politica in politicas:
        try:
            fila = resumen[politica]
            nueva = {
                "recompensa": recompensa if politica == "iql_muestreada" else "",
                "politica": politica, "corrida": str(ruta),
                "n_semillas": fila["n_semillas"], "n_pueblos": fila["n_pueblos"],
            }
            for metrica in METRICAS_RECOMPENSA:
                for estadistico in ("media", "ic95"):
                    nueva[f"{metrica}_{estadistico}"] = fila[f"{metrica}_{estadistico}"]
        except KeyError as error:
            raise ValueError(f"Falta {error} en {ruta / 'resumen.csv'}.") from error
        filas.append(nueva)
    return filas


def comparar_recompensas(corridas: list[Path]) -> list[dict]:
    """Medias e IC del resumen de IQL muestreada en cada recompensa y de las referencias.

    Si se repite una recompensa se usa la última corrida indicada. Las referencias salen de una sola corrida.
    """
    por_recompensa = {}
    for ruta in corridas:
        por_recompensa[cargar_config(ruta / "config.yaml")["recompensa"]] = ruta
    filas = []
    for recompensa, ruta in por_recompensa.items():
        filas += _filas_de_recompensa(recompensa, ruta, con_referencias=not filas)
    return sorted(filas, key=lambda fila: not fila["recompensa"])


def _numero(valor: float) -> str:
    return f"{valor:,.2f}".translate(str.maketrans(",.", ".,"))


def _celda_recompensa(fila: dict, metrica: str) -> str:
    media, margen = float(fila[f"{metrica}_media"]), float(fila[f"{metrica}_ic95"])
    if math.isfinite(margen):
        return f"{_numero(media)} ± {_numero(margen)}"
    return _numero(media) if math.isfinite(media) else "—"


def recompensas_a_markdown(filas: list[dict]) -> str:
    lineas = [
        "Medias por episodio. Donde figura ±, indica el margen del IC del 95 % entre semillas.",
        "",
        "| Recompensa o referencia | " + " | ".join(METRICAS_RECOMPENSA.values()) + " |",
        "|---|" + "---:|" * len(METRICAS_RECOMPENSA),
    ]
    for fila in filas:
        celdas = [fila["recompensa"] or fila["politica"]]
        for metrica in METRICAS_RECOMPENSA:
            celdas.append(_celda_recompensa(fila, metrica))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


# --- Qué casas elige cada política ---------------------------------------------------------------------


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
        for indicador in INDICADORES_COMPORTAMIENTO:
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


def _formatear_valor(valor) -> str:
    if pd.isna(valor):
        return "—"
    return valor if isinstance(valor, str) else f"{valor:.2f}".replace(".", ",")


def comportamiento_a_markdown(resumen: pd.DataFrame) -> str:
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

    titulos = []
    for titulo, _ in columnas:
        titulos.append(titulo)
    lineas = [
        "| " + " | ".join(titulos) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(columnas) - 1)) + " |",
    ]
    for fila in resumen.to_dict("records"):
        celdas = []
        for _, claves in columnas:
            valores = []
            for clave in claves:
                valores.append(_formatear_valor(fila[clave]))
            celdas.append(" / ".join(valores))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


# --- Greedy contra muestreada: temperatura, soporte y quintiles (#44) ------------------------------------

METRICAS_TEMPERATURA = ("aciertos_pct", "infractores_distintos")


def metricas_por_episodio(visitas: pd.DataFrame) -> pd.DataFrame:
    """Aciertos e infractores distintos de cada episodio, desde las visitas: lo mismo que `correr_episodio`."""
    filas = []
    claves = ["politica", "semilla_modelo", "semilla_pueblo"]
    for (politica, semilla_modelo, semilla_pueblo), grupo in visitas.groupby(claves, dropna=False, sort=False):
        hallazgos = grupo[grupo["hallazgo"].astype(bool)]
        filas.append({
            "politica": politica, "semilla_modelo": semilla_modelo, "semilla_pueblo": semilla_pueblo,
            "aciertos_pct": 100 * grupo["hallazgo"].astype(bool).mean(),
            "infractores_distintos": hallazgos["casa"].nunique(),
        })
    return pd.DataFrame(filas)


def tabla_temperaturas(episodios: pd.DataFrame, metodos: list[str], temperaturas: list[float]) -> pd.DataFrame:
    """Por método, greedy (temperatura 0) y muestreada con cada T: media por pueblo y diferencia pareada contra T = 1.

    T = 1 es la política oficial; las demás son sensibilidad en validación (#44).
    """
    presentes = set(episodios["politica"])
    todas = sorted(set(temperaturas) | {1.0})
    filas = []
    for metodo in metodos:
        oficial = nombre_muestreada(metodo)
        candidatas = [(f"{metodo}_greedy", 0.0)]
        for temperatura in todas:
            candidatas.append((nombre_muestreada(metodo, temperatura), temperatura))
        for politica, temperatura in candidatas:
            if politica not in presentes or oficial not in presentes:
                continue
            fila = {"metodo": metodo, "politica": politica, "temperatura": temperatura}
            for metrica in METRICAS_TEMPERATURA:
                medias = media_por_pueblo(episodios, politica, metrica)
                diferencia = diferencia_pareada(episodios, politica, oficial, metrica)
                fila[f"{metrica}_media"] = float(np.mean(list(medias.values())))
                fila[f"{metrica}_dif"] = diferencia["media"]
                fila[f"{metrica}_ic95"] = diferencia["ic95"]
                fila["n_pueblos"] = diferencia["n_pueblos"]
            filas.append(fila)
    return pd.DataFrame(filas)


def _fila_soporte(politica: str, subconjunto: str, visitas: pd.DataFrame) -> dict:
    """Propensión relativa del criterio (π_β·n; 1 = azar), memoria y antecedente de las casas elegidas."""
    fila = {"politica": politica, "visitas": subconjunto, "n_visitas": len(visitas)}
    for columna, sufijo in (("prop_criterio_e0", "e0"), ("prop_criterio", "eps")):
        relativa = (visitas[columna] * visitas["n_disponibles"]).dropna()
        fila[f"log10_prop_relativa_{sufijo}_mediana"] = float(np.log10(relativa).median())
        fila[f"prop_bajo_azar_{sufijo}_pct"] = 100 * float((relativa < 1).mean())
    fila["con_memoria_pct"] = np.nan
    fila["memoria_media"] = np.nan
    if NOMBRE_FEATURE_MEMORIA in visitas:
        fila["con_memoria_pct"] = 100 * float((visitas[NOMBRE_FEATURE_MEMORIA] > 0).mean())
        fila["memoria_media"] = float(visitas[NOMBRE_FEATURE_MEMORIA].mean())
    fila["antecedente_pct"] = np.nan
    if "antecedente" in visitas:
        fila["antecedente_pct"] = 100 * float(visitas["antecedente"].astype(bool).mean())
    fila["memoria_sin_antecedente_pct"] = np.nan
    if "memoria_sin_antecedente" in visitas:
        fila["memoria_sin_antecedente_pct"] = 100 * float(visitas["memoria_sin_antecedente"].astype(bool).mean())
    fila["aciertos_pct"] = 100 * float(visitas["hallazgo"].astype(bool).mean())
    return fila


def tabla_soporte(visitas: pd.DataFrame) -> pd.DataFrame:
    """Por política, una fila con todas las visitas y otra con las primeras (#44, hipótesis de soporte)."""
    filas = []
    for politica, grupo in visitas.groupby("politica", sort=False):
        filas.append(_fila_soporte(politica, "todas", grupo))
        filas.append(_fila_soporte(politica, "primeras", grupo[~grupo["revisita"].astype(bool)]))
    return pd.DataFrame(filas)


def tabla_quintiles(visitas: pd.DataFrame, politicas: list[str], columna: str, n: int = 5) -> pd.DataFrame:
    """Aciertos en las primeras visitas por quintil de `columna`, con bordes comunes a `politicas` (#44, hipótesis 2).

    Las visitas sin dato (balance no disponible) quedan afuera.
    """
    todas = set(visitas["politica"])
    presentes = []
    for politica in politicas:
        if politica in todas:
            presentes.append(politica)
    elegidas = visitas[visitas["politica"].isin(presentes)]
    primeras = elegidas[~elegidas["revisita"].astype(bool) & np.isfinite(elegidas[columna])]
    quintil, bordes = pd.qcut(primeras[columna], n, labels=False, retbins=True, duplicates="drop")
    primeras = primeras.assign(quintil=quintil + 1)
    filas = []
    for politica in presentes:
        de_la_politica = primeras[primeras["politica"] == politica]
        episodios = elegidas[elegidas["politica"] == politica].groupby(
            ["semilla_modelo", "semilla_pueblo"], dropna=False
        ).ngroups
        for q in range(1, len(bordes)):
            en_quintil = de_la_politica[de_la_politica["quintil"] == q]
            aciertos = 100 * en_quintil["hallazgo"].astype(bool).mean() if len(en_quintil) else np.nan
            filas.append({
                "variable": columna, "politica": politica, "quintil": q, "desde": bordes[q - 1], "hasta": bordes[q],
                "visitas": len(en_quintil), "visitas_por_episodio": len(en_quintil) / episodios, "aciertos_pct": aciertos,
            })
    return pd.DataFrame(filas)
