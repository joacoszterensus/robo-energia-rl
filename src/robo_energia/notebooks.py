"""Figuras y tablas resumidas para los 4 notebooks de recorrido del proyecto.

Cada función lee CSV ya generados en `outputs/results/`, dibuja con
matplotlib siguiendo una paleta fija por familia de política, guarda el PNG en
`outputs/figures/p<N>_<nombre>.png` a 150 DPI y devuelve `(ruta_png, tabla)`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analisis import info_politica  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
RUTA_RESULTADOS = RAIZ / "outputs" / "results"
RUTA_FIGURAS = RAIZ / "outputs" / "figures"
DPI = 150

TEXTO_OSCURO = "#191919"
TEXTO_SUAVE = "#666666"
GRILLA = "#ebebeb"

# Fuentes de datos (no políticas): colores que no usa ninguna familia.
COLOR_SINTETICO = "#666666"
COLOR_REAL = "#6a4ce2"

COLORES_FAMILIA = {
    "iql": "#257de0",
    "criterio": "#f47230",
    "regla": "#f47230",
    "clasificador": "#00b894",
    "bc": "#f2a600",
    "dqn": "#ee7fac",
    "azar": "#9a9a9a",
    "oraculo": "#666666",
}

_ETIQUETAS = {
    "azar": "Azar",
    "criterio": "Criterio actual (ε = 5 %)",
    "criterio_e0": "Criterio sin exploración",
    "oraculo": "Oráculo",
    "regla_reincidentes": "Regla reincidentes",
    "regla_factura": "Regla factura baja",
    "regla_balance": "Regla balance + factura",
    "bc_greedy": "BC greedy",
    "bc_muestreada": "BC muestreada",
    "dqn_greedy": "DQN greedy",
    "iql_greedy": "IQL greedy",
    "iql_muestreada": "IQL muestreada",
    "iql_argmax_q": "IQL argmax Q",
    "clf_logistica_prob": "Logística (prob)",
    "clf_logistica_valor": "Logística (valor)",
    "clf_logistica_prob_sin_revisita": "Logística sin revisita",
    "clf_logistica_valor_sin_revisita": "Logística valor sin revisita",
    "clf_gbm_prob": "GBM (prob)",
    "clf_gbm_valor": "GBM (valor)",
    "clf_gbm_prob_sin_revisita": "GBM sin revisita",
    "clf_gbm_valor_sin_revisita": "GBM valor sin revisita",
}

_MESES_CORTOS = ("Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic")


def _fmt_es(valor: float, decimales: int = 1) -> str:
    """Formatea un número con coma decimal y punto de miles en castellano."""
    if not np.isfinite(valor):
        return "—"
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "_").replace(".", ",").replace("_", ".")


def _leer_csv(ruta: Path) -> pd.DataFrame:
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta el archivo requerido: {ruta}")
    return pd.read_csv(ruta)


def _etiqueta(politica: str) -> str:
    return _ETIQUETAS.get(politica, politica.replace("_", " "))


def _familia(politica: str) -> str:
    if politica in ("azar", "oraculo"):
        return politica
    if politica.startswith(("criterio", "regla")):
        return "criterio"
    if politica.startswith("clf_"):
        return "clasificador"
    if politica.startswith("iql"):
        return "iql"
    if politica.startswith("bc"):
        return "bc"
    if politica.startswith("dqn"):
        return "dqn"
    return "azar"


def _estilo_politica(politica: str) -> tuple[tuple[float, float, float, float], str, str | None]:
    """Devuelve (facecolor, edgecolor, hatch) respetando un color único por familia."""
    base = COLORES_FAMILIA[_familia(politica)]
    es_variante_suave = (
        politica.endswith("_greedy")
        or politica.endswith("_argmax_q")
        or politica in ("criterio_e0", "regla_reincidentes", "regla_factura", "regla_balance")
        or ("clf_gbm" in politica)
        or (politica.startswith("clf_") and not politica.endswith("_sin_revisita"))
    )
    if politica == "dqn_greedy":
        es_variante_suave = False
    trama = None
    if politica.endswith("_argmax_q"):
        trama = "///"
    elif politica.startswith("clf_") and not politica.endswith("_sin_revisita"):
        trama = "///"
    elif politica in ("regla_reincidentes", "regla_factura"):
        trama = "//"
    elif "valor" in politica and politica.startswith("clf_"):
        trama = ".."
    alpha = 0.55 if es_variante_suave else 0.92
    return to_rgba(base, alpha), base, trama


def _estilo_eje(ax, eje_grilla: str = "y") -> None:
    ax.set_facecolor("white")
    if eje_grilla:
        ax.grid(axis=eje_grilla, color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=TEXTO_SUAVE, labelsize=9)
    ax.xaxis.label.set_color(TEXTO_SUAVE)
    ax.yaxis.label.set_color(TEXTO_SUAVE)
    ax.title.set_color(TEXTO_OSCURO)


def _guardar(fig, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    fig.savefig(destino, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return destino


def _anotar_barras_h(ax, valores, errores=None, decimales: int = 1, sufijo: str = "", signo: bool = False) -> None:
    span = max(float(np.nanmax(np.abs(valores))) if len(valores) else 1.0, 1e-6)
    margen = 0.02 * span
    for i, val in enumerate(valores):
        if not np.isfinite(val):
            continue
        err = float(errores[i]) if errores is not None and np.isfinite(errores[i]) else 0.0
        txt = _fmt_es(val, decimales) + sufijo
        if signo and val > 0:
            txt = "+" + txt
        if val >= 0:
            ax.text(val + err + margen, i, txt, va="center", ha="left", fontsize=8.5, color=TEXTO_OSCURO)
        else:
            ax.text(val - err - margen, i, txt, va="center", ha="right", fontsize=8.5, color=TEXTO_OSCURO)


def _anotar_barras_v(ax, barras, errores=None, decimales: int = 1, sufijo: str = "") -> None:
    ymax = ax.get_ylim()[1]
    ymin = ax.get_ylim()[0]
    margen = 0.02 * max(ymax - ymin, 1e-6)
    for i, barra in enumerate(barras):
        val = barra.get_height()
        if not np.isfinite(val):
            continue
        err = float(errores[i]) if errores is not None and np.isfinite(errores[i]) else 0.0
        x = barra.get_x() + barra.get_width() / 2
        txt = _fmt_es(val, decimales) + sufijo
        if val >= 0:
            ax.text(x, val + err + margen, txt, va="bottom", ha="center", fontsize=8.5, color=TEXTO_OSCURO)
        else:
            ax.text(x, val - err - margen, txt, va="top", ha="center", fontsize=8.5, color=TEXTO_OSCURO)


def _limpiar_desvio(df: pd.DataFrame, col_desvio: str) -> np.ndarray:
    if col_desvio not in df.columns:
        return np.zeros(len(df))
    desv = df[col_desvio].fillna(0.0).to_numpy(dtype=float)
    if "n_semillas" in df.columns:
        desv = np.where(df["n_semillas"].to_numpy() > 1, desv, 0.0)
    return np.where(desv > 1e-9, desv, 0.0)


def _cargar_e1_combinado(resultados: Path) -> pd.DataFrame:
    """Reúne e005 desde resultados_pueblo, referencias, reglas y clasificador."""
    pueblo = _leer_csv(resultados / "resultados_pueblo.csv")
    pueblo_e005 = pueblo[pueblo["historial"] == "e005"].copy() if "historial" in pueblo.columns else pueblo.copy()
    ref = _leer_csv(resultados / "referencias_e005.csv")
    reg = _leer_csv(resultados / "reglas_e005.csv")
    clf = _leer_csv(resultados / "clasificador_e005.csv")
    # Prioridad: referencias (más columnas) > reglas > pueblo > clasificador.
    todo = pd.concat([clf, pueblo_e005, reg, ref], ignore_index=True)
    return todo.drop_duplicates("politica", keep="last").reset_index(drop=True)


def _cargar_e1_economico(resultados: Path) -> pd.DataFrame:
    """Como `_cargar_e1_combinado`, pero con la corrida completa de E1 que ya registra el cobro (#14).

    `pueblo_e005_completo.csv` y `clasificador_e005_completo.csv` son los resúmenes de
    runs/20261130T022529Z_pueblo_e005 y runs/20261130T030814Z_clasificador_e005.
    """
    pueblo = _leer_csv(resultados / "pueblo_e005_completo.csv")
    clf = _leer_csv(resultados / "clasificador_e005_completo.csv")
    ref = _leer_csv(resultados / "referencias_e005.csv")
    reg = _leer_csv(resultados / "reglas_e005.csv")
    todo = pd.concat([clf, pueblo, reg, ref], ignore_index=True)
    return todo.drop_duplicates("politica", keep="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Parte 1 · ¿Cómo es el pueblo que simulamos y qué ve la cooperativa?
# ---------------------------------------------------------------------------


def consumo_mensual(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Compara distribución por hogar (escala log) y estacionalidad: sintético vs ECD-UY."""
    muestra = _leer_csv(resultados / "p1_consumos_muestra.csv")
    est_sint = _leer_csv(resultados / "p1_estacionalidad_sintetica.csv").sort_values("mes_calendario")
    ecd_est = _leer_csv(resultados / "ecd_uy_estadisticas.csv")
    est_ecd = ecd_est[ecd_est["metrica"] == "estacionalidad_kwh"].copy()
    est_ecd["mes_calendario"] = est_ecd["mes_calendario"].astype(int)
    est_ecd = est_ecd.sort_values("mes_calendario")

    sint = muestra.loc[muestra["fuente"] == "sintetico", "consumo_medio_kwh"].to_numpy(dtype=float)
    ecd = muestra.loc[muestra["fuente"] == "ecd_uy", "consumo_medio_kwh"].to_numpy(dtype=float)
    sint = sint[sint > 0]
    ecd = ecd[ecd > 0]

    fig, (ax_dist, ax_est) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")

    lo = max(1.0, float(np.log10(max(min(sint.min(), ecd.min()), 10.0))))
    hi = float(np.log10(max(sint.max(), ecd.max()) * 1.05))
    bins = np.linspace(lo, hi, 30)
    for datos, etiqueta, color in (
        (np.log10(sint), "Sintético", COLOR_SINTETICO),
        (np.log10(ecd), "ECD-UY (real)", COLOR_REAL),
    ):
        pesos = np.full(datos.shape, 100.0 / datos.size)
        ax_dist.hist(
            datos, bins=bins, weights=pesos, histtype="stepfilled",
            facecolor=to_rgba(color, 0.22), edgecolor=color, linewidth=1.8, label=etiqueta,
        )
        med = float(np.median(datos))
        ax_dist.axvline(med, color=color, linestyle="--", linewidth=1.2)
    ticks_kwh = [10, 30, 100, 300, 1000, 3000]
    ticks_vis = [np.log10(t) for t in ticks_kwh if lo - 0.1 <= np.log10(t) <= hi + 0.1]
    labels_vis = [_fmt_es(t, 0) for t in ticks_kwh if lo - 0.1 <= np.log10(t) <= hi + 0.1]
    if ticks_vis:
        ax_dist.set_xticks(ticks_vis, labels_vis)
    ax_dist.set(
        title="ECD-UY es más disperso entre hogares",
        xlabel="Consumo medio mensual por hogar (kWh/mes, escala log)",
        ylabel="% de hogares",
        xlim=(lo - 0.05, hi + 0.05),
    )
    _estilo_eje(ax_dist, "y")
    ax_dist.legend(frameon=False, loc="upper left")

    meses_s = est_sint["mes_calendario"].to_numpy(dtype=int)
    vals_s = est_sint["consumo_medio_kwh"].to_numpy(dtype=float)
    meses_e = est_ecd["mes_calendario"].to_numpy(dtype=int)
    vals_e = est_ecd["valor"].to_numpy(dtype=float)

    ax_est.plot(meses_s, vals_s, marker="o", linewidth=2.2, color=COLOR_SINTETICO, label="Sintético (pico ene)")
    ax_est.plot(meses_e, vals_e, marker="s", linewidth=2.2, color=COLOR_REAL, label="ECD-UY (pico jul)")
    pico_s_i = int(np.argmax(vals_s))
    pico_e_i = int(np.argmax(vals_e))
    ax_est.annotate(
        f"{_fmt_es(vals_s[pico_s_i], 0)} kWh", (meses_s[pico_s_i], vals_s[pico_s_i]),
        xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=COLOR_SINTETICO,
    )
    ax_est.annotate(
        f"{_fmt_es(vals_e[pico_e_i], 0)} kWh", (meses_e[pico_e_i], vals_e[pico_e_i]),
        xytext=(-16, 8), textcoords="offset points", fontsize=8.5, color=COLOR_REAL,
    )
    ax_est.set_xticks(range(1, 13), _MESES_CORTOS)
    ax_est.set(
        title="El sintético pica en enero y ECD-UY en julio",
        xlabel="Mes del año",
        ylabel="Consumo medio (kWh/mes)",
        ylim=(0, max(vals_s.max(), vals_e.max()) * 1.18),
    )
    _estilo_eje(ax_est, "y")
    ax_est.legend(frameon=False, loc="lower right")

    fig.suptitle(
        "Consumo mensual: hogares reales (ECD-UY) vs generador sintético",
        fontsize=12.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p1_consumo_mensual.png")

    ecd_media = ecd_est.loc[ecd_est["metrica"] == "consumo_medio_kwh", "valor"]
    ecd_mediana = ecd_est.loc[ecd_est["metrica"] == "consumo_mediano_kwh", "valor"]
    resumen = pd.DataFrame([
        {
            "fuente": "Sintético (muestra 2.000 hogares)",
            "media_kwh": round(float(sint.mean()), 1),
            "mediana_kwh": round(float(np.median(sint)), 1),
            "mes_pico": _MESES_CORTOS[int(meses_s[pico_s_i]) - 1],
            "pico_kwh": round(float(vals_s[pico_s_i]), 1),
            "mes_valle": _MESES_CORTOS[int(meses_s[int(np.argmin(vals_s))]) - 1],
            "valle_kwh": round(float(vals_s.min()), 1),
        },
        {
            "fuente": "ECD-UY (10.000 hogares reales)",
            "media_kwh": round(float(ecd_media.iloc[0]) if len(ecd_media) else float(ecd.mean()), 1),
            "mediana_kwh": round(float(ecd_mediana.iloc[0]) if len(ecd_mediana) else float(np.median(ecd)), 1),
            "mes_pico": _MESES_CORTOS[int(meses_e[pico_e_i]) - 1],
            "pico_kwh": round(float(vals_e[pico_e_i]), 1),
            "mes_valle": _MESES_CORTOS[int(meses_e[int(np.argmin(vals_e))]) - 1],
            "valle_kwh": round(float(vals_e.min()), 1),
        },
    ])
    return ruta, resumen


def recetas_robo(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Grafica las 4 recetas de TDD2022 que alteran la suma mensual (2 de 6 no la cambian)."""
    datos = _leer_csv(resultados / "p1_recetas_robo.csv").sort_values("mes")
    meses = datos["mes"].to_numpy(dtype=int)

    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    ax.plot(
        meses, datos["real_kwh"], label="Consumo real",
        color=TEXTO_OSCURO, linewidth=2.6, zorder=5,
    )
    series = (
        ("h1_kwh", "h1 · factor fijo", COLORES_FAMILIA["iql"], "o", "-"),
        ("h2_kwh", "h2 · cortes mensuales", COLORES_FAMILIA["criterio"], "s", "-"),
        ("h3_kwh", "h3 · factor mensual", COLORES_FAMILIA["clasificador"], "^", "--"),
        ("h4_kwh", "h4 · techo sobre típico", COLORES_FAMILIA["bc"], "D", ":"),
    )
    for col, etiqueta, color, marcador, estilo in series:
        ax.plot(
            meses, datos[col], label=etiqueta, color=color,
            marker=marcador, markersize=4.5, linestyle=estilo, linewidth=1.7,
        )
    ax.set_xticks(meses, [_MESES_CORTOS[(m - 1) % 12] for m in meses])
    ax.set(
        title="Cuatro recetas de TDD2022 reducen la factura mensual (2 de 6 no cambian la suma del mes)",
        xlabel="Mes del año",
        ylabel="Energía mensual (kWh/mes)",
        ylim=(0, float(datos["real_kwh"].max()) * 1.14),
    )
    _estilo_eje(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=3, frameon=False)
    ruta = _guardar(fig, figuras / "p1_recetas_robo.png")

    real_tot = float(datos["real_kwh"].sum())
    filas = []
    for col, nombre in (
        ("real_kwh", "Consumo real"),
        ("h1_kwh", "h1 · factor fijo"),
        ("h2_kwh", "h2 · cortes mensuales"),
        ("h3_kwh", "h3 · factor mensual"),
        ("h4_kwh", "h4 · techo sobre típico"),
    ):
        tot = float(datos[col].sum())
        filas.append({
            "serie": nombre,
            "total_anual_kwh": round(tot, 1),
            "pct_facturado": round(100.0 * tot / real_tot, 1) if real_tot else float("nan"),
        })
    return ruta, pd.DataFrame(filas)


def senales_cooperativa(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Muestra qué dicen las denuncias semanales y el balance mensual del transformador."""
    sen = _leer_csv(resultados / "p1_senales.csv")
    bal = _leer_csv(resultados / "balance_transformador.csv")

    fig, (ax_den, ax_bal) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")

    den_df = sen[sen["grupo"].isin(["ladrones", "honestas"])].copy()
    den_df = den_df.set_index("grupo").loc[["ladrones", "honestas"]].reset_index()
    etiquetas_den = ["Casas que roban\n(5 % del pueblo)", "Casas honestas\n(95 % del pueblo)"]
    x = np.arange(len(den_df))
    w = 0.34
    b1 = ax_den.bar(
        x - w / 2, den_df["tasa_denuncia_pct"], width=w,
        color=COLORES_FAMILIA["criterio"], label="% con denuncia en la semana",
    )
    b2 = ax_den.bar(
        x + w / 2, den_df["fraccion_denuncias_pct"], width=w,
        color=to_rgba(COLORES_FAMILIA["criterio"], 0.42), edgecolor=COLORES_FAMILIA["criterio"],
        hatch="///", label="% de las denuncias totales",
    )
    ax_den.set_xticks(x, etiquetas_den)
    ax_den.set(
        title="Tres de cada cuatro denuncias son de casas honestas",
        ylabel="% por semana",
        ylim=(0, max(float(den_df["tasa_denuncia_pct"].max()), float(den_df["fraccion_denuncias_pct"].max())) * 1.22),
    )
    _estilo_eje(ax_den, "y")
    _anotar_barras_v(ax_den, b1, decimales=1, sufijo=" %")
    _anotar_barras_v(ax_den, b2, decimales=1, sufijo=" %")
    ax_den.legend(frameon=False, loc="upper left", fontsize=8.5)

    resumen_bal = bal.groupby("grupo", as_index=False)[["mediana_kwh", "p10_kwh", "p90_kwh"]].mean()
    orden_bal = [g for g in ("Sin infractores", "Con infractores") if g in set(resumen_bal["grupo"])]
    resumen_bal = resumen_bal.set_index("grupo").loc[orden_bal].reset_index()
    y_pos = np.arange(len(resumen_bal))
    colores_bal = [COLORES_FAMILIA["azar"], COLORES_FAMILIA["criterio"]]
    for i, fila in resumen_bal.iterrows():
        ax_bal.hlines(i, fila["p10_kwh"], fila["p90_kwh"], color=colores_bal[i], linewidth=4.0, alpha=0.35)
        ax_bal.scatter([fila["mediana_kwh"]], [i], color=colores_bal[i], s=90, zorder=4, label="Mediana (p10–p90)" if i == 1 else None)
        ax_bal.text(
            fila["mediana_kwh"], i + 0.16,
            f"Mediana {_fmt_es(fila['mediana_kwh'], 1)} kWh\n(p10 {_fmt_es(fila['p10_kwh'], 0)} a p90 {_fmt_es(fila['p90_kwh'], 0)})",
            ha="center", va="bottom", fontsize=8.5, color=TEXTO_OSCURO,
        )
    ax_bal.axvline(0, color="#999999", linestyle="--", linewidth=1.0)
    ax_bal.set_yticks(y_pos, resumen_bal["grupo"])
    ax_bal.set(
        title="El balance sube con robos, pero el ruido solapa zonas",
        xlabel="Balance mensual del transformador (kWh/mes)",
        ylim=(-0.45, len(resumen_bal) - 0.05),
    )
    xmin = float(resumen_bal["p10_kwh"].min())
    xmax = float(resumen_bal["p90_kwh"].max())
    ax_bal.set_xlim(xmin - 40, xmax + 45)
    _estilo_eje(ax_bal, "x")

    fig.suptitle(
        "Señales observables de la cooperativa: ruidosas pero informativas",
        fontsize=12.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p1_senales_cooperativa.png")

    filas = []
    for _, r in den_df.iterrows():
        filas.append({
            "senal": "Denuncia semanal",
            "grupo": r["grupo"],
            "valor": round(float(r["tasa_denuncia_pct"]), 1),
            "unidad": "% casas/semana",
        })
        filas.append({
            "senal": "Composición denuncias",
            "grupo": r["grupo"],
            "valor": round(float(r["fraccion_denuncias_pct"]), 1),
            "unidad": "% del total de denuncias",
        })
    for _, r in resumen_bal.iterrows():
        filas.append({
            "senal": "Balance transformador (mediana)",
            "grupo": r["grupo"],
            "valor": round(float(r["mediana_kwh"]), 1),
            "unidad": "kWh/mes",
        })
    return ruta, pd.DataFrame(filas)


def dinamica_pueblo(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Evolución semanal de ladrones activos durante 2 años con azar, criterio y oráculo."""
    datos = _leer_csv(resultados / "p1_dinamica_2anios.csv")
    fig, ax = plt.subplots(figsize=(9.2, 4.3), layout="constrained")

    filas_resumen = []
    for pol, etiqueta, color in (
        ("azar", "Azar", COLORES_FAMILIA["azar"]),
        ("criterio", "Criterio actual (ε = 5 %)", COLORES_FAMILIA["criterio"]),
        ("oraculo", "Oráculo", COLORES_FAMILIA["oraculo"]),
    ):
        g = datos[datos["politica"] == pol].sort_values("semana")
        if g.empty:
            continue
        sem = g["semana"].to_numpy(dtype=float)
        med = g["ladrones_activos_media"].to_numpy(dtype=float)
        desv = g["ladrones_activos_desvio"].to_numpy(dtype=float)
        ax.plot(sem, med, color=color, linewidth=2.2, label=etiqueta)
        ax.fill_between(sem, med - desv, med + desv, color=color, alpha=0.14)
        ax.text(sem[-1] + 1.2, med[-1], _fmt_es(med[-1], 1), va="center", fontsize=8.5, color=color)
        sem52 = g.loc[g["semana"] == 52, "ladrones_activos_media"]
        filas_resumen.append({
            "politica": etiqueta,
            "semana_1": round(float(med[0]), 1),
            "semana_52": round(float(sem52.iloc[0]) if len(sem52) else float(med[len(med) // 2]), 1),
            "semana_104": round(float(med[-1]), 1),
            "minimo": round(float(med.min()), 1),
        })

    ax.axvline(26, color="#bbbbbb", linestyle=":", linewidth=1.1)
    ax.text(27, 46, "Semana 26:\nvuelven los primeros\nfrenados (50 %)", fontsize=8, color=TEXTO_SUAVE)
    ax.set(
        title="Freno de 26 semanas y efecto vecinos bajan los ladrones activos según cuánto acierte la política",
        xlabel="Semana del episodio (2 años = 104 semanas)",
        ylabel="Ladrones activos (casas)",
        xlim=(1, float(datos["semana"].max()) + 6),
        ylim=(40, 108),
    )
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, loc="lower left")
    ruta = _guardar(fig, figuras / "p1_dinamica_pueblo.png")
    return ruta, pd.DataFrame(filas_resumen)


# ---------------------------------------------------------------------------
# Parte 2 · ¿Qué datos deja la forma actual de inspeccionar?
# ---------------------------------------------------------------------------


def visitas_criterio(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Composición de visitas del criterio y % de casas nunca visitadas en e000/e005/e020."""
    datos = _leer_csv(resultados / "p2_historial_visitas.csv").sort_values("epsilon")
    etiquetas = [f"{r['variante']}\n(ε = {_fmt_es(100 * r['epsilon'], 0)} %)" for _, r in datos.iterrows()]
    x = np.arange(len(datos))

    fig, (ax_comp, ax_nunca) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    w = 0.25
    b1 = ax_comp.bar(
        x - w, datos["pct_con_denuncia"], width=w,
        color=COLORES_FAMILIA["criterio"], label="Con denuncia",
    )
    b2 = ax_comp.bar(
        x, datos["pct_con_antecedente"], width=w,
        color=to_rgba(COLORES_FAMILIA["criterio"], 0.45), edgecolor=COLORES_FAMILIA["criterio"],
        hatch="///", label="Con antecedente",
    )
    b3 = ax_comp.bar(
        x + w, datos["pct_elegida_azar"], width=w,
        color=COLORES_FAMILIA["azar"], label="Elegidas al azar",
    )
    ax_comp.set_xticks(x, etiquetas)
    ax_comp.set(
        title="El criterio visita casi solo denuncias y reincidentes",
        ylabel="% de las visitas del historial",
        ylim=(0, 115),
    )
    _estilo_eje(ax_comp, "y")
    _anotar_barras_v(ax_comp, b1, decimales=1)
    _anotar_barras_v(ax_comp, b2, decimales=1)
    _anotar_barras_v(ax_comp, b3, decimales=1)
    ax_comp.legend(frameon=False, loc="upper right", fontsize=8.5)

    desv = datos["casas_nunca_visitadas_pct_desvio"].to_numpy(dtype=float)
    b4 = ax_nunca.bar(
        x, datos["casas_nunca_visitadas_pct_media"], yerr=desv, capsize=3, width=0.45,
        color=COLORES_FAMILIA["criterio"], error_kw={"ecolor": "#444444", "elinewidth": 1.0},
    )
    ax_nunca.set_xticks(x, etiquetas)
    ax_nunca.set(
        title="Casi 90 % de las casas no se visita nunca en 2 años",
        ylabel="% de casas del pueblo sin visitas",
        ylim=(0, 105),
    )
    _estilo_eje(ax_nunca, "y")
    _anotar_barras_v(ax_nunca, b4, errores=desv, decimales=1, sufijo=" %")

    fig.suptitle(
        "Qué queda registrado en 2 años de historial (50 pueblos × 312 visitas)",
        fontsize=12.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p2_visitas_criterio.png")

    tabla = pd.DataFrame({
        "variante": datos["variante"],
        "epsilon_pct": (100 * datos["epsilon"]).round(0).astype(int),
        "con_denuncia_pct": datos["pct_con_denuncia"].round(1),
        "con_antecedente_pct": datos["pct_con_antecedente"].round(1),
        "al_azar_pct": datos["pct_elegida_azar"].round(1),
        "nunca_visitadas_pct": datos["casas_nunca_visitadas_pct_media"].round(1),
    })
    return ruta, tabla


def aciertos_por_tipo(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Aciertos cada 100 visitas según tipo de visita en e000, e005 y e020."""
    datos = _leer_csv(resultados / "p2_historial_visitas.csv").sort_values("epsilon")
    etiquetas = [f"{r['variante']} (ε = {_fmt_es(100 * r['epsilon'], 0)} %)" for _, r in datos.iterrows()]
    x = np.arange(len(datos))

    fig, ax = plt.subplots(figsize=(8.8, 4.3), layout="constrained")
    w = 0.2
    series = (
        ("aciertos_pct_total", "Total historial", COLORES_FAMILIA["criterio"], None, 1.0),
        ("aciertos_pct_con_denuncia", "Con denuncia", COLORES_FAMILIA["criterio"], "//", 0.55),
        ("aciertos_pct_con_antecedente", "Con antecedente", COLORES_FAMILIA["criterio"], "..", 0.35),
        ("aciertos_pct_elegida_azar", "Elegida al azar", COLORES_FAMILIA["azar"], None, 0.9),
    )
    desplaz = (-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w)
    for dx, (col, nombre, color, trama, alpha) in zip(desplaz, series):
        vals = datos[col].fillna(0.0).to_numpy(dtype=float)
        barras = ax.bar(
            x + dx, vals, width=w, label=nombre,
            color=to_rgba(color, alpha), edgecolor=color, hatch=trama,
        )
        for i, barra in enumerate(barras):
            if np.isnan(datos[col].iloc[i]):
                continue
            ax.text(
                barra.get_x() + barra.get_width() / 2, vals[i] + 0.5,
                _fmt_es(vals[i], 1), ha="center", va="bottom", fontsize=8, color=TEXTO_OSCURO,
            )

    ax.set_xticks(x, etiquetas)
    ax.set(
        title="Las visitas con antecedente o denuncia aciertan ~20–24 %; las de azar ~4 %",
        ylabel="Aciertos cada 100 visitas",
        ylim=(0, 30),
    )
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, ncols=2, loc="upper right", fontsize=8.5)
    ruta = _guardar(fig, figuras / "p2_aciertos_por_tipo.png")

    tabla = pd.DataFrame({
        "variante": datos["variante"],
        "total_pct": datos["aciertos_pct_total"].round(2),
        "con_denuncia_pct": datos["aciertos_pct_con_denuncia"].round(2),
        "con_antecedente_pct": datos["aciertos_pct_con_antecedente"].round(2),
        "al_azar_pct": datos["aciertos_pct_elegida_azar"].round(2),
    })
    return ruta, tabla


def hueco_historial(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Compara visitas de e005 vs población en memoria alta/baja × antecedente sí/no."""
    todo = _leer_csv(resultados / "p2_hueco_historial.csv")
    datos = todo[todo["variante"] == "e005"].copy().reset_index(drop=True)
    y = np.arange(len(datos))

    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    h = 0.34
    ax.barh(
        y - h / 2, datos["poblacion_pct"], height=h,
        color=COLORES_FAMILIA["azar"], label="Población (casas-semana disponibles)",
    )
    ax.barh(
        y + h / 2, datos["visitas_pct"], height=h,
        color=COLORES_FAMILIA["criterio"], label="Visitas del historial (e005)",
    )
    total_vis = int(datos["visitas"].sum())
    for i, r in datos.iterrows():
        ax.text(
            r["poblacion_pct"] + 1.2, i - h / 2,
            f"{_fmt_es(r['poblacion_pct'], 2)} %", va="center", ha="left", fontsize=8.5, color=TEXTO_SUAVE,
        )
        ax.text(
            r["visitas_pct"] + 1.2, i + h / 2,
            f"{_fmt_es(r['visitas_pct'], 2)} % ({_fmt_es(r['visitas'], 0)} / {_fmt_es(total_vis, 0)})",
            va="center", ha="left", fontsize=8.5, color=TEXTO_OSCURO,
        )
    ax.set_yticks(y, datos["celda"])
    ax.invert_yaxis()
    ax.set(
        title="El hueco de e005: 'memoria alta sin antecedente' tiene solo 3 de 15.600 visitas",
        xlabel="Participación (%)",
        xlim=(0, 118),
    )
    _estilo_eje(ax, "x")
    ax.legend(frameon=False, loc="lower right")
    ruta = _guardar(fig, figuras / "p2_hueco_historial.png")

    tabla = datos[["celda", "visitas", "visitas_pct", "poblacion_pct", "aciertos_pct"]].copy()
    return ruta, tabla


def hueco_por_epsilon(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Visitas en la celda 'memoria alta sin antecedente' al variar ε en el historial."""
    todo = _leer_csv(resultados / "p2_hueco_historial.csv")
    datos = todo[
        todo["variante"].isin(["e000", "e005", "e020"])
        & (todo["memoria_alta"].astype(bool))
        & (~todo["antecedente"].astype(bool))
    ].copy().reset_index(drop=True)
    orden = {"e000": 0, "e005": 1, "e020": 2}
    datos["orden"] = datos["variante"].map(orden)
    datos = datos.sort_values("orden").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.6, 4.0), layout="constrained")
    x = np.arange(len(datos))
    barras = ax.bar(x, datos["visitas"], width=0.45, color=COLORES_FAMILIA["criterio"])
    for i, barra in enumerate(barras):
        v = int(datos["visitas"].iloc[i])
        pct = float(datos["visitas_pct"].iloc[i])
        ax.text(
            barra.get_x() + barra.get_width() / 2, v + 1.0,
            f"{v} visitas\n({_fmt_es(pct, 2)} %)",
            ha="center", va="bottom", fontsize=8.5, color=TEXTO_OSCURO,
        )
    etiquetas = [f"{v} (ε = {e})" for v, e in zip(datos["variante"], ("0 %", "5 %", "20 %"))]
    ax.set_xticks(x, etiquetas[:len(datos)])
    ax.set(
        title="Sin exploración no hay visitas en la celda del hueco; ε = 20 % suma 41",
        ylabel="Visitas en 'memoria alta sin antecedente' (sobre 15.600)",
        ylim=(0, max(float(datos["visitas"].max()), 5.0) * 1.28),
    )
    _estilo_eje(ax, "y")
    ruta = _guardar(fig, figuras / "p2_hueco_por_epsilon.png")

    tabla = datos[["variante", "visitas", "visitas_pct", "hallazgos", "aciertos_pct", "poblacion_pct"]].copy()
    return ruta, tabla


# ---------------------------------------------------------------------------
# Parte 3 · ¿Cuánto mejora cada método?
# ---------------------------------------------------------------------------


def e1_comparacion(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E1 (e005): aciertos cada 100 visitas e infractores distintos en dos paneles."""
    todo = _cargar_e1_combinado(resultados)
    reg = _leer_csv(resultados / "reglas_e005.csv")
    reglas_solo = reg[reg["politica"].str.startswith("regla_")]
    mejor_regla = (
        str(reglas_solo.sort_values("aciertos_pct_media", ascending=False)["politica"].iloc[0])
        if len(reglas_solo) else "regla_balance"
    )
    seleccion = [
        "oraculo",
        "iql_muestreada",
        "clf_logistica_prob_sin_revisita",
        "iql_greedy",
        "clf_gbm_prob_sin_revisita",
        "criterio_e0",
        mejor_regla,
        "bc_muestreada",
        "criterio",
        "clf_gbm_prob",
        "azar",
        "clf_logistica_prob",
        "dqn_greedy",
    ]
    datos = todo[todo["politica"].isin(seleccion)].copy()
    datos = datos.sort_values("aciertos_pct_media", ascending=False).reset_index(drop=True)
    y = np.arange(len(datos))

    fig, (ax_ac, ax_inf) = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True, layout="constrained")
    err_ac = _limpiar_desvio(datos, "aciertos_pct_desvio_semillas")
    err_inf = _limpiar_desvio(datos, "infractores_distintos_desvio_semillas")

    for i, r in datos.iterrows():
        fc, ec, hatch = _estilo_politica(r["politica"])
        ax_ac.barh(
            i, r["aciertos_pct_media"], xerr=err_ac[i] if err_ac[i] > 0 else None,
            height=0.62, color=fc, edgecolor=ec, hatch=hatch, capsize=2.5,
            error_kw={"ecolor": "#444444", "elinewidth": 1.0},
        )
        ax_inf.barh(
            i, r["infractores_distintos_media"], xerr=err_inf[i] if err_inf[i] > 0 else None,
            height=0.62, color=fc, edgecolor=ec, hatch=hatch, capsize=2.5,
            error_kw={"ecolor": "#444444", "elinewidth": 1.0},
        )

    etiquetas = [
        "Mejor regla a mano" if p == mejor_regla else _etiqueta(p)
        for p in datos["politica"]
    ]
    ax_ac.set_yticks(y, etiquetas)
    ax_ac.invert_yaxis()
    ax_ac.set(
        title="Aciertos cada 100 visitas",
        xlabel="Aciertos cada 100 visitas",
        xlim=(0, float(datos["aciertos_pct_media"].max()) * 1.18),
    )
    _estilo_eje(ax_ac, "x")
    _anotar_barras_h(ax_ac, datos["aciertos_pct_media"].to_numpy(), err_ac, decimales=1, sufijo=" %")

    ax_inf.set(
        title="Infractores distintos descubiertos (2 años)",
        xlabel="Infractores distintos (casas)",
        xlim=(0, float(datos["infractores_distintos_media"].max()) * 1.18),
    )
    _estilo_eje(ax_inf, "x")
    _anotar_barras_h(ax_inf, datos["infractores_distintos_media"].to_numpy(), err_inf, decimales=1)

    fig.suptitle(
        "E1 (e005): IQL muestreada acierta 30,1 % y supera a reglas, BC y clasificadores",
        fontsize=12.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p3_e1_comparacion.png")

    tabla = pd.DataFrame({
        "politica": datos["politica"],
        "etiqueta": etiquetas,
        "aciertos_pct_media": datos["aciertos_pct_media"].round(2),
        "aciertos_pct_desvio_semillas": err_ac.round(2),
        "infractores_distintos_media": datos["infractores_distintos_media"].round(1),
        "infractores_distintos_desvio_semillas": err_inf.round(2),
    })
    return ruta, tabla


def reglas_vs_iql(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Compara criterio sin exploración, las 3 reglas, logística sin revisita e IQL."""
    todo = _cargar_e1_combinado(resultados)
    orden = [
        "iql_muestreada",
        "clf_logistica_prob_sin_revisita",
        "criterio_e0",
        "regla_balance",
        "regla_reincidentes",
        "regla_factura",
    ]
    datos = todo[todo["politica"].isin(orden)].copy()
    datos["orden"] = datos["politica"].map({p: i for i, p in enumerate(orden)})
    datos = datos.sort_values("orden").reset_index(drop=True)
    y = np.arange(len(datos))
    err = _limpiar_desvio(datos, "aciertos_pct_desvio_semillas")

    fig, ax = plt.subplots(figsize=(8.8, 4.1), layout="constrained")
    for i, r in datos.iterrows():
        fc, ec, hatch = _estilo_politica(r["politica"])
        ax.barh(
            i, r["aciertos_pct_media"], xerr=err[i] if err[i] > 0 else None,
            height=0.55, color=fc, edgecolor=ec, hatch=hatch, capsize=3,
            error_kw={"ecolor": "#444444", "elinewidth": 1.0},
        )
    ax.set_yticks(y, [_etiqueta(p) for p in datos["politica"]])
    ax.invert_yaxis()
    ax.set(
        title="Ninguna regla a mano supera al criterio sin exploración (20,2 %); IQL llega a 30,1 %",
        xlabel="Aciertos cada 100 visitas",
        xlim=(0, float(datos["aciertos_pct_media"].max()) * 1.22),
    )
    _estilo_eje(ax, "x")
    _anotar_barras_h(ax, datos["aciertos_pct_media"].to_numpy(), err, decimales=1, sufijo=" %")
    ruta = _guardar(fig, figuras / "p3_reglas_vs_iql.png")

    tabla = pd.DataFrame({
        "politica": datos["politica"],
        "etiqueta": [_etiqueta(p) for p in datos["politica"]],
        "aciertos_pct_media": datos["aciertos_pct_media"].round(2),
        "aciertos_pct_desvio_semillas": err.round(2),
        "infractores_distintos_media": datos["infractores_distintos_media"].round(1),
    })
    return ruta, tabla


def e4_exploracion(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E4: aciertos vs ε del historial para criterio, BC muestreada, IQL muestreada y logística sin revisita."""
    sub = _cargar_e4(resultados, "clf_logistica_prob_sin_revisita")

    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    series = (
        ("iql_muestreada", "IQL muestreada", "o", "-"),
        ("clf_logistica_prob_sin_revisita", "Logística sin revisita", "s", "-"),
        ("bc_muestreada", "BC muestreada", "^", "--"),
        ("criterio", "Criterio del historial", "D", ":"),
    )
    for pol, nombre, marcador, ls in series:
        g = sub[sub["politica"] == pol].sort_values("epsilon")
        if g.empty:
            continue
        eps_pct = 100 * g["epsilon"].to_numpy(dtype=float)
        vals = g["aciertos_pct_media"].to_numpy(dtype=float)
        err = _limpiar_desvio(g, "aciertos_pct_desvio_semillas")
        color = COLORES_FAMILIA[_familia(pol)]
        ax.errorbar(
            eps_pct, vals, yerr=err if err.any() else None,
            color=color, marker=marcador, linestyle=ls, linewidth=2.2, capsize=3, label=nombre,
        )
        for x_v, y_v in zip(eps_pct, vals):
            desp_y = 6 if pol != "criterio" else -13
            ax.annotate(_fmt_es(y_v, 1), (x_v, y_v), xytext=(0, desp_y), textcoords="offset points",
                        ha="center", fontsize=8, color=color)

    ax.set_xticks([0, 5, 20], ["0 % (e000)", "5 % (e005)", "20 % (e020)"])
    ax.set(
        title="E4: el clasificador necesita exploración (ε ≥ 5 %); IQL acierta ~30 % incluso con ε = 0",
        xlabel="Exploración ε en el historial de entrenamiento",
        ylabel="Aciertos cada 100 visitas",
        xlim=(-2, 22.5),
        ylim=(8, 35),
    )
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, loc="lower right")
    ruta = _guardar(fig, figuras / "p3_e4_exploracion.png")

    tabla = sub[["historial", "epsilon", "politica", "aciertos_pct_media", "aciertos_pct_desvio_semillas"]].copy()
    tabla["epsilon_pct"] = (100 * tabla["epsilon"]).round(0).astype(int)
    tabla["aciertos_pct_media"] = tabla["aciertos_pct_media"].round(2)
    tabla["aciertos_pct_desvio_semillas"] = tabla["aciertos_pct_desvio_semillas"].round(2)
    return ruta, tabla[["historial", "epsilon_pct", "politica", "aciertos_pct_media", "aciertos_pct_desvio_semillas"]].reset_index(drop=True)


def _cargar_e4(resultados: Path, politica_clf: str) -> pd.DataFrame:
    """Criterio, BC e IQL muestreada de E4 (con vecinos) más una variante del clasificador por historial."""
    pueblo = _leer_csv(resultados / "resultados_pueblo.csv")
    con_vec = pueblo[pueblo["vecinos"].astype(bool) & pueblo["epsilon"].notna()].copy()
    sub = con_vec[con_vec["politica"].isin(["criterio", "bc_muestreada", "iql_muestreada"])].copy()
    filas_clf = []
    for var, eps in (("e000", 0.0), ("e005", 0.05), ("e020", 0.20)):
        df_c = _leer_csv(resultados / f"clasificador_{var}.csv")
        fila = df_c[df_c["politica"] == politica_clf]
        if len(fila):
            f = fila.iloc[0].to_dict()
            f["historial"] = var
            f["epsilon"] = eps
            filas_clf.append(f)
    if filas_clf:
        sub = pd.concat([sub, pd.DataFrame(filas_clf)], ignore_index=True)
    return sub


def e4_neto(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E4 en plata: resultado neto de 2 años vs ε del historial (supuestos provisorios de tarifa y costo)."""
    sub = _cargar_e4(resultados, "clf_logistica_valor_sin_revisita")
    sub["neto_m_ars"] = sub["recompensa_economica_total_media"] / 1e6
    fig, ax = plt.subplots(figsize=(10.0, 4.4), layout="constrained")
    # Etiquetas solo en las dos series que se comparan; criterio y BC quedan en la leyenda.
    series = (
        ("clf_logistica_valor_sin_revisita", "Logística por valor, sin revisita", "s", "-", (0, 8), "center"),
        ("iql_muestreada", "IQL muestreada", "o", "-", (9, 5), "left"),
        ("bc_muestreada", "BC muestreada", "^", "--", None, None),
        ("criterio", "Criterio del historial", "D", ":", None, None),
    )
    for pol, nombre, marcador, ls, desp, ha in series:
        g = sub[sub["politica"] == pol].sort_values("epsilon")
        if g.empty:
            continue
        eps_pct = 100 * g["epsilon"].to_numpy(dtype=float)
        vals = g["neto_m_ars"].to_numpy(dtype=float)
        err = _limpiar_desvio(g, "recompensa_economica_total_desvio_semillas") / 1e6
        color = COLORES_FAMILIA[_familia(pol)]
        ax.errorbar(eps_pct, vals, yerr=err if err.any() else None, color=color, marker=marcador,
                    linestyle=ls, linewidth=2.2, capsize=3, label=nombre)
        if desp is not None:
            for x_v, y_v in zip(eps_pct, vals):
                # En ε = 0 las cuatro series se juntan: la etiqueta de IQL va a la izquierda del punto.
                d, h = ((-9, -3), "right") if (pol == "iql_muestreada" and x_v == 0) else (desp, ha)
                ax.annotate(_fmt_es(y_v, 1), (x_v, y_v), xytext=d, textcoords="offset points",
                            ha=h, fontsize=8.5, color=TEXTO_OSCURO)
    ax.set_xticks([0, 5, 20], ["0 % (e000)", "5 % (e005)", "20 % (e020)"])
    ax.set(
        title="E4 en plata: el clasificador por valor gana solo si el historial explora; IQL apenas mejora al criterio",
        xlabel="Exploración ε en el historial de entrenamiento",
        ylabel="Resultado neto en 2 años (M ARS)",
        xlim=(-3.5, 24),
    )
    ax.title.set_fontsize(10.5)
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)
    ruta = _guardar(fig, figuras / "p3_e4_neto.png")
    tabla = sub.pivot_table(index="politica", columns="historial", values="neto_m_ars", sort=False)
    return ruta, tabla.round(2)


def e3_tau_vecinos(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E3: sensibilidad a τ (0,5 / 0,7 / 0,9) y efecto vecinos en IQL muestreada (e005)."""
    pueblo = _leer_csv(resultados / "resultados_pueblo.csv")
    iql = pueblo[
        (pueblo["tipo"] == "iql")
        & (pueblo["modo"] == "muestreada")
        & (pueblo["epsilon"] == 0.05)
    ].copy()
    iql = iql.sort_values(["vecinos", "tau"], ascending=[False, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    taus = sorted(iql["tau"].unique())
    x = np.arange(len(taus))
    w = 0.34
    for idx, (vec, etiq, alpha, trama) in enumerate((
        (True, "Con efecto vecinos", 0.92, None),
        (False, "Sin efecto vecinos", 0.48, "//"),
    )):
        g = iql[iql["vecinos"].astype(bool) == vec].sort_values("tau")
        if g.empty:
            continue
        vals = g["aciertos_pct_media"].to_numpy(dtype=float)
        err = _limpiar_desvio(g, "aciertos_pct_desvio_semillas")
        pos = x + (idx - 0.5) * w
        barras = ax.bar(
            pos, vals, yerr=err if err.any() else None, width=w, capsize=3,
            color=to_rgba(COLORES_FAMILIA["iql"], alpha), edgecolor=COLORES_FAMILIA["iql"],
            hatch=trama, label=etiq, error_kw={"ecolor": "#444444", "elinewidth": 1.0},
        )
        _anotar_barras_v(ax, barras, errores=err, decimales=1)

    ax.set_xticks(x, [f"τ = {_fmt_es(t, 1)}" for t in taus])
    ax.set(
        title="E3: IQL muestreada ronda 30,1–30,7 % en todos los τ, con y sin vecinos",
        xlabel="Expectil τ de IQL",
        ylabel="Aciertos cada 100 visitas",
        ylim=(25, 34),
    )
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, loc="lower right")
    ruta = _guardar(fig, figuras / "p3_e3_tau_vecinos.png")

    tabla = pd.DataFrame({
        "tau": iql["tau"],
        "vecinos": np.where(iql["vecinos"].astype(bool), "Sí", "No"),
        "aciertos_pct": iql["aciertos_pct_media"].round(2),
        "desvio_semillas": iql["aciertos_pct_desvio_semillas"].round(2),
        "infractores_distintos": iql["infractores_distintos_media"].round(1),
    })
    return ruta, tabla


def neto_por_semana(
    corrida: str | None = None,
    resultados: Path = RUTA_RESULTADOS,
    figuras: Path = RUTA_FIGURAS,
) -> tuple[Path, pd.DataFrame]:
    """#16: resultado neto acumulado semana a semana, como diferencia contra el criterio actual."""
    if corrida is not None:
        ruta_csv = resultados / f"neto_semanal_{corrida}.csv"
    else:
        candidatos = sorted(resultados.glob("neto_semanal_*.csv"))
        if not candidatos:
            raise FileNotFoundError(f"No hay archivos neto_semanal_*.csv en {resultados}")
        ruta_csv = candidatos[-1]
    datos = _leer_csv(ruta_csv)
    base = datos[datos["politica"] == "criterio"].set_index("semana")["neto_acumulado_ars_media"]
    pols = ["oraculo", "clf_logistica_valor_sin_revisita", "iql_muestreada", "bc_muestreada", "azar"]
    datos = datos[datos["politica"].isin(pols)].copy()
    datos["dif_m_ars"] = (datos["neto_acumulado_ars_media"] - datos["semana"].map(base)) / 1e6

    fig, ax = plt.subplots(figsize=(10.0, 4.6), layout="constrained")
    ultima = int(datos["semana"].max())
    for pol in pols:
        g = datos[datos["politica"] == pol].sort_values("semana")
        if g.empty:
            continue
        color = COLORES_FAMILIA[_familia(pol)]
        ax.plot(g["semana"], g["dif_m_ars"], color=color, linewidth=2.0, label=_etiqueta(pol))
        final = float(g["dif_m_ars"].iloc[-1])
        ax.annotate(f"{_etiqueta(pol)}: {'+' if final > 0 else ''}{_fmt_es(final, 1)} M", (ultima, final),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXTO_OSCURO)
    finales = datos[datos["semana"] == ultima].set_index("politica")["dif_m_ars"]
    titulo = "La ventaja en plata sobre el criterio se acumula parejo los 2 años"
    if {"clf_logistica_valor_sin_revisita", "iql_muestreada"} <= set(finales.index):
        titulo += (f": {_fmt_es(finales['clf_logistica_valor_sin_revisita'], 1)} M la logística por valor, "
                   f"{_fmt_es(finales['iql_muestreada'], 1)} M IQL")
    ax.axhline(0, color=COLORES_FAMILIA["criterio"], linewidth=1.4, linestyle="--")
    ax.annotate("Criterio actual (referencia)", (ultima * 0.42, 0), xytext=(0, -12), textcoords="offset points",
                fontsize=8.5, color=TEXTO_OSCURO, ha="center")
    ax.set(
        title=titulo,
        xlabel="Semana del episodio",
        ylabel="Resultado neto acumulado\nmenos el del criterio (M ARS)",
        xlim=(0, ultima * 1.32),
    )
    ax.set_xticks([0, 26, 52, 78, ultima], ["0", "26", "52 (1 año)", "78", f"{ultima} (2 años)"])
    ax.title.set_fontsize(10.5)
    _estilo_eje(ax, "y")
    ruta = _guardar(fig, figuras / "p3_neto_semanal.png")
    tabla = datos.pivot_table(index="semana", columns="politica", values="dif_m_ars", sort=False)
    semanas = [s for s in (13, 26, 52, 78, ultima) if s in tabla.index]
    return ruta, tabla.loc[semanas, [p for p in pols if p in tabla.columns]].round(2)


def resultado_economico(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Resultado neto y kWh cobrados en los 2 años del episodio por política (supuestos provisorios 150 ARS/kWh y 30k/visita)."""
    todo = _cargar_e1_economico(resultados)
    seleccion = [
        "oraculo",
        "clf_logistica_valor_sin_revisita",
        "clf_gbm_valor_sin_revisita",
        "iql_muestreada",
        "criterio_e0",
        "bc_muestreada",
        "criterio",
        "clf_gbm_prob_sin_revisita",
        "iql_greedy",
        "clf_logistica_prob_sin_revisita",
        "regla_balance",
        "azar",
        "dqn_greedy",
    ]
    datos = todo[todo["politica"].isin(seleccion)].copy()
    # Totales del episodio (2 años), como en la bitácora y el informe.
    datos["neto_m_ars"] = datos["recompensa_economica_total_media"] / 1e6
    datos["neto_desv_m_ars"] = _limpiar_desvio(datos, "recompensa_economica_total_desvio_semillas") / 1e6
    if "cobro_kwh_total_media" in datos.columns:
        datos["cobro_kwh"] = datos["cobro_kwh_total_media"] 
        datos["cobro_desv_kwh"] = _limpiar_desvio(datos, "cobro_kwh_total_desvio_semillas") 
    else:
        datos["cobro_kwh"] = np.nan
        datos["cobro_desv_kwh"] = 0.0

    datos = datos.sort_values("neto_m_ars", ascending=False).reset_index(drop=True)
    y = np.arange(len(datos))

    fig, (ax_neto, ax_cobro) = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True, layout="constrained")
    for i, r in datos.iterrows():
        fc, ec, hatch = _estilo_politica(r["politica"])
        ax_neto.barh(
            i, r["neto_m_ars"],
            xerr=r["neto_desv_m_ars"] if r["neto_desv_m_ars"] > 0 else None,
            height=0.62, color=fc, edgecolor=ec, hatch=hatch, capsize=2.5,
            error_kw={"ecolor": "#444444", "elinewidth": 1.0},
        )
        if np.isfinite(r["cobro_kwh"]):
            ax_cobro.barh(
                i, r["cobro_kwh"],
                xerr=r["cobro_desv_kwh"] if r["cobro_desv_kwh"] > 0 else None,
                height=0.62, color=fc, edgecolor=ec, hatch=hatch, capsize=2.5,
                error_kw={"ecolor": "#444444", "elinewidth": 1.0},
            )
        else:
            ax_cobro.text(300, i, "sin registro (#14 posterior)", va="center", fontsize=8, color="#999999")

    ax_neto.set_yticks(y, [_etiqueta(p) for p in datos["politica"]])
    ax_neto.invert_yaxis()
    ax_neto.set(
        title="Resultado neto en 2 años (millones ARS)",
        xlabel="Millones ARS (cobro − visitas − pérdida)",
        xlim=(float(datos["neto_m_ars"].min()) * 1.24, 0.8),
    )
    _estilo_eje(ax_neto, "x")
    _anotar_barras_h(
        ax_neto, datos["neto_m_ars"].to_numpy(), datos["neto_desv_m_ars"].to_numpy(),
        decimales=1, sufijo=" M",
    )

    max_cobro = float(datos["cobro_kwh"].max()) if datos["cobro_kwh"].notna().any() else 50000.0
    ax_cobro.set(
        title="Cobro retroactivo en 2 años (kWh)",
        xlabel="kWh cobrados en 2 años",
        xlim=(0, max_cobro * 1.25),
    )
    _estilo_eje(ax_cobro, "x")
    _anotar_barras_h(
        ax_cobro, datos["cobro_kwh"].to_numpy(), datos["cobro_desv_kwh"].to_numpy(),
        decimales=0,
    )

    fig.suptitle(
        "En plata ganan los clasificadores que ordenan por energía esperada y no revisitan; IQL gana en aciertos\n"
        "(supuestos provisorios: tarifa 150 ARS/kWh y visita 30.000 ARS)",
        fontsize=11.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p3_resultado_economico.png")

    tabla = pd.DataFrame({
        "politica": datos["politica"],
        "etiqueta": [_etiqueta(p) for p in datos["politica"]],
        "neto_m_ars": datos["neto_m_ars"].round(2),
        "cobro_kwh": datos["cobro_kwh"].round(0),
    })
    return ruta, tabla


def recompensas(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E6: IQL muestreada entrenado con tres recompensas, contra criterio y azar (totales de 2 años)."""
    datos = _leer_csv(resultados / "e6_recompensa.csv").copy()
    nombres = {"simple": "IQL · recompensa simple", "cobro": "IQL · cobro de la visita", "economica": "IQL · económica"}
    datos["fila"] = [
        nombres.get(r, _etiqueta(p)) if isinstance(r, str) else _etiqueta(p)
        for r, p in zip(datos["recompensa"], datos["politica"])
    ]
    orden = list(nombres.values()) + [_etiqueta("criterio"), _etiqueta("azar")]
    datos = datos.set_index("fila").reindex(orden).reset_index()
    datos["neto_m_ars"] = datos["recompensa_economica_total_media"] / 1e6

    paneles = (
        ("aciertos_pct_media", "Aciertos cada 100 visitas", 1, ""),
        ("cobro_kwh_total_media", "kWh cobrados en 2 años", 0, ""),
        ("neto_m_ars", "Resultado neto en 2 años (M ARS)", 1, " M"),
    )
    fig, ejes = plt.subplots(1, 3, figsize=(12.6, 3.6), sharey=True, layout="constrained")
    y = np.arange(len(datos))
    for ax, (col, titulo, dec, suf) in zip(ejes, paneles):
        vals = datos[col].to_numpy(dtype=float)
        for k, pol in enumerate(datos["politica"]):
            fc, ec, hatch = _estilo_politica(pol)
            ax.barh(k, vals[k], height=0.62, color=fc, edgecolor=ec, hatch=hatch)
        _anotar_barras_h(ax, vals, decimales=dec, sufijo=suf)
        extremo = float(np.nanmax(np.abs(vals)))
        ax.set(title=titulo, xlim=(-extremo * 1.3, 0) if (vals < 0).all() else (0, extremo * 1.3))
        _estilo_eje(ax, "x")
    ejes[0].set_yticks(y, datos["fila"])
    ejes[0].invert_yaxis()
    fig.suptitle(
        "Pagarle a IQL por kWh cobrados acierta menos pero deja más plata; la recompensa económica empeora todo",
        fontsize=11.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p3_e6_recompensas.png")
    tabla = datos[["fila", "aciertos_pct_media", "cobro_kwh_total_media", "neto_m_ars"]].copy()
    return ruta, tabla.round({"aciertos_pct_media": 1, "cobro_kwh_total_media": 0, "neto_m_ars": 1})


def robustez(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E5/E7: aciertos de criterio, BC e IQL con consumos sintéticos o reales, robo fijo o recetas."""
    base = _leer_csv(resultados / "resultados_pueblo.csv")
    if "historial" in base.columns:
        base = base[base["historial"] == "e005"].copy()
    escenarios = (
        ("Sintético\nrobo fijo (E1)", base),
        ("Sintético\nrecetas (E5)", _leer_csv(resultados / "pueblo_e005_recetas.csv")),
        ("Real (ECD-UY)\nrobo fijo (E7)", _leer_csv(resultados / "pueblo_e005_ecd.csv")),
        ("Real (ECD-UY)\nrecetas (E7)", _leer_csv(resultados / "pueblo_e005_ecd_recetas.csv")),
    )
    pols = ("criterio", "bc_muestreada", "iql_muestreada")
    partes = []
    for nombre, df in escenarios:
        sub = df[df["politica"].isin(pols)].copy()
        sub["escenario"] = nombre
        partes.append(sub)
    todo = pd.concat(partes, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10.2, 4.4), layout="constrained")
    nombres = [n for n, _ in escenarios]
    x = np.arange(len(nombres))
    w = 0.26
    for k, pol in enumerate(pols):
        g = todo[todo["politica"] == pol].set_index("escenario").reindex(nombres)
        fc, ec, hatch = _estilo_politica(pol)
        err = _limpiar_desvio(g, "aciertos_pct_desvio_semillas")
        barras = ax.bar(
            x + (k - 1) * w, g["aciertos_pct_media"], yerr=err if err.any() else None,
            width=w, color=fc, edgecolor=ec, hatch=hatch, capsize=2.5, label=_etiqueta(pol),
        )
        _anotar_barras_v(ax, barras, errores=err, decimales=1)
    ax.axvline(1.5, color=GRILLA, linewidth=1.2)
    ax.set_xticks(x, nombres)
    ax.set(
        title="Con consumos reales IQL sigue 10 puntos arriba del criterio; la suba por las recetas era del consumo sintético",
        ylabel="Aciertos cada 100 visitas",
        ylim=(0, float(todo["aciertos_pct_media"].max()) * 1.2),
    )
    ax.title.set_fontsize(11)
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, ncols=3, loc="upper left", fontsize=8.5)
    ruta = _guardar(fig, figuras / "p3_robustez.png")
    tabla = todo.pivot_table(index="escenario", columns="politica", values="aciertos_pct_media", sort=False)
    return ruta, tabla[list(pols)].round(1)


# ---------------------------------------------------------------------------
# Parte 4 · ¿Qué aprendió IQL y por qué fallan DQN y el clasificador?
# ---------------------------------------------------------------------------


def e2_sobreestimacion(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """E2 (e005): Q estimado medio vs retorno real y sesgo de DQN y de las políticas de IQL."""
    e2 = _leer_csv(resultados / "e2_sobreestimacion.csv")
    datos = e2[
        (e2["historial"] == "e005")
        & (e2["politica"].isin(["dqn_greedy", "iql_argmax_q", "iql_greedy", "iql_muestreada"]))
    ].copy()
    orden = {"dqn_greedy": 0, "iql_argmax_q": 1, "iql_greedy": 2, "iql_muestreada": 3}
    datos["orden"] = datos["politica"].map(orden)
    datos = datos.sort_values("orden").reset_index(drop=True)
    y = np.arange(len(datos))

    fig, (ax_val, ax_sesgo) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True, layout="constrained")
    h = 0.34
    for i, r in datos.iterrows():
        color_fam = COLORES_FAMILIA[_familia(r["politica"])]
        ax_val.barh(
            i - h / 2, r["q_medio"], height=h,
            color=to_rgba(color_fam, 0.35), edgecolor=color_fam, hatch="///",
        )
        ax_val.barh(
            i + h / 2, r["retorno_real_medio"], height=h,
            color=to_rgba(color_fam, 0.92), edgecolor=color_fam,
        )
        ax_val.text(r["q_medio"] + 2.5, i - h / 2, _fmt_es(r["q_medio"], 1), va="center", fontsize=8.5, color=TEXTO_OSCURO)
        ha_ret = "left" if r["retorno_real_medio"] >= 0 else "right"
        dx_ret = 2.5 if r["retorno_real_medio"] >= 0 else -2.5
        ax_val.text(r["retorno_real_medio"] + dx_ret, i + h / 2, _fmt_es(r["retorno_real_medio"], 1), va="center", ha=ha_ret, fontsize=8.5, color=TEXTO_OSCURO)

    from matplotlib.patches import Patch
    handles_val = [
        Patch(facecolor=to_rgba("#555555", 0.35), edgecolor="#555555", hatch="///", label="Q estimado medio"),
        Patch(facecolor=to_rgba("#555555", 0.92), edgecolor="#555555", label="Retorno real medio"),
    ]
    ax_val.axvline(0, color="#999999", linewidth=0.9)
    ax_val.set_yticks(y, [_etiqueta(p) for p in datos["politica"]])
    ax_val.invert_yaxis()
    ax_val.set(
        title="Valor Q estimado vs retorno real",
        xlabel="Retorno descontado (recompensa simple)",
        xlim=(-28, float(datos["q_medio"].max()) * 1.18),
    )
    _estilo_eje(ax_val, "x")
    ax_val.legend(handles=handles_val, frameon=False, loc="lower right", fontsize=8.5)

    err = datos["sesgo_desvio_semillas"].fillna(0.0).to_numpy(dtype=float)
    for i, r in datos.iterrows():
        fc, ec, hatch = _estilo_politica(r["politica"])
        ax_sesgo.barh(
            i, r["sesgo"], xerr=err[i] if err[i] > 0 else None,
            height=0.52, color=fc, edgecolor=ec, hatch=hatch, capsize=3,
            error_kw={"ecolor": "#444444", "elinewidth": 1.0},
        )
    ax_sesgo.axvline(0, color="#999999", linewidth=0.9)
    ax_sesgo.set(
        title="Sesgo (Q estimado − retorno real)",
        xlabel="Sesgo de Q",
        xlim=(-36, float(datos["sesgo"].max() + err.max()) * 1.18),
    )
    _estilo_eje(ax_sesgo, "x")
    _anotar_barras_h(ax_sesgo, datos["sesgo"].to_numpy(), err, decimales=1, signo=True)

    fig.suptitle(
        "E2 (e005): DQN sobreestima +125 y argmax Q +16,4; IQL subestima y evita las trampas",
        fontsize=12.0, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p4_e2_sobreestimacion.png")

    tabla = datos[["politica", "q_medio", "retorno_real_medio", "sesgo", "sesgo_desvio_semillas"]].copy()
    return ruta, tabla


def e2_por_epsilon_tau(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Sesgo de Q de IQL según la exploración ε del historial y según τ en e005."""
    e2 = _leer_csv(resultados / "e2_sobreestimacion.csv")
    pueblo = _leer_csv(resultados / "resultados_pueblo.csv")

    sub_eps = e2[
        e2["historial"].isin(["e000", "e005", "e020"])
        & (e2["metodo"] == "iql")
    ].copy()
    sub_eps = sub_eps.merge(
        pueblo[["historial", "politica", "aciertos_pct_media"]],
        on=["historial", "politica"], how="left",
    )

    sub_tau = e2[
        (e2["historial"] == "e005")
        & (e2["metodo"].isin(["iql_t05", "iql", "iql_t09"]))
    ].copy()
    mapa_tau = {"iql_t05": 0.5, "iql": 0.7, "iql_t09": 0.9}
    sub_tau["tau"] = sub_tau["metodo"].map(mapa_tau)
    sub_tau["modo"] = sub_tau["politica"].map(lambda p: info_politica(p, {})["modo"])

    fig, (ax_eps, ax_tau) = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")
    eps_orden = ["e000", "e005", "e020"]
    x_e = np.arange(len(eps_orden))
    for pol, nombre, ls, mar in (
        ("iql_argmax_q", "IQL argmax Q", "-", "o"),
        ("iql_greedy", "IQL greedy", "--", "s"),
        ("iql_muestreada", "IQL muestreada", ":", "^"),
    ):
        g = sub_eps[sub_eps["politica"] == pol].set_index("historial").reindex(eps_orden)
        color = COLORES_FAMILIA["iql"]
        errs = g["sesgo_desvio_semillas"].fillna(0.0).to_numpy(dtype=float)
        ax_eps.errorbar(
            x_e, g["sesgo"], yerr=errs,
            color=color, linestyle=ls, marker=mar, linewidth=2.0, capsize=3, label=nombre,
        )
        for xv, yv, ev, ac in zip(x_e, g["sesgo"], errs, g["aciertos_pct_media"]):
            if np.isfinite(yv):
                extra = f" ({_fmt_es(ac, 1)} %)" if pol == "iql_argmax_q" and np.isfinite(ac) else ""
                ax_eps.text(xv, float(yv) + float(ev) + 0.8, _fmt_es(yv, 1) + extra,
                            ha="center", va="bottom", fontsize=8, color=TEXTO_OSCURO)
    ax_eps.axhline(0, color="#999999", linewidth=0.9)
    ax_eps.set_xticks(x_e, ["0 % (e000)", "5 % (e005)", "20 % (e020)"])
    ax_eps.set(title="Más exploración baja el sesgo de argmax Q", xlabel="Exploración ε del historial", ylabel="Sesgo (Q − retorno real)", xlim=(-0.35, 2.4), ylim=(-20, 24))
    _estilo_eje(ax_eps, "y")
    ax_eps.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.56), fontsize=8.5)

    taus = [0.5, 0.7, 0.9]
    x_t = np.arange(len(taus))
    for modo, nombre, ls, mar in (
        ("argmax_q", "IQL argmax Q", "-", "o"),
        ("greedy", "IQL greedy", "--", "s"),
        ("muestreada", "IQL muestreada", ":", "^"),
    ):
        g = sub_tau[sub_tau["modo"] == modo].set_index("tau").reindex(taus)
        errs = g["sesgo_desvio_semillas"].fillna(0.0).to_numpy(dtype=float)
        ax_tau.errorbar(
            x_t, g["sesgo"], yerr=errs,
            color=COLORES_FAMILIA["iql"], linestyle=ls, marker=mar, linewidth=2.0, capsize=3, label=nombre,
        )
        for xv, yv, ev in zip(x_t, g["sesgo"], errs):
            if np.isfinite(yv):
                ax_tau.text(xv, float(yv) + float(ev) + 0.8, _fmt_es(yv, 1),
                            ha="center", va="bottom", fontsize=8, color=TEXTO_OSCURO)
    ax_tau.axhline(0, color="#999999", linewidth=0.9)
    ax_tau.set_xticks(x_t, ["τ = 0,5", "τ = 0,7", "τ = 0,9"])
    ax_tau.set(title="Un expectil τ más alto sube Q en todo el espectro", xlabel="Expectil τ (e005)", ylabel="Sesgo (Q − retorno real)", xlim=(-0.3, 2.3), ylim=(-20, 26))
    _estilo_eje(ax_tau, "y")
    ax_tau.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.56), fontsize=8.5)

    fig.suptitle("Cómo cambian el sesgo de Q y el rendimiento de argmax Q con ε y τ", fontsize=12.0, fontweight="bold", color=TEXTO_OSCURO)
    ruta = _guardar(fig, figuras / "p4_e2_epsilon_tau.png")

    tabla = sub_eps[["historial", "politica", "sesgo", "sesgo_desvio_semillas", "aciertos_pct_media"]].copy()
    return ruta, tabla.reset_index(drop=True)


def bucle_memoria(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """El bucle en e005: visitas en memoria alta sin antecedente vs aciertos cada 100 visitas."""
    clf = _leer_csv(resultados / "clasificador_e005.csv")
    buc = _leer_csv(resultados / "p4_bucle_memoria.csv")
    datos = clf.merge(buc, on="politica", how="inner")
    orden = [
        "clf_logistica_prob",
        "clf_logistica_valor",
        "clf_gbm_valor",
        "clf_gbm_prob",
        "azar",
        "criterio",
        "clf_gbm_valor_sin_revisita",
        "clf_logistica_valor_sin_revisita",
        "clf_gbm_prob_sin_revisita",
        "clf_logistica_prob_sin_revisita",
    ]
    datos = datos[datos["politica"].isin(orden)].copy()
    datos["orden"] = datos["politica"].map({p: i for i, p in enumerate(orden)})
    datos = datos.sort_values("orden").reset_index(drop=True)
    y = np.arange(len(datos))

    fig, (ax_mem, ax_ac) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True, layout="constrained")
    for i, r in datos.iterrows():
        fc, ec, hatch = _estilo_politica(r["politica"])
        ax_mem.barh(i, r["memoria_sin_antecedente_pct"], height=0.6, color=fc, edgecolor=ec, hatch=hatch)
        ax_ac.barh(i, r["aciertos_pct_media"], height=0.6, color=fc, edgecolor=ec, hatch=hatch)

    ax_mem.set_yticks(y, [_etiqueta(p) for p in datos["politica"]])
    ax_mem.invert_yaxis()
    ax_mem.set(
        title="Visitas en 'memoria alta sin antecedente'",
        xlabel="% de visitas en la celda del hueco",
        xlim=(0, 118),
    )
    _estilo_eje(ax_mem, "x")
    _anotar_barras_h(ax_mem, datos["memoria_sin_antecedente_pct"].to_numpy(), decimales=1, sufijo=" %")

    ax_ac.set(
        title="Aciertos cada 100 visitas",
        xlabel="Aciertos cada 100 visitas",
        xlim=(0, float(datos["aciertos_pct_media"].max()) * 1.24),
    )
    _estilo_eje(ax_ac, "x")
    _anotar_barras_h(ax_ac, datos["aciertos_pct_media"].to_numpy(), decimales=1, sufijo=" %")

    fig.suptitle(
        "El bucle del clasificador en e005: sin prohibir revisitas, extrapola en el hueco y acierta 1,2 %",
        fontsize=12.0, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p4_bucle_memoria.png")

    tabla = datos[["politica", "memoria_sin_antecedente_pct", "aciertos_pct_media", "infractores_distintos_media"]].copy()
    return ruta, tabla


def clasificador_por_historial(
    resultados: Path = RUTA_RESULTADOS, figuras: Path = RUTA_FIGURAS
) -> tuple[Path, pd.DataFrame]:
    """Logística vs GBM (con y sin regla de no revisita) en los cuatro historiales."""
    variantes = (
        ("e000", "e000 (ε = 0 %)"),
        ("e005", "e005 (ε = 5 %)"),
        ("e005_sin_vecinos", "e005 s/vecinos"),
        ("e020", "e020 (ε = 20 %)"),
    )
    pols = (
        "clf_logistica_prob",
        "clf_gbm_prob",
        "clf_logistica_prob_sin_revisita",
        "clf_gbm_prob_sin_revisita",
    )
    partes = []
    for var, etiq in variantes:
        df = _leer_csv(resultados / f"clasificador_{var}.csv")
        sub = df[df["politica"].isin(pols)].copy()
        sub["historial"] = var
        sub["etiqueta_historial"] = etiq
        partes.append(sub)
    todo = pd.concat(partes, ignore_index=True)

    fig, ax = plt.subplots(figsize=(9.8, 4.4), layout="constrained")
    x = np.arange(len(variantes))
    w = 0.19
    for idx, pol in enumerate(pols):
        g = todo[todo["politica"] == pol].set_index("historial").reindex([v for v, _ in variantes])
        fc, ec, hatch = _estilo_politica(pol)
        pos = x + (idx - (len(pols) - 1) / 2) * w
        barras = ax.bar(
            pos, g["aciertos_pct_media"], width=w,
            color=fc, edgecolor=ec, hatch=hatch, label=_etiqueta(pol),
        )
        _anotar_barras_v(ax, barras, decimales=1)

    ax.set_xticks(x, [e for _, e in variantes])
    ax.set(
        title="Logística cae en el bucle en todos los historiales; GBM sale con ε = 20 % o sin vecinos",
        ylabel="Aciertos cada 100 visitas",
        ylim=(0, 33),
    )
    _estilo_eje(ax, "y")
    ax.legend(frameon=False, ncols=2, loc="upper left", fontsize=8.5)
    ruta = _guardar(fig, figuras / "p4_clasificador_revisita.png")

    tabla = todo[["historial", "politica", "aciertos_pct_media", "infractores_distintos_media"]].copy()
    return ruta, tabla


def comportamiento(
    corrida: str | None = None,
    resultados: Path = RUTA_RESULTADOS,
    figuras: Path = RUTA_FIGURAS,
) -> tuple[Path, pd.DataFrame]:
    """#21: qué casas elige cada política (casas limpias revisitadas, factura relativa y balance)."""
    if corrida is not None:
        ruta_csv = resultados / f"comportamiento_{corrida}.csv"
    else:
        candidatos = sorted(resultados.glob("comportamiento_*.csv"))
        if not candidatos:
            raise FileNotFoundError(f"No hay archivos comportamiento_*.csv en {resultados}")
        ruta_csv = candidatos[-1]
    datos = _leer_csv(ruta_csv)
    orden = ["criterio", "bc_muestreada", "iql_greedy", "iql_muestreada", "iql_argmax_q", "dqn_greedy",
             "clf_gbm_prob", "clf_gbm_prob_sin_revisita"]
    datos = datos[datos["politica"].isin(orden)].copy()
    datos["orden"] = datos["politica"].map({p: k for k, p in enumerate(orden)})
    datos = datos.sort_values("orden").reset_index(drop=True)
    filas = [f"{_etiqueta(p)} · {_fmt_es(a)} %" for p, a in zip(datos["politica"], datos["aciertos_pct"])]

    paneles = (
        ("memoria_sin_antecedente_pct", "Visitas a casas ya revisadas\nsin hallazgo (%)", 0, None),
        ("factura_relativa_zona_mediana", "Factura / promedio del\ntransformador (mediana)", 2, 1.0),
        ("balance_media", "Balance del transformador\n(kWh, casas visitadas)", 0, None),
    )
    paneles = tuple(pn for pn in paneles if pn[0] in datos.columns)
    fig, ejes = plt.subplots(1, len(paneles), figsize=(12.2, 0.48 * len(datos) + 2.2), sharey=True,
                             layout="constrained", squeeze=False)
    ejes = ejes[0]
    y = np.arange(len(datos))
    for ax, (col, titulo, dec, referencia) in zip(ejes, paneles):
        vals = datos[col].to_numpy(dtype=float)
        for k, pol in enumerate(datos["politica"]):
            fc, ec, hatch = _estilo_politica(pol)
            ax.barh(k, vals[k], height=0.62, color=fc, edgecolor=ec, hatch=hatch)
        _anotar_barras_h(ax, vals, decimales=dec)
        if referencia is not None:
            ax.axvline(referencia, color="#888888", linestyle="--", linewidth=1.0)
        ax.set(title=titulo, xlim=(0, float(np.nanmax(vals)) * 1.25))
        ax.title.set_fontsize(10)
        _estilo_eje(ax, "x")
    ejes[0].set_yticks(y, filas)
    ejes[0].invert_yaxis()
    fig.suptitle(
        "IQL va a casas con factura baja en transformadores con faltante; los que fallan vuelven a casas limpias",
        fontsize=11.5, fontweight="bold", color=TEXTO_OSCURO,
    )
    ruta = _guardar(fig, figuras / "p4_comportamiento.png")
    cols = [c for c in ("politica", "aciertos_pct", "denuncia_pct", "antecedente_pct", "memoria_sin_antecedente_pct",
                        "factura_relativa_zona_mediana", "balance_media", "revisitas_pct", "casas_distintas_media")
            if c in datos.columns]
    return ruta, datos[cols].round(2)
