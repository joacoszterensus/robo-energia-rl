"""Tests de las funciones de gráficos y tablas para los 4 notebooks."""

from pathlib import Path

import pandas as pd
import pytest

from robo_energia import notebooks


def _escribir(ruta: Path, df: pd.DataFrame) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)
    return ruta


def _resumen_minimo(politicas, extra=None) -> pd.DataFrame:
    n = len(politicas)
    data = {
        "politica": list(politicas),
        "n_semillas": [3] * n,
        "n_pueblos": [10] * n,
        "aciertos_pct_media": [10.0 + i for i in range(n)],
        "aciertos_pct_desvio_semillas": [0.5] * n,
        "infractores_distintos_media": [20.0 + 2 * i for i in range(n)],
        "infractores_distintos_desvio_semillas": [1.0] * n,
        "recompensa_economica_total_media": [-40_000_000.0 + 500_000.0 * i for i in range(n)],
        "recompensa_economica_total_desvio_semillas": [200_000.0] * n,
    }
    if extra:
        data.update(extra)
    return pd.DataFrame(data)


def _armar_resultados_p3(res_dir: Path) -> None:
    filas_pueblo = []
    for hist, eps, vec in (("e000", 0.0, True), ("e005", 0.05, True), ("e005_sin_vecinos", 0.05, False), ("e020", 0.2, True)):
        for pol, tipo, modo, tau in (
            ("criterio", None, None, None),
            ("bc_muestreada", "bc", "muestreada", None),
            ("dqn_greedy", "dqn", "greedy", None),
            ("iql_greedy", "iql", "greedy", 0.7),
            ("iql_muestreada", "iql", "muestreada", 0.7),
            ("iql_argmax_q", "iql", "argmax_q", 0.7),
            ("iql_t05_muestreada", "iql", "muestreada", 0.5),
            ("iql_t09_muestreada", "iql", "muestreada", 0.9),
        ):
            filas_pueblo.append({
                "historial": hist, "epsilon": eps, "vecinos": vec, "politica": pol,
                "n_semillas": 3, "n_pueblos": 10,
                "aciertos_pct_media": 25.0 if "iql" in pol else 18.0,
                "aciertos_pct_desvio_semillas": 0.4,
                "infractores_distintos_media": 50.0,
                "infractores_distintos_desvio_semillas": 1.0,
                "recompensa_economica_total_media": -38_000_000.0,
                "recompensa_economica_total_desvio_semillas": 300_000.0,
                "tipo": tipo, "modo": modo, "tau": tau,
            })
    _escribir(res_dir / "resultados_pueblo.csv", pd.DataFrame(filas_pueblo))
    _escribir(
        res_dir / "referencias_e005.csv",
        _resumen_minimo(
            ["azar", "criterio", "oraculo"],
            extra={"cobro_kwh_total_media": [8000.0, 19000.0, 47000.0], "cobro_kwh_total_desvio_semillas": [0.0, 0.0, 0.0]},
        ),
    )
    _escribir(
        res_dir / "reglas_e005.csv",
        _resumen_minimo(
            ["criterio_e0", "regla_reincidentes", "regla_factura", "regla_balance"],
            extra={"cobro_kwh_total_media": [21000.0, 17000.0, 8500.0, 11500.0], "cobro_kwh_total_desvio_semillas": [100.0] * 4},
        ),
    )
    _escribir(res_dir / "pueblo_e005_completo.csv", _resumen_minimo(
        ["bc_muestreada", "dqn_greedy", "iql_greedy", "iql_muestreada", "iql_argmax_q"],
        extra={"cobro_kwh_total_media": [20000.0, 1100.0, 20000.0, 28700.0, 1000.0], "cobro_kwh_total_desvio_semillas": [500.0] * 5},
    ))
    _escribir(res_dir / "clasificador_e005_completo.csv", _resumen_minimo(
        ["clf_logistica_prob_sin_revisita", "clf_logistica_valor_sin_revisita", "clf_gbm_prob_sin_revisita", "clf_gbm_valor_sin_revisita"],
        extra={"cobro_kwh_total_media": [24700.0, 42400.0, 29100.0, 38900.0], "cobro_kwh_total_desvio_semillas": [0.0] * 4},
    ))
    for var in ("e000", "e005", "e005_sin_vecinos", "e020"):
        _escribir(
            res_dir / f"clasificador_{var}.csv",
            _resumen_minimo([
                "azar", "criterio", "oraculo",
                "clf_logistica_prob", "clf_logistica_valor",
                "clf_logistica_prob_sin_revisita", "clf_logistica_valor_sin_revisita",
                "clf_gbm_prob", "clf_gbm_valor",
                "clf_gbm_prob_sin_revisita", "clf_gbm_valor_sin_revisita",
            ]),
        )


def test_parte1_figuras(tmp_path):
    res, fig = tmp_path / "results", tmp_path / "figures"

    _escribir(res / "p1_consumos_muestra.csv", pd.DataFrame({
        "fuente": ["sintetico"] * 4 + ["ecd_uy"] * 4,
        "hogar": [0, 1, 2, 3, 10, 11, 12, 13],
        "consumo_medio_kwh": [150.0, 250.0, 320.0, 410.0, 90.0, 220.0, 380.0, 700.0],
    }))
    _escribir(res / "p1_estacionalidad_sintetica.csv", pd.DataFrame({
        "mes_calendario": list(range(1, 13)),
        "consumo_medio_kwh": [330 - 15 * abs(m - 1) if m <= 7 else 240 + 15 * (m - 7) for m in range(1, 13)],
    }))
    _escribir(res / "ecd_uy_estadisticas.csv", pd.DataFrame(
        [{"metrica": "consumo_medio_kwh", "mes_calendario": None, "valor": 301.5},
         {"metrica": "consumo_mediano_kwh", "mes_calendario": None, "valor": 222.1}]
        + [{"metrica": "estacionalidad_kwh", "mes_calendario": m, "valor": 260.0 + 10.0 * (6 - abs(m - 7))} for m in range(1, 13)]
    ))
    ruta, df = notebooks.consumo_mensual(resultados=res, figuras=fig)
    assert ruta.is_file() and ruta.stat().st_size > 0
    assert list(df.columns) == ["fuente", "media_kwh", "mediana_kwh", "mes_pico", "pico_kwh", "mes_valle", "valle_kwh"]

    _escribir(res / "p1_recetas_robo.csv", pd.DataFrame({
        "mes": list(range(1, 13)),
        "real_kwh": [250.0] * 12,
        "h1_kwh": [125.0] * 12,
        "h2_kwh": [200.0] * 12,
        "h3_kwh": [115.0] * 12,
        "h4_kwh": [110.0] * 12,
    }))
    ruta, df = notebooks.recetas_robo(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["serie", "total_anual_kwh", "pct_facturado"]
    assert len(df) == 5

    _escribir(res / "p1_senales.csv", pd.DataFrame({
        "grupo": ["ladrones", "honestas"],
        "tasa_denuncia_pct": [30.0, 5.0],
        "fraccion_denuncias_pct": [24.0, 76.0],
    }))
    _escribir(res / "balance_transformador.csv", pd.DataFrame({
        "semilla": [0, 0, 1, 1],
        "grupo": ["Sin infractores", "Con infractores", "Sin infractores", "Con infractores"],
        "mediana_kwh": [2.0, 135.0, -4.0, 138.0],
        "p10_kwh": [-75.0, 20.0, -80.0, 25.0],
        "p90_kwh": [80.0, 300.0, 82.0, 310.0],
    }))
    ruta, df = notebooks.senales_cooperativa(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["senal", "grupo", "valor", "unidad"]

    _escribir(res / "p1_dinamica_2anios.csv", pd.DataFrame([
        {"politica": pol, "semana": sem, "ladrones_activos_media": 100.0 - sem * d, "ladrones_activos_desvio": 1.0}
        for pol, d in (("azar", 0.02), ("criterio", 0.1), ("oraculo", 0.4))
        for sem in (1, 26, 52, 104)
    ]))
    ruta, df = notebooks.dinamica_pueblo(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["politica", "semana_1", "semana_52", "semana_104", "minimo"]
    assert len(df) == 3


def test_parte2_figuras(tmp_path):
    res, fig = tmp_path / "results", tmp_path / "figures"

    _escribir(res / "p2_historial_visitas.csv", pd.DataFrame([
        {
            "variante": v, "epsilon": e, "visitas_totales": 15600,
            "pct_con_denuncia": 100.0 - 100 * e, "pct_con_antecedente": 28.0, "pct_elegida_azar": 100 * e,
            "aciertos_pct_total": 19.0 - 5 * e, "aciertos_pct_con_denuncia": 20.0,
            "aciertos_pct_con_antecedente": 24.0, "aciertos_pct_elegida_azar": 4.0 if e > 0 else float("nan"),
            "casas_nunca_visitadas_pct_media": 89.5, "casas_nunca_visitadas_pct_desvio": 0.5,
        }
        for v, e in (("e000", 0.0), ("e005", 0.05), ("e020", 0.2))
    ]))
    ruta, df = notebooks.visitas_criterio(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["variante", "epsilon_pct", "con_denuncia_pct", "con_antecedente_pct", "al_azar_pct", "nunca_visitadas_pct"]

    ruta, df = notebooks.aciertos_por_tipo(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["variante", "total_pct", "con_denuncia_pct", "con_antecedente_pct", "al_azar_pct"]

    celdas = [
        ("Memoria baja (<= 0,5), sin antecedente", False, False, 11127, 71.3, 97.7, 17.0),
        ("Memoria baja (<= 0,5), con antecedente", False, True, 4457, 28.6, 0.8, 24.2),
        ("Memoria alta (> 0,5), con antecedente", True, True, 13, 0.08, 0.4, 46.1),
        ("Memoria alta (> 0,5), sin antecedente", True, False, 3, 0.02, 1.1, 0.0),
    ]
    filas_hueco = []
    for var in ("e000", "e005", "e020"):
        for c, m, a, vis, vp, pp, ac in celdas:
            v_adj = 0 if (var == "e000" and m and not a) else (41 if (var == "e020" and m and not a) else vis)
            filas_hueco.append({
                "variante": var, "celda": c, "memoria_alta": m, "antecedente": a,
                "visitas": v_adj, "visitas_pct": vp, "hallazgos": 0, "aciertos_pct": ac,
                "poblacion_casas_semana": 1000, "poblacion_pct": pp,
            })
    _escribir(res / "p2_hueco_historial.csv", pd.DataFrame(filas_hueco))

    ruta, df = notebooks.hueco_historial(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["celda", "visitas", "visitas_pct", "poblacion_pct", "aciertos_pct"]
    assert len(df) == 4

    ruta, df = notebooks.hueco_por_epsilon(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["variante", "visitas", "visitas_pct", "hallazgos", "aciertos_pct", "poblacion_pct"]
    assert len(df) == 3


def test_parte3_figuras_y_pendientes(tmp_path):
    res, fig = tmp_path / "results", tmp_path / "figures"
    _armar_resultados_p3(res)

    ruta, df = notebooks.e1_comparacion(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert {"politica", "etiqueta", "aciertos_pct_media", "infractores_distintos_media"} <= set(df.columns)

    ruta, df = notebooks.reglas_vs_iql(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert len(df) == 6

    ruta, df = notebooks.e4_exploracion(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert {"historial", "epsilon_pct", "politica", "aciertos_pct_media"} <= set(df.columns)

    ruta, df = notebooks.e4_neto(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["e000", "e005", "e020"]
    assert set(df.index) == {"criterio", "bc_muestreada", "iql_muestreada", "clf_logistica_valor_sin_revisita"}

    ruta, df = notebooks.e3_tau_vecinos(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["tau", "vecinos", "aciertos_pct", "desvio_semillas", "infractores_distintos"]
    assert len(df) == 6

    ruta, df = notebooks.resultado_economico(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["politica", "etiqueta", "neto_m_ars", "cobro_kwh"]

    # Mismo formato que escribe scripts/comparar_recompensas.py: las referencias van sin recompensa.
    filas_e6 = [
        {"recompensa": rec, "politica": "iql_muestreada", "aciertos_pct_media": a,
         "cobro_kwh_total_media": c, "recompensa_economica_total_media": n}
        for rec, a, c, n in (("simple", 30.4, 28745.0, -37.3e6), ("cobro", 27.0, 34738.0, -33.0e6),
                             ("economica", 19.3, 21328.0, -38.6e6))
    ] + [
        {"recompensa": None, "politica": pol, "aciertos_pct_media": a,
         "cobro_kwh_total_media": c, "recompensa_economica_total_media": n}
        for pol, a, c, n in (("azar", 5.2, 8573.0, -42.7e6), ("criterio", 18.7, 19392.0, -39.3e6),
                             ("oraculo", 100.0, 47055.0, -26.0e6))
    ]
    _escribir(res / "e6_recompensa.csv", pd.DataFrame(filas_e6))
    ruta, df = notebooks.recompensas(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df["fila"]) == [
        "IQL · recompensa simple", "IQL · cobro de la visita", "IQL · económica",
        notebooks._etiqueta("criterio"), notebooks._etiqueta("azar"),
    ]
    assert df.loc[df["fila"] == "IQL · cobro de la visita", "neto_m_ars"].item() == -33.0

    for nombre in ("pueblo_e005_recetas.csv", "pueblo_e005_ecd.csv", "pueblo_e005_ecd_recetas.csv"):
        _escribir(res / nombre, _resumen_minimo(["criterio", "bc_muestreada", "iql_greedy", "iql_muestreada"]))
    ruta, df = notebooks.robustez(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["criterio", "bc_muestreada", "iql_muestreada"]
    assert df.shape == (4, 3)


def test_parte4_figuras_y_comportamiento(tmp_path):
    res, fig = tmp_path / "results", tmp_path / "figures"
    _armar_resultados_p3(res)

    filas_e2 = []
    for hist in ("e000", "e005", "e020"):
        for pol, met, qm, ret, ses, desv in (
            ("iql_argmax_q", "iql", 8.0, -8.0, 16.0, 0.2),
            ("iql_greedy", "iql", 5.5, 13.0, -7.5, 0.5),
            ("iql_muestreada", "iql", 5.2, 18.8, -13.6, 0.4),
        ):
            filas_e2.append({
                "historial": hist, "politica": pol, "metodo": met,
                "q_medio": qm, "retorno_real_medio": ret, "sesgo": ses, "sesgo_desvio_semillas": desv,
            })
    filas_e2.append({
        "historial": "e005", "politica": "dqn_greedy", "metodo": "dqn",
        "q_medio": 116.8, "retorno_real_medio": -8.4, "sesgo": 125.2, "sesgo_desvio_semillas": 24.5,
    })
    for met in ("iql_t05", "iql_t09"):
        for modo, ses in (("argmax_q", 14.0), ("greedy", -6.0), ("muestreada", -10.0)):
            filas_e2.append({
                "historial": "e005", "politica": f"{met}_{modo}", "metodo": met,
                "q_medio": 5.0, "retorno_real_medio": 10.0, "sesgo": ses, "sesgo_desvio_semillas": 0.3,
            })
    _escribir(res / "e2_sobreestimacion.csv", pd.DataFrame(filas_e2))

    ruta, df = notebooks.e2_sobreestimacion(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["politica", "q_medio", "retorno_real_medio", "sesgo", "sesgo_desvio_semillas"]
    assert len(df) == 4

    ruta, df = notebooks.e2_por_epsilon_tau(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["historial", "politica", "sesgo", "sesgo_desvio_semillas", "aciertos_pct_media"]

    _escribir(res / "p4_bucle_memoria.csv", pd.DataFrame({
        "politica": [
            "azar", "criterio", "clf_logistica_prob", "clf_logistica_valor",
            "clf_gbm_prob", "clf_gbm_valor", "clf_logistica_prob_sin_revisita",
            "clf_logistica_valor_sin_revisita", "clf_gbm_prob_sin_revisita", "clf_gbm_valor_sin_revisita",
        ],
        "memoria_sin_antecedente_pct": [1.4, 0.2, 97.8, 96.6, 55.3, 58.7, 0.0, 0.0, 0.0, 0.0],
        "fuente": ["test"] * 10,
    }))
    ruta, df = notebooks.bucle_memoria(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["politica", "memoria_sin_antecedente_pct", "aciertos_pct_media", "infractores_distintos_media"]

    ruta, df = notebooks.clasificador_por_historial(resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.columns) == ["historial", "politica", "aciertos_pct_media", "infractores_distintos_media"]
    assert len(df) == 16

    _escribir(res / "comportamiento_20261130_demo.csv", pd.DataFrame({
        "politica": ["iql_muestreada", "criterio", "azar"],
        "denuncia_pct": [99.8, 95.0, 6.5],
        "antecedente_pct": [47.0, 29.0, 0.5],
        "memoria_sin_antecedente_pct": [0.0, 0.2, 1.4],
        "factura_relativa_zona_media": [0.79, 0.98, 0.99],
        "factura_relativa_zona_mediana": [0.70, 0.88, 0.89],
        "balance_media": [165.0, 87.0, 96.0],
        "revisitas_pct": [49.0, 33.0, 7.0],
        "aciertos_pct": [30.45, 18.65, 5.19],
    }))
    ruta, df = notebooks.comportamiento(corrida="20261130_demo", resultados=res, figuras=fig)
    assert ruta.is_file()
    # Ordena con el criterio primero y deja afuera las referencias que no son políticas a comparar.
    assert list(df["politica"]) == ["criterio", "iql_muestreada"]
    assert {"memoria_sin_antecedente_pct", "factura_relativa_zona_mediana", "balance_media"} <= set(df.columns)


def test_falta_csv_lanza_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        notebooks.consumo_mensual(resultados=tmp_path, figuras=tmp_path)
    with pytest.raises(FileNotFoundError):
        notebooks.comportamiento(resultados=tmp_path, figuras=tmp_path)


def test_neto_por_semana_resta_el_criterio(tmp_path):
    res, fig = tmp_path / "results", tmp_path / "figures"
    filas = []
    for pol, pendiente in (("criterio", -1.0e6), ("iql_muestreada", -0.9e6), ("oraculo", -0.5e6), ("azar", -1.2e6)):
        for semana in range(1, 105):
            filas.append({"politica": pol, "semana": semana, "neto_acumulado_ars_media": pendiente * semana,
                          "neto_acumulado_ars_desvio_semillas": 0.0, "n_semillas": 1})
    _escribir(res / "neto_semanal_demo.csv", pd.DataFrame(filas))
    ruta, df = notebooks.neto_por_semana(corrida="demo", resultados=res, figuras=fig)
    assert ruta.is_file()
    assert list(df.index) == [13, 26, 52, 78, 104]
    assert df.loc[104, "iql_muestreada"] == pytest.approx(10.4)
    assert df.loc[104, "azar"] == pytest.approx(-20.8)
    with pytest.raises(FileNotFoundError):
        notebooks.neto_por_semana(resultados=tmp_path / "vacio", figuras=fig)
