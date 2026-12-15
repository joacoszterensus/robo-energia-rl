import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from robo_energia import analisis
from robo_energia.evaluacion import correr_episodio, evaluar_comportamiento, pueblos_de_test, referencias

METODOS = {"bc": {"tipo": "bc"}, "iql": {"tipo": "iql"}, "iql_t05": {"tipo": "iql", "tau": 0.5}}


def _resumen(politicas):
    medias = []
    for i in range(len(politicas)):
        medias.append(10.0 + i)
    return pd.DataFrame({
        "politica": politicas,
        "aciertos_pct_media": medias,
        "aciertos_pct_desvio_semillas": [0.5] * len(politicas),
    })


def _corrida(tmp_path, historial, politicas=("azar", "criterio", "bc_greedy"), valores=None, metodos=METODOS):
    ruta = tmp_path / f"corrida_{historial}"
    ruta.mkdir()
    (ruta / "config.yaml").write_text(
        yaml.safe_dump({"historial": f"data/processed/historial/{historial}", "metodos": metodos}), encoding="utf-8"
    )
    _resumen(list(politicas)).to_csv(ruta / "resumen.csv", index=False)
    if valores is not None:
        valores.to_csv(ruta / "valores.csv", index=False)
    return ruta


def _valores():
    return pd.DataFrame({
        "politica": ["iql_greedy"] * 4, "metodo": ["iql"] * 4, "semilla_modelo": [0, 0, 1, 1],
        "paso": [0, 1, 0, 1], "q": [5.0, 4.0, 3.0, 2.0], "v": [4.0, 3.0, 2.0, 1.0],
        "retorno_real_desde_t": [1.0, 2.0, 1.0, 0.0],
    })


@pytest.mark.parametrize("historial, epsilon, vecinos", [
    ("e000", 0.0, True), ("e020", 0.2, True), ("e005_sin_vecinos", 0.05, False),
])
def test_cargar_corrida_parsea_historial(tmp_path, historial, epsilon, vecinos):
    corrida = analisis.cargar_corrida(_corrida(tmp_path, historial))
    assert corrida["historial"] == historial
    assert corrida["epsilon"] == pytest.approx(epsilon)
    assert corrida["vecinos"] is vecinos
    assert corrida["valores"] is None


def test_corrida_sin_resumen_es_none(tmp_path):
    (tmp_path / "config.yaml").write_text("historial: x/e005\n", encoding="utf-8")
    assert analisis.cargar_corrida(tmp_path) is None


def test_info_politica():
    assert analisis.info_politica("iql_t05_muestreada", METODOS) == {
        "nombre_metodo": "iql_t05", "modo": "muestreada", "tipo": "iql", "tau": 0.5}
    assert analisis.info_politica("iql_greedy", METODOS)["tau"] == 0.7
    assert analisis.info_politica("iql_argmax_q", METODOS)["modo"] == "argmax_q"
    assert analisis.info_politica("bc_greedy", METODOS)["tau"] is None
    ref = analisis.info_politica("criterio", METODOS)
    assert ref["modo"] is None and ref["tipo"] is None


def test_tabla_deduplica_referencias(tmp_path):
    a = analisis.cargar_corrida(_corrida(tmp_path, "e005"))
    b = analisis.cargar_corrida(_corrida(tmp_path, "e005_sin_vecinos"))
    c = analisis.cargar_corrida(_corrida(tmp_path, "e020", politicas=("azar", "criterio", "iql_t05_greedy")))
    tabla = analisis.tabla_resultados([a, b, c])
    assert len(tabla[(tabla["historial"] == "e005") & (tabla["politica"] == "azar")]) == 1
    assert len(tabla[tabla["politica"] == "azar"]) == 3
    assert tabla.loc[tabla["politica"] == "iql_t05_greedy", "tau"].iloc[0] == 0.5


def test_tabla_se_queda_con_la_ultima_corrida_del_mismo_historial(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    vieja = _corrida(tmp_path / "a", "e005")
    nueva = _corrida(tmp_path / "b", "e005")
    resumen = pd.read_csv(nueva / "resumen.csv")
    resumen.loc[resumen["politica"] == "bc_greedy", "aciertos_pct_media"] = 99.0
    resumen.to_csv(nueva / "resumen.csv", index=False)
    tabla = analisis.tabla_resultados([analisis.cargar_corrida(vieja), analisis.cargar_corrida(nueva)])
    assert len(tabla) == 3
    assert tabla.loc[tabla["politica"] == "bc_greedy", "aciertos_pct_media"].item() == 99.0
    assert analisis.formatear_tabla(tabla).loc["bc_greedy", "e005"].startswith("99.0")


def test_formatear_tabla(tmp_path):
    corridas = []
    for historial in ("e005", "e020"):
        corridas.append(analisis.cargar_corrida(_corrida(tmp_path, historial)))
    pivote = analisis.formatear_tabla(analisis.tabla_resultados(corridas))
    assert list(pivote.index) == ["azar", "criterio", "bc_greedy"]
    assert pivote.loc["azar", "e005"] == "10.0 ± 0.5"


def test_sobreestimacion_a_mano():
    s = analisis.sobreestimacion(_valores()).iloc[0]
    # sesgos q - retorno: 4, 2, 2, 2
    assert s["sesgo"] == pytest.approx(2.5)
    assert s["sesgo_paso0"] == pytest.approx(3.0)
    assert s["q_medio"] == pytest.approx(3.5)
    assert s["sesgo_v"] == pytest.approx(1.5)
    assert s["sesgo_desvio_semillas"] == pytest.approx(np.std([3.0, 2.0], ddof=1))


def test_sobreestimacion_ignora_bc_sin_q():
    v = _valores().assign(q=np.nan, v=np.nan)
    assert analisis.sobreestimacion(v).empty


def _cargar_script():
    espec = importlib.util.spec_from_file_location(
        "analizar_resultados", Path(__file__).resolve().parent.parent / "scripts" / "analizar_resultados.py")
    script = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(script)
    return script


def test_figuras_crea_salidas(tmp_path):
    script = _cargar_script()
    ruta = _corrida(tmp_path, "e005", politicas=("azar", "criterio", "iql_greedy"), valores=_valores())
    vacia = tmp_path / "incompleta"
    vacia.mkdir()
    salida = tmp_path / "salida"
    script.main(["figuras", "--corridas", str(ruta), str(vacia), "--salida", str(salida)])
    for nombre in ("resultados_pueblo.csv", "tabla_aciertos.md", "e2_sobreestimacion.csv"):
        assert (salida / "results" / nombre).exists()
    assert (salida / "figures" / "aciertos_e005.png").exists()
    assert (salida / "figures" / "e2_valor_corrida_e005.png").exists()


def test_neto_semanal_acumula_la_recompensa_economica_del_episodio(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path, test=(99, 100))
    crear, semillas = pueblos_de_test(manifiesto)
    fabrica = referencias(manifiesto)["criterio"]
    filas = pd.DataFrame(evaluar_comportamiento(crear, semillas, {"criterio": fabrica}))
    config = crear().configuracion
    semanas = config.visitas_por_episodio // config.visitas_por_semana
    assert sorted(filas["semana"].unique()) == list(range(1, semanas + 1))

    resumen = analisis.neto_semanal(filas)
    assert len(resumen) == semanas
    totales = []
    for semilla in semillas:
        metricas, _ = correr_episodio(crear(), semilla, fabrica)
        totales.append(metricas["recompensa_economica_total"])
    assert np.isfinite(totales).all()
    ultimo = resumen.loc[resumen["semana"] == semanas, "neto_acumulado_ars_media"].item()
    assert ultimo == pytest.approx(np.mean(totales))


def test_resumir_visitas_y_tabla_del_comportamiento(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path, test=(99, 100))
    crear, semillas = pueblos_de_test(manifiesto)
    fabricas = referencias(manifiesto)
    filas = pd.DataFrame(evaluar_comportamiento(crear, semillas, {"azar": fabricas["azar"], "criterio": fabricas["criterio"]}))
    filas["semilla_modelo"] = filas["semilla_modelo"].astype("Int64")

    resumen = analisis.resumir_visitas(filas)
    tabla = analisis.comportamiento_a_markdown(resumen)

    assert list(resumen["politica"]) == ["azar", "criterio"]
    assert resumen["visitas"].tolist() == [len(filas) // 2] * 2
    lineas = tabla.splitlines()
    assert lineas[0].startswith("| Política | Denuncia (%) |")
    assert len(lineas) == 2 + len(resumen)
    assert lineas[2].startswith("| azar |")


# --- Diferencias pareadas contra el criterio sin azar ---------------------------------------------------------


def _filas_pareadas(politica, valores, semilla_modelo=None, censurada=True):
    filas = []
    for i, v in enumerate(valores):
        fila = {
            "politica": politica, "semilla_modelo": semilla_modelo, "semilla_pueblo": 100 + i,
            "aciertos_pct": v, "infractores_distintos": 2 * v, "pct_tramos_encontrados": v + 1,
        }
        if censurada:
            fila["semanas_hasta_encontrar_censurada"] = 50 - v
        filas.append(fila)
    return filas


def _corridas_pareadas(tmp_path):
    referencias = _filas_pareadas("criterio_e0", [10, 12, 14, 16]) + _filas_pareadas("azar", [5, 5, 5, 5])
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    filas_a = referencias + _filas_pareadas("iql_muestreada", [20, 22, 24, 30], 0)
    filas_a += _filas_pareadas("iql_muestreada", [22, 22, 26, 30], 1)
    pd.DataFrame(filas_a).to_csv(a / "metricas.csv", index=False)
    filas_b = referencias + _filas_pareadas("clf_logistica_prob_sin_revisita", [15, 17, 18, 21], 0)
    pd.DataFrame(filas_b).to_csv(b / "metricas.csv", index=False)
    return a, b


def test_pareada_escribe_csv_y_md_con_diferencias_pareadas(tmp_path):
    a, b = _corridas_pareadas(tmp_path)
    salida = tmp_path / "salida" / "e1_pareado"

    _cargar_script().main(["pareada", str(a), str(b), "--salida", str(salida)])

    tabla = pd.read_csv(salida.with_suffix(".csv")).set_index("politica")
    # IQL promedia sus dos semillas por pueblo: 21, 22, 25, 30 contra 10, 12, 14, 16 ⇒ d = 11, 10, 11, 14.
    d = np.array([11.0, 10.0, 11.0, 14.0])
    assert tabla.loc["iql_muestreada", "aciertos_pct_dif"] == pytest.approx(d.mean())
    assert tabla.loc["iql_muestreada", "aciertos_pct_ic95"] == pytest.approx(3.182446305284263 * d.std(ddof=1) / 2)
    assert tabla.loc["iql_muestreada", "infractores_distintos_dif"] == pytest.approx(2 * d.mean())
    assert tabla.loc["iql_muestreada", "semanas_hasta_encontrar_censurada_dif"] == pytest.approx(-d.mean())
    assert np.isnan(tabla.loc["criterio_e0", "aciertos_pct_dif"])  # el comparador no se compara consigo mismo
    assert list(tabla.index).count("criterio_e0") == 1  # la referencia repetida en las dos corridas cuenta una vez
    texto = salida.with_suffix(".md").read_text(encoding="utf-8")
    assert "`iql_muestreada`" in texto and "gl sobre 4 pueblos" in texto
    assert "menos cada clasificador" in texto
    assert (tmp_path / "salida" / "e1_pareado_iql_vs_clasificadores.csv").exists()


def test_pareada_sin_columna_censurada_se_anota_y_no_se_inventa(tmp_path):
    carpeta = tmp_path / "c"
    carpeta.mkdir()
    filas = _filas_pareadas("criterio_e0", [1, 2, 3], censurada=False) + _filas_pareadas("x", [2, 3, 5], 0, censurada=False)
    pd.DataFrame(filas).to_csv(carpeta / "metricas.csv", index=False)

    _cargar_script().main(["pareada", str(carpeta), "--salida", str(tmp_path / "s")])

    texto = (tmp_path / "s.md").read_text(encoding="utf-8")
    assert "Demora censurada" not in texto.split("\n\n")[1]
    assert "no se muestra" in texto


def test_pareada_con_referencia_inexistente_falla_claro(tmp_path):
    a, _ = _corridas_pareadas(tmp_path)

    with pytest.raises(ValueError, match="no está en las métricas"):
        _cargar_script().main(["pareada", str(a), "--contra", "nada", "--salida", str(tmp_path / "s")])


# --- IQL muestreada con cada recompensa (E6) ---------------------------------------------------------


def _corrida_recompensa(tmp_path, recompensa, media):
    ruta = tmp_path / f"e6_{recompensa}"
    ruta.mkdir()
    (ruta / "config.yaml").write_text(yaml.safe_dump({"recompensa": recompensa}), encoding="utf-8")
    filas = []
    for politica in ("azar", "criterio", "criterio_e0", "oraculo", "iql_muestreada"):
        fila = {"politica": politica, "n_semillas": 3, "n_pueblos": 10}
        for metrica in analisis.METRICAS_RECOMPENSA:
            fila[f"{metrica}_media"] = media
            fila[f"{metrica}_ic95"] = 1.5
        filas.append(fila)
    pd.DataFrame(filas).to_csv(ruta / "resumen.csv", index=False)
    return ruta


def test_comparar_recompensas_pone_las_referencias_una_vez_y_al_final(tmp_path):
    simple = _corrida_recompensa(tmp_path, "simple", 1.0)
    cobro = _corrida_recompensa(tmp_path, "cobro", 2.0)

    filas = analisis.comparar_recompensas([simple, cobro])

    recompensas, politicas = [], []
    for fila in filas:
        recompensas.append(fila["recompensa"])
        politicas.append(fila["politica"])
    assert recompensas == ["simple", "cobro", "", "", "", ""]
    assert politicas == ["iql_muestreada", "iql_muestreada", "azar", "criterio", "criterio_e0", "oraculo"]
    assert filas[2]["corrida"] == str(simple)
    texto = analisis.recompensas_a_markdown(filas)
    assert "| simple | 1,00 ± 1,50 |" in texto
    assert "| azar |" in texto


def test_comparar_recompensas_avisa_si_falta_una_politica(tmp_path):
    ruta = _corrida_recompensa(tmp_path, "simple", 1.0)
    resumen = pd.read_csv(ruta / "resumen.csv")
    resumen[resumen["politica"] != "oraculo"].to_csv(ruta / "resumen.csv", index=False)

    with pytest.raises(ValueError, match="oraculo"):
        analisis.comparar_recompensas([ruta])


def test_pareada_sin_contra_compara_contra_criterio_e0_y_falla_sin_el(tmp_path):
    a, _ = _corridas_pareadas(tmp_path)
    salida = tmp_path / "salida" / "e1_pareado"
    _cargar_script().main(["pareada", str(a), "--salida", str(salida)])
    tabla = pd.read_csv(salida.with_suffix(".csv")).set_index("politica")
    assert np.isnan(tabla.loc["criterio_e0", "aciertos_pct_dif"])
    assert "`criterio_e0`" in salida.with_suffix(".md").read_text(encoding="utf-8")

    carpeta = tmp_path / "vieja"
    carpeta.mkdir()
    filas = _filas_pareadas("criterio", [1, 2, 3]) + _filas_pareadas("x", [2, 3, 5], 0)
    pd.DataFrame(filas).to_csv(carpeta / "metricas.csv", index=False)
    with pytest.raises(ValueError, match="no está en las métricas"):
        _cargar_script().main(["pareada", str(carpeta), "--salida", str(tmp_path / "s")])


def _agregar_neto(filas):
    for fila in filas:
        fila["recompensa_economica_total"] = fila["aciertos_pct"] * 1e6
    return filas


def _corrida_con_cortes(tmp_path):
    carpeta = tmp_path / "con_corte"
    carpeta.mkdir()
    final = _filas_pareadas("criterio_e0", [10, 12, 14, 16]) + _filas_pareadas("iql_muestreada", [30, 30, 30, 30], 0)
    pd.DataFrame(final).to_csv(carpeta / "metricas.csv", index=False)
    cortes = []
    for paso, valores in ((5000, [20, 20, 20, 20]), (10000, [25, 25, 25, 25])):
        for fila in _filas_pareadas("iql_muestreada", valores, 0):
            cortes.append({**fila, "paso": paso})
    pd.DataFrame(cortes).to_csv(carpeta / "cortes_metricas.csv", index=False)
    pd.DataFrame([{"politica": "iql_muestreada", "paso_elegido": 10000}]).to_csv(
        carpeta / "corte_validacion.csv", index=False,
    )
    return carpeta


def test_metricas_en_corte_toma_el_paso_elegido(tmp_path):
    carpeta = _corrida_con_cortes(tmp_path)
    final = pd.read_csv(carpeta / "metricas.csv")
    resultado = analisis.metricas_en_corte(carpeta, final)
    assert set(resultado.loc[resultado["politica"] == "iql_muestreada", "aciertos_pct"]) == {25}
    pd.testing.assert_frame_equal(
        resultado[resultado["politica"] == "criterio_e0"].drop(columns="paso").reset_index(drop=True),
        final[final["politica"] == "criterio_e0"].reset_index(drop=True),
    )
    for nombre in ("corte_validacion.csv", "cortes_metricas.csv"):
        (carpeta / nombre).unlink()
    pd.testing.assert_frame_equal(analisis.metricas_en_corte(carpeta, final), final)


def test_pareada_con_todos_los_clasificadores_y_resultado_neto(tmp_path):
    a, b = _corridas_pareadas(tmp_path)
    for carpeta, con_top3 in ((a, False), (b, True)):
        filas = pd.read_csv(carpeta / "metricas.csv").to_dict("records")
        if con_top3:
            filas += _filas_pareadas("clf_logistica_prob_top3", [14, 16, 17, 20], 0)
        pd.DataFrame(_agregar_neto(filas)).to_csv(carpeta / "metricas.csv", index=False)
    sin_flag = tmp_path / "s" / "sin"
    con_flag = tmp_path / "s" / "con"
    _cargar_script().main(["pareada", str(a), str(b), "--salida", str(sin_flag)])
    _cargar_script().main(["pareada", str(a), str(b), "--todos-los-clasificadores", "--salida", str(con_flag)])
    sin = pd.read_csv(tmp_path / "s" / "sin_iql_vs_clasificadores.csv")
    con = pd.read_csv(tmp_path / "s" / "con_iql_vs_clasificadores.csv")
    assert list(sin["contra"]) == ["clf_logistica_prob_sin_revisita"]
    assert list(con["contra"]) == ["clf_logistica_prob_sin_revisita", "clf_logistica_prob_top3"]
    # IQL (21, 22, 25, 30) menos el clasificador top3 (14, 16, 17, 20): 7, 6, 8, 10 puntos.
    assert con.loc[1, "recompensa_economica_total_dif"] == pytest.approx(7.75e6)
    assert "Resultado neto (M ARS)" in con_flag.with_suffix(".md").read_text(encoding="utf-8")


def test_pareada_con_corte_usa_el_corte_de_iql(tmp_path):
    carpeta = _corrida_con_cortes(tmp_path)
    clasificador = tmp_path / "clf"
    clasificador.mkdir()
    pd.DataFrame(_filas_pareadas("clf_logistica_prob_sin_revisita", [15, 15, 15, 15], 0)).to_csv(
        clasificador / "metricas.csv", index=False,
    )
    salida = tmp_path / "s" / "corte"
    _cargar_script().main(["pareada", str(carpeta), str(clasificador), "--corte", "--salida", str(salida)])
    contra = pd.read_csv(tmp_path / "s" / "corte_iql_vs_clasificadores.csv")
    assert contra.loc[0, "aciertos_pct_dif"] == pytest.approx(10.0)  # 25 − 15, no 30 − 15


def test_pareada_trae_hallazgos_e_inspecciones(tmp_path):
    a, b = _corridas_pareadas(tmp_path)
    for carpeta in (a, b):
        filas = pd.read_csv(carpeta / "metricas.csv").to_dict("records")
        for fila in filas:
            fila["hallazgos"] = fila["aciertos_pct"] / 2
            fila["inspecciones"] = 100
            fila["resultado_inspecciones_ars"] = fila["aciertos_pct"] * 1e3
        pd.DataFrame(filas).to_csv(carpeta / "metricas.csv", index=False)
    _cargar_script().main(["pareada", str(a), str(b), "--salida", str(tmp_path / "s" / "n")])
    tabla = pd.read_csv(tmp_path / "s" / "n.csv").set_index("politica")
    assert tabla.loc["iql_muestreada", "hallazgos_media"] == pytest.approx(12.25)
    assert tabla.loc["iql_muestreada", "inspecciones_dif"] == pytest.approx(0.0)
    assert tabla.loc["iql_muestreada", "resultado_inspecciones_ars_media"] == pytest.approx(24.5e3)
    contra = pd.read_csv(tmp_path / "s" / "n_iql_vs_clasificadores.csv")
    for columna in ("hallazgos_dif", "inspecciones_dif", "resultado_inspecciones_ars_dif"):
        assert columna in contra and np.isfinite(contra.loc[0, columna])


def test_metricas_en_corte_sin_el_paso_elegido_falla(tmp_path):
    carpeta = _corrida_con_cortes(tmp_path)
    pd.DataFrame([{"politica": "iql_muestreada", "paso_elegido": 777}]).to_csv(carpeta / "corte_validacion.csv", index=False)
    with pytest.raises(ValueError, match="paso 777"):
        analisis.metricas_en_corte(carpeta, pd.read_csv(carpeta / "metricas.csv"))


def test_pareada_corta_si_las_corridas_tienen_distinto_historial(tmp_path):
    a, b = _corridas_pareadas(tmp_path)
    yaml.safe_dump({"historial": "data/h/prod_e005", "evaluacion": {"split": "validacion"}}, (a / "config.yaml").open("w"))
    yaml.safe_dump({"historial": "data/h/prod_e020", "evaluacion": {"split": "validacion"}}, (b / "config.yaml").open("w"))
    with pytest.raises(SystemExit):
        _cargar_script().main(["pareada", str(a), str(b), "--salida", str(tmp_path / "s")])
    yaml.safe_dump({"historial": "data/h/prod_e005", "evaluacion": {"split": "test"}}, (b / "config.yaml").open("w"))
    with pytest.raises(SystemExit):
        _cargar_script().main(["pareada", str(a), str(b), "--salida", str(tmp_path / "s")])


def test_pareada_avisa_solo_si_hay_cortes_sin_corte_validacion(tmp_path, capsys):
    a, b = _corridas_pareadas(tmp_path)
    _cargar_script().main(["pareada", str(a), str(b), "--corte", "--salida", str(tmp_path / "s1")])
    assert "no tiene corte_validacion.csv" not in capsys.readouterr().out
    (b / "cortes_metricas.csv").write_text("politica,paso\n", encoding="utf-8")
    _cargar_script().main(["pareada", str(a), str(b), "--corte", "--salida", str(tmp_path / "s2")])
    assert f"{b}: no tiene corte_validacion.csv" in capsys.readouterr().out
