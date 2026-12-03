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


def test_main_crea_salidas(tmp_path):
    espec = importlib.util.spec_from_file_location(
        "analizar_resultados", Path(__file__).resolve().parent.parent / "scripts" / "analizar_resultados.py")
    script = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(script)
    ruta = _corrida(tmp_path, "e005", politicas=("azar", "criterio", "iql_greedy"), valores=_valores())
    vacia = tmp_path / "incompleta"
    vacia.mkdir()
    salida = tmp_path / "salida"
    script.main(["--corridas", str(ruta), str(vacia), "--salida", str(salida)])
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
