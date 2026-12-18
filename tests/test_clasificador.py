import csv
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pytest
import yaml
from conftest import CRITERIO_CHICO, PARAMETROS_CHICO, SEMILLA_CRITERIO_CHICO, tipos_de

from robo_energia import registro
from robo_energia.evaluacion import METRICAS_RESUMEN
from robo_energia.historial import (
    ConfigCriterio, CriterioActual, DatasetHistorial, cargar_pueblo, generar_pueblo, parametros_pueblo,
)
from robo_energia.metodos.clasificador import (
    SOPORTES,
    DatasetSupervisado,
    PoliticaTopK,
    UMBRAL_SIMPLE,
    ajustar_calibracion,
    aplicar_calibracion,
    armar_dataset,
    contar_empates,
    curva_de_umbral,
    elegir_umbral,
    entrenar_regresor,
    fabrica_topk,
    elegir_soporte,
    medir_empates,
    puntajes_en_vivo,
    tabla_de_calibracion,
    variantes_de_soporte,
    variantes_de_umbral,
)
from robo_energia.metodos.comun import rng_desempate
from robo_energia.pueblo import ConfiguracionPueblo, Observacion, Pueblo

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location(
    "entrenar_clasificador", RAIZ / "scripts" / "entrenar_clasificador.py",
)
modulo = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(modulo)


def test_dataset_usa_solo_las_visitas_y_sus_features_previas(tmp_path, escribir_historial, monkeypatch):
    escribir_historial(tmp_path)
    historial = DatasetHistorial(tmp_path, "test")
    guardado = cargar_pueblo(tmp_path / "test" / "pueblo_99.npz")

    def sin_verdad(_):
        pytest.fail("El dataset supervisado consultó la verdad del simulador.")

    monkeypatch.setattr(Pueblo, "verdad_oraculo", sin_verdad)
    dataset = armar_dataset(tmp_path, "test")
    assert dataset.features.shape == (len(historial), historial.n_features)
    assert dataset.nombres_features == historial.nombres_features
    esperadas = []
    for i in range(len(historial)):
        transicion = historial.transicion(i)
        esperadas.append(transicion.obs.features[transicion.accion])
    np.testing.assert_array_equal(dataset.features, esperadas)
    np.testing.assert_array_equal(dataset.hallazgo, guardado["hallazgo"])
    np.testing.assert_array_equal(dataset.cobro_kwh, guardado["cobro_kwh"])


@pytest.mark.parametrize("usar_balance", [True, False])
def test_cobro_guardado_coincide_con_la_visita(usar_balance):
    parametros = dict(PARAMETROS_CHICO, usar_balance=usar_balance, recompensa="simple")
    arrays = generar_pueblo(parametros, CRITERIO_CHICO, 5, SEMILLA_CRITERIO_CHICO)
    pueblo = Pueblo(**parametros)
    pueblo.reset(5)
    cobros = []
    for casa in arrays["accion"]:
        cobros.append(pueblo.step(casa)[-1].get("cobro_kwh", np.nan))
    np.testing.assert_array_equal(arrays["cobro_kwh"], cobros)
    if usar_balance:
        assert (arrays["cobro_kwh"] > 0).any()


def test_cargar_historial_viejo_sin_cobro_kwh(tmp_path, escribir_historial):
    escribir_historial(tmp_path)
    ruta = tmp_path / "test" / "pueblo_99.npz"
    arrays = cargar_pueblo(ruta)
    del arrays["cobro_kwh"]
    antes = DatasetHistorial(tmp_path, "test").transicion(2)
    np.savez_compressed(ruta, **arrays)

    despues = DatasetHistorial(tmp_path, "test").transicion(2)
    assert despues.accion == antes.accion
    np.testing.assert_array_equal(antes.obs.features, despues.obs.features)
    dataset = armar_dataset(tmp_path, "test")
    assert dataset.cobro_kwh.shape == arrays["hallazgo"].shape and np.isnan(dataset.cobro_kwh).all()
    with pytest.raises(ValueError, match="generá un historial con cobro_kwh"):
        entrenar_regresor(dataset, {}, 0)


class _ProbabilidadPorColumna:
    def predict_proba(self, features):
        prob = features[:, 0]
        return np.column_stack([1 - prob, prob])


class _EnergiaPorColumna:
    def predict(self, features):
        return features[:, 1]


def test_topk_respeta_la_mascara_y_sin_rng_desempata_por_menor_indice():
    politica = PoliticaTopK(_ProbabilidadPorColumna())
    features = np.array([[0.9], [0.2], [0.8], [0.8]], dtype=np.float32)
    obs = Observacion(features, np.array([False, True, True, True]), 3)
    for esperada in (2, 3, 1):
        elegida = politica.elegir(obs)
        assert obs.disponibles[elegida] and elegida == esperada
        obs.disponibles[elegida] = False
        obs.visitas_restantes -= 1
    with pytest.raises(ValueError, match="No hay casas disponibles"):
        politica.elegir(obs)


def test_topk_con_rng_sortea_entre_las_empatadas_y_es_reproducible():
    features = np.array([[0.9], [0.2], [0.9], [0.5]], dtype=np.float32)
    obs = Observacion(features, np.array([True, True, True, True]), 3)
    elegidas = set()
    for semilla in range(20):
        primera = PoliticaTopK(_ProbabilidadPorColumna(), rng=rng_desempate(1, semilla)).elegir(obs)
        segunda = PoliticaTopK(_ProbabilidadPorColumna(), rng=rng_desempate(1, semilla)).elegir(obs)
        assert primera == segunda
        elegidas.add(primera)
    assert elegidas == {0, 2}
    obs.disponibles[0] = False
    for semilla in range(20):
        assert PoliticaTopK(_ProbabilidadPorColumna(), rng=rng_desempate(1, semilla)).elegir(obs) == 2
    unico = Observacion(np.array([[0.1], [0.7], [0.3]], dtype=np.float32), np.ones(3, dtype=bool), 3)
    assert PoliticaTopK(_ProbabilidadPorColumna(), rng=rng_desempate(1, 0)).elegir(unico) == 1


def test_fabrica_topk_siembra_el_desempate_por_modelo_y_pueblo():
    politica = PoliticaTopK(_ProbabilidadPorColumna())
    fabrica = fabrica_topk(politica, 4)
    assert politica.rng is None
    obs = Observacion(np.array([[0.9], [0.9]], dtype=np.float32), np.ones(2, dtype=bool), 2)
    assert fabrica(None, 7).elegir(obs) == fabrica(None, 7).elegir(obs)


def test_contar_empates_a_mano():
    cuentas = contar_empates(np.array([0.9, 0.9, 0.5, 0.5, 0.5]), 3)
    assert cuentas == {"empatadas_en_maximo": 2, "casas_hasta_el_corte": 5, "puntajes_distintos": 2, "casas": 5}


def test_medir_empates_da_una_fila_por_variante(tmp_path, escribir_historial):
    escribir_historial(tmp_path)
    politicas = {
        "prob": PoliticaTopK(_ProbabilidadPorColumna()),
        "valor": PoliticaTopK(_ProbabilidadPorColumna(), "valor", _EnergiaPorColumna()),
    }
    filas = medir_empates(politicas, tmp_path, "validacion", [6], 3)
    variantes_medidas = []
    for fila in filas:
        variantes_medidas.append(fila["variante"])
    assert variantes_medidas == ["prob", "valor"]
    for fila in filas:
        assert fila["semanas"] > 0
        assert 0 <= fila["pct_semanas_empate_maximo"] <= 100
        assert 0 <= fila["pct_semanas_empate_top_k"] <= 100
        assert 0 < fila["frac_puntajes_distintos"] <= 1


def test_topk_sin_revisita_saltea_casas_limpias_salvo_que_no_quede_otra():
    politica = PoliticaTopK(_ProbabilidadPorColumna(), indice_memoria=1)
    # La casa 0 tiene la mayor probabilidad pero se inspeccionó sin hallazgo hace poco.
    features = np.array([[0.9, 0.5], [0.2, 0.0], [0.6, 0.0]], dtype=np.float32)
    obs = Observacion(features, np.ones(3, dtype=bool), 3)
    assert politica.elegir(obs) == 2
    obs.disponibles[[1, 2]] = False
    assert politica.elegir(obs) == 0


def test_topk_valor_multiplica_probabilidad_por_energia():
    politica = PoliticaTopK(_ProbabilidadPorColumna(), "valor", _EnergiaPorColumna())
    # Las casas con mayor probabilidad y con mayor energía pierden contra el mayor producto.
    features = np.array([[0.9, 1], [0.4, 5], [0.1, 8]], dtype=np.float32)
    obs = Observacion(features, np.ones(len(features), dtype=bool), 3)
    assert politica.elegir(obs) == 1


def test_regresor_usa_solo_cobros_conocidos_de_visitas_con_hallazgo():
    dataset = DatasetSupervisado(
        np.ones((4, 1), dtype=np.float32), np.array([True, False, True, True]),
        np.array([8.0, 999.0, np.nan, 0.0]), ("consumo",),
    )
    regresor = entrenar_regresor(dataset, {"max_iter": 1}, semilla=2)
    assert regresor.random_state == 2
    assert regresor.predict([[1.0]])[0] == pytest.approx(4.0)


class _CriterioFijo:
    """Criterio falso (ε = 0) con la propensión fija de cada casa, en 0 donde no hay disponibles."""

    def __init__(self, propension, epsilon=0.0):
        self.config = ConfigCriterio(epsilon=epsilon)
        self._propension = np.array(propension, dtype=float)

    def probabilidades(self, obs):
        propension = np.where(obs.disponibles, self._propension, 0.0)
        return propension / propension.sum()


_PROB = [0.9, 0.8, 0.1, 0.5]
_PI = [0.01, 0.6, 0.3, 0.09]


def _obs_soporte(disponibles=(True, True, True, True)):
    features = np.array(_PROB, dtype=np.float32).reshape(-1, 1)
    return Observacion(features, np.array(disponibles), 3)


def _topk_con_soporte(soporte, parametro, pi=_PI, **campos):
    return PoliticaTopK(
        _ProbabilidadPorColumna(), criterio=_CriterioFijo(pi), soporte=soporte, parametro_soporte=parametro, **campos,
    )


def test_soporte_top_n_elige_entre_las_de_mayor_propension():
    obs = _obs_soporte()
    assert _topk_con_soporte("top_n", 2).elegir(obs) == 1
    assert _topk_con_soporte("top_n", 1).elegir(obs) == 1
    assert _topk_con_soporte("top_n", 4).elegir(obs) == 0  # todas: igual al clasificador solo


def test_soporte_umbral_descarta_las_de_baja_propension():
    obs = _obs_soporte()
    assert _topk_con_soporte("umbral", 0.2).elegir(obs) == 1
    assert _topk_con_soporte("umbral", 0.95).elegir(obs) == 1  # supera el máximo: queda la de π máxima
    assert _topk_con_soporte("umbral", 0.005).elegir(obs) == 0


def test_soporte_alfa_pondera_por_la_propension():
    mascaras = [(True, True, True, True), (True, False, True, True), (False, False, True, True)]
    for disponibles in mascaras:
        obs = _obs_soporte(disponibles)
        assert _topk_con_soporte("alfa", 0.0).elegir(obs) == PoliticaTopK(_ProbabilidadPorColumna()).elegir(obs)
    assert _topk_con_soporte("alfa", 1.0).elegir(_obs_soporte()) == 1  # argmax de p·π


def test_soporte_respeta_la_mascara_y_la_regla_de_no_revisitar():
    # La casa 1 tiene la mayor π pero no está disponible: nunca se elige.
    obs = _obs_soporte((True, False, True, True))
    for tipo, parametro in (("top_n", 1), ("umbral", 0.5), ("alfa", 1.0)):
        assert _topk_con_soporte(tipo, parametro).elegir(obs) != 1
    # Con la regla: la casa 1 (mayor π) tiene memoria, así que el soporte se aplica sobre las otras.
    features = np.array([[0.9, 0.0], [0.8, 1.0], [0.1, 0.0], [0.5, 0.0]], dtype=np.float32)
    obs = Observacion(features, np.ones(4, dtype=bool), 3)
    politica = _topk_con_soporte("top_n", 1, indice_memoria=1)
    assert politica.elegir(obs) == 2  # la de mayor π entre las permitidas (0, 2, 3)


@pytest.mark.parametrize("campos", [
    {"soporte": "raro", "parametro_soporte": 1},
    {"soporte": "top_n", "parametro_soporte": 1, "criterio": None},
    {"soporte": "top_n", "parametro_soporte": 1, "criterio": _CriterioFijo(_PI, epsilon=0.1)},
    {"soporte": "top_n", "parametro_soporte": 0},
    {"soporte": "top_n", "parametro_soporte": 2.5},
    {"soporte": "umbral", "parametro_soporte": 0},
    {"soporte": "umbral", "parametro_soporte": 1.5},
    {"soporte": "alfa", "parametro_soporte": -1},
])
def test_soporte_invalido_falla_claro(campos):
    campos = {"criterio": _CriterioFijo(_PI), **campos}
    with pytest.raises(ValueError):
        PoliticaTopK(_ProbabilidadPorColumna(), **campos)


def test_joblib_viejo_carga_sin_soporte():
    politica = PoliticaTopK(_ProbabilidadPorColumna())
    for clave in ("criterio", "soporte", "parametro_soporte"):
        del vars(politica)[clave]  # como un .joblib anterior a #63
    assert politica.soporte is None
    assert politica.elegir(_obs_soporte()) == 0


def test_variantes_de_soporte_arma_nombres_y_valida():
    assert variantes_de_soporte(None) == []
    variantes = variantes_de_soporte({"bases": ["prob", "valor"], "top_n": [3], "umbral": [1.0e-8], "alfa": [0.1]})
    nombres = []
    for variante in variantes:
        nombres.append(variante["nombre"])
    assert nombres == [
        "prob_top3", "prob_umbral1e-08", "prob_alfa0.1", "valor_top3", "valor_umbral1e-08", "valor_alfa0.1",
    ]
    assert variantes[1] == {"nombre": "prob_umbral1e-08", "base": "prob", "soporte": "umbral", "parametro": 1.0e-8}
    malos = (
        {"raro": [1]}, {"bases": ["x"], "top_n": [3]}, {"umbral": ["1e-8"]}, {"top_n": [0]}, {"alfa": [float("inf")]},
    )
    for malo in malos:
        with pytest.raises(ValueError):
            variantes_de_soporte(malo)


def test_elegir_soporte_toma_el_maximo_y_desempata_por_orden():
    resumen = [
        {"politica": "a_top3", "aciertos_pct_media": 10.0, "infractores_distintos_media": 5.0},
        {"politica": "a_top10", "aciertos_pct_media": 12.0, "infractores_distintos_media": 6.0},
        {"politica": "a_top30", "aciertos_pct_media": 12.0, "infractores_distintos_media": 7.0},
        {"politica": "b_top3", "aciertos_pct_media": 8.0, "infractores_distintos_media": 4.0},
        {"politica": "suelta", "aciertos_pct_media": 99.0},
    ]
    familias = {
        "a_top3": {"familia": "a", "soporte": "top_n", "parametro": 3},
        "a_top10": {"familia": "a", "soporte": "top_n", "parametro": 10},
        "a_top30": {"familia": "a", "soporte": "top_n", "parametro": 30},
        "b_top3": {"familia": "b", "soporte": "top_n", "parametro": 3},
    }
    filas = elegir_soporte(resumen, familias)
    elegidas = []
    for fila in filas:
        elegidas.append((fila["familia"], fila["politica"], fila["n_valores"]))
    assert elegidas == [("a", "a_top10", 3), ("b", "b_top3", 1)]
    assert filas[0]["parametro"] == 10 and filas[0]["infractores_distintos_media"] == 6.0
    assert np.isnan(filas[0]["recompensa_economica_total_media"])


def _leer(ruta):
    with ruta.open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def test_script_clasificador_punta_a_punta(tmp_path, escribir_historial):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100))
    corrida = modulo.main([
        "--historial", str(historial), "--semillas", "2", "--pueblos-test", "1",
        "--raiz-runs", str(tmp_path / "runs"), "--sin-copia",
    ])
    config = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    assert {"commit", "semilla", "dirty"} <= config.keys() and config["semilla"] == 2
    assert config["splits_efectivos"] == {"entrenamiento": [5], "validacion": [6], "test": [99, 100]}
    for tipo in ("logistica", "gbm"):
        guardadas = joblib.load(corrida / "modelos" / f"{tipo}_s2.joblib")
        assert set(guardadas) == {"prob", "valor", "prob_sin_revisita", "valor_sin_revisita"}
        assert guardadas["prob"].clasificador.random_state == 2

    metricas = _leer(corrida / "metricas.csv")
    por_politica = {}
    pueblos = set()
    for fila in metricas:
        por_politica[fila["politica"]] = fila
        pueblos.add(fila["semilla_pueblo"])
    variantes = ("prob", "valor", "prob_sin_revisita", "valor_sin_revisita")
    nombres = {"azar", "criterio", "criterio_e0", "oraculo"}
    for tipo in ("logistica", "gbm"):
        for variante in variantes:
            nombres.add(f"clf_{tipo}_{variante}")
    assert set(por_politica) == nombres
    assert len(metricas) == 12 and pueblos == {"6"}
    y = armar_dataset(historial, "entrenamiento", [6]).hallazgo
    assert int(por_politica["criterio"]["hallazgos"]) == y.sum()

    resumen = _leer(corrida / "resumen.csv")
    columnas = ["politica", "n_semillas", "n_pueblos"]
    for metrica in METRICAS_RESUMEN:
        for estadistico in ("media", "desvio_semillas", "desvio_pueblos"):
            columnas.append(f"{metrica}_{estadistico}")
    # Mismas columnas que entrenar_pueblo.py, en el mismo orden; puede haber otras (p. ej. IC) al final.
    assert list(resumen[0])[:len(columnas)] == columnas
    filas = _leer(corrida / "clasificacion.csv")
    assert len(filas) == 2
    for fila in filas:
        assert fila["split"] == "validacion"
        assert int(fila["n_visitas_historial"]) == 72
        assert 0 <= float(fila["auc"]) <= 1 and np.isfinite(float(fila["log_loss"]))
        for variante in variantes:
            metrica = por_politica[f"clf_{fila['modelo']}_{variante}"]
            assert float(fila[f"precision_top3_{variante}"]) == pytest.approx(
                int(metrica["hallazgos"]) / int(metrica["visitas"]),
            )
    empates = _leer(corrida / "empates.csv")
    assert len(empates) == 4  # dos modelos × dos variantes (prob y valor)
    variantes_medidas = set()
    for fila in empates:
        variantes_medidas.add(fila["variante"])
    assert variantes_medidas == {"prob", "valor"}


def _config_congelada(tmp_path, historial):
    config = yaml.safe_load((RAIZ / "configs" / "clasificador_e005.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(historial), semillas=[2], congelada=True)
    ruta = tmp_path / "congelada.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def test_test_sin_config_congelada_commiteada_no_corre(tmp_path, escribir_historial):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100))
    ruta = _config_congelada(tmp_path, historial)  # tmp_path no es un repositorio
    with pytest.raises(SystemExit):
        modulo.main(["--config", str(ruta), "--split", "test", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])
    with pytest.raises(SystemExit):
        modulo.main(["--config", str(ruta), "--semillas", "3", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])


def test_test_con_config_congelada_evalua_en_los_pueblos_de_test(tmp_path, escribir_historial, monkeypatch):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100))
    ruta = _config_congelada(tmp_path, historial)
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")

    corrida = modulo.main(["--config", str(ruta), "--split", "test", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])

    config = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    assert config["hash_config"] == "abc" and config["evaluacion"]["split"] == "test"
    pueblos = set()
    for fila in _leer(corrida / "metricas.csv"):
        pueblos.add(fila["semilla_pueblo"])
    assert pueblos == {"99", "100"}
    splits = set()
    for fila in _leer(corrida / "clasificacion.csv"):
        splits.add(fila["split"])
    assert splits == {"test"}


def test_criterio_sin_azar_reproduce_la_propension_del_historial(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path)
    nombres = tuple(manifiesto["features"])
    completo = CriterioActual(nombres, ConfigCriterio(**manifiesto["criterio"]), None)
    sin_azar = modulo.criterio_sin_azar(manifiesto)
    assert manifiesto["criterio"]["epsilon"] == 0.1 and sin_azar.config.epsilon == 0.0
    esperado = dict(manifiesto["criterio"], epsilon=0.0)
    assert ConfigCriterio(**esperado) == sin_azar.config
    historial = DatasetHistorial(tmp_path, "test")
    for i in range(len(historial)):
        transicion = historial.transicion(i)
        assert completo.probabilidades(transicion.obs)[transicion.accion] == transicion.prob_accion
        uniforme = transicion.obs.disponibles / transicion.obs.disponibles.sum()
        esperada = (completo.probabilidades(transicion.obs) - 0.1 * uniforme) / 0.9
        np.testing.assert_allclose(sin_azar.probabilidades(transicion.obs), esperada, atol=1e-12)


def test_script_clasificador_con_soporte(tmp_path, escribir_historial):
    historial = tmp_path / "hist"
    parametros = {**PARAMETROS_CHICO, "usar_historia_casa": True, "usar_cambio_consumo": True}
    manifiesto = escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100), parametros=parametros)
    config = yaml.safe_load((RAIZ / "configs" / "clasificador_prod_e005.yaml").read_text(encoding="utf-8"))
    config.update(
        historial=str(historial), semillas=[2], hilos=1, normalizacion=tipos_de(manifiesto["features"]),
        soporte={"bases": ["prob"], "top_n": [2], "umbral": [1.0e-8], "alfa": [0.1]},
    )
    ruta = tmp_path / "con_soporte.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    corrida = modulo.main(["--config", str(ruta), "--pueblos-test", "1", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])

    nombres = {"prob", "valor", "prob_sin_revisita", "valor_sin_revisita"}
    for soporte in ("top2", "umbral1e-08", "alfa0.1"):
        nombres.add(f"prob_{soporte}")
        nombres.add(f"prob_{soporte}_sin_revisita")
    for tipo in ("logistica", "gbm"):
        guardadas = joblib.load(corrida / "modelos" / f"{tipo}_s2.joblib")
        assert set(guardadas) == nombres
        assert guardadas["prob_top2_sin_revisita"].criterio.config.epsilon == 0.0
        assert guardadas["prob"].soporte is None
    politicas = set()
    for fila in _leer(corrida / "metricas.csv"):
        politicas.add(fila["politica"])
    assert "clf_gbm_prob_umbral1e-08_sin_revisita" in politicas
    elegidas = _leer(corrida / "soporte_validacion.csv")
    assert len(elegidas) == 12  # 2 modelos × 3 soportes × 2 reglas
    for fila in elegidas:
        assert int(fila["n_valores"]) == 1
    assert "precision_top3_prob_alfa0.1" in _leer(corrida / "clasificacion.csv")[0]


def test_soporte_mal_escrito_corta_antes_de_entrenar(tmp_path, escribir_historial):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100))
    config = yaml.safe_load((RAIZ / "configs" / "clasificador_e005.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(historial), soporte={"umbral": ["1e-8"]})
    ruta = tmp_path / "mala.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with pytest.raises(SystemExit):
        modulo.main(["--config", str(ruta), "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])
    assert not (tmp_path / "runs").exists()


def test_configs_de_clasificador_de_produccion_son_coherentes():
    historiales = {}
    # La variante de baja prevalencia (#76) vive en su propia config de historial.
    for archivo in ("historial_produccion.yaml", "historial_produccion_baja.yaml"):
        historial = yaml.safe_load((RAIZ / "configs" / archivo).read_text(encoding="utf-8"))
        for variante in historial["variantes"]:
            historiales[variante] = historial
    rutas = sorted(r for r in (RAIZ / "configs").glob("clasificador_prod_*.yaml") if not r.stem.endswith("_congelada"))
    assert len(rutas) == 4
    primera = None
    for ruta in rutas:
        config = yaml.safe_load(ruta.read_text(encoding="utf-8"))
        variante = Path(config["historial"]).name
        assert variante in historiales, ruta.name
        nombres = Pueblo(**parametros_pueblo(historiales[variante], RAIZ, variante)).nombres_features
        assert len(nombres) == 14 and config["normalizacion"] == tipos_de(nombres), ruta.name
        assert config["congelada"] is False
        assert len(variantes_de_soporte(config["soporte"])) == 26
        del config["historial"]
        if primera is None:
            primera = config
        assert config == primera, ruta.name


def test_configs_de_clasificador_congeladas_llevan_un_valor_por_tipo():
    """La congelada (#62) es la de validación con un solo valor por tipo de soporte, elegido en validación."""
    congeladas = sorted((RAIZ / "configs").glob("clasificador_prod_*_congelada.yaml"))
    assert congeladas
    for ruta in congeladas:
        config = yaml.safe_load(ruta.read_text(encoding="utf-8"))
        original = yaml.safe_load((ruta.parent / ruta.name.replace("_congelada", "")).read_text(encoding="utf-8"))
        assert config["congelada"] is True
        soporte, grilla = config.pop("soporte"), original.pop("soporte")
        assert set(soporte["bases"]) <= set(grilla["bases"])
        for tipo in SOPORTES:
            assert len(soporte[tipo]) == 1 and soporte[tipo][0] in grilla[tipo], (ruta.name, tipo)
        config.pop("congelada")
        original.pop("congelada")
        assert config == original, ruta.name


def test_soporte_con_varios_valores_no_corre_en_test(tmp_path, escribir_historial, monkeypatch):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100))
    config = yaml.safe_load((RAIZ / "configs" / "clasificador_e005.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(historial), semillas=[2], congelada=True, soporte={"top_n": [3, 10]})
    ruta = tmp_path / "congelada_soporte.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")  # pasa el protocolo
    with pytest.raises(SystemExit):
        modulo.main(["--config", str(ruta), "--split", "test", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])


# --- #60: no inspeccionar ---


class _ProbabilidadPorFeature:
    """Clasificador falso: la probabilidad es una feature en [0, 1] (aquí la tasa de hallazgos de la zona)."""

    def __init__(self, columna):
        self.columna = columna

    def predict_proba(self, features):
        prob = np.clip(features[:, self.columna], 0.01, 0.99)
        return np.column_stack([1 - prob, prob])


def _politica_chica(**campos):
    nombres = Pueblo(**PARAMETROS_CHICO).nombres_features
    clasificador = _ProbabilidadPorFeature(nombres.index("tasa_hallazgos_zona"))
    campos = {"indice_memoria": nombres.index("inspeccion_sin_hallazgo_reciente"), **campos}
    return PoliticaTopK(clasificador, **campos)


def _acciones_del_episodio(politica, semilla=3, pasos=30):
    pueblo = Pueblo(**PARAMETROS_CHICO)
    obs = pueblo.reset(semilla)
    politica = PoliticaTopK(**{**vars(politica), "rng": rng_desempate(0, semilla)})
    acciones = []
    for _ in range(pasos):
        accion = politica.elegir(obs)
        acciones.append(accion)
        obs, _, _, _, _ = pueblo.step(accion)
    return acciones, politica.rng.bit_generator.state


def test_umbral_none_y_umbral_cero_eligen_igual():
    nombres = Pueblo(**PARAMETROS_CHICO).nombres_features
    criterio = CriterioActual(tuple(nombres), ConfigCriterio(epsilon=0.0), None)
    soportes = ({}, {"criterio": criterio, "soporte": "top_n", "parametro_soporte": 5})
    for soporte in soportes:
        sin_umbral = _acciones_del_episodio(_politica_chica(**soporte))
        con_cero = _acciones_del_episodio(_politica_chica(umbral_inspeccion=0.0, **soporte))
        con_cero_y_platt = _acciones_del_episodio(_politica_chica(umbral_inspeccion=0.0, calibracion=(0.0, 1.0), **soporte))
        assert sin_umbral == con_cero == con_cero_y_platt
        assert len(set(sin_umbral[0])) > 3


def test_umbral_alto_no_inspecciona_y_usa_el_calibrado():
    obs = _obs_soporte()
    politica = PoliticaTopK(_ProbabilidadPorColumna(), umbral_inspeccion=0.95)
    assert politica.elegir(obs) == obs.disponibles.size == 4
    # Con Platt (2, 1) la probabilidad 0,9 sube a ≈ 0,985 y la misma casa pasa el umbral.
    subida = PoliticaTopK(_ProbabilidadPorColumna(), umbral_inspeccion=0.95, calibracion=(2.0, 1.0))
    assert subida.elegir(obs) == 0
    # El salto atraviesa la regla de no revisitar.
    features = np.array([[0.9, 0.0], [0.8, 1.0], [0.1, 0.0], [0.5, 0.0]], dtype=np.float32)
    obs2 = Observacion(features, np.ones(4, dtype=bool), 3)
    sin_revisita = PoliticaTopK(_ProbabilidadPorColumna(), indice_memoria=1, umbral_inspeccion=0.95)
    assert sin_revisita.elegir(obs2) == 4


def test_umbral_invalido_falla_claro():
    for malo in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="umbral_inspeccion"):
            PoliticaTopK(_ProbabilidadPorColumna(), umbral_inspeccion=malo)


def test_calibrado_a_mano():
    for p in (0.05, 0.3, 0.9):
        assert aplicar_calibracion(p, (0.0, 1.0), "prob") == pytest.approx(p, abs=1e-12)
    assert aplicar_calibracion(5.0, (10.0, 2.0), "valor") == 20.0
    assert aplicar_calibracion(5.0, (-30.0, 2.0), "valor") == 0.0
    assert aplicar_calibracion(0.3, None, "prob") == 0.3


def test_ajustar_calibracion_y_rechaza_pendiente_negativa():
    azar = np.random.default_rng(0)
    p = azar.uniform(0.05, 0.95, 20_000)
    mitad = azar.random(p.size) < p / 2
    a, b = ajustar_calibracion(p, mitad, "prob")
    assert b > 0
    calibrada = aplicar_calibracion(0.8, (a, b), "prob")
    assert calibrada < 0.8 and calibrada == pytest.approx(0.4, abs=0.05)
    tabla = tabla_de_calibracion(p, mitad, (a, b), "prob")
    casos = 0
    for fila in tabla:
        casos += fila["n"]
    assert len(tabla) == 10 and casos == p.size
    suma_calibrada = suma_real = 0.0
    for fila in tabla:
        suma_calibrada += fila["n"] * fila["calibrado_medio"]
        suma_real += fila["n"] * fila["real_medio"]
    assert suma_calibrada == pytest.approx(suma_real, rel=1e-3)  # la logística con intercepto conserva la media

    kwh = 1.0 + 2.0 * p + azar.normal(0, 0.1, p.size)
    a, b = ajustar_calibracion(p, kwh, "valor")
    assert (a, b) == pytest.approx((1.0, 2.0), abs=0.05)
    with pytest.raises(ValueError, match="no ordena"):
        ajustar_calibracion(p, azar.random(p.size) < 1 - p, "prob")
    with pytest.raises(ValueError, match="no ordena"):
        ajustar_calibracion(p, 3.0 - p, "valor")


def test_puntajes_en_vivo_da_una_fila_por_paso():
    def crear():
        return Pueblo(**PARAMETROS_CHICO)

    politica = _politica_chica()
    puntajes, rinde = puntajes_en_vivo(politica, crear, (1, 2), 0)
    visitas = crear().configuracion.visitas_por_episodio
    assert puntajes.shape == rinde.shape == (visitas * 2,)
    assert set(np.unique(rinde)) <= {0.0, 1.0}
    assert (puntajes > 0).all()
    con_umbral = _politica_chica(umbral_inspeccion=2.0)
    with pytest.raises(ValueError, match="no puede llevar umbral"):
        puntajes_en_vivo(con_umbral, crear, (1,), 0)


def test_variantes_de_umbral_arma_nombres_y_valida():
    assert variantes_de_umbral(None) == []
    assert len(variantes_de_umbral({"umbrales": {"prob": [0.2]}, "objetivos": None})) == 1
    bloque = {
        "bases": ["prob", "valor", "prob_top10"], "umbrales": {"prob": [0.25, 0.0909], "valor": [75.0]},
        "objetivos": {"prob": "recompensa_total"}, "costos_sensibilidad": [0.0, 30000.0],
    }
    variantes = variantes_de_umbral(bloque)
    nombres = []
    for variante in variantes:
        nombres.append(variante["nombre"])
    assert nombres == ["prob_u0.25", "prob_u0.0909", "valor_u75", "prob_top10_u0.25", "prob_top10_u0.0909"]
    assert variantes[0] == {"nombre": "prob_u0.25", "base": "prob", "umbral": 0.25}
    malos = (
        {"raro": 1, "umbrales": {"prob": [0.2]}},
        {"umbrales": {"prob": [0.0]}},
        {"umbrales": {"prob": [-1.0]}},
        {"umbrales": {"prob": ["0.2"]}},
        {"umbrales": {"prob": [True]}},
        {"bases": ["otra"], "umbrales": {"prob": [0.2]}},
        {"umbrales": {"prob": [0.2]}, "objetivos": {"prob": "no_existe"}},
        {"umbrales": {"prob": [0.2]}, "objetivos": {"prob": "aciertos_pct"}},
        {"umbrales": {"prob": [0.2]}, "costos_sensibilidad": [-1.0]},
        {"bases": ["prob"], "umbrales": {"valor": [75.0]}},
    )
    for malo in malos:
        with pytest.raises(ValueError):
            variantes_de_umbral(malo)


def test_elegir_umbral_y_sensibilidad_a_mano():
    def fila(politica, neto, inspecciones, objetivo=0.0):
        return {
            "politica": politica, "recompensa_economica_total_media": neto, "inspecciones_media": inspecciones,
            "recompensa_total_media": objetivo, "hallazgos_media": inspecciones / 4,
            "resultado_inspecciones_ars_media": neto, "cobro_kwh_total_media": 0.0,
        }

    resumen = [
        fila("a_u0", -100.0, 150.0, 5.0), fila("a_u50", -80.0, 100.0, 7.0), fila("a_u90", -80.0, 20.0, 7.0),
        fila("b_u0", -10.0, 150.0, 1.0), fila("suelta", 999.0, 1.0),
    ]
    familias = {
        "a_u0": {"familia": "a", "umbral": 0.0}, "a_u50": {"familia": "a", "umbral": 50.0},
        "a_u90": {"familia": "a", "umbral": 90.0}, "b_u0": {"familia": "b", "umbral": 0.0},
    }
    elegidas = elegir_umbral(resumen, familias, "recompensa_economica_total")
    resultado = []
    for fila_elegida in elegidas:
        resultado.append((fila_elegida["familia"], fila_elegida["umbral_elegido"], fila_elegida["n_umbrales"]))
    assert resultado == [("a", 50.0, 3), ("b", 0.0, 1)]
    assert elegir_umbral(resumen, familias, "recompensa_total")[0]["umbral_elegido"] == 50.0
    # Con visitas gratis (costo 0 en vez de 30.000) el neto sube 30.000·inspecciones: conviene inspeccionar más.
    gratis = elegir_umbral(resumen, familias, "recompensa_economica_total", 0.0, 30_000.0)
    assert gratis[0]["umbral_elegido"] == 0.0 and gratis[0]["valor"] == -100.0 + 30_000.0 * 150.0
    caro = elegir_umbral(resumen, familias, "recompensa_economica_total", 60_000.0, 30_000.0)
    assert caro[0]["umbral_elegido"] == 90.0

    curva = curva_de_umbral(resumen[:3], familias)
    umbrales = []
    for fila_curva in curva:
        umbrales.append(fila_curva["umbral"])
    assert umbrales == [0.0, 50.0, 90.0]


def test_joblib_viejo_carga_sin_umbral():
    politica = PoliticaTopK(_ProbabilidadPorColumna())
    for clave in ("umbral_inspeccion", "calibracion"):
        del vars(politica)[clave]  # como un .joblib anterior a #60
    assert politica.umbral_inspeccion is None
    assert politica.elegir(_obs_soporte()) == 0


_UMBRALES_CHICOS = {
    "bases": ["prob", "valor"], "umbrales": {"prob": [0.0909, 0.9], "valor": [1.0]},
    "costos_sensibilidad": [0.0, 30000.0],
}


def _config_umbral(tmp_path, historial, bloque, **campos):
    config = yaml.safe_load((RAIZ / "configs" / "clasificador_e005.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(historial), semillas=[2], hilos=1, **campos)
    if bloque is not None:
        config["no_inspeccionar"] = bloque
    ruta = tmp_path / f"umbral_{len(list(tmp_path.glob('umbral_*.yaml')))}.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def test_script_clasificador_con_umbral(tmp_path, escribir_historial):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6, 7), test=(99, 100))
    corridas = []
    for bloque in (None, _UMBRALES_CHICOS):
        ruta = _config_umbral(tmp_path, historial, bloque, pueblos_validacion=1)
        raiz = tmp_path / ("runs_con" if bloque else "runs_sin")
        corridas.append(modulo.main(["--config", str(ruta), "--raiz-runs", str(raiz), "--sin-copia"]))
    sin, con = corridas

    for nombre in ("calibracion_umbral.csv", "curva_umbral.csv", "umbral_validacion.csv"):
        assert (con / nombre).exists() and not (sin / nombre).exists()
    for tipo in ("logistica", "gbm"):
        guardadas = joblib.load(con / "modelos" / f"{tipo}_s2_umbral.joblib")
        assert set(guardadas) == {"prob_u0.0909_sin_revisita", "prob_u0.9_sin_revisita", "valor_u1_sin_revisita"}
        assert guardadas["prob_u0.9_sin_revisita"].umbral_inspeccion == 0.9
        assert guardadas["prob_u0.9_sin_revisita"].calibracion[1] > 0
    metricas = {}
    for fila in _leer(con / "metricas.csv"):
        metricas[(fila["politica"], fila["semilla_modelo"])] = fila
    assert ("clf_logistica_prob_u0.0909_sin_revisita", "2") in metricas
    alto = metricas[("clf_logistica_prob_u0.9_sin_revisita", "2")]
    assert int(alto["inspecciones"]) < int(alto["visitas"])
    base = metricas[("clf_logistica_prob_sin_revisita", "2")]
    assert int(base["inspecciones"]) == int(base["visitas"])

    curva = _leer(con / "curva_umbral.csv")
    cero = None
    for fila in curva:
        if fila["familia"] == "clf_logistica_prob_sin_revisita" and float(fila["umbral"]) == 0.0:
            cero = fila
    assert float(cero["inspecciones_media"]) == int(base["inspecciones"])
    assert float(cero["hallazgos_media"]) == int(base["hallazgos"])
    assert len(curva) == 2 * (3 + 2)  # 2 modelos × (prob: base + 2 umbrales; valor: base + 1)

    elegidos = _leer(con / "umbral_validacion.csv")
    criterios = set()
    for fila in elegidos:
        criterios.add(fila["criterio"])
    assert criterios == {"objetivo", "cobro_menos_costo", "neto_costo_0", "neto_costo_30000"}
    teoricos = set()
    for fila in elegidos:
        teoricos.add(round(float(fila["umbral_teorico"]), 6))
    assert teoricos == {round(UMBRAL_SIMPLE, 6), 200.0}

    for fila in elegidos:
        if fila["criterio"].startswith("neto_costo_"):
            assert float(fila["neto_a_costo_media"]) == pytest.approx(float(fila["valor"]))
            assert float(fila["recompensa_economica_total_media"]) == pytest.approx(float(fila["valor"]))
        else:
            assert "neto_a_costo_media" in fila and fila["neto_a_costo_media"] == ""

    assert (con / "clasificacion.csv").read_text(encoding="utf-8") == (sin / "clasificacion.csv").read_text(encoding="utf-8")
    assert (con / "empates.csv").read_text(encoding="utf-8") == (sin / "empates.csv").read_text(encoding="utf-8")


def test_umbral_con_varios_valores_no_corre_en_test(tmp_path, escribir_historial, monkeypatch):
    historial = tmp_path / "hist"
    escribir_historial(historial, entrenamiento=(5, 6), test=(99, 100))
    ruta = _config_umbral(tmp_path, historial, {"umbrales": {"prob": [0.1, 0.2]}}, congelada=True)
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")  # pasa el protocolo
    with pytest.raises(SystemExit):
        modulo.main(["--config", str(ruta), "--split", "test", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])
    mala = _config_umbral(tmp_path, historial, {"umbrales": {"prob": [-0.1]}})
    with pytest.raises(SystemExit):
        modulo.main(["--config", str(mala), "--raiz-runs", str(tmp_path / "runs"), "--sin-copia"])
    assert not (tmp_path / "runs").exists()


def test_config_de_umbral_es_coherente():
    produccion = yaml.safe_load((RAIZ / "configs" / "historial_produccion.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((RAIZ / "configs" / "clasificador_umbral_prod_e005.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((RAIZ / "configs" / "clasificador_prod_e005.yaml").read_text(encoding="utf-8"))
    parametros = parametros_pueblo(produccion, RAIZ, "prod_e005")
    nombres = Pueblo(**parametros).nombres_features
    assert config["normalizacion"] == base["normalizacion"] == tipos_de(nombres)
    assert config["historial"] == base["historial"] and config["congelada"] is False
    assert "soporte" not in config and list(config["clasificadores"]) == ["logistica"]
    variantes = variantes_de_umbral(config["no_inspeccionar"])
    assert len(variantes) == 12 + 10
    bloque = config["no_inspeccionar"]
    pueblo = ConfiguracionPueblo(**parametros)
    assert 0.0909 in bloque["umbrales"]["prob"]
    assert pueblo.costo_visita / pueblo.tarifa_kwh in bloque["umbrales"]["valor"]
    assert round(UMBRAL_SIMPLE, 4) == 0.0909


def test_metricas_a_costo_ajusta_el_neto_por_inspeccion():
    filas = [
        {"politica": "a", "semilla_pueblo": 1, "inspecciones": 100, "recompensa_economica_total": -50.0,
         "resultado_inspecciones_ars": 10.0},
        {"politica": "b", "semilla_pueblo": 1, "inspecciones": 40, "recompensa_economica_total": -60.0,
         "resultado_inspecciones_ars": 5.0},
    ]
    gratis = modulo.metricas_a_costo(filas, 0.0, 3.0)
    assert gratis[0]["recompensa_economica_total"] == -50.0 + 300.0
    assert gratis[1]["recompensa_economica_total"] == -60.0 + 120.0
    assert gratis[1]["resultado_inspecciones_ars"] == 5.0 + 120.0
    assert filas[0]["recompensa_economica_total"] == -50.0  # no toca el original
    pareada = modulo.diferencia_pareada(gratis, "a", "b", "recompensa_economica_total")
    assert pareada["media"] == 190.0
