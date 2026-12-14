import csv
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pytest
import yaml
from conftest import CRITERIO_CHICO, PARAMETROS_CHICO, SEMILLA_CRITERIO_CHICO

from robo_energia import registro
from robo_energia.evaluacion import METRICAS_RESUMEN
from robo_energia.historial import DatasetHistorial, cargar_pueblo, generar_pueblo
from robo_energia.metodos.clasificador import (
    DatasetSupervisado,
    PoliticaTopK,
    armar_dataset,
    contar_empates,
    entrenar_regresor,
    fabrica_topk,
    medir_empates,
)
from robo_energia.metodos.comun import rng_desempate
from robo_energia.pueblo import Observacion, Pueblo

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
