"""Ensamble por promedio de rangos de IQL y el GBM (#78)."""

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

from robo_energia.datos import Normalizador
from robo_energia.metodos import crear_metodo, guardar_modelo
from robo_energia.metodos.clasificador import PoliticaTopK
from robo_energia.metodos.comun import PoliticaGreedy
from robo_energia.pueblo import NOMBRE_FEATURE_MEMORIA, Observacion
from robo_energia.soporte import PoliticaEnsamble, promedio_de_rangos, rangos


def test_rangos_a_mano():
    assert rangos(np.array([10.0, -1.0, 5.0])).tolist() == [1.0, 0.0, 0.5]
    assert rangos(np.array([3.0, 3.0, 1.0, 9.0])).tolist() == [0.5, 0.5, 0.0, 1.0]
    assert rangos(np.array([7.0])).tolist() == [1.0]


def test_promedio_de_rangos_a_mano():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([3.0, 1.0, 2.0])
    assert promedio_de_rangos(a, b, 0.5).tolist() == [0.5, 0.25, 0.75]
    assert promedio_de_rangos(a, b, 1.0).tolist() == [0.0, 0.5, 1.0]
    assert promedio_de_rangos(a, b, 0.0).tolist() == [1.0, 0.0, 0.5]


class _Clasificador:
    """Puntúa con la columna 1 de las features."""

    def puntajes(self, features):
        return features[:, 1].astype(np.float64)


def _ensamble(peso):
    nombres = ("a", "b")
    normalizador = Normalizador.ajustar(np.zeros((1, 2)), nombres, dict.fromkeys(nombres, "identidad"))
    iql = PoliticaGreedy(lambda casas, visitas: casas[:, :, 0])
    return PoliticaEnsamble(iql, normalizador, _Clasificador(), peso)


def _obs(columna_0, columna_1, disponibles):
    features = np.stack([columna_0, columna_1], axis=1).astype(np.float32)
    return Observacion(features, np.array(disponibles), 1)


def test_ensamble_con_peso_extremo_elige_como_cada_motor():
    obs = _obs([1, 5, 2, 9], [8, 1, 3, 2], [True, True, True, False])
    assert _ensamble(1.0).elegir(obs) == 1  # solo IQL: la casa 3 no está disponible
    assert _ensamble(0.0).elegir(obs) == 0  # solo el clasificador
    assert _ensamble(0.5).elegir(obs) == 0  # rangos (0, 1, 0.5) y (1, 0, 0.5): empatan 0 y 1 → menor índice


def test_ensamble_desempata_por_indice_y_mezcla_rangos():
    obs = _obs([3, 3, 3], [4, 4, 4], [True, True, True])
    assert _ensamble(0.5).elegir(obs) == 0
    obs = _obs([1, 2, 3, 0], [1, 3, 2, 9], [True, True, True, True])
    assert _ensamble(0.5).elegir(obs) == 1  # promedios (1/6, 2/3, 2/3, 1/2): empatan 1 y 2


@pytest.fixture
def script():
    ruta = Path(__file__).resolve().parents[1] / "scripts" / "evaluar_ensamble.py"
    espec = importlib.util.spec_from_file_location("evaluar_ensamble", ruta)
    modulo = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(modulo)
    return modulo


def _preparar(tmp_path, escribir_historial):
    historial = tmp_path / "historial"
    manifiesto = escribir_historial(historial, entrenamiento=(5, 6, 7))
    nombres = manifiesto["features"]
    config = {
        "historial": str(historial), "evaluacion": {"split": "validacion"},
        "splits_efectivos": {"validacion": [6, 7], "test": [99]},
    }
    iql, gbm = tmp_path / "iql", tmp_path / "gbm"
    for carpeta in (iql / "modelos", iql / "checkpoints", gbm / "modelos"):
        carpeta.mkdir(parents=True)
    for carpeta in (iql, gbm):
        (carpeta / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (iql / "corte_validacion.csv").write_text("politica,paso_elegido\niql_argmax_q_sin_revisita,2\n", encoding="utf-8")
    normalizador = Normalizador.ajustar(np.zeros((1, len(nombres))), nombres, dict.fromkeys(nombres, "identidad"))
    azar = np.random.default_rng(0)
    for semilla in (0, 1):
        metodo = crear_metodo("iql", {}, len(nombres))
        guardar_modelo(
            iql / "checkpoints" / f"iql_s{semilla}_p000002.pt", nombre="iql", tipo="iql", params={}, metodo=metodo,
            normalizador=normalizador, nombres_features=nombres, semilla=semilla, pasos=2,
        )
        x = azar.normal(size=(60, len(nombres))).astype(np.float32)
        modelo = HistGradientBoostingClassifier(max_iter=3, random_state=semilla).fit(x, np.arange(60) % 2)
        memoria = nombres.index(NOMBRE_FEATURE_MEMORIA)
        politicas = {"prob_sin_revisita": PoliticaTopK(modelo, indice_memoria=memoria)}
        joblib.dump(politicas, gbm / "modelos" / f"gbm_s{semilla}.joblib")
    (iql / "modelos" / "iql_s0.pt").write_bytes(b"")  # solo para listar semillas; se evalúa el corte
    (iql / "modelos" / "iql_s1.pt").write_bytes(b"")
    return iql, gbm


def test_script_de_punta_a_punta(tmp_path, escribir_historial, script, monkeypatch):
    iql, gbm = _preparar(tmp_path, escribir_historial)
    monkeypatch.setattr(script, "RAIZ", tmp_path)
    script.main(["--corrida-iql", str(iql), "--corrida-gbm", str(gbm), "--copia"])
    metricas = pd.read_csv(iql / "ensamble_metricas_validacion.csv")
    assert set(metricas["politica"]) == {
        "ensamble_rangos_sin_revisita", "iql_argmax_q_sin_revisita", "clf_gbm_prob_sin_revisita", "criterio_e0",
    }
    assert set(metricas["semilla_pueblo"]) == {6, 7}
    assert set(metricas["semilla_modelo"].dropna()) == {0, 1}
    resumen = pd.read_csv(iql / "ensamble_resumen_validacion.csv")
    assert "hallazgos_por_infractor" in resumen
    pareada = pd.read_csv(iql / "ensamble_pareada_validacion.csv")
    assert len(pareada) == 18 and set(pareada["n_pueblos"]) == {2}
    assert (tmp_path / "outputs" / "results" / "ensamble_resumen_iql_validacion.csv").exists()


def test_script_se_niega_en_test_sin_config_congelada(tmp_path, escribir_historial, script, capsys):
    iql, gbm = _preparar(tmp_path, escribir_historial)
    with pytest.raises(SystemExit, match="2"):
        script.main(["--corrida-iql", str(iql), "--corrida-gbm", str(gbm), "--split", "test"])
    assert "#62" in capsys.readouterr().err
    sin_congelar = tmp_path / "config.yaml"
    sin_congelar.write_text("congelada: false\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        script.main(["--corrida-iql", str(iql), "--corrida-gbm", str(gbm), "--split", "test", "--config", str(sin_congelar)])
