"""Soporte del criterio para las políticas de Torch (#63)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from robo_energia.datos import Normalizador
from robo_energia.evaluacion import fabrica_de_pueblos, politicas_de_modelo
from robo_energia.historial import criterio_sin_azar
from robo_energia.metodos import crear_metodo, guardar_modelo
from robo_energia.metodos.comun import PoliticaGreedy
from robo_energia.pueblo import NOMBRE_FEATURE_MEMORIA, NOMBRES_FEATURES, Observacion
from robo_energia.soporte import politicas_con_soporte


def _normalizador(nombres):
    return Normalizador.ajustar(np.zeros((1, len(nombres))), nombres, dict.fromkeys(nombres, "identidad"))


class _MetodoDeJuguete:
    def politica(self, rng=None):
        return PoliticaGreedy(lambda casas, visitas: casas[:, :, 0], rng=rng)

    politica_q = politica


def test_reglas_sobre_disponibles_y_sin_revisita():
    nombres = (*NOMBRES_FEATURES, NOMBRE_FEATURE_MEMORIA)
    memoria = nombres.index(NOMBRE_FEATURE_MEMORIA)
    criterio = criterio_sin_azar({
        "features": nombres, "criterio": {"epsilon": 0.9, "peso_denuncia": 1, "peso_memoria": 0, "temperatura": 1},
    })
    assert criterio.config.epsilon == 0
    features = np.zeros((5, len(nombres)), dtype=np.float32)
    features[:, 0] = [-3, -4, -2, -1, 20]
    features[:, nombres.index("denuncia_semana")] = [3, 2, 2, 0, 10]
    features[0, memoria] = 1
    obs = Observacion(features, np.array([True, True, True, True, False]), 1)
    grilla = {"top_n": [1, 2], "umbral": [0.15, 0.3, 1.0e-12, 0.95], "alfa": [0, 2]}
    politicas, familias = politicas_con_soporte(
        "iql", "iql", _MetodoDeJuguete(), _normalizador(nombres), 0, criterio, grilla, memoria,
    )

    def elegir(variante, observacion=obs):
        return politicas[f"iql_{variante}"](None, 5).elegir(observacion)

    for modo in ("greedy", "argmax_q"):
        assert elegir(modo) == 3
        assert elegir(f"{modo}_top_n1") == 0
        assert elegir(f"{modo}_top_n2") == 2  # entran las dos que empatan en el corte
        assert elegir(f"{modo}_umbral0.15") == 2
        assert elegir(f"{modo}_umbral0.95") == 0  # ninguna llega
        assert elegir(f"{modo}_umbral0.3") == 0
        assert elegir(f"{modo}_umbral0.3_sin_revisita") == 2  # π se renormaliza sin la casa 0
        assert elegir(f"{modo}_top_n1_sin_revisita") == 2
        assert elegir(f"{modo}_umbral1e-12") == 3
    assert elegir("greedy_alfa0") == 3
    assert elegir("greedy_alfa2") == 0
    assert elegir("greedy_alfa2_sin_revisita") == 2
    assert not any("argmax_q_alfa" in nombre for nombre in politicas)
    assert familias["iql_greedy_top_n2"]["familia"] == "iql_greedy_top_n"

    todas_limpias = features.copy()
    todas_limpias[:, memoria] = 1
    assert elegir("greedy_top_n1_sin_revisita", Observacion(todas_limpias, obs.disponibles, 1)) == 0


@pytest.mark.parametrize("tipo", ["bc", "dqn", "iql"])
def test_soporte_neutro_y_bases_reproducen_el_episodio_bit_a_bit(tmp_path, escribir_historial, tipo):
    manifiesto = escribir_historial(tmp_path)
    crear = fabrica_de_pueblos(manifiesto, "validacion")
    nombres = manifiesto["features"]
    memoria = nombres.index(NOMBRE_FEATURE_MEMORIA)
    normalizador = _normalizador(nombres)
    metodo = crear_metodo(tipo, {}, len(nombres))
    # Empates en cada paso para verificar también la secuencia del rng.
    with torch.no_grad():
        for red in metodo.modulos().values():
            for peso in red.parameters():
                peso.zero_()
    antiguas = politicas_de_modelo(tipo, tipo, metodo, normalizador, 3, ["greedy"], memoria)
    nuevas, _ = politicas_con_soporte(
        tipo, tipo, metodo, normalizador, 3, criterio_sin_azar(manifiesto),
        {"top_n": [manifiesto["n_casas"]], "alfa": [0]}, memoria,
    )

    def trayectoria(fabrica):
        pueblo = crear()
        obs = pueblo.reset(6)
        politica = fabrica(pueblo, 6)
        filas = []
        terminado = False
        while not terminado:
            casa = politica.elegir(obs)
            obs, recompensa, gamma, terminado, _ = pueblo.step(casa)
            filas.append((casa, np.array([recompensa, gamma]).tobytes(), obs.features.tobytes(), obs.disponibles.tobytes()))
        return filas

    for base, (antigua, _) in antiguas.items():
        esperado = trayectoria(antigua)
        assert trayectoria(nuevas[base]) == esperado
        sufijo = "_sin_revisita" if base.endswith("_sin_revisita") else ""
        nombre = base.removesuffix(sufijo)
        assert trayectoria(nuevas[f"{nombre}_top_n{manifiesto['n_casas']}{sufijo}"]) == esperado
        if tipo != "dqn" and nombre.endswith("_greedy"):
            assert trayectoria(nuevas[f"{nombre}_alfa0{sufijo}"]) == esperado


@pytest.fixture
def script(tmp_path, monkeypatch):
    ruta = Path(__file__).resolve().parents[1] / "scripts" / "evaluar_soporte.py"
    espec = importlib.util.spec_from_file_location("evaluar_soporte", ruta)
    modulo = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(modulo)
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)
    return modulo


def test_script_rechaza_split_test(tmp_path, script, capsys):
    (tmp_path / "config.yaml").write_text("evaluacion: {split: test}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        script.main(["--corrida", str(tmp_path)])
    assert "#62" in capsys.readouterr().err


def test_script_corte_y_grilla_en_los_pueblos_de_la_corrida(tmp_path, escribir_historial, script):
    historial = tmp_path / "historial"
    manifiesto = escribir_historial(historial, entrenamiento=(5, 6, 7, 8))
    corrida = tmp_path / "corrida"
    corrida.mkdir()
    config = {
        "historial": str(historial), "evaluacion": {"split": "validacion"},
        "splits_efectivos": {"validacion": [6, 7, 8], "test": [99]},
    }
    (corrida / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (corrida / "metricas.csv").write_text("politica,semilla_pueblo\nazar,6\nazar,7\n", encoding="utf-8")
    (corrida / "corte_validacion.csv").write_text(
        "politica,paso_elegido\niql_muestreada,1\niql_greedy,1\niql_greedy_sin_revisita,2\niql_argmax_q,1\n"
        "iql_argmax_q_sin_revisita,3\ndqn_greedy,3\n", encoding="utf-8",
    )
    nombres = manifiesto["features"]
    normalizador = _normalizador(nombres)
    for tipo, pasos_corte in (("iql", (2, 3)), ("dqn", (3,))):
        metodo = crear_metodo(tipo, {}, len(nombres))
        rutas = [(f"modelos/{tipo}_s0.pt", 4)] + [(f"checkpoints/{tipo}_s0_p{paso:06d}.pt", paso) for paso in pasos_corte]
        for ruta, pasos in rutas:
            guardar_modelo(
                corrida / ruta, nombre=tipo, tipo=tipo, params={}, metodo=metodo, normalizador=normalizador,
                nombres_features=nombres, semilla=0, pasos=pasos,
            )
    args = ["--corrida", str(corrida), "--top-n", "300", "400", "--umbral", "1e-12", "--alfa", "0.03"]
    script.main(args + ["--corte", "--trabajos", "2", "--copia"])
    metricas = pd.read_csv(corrida / "soporte_metricas.csv")
    assert set(metricas["semilla_pueblo"]) == {6, 7}
    # Cada modo en el corte de su base sin revisita: greedy en 2, argmax_q en 3 (no el de la muestreada).
    modo = metricas["politica"].str.extract(r"^(?:iql|dqn)_(greedy|argmax_q)")[0]
    assert set(zip(metricas["metodo"], modo, metricas["paso"])) == {
        ("iql", "greedy", 2), ("iql", "argmax_q", 3), ("dqn", "greedy", 3),
    }
    assert metricas["checkpoint"].str.contains("/checkpoints/").all()
    resumen = pd.read_csv(corrida / "soporte_resumen.csv")
    assert "iql_greedy_alfa0.03_sin_revisita" in set(resumen["politica"])
    assert "dqn_greedy_umbral1e-12" in set(resumen["politica"])
    assert not resumen["politica"].str.contains("dqn_greedy_alfa").any()
    validacion = pd.read_csv(corrida / "soporte_validacion.csv").set_index("familia")
    assert validacion.loc["iql_greedy_top_n", "parametro"] == 300  # empate: primera de la grilla
    assert validacion.loc["iql_greedy_top_n", "n_valores"] == 2
    assert (tmp_path / "outputs" / "results" / "soporte_corrida.csv").read_bytes() == (
        corrida / "soporte_resumen.csv"
    ).read_bytes()

    script.main(args)
    assert set(pd.read_csv(corrida / "soporte_metricas.csv")["paso"]) == {4}
