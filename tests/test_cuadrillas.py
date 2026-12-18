import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robo_energia.cuadrillas import ConfigJornada, PoliticaJornada, costo_plan
from robo_energia.pueblo import Observacion, Pueblo, no_inspeccionar


class PuntajeDeFoto:
    llamadas = 0

    def puntajes(self, features):
        self.llamadas += 1
        return features[:, 0]


def foto(filas, lugares, disponibles=None):
    features = np.asarray(filas, dtype=np.float32)
    if features.ndim == 1:
        features = features[:, None]
    mascara = np.ones(len(features), dtype=bool) if disponibles is None else np.asarray(disponibles, dtype=bool)
    return Observacion(features, mascara, lugares)


def test_costo_cobra_cada_cambio_de_zona_despues_de_la_primera():
    config = ConfigJornada()
    assert costo_plan([], config) == 0
    assert costo_plan([1, 101, 201], config) == 5
    assert costo_plan([1, 20, 30, 40, 50, 60], config) == 6
    assert costo_plan([1, 101, 2], config) == 5


def test_libre_respeta_el_orden_y_corta_cuando_no_alcanza_para_el_siguiente():
    config = ConfigJornada(casas_por_transformador=2, transformadores_por_zona=1)
    obs = foto([9, 3, 8, 2, 7, 1, 6, 0], config.max_visitas(8))
    politica = PoliticaJornada(PuntajeDeFoto(), (), config, "libre")

    assert politica.elegir(obs) == 0
    assert politica.plan.casas == (0, 2, 4)
    assert costo_plan(politica.plan.casas, config) == 5
    assert config.max_visitas(8) == 4


def test_zona_considera_varias_zonas_y_elige_los_mejores_prefijos():
    config = ConfigJornada(casas_por_transformador=3, transformadores_por_zona=1)
    obs = foto([10, 9, 7, 3, 2, 1, 8, 6, 5], config.max_visitas(9))
    politica = PoliticaJornada(PuntajeDeFoto(), (), config, "zona")

    assert politica.elegir(obs) == 0
    assert politica.plan.casas == (0, 1, 2, 6, 7)
    assert costo_plan(politica.plan.casas, config) == 6


@pytest.mark.parametrize("umbral, disponible, esperado, transformador", [
    (200, 1, (3, 2), 1),
    (300, 1, (5, 0), None),
    (200, 0, (5, 0), None),
])
def test_barrido_usa_balance_disponible_y_exige_superar_el_umbral(umbral, disponible, esperado, transformador):
    config = ConfigJornada(casas_por_transformador=2, transformadores_por_zona=3, presupuesto_jornada=2)
    nombres = ("puntaje", "balance_transformador_kwh", "balance_disponible")
    obs = foto([(9, 150, 1), (3, 150, 1), (2, 300, disponible), (4, 300, disponible), (1, 50, 1), (10, 50, 1)], 2)
    politica = PoliticaJornada(PuntajeDeFoto(), nombres, config, "barrido", umbral_barrido_kwh=umbral)

    assert politica.elegir(obs) == esperado[0]
    assert politica.plan.casas == esperado
    assert politica.plan.transformador_barrido == transformador


def test_sin_revisita_agota_las_habilitadas_antes_de_volver():
    config = ConfigJornada(casas_por_transformador=3, presupuesto_jornada=3)
    obs = foto([(10, 1), (5, 0), (8, 1)], 3)
    politica = PoliticaJornada(PuntajeDeFoto(), (), config, "zona", indice_memoria=1)

    assert politica.elegir(obs) == 1
    assert politica.plan.casas == (1, 0, 2)


def test_emite_el_plan_en_orden_y_no_inspecciona_en_lugares_sobrantes():
    config = ConfigJornada(casas_por_transformador=4, transformadores_por_zona=1, presupuesto_jornada=4)
    puntuador = PuntajeDeFoto()
    politica = PoliticaJornada(puntuador, (), config, "libre")

    primera = foto([10, 2, 8, 3, 9, 1, 0, 0], 3)
    assert politica.elegir(primera) == 0
    assert politica.elegir(foto([0, 0, 99, 0, 0, 0, 0, 0], 2, [0, 1, 1, 1, 1, 1, 1, 1])) == 4
    ultima = foto([0, 0, 99, 0, 0, 0, 0, 0], 1, [0, 1, 1, 1, 0, 1, 1, 1])
    assert politica.elegir(ultima) == no_inspeccionar(ultima)
    assert puntuador.llamadas == 1
    assert politica.elegir(foto([1, 2, 3, 4, 9, 8, 0, 0], 3)) == 4
    assert puntuador.llamadas == 2


def test_metricas_por_jornada_y_pueblo_cuentan_solo_visitas_hechas():
    ruta = Path(__file__).resolve().parents[1] / "scripts/cuadrillas.py"
    spec = importlib.util.spec_from_file_location("evaluar_cuadrillas", ruta)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = ConfigJornada(casas_por_transformador=2, transformadores_por_zona=1, presupuesto_jornada=2)

    def crear():
        return Pueblo(n_transformadores=2, casas_por_transformador=2, visitas_por_semana=2, usar_balance=True)

    class PuntajePorCasa:
        def puntajes(self, features):
            return np.array([3, 0, 2, 1])

    politica = PoliticaJornada(PuntajePorCasa(), (), config, "libre")
    jornadas, pueblo = script.evaluar_pueblo(crear, politica, config, {"semilla_pueblo": 1040, "estrategia": "libre"})

    assert len(jornadas) == pueblo["semanas"] == 52
    assert {fila["visitas"] for fila in jornadas} == {1}
    assert pueblo["visitas"] == 52
    for metrica in ("hallazgos", "cobro_kwh", "saldo_ars"):
        assert pueblo[metrica] == pytest.approx(sum(fila[metrica] for fila in jornadas))
    assert pueblo["infractores_distintos"] <= min(pueblo["hallazgos"], 1)


class PuntajeConContexto:
    """Puntúa cada casa contra el máximo del pueblo entero, también las no disponibles."""

    def __init__(self):
        self.fotos = []

    def puntajes_foto(self, obs):
        self.fotos.append(obs)
        return obs.features[:, 0] - obs.features[:, 0].max() * obs.features[:, 1]

    def puntajes(self, features):
        raise AssertionError("Con puntajes_foto no se puntúan filas sueltas.")


def test_puntuador_de_foto_recibe_el_pueblo_entero_y_ordena_las_disponibles():
    config = ConfigJornada(casas_por_transformador=4, transformadores_por_zona=1, presupuesto_jornada=3)
    puntuador = PuntajeConContexto()
    politica = PoliticaJornada(puntuador, (), config, "libre")
    obs = foto([(1, 0), (2, 0), (50, 1), (3, 0)], 2, [1, 1, 1, 0])

    assert politica.elegir(obs) == 1
    assert politica.plan.casas == (1, 0)
    assert puntuador.fotos == [obs]


def _script_cuadrillas():
    ruta = Path(__file__).resolve().parent.parent / "scripts" / "cuadrillas.py"
    espec = importlib.util.spec_from_file_location("cuadrillas_script", ruta)
    modulo = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(modulo)
    return modulo


class QFija:
    indice_memoria = 1

    def __init__(self, q):
        self.q = np.asarray(q, dtype=float)
        self.cupos = []

    def puntajes_foto(self, obs):
        self.cupos.append(obs.visitas_restantes)
        return self.q


def test_iql_de_un_paso_pasa_q_a_probabilidad_con_el_cupo_del_historial():
    script = _script_cuadrillas()
    modelo = QFija([1.0, -0.1, 0.45, -0.5, 2.0])
    puntuador = script.IQLComoProbabilidad(modelo, 3)

    np.testing.assert_allclose(puntuador.puntajes_foto(foto([0] * 5, 6)), [1.0, 0.0, 0.5, 0.0, 1.0])
    assert modelo.cupos == [3] and puntuador.indice_memoria == 1


@pytest.mark.parametrize(("entrenamiento", "recompensa", "valido"), [
    ({"gamma_entre_semanas": 0.0, "gamma_dentro_semana": 0.0}, "simple", True),
    ({"gamma_entre_semanas": None, "gamma_dentro_semana": None}, "simple", False),
    ({"gamma_entre_semanas": 0.0, "gamma_dentro_semana": None}, "simple", False),
    ({"gamma_entre_semanas": 0.0, "gamma_dentro_semana": 0.0}, "cobro", False),
])
def test_solo_se_acepta_iql_de_un_paso_con_la_recompensa_simple(tmp_path, entrenamiento, recompensa, valido):
    import yaml

    script = _script_cuadrillas()
    (tmp_path / "modelos").mkdir()
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"entrenamiento": entrenamiento, "recompensa": recompensa, "escala_recompensa": 1.0}),
        encoding="utf-8",
    )
    if valido:
        script.revisar_iql_de_un_paso(tmp_path / "modelos")
    else:
        with pytest.raises(ValueError, match="un paso"):
            script.revisar_iql_de_un_paso(tmp_path / "modelos")
