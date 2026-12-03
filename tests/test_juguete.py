import numpy as np
import pytest

from robo_energia.juguete import (
    PoliticaComportamientoJuguete,
    PoliticaOptimaObservable,
    PoliticaOraculoJuguete,
    PuebloJuguete,
    generar_historial,
)
from robo_energia.metodos.comun import evaluar


def _azar(rng):
    class Azar:
        def elegir(self, obs):
            return int(rng.choice(np.flatnonzero(obs.disponibles)))

    return Azar()


def test_episodio_dura_30_pasos_con_gamma_por_semana():
    ambiente = PuebloJuguete()
    obs = ambiente.reset(0)
    assert obs.features.shape == (50, 5) and obs.features.dtype == np.float32
    gammas, done, pasos = [], False, 0
    rng = np.random.default_rng(0)
    while not done:
        obs, _, gamma, done, _ = ambiente.step(_azar(rng).elegir(obs))
        gammas.append(gamma)
        pasos += 1
    assert pasos == 30
    assert gammas[:3] == [1.0, 1.0, 0.98]
    assert not obs.disponibles.any() and obs.visitas_restantes == 0
    with pytest.raises(RuntimeError):
        ambiente.step(0)


def test_no_se_repite_casa_en_la_semana_y_la_obs_previa_no_cambia():
    ambiente = PuebloJuguete()
    obs = ambiente.reset(1)
    copia = obs.features.copy()
    siguiente, *_ = ambiente.step(7)
    np.testing.assert_array_equal(obs.features, copia)
    assert not siguiente.disponibles[7] and siguiente.visitas_restantes == 2
    with pytest.raises(ValueError):
        ambiente.step(7)


def test_cantidad_de_ladrones_estable_y_encontrado_no_vuelve_a_robar():
    ambiente = PuebloJuguete()
    obs = ambiente.reset(3)
    oraculo = PoliticaOraculoJuguete(ambiente)
    done = False
    while not done:
        casa = oraculo.elegir(obs)
        obs, r, _, done, info = ambiente.step(casa)
        assert info["verdad"].sum() == 5
        if info["hallazgo"]:
            assert r == 1.0 and not info["verdad"][casa]
            assert obs.features[casa, 3] == 1.0  # ya_encontrada


def test_orden_de_referencias():
    semillas = range(100, 130)
    creadores = {
        "azar": lambda a: _azar(np.random.default_rng(0)),
        "comportamiento": lambda a: PoliticaComportamientoJuguete(0.1, np.random.default_rng(0)),
        "optima": lambda a: PoliticaOptimaObservable(np.random.default_rng(0)),
        "oraculo": PoliticaOraculoJuguete,
    }
    ret = {}
    for nombre, crear in creadores.items():
        ret[nombre] = evaluar(PuebloJuguete, crear, semillas)["aciertos_pct"]
    assert ret["azar"] < ret["comportamiento"] < ret["optima"] < ret["oraculo"] == 100


def test_prob_accion_del_comportamiento():
    politica = PoliticaComportamientoJuguete(0.2, np.random.default_rng(0))
    obs = PuebloJuguete().reset(0)
    probs = set()
    for _ in range(200):
        politica.elegir(obs)
        probs.add(round(politica.ultima_prob, 6))
    assert probs <= {round(0.2 / 50, 6), round(0.8 + 0.2 / 50, 6)}


def test_historial_es_reproducible():
    a, b = generar_historial(3, 0.1, 5), generar_historial(3, 0.1, 5)
    assert len(a) == 90
    acciones_a, acciones_b, terminos = [], [], 0
    for ta, tb in zip(a, b):
        acciones_a.append(ta.accion)
        acciones_b.append(tb.accion)
        terminos += ta.done
    assert acciones_a == acciones_b
    assert terminos == 3


def test_inspeccion_sin_hallazgo_queda_registrada():
    ambiente = PuebloJuguete()
    obs = ambiente.reset(4)
    honesta = int(np.flatnonzero(~ambiente.verdad_oraculo())[0])
    obs, r, *_ = ambiente.step(honesta)
    assert r == -0.1 and obs.features[honesta, 4] == 1.0
