import numpy as np
import pytest

from robo_energia.pueblo import NOMBRES_FEATURES, PoliticaOraculo, PoliticaReglaFija, Pueblo

_NOMBRE_MEMORIA = "inspeccion_sin_hallazgo_reciente"
_CHICO = dict(n_transformadores=4, casas_por_transformador=25, visitas_por_semana=3)


def test_memoria_solo_con_flag_y_decae_por_semana():
    sin_flag = Pueblo(**_CHICO)
    assert sin_flag.nombres_features == NOMBRES_FEATURES
    assert sin_flag.reset(1).features.shape[1] == len(NOMBRES_FEATURES)

    pueblo = Pueblo(**_CHICO, usar_memoria_inspeccion=True, usar_balance=True)
    assert pueblo.nombres_features[-1] == _NOMBRE_MEMORIA
    columna = pueblo.nombres_features.index(_NOMBRE_MEMORIA)
    obs = pueblo.reset(1)
    np.testing.assert_array_equal(obs.features[:, columna], 0)

    verdad = pueblo.verdad_oraculo()
    limpia, positiva = np.flatnonzero(~verdad)[0], np.flatnonzero(verdad)[0]
    otra = np.flatnonzero(~verdad)[1]
    for casa in (limpia, positiva, otra):
        obs, *_ = pueblo.step(int(casa))
    assert obs.features[limpia, columna] == pytest.approx(1.0)
    assert obs.features[positiva, columna] == 0
    for semanas in range(1, 5):
        for casa in np.flatnonzero(~verdad)[2:5]:
            obs, *_ = pueblo.step(int(casa))
        assert obs.features[limpia, columna] == pytest.approx(1 - semanas / 26, abs=1e-6)
        assert obs.features[positiva, columna] == 0

    # Una casa con hallazgo después de una negativa vuelve a 0.
    pueblo = Pueblo(**_CHICO, usar_memoria_inspeccion=True, memoria_inspeccion_semanas=2)
    obs = pueblo.reset(1)
    columna = pueblo.nombres_features.index(_NOMBRE_MEMORIA)
    verdad = pueblo.verdad_oraculo()
    limpias = np.flatnonzero(~verdad)
    for casa in limpias[:3]:
        obs, *_ = pueblo.step(int(casa))
    assert obs.features[limpias[0], columna] == 1
    for casa in limpias[3:6]:
        obs, *_ = pueblo.step(int(casa))
    assert obs.features[limpias[0], columna] == pytest.approx(0.5)
    for casa in limpias[6:9]:
        obs, *_ = pueblo.step(int(casa))
    assert obs.features[limpias[0], columna] == 0


def test_regla_con_memoria_no_repite_casas_limpias():
    pueblo = Pueblo(
        **_CHICO, usar_memoria_inspeccion=True, semanas_por_anio=12,
        prob_denuncia_con_robo=0.0, prob_denuncia_sin_robo=0.0,
    )
    politica = PoliticaReglaFija(pueblo.nombres_features)
    obs = pueblo.reset(5)
    limpias_visitadas: set[int] = set()
    done = False
    while not done:
        casa = politica.elegir(obs)
        assert casa not in limpias_visitadas
        obs, _, _, done, info = pueblo.step(casa)
        if not info["hallazgo"]:
            limpias_visitadas.add(info["casa"])


def test_frenado_exacto_de_26_semanas():
    pueblo = Pueblo(
        **_CHICO, semanas_por_anio=60, frenar_hallados=True, prob_retorno_hallado=1.0
    )
    pueblo.reset(2)
    ladron = int(np.flatnonzero(pueblo.verdad_oraculo())[0])
    limpias = np.flatnonzero(~pueblo.verdad_oraculo())
    pueblo.step(ladron)
    pueblo.step(int(limpias[0]))
    pueblo.step(int(limpias[1]))
    estados = []
    for semana in range(1, 28):
        estados.append(bool(pueblo.verdad_oraculo()[ladron]))
        for casa in limpias[2 * semana:2 * semana + 3]:
            pueblo.step(int(casa))
    estados.append(bool(pueblo.verdad_oraculo()[ladron]))
    assert estados[:26] == [False] * 26
    assert estados[26] is True


def test_sin_retorno_el_hallado_no_vuelve():
    pueblo = Pueblo(
        **_CHICO, semanas_por_anio=40, frenar_hallados=True, prob_retorno_hallado=0.0
    )
    pueblo.reset(2)
    ladron = int(np.flatnonzero(pueblo.verdad_oraculo())[0])
    limpias = np.flatnonzero(~pueblo.verdad_oraculo())
    pueblo.step(ladron)
    pueblo.step(int(limpias[0]))
    pueblo.step(int(limpias[1]))
    for semana in range(1, 35):
        for casa in limpias[2 * semana:2 * semana + 3]:
            pueblo.step(int(casa))
        assert not pueblo.verdad_oraculo()[ladron]


def test_fraccion_de_retorno_cerca_de_la_mitad():
    volveran = []
    for semilla in range(3):
        pueblo = Pueblo(
            n_transformadores=20, casas_por_transformador=100, visitas_por_semana=100,
            frenar_hallados=True,
        )
        pueblo.reset(semilla)
        ladrones = np.flatnonzero(pueblo.verdad_oraculo())
        for casa in ladrones:
            pueblo.step(int(casa))
        assert not pueblo.verdad_oraculo()[ladrones].any()
        volveran.extend(pueblo._volvera[ladrones])
    assert len(volveran) >= 200
    assert np.mean(volveran) == pytest.approx(0.5, abs=0.1)


def test_vecinos_frenan_un_ladron_activo_de_la_misma_zona():
    parametros = dict(**_CHICO, prevalencia=0.4, semanas_por_anio=20)
    pueblo = Pueblo(**parametros, efecto_vecinos=True)
    pueblo.reset(3)
    inicial = pueblo.verdad_oraculo()
    por_zona = inicial.reshape(4, 25)
    zona = int(np.flatnonzero(por_zona.sum(axis=1) >= 4)[0])
    ladrones = zona * 25 + np.flatnonzero(por_zona[zona])
    limpias = np.flatnonzero(~inicial)
    for casa in ladrones[:3]:
        pueblo.step(int(casa))

    tras_cierre = pueblo.verdad_oraculo()
    frenados = np.flatnonzero(inicial & ~tras_cierre)
    assert frenados.size == 1
    assert zona * 25 <= frenados[0] < (zona + 1) * 25
    otras = np.arange(100) // 25 != zona
    np.testing.assert_array_equal(tras_cierre[otras], inicial[otras])

    for semana in range(1, 9):
        assert not pueblo.verdad_oraculo()[frenados[0]]
        for casa in limpias[3 * semana:3 * semana + 3]:
            pueblo.step(int(casa))
    np.testing.assert_array_equal(pueblo.verdad_oraculo(), inicial)


def test_sin_efecto_vecinos_inspeccionar_no_cambia_a_las_demas():
    pueblo = Pueblo(**_CHICO, prevalencia=0.4)
    pueblo.reset(3)
    inicial = pueblo.verdad_oraculo()
    for casa in np.flatnonzero(inicial)[:3]:
        pueblo.step(int(casa))
    np.testing.assert_array_equal(pueblo.verdad_oraculo(), inicial)


def test_pueblo_estable_con_reposicion():
    pueblo = Pueblo(
        **_CHICO, prevalencia=0.1, semanas_por_anio=156, frenar_hallados=True,
        efecto_vecinos=True, reponer_ladrones=True,
    )
    obs = pueblo.reset(4)
    oraculo = PoliticaOraculo(pueblo.verdad_oraculo)
    cupos = round(100 * 0.1)
    assert pueblo._cupos == cupos
    done = False
    visitas = 0
    while not done:
        obs, _, _, done, _ = pueblo.step(oraculo.elegir(obs))
        visitas += 1
        if visitas % 3 or done:
            continue
        frenadas = pueblo._frenada_hasta >= 0
        ocupadas = pueblo._robando | (frenadas & (pueblo._frenada_por_vecino | pueblo._volvera))
        assert ocupadas.sum() == cupos
        assert pueblo.verdad_oraculo().sum() <= cupos
