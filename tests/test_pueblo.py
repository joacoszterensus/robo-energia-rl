import numpy as np
import pytest

from robo_energia.interfaces import Observacion
from robo_energia.pueblo import NOMBRES_FEATURES, PoliticaReglaFija, Pueblo, comparar_politicas


def test_casas_disponibles_y_visitas_restantes():
    pueblo = Pueblo()
    inicial = pueblo.reset(41)

    assert isinstance(inicial, Observacion)
    assert inicial.features.shape == (2_000, len(NOMBRES_FEATURES))
    assert inicial.features.dtype == np.float32
    assert inicial.disponibles.dtype == np.bool_
    assert inicial.disponibles.shape == (2_000,)
    assert inicial.disponibles.all()
    assert inicial.visitas_restantes == 3
    assert not inicial.features[:, 2].any()

    obs, _, gamma, done, _ = pueblo.step(np.int64(0))
    assert obs.visitas_restantes == 2
    assert obs.disponibles.sum() == 1_999
    assert not obs.disponibles[0]
    assert obs.features[0, 2] == 1
    assert gamma == 1.0
    assert not done
    assert inicial.disponibles.all()
    assert inicial.features[0, 2] == 0

    with pytest.raises(ValueError, match="ya fue inspeccionada"):
        pueblo.step(0)
    with pytest.raises(ValueError, match="fuera del pueblo"):
        pueblo.step(-1)
    with pytest.raises(TypeError, match="índice entero"):
        pueblo.step(1.0)

    obs2, _, gamma, _, _ = pueblo.step(1)
    assert obs2.visitas_restantes == 1
    assert obs2.disponibles.sum() == 1_998
    assert gamma == 1.0

    semana_siguiente, _, gamma, done, _ = pueblo.step(2)
    assert semana_siguiente.visitas_restantes == 3
    assert semana_siguiente.disponibles.all()
    assert not semana_siguiente.features[:, 2].any()
    assert gamma == 0.98
    assert not done
    assert obs.features[1, 2] == 0
    assert obs2.features[2, 2] == 0
    pueblo.step(0)


def test_anio_completo_y_facturas_mensuales():
    pueblo = Pueblo()
    primera_obs = pueblo.reset(7)
    verdad = pueblo.verdad_oraculo()
    assert verdad.dtype == np.bool_
    assert verdad.sum() == 100
    assert len(np.unique(primera_obs.features[:, 1])) == 20
    for facturas in primera_obs.features.reshape(20, 100, -1):
        np.testing.assert_allclose(facturas[:, 1], facturas[:, 0].mean())

    casa_con_robo = np.flatnonzero(verdad)[0]
    casas_sin_robo = np.flatnonzero(~verdad)[:2]
    casas = [casa_con_robo, *casas_sin_robo]
    meses = set()
    obs = primera_obs
    for visita in range(156):
        casa = casas[visita % 3]
        assert obs.disponibles[casa]
        anterior = obs
        obs, recompensa, gamma, done, info = pueblo.step(casa)
        hallazgo = bool(verdad[casa])
        assert info["hallazgo"] is hallazgo
        np.testing.assert_array_equal(info["verdad"], verdad)
        assert recompensa == (1.0 if hallazgo else -0.1)
        assert gamma == (0.98 if visita % 3 == 2 else 1.0)
        assert done == (visita == 155)
        assert info["semana"] == visita // 3 + 1
        mes = (visita // 3) * 12 // 52
        assert info["mes"] == mes + 1
        meses.add(info["mes"])
        mes_siguiente = (min(visita + 1, 155) // 3) * 12 // 52
        facturas_iguales = np.array_equal(obs.features[:, 0], anterior.features[:, 0])
        assert facturas_iguales == (mes_siguiente == mes)

    assert meses == set(range(1, 13))
    assert obs.visitas_restantes == 0
    assert not obs.disponibles.any()
    with pytest.raises(RuntimeError, match="reset"):
        pueblo.step(0)


def test_reset_reproducible_y_observaciones_sin_verdad():
    pueblo = Pueblo()
    with pytest.raises(RuntimeError, match="reset"):
        pueblo.verdad_oraculo()
    inicial = pueblo.reset(19)
    verdad = pueblo.verdad_oraculo()
    copia_facturas = inicial.features.copy()

    pueblo.verdad_oraculo().fill(False)
    _, _, _, _, info = pueblo.step(0)
    info["verdad"].fill(False)
    inicial.disponibles.fill(False)
    inicial.features.fill(0)
    np.testing.assert_array_equal(pueblo.verdad_oraculo(), verdad)
    siguiente, _, _, _, _ = pueblo.step(1)
    assert siguiente.disponibles.sum() == 1_998
    np.testing.assert_array_equal(siguiente.features[:, :2], copia_facturas[:, :2])

    repetida = pueblo.reset(19)
    np.testing.assert_array_equal(repetida.features, copia_facturas)
    np.testing.assert_array_equal(pueblo.verdad_oraculo(), verdad)
    assert repetida.disponibles.all()

    otro_pueblo = pueblo.reset(20)
    assert not np.array_equal(otro_pueblo.features, repetida.features)
    assert not np.array_equal(pueblo.verdad_oraculo(), verdad)

    sin_adulterar = Pueblo(fraccion_facturada=1).reset(19)
    np.testing.assert_array_equal(repetida.features[~verdad, 0], sin_adulterar.features[~verdad, 0])
    np.testing.assert_allclose(
        repetida.features[verdad, 0], sin_adulterar.features[verdad, 0] * 0.65, rtol=1e-6
    )


def test_regla_fija_prioriza_puntaje_entre_casas_disponibles():
    features = np.zeros((6, len(NOMBRES_FEATURES)), dtype=np.float32)
    lista_senales = ("denuncia_semana", "antecedente_positivo", "tasa_hallazgos_zona")
    columnas = [NOMBRES_FEATURES.index(senal) for senal in lista_senales]
    features[:, columnas] = [
        (0, 1, 0.75),
        (1, 0, 0),
        (0, 0, 1),
        (1, 0, 0.5),
        (1, 1, 0),
        (1, 1, 0.75),
    ]
    features[2, NOMBRES_FEATURES.index("consumo_facturado_kwh")] = 10_000
    obs = Observacion(features, np.array([True, True, True, True, True, False]), 5)
    politica = PoliticaReglaFija()

    for esperada in (4, 3, 1, 0, 2):
        assert politica.elegir(obs) == esperada
        obs.disponibles[esperada] = False


def test_regla_fija_desempata_con_una_permutacion_fija():
    n_casas = 20
    features = np.zeros((n_casas, len(NOMBRES_FEATURES)), dtype=np.float32)
    obs = Observacion(features, np.ones(n_casas, dtype=bool), n_casas)
    orden = np.random.default_rng(0).permutation(n_casas)
    politica = PoliticaReglaFija()
    otra = PoliticaReglaFija()

    for esperada in orden:
        assert politica.elegir(obs) == otra.elegir(obs) == esperada
        obs.disponibles[esperada] = False

    obs.disponibles.fill(True)
    assert politica.elegir(obs) == orden[0]


def test_comparacion_en_el_mismo_pueblo():
    filas = comparar_politicas(17)
    assert filas == comparar_politicas(17)
    assert [fila["politica"] for fila in filas] == ["azar", "regla_fija", "oraculo"]
    for fila in filas:
        assert fila["semilla"] == 17
        assert fila["visitas"] == 156
        assert 0 <= fila["infractores_distintos"] <= fila["casas_distintas"] <= fila["visitas"]
        assert fila["aciertos_pct"] == pytest.approx(100 * fila["hallazgos"] / fila["visitas"])

    azar, _, oraculo = filas
    assert azar["hallazgos"] == 12
    assert azar["retorno"] == pytest.approx(-2.044913905700955)
    assert oraculo["hallazgos"] == 156
    assert azar["retorno"] < oraculo["retorno"]
    assert oraculo["recompensa_total"] == 156
    assert oraculo["retorno"] == pytest.approx(3 * sum(0.98**semana for semana in range(52)))


def test_oraculo_con_menos_infractores_que_visitas_por_semana():
    with pytest.raises(ValueError, match="entero"):
        Pueblo(visitas_por_semana=1.5)

    _, _, oraculo = comparar_politicas(
        1, n_transformadores=1, casas_por_transformador=4, visitas_por_semana=3,
        semanas_por_anio=2, prevalencia=0.25,
    )
    assert oraculo["visitas"] == 6
    assert oraculo["hallazgos"] == 2
    assert oraculo["casas_distintas"] == 3
    assert oraculo["infractores_distintos"] == 1
    assert oraculo["aciertos_pct"] == pytest.approx(100 / 3)
    assert oraculo["recompensa_total"] == pytest.approx(1.6)
