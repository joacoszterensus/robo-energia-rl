import numpy as np
import pytest

from robo_energia.pueblo import NOMBRES_FEATURES, ConfiguracionPueblo, Pueblo


def test_denuncia_perfecta_y_silenciada_sobre_el_mismo_pueblo():
    assert NOMBRES_FEATURES == (
        "consumo_facturado_kwh",
        "consumo_facturado_promedio_transformador_kwh",
        "visitada_esta_semana",
        "denuncia_semana",
        "antecedente_positivo",
        "tasa_hallazgos_zona",
    )
    parametros = dict(n_transformadores=2, casas_por_transformador=4, prevalencia=0.5)
    perfecta = Pueblo(**parametros, prob_denuncia_con_robo=1, prob_denuncia_sin_robo=0)
    silenciada = Pueblo(**parametros, prob_denuncia_con_robo=0, prob_denuncia_sin_robo=0)
    obs_perfecta = perfecta.reset(23)
    obs_silenciada = silenciada.reset(23)
    verdad = perfecta.verdad_oraculo()
    assert obs_perfecta.features.dtype == obs_silenciada.features.dtype == np.float32
    np.testing.assert_array_equal(silenciada.verdad_oraculo(), verdad)

    for casa in range(4):
        np.testing.assert_array_equal(obs_perfecta.features[:, 3], verdad)
        np.testing.assert_array_equal(obs_silenciada.features[:, 3], 0)
        np.testing.assert_array_equal(obs_perfecta.features[:, :3], obs_silenciada.features[:, :3])
        np.testing.assert_array_equal(obs_perfecta.features[:, 4:], obs_silenciada.features[:, 4:])
        obs_perfecta, *_ = perfecta.step(casa)
        obs_silenciada, *_ = silenciada.step(casa)


def test_denuncias_semanales_del_stream_independiente():
    semilla = 13
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=16, prevalencia=0.5,
        visitas_por_semana=2, semanas_por_anio=3,
    )
    obs = pueblo.reset(semilla)
    verdad = pueblo.verdad_oraculo()
    rng = np.random.default_rng(np.random.SeedSequence(semilla).spawn(2)[1])
    probabilidades = np.where(verdad, 0.15, 0.05)
    inicial = obs.features.copy()
    for _ in range(3):
        denuncias_esperadas = rng.random(verdad.size) < probabilidades
        np.testing.assert_array_equal(obs.features[:, 3], denuncias_esperadas)
        np.testing.assert_array_equal(obs.disponibles, True)
        obs, *_ = pueblo.step(0)
        np.testing.assert_array_equal(obs.features[:, 3], denuncias_esperadas)
        assert not obs.disponibles[0]
        assert obs.disponibles[1:].all()
        obs, *_ = pueblo.step(1)

    assert not obs.disponibles.any()
    reinicio = pueblo.reset(semilla)
    np.testing.assert_array_equal(reinicio.features, inicial)
    np.testing.assert_array_equal(reinicio.disponibles, True)


def test_historial_usa_hallazgos_y_visitas_de_semanas_cerradas_por_zona():
    pueblo = Pueblo(
        n_transformadores=3, casas_por_transformador=4, prevalencia=0.5,
        visitas_por_semana=2, semanas_por_anio=3,
        prob_denuncia_con_robo=0, prob_denuncia_sin_robo=0,
    )
    inicial = pueblo.reset(42)
    verdad = pueblo.verdad_oraculo()
    positiva_zona_0 = int(np.flatnonzero(verdad[:4])[0])
    negativa_zona_1 = int(np.flatnonzero(~verdad[4:8])[0] + 4)
    positiva_zona_1 = int(np.flatnonzero(verdad[4:8])[0] + 4)
    np.testing.assert_array_equal(inicial.features[:, 4], 0)
    np.testing.assert_allclose(inicial.features[:, 5], 1 / 20)

    parcial, *_ = pueblo.step(positiva_zona_0)
    np.testing.assert_array_equal(parcial.features[:, 4:], inicial.features[:, 4:])
    segunda_semana, *_ = pueblo.step(negativa_zona_1)
    antecedentes = np.zeros(verdad.size)
    antecedentes[positiva_zona_0] = 1
    np.testing.assert_array_equal(segunda_semana.features[:, 4], antecedentes)
    np.testing.assert_allclose(
        segunda_semana.features[:, 5], np.repeat([2 / 21, 1 / 21, 1 / 20], 4)
    )
    np.testing.assert_array_equal(parcial.features[:, 4:], inicial.features[:, 4:])
    np.testing.assert_array_equal(segunda_semana.disponibles, True)

    parcial, *_ = pueblo.step(positiva_zona_0)
    np.testing.assert_array_equal(parcial.features[:, 4:], segunda_semana.features[:, 4:])
    tercera_semana, *_ = pueblo.step(positiva_zona_1)
    antecedentes[positiva_zona_1] = 1
    np.testing.assert_array_equal(tercera_semana.features[:, 4], antecedentes)
    np.testing.assert_allclose(
        tercera_semana.features[:, 5], np.repeat([3 / 22, 2 / 22, 1 / 20], 4)
    )
    np.testing.assert_array_equal(pueblo.reset(42).features, inicial.features)


@pytest.mark.parametrize("nombre", ["prob_denuncia_con_robo", "prob_denuncia_sin_robo"])
@pytest.mark.parametrize("valor", [-0.1, 1.1, float("nan")])
def test_valida_probabilidades_denuncia(nombre, valor):
    with pytest.raises(ValueError, match=nombre):
        ConfiguracionPueblo(**{nombre: valor})
