import numpy as np
import pytest

from robo_energia.ope import LogitCondicional, estimar_decisiones, softmax_disponibles


def test_logit_condicional_recupera_pesos_con_elecciones_sin_reposicion():
    # Odds 1:2:3. Repetimos cada par el número exacto de veces que le toca
    # en 360 semanas: P(a, b) = peso(a)/6 * peso(b)/(6 - peso(a)).
    foto = np.array([[0., 0.], [1., 0.], [0., 1.]])
    pesos = (1, 2, 3)
    acciones = []
    for a in range(3):
        for b in range(3):
            if a != b:
                veces = 360 * pesos[a] * pesos[b] // (6 * (6 - pesos[a]))
                acciones.extend([(a, b)] * veces)
    fotos = np.broadcast_to(foto, (len(acciones), *foto.shape))
    modelo = LogitCondicional.ajustar(fotos, np.array(acciones))
    np.testing.assert_allclose(modelo.coeficientes, np.log([2, 3]), atol=1e-5)
    np.testing.assert_allclose(modelo.probabilidades(foto, np.array([True, False, True])), [0.25, 0, 0.75])


def test_logit_condicional_ajusta_la_fraccion_uniforme():
    # Odds 1:2:4, mezcladas con 1/4 de azar: las probabilidades son 16, 25 y 43 sobre 84.
    fotos = np.broadcast_to(np.arange(3.)[:, None], (84, 3, 1))
    acciones = np.repeat(np.arange(3), [16, 25, 43])[:, None]
    modelo = LogitCondicional.ajustar(fotos, acciones, epsilon=None)
    assert modelo.epsilon == pytest.approx(0.25, abs=1e-4)
    np.testing.assert_allclose(modelo.coeficientes, [np.log(2)], atol=1e-4)


def test_ips_sin_truncar_recupera_el_acierto_en_el_bandido():
    # Se visita tres veces la primera casa (un hallazgo) y una vez la segunda (un hallazgo).
    pi = np.tile([0.25, 0.75], (4, 1))
    mu = np.tile([0.75, 0.25], (4, 1))
    acciones = np.array([0, 0, 0, 1])
    hallazgos = np.array([False, False, True, True])
    q = np.zeros_like(pi)
    ope = estimar_decisiones(pi, mu, acciones, hallazgos, q, umbral=0)
    assert ope.ips.mean() == pytest.approx(0.25 / 3 + 0.75)
    np.testing.assert_allclose(ope.pesos, [1 / 3, 1 / 3, 1 / 3, 3])
    truncado = estimar_decisiones(pi, mu, acciones, hallazgos, q, umbral=0, truncar=1)
    assert truncado.ips.mean() == pytest.approx((1 / 3 + 1) / 4)


def test_dr_con_modelo_perfecto_da_la_verdad_aun_con_pesos_truncados():
    pi = np.tile([0.25, 0.75], (2, 1))
    mu = np.tile([0.80, 0.20], (2, 1))
    q = np.tile([0., 1.], (2, 1))
    ope = estimar_decisiones(pi, mu, np.array([0, 1]), np.array([0, 1]), q, umbral=0, truncar=2)
    np.testing.assert_allclose(ope.dr, [0.75, 0.75])


def test_cobertura_cuenta_solo_masa_por_encima_del_umbral():
    pi = np.array([0.2, 0.3, 0.4, 0.1])
    mu = np.array([0.9, 0.1, 0., 0.])
    ope = estimar_decisiones(pi, mu, np.array(0), np.array(1), np.zeros(4), umbral=0.1)
    assert ope.cobertura == pytest.approx(0.2)


def test_suavizado_respeta_disponibilidad_y_limite_topk():
    puntajes = np.array([100., 2., 2., 0.])
    disponibles = np.array([False, True, True, True])
    np.testing.assert_allclose(softmax_disponibles(puntajes, disponibles, 0), [0, 1, 0, 0])
    np.testing.assert_allclose(
        softmax_disponibles(puntajes, disponibles, 2), np.array([0, 1, 1, np.exp(-1)]) / (2 + np.exp(-1)),
    )
