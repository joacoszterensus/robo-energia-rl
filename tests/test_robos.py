from functools import partial

import numpy as np
import pytest

from robo_energia.pueblo import h1, h2, h3, h4, sortear_tramo


@pytest.mark.parametrize("receta", [h1, h2, h3, partial(h4, consumo_tipico=250)])
def test_recetas_reproducibles_y_acotadas_por_el_consumo(receta):
    consumo = np.linspace(0, 500, 24)
    facturado = receta(consumo, rng=np.random.default_rng(4))
    repetido = receta(consumo, rng=np.random.default_rng(4))
    distinto = receta(consumo, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(facturado, repetido)
    assert not np.array_equal(facturado, distinto)
    assert np.all((0 <= facturado) & (facturado <= consumo))
    assert facturado.sum() < consumo.sum()


def test_h1_y_h3_comparten_rango_pero_solo_h1_mantiene_el_factor():
    consumo = np.linspace(150, 350, 24)
    constante = h1(consumo, np.random.default_rng(4)) / consumo
    variable = h3(consumo, np.random.default_rng(4)) / consumo
    np.testing.assert_allclose(constante, constante[0])
    assert np.ptp(variable) > 0.1
    for fracciones in (constante, variable):
        assert np.all((0.1 <= fracciones) & (fracciones <= 0.8))


def test_h2_mezcla_meses_sin_corte_y_cortes_parciales_o_totales():
    consumo = np.full(100, 250.0)
    facturado = h2(consumo, np.random.default_rng(4))
    sin_corte = facturado == consumo
    assert sin_corte.any() and not sin_corte.all()
    assert np.all((0.4 * consumo <= facturado) & (sin_corte | (facturado <= 0.9 * consumo)))
    total = h2(consumo, np.random.default_rng(4), p_corte=1, duracion=(1, 1))
    np.testing.assert_array_equal(total, np.zeros_like(consumo))


def test_h4_usa_el_tipico_y_solo_depende_del_consumo_real_por_el_tope():
    tipico = 250.0
    consumo = np.linspace(0, 400, 24)
    alto = h4(consumo + tipico, tipico, np.random.default_rng(4))
    limitado = h4(consumo, tipico, np.random.default_rng(4))
    assert np.all((0.1 * tipico <= alto) & (alto <= 0.8 * tipico))
    np.testing.assert_array_equal(limitado, np.minimum(consumo, alto))


def test_mezcla_respeta_las_frecuencias_y_la_facturacion_esperada():
    rng = np.random.default_rng(4)
    consumo = np.full(24, 100.0)
    frecuencias = np.zeros(4, dtype=int)
    for _ in range(4000):
        facturado, esperada = sortear_tramo(consumo, 250.0, rng)
        fracciones = facturado / consumo
        if esperada == pytest.approx(0.825):
            frecuencias[1] += 1
        elif np.ptp(fracciones) < 1e-12:
            assert esperada == pytest.approx(fracciones[0])
            frecuencias[0] += 1
        else:
            assert esperada == pytest.approx(0.45)
            # Con un consumo bajo, h4 puede llegar al tope; h3 se queda debajo de 0,8.
            frecuencias[3 if fracciones.max() > 0.8 else 2] += 1
    pesos = np.array([51_083, 22_973, 44_349, 41_460])
    np.testing.assert_allclose(frecuencias / frecuencias.sum(), pesos / pesos.sum(), atol=0.025)
