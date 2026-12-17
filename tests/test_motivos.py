"""Verifica la comparación semanal, el contrafactual y las plantillas."""

import numpy as np
import pytest

from robo_energia.motivos import GRUPOS, SIN_MOTIVO, explicar_semana


class Lineal:
    def __init__(self, pesos):
        self.pesos = np.asarray(pesos)

    def puntajes(self, features):
        return features @ self.pesos


def test_atribucion_agrupada_y_denuncia_compartida():
    nombres = (*GRUPOS["denuncias"], *GRUPOS["factura"], "cambio_consumo_propio", "visitada_esta_semana")
    features = np.array([
        [1, 2, 3, 70, 100, 0.55, 0],
        [1, 2, 3, 88, 110, 0.98, 0],
        [1, 2, 3, 92, 110, 0.98, 0],
        [0, 0, 0, 10, 150, 0.10, 1],
    ])
    lineal = Lineal([4, 2, 1, -0.02, 0.01, -3, 10])
    visita, = explicar_semana(lineal, features, nombres, np.array([True, True, True, False]), 1)
    assert visita.casa == 0
    assert visita.puntaje == pytest.approx(4 + 4 + 3 - 1.4 + 1 - 1.65)
    assert visita.contribucion == pytest.approx(3 * (0.98 - 0.55))
    assert visita.grupo_principal == "caida_consumo"
    assert visita.motivo == (
        "Su consumo cayó a 0,55 de su promedio (las siguientes: 0,98). "
        "Factura: 0,70 del promedio de su transformador (las siguientes: 0,82 del promedio de su transformador)"
    )
    assert visita.puestos_que_cae == 0
    assert not visita.sale_del_top_k
    # Control: entre los otros grupos que cambian (solo la factura), el que menos aporta. Sin su aporte de 0,3 la casa
    # sigue primera (8,65 contra 7,40).
    assert visita.grupo_control == "factura"
    assert not visita.sale_del_top_k_control


def test_control_de_fidelidad_sin_otros_grupos_y_cuando_tambien_saca_del_top():
    nombres = (*GRUPOS["zona"], "cambio_consumo_propio")
    features = np.array([[3.0, 0.5], [2.0, 0.5], [1.0, 0.5]])
    solo_zona, = explicar_semana(Lineal([1, -1]), features, nombres, np.ones(3, dtype=bool), 1)
    assert solo_zona.grupo_principal == "zona" and solo_zona.grupo_control == ""
    assert not solo_zona.sale_del_top_k_control
    # Puntajes 2,6 / 2,5 / 1,4 / 1,6; referencia = las otras tres (medianas: zona 2,2, cambio 0,6).
    features = np.array([[3.0, 0.4], [2.5, 0.0], [2.0, 0.6], [2.2, 0.6]])
    ajustada, = explicar_semana(Lineal([1, -1]), features, nombres, np.ones(4, dtype=bool), 1, n_referencia=3)
    # Zona aporta 0,8 y la caída 0,2: sin cualquiera de los dos la casa queda debajo de la segunda (2,5).
    assert ajustada.grupo_principal == "zona" and ajustada.grupo_control == "caida_consumo"
    assert ajustada.sale_del_top_k and ajustada.sale_del_top_k_control


def test_fidelidad_con_top_k_empates_y_referencia_configurable():
    features = np.array([[2.0], [5.0], [4.0], [2.0], [1.0], [9.0]])
    disponibles = np.array([True, True, True, True, True, False])
    visitas = explicar_semana(Lineal([1]), features, GRUPOS["zona"], disponibles, 2, n_referencia=2)
    assert [visita.casa for visita in visitas] == [1, 2]
    assert [visita.contribucion for visita in visitas] == [3, 2]
    # La casa 0 tiene el mismo puntaje neutralizado y gana el empate. La 3 queda detrás.
    assert [visita.puestos_que_cae for visita in visitas] == [2, 1]
    assert all(visita.sale_del_top_k for visita in visitas)


def test_mediana_fraccionaria_con_features_enteras():
    features = np.array([[4], [2], [1]])
    visita, = explicar_semana(Lineal([1]), features, GRUPOS["caida_consumo"], np.ones(3, dtype=bool), 1)
    assert visita.contribucion == 2.5


def test_fidelidad_con_no_revisita_fija_y_relleno_de_cupo():
    features = np.array([[2.0], [1.0], [9.0], [8.0]])
    disponibles = np.ones(4, dtype=bool)
    postergadas = np.array([False, False, True, True])
    visitas = explicar_semana(
        Lineal([1]), features, GRUPOS["zona"], disponibles, 3, postergadas=postergadas,
    )
    assert [visita.casa for visita in visitas] == [0, 1, 2]
    assert visitas[2].contribucion == 1
    assert visitas[2].puestos_que_cae == 0


@pytest.mark.parametrize(("grupo", "features", "pesos", "texto"), [
    (
        "denuncias", [[1, 1, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0]], [2, 0, 0],
        "Denuncia esta semana (1 de las 3 siguientes con denuncia)",
    ),
    ("balance", [[210, 1], [35, 1], [35, 1]], [1, 0], "+210 kWh sin explicar (las siguientes: +35 kWh sin explicar)"),
    ("zona", [[0.12], [0.09], [0.05]], [1], "Tasa de hallazgos en su zona: 12,00 % (las siguientes: 7,00 %)"),
    (
        "historia_inspecciones", [[1, 0.5, 2, 0], [0, 1, 1, 0], [0, 1, 0, 0]], [1, -1, 1, 0],
        "Con hallazgo previo (0 de las 2 siguientes con hallazgo previo)",
    ),
])
def test_plantillas(grupo, features, pesos, texto):
    matriz = np.array(features)
    visita, = explicar_semana(Lineal(pesos), matriz, GRUPOS[grupo], np.ones(len(matriz), dtype=bool), 1)
    assert visita.grupo_principal == grupo
    assert texto in visita.motivo


@pytest.mark.parametrize("k", [1, 2])
def test_sin_diferencias_o_sin_referencia(k):
    features = np.array([[1.0], [1.0]])
    visitas = explicar_semana(Lineal([1]), features, GRUPOS["zona"], np.ones(2, dtype=bool), k)
    assert [visita.casa for visita in visitas] == list(range(k))
    assert all(visita.motivo == SIN_MOTIVO for visita in visitas)
    assert all(not visita.sale_del_top_k and visita.puestos_que_cae == 0 for visita in visitas)


def test_denuncia_historica_cuando_todas_tienen_denuncia_actual():
    features = np.array([[1, 1, 3], [1, 1, 1], [1, 1, 1]])
    visita, = explicar_semana(Lineal([10, 1, 1]), features, GRUPOS["denuncias"], np.ones(3, dtype=bool), 1)
    assert visita.motivo == "Denuncias en 12 semanas: 3 (mediana de las siguientes: 1)"
