from dataclasses import asdict

import numpy as np
import pytest

from conftest import CRITERIO_CHICO, PARAMETROS_CHICO
from robo_energia.historial import CriterioActual, cargar_pueblo, guardar_pueblo
from robo_energia.pueblo import Pueblo
from robo_energia.historial import ConfigRegla, ReglaPuntaje, calcular_escala_balance


def test_regla_sin_terminos_nuevos_reproduce_el_criterio():
    pueblo = Pueblo(**PARAMETROS_CHICO)
    obs = pueblo.reset(5)
    nombres = pueblo.nombres_features
    criterio = CriterioActual(nombres, CRITERIO_CHICO, np.random.default_rng(7))
    regla = ReglaPuntaje(nombres, ConfigRegla(**asdict(CRITERIO_CHICO)), np.random.default_rng(7))

    terminado = False
    while not terminado:
        casa = criterio.elegir(obs)
        assert regla.elegir(obs) == casa
        assert regla.ultima_prob == criterio.ultima_prob
        obs, _, _, terminado, _ = pueblo.step(casa)


def test_factura_baja_sube_el_puntaje_y_promedio_cero_no_suma():
    pueblo = Pueblo(**PARAMETROS_CHICO)
    obs = pueblo.reset(5)
    nombres = pueblo.nombres_features
    factura = nombres.index("consumo_facturado_kwh")
    promedio = nombres.index("consumo_facturado_promedio_transformador_kwh")
    features = np.repeat(obs.features[:1].astype(np.float64), 4, axis=0)
    features[:, factura] = [25, 100, 125, 25]
    features[:, promedio] = [100, 100, 100, 0]
    base = ReglaPuntaje(nombres, ConfigRegla(), np.random.default_rng(7))
    regla = ReglaPuntaje(nombres, ConfigRegla(peso_factura=2.0), np.random.default_rng(7))

    np.testing.assert_allclose(regla._puntaje(features) - base._puntaje(features), [1.5, 0, 0, 0])


def test_balance_suma_solo_si_esta_disponible_y_se_recorta():
    pueblo = Pueblo(**PARAMETROS_CHICO)
    obs = pueblo.reset(5)
    nombres = pueblo.nombres_features
    balance = nombres.index("balance_transformador_kwh")
    disponible = nombres.index("balance_disponible")
    features = np.repeat(obs.features[:1].astype(np.float64), 4, axis=0)
    features[:, balance] = [50, 150, -25, 150]
    features[:, disponible] = [1, 1, 1, 0]
    base = ReglaPuntaje(nombres, ConfigRegla(), np.random.default_rng(7))
    config = ConfigRegla(peso_balance=1.0, escala_balance_kwh=100.0)
    regla = ReglaPuntaje(nombres, config, np.random.default_rng(7))

    np.testing.assert_allclose(regla._puntaje(features) - base._puntaje(features), [0.5, 1, 0, 0])


def test_escala_usa_solo_balances_disponibles_de_entrenamiento(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path)
    nombres = manifiesto["features"]
    balance = nombres.index("balance_transformador_kwh")
    disponible = nombres.index("balance_disponible")
    for semilla, valores in ((5, [10, 20]), (6, [30, 40])):
        ruta = tmp_path / "entrenamiento" / f"pueblo_{semilla}.npz"
        arrays = cargar_pueblo(ruta)
        arrays["fotos"][balance] = 1_000_000
        arrays["fotos"][disponible] = 0
        arrays["fotos"][balance, -1, :2] = valores
        arrays["fotos"][disponible, -1, :2] = 1
        guardar_pueblo(ruta, arrays)

    ruta_test = tmp_path / "test" / "pueblo_99.npz"
    arrays_test = cargar_pueblo(ruta_test)
    arrays_test["fotos"][balance] = 1_000_000
    arrays_test["fotos"][disponible] = 1
    guardar_pueblo(ruta_test, arrays_test)

    assert calcular_escala_balance(tmp_path, manifiesto) == pytest.approx(37)
