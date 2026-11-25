"""Fixtures compartidas: un historial chico en disco con la misma forma que el real (#15)."""

import pytest

from robo_energia.historial import (
    ConfigCriterio, crear_manifiesto, generar_pueblo, guardar_manifiesto, guardar_pueblo,
)

_DINAMICA = dict(
    usar_balance=True, usar_memoria_inspeccion=True, frenar_hallados=True, efecto_vecinos=True,
    reponer_ladrones=True, cobro_retroactivo=True, factura_mes_cerrado=True,
)
# 5 transformadores × 20 casas, 12 semanas por año, 3 visitas por semana, 2 años ⇒ 72 pasos.
# Con recompensa económica como el pueblo real: así se caza el uso del `r` del step en vez de r_simple.
PARAMETROS_CHICO = dict(
    n_transformadores=5, casas_por_transformador=20, semanas_por_anio=12, visitas_por_semana=3,
    **_DINAMICA, anios=2, recompensa="economica",
)
CRITERIO_CHICO = ConfigCriterio(epsilon=0.1)
SEMILLA_CRITERIO_CHICO = 7


@pytest.fixture
def escribir_historial():
    """Devuelve una función que genera y guarda pueblos en ambos splits y el manifiesto."""

    def _escribir(carpeta, entrenamiento=(5, 6), test=(99,)):
        for split, semillas in (("entrenamiento", entrenamiento), ("test", test)):
            for semilla in semillas:
                arrays = generar_pueblo(PARAMETROS_CHICO, CRITERIO_CHICO, semilla, SEMILLA_CRITERIO_CHICO)
                guardar_pueblo(carpeta / split / f"pueblo_{semilla}.npz", arrays)
        manifiesto = crear_manifiesto(
            PARAMETROS_CHICO, CRITERIO_CHICO, SEMILLA_CRITERIO_CHICO,
            {"entrenamiento": list(entrenamiento), "test": list(test)},
        )
        guardar_manifiesto(carpeta, manifiesto)
        return manifiesto

    return _escribir
