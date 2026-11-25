import numpy as np
import pytest

from robo_energia.pueblo import Pueblo

_DINAMICA = dict(
    usar_balance=True, usar_memoria_inspeccion=True, frenar_hallados=True, efecto_vecinos=True,
    reponer_ladrones=True, cobro_retroactivo=True, factura_mes_cerrado=True,
)
_CHICO = dict(
    n_transformadores=5, casas_por_transformador=20, semanas_por_anio=12, visitas_por_semana=3,
    **_DINAMICA,
)


def _correr(pueblo, semilla):
    """Recorre el episodio visitando la primera casa disponible; devuelve obs finales e infos."""
    obs = pueblo.reset(semilla)
    observaciones, infos, done = [obs], [], False
    while not done:
        obs, _, _, done, info = pueblo.step(int(np.flatnonzero(obs.disponibles)[0]))
        observaciones.append(obs)
        infos.append(info)
    return observaciones, infos


def test_dos_anios_alargan_el_episodio_y_cierran_24_meses():
    pueblo = Pueblo(**_CHICO, anios=2)
    config = pueblo.configuracion
    assert config.semanas_por_episodio == 24
    assert config.meses_por_episodio == 24
    assert config.visitas_por_episodio == 2 * 3 * 12

    observaciones, infos = _correr(pueblo, 3)
    assert len(infos) == 2 * 3 * 12
    assert infos[-1]["mes"] == 24
    cerrados = {}
    for info in infos:
        cerrados.update(info["balances_cerrados_kwh"])
    assert sorted(cerrados) == list(range(1, 25))
    assert observaciones[-1].features[:, pueblo.nombres_features.index("balance_disponible")].all()
    with pytest.raises(RuntimeError):
        pueblo.step(0)


def test_la_factura_cambia_al_pasar_al_mes_13():
    pueblo = Pueblo(**{**_CHICO, "factura_mes_cerrado": False}, anios=2)
    observaciones, _ = _correr(pueblo, 3)
    # Con 12 semanas por año, cada mes dura una semana: la obs de la semana 12 abre el mes 13.
    antes = observaciones[12 * 3 - 1].features[:, 0]
    despues = observaciones[12 * 3].features[:, 0]
    assert not np.array_equal(antes, despues)


def test_un_anio_es_igual_al_pueblo_sin_el_parametro():
    explicito, implicito = Pueblo(**_CHICO, anios=1), Pueblo(**_CHICO)
    obs_a, infos_a = _correr(explicito, 4)
    obs_b, infos_b = _correr(implicito, 4)
    assert len(obs_a) == len(obs_b)
    for a, b in zip(obs_a, obs_b):
        np.testing.assert_array_equal(a.features, b.features)
        np.testing.assert_array_equal(a.disponibles, b.disponibles)


@pytest.mark.parametrize("anios", [0, -1, 1.5, True])
def test_anios_invalidos(anios):
    with pytest.raises(ValueError):
        Pueblo(**_CHICO, anios=anios)
