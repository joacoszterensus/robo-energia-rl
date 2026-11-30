from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import yaml

from robo_energia.pueblo import PoliticaOraculo, Pueblo


def _huella(parametros, semilla, *, portable=True):
    pueblo = Pueblo(**parametros)
    obs = pueblo.reset(semilla)
    oraculo = PoliticaOraculo(pueblo.verdad_oraculo)
    huella = sha256(obs.features.astype("<f4").tobytes())
    done = False
    while not done:
        obs, recompensa, _, done, info = pueblo.step(oraculo.elegir(obs))
        huella.update(obs.features.astype("<f4").tobytes())
        valores = [recompensa, info["r_simple"], info.get("cobro_kwh", 0.0)]
        for balance in info.get("balances_cerrados_kwh", {}).values():
            valores.extend(balance)
        valores = np.asarray(valores, dtype="<f8")
        # La huella del CI tolera las diferencias de libm en los últimos bits de float64.
        huella.update((valores.round(6) if portable else valores).tobytes())
    return huella.hexdigest()


def _parametros_dinamica():
    raiz = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((raiz / "configs" / "pueblo_dinamica.yaml").read_text())
    return {**config["pueblo"], "anios": 2}


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_flag_por_defecto_conserva_huella_de_main(semilla):
    # Huellas tomadas de main (52b41aa) visitando con el oráculo.
    v0 = (
        "c22808014704c68964b3189666031ea353fd63df0c4dd71090afd0631701e659",
        "af876ef3ef8ac07f4c3541a2ce79282cac8c168dedec6ecce83e2ccfe77cafdd",
        "7e17111c0b328c5dee1eff8a11f57fa4911440d1bf98eef9d783336f919e4a67",
    )
    dinamica = (
        "e3cf15137f2e4682cea739cea796061edebf2bdab6b4630f329981e885ee4d60",
        "26d4ddc08327d650c23584fe45822a1386b75d327892d21aec887627e1eca210",
        "d1abe70be95f3b26e7155ecd0c9ec8191b9bf13ed594682998488905be6a8e70",
    )
    for parametros, esperada in (({}, v0[semilla]), (_parametros_dinamica(), dinamica[semilla])):
        assert _huella(parametros, semilla) == esperada
        assert _huella({**parametros, "recetas_robo": "fija"}, semilla) == esperada


def test_recetas_no_mueven_los_sorteos_existentes():
    parametros = _parametros_dinamica()
    fijo = Pueblo(**parametros)
    recetas = Pueblo(**parametros, recetas_robo="tdd2022")
    obs_fija, obs_recetas = fijo.reset(0), recetas.reset(0)
    np.testing.assert_array_equal(fijo._meses_previos, recetas._meses_previos)
    np.testing.assert_array_equal(fijo._ruido_estandar, recetas._ruido_estandar)
    np.testing.assert_array_equal(fijo._consumo_base, recetas._consumo_base)
    oraculo = PoliticaOraculo(fijo.verdad_oraculo)
    done = False
    while not done:
        np.testing.assert_array_equal(fijo.verdad_oraculo(), recetas.verdad_oraculo())
        np.testing.assert_array_equal(obs_fija.features[:, 3], obs_recetas.features[:, 3])
        casa = oraculo.elegir(obs_fija)
        obs_fija, _, _, done, _ = fijo.step(casa)
        obs_recetas, *_ = recetas.step(casa)
    np.testing.assert_array_equal(recetas.reset(0).features, Pueblo(
        **parametros, recetas_robo="tdd2022",
    ).reset(0).features)


@pytest.mark.parametrize("fuera_medidor", [0.0, 0.3, 1.0])
def test_receta_alimenta_factura_balance_y_cobro(monkeypatch, fuera_medidor):
    def tramo(consumo, tipico, rng):
        return consumo * np.resize([0.3, 0.6], consumo.shape), 0.45

    monkeypatch.setattr("robo_energia.pueblo.sortear_tramo", tramo)
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=5, visitas_por_semana=1, semanas_por_anio=12,
        prevalencia=0.3, recetas_robo="tdd2022", usar_balance=True, ruido_balance_relativo=0,
        fraccion_robo_sin_medidor=fuera_medidor, cobro_retroactivo=True,
    )
    obs = pueblo.reset(6)
    verdad = pueblo.verdad_oraculo()
    ladron = int(np.flatnonzero(verdad)[0])
    limpia = int(np.flatnonzero(~verdad)[0])
    pueblo._meses_previos[ladron] = 4
    robos = []
    for mes, factor in enumerate((0.3, 0.6)):
        base = pueblo._consumo_base[mes]
        robo = base * (1 - factor) * verdad
        robos.append(robo[ladron])
        np.testing.assert_allclose(pueblo._robo_kwh[mes], robo)
        np.testing.assert_allclose(obs.features[:, 0], base - (1 - fuera_medidor) * robo, rtol=1e-6)
        obs, _, _, _, info = pueblo.step(limpia)
        np.testing.assert_allclose(
            info["balances_cerrados_kwh"][mes + 1], robo.reshape(2, 5).sum(axis=1), atol=1e-10,
        )

    previo = pueblo._consumo_tipico[ladron] * 0.55
    assert pueblo._robo_previo_kwh[ladron] == pytest.approx(previo)
    _, _, _, _, info = pueblo.step(ladron)
    assert info["cobro_kwh"] == pytest.approx(0.5 * (sum(robos) + 4 * previo))
    np.testing.assert_array_equal(pueblo._robo_kwh[:2, ladron], 0)


@pytest.mark.parametrize("vuelve", [False, True])
def test_cada_tramo_nuevo_sortea_receta_sin_reescribir_facturas(monkeypatch, vuelve):
    factores = iter((0.2, 0.7))

    def tramo(consumo, tipico, rng):
        factor = next(factores)
        return factor * consumo, factor

    monkeypatch.setattr("robo_energia.pueblo.sortear_tramo", tramo)
    pueblo = Pueblo(
        n_transformadores=1, casas_por_transformador=10, visitas_por_semana=1, semanas_por_anio=12,
        prevalencia=0.1, recetas_robo="tdd2022", frenar_hallados=True, reponer_ladrones=True,
        semanas_freno_hallado=2, prob_retorno_hallado=float(vuelve),
    )
    original = pueblo.reset(8).features[:, 0].copy()
    ladron = int(np.flatnonzero(pueblo.verdad_oraculo())[0])
    obs, *_ = pueblo.step(ladron)
    mes = 1
    if vuelve:
        assert not pueblo.verdad_oraculo().any()
        for _ in range(2):
            obs, *_ = pueblo.step((ladron + 1) % 10)
        mes = 3
    nuevos = np.flatnonzero(pueblo.verdad_oraculo())
    assert nuevos.size == 1
    casa = nuevos[0]
    assert (casa == ladron) == vuelve
    assert obs.features[casa, 0] == pytest.approx(0.7 * pueblo._consumo_base[mes, casa])
    np.testing.assert_array_equal(pueblo._facturas[0], original)
    assert next(factores, None) is None


def test_cambio_propio_solo_usa_facturas_visibles_ante_una_reposicion():
    pueblo = Pueblo(
        n_transformadores=1, casas_por_transformador=10, visitas_por_semana=1, semanas_por_anio=12,
        prevalencia=0.1, recetas_robo="tdd2022", frenar_hallados=True, reponer_ladrones=True,
        prob_retorno_hallado=0, factura_mes_cerrado=True, usar_cambio_consumo=True,
        usar_memoria_inspeccion=True, prob_denuncia_con_robo=0, prob_denuncia_sin_robo=0,
    )
    assert pueblo.nombres_features[-2:] == ("inspeccion_sin_hallazgo_reciente", "cambio_consumo_propio")
    obs = pueblo.reset(8)
    inicial = pueblo.verdad_oraculo()
    limpia = int(np.flatnonzero(~inicial)[0])
    ladron = int(np.flatnonzero(inicial)[0])
    np.testing.assert_array_equal(obs.features[:, -1], 1)
    visibles = []
    for casa in (limpia, limpia, ladron):
        obs, *_ = pueblo.step(casa)
        visibles.append(obs.features[:, 0])
        anteriores = visibles[:-1]
        esperado = 1 if not anteriores else visibles[-1] / np.mean(anteriores, axis=0, dtype=np.float64)
        np.testing.assert_allclose(obs.features[:, -1], esperado, rtol=1e-6)

    nuevo = np.flatnonzero(pueblo.verdad_oraculo() & ~inicial)
    assert nuevo.size == 1
    # La factura del mes abierto ya existe y daría otro cociente para el repuesto.
    abierta = pueblo._facturas[3, nuevo] / np.mean(visibles, axis=0, dtype=np.float64)[nuevo]
    assert not np.allclose(obs.features[nuevo, -1], abierta)
    obs, *_ = pueblo.step(limpia)
    np.testing.assert_allclose(obs.features[nuevo, -1], abierta)


@pytest.mark.parametrize("fraccion", [0.0, 0.65])
def test_cambio_sin_flag_de_factura_espera_el_cierre_y_admite_ceros(fraccion):
    pueblo = Pueblo(
        n_transformadores=1, casas_por_transformador=4, visitas_por_semana=1, semanas_por_anio=12,
        prevalencia=1, fraccion_facturada=fraccion, usar_cambio_consumo=True,
    )
    inicial = pueblo.reset(3)
    mes_dos, *_ = pueblo.step(0)
    mes_tres, *_ = pueblo.step(0)
    np.testing.assert_array_equal(mes_dos.features[:, -1], 1)
    esperado = mes_dos.features[:, 0] / inicial.features[:, 0] if fraccion else 1
    np.testing.assert_allclose(mes_tres.features[:, -1], esperado)
