import csv
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import comparar_politicas
from robo_energia.pueblo import (
    h1, h2, h3, h4, sortear_tramo, ConfiguracionPueblo, NOMBRES_FEATURES, NOMBRES_FEATURES_HISTORIA, Observacion,
    PoliticaAzar, PoliticaOraculo, PoliticaReglaFija, Pueblo, no_inspeccionar,
)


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
    columnas = []
    for senal in lista_senales:
        columnas.append(NOMBRES_FEATURES.index(senal))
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
    politicas = []
    for fila in filas:
        politicas.append(fila["politica"])
    assert politicas == ["azar", "regla_fija", "oraculo"]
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
    suma_descuentos = 0.0
    for semana in range(52):
        suma_descuentos += 0.98**semana
    assert oraculo["retorno"] == pytest.approx(3 * suma_descuentos)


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


# Huellas tomadas de main (52b41aa) visitando con el oráculo.
HUELLAS_V0 = (
    "c22808014704c68964b3189666031ea353fd63df0c4dd71090afd0631701e659",
    "af876ef3ef8ac07f4c3541a2ce79282cac8c168dedec6ecce83e2ccfe77cafdd",
    "7e17111c0b328c5dee1eff8a11f57fa4911440d1bf98eef9d783336f919e4a67",
)
HUELLAS_DINAMICA = (
    "e3cf15137f2e4682cea739cea796061edebf2bdab6b4630f329981e885ee4d60",
    "26d4ddc08327d650c23584fe45822a1386b75d327892d21aec887627e1eca210",
    "d1abe70be95f3b26e7155ecd0c9ec8191b9bf13ed594682998488905be6a8e70",
)


# Pueblo de producción (configs/pueblo_produccion.yaml, 2 años, semilla 0), con el oráculo; cuida el
# pueblo de producción desde acá en adelante. #59 prende `usar_historia_casa`: entran 4 columnas al hash;
# la trayectoria no cambia (ver test_produccion_sin_historia_conserva_la_huella_de_58).
HUELLA_PRODUCCION = "15dcf14b0132beba490cc9d5a9e7f0eb9d16a2b099b3a53a2e6b7e9e8851a5ea"
HUELLA_PRODUCCION_58 = "eba2c6804a62f86bed3e0a7d03f27e2de0fe16253332752a09f11fb694f69bd3"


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
    v0 = HUELLAS_V0
    for parametros, esperada in (({}, v0[semilla]), (_parametros_dinamica(), HUELLAS_DINAMICA[semilla])):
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


def _transiciones(pueblo, semilla):
    obs = pueblo.reset(semilla)
    for visita in range(pueblo.configuracion.visitas_por_episodio):
        casa = visita % pueblo.configuracion.visitas_por_semana
        siguiente, _, _, done, info = pueblo.step(casa)
        yield obs, siguiente, done, info
        obs = siguiente


@pytest.mark.parametrize("semanas", [52, 5, 1])
def test_balance_disponible_desde_el_ultimo_cierre(semanas):
    parametros = dict(
        n_transformadores=3, casas_por_transformador=4, visitas_por_semana=2,
        semanas_por_anio=semanas,
    )
    pueblo = Pueblo(**parametros, usar_balance=True)
    sin_balance = Pueblo(**parametros, usar_balance=False)
    assert pueblo.nombres_features == (
        *NOMBRES_FEATURES, "balance_transformador_kwh", "balance_disponible",
    )
    assert sin_balance.nombres_features == NOMBRES_FEATURES

    ultimo_balance = None
    meses_cerrados = []
    for visita, (con, sin) in enumerate(zip(
        _transiciones(pueblo, 7), _transiciones(sin_balance, 7), strict=True
    ), start=1):
        anterior, obs, done, info = con
        _, obs_sin, _, info_sin = sin
        assert obs.features.shape == (12, 8)
        assert obs.features.dtype == np.float32
        assert obs_sin.features.shape == (12, 6)
        assert "balances_cerrados_kwh" not in info_sin
        if visita == 1:
            np.testing.assert_array_equal(anterior.features[:, -2:], 0)

        cierres = info["balances_cerrados_kwh"]
        esperados = []
        for mes in range(1, 13):
            if visita == 2 * ((mes * semanas + 11) // 12):
                esperados.append(mes)
        assert sorted(cierres) == esperados
        meses_cerrados.extend(sorted(cierres))
        for lectura in cierres.values():
            assert lectura.shape == (3,)
            assert lectura.dtype == np.float64
        if cierres:
            ultimo_balance = cierres[max(cierres)]

        if ultimo_balance is None:
            np.testing.assert_array_equal(obs.features[:, -2:], 0)
        else:
            np.testing.assert_array_equal(obs.features[:, -1], 1)
            np.testing.assert_array_equal(
                obs.features[:, -2], np.repeat(ultimo_balance.astype(np.float32), 4)
            )
        assert done == (visita == 2 * semanas)

    assert meses_cerrados == list(range(1, 13))


@pytest.mark.parametrize("fraccion_sin_medidor", [0.0, 0.3, 1.0])
def test_facturas_y_balance_para_distintas_mezclas_de_robo(fraccion_sin_medidor):
    parametros = dict(
        n_transformadores=3, casas_por_transformador=4, visitas_por_semana=1,
        semanas_por_anio=12, prevalencia=0.25, fraccion_facturada=0.65,
    )
    pueblo = Pueblo(
        **parametros, usar_balance=True, ruido_balance_relativo=0,
        fraccion_robo_sin_medidor=fraccion_sin_medidor,
    )
    control = Pueblo(**(parametros | {"fraccion_facturada": 1}))
    version_anterior = Pueblo(**parametros)
    for mes, (con_robo, sin_adulterar, anterior) in enumerate(zip(
        _transiciones(pueblo, 11), _transiciones(control, 11),
        _transiciones(version_anterior, 11), strict=True,
    ), start=1):
        obs, _, _, info = con_robo
        obs_control, _, _, _ = sin_adulterar
        obs_anterior, _, _, _ = anterior
        facturas = obs.features[:, 0]
        consumo = obs_control.features[:, 0].astype(np.float64)
        verdad = info["verdad"]
        robo = consumo * (1 - parametros["fraccion_facturada"]) * verdad
        robo_por_medidor = (1 - fraccion_sin_medidor) * robo
        np.testing.assert_allclose(facturas, consumo - robo_por_medidor, rtol=1e-6)
        np.testing.assert_allclose(
            obs.features[:, 1], np.repeat(facturas.reshape(3, 4).mean(axis=1), 4), rtol=1e-6
        )
        if fraccion_sin_medidor == 0:
            np.testing.assert_array_equal(facturas, obs_anterior.features[:, 0])
        if fraccion_sin_medidor == 1:
            np.testing.assert_array_equal(facturas, consumo)
        balance = info["balances_cerrados_kwh"][mes]
        robo_por_zona = robo.reshape(3, 4).sum(axis=1)
        np.testing.assert_allclose(balance, robo_por_zona, rtol=1e-6, atol=1e-9)
        assert np.all(balance[robo_por_zona > 0] > 0)


def test_el_ruido_escala_con_la_energia_bruta_y_preserva_las_denuncias():
    parametros = dict(
        n_transformadores=48, casas_por_transformador=4, visitas_por_semana=1,
        semanas_por_anio=12, prevalencia=0.25, fraccion_facturada=0.65,
    )
    semilla = 37
    ruido_relativo = 0.2
    control = Pueblo(**(parametros | {"fraccion_facturada": 1}))
    residuos_por_receta = []
    for fraccion_sin_medidor, perdida_tecnica in ((0, 0.07), (0.3, 0), (0.3, 0.19)):
        pueblo = Pueblo(
            **parametros, usar_balance=True, fraccion_robo_sin_medidor=fraccion_sin_medidor,
            perdida_tecnica=perdida_tecnica, ruido_balance_relativo=ruido_relativo,
        )
        residuos = []
        lecturas = []
        for mes, (con, sin) in enumerate(zip(
            _transiciones(pueblo, semilla), _transiciones(control, semilla), strict=True
        ), start=1):
            obs, _, _, info = con
            obs_control, _, _, _ = sin
            consumo = obs_control.features[:, 0].astype(np.float64)
            np.testing.assert_array_equal(obs.features[:, 3], obs_control.features[:, 3])
            robo = consumo * (1 - parametros["fraccion_facturada"]) * info["verdad"]
            energia = consumo + fraccion_sin_medidor * robo
            energia_bruta = energia.reshape(48, 4).sum(axis=1) / (1 - perdida_tecnica)
            balance_sin_ruido = robo.reshape(48, 4).sum(axis=1)
            lectura = info["balances_cerrados_kwh"][mes]
            residuos.append((lectura - balance_sin_ruido) / (ruido_relativo * energia_bruta))
            lecturas.append(lectura)

        relecturas = []
        for mes, (_, _, _, info) in enumerate(_transiciones(pueblo, semilla), start=1):
            relecturas.append(info["balances_cerrados_kwh"][mes])
        np.testing.assert_array_equal(lecturas, relecturas)
        residuos_por_receta.append(residuos)

    referencia = np.array(residuos_por_receta[0])
    for residuos in residuos_por_receta[1:]:
        np.testing.assert_allclose(residuos, referencia, rtol=1e-6, atol=1e-6)
    assert referencia.mean() == pytest.approx(0, abs=0.15)
    assert referencia.std() == pytest.approx(1, abs=0.15)
    assert np.any(np.abs(referencia) > 2)
    zonas_limpias = ~pueblo.verdad_oraculo().reshape(48, 4).any(axis=1)
    assert np.any(referencia[:, zonas_limpias] > 0)
    assert np.any(referencia[:, zonas_limpias] < 0)


def test_copias_del_balance_y_reinicio():
    pueblo = Pueblo(usar_balance=True, semanas_por_anio=12, visitas_por_semana=2)
    inicial = pueblo.reset(3)
    pueblo.step(0)
    cierre, _, _, _, info = pueblo.step(1)
    balance = cierre.features[:, -2].copy()
    info["balances_cerrados_kwh"][1].fill(np.nan)
    np.testing.assert_array_equal(cierre.features[:, -2], balance)
    cierre.features[:, -2].fill(np.nan)

    obs, _, _, _, info = pueblo.step(0)
    assert info["balances_cerrados_kwh"] == {}
    np.testing.assert_array_equal(obs.features[:, -2], balance)
    np.testing.assert_array_equal(pueblo.reset(3).features, inicial.features)


@pytest.mark.parametrize(("campo", "valor"), [
    ("fraccion_robo_sin_medidor", -0.1),
    ("fraccion_robo_sin_medidor", 1.1),
    ("fraccion_robo_sin_medidor", np.nan),
    ("perdida_tecnica", -0.1),
    ("perdida_tecnica", 1),
    ("perdida_tecnica", np.nan),
    ("ruido_balance_relativo", -0.1),
    ("ruido_balance_relativo", np.inf),
    ("ruido_balance_relativo", np.nan),
])
def test_valida_configuracion_del_balance(campo, valor):
    with pytest.raises(ValueError, match=campo):
        Pueblo(usar_balance=True, **{campo: valor})


@pytest.mark.parametrize("valor", [0, 1, "true"])
def test_la_activacion_del_balance_es_booleana(valor):
    with pytest.raises(ValueError, match="usar_balance"):
        Pueblo(usar_balance=valor)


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
    """Lleva un libro propio de los frenados a partir de lo observable y de los plazos del plan."""
    pueblo = Pueblo(
        **_CHICO, prevalencia=0.1, semanas_por_anio=156, frenar_hallados=True,
        efecto_vecinos=True, reponer_ladrones=True,
    )
    obs = pueblo.reset(4)
    oraculo = PoliticaOraculo(pueblo.verdad_oraculo)
    cupos = 10
    activos_antes = pueblo.verdad_oraculo()
    libro: dict[int, tuple[int, bool]] = {}  # casa -> (semana en que vence, ocupa cupo)
    hallados: set[int] = set()
    done = False
    visitas = 0
    nuevos_repuestos = 0
    while not done:
        obs, _, _, done, info = pueblo.step(oraculo.elegir(obs))
        visitas += 1
        if info["hallazgo"]:
            hallados.add(info["casa"])
        if visitas % 3 or done:
            continue
        semana = visitas // 3 - 1
        activos = pueblo.verdad_oraculo()
        for casa in np.flatnonzero(activos_antes & ~activos):
            if casa in hallados:
                libro[int(casa)] = (semana + 26, bool(pueblo._volvera[casa]))
            else:
                libro[int(casa)] = (semana + 8, True)
        for casa, (vence, vuelve) in list(libro.items()):
            if vence == semana:
                # Quien no vuelve queda libre y la reposición puede elegirla de nuevo.
                assert activos[casa] or not vuelve
                del libro[casa]
        nuevos_repuestos += int((activos & ~activos_antes).sum())
        ocupados = activos.sum()
        for _, ocupa in libro.values():
            ocupados += ocupa
        assert ocupados == cupos
        assert activos.sum() <= cupos
        activos_antes = activos
        hallados.clear()
    assert nuevos_repuestos > 0


def _avanzar_hasta_semana(pueblo, semana, ocupadas):
    """Inspecciona casas limpias hasta quedar al comienzo de `semana` (desde 0)."""
    por_semana = pueblo.configuracion.visitas_por_semana
    limpias = []
    for casa in np.flatnonzero(~pueblo.verdad_oraculo()):
        if casa not in ocupadas:
            limpias.append(casa)
    while pueblo._visitas < semana * por_semana:
        pueblo.step(int(limpias[pueblo._visitas % len(limpias)]))


def test_cobro_retroactivo_con_antiguedad_forzada():
    pueblo = Pueblo(
        **_CHICO, usar_balance=True, cobro_retroactivo=True, fraccion_cobro=0.5,
        prevalencia=0.2,
    )
    pueblo.reset(6)
    ladrones = np.flatnonzero(pueblo.verdad_oraculo())
    ladron = int(ladrones[0])
    pueblo._meses_previos[ladron] = 24
    _avanzar_hasta_semana(pueblo, 13, set(ladrones))  # semana 13 de 52: mes 3 (0-indexado)
    robo_mensual = pueblo._robo_previo_kwh[ladron]
    episodio = pueblo._robo_kwh[:3, ladron].sum()
    assert episodio > 0

    _, _, _, _, info = pueblo.step(ladron)
    assert info["mes"] == 4
    assert info["cobro_kwh"] == pytest.approx(0.5 * (9 * robo_mensual + episodio))
    pueblo.step(int(ladrones[1]))
    pueblo.step(int(ladrones[2]))

    # Un re-hallazgo en el mismo mes no recobra lo ya cobrado.
    _, _, _, _, info = pueblo.step(ladron)
    assert info["cobro_kwh"] == 0.0


def test_rehallazgo_en_mes_posterior_cobra_solo_lo_nuevo():
    pueblo = Pueblo(
        **_CHICO, usar_balance=True, cobro_retroactivo=True, fraccion_cobro=0.5, prevalencia=0.2,
    )
    pueblo.reset(6)
    ladrones = np.flatnonzero(pueblo.verdad_oraculo())
    ladron = int(ladrones[0])
    pueblo._meses_previos[ladron] = 0
    base = pueblo._consumo_base[:, ladron]
    ocupadas = set(ladrones)

    _avanzar_hasta_semana(pueblo, 13, ocupadas)  # mes 3
    _, _, _, _, info = pueblo.step(ladron)
    assert info["cobro_kwh"] == pytest.approx(0.5 * 0.35 * base[:3].sum())
    _avanzar_hasta_semana(pueblo, 26, ocupadas)  # mes 6
    _, _, _, _, info = pueblo.step(ladron)
    assert info["mes"] == 7
    assert info["cobro_kwh"] == pytest.approx(0.5 * 0.35 * base[3:6].sum())


def test_cobro_apagado_vale_cero():
    pueblo = Pueblo(**_CHICO, usar_balance=True, prevalencia=0.2)
    pueblo.reset(6)
    ladron = int(np.flatnonzero(pueblo.verdad_oraculo())[0])
    _, _, _, _, info = pueblo.step(ladron)
    assert info["hallazgo"] is True
    assert info["cobro_kwh"] == 0.0


def test_recompensa_economica_con_numeros_calculados_a_mano():
    """Sin ruido, el balance de un mes es 0,35 por el consumo base de los ladrones de ese mes."""
    pueblo = Pueblo(
        **_CHICO, usar_balance=True, cobro_retroactivo=True, semanas_por_anio=12,
        ruido_balance_relativo=0.0, tarifa_kwh=100.0, costo_visita=500.0, prevalencia=0.1,
        recompensa="economica",
    )
    pueblo.reset(7)
    pueblo._meses_previos[:] = 0
    ladrones = np.flatnonzero(pueblo.verdad_oraculo())
    base = pueblo._consumo_base
    limpias = []
    for casa in range(100):
        if casa not in set(ladrones):
            limpias.append(casa)
    recompensas = []
    # Semanas 0 y 1: seis visitas limpias; cada tercera cierra un mes (un mes por semana).
    for visita in range(6):
        _, r, _, _, info = pueblo.step(int(limpias[visita]))
        recompensas.append(r)
    perdida_0 = 0.35 * base[0, ladrones].sum()
    perdida_1 = 0.35 * base[1, ladrones].sum()
    assert recompensas[:2] == [-500.0, -500.0]
    assert recompensas[2] == pytest.approx(-500.0 - 100.0 * perdida_0)
    assert recompensas[3:5] == [-500.0, -500.0]
    assert recompensas[5] == pytest.approx(-500.0 - 100.0 * perdida_1)
    assert perdida_0 > 0

    # Semana 2: se halla a un ladrón y se cobra la mitad del robo de los meses 0 y 1.
    ladron = int(ladrones[0])
    _, r, _, _, info = pueblo.step(ladron)
    cobro = 0.5 * 0.35 * (base[0, ladron] + base[1, ladron])
    assert info["cobro_kwh"] == pytest.approx(cobro)
    assert r == pytest.approx(100.0 * cobro - 500.0)


def test_recompensa_economica_requiere_balance():
    with pytest.raises(ValueError):
        Pueblo(recompensa="economica")
    with pytest.raises(ValueError):
        Pueblo(recompensa="otra")


def test_regresion_v0_coincide_con_el_csv():
    raiz = Path(__file__).resolve().parents[1]
    parametros = yaml.safe_load((raiz / "configs" / "pueblo_v0.yaml").read_text())["pueblo"]
    with open(raiz / "outputs" / "results" / "pueblo_v0.csv") as archivo:
        esperadas = list(csv.DictReader(archivo))
    obtenidas = []
    for semilla in (0, 1, 2):
        obtenidas.extend(comparar_politicas(semilla, **parametros))
    assert len(obtenidas) == len(esperadas)
    for obtenida, esperada in zip(obtenidas, esperadas, strict=True):
        assert set(obtenida) == set(esperada)
        for clave, valor in esperada.items():
            if clave == "politica":
                assert obtenida[clave] == valor
            else:
                assert obtenida[clave] == pytest.approx(float(valor), abs=1e-6)


def _factura_visible_por_semana(factura_mes_cerrado):
    """Facturas visibles al comenzar cada semana (un mes por semana) con una reposición en la 0."""
    pueblo = Pueblo(
        **_CHICO, prevalencia=0.1, semanas_por_anio=12, frenar_hallados=True,
        prob_retorno_hallado=0.0, reponer_ladrones=True,
        factura_mes_cerrado=factura_mes_cerrado,
    )
    obs = pueblo.reset(8)
    inicial = pueblo.verdad_oraculo()
    visibles = [obs.features[:, 0].copy()]
    ladron = int(np.flatnonzero(inicial)[0])
    limpias = np.flatnonzero(~inicial)
    for semana in range(3):
        casas = [ladron, limpias[0], limpias[1]] if semana == 0 else limpias[3 * semana:3 * semana + 3]
        for casa in casas:
            obs, *_ = pueblo.step(int(casa))
        visibles.append(obs.features[:, 0].copy())
    nuevos = pueblo.verdad_oraculo() & ~inicial
    return visibles, nuevos


def test_factura_mes_cerrado_no_filtra_la_reposicion():
    visibles, nuevos = _factura_visible_por_semana(True)
    assert nuevos.any()
    np.testing.assert_array_equal(visibles[1], visibles[0])
    assert not np.array_equal(visibles[2][nuevos], visibles[0][nuevos])

    sin_flag, _ = _factura_visible_por_semana(False)
    assert not np.array_equal(sin_flag[1][nuevos], sin_flag[0][nuevos])


def test_antiguedad_tiene_su_propio_generador():
    secuencias = []
    for cobro in (False, True):
        pueblo = Pueblo(
            **_CHICO, prevalencia=0.1, semanas_por_anio=52, frenar_hallados=True,
            efecto_vecinos=True, reponer_ladrones=True, cobro_retroactivo=cobro,
        )
        obs = pueblo.reset(9)
        oraculo = PoliticaOraculo(pueblo.verdad_oraculo)
        verdades = [pueblo.verdad_oraculo()]
        done = False
        while not done:
            obs, _, _, done, _ = pueblo.step(oraculo.elegir(obs))
            verdades.append(pueblo.verdad_oraculo())
        secuencias.append(np.array(verdades))
    np.testing.assert_array_equal(secuencias[0], secuencias[1])


def test_vecino_frenado_no_es_una_casa_hallada_esa_semana():
    for semilla in range(200):
        pueblo = Pueblo(**_CHICO, prevalencia=0.16, efecto_vecinos=True, semanas_por_anio=20)
        pueblo.reset(semilla)
        inicial = pueblo.verdad_oraculo()
        por_zona = inicial.reshape(4, 25).sum(axis=1)
        if (por_zona == 4).any():
            break
    else:
        pytest.fail("No hay semilla con un transformador de exactamente 4 ladrones.")
    zona = int(np.flatnonzero(por_zona == 4)[0])
    ladrones = zona * 25 + np.flatnonzero(inicial.reshape(4, 25)[zona])
    for casa in ladrones[:3]:
        pueblo.step(int(casa))
    # Los tres hallados siguen robando y se frena a la cuarta.
    esperado = inicial.copy()
    esperado[ladrones[3]] = False
    np.testing.assert_array_equal(pueblo.verdad_oraculo(), esperado)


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


# Entrada y salida de ladrones (#57)

def test_tasas_de_entrada_y_salida_fuera_de_rango():
    with pytest.raises(ValueError, match="tasa_entrada_ladrones"):
        Pueblo(tasa_entrada_ladrones=1.5)
    with pytest.raises(ValueError, match="tasa_salida_ladrones"):
        Pueblo(tasa_salida_ladrones=-0.1)


def test_reposicion_y_entrada_salida_son_excluyentes():
    with pytest.raises(ValueError, match="excluyentes"):
        Pueblo(reponer_ladrones=True, tasa_entrada_ladrones=0.01)
    with pytest.raises(ValueError, match="excluyentes"):
        Pueblo(reponer_ladrones=True, tasa_salida_ladrones=0.01)
    Pueblo(reponer_ladrones=True)


def test_dinamica_activa_con_solo_entrada_o_salida():
    assert ConfiguracionPueblo(tasa_entrada_ladrones=0.01).dinamica_activa
    assert ConfiguracionPueblo(tasa_salida_ladrones=0.01).dinamica_activa
    assert not ConfiguracionPueblo().dinamica_activa


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_tasas_en_cero_explicitas_conservan_la_huella(semilla):
    # Sin reposición, λ = μ = 0 explícitos no entran a la rama nueva ni consumen sorteos.
    sin_reposicion = {**_parametros_dinamica(), "reponer_ladrones": False}
    con_tasas = {**sin_reposicion, "tasa_entrada_ladrones": 0.0, "tasa_salida_ladrones": 0.0}
    assert _huella(con_tasas, semilla) == _huella(sin_reposicion, semilla)


def test_entrada_salida_no_mueve_los_sorteos_existentes():
    base = {**_parametros_dinamica(), "reponer_ladrones": False}
    sin_tasas = Pueblo(**base)
    con_tasas = Pueblo(**base, tasa_entrada_ladrones=0.01, tasa_salida_ladrones=0.01)
    obs_sin, obs_con = sin_tasas.reset(0), con_tasas.reset(0)
    np.testing.assert_array_equal(sin_tasas._robando, con_tasas._robando)
    np.testing.assert_array_equal(sin_tasas._meses_previos, con_tasas._meses_previos)
    np.testing.assert_array_equal(sin_tasas._ruido_estandar, con_tasas._ruido_estandar)
    np.testing.assert_array_equal(sin_tasas._consumo_base, con_tasas._consumo_base)
    np.testing.assert_array_equal(sin_tasas._denuncias, con_tasas._denuncias)
    np.testing.assert_array_equal(obs_sin.features, obs_con.features)


class PoliticaQueNoEncuentra:
    """Elige la primera casa disponible que no roba."""

    def __init__(self, pueblo):
        self._pueblo = pueblo

    def elegir(self, obs):
        libres = obs.disponibles & ~self._pueblo.verdad_oraculo()
        return int(np.flatnonzero(libres)[0])


def _correr(pueblo, semilla, politica):
    obs = pueblo.reset(semilla)
    done = False
    while not done:
        obs, _, _, done, _ = pueblo.step(politica.elegir(obs))
    return pueblo.resumen_robo()


def test_lambda_y_mu_uno_intercambian_ladrones():
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, prevalencia=0.2,
        tasa_entrada_ladrones=1.0, tasa_salida_ladrones=1.0,
    )
    obs = pueblo.reset(0)
    antes = pueblo.verdad_oraculo()
    for _ in range(3):
        obs, *_ = pueblo.step(int(np.flatnonzero(obs.disponibles)[0]))
    np.testing.assert_array_equal(pueblo.verdad_oraculo(), ~antes)


@pytest.mark.parametrize("hallados", [False, True])
def test_sin_encontrar_la_prevalencia_tiende_a_lambda_sobre_lambda_mas_mu(hallados):
    parametros = dict(
        n_transformadores=20, casas_por_transformador=20, anios=2,
        tasa_entrada_ladrones=0.02, tasa_salida_ladrones=0.08,
        frenar_hallados=hallados, prob_retorno_hallado=0.5,
    )
    finales = []
    for semilla in range(20):
        pueblo = Pueblo(**parametros)
        if hallados:
            politica = PoliticaQueNoEncuentra(pueblo)
        else:
            politica = PoliticaAzar(np.random.default_rng(semilla))
        finales.append(_correr(pueblo, semilla, politica)["prevalencia_final_pct"])
    assert np.mean(finales) == pytest.approx(20, abs=3)


def test_con_el_oraculo_la_prevalencia_baja():
    parametros = dict(
        n_transformadores=20, casas_por_transformador=20, anios=2,
        tasa_entrada_ladrones=0.02, tasa_salida_ladrones=0.08,
        frenar_hallados=True, prob_retorno_hallado=0.5,
    )
    sin_hallar, con_oraculo = [], []
    for semilla in range(20):
        pueblo = Pueblo(**parametros)
        sin_hallar.append(_correr(pueblo, semilla, PoliticaQueNoEncuentra(pueblo)))
        pueblo = Pueblo(**parametros)
        con_oraculo.append(_correr(pueblo, semilla, PoliticaOraculo(pueblo.verdad_oraculo)))
    medias = {}
    for nombre, resumenes in (("sin", sin_hallar), ("oraculo", con_oraculo)):
        for clave in ("prevalencia_final_pct", "prevalencia_media_pct"):
            valores = []
            for resumen in resumenes:
                valores.append(resumen[clave])
            medias[nombre, clave] = np.mean(valores)
    assert medias["oraculo", "prevalencia_final_pct"] < medias["sin", "prevalencia_final_pct"] - 5
    assert medias["oraculo", "prevalencia_media_pct"] < medias["sin", "prevalencia_media_pct"]


def test_el_que_sale_pierde_la_antiguedad():
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, prevalencia=0.5,
        cobro_retroactivo=True, tasa_salida_ladrones=1.0,
    )
    obs = pueblo.reset(0)
    assert pueblo._meses_previos.sum() > 0
    for _ in range(3):
        obs, *_ = pueblo.step(int(np.flatnonzero(obs.disponibles)[0]))
    assert pueblo._robando.sum() == 0
    assert pueblo._meses_previos.sum() == 0


def test_los_que_entran_reciben_receta():
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, prevalencia=0.0, semanas_por_anio=12,
        recetas_robo="tdd2022", tasa_entrada_ladrones=0.3,
    )
    _correr(pueblo, 0, PoliticaAzar(np.random.default_rng(0)))
    assert pueblo._robo_kwh.sum() > 0
    assert (pueblo._robo_kwh < pueblo._consumo_base).all()


def test_resumen_robo_coincide_con_la_verdad_semanal():
    parametros = {
        **_parametros_dinamica(), "n_transformadores": 2, "casas_por_transformador": 16,
        "anios": 2, "reponer_ladrones": False,
        "tasa_entrada_ladrones": 0.05, "tasa_salida_ladrones": 0.05,
    }
    pueblo = Pueblo(**parametros)
    politica = PoliticaAzar(np.random.default_rng(0))
    obs = pueblo.reset(0)
    por_semana = []
    done = False
    paso = 0
    while not done:
        obs, _, _, done, info = pueblo.step(politica.elegir(obs))
        if paso % pueblo.configuracion.visitas_por_semana == 0:
            por_semana.append(info["verdad"].mean())
        paso += 1
    resumen = pueblo.resumen_robo()
    assert len(por_semana) == pueblo.configuracion.semanas_por_episodio
    assert resumen["prevalencia_media_pct"] == pytest.approx(100 * np.mean(por_semana))
    assert resumen["prevalencia_final_pct"] == pytest.approx(100 * por_semana[-1])


def test_robo_total_sin_cobro_es_la_suma_del_robo_mensual():
    sin_cobro = Pueblo(n_transformadores=2, casas_por_transformador=10, cobro_retroactivo=False)
    _correr(sin_cobro, 0, PoliticaAzar(np.random.default_rng(0)))
    assert sin_cobro.resumen_robo()["robo_kwh_total"] == pytest.approx(sin_cobro._robo_kwh.sum())
    con_cobro = Pueblo(n_transformadores=2, casas_por_transformador=10, cobro_retroactivo=True)
    _correr(con_cobro, 0, PoliticaOraculo(con_cobro.verdad_oraculo))
    assert con_cobro.resumen_robo()["robo_kwh_total"] >= con_cobro._robo_kwh.sum()


def test_resumen_robo_antes_de_reset_falla():
    with pytest.raises(RuntimeError):
        Pueblo().resumen_robo()


def test_politicas_distintas_consumen_los_mismos_sorteos_de_entrada_y_salida():
    parametros = dict(
        n_transformadores=2, casas_por_transformador=10, anios=2,
        tasa_entrada_ladrones=0.05, tasa_salida_ladrones=0.05,
    )
    p1, p2 = Pueblo(**parametros), Pueblo(**parametros)
    _correr(p1, 4, PoliticaAzar(np.random.default_rng(0)))
    _correr(p2, 4, PoliticaOraculo(p2.verdad_oraculo))
    assert p1._rng_entrada_salida.bit_generator.state == p2._rng_entrada_salida.bit_generator.state


def _semana(pueblo, obs, politica):
    """Hace las 3 visitas de una semana; devuelve la observación y las casas halladas."""
    halladas = []
    for _ in range(3):
        obs, _, _, _, info = pueblo.step(politica.elegir(obs))
        if info["hallazgo"]:
            halladas.append(info["casa"])
    return obs, halladas


def test_hallados_frenados_no_salen_ni_entran_hasta_que_vence_el_freno():
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, prevalencia=0.3,
        frenar_hallados=True, prob_retorno_hallado=0.0, semanas_freno_hallado=2,
        tasa_entrada_ladrones=1.0, tasa_salida_ladrones=1.0,
    )
    obs = pueblo.reset(0)
    antes = pueblo.verdad_oraculo()
    obs, halladas = _semana(pueblo, obs, PoliticaOraculo(pueblo.verdad_oraculo))
    assert len(halladas) == 3
    resto = np.ones(antes.size, dtype=bool)
    resto[halladas] = False
    sin_hallar = PoliticaQueNoEncuentra(pueblo)
    # Semana 1: las halladas dejan de robar y el resto se invierte.
    despues = pueblo.verdad_oraculo()
    assert not despues[halladas].any()
    np.testing.assert_array_equal(despues[resto], ~antes[resto])
    # Semana 2: siguen frenadas (ni entran ni salen) y el resto vuelve a ser como al principio.
    obs, _ = _semana(pueblo, obs, sin_hallar)
    despues = pueblo.verdad_oraculo()
    assert not despues[halladas].any()
    np.testing.assert_array_equal(despues[resto], antes[resto])
    # Semana 3: vence el freno sin retorno y las halladas entran por λ.
    obs, _ = _semana(pueblo, obs, sin_hallar)
    despues = pueblo.verdad_oraculo()
    assert despues[halladas].all()
    np.testing.assert_array_equal(despues[resto], ~antes[resto])


# Robo distinto por casa y denuncias según el tipo (#58)

_ROBO_CHICO = dict(
    n_transformadores=3, casas_por_transformador=4, visitas_por_semana=1, semanas_por_anio=12,
    prevalencia=0.5, usar_balance=True, ruido_balance_relativo=0, robo_por_casa=True,
    fraccion_conexion_directa=0.5,
)


def _pueblo_con_los_dos_tipos(**extra):
    """Pueblo chico con al menos un ladrón de cada tipo (busca la semilla)."""
    for semilla in range(50):
        pueblo = Pueblo(**_ROBO_CHICO, **extra)
        pueblo.reset(semilla)
        verdad = pueblo.verdad_oraculo()
        if (verdad & pueblo._conexion_directa).any() and (verdad & ~pueblo._conexion_directa).any():
            return pueblo, semilla
    pytest.fail("Ninguna semilla da ladrones de los dos tipos.")


def test_robo_por_casa_cierra_factura_balance_y_robo_por_tipo():
    # Con entrada y salida de ladrones: cada mes se compara con la foto de quién roba al abrirlo.
    dinamica = dict(tasa_entrada_ladrones=0.1, tasa_salida_ladrones=0.1)
    pueblo, semilla = _pueblo_con_los_dos_tipos(**dinamica)
    obs = pueblo.reset(semilla)
    q = pueblo._intensidad
    directa = pueblo._conexion_directa
    for mes in range(6):
        verdad = pueblo.verdad_oraculo()
        activo = verdad.astype(float)
        base = pueblo._consumo_base[mes]
        factura = obs.features[:, 0]
        esperada = base * (1 - q * activo * ~directa)
        np.testing.assert_allclose(factura, esperada, rtol=1e-6)
        np.testing.assert_allclose(factura[directa], base[directa], rtol=1e-6)
        np.testing.assert_allclose(factura[~verdad], base[~verdad], rtol=1e-6)
        robo = base * q * activo
        np.testing.assert_allclose(pueblo._robo_kwh[mes], robo)
        obs, _, _, _, info = pueblo.step(0)
        np.testing.assert_allclose(
            info["balances_cerrados_kwh"][mes + 1], robo.reshape(3, 4).sum(axis=1), atol=1e-9,
        )


def test_cobro_por_casa_usa_la_intensidad_de_la_casa():
    pueblo, semilla = _pueblo_con_los_dos_tipos(cobro_retroactivo=True)
    pueblo.reset(semilla)
    verdad = pueblo.verdad_oraculo()
    limpia = int(np.flatnonzero(~verdad)[0])
    for directa in (True, False):
        pueblo.reset(semilla)
        candidatos = np.flatnonzero(verdad & (pueblo._conexion_directa == directa))
        ladron = int(candidatos[0])
        pueblo._meses_previos[ladron] = 4
        robos = 0.0
        for mes in range(2):
            robos += pueblo._robo_kwh[mes, ladron]
            pueblo.step(limpia)
        previo = 4 * pueblo._consumo_tipico[ladron] * pueblo._intensidad[ladron]
        _, _, _, _, info = pueblo.step(ladron)
        assert info["cobro_kwh"] == pytest.approx(0.5 * (robos + previo))


def test_tipo_e_intensidad_siguen_la_config_y_no_cambian_en_el_episodio():
    grande = Pueblo(n_transformadores=100, casas_por_transformador=100, robo_por_casa=True)
    grande.reset(3)
    q = grande._intensidad
    media = 0.35
    kappa = 10
    assert q.mean() == pytest.approx(media, abs=0.01)
    assert q.var() == pytest.approx(media * (1 - media) / (kappa + 1), rel=0.1)
    assert 0 < q.min() and q.max() < 1
    assert grande._conexion_directa.mean() == pytest.approx(0.30, abs=0.02)
    otro = Pueblo(n_transformadores=100, casas_por_transformador=100, robo_por_casa=True)
    otro.reset(3)
    np.testing.assert_array_equal(otro._intensidad, q)
    np.testing.assert_array_equal(otro._conexion_directa, grande._conexion_directa)
    otro.reset(4)
    assert not np.array_equal(otro._intensidad, q)

    chico = Pueblo(
        n_transformadores=3, casas_por_transformador=10, prevalencia=0.3, robo_por_casa=True,
        frenar_hallados=True, efecto_vecinos=True, hallazgos_por_vecino_frenado=1,
        tasa_entrada_ladrones=0.05, tasa_salida_ladrones=0.05, anios=2,
    )
    chico.reset(1)
    q0 = chico._intensidad.copy()
    d0 = chico._conexion_directa.copy()
    oraculo = PoliticaOraculo(chico.verdad_oraculo)
    obs = chico._observacion(0)
    done = False
    while not done:
        obs, _, _, done, _ = chico.step(oraculo.elegir(obs))
        np.testing.assert_array_equal(chico._intensidad, q0)
        np.testing.assert_array_equal(chico._conexion_directa, d0)


def test_robo_por_casa_no_mueve_los_sorteos_existentes():
    base = {**_parametros_dinamica(), "reponer_ladrones": False, "usar_balance": True}
    base = {**base, "tasa_entrada_ladrones": 0.001, "tasa_salida_ladrones": 0.01}
    sin = Pueblo(**base)
    con = Pueblo(**base, robo_por_casa=True)
    obs_sin, obs_con = sin.reset(0), con.reset(0)
    indice = sin.nombres_features.index("denuncia_semana")
    oraculo = PoliticaOraculo(sin.verdad_oraculo)
    done = False
    while not done:
        np.testing.assert_array_equal(sin.verdad_oraculo(), con.verdad_oraculo())
        np.testing.assert_array_equal(obs_sin.features[:, indice], obs_con.features[:, indice])
        np.testing.assert_array_equal(sin._consumo_base, con._consumo_base)
        np.testing.assert_array_equal(sin._ruido_estandar, con._ruido_estandar)
        np.testing.assert_array_equal(sin._meses_previos, con._meses_previos)
        casa = oraculo.elegir(obs_sin)
        obs_sin, _, _, done, _ = sin.step(casa)
        obs_con, _, _, _, _ = con.step(casa)


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_robo_por_casa_apagado_explicito_conserva_la_huella(semilla):
    apagado = dict(robo_por_casa=False, fraccion_conexion_directa=0.3, concentracion_intensidad=10.0)
    assert _huella(apagado, semilla) == HUELLAS_V0[semilla]
    assert _huella({**_parametros_dinamica(), **apagado}, semilla) == HUELLAS_DINAMICA[semilla]


@pytest.mark.parametrize("directa", [True, False])
def test_denuncias_segun_el_tipo(directa):
    pueblo = Pueblo(
        n_transformadores=3, casas_por_transformador=10, prevalencia=0.3, robo_por_casa=True,
        prob_denuncia_conexion_directa=float(directa), prob_denuncia_medidor=float(not directa),
        prob_denuncia_sin_robo=0.0, tasa_entrada_ladrones=0.05, tasa_salida_ladrones=0.05, anios=2,
    )
    obs = pueblo.reset(2)
    indice = pueblo.nombres_features.index("denuncia_semana")
    oraculo = PoliticaOraculo(pueblo.verdad_oraculo)
    esperado_tipo = pueblo._conexion_directa
    if not directa:
        esperado_tipo = ~pueblo._conexion_directa
    done = False
    while not done:
        denunciadas = obs.features[:, indice] > 0
        np.testing.assert_array_equal(denunciadas, pueblo.verdad_oraculo() & esperado_tipo)
        obs, _, _, done, _ = pueblo.step(oraculo.elegir(obs))


@pytest.mark.parametrize(
    "parametros",
    [
        dict(robo_por_casa=True, recetas_robo="tdd2022"),
        dict(prob_denuncia_medidor=0.1),
        dict(robo_por_casa=True, fraccion_conexion_directa=1.5),
        dict(robo_por_casa=True, concentracion_intensidad=0),
        dict(robo_por_casa=True, concentracion_intensidad=-1),
        dict(robo_por_casa=True, concentracion_intensidad=float("inf")),
        dict(robo_por_casa=True, prob_denuncia_conexion_directa=1.2),
        dict(robo_por_casa=True, fraccion_facturada=1.0),
    ],
)
def test_valida_robo_por_casa(parametros):
    with pytest.raises(ValueError):
        ConfiguracionPueblo(**parametros)


def test_info_informa_el_tipo_de_la_casa_visitada():
    pueblo = Pueblo(n_transformadores=2, casas_por_transformador=5, robo_por_casa=True)
    pueblo.reset(0)
    _, _, _, _, info = pueblo.step(3)
    assert info["conexion_directa"] == bool(pueblo._conexion_directa[3])
    sin = Pueblo(n_transformadores=2, casas_por_transformador=5)
    sin.reset(0)
    _, _, _, _, info = sin.step(3)
    assert "conexion_directa" not in info


def test_huella_del_pueblo_de_produccion():
    raiz = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((raiz / "configs" / "pueblo_produccion.yaml").read_text(encoding="utf-8"))
    assert _huella({**config["pueblo"], "anios": 2}, 0) == HUELLA_PRODUCCION


# --- #59: historia de la casa en la observación ---

_CHICO_HISTORIA = dict(
    n_transformadores=1, casas_por_transformador=10, visitas_por_semana=2, semanas_por_anio=10, anios=2,
    prevalencia=0.1, usar_historia_casa=True,
)


def _columna(pueblo, obs, nombre):
    return obs.features[:, pueblo.nombres_features.index(nombre)]


def _jugar_semana(pueblo, obs, casas):
    """Visita las casas dadas (una semana entera) y devuelve la observación de la semana siguiente."""
    for casa in casas:
        obs, *_ = pueblo.step(casa)
    return obs


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_historia_casa_apagada_conserva_nombres_y_huellas(semilla):
    assert Pueblo(usar_historia_casa=False).nombres_features == Pueblo().nombres_features
    assert _huella({"usar_historia_casa": False}, semilla) == HUELLAS_V0[semilla]
    parametros = {**_parametros_dinamica(), "usar_historia_casa": False}
    assert _huella(parametros, semilla) == HUELLAS_DINAMICA[semilla]


def test_historia_casa_no_consume_numeros_aleatorios():
    base = dict(
        n_transformadores=2, casas_por_transformador=10, visitas_por_semana=2, semanas_por_anio=20,
        anios=2, prevalencia=0.3, frenar_hallados=True, efecto_vecinos=True, tasa_entrada_ladrones=0.05,
        tasa_salida_ladrones=0.02,
    )
    sin = Pueblo(**base)
    con = Pueblo(**base, usar_historia_casa=True)
    viejo = len(sin.nombres_features)
    obs_sin, obs_con = sin.reset(3), con.reset(3)
    azar = PoliticaAzar(np.random.default_rng(3))
    done = False
    while not done:
        np.testing.assert_array_equal(obs_con.features[:, :viejo], obs_sin.features)
        casa = azar.elegir(obs_sin)
        obs_sin, _, _, done, info_sin = sin.step(casa)
        obs_con, _, _, _, info_con = con.step(casa)
        assert info_con["hallazgo"] == info_sin["hallazgo"]
    for nombre in ("_rng_denuncias", "_rng_dinamica", "_rng_entrada_salida"):
        assert getattr(con, nombre).bit_generator.state == getattr(sin, nombre).bit_generator.state


def test_denuncias_en_ventanas_cuentan_la_semana_actual():
    base = dict(
        n_transformadores=1, casas_por_transformador=10, visitas_por_semana=1, semanas_por_anio=20,
        usar_historia_casa=True,
    )
    for probabilidad in (1.0, 0.0):
        pueblo = Pueblo(**base, prob_denuncia_con_robo=probabilidad, prob_denuncia_sin_robo=probabilidad)
        obs = pueblo.reset(0)
        for semana in range(20):
            esperado_4 = min(semana + 1, 4) * probabilidad
            esperado_12 = min(semana + 1, 12) * probabilidad
            assert (_columna(pueblo, obs, "denuncias_4_semanas") == esperado_4).all()
            assert (_columna(pueblo, obs, "denuncias_12_semanas") == esperado_12).all()
            obs, *_ = pueblo.step(semana % 10)


def test_anios_desde_hallazgo_a_mano():
    pueblo = Pueblo(**_CHICO_HISTORIA)
    obs = pueblo.reset(0)
    ladron = int(np.flatnonzero(pueblo.verdad_oraculo())[0])
    limpias = []
    for casa in range(10):
        if casa != ladron:
            limpias.append(casa)
    limpia = limpias[0]

    obs, *_ = pueblo.step(ladron)
    assert _columna(pueblo, obs, "anios_desde_hallazgo")[ladron] == 1
    obs, *_ = pueblo.step(limpia)
    for semana in range(1, 12):
        anios = _columna(pueblo, obs, "anios_desde_hallazgo")
        assert anios[ladron] == pytest.approx(min(semana / 10, 1))
        assert anios[limpia] == 1
        obs = _jugar_semana(pueblo, obs, limpias[1:3])
    # Semana 12: lo vuelve a hallar y en la 13 vale 1/10 otra vez.
    obs = _jugar_semana(pueblo, obs, [ladron, limpia])
    assert _columna(pueblo, obs, "anios_desde_hallazgo")[ladron] == pytest.approx(0.1)


def test_inspecciones_previas_a_mano():
    pueblo = Pueblo(**_CHICO_HISTORIA)
    obs = pueblo.reset(0)
    obs, *_ = pueblo.step(3)
    assert _columna(pueblo, obs, "inspecciones_previas")[3] == 0
    obs, *_ = pueblo.step(4)
    for semana, casas, esperado in ((1, (5, 6), 1), (2, (3, 7), 1), (3, (8, 9), 2)):
        inspecciones = _columna(pueblo, obs, "inspecciones_previas")
        assert inspecciones[3] == esperado
        assert inspecciones[4] == 1
        assert inspecciones[0] == 0
        obs, *_ = pueblo.step(casas[0])
        assert _columna(pueblo, obs, "inspecciones_previas")[3] == esperado
        obs, *_ = pueblo.step(casas[1])
    inspecciones = _columna(pueblo, obs, "inspecciones_previas")
    assert inspecciones[3] == 2
    assert inspecciones[[0, 1, 2]].sum() == 0


def test_inspecciones_previas_tienen_tope():
    pueblo = Pueblo(**_CHICO_HISTORIA)
    obs = pueblo.reset(0)
    for semana in range(12):
        inspecciones = _columna(pueblo, obs, "inspecciones_previas")
        assert inspecciones[3] == min(semana, 8)
        obs = _jugar_semana(pueblo, obs, (3, 4 + semana % 6))
    assert _columna(pueblo, obs, "inspecciones_previas")[3] == 8


def _historia_desde_el_registro(denuncias, visitas, semana, semanas_por_anio):
    """Recalcula las 4 columnas con lo anotado hasta el comienzo de `semana`.

    `denuncias[w]` es la columna denuncia_semana de la semana w y `visitas` la lista (semana, casa, hallazgo).
    """
    n_casas = denuncias[0].size
    d4 = np.zeros(n_casas)
    d12 = np.zeros(n_casas)
    for w in range(semana + 1):
        if w >= semana - 3:
            d4 += denuncias[w]
        if w >= semana - 11:
            d12 += denuncias[w]
    ultimo = np.full(n_casas, -1)
    inspecciones = np.zeros(n_casas)
    for w, casa, hallazgo in visitas:
        if w < semana:
            inspecciones[casa] = min(inspecciones[casa] + 1, 8)
            if hallazgo:
                ultimo[casa] = w
    anios = np.ones(n_casas)
    for casa in range(n_casas):
        if ultimo[casa] >= 0:
            anios[casa] = min(semana - ultimo[casa], semanas_por_anio) / semanas_por_anio
    return d4, d12, anios, inspecciones


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_historia_casa_se_reconstruye_con_el_registro_de_la_cooperativa(semilla):
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, visitas_por_semana=2, semanas_por_anio=52, anios=2,
        prevalencia=0.3, prob_denuncia_con_robo=0.5, prob_denuncia_sin_robo=0.2, frenar_hallados=True,
        semanas_freno_hallado=5, prob_retorno_hallado=1.0, efecto_vecinos=True, usar_memoria_inspeccion=True,
        tasa_entrada_ladrones=0.05, tasa_salida_ladrones=0.02, usar_historia_casa=True,
    )
    nombres = pueblo.nombres_features
    obs = pueblo.reset(semilla)
    azar = PoliticaAzar(np.random.default_rng(semilla))
    denuncias = []
    visitas = []
    paso = 0
    done = False
    while not done:
        semana = paso // 2
        if paso % 2 == 0:
            denuncias.append(_columna(pueblo, obs, "denuncia_semana").copy())
        esperado = _historia_desde_el_registro(denuncias, visitas, semana, 52)
        for nombre, columna in zip(NOMBRES_FEATURES_HISTORIA, esperado):
            np.testing.assert_allclose(_columna(pueblo, obs, nombre), columna, rtol=0, atol=1e-7)
        casa = azar.elegir(obs)
        obs, _, _, done, info = pueblo.step(casa)
        visitas.append((semana, casa, info["hallazgo"]))
        paso += 1
    assert nombres[-4:] == NOMBRES_FEATURES_HISTORIA
    esperado = _historia_desde_el_registro(denuncias, visitas, semana, 52)
    for nombre, columna in zip(NOMBRES_FEATURES_HISTORIA, esperado):
        np.testing.assert_allclose(_columna(pueblo, obs, nombre), columna, rtol=0, atol=1e-7)


@pytest.mark.parametrize("valor", [0, 1, "true"])
def test_la_historia_de_la_casa_es_booleana(valor):
    with pytest.raises(ValueError, match="usar_historia_casa"):
        Pueblo(usar_historia_casa=valor)


def test_produccion_sin_historia_conserva_la_huella_de_58():
    raiz = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((raiz / "configs" / "pueblo_produccion.yaml").read_text(encoding="utf-8"))
    parametros = {**config["pueblo"], "anios": 2, "usar_historia_casa": False}
    assert _huella(parametros, 0) == HUELLA_PRODUCCION_58


def test_info_salieron_son_ladrones_que_dejan_solos():
    pueblo = Pueblo(**_CHICO, tasa_salida_ladrones=0.2, tasa_entrada_ladrones=0.0, frenar_hallados=True)
    azar = np.random.default_rng(0)
    pueblo.reset(3)
    verdad_anterior, salieron_anterior, done, hubo = None, None, False, 0
    while not done:
        disponibles = np.flatnonzero(~pueblo._visitadas)
        _, _, _, done, info = pueblo.step(int(azar.choice(disponibles)))
        if verdad_anterior is not None and salieron_anterior is not None:
            for casa in salieron_anterior:
                assert verdad_anterior[casa] and not info["verdad"][casa]
            salieron_anterior = None
        if "salieron" in info:
            hubo += len(info["salieron"])
            for casa in info["salieron"]:
                assert info["verdad"][casa]
            salieron_anterior = info["salieron"]
        verdad_anterior = info["verdad"]
    assert hubo > 0

    sin_tasas = Pueblo(**_CHICO)
    sin_tasas.reset(3)
    done = False
    while not done:
        disponibles = np.flatnonzero(~sin_tasas._visitadas)
        _, _, _, done, info = sin_tasas.step(int(disponibles[0]))
        assert "salieron" not in info


# --- #60: la acción n_casas es "no inspeccionar" ---

def _pueblo_produccion(anios=1):
    raiz = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((raiz / "configs" / "pueblo_produccion.yaml").read_text(encoding="utf-8"))
    return Pueblo(**{**config["pueblo"], "anios": anios})


def test_no_inspeccionar_consume_el_lugar_sin_tocar_el_pueblo():
    pueblo = Pueblo(**_CHICO)
    obs = pueblo.reset(3)
    obs, _, _, _, _ = pueblo.step(0)
    antes = obs
    sigue, r, gamma, done, info = pueblo.step(no_inspeccionar(obs))
    assert r == 0.0
    assert info["r_simple"] == 0.0
    assert info["hallazgo"] is False
    assert info["inspeccion"] is False
    assert info["casa"] == 100
    assert sigue.visitas_restantes == antes.visitas_restantes - 1
    assert gamma == 1.0
    assert not done
    np.testing.assert_array_equal(sigue.disponibles, antes.disponibles)
    np.testing.assert_array_equal(sigue.features, antes.features)
    _, _, _, _, visita = pueblo.step(1)
    assert visita["inspeccion"] is True


def test_no_inspeccionar_no_paga_la_visita_pero_carga_la_perdida():
    pueblo = Pueblo(
        **_CHICO, usar_balance=True, semanas_por_anio=12, ruido_balance_relativo=0.0, tarifa_kwh=100.0,
        costo_visita=500.0, prevalencia=0.1, recompensa="economica",
    )
    obs = pueblo.reset(7)
    recompensas = []
    infos = []
    for _ in range(3):
        obs, r, _, _, info = pueblo.step(no_inspeccionar(obs))
        recompensas.append(r)
        infos.append(info)
    assert recompensas[:2] == [0.0, 0.0]
    perdida = 0.0
    for balance in infos[2]["balances_cerrados_kwh"].values():
        perdida += float(balance.sum())
    assert perdida > 0
    assert recompensas[2] == -100.0 * perdida
    assert infos[2]["r_economica"] == recompensas[2]
    assert infos[2]["cobro_kwh"] == 0.0


def test_no_inspeccionar_no_sortea_nada():
    """Dos episodios sin hallazgos, uno que inspecciona casas limpias y otro que saltea 1, 2, 3 y 0 lugares por semana."""
    saltos_por_semana = (1, 2, 3, 0)
    columnas = ("denuncia_semana", "denuncias_4_semanas", "balance_transformador_kwh")
    corridas = []
    for saltea in (False, True):
        pueblo = _pueblo_produccion()
        obs = pueblo.reset(0)
        indices = []
        for nombre in columnas:
            indices.append(pueblo.nombres_features.index(nombre))
        semanas = []
        for saltos in saltos_por_semana:
            limpias = np.flatnonzero(~pueblo.verdad_oraculo())
            for lugar in range(3):
                if saltea and lugar < saltos:
                    accion = no_inspeccionar(obs)
                else:
                    accion = int(limpias[lugar])
                obs, *_ = pueblo.step(accion)
            semanas.append({
                "robando": pueblo._robando.copy(), "columnas": obs.features[:, indices].copy(),
                "rngs": [
                    pueblo._rng_denuncias.bit_generator.state, pueblo._rng_entrada_salida.bit_generator.state,
                    pueblo._rng_dinamica.bit_generator.state,
                ],
            })
        corridas.append(semanas)
    for semana in range(len(saltos_por_semana)):
        inspeccionando, salteando = corridas[0][semana], corridas[1][semana]
        assert inspeccionando["rngs"] == salteando["rngs"]
        np.testing.assert_array_equal(inspeccionando["robando"], salteando["robando"])
        np.testing.assert_array_equal(inspeccionando["columnas"], salteando["columnas"])


def test_semanas_sin_inspeccionar_no_cambian_el_registro():
    pueblo = _pueblo_produccion()
    obs = pueblo.reset(0)
    nombres = pueblo.nombres_features
    done = False
    while not done:
        obs, _, _, done, info = pueblo.step(no_inspeccionar(obs))
        assert info["inspeccion"] is False
    tasa = obs.features[:, nombres.index("tasa_hallazgos_zona")]
    np.testing.assert_allclose(tasa, 1 / 20)
    for nombre in ("antecedente_positivo", "inspeccion_sin_hallazgo_reciente", "inspecciones_previas"):
        assert not obs.features[:, nombres.index(nombre)].any()


def test_no_inspeccionar_rechaza_otros_indices():
    pueblo = Pueblo(**_CHICO)
    pueblo.reset(0)
    with pytest.raises(ValueError, match="fuera del pueblo"):
        pueblo.step(101)
    with pytest.raises(ValueError, match="fuera del pueblo"):
        pueblo.step(-1)
    with pytest.raises(TypeError, match="índice entero"):
        pueblo.step(True)
    _, _, _, _, info = pueblo.step(100)
    assert info["inspeccion"] is False


def test_no_inspeccionar_con_robo_por_casa_no_informa_tipo():
    pueblo = Pueblo(n_transformadores=2, casas_por_transformador=5, robo_por_casa=True)
    obs = pueblo.reset(0)
    _, _, _, _, info = pueblo.step(no_inspeccionar(obs))
    assert "conexion_directa" not in info
    assert info["casa"] == 10


# #76: variante de baja prevalencia. Recargo en el cobro y focos de robo por zona, apagados por defecto.


def test_recargo_multiplica_el_cobro():
    cobros = []
    for recargo in (0.0, 0.4):
        pueblo = Pueblo(
            **_CHICO, usar_balance=True, cobro_retroactivo=True, prevalencia=0.2, recargo_cobro=recargo,
        )
        pueblo.reset(6)
        ladrones = np.flatnonzero(pueblo.verdad_oraculo())
        _avanzar_hasta_semana(pueblo, 13, set(ladrones))
        _, _, _, _, info = pueblo.step(int(ladrones[0]))
        cobros.append(info["cobro_kwh"])
    assert cobros[0] > 0
    assert cobros[1] == pytest.approx(1.4 * cobros[0])


@pytest.mark.parametrize("valor", [-0.1, float("inf"), float("nan")])
def test_recargo_invalido(valor):
    with pytest.raises(ValueError, match="recargo_cobro"):
        Pueblo(recargo_cobro=valor)


@pytest.mark.parametrize("valor", [0.0, -1.0, float("inf"), float("nan")])
def test_concentracion_de_zonas_invalida(valor):
    with pytest.raises(ValueError, match="concentracion_zonas"):
        Pueblo(concentracion_zonas=valor)


@pytest.mark.parametrize("semilla", [0, 1])
def test_sin_focos_ni_recargo_explicitos_conservan_la_huella(semilla):
    parametros = {**_parametros_dinamica(), "reponer_ladrones": False, "tasa_entrada_ladrones": 0.001,
                  "tasa_salida_ladrones": 0.01, "cobro_retroactivo": True}
    explicitos = {**parametros, "concentracion_zonas": None, "recargo_cobro": 0.0}
    assert _huella(explicitos, semilla) == _huella(parametros, semilla)


def test_focos_no_mueven_los_otros_sorteos():
    base = {**_parametros_dinamica(), "reponer_ladrones": False, "tasa_entrada_ladrones": 0.001}
    sin_focos, con_focos = Pueblo(**base), Pueblo(**base, concentracion_zonas=2.0)
    sin_focos.reset(0)
    con_focos.reset(0)
    assert con_focos._robando.sum() == sin_focos._robando.sum()
    np.testing.assert_array_equal(sin_focos._consumo_base, con_focos._consumo_base)
    np.testing.assert_array_equal(sin_focos._ruido_estandar, con_focos._ruido_estandar)
    assert not hasattr(sin_focos, "_riesgo_zona")


def test_riesgo_de_zona_tiene_media_uno_y_varianza_uno_sobre_kappa():
    pueblo = Pueblo(n_transformadores=4000, casas_por_transformador=2, concentracion_zonas=2.0)
    pueblo.reset(5)
    riesgo = pueblo._riesgo_zona
    assert riesgo.shape == (4000,)
    assert riesgo.mean() == pytest.approx(1.0, abs=0.05)
    assert riesgo.var() == pytest.approx(0.5, rel=0.1)
    otro = Pueblo(n_transformadores=4000, casas_por_transformador=2, concentracion_zonas=2.0)
    otro.reset(5)
    np.testing.assert_array_equal(otro._riesgo_zona, riesgo)


def test_los_ladrones_iniciales_se_concentran_en_las_zonas_de_mas_riesgo():
    pueblo = Pueblo(n_transformadores=500, casas_por_transformador=20, prevalencia=0.05, concentracion_zonas=1.0)
    pueblo.reset(2)
    altas = np.repeat(pueblo._riesgo_zona > np.median(pueblo._riesgo_zona), 20)
    ladrones = pueblo.verdad_oraculo()
    assert ladrones.sum() == 500
    # Con Gamma(1, 1) la mitad de arriba concentra ≈ 85 % del riesgo; sin focos sería ≈ 50 %.
    assert ladrones[altas].sum() / ladrones.sum() > 0.75


def test_la_entrada_de_ladrones_sigue_el_riesgo_de_la_zona():
    pueblo = Pueblo(
        n_transformadores=200, casas_por_transformador=20, prevalencia=0.0, concentracion_zonas=1.0,
        tasa_entrada_ladrones=0.01,
    )
    pueblo.reset(4)
    riesgo = np.repeat(pueblo._riesgo_zona, 20)
    np.testing.assert_allclose(pueblo._tasa_entrada_casa, np.minimum(1.0, 0.01 * riesgo))
    entradas = np.zeros(pueblo.configuracion.n_casas)
    for _ in range(200):
        pueblo._robando[:] = False
        pueblo._entrada_y_salida()
        entradas += pueblo._robando
    por_zona = entradas.reshape(200, 20).sum(axis=1)
    esperado = 200 * 20 * 0.01 * pueblo._riesgo_zona
    assert np.corrcoef(por_zona, esperado)[0, 1] > 0.9
