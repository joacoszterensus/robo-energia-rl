import numpy as np
import pytest

from robo_energia.pueblo import NOMBRES_FEATURES, Pueblo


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
        assert sorted(cierres) == [
            mes for mes in range(1, 13) if visita == 2 * ((mes * semanas + 11) // 12)
        ]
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

        np.testing.assert_array_equal(
            lecturas,
            [info["balances_cerrados_kwh"][mes] for mes, (_, _, _, info) in enumerate(
                _transiciones(pueblo, semilla), start=1
            )],
        )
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
