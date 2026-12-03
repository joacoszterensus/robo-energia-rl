import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import comparar_politicas
from robo_energia.pueblo import NOMBRES_FEATURES, PoliticaOraculo, PoliticaReglaFija, Pueblo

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
        ocupados = activos.sum() + sum(ocupa for _, ocupa in libro.values())
        assert ocupados == cupos
        assert activos.sum() <= cupos
        activos_antes = activos
        hallados.clear()
    assert nuevos_repuestos > 0


def _avanzar_hasta_semana(pueblo, semana, ocupadas):
    """Inspecciona casas limpias hasta quedar al comienzo de `semana` (desde 0)."""
    por_semana = pueblo.configuracion.visitas_por_semana
    limpias = [c for c in np.flatnonzero(~pueblo.verdad_oraculo()) if c not in ocupadas]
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
    limpias = [c for c in range(100) if c not in set(ladrones)]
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
    obtenidas = [
        fila for semilla in (0, 1, 2) for fila in comparar_politicas(semilla, **parametros)
    ]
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
