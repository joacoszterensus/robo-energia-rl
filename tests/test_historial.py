import copy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import CRITERIO_CHICO, PARAMETROS_CHICO
from robo_energia.historial import (
    calcular_escala_balance, calibrar, calibrar_entrada, carpeta_de_split, splits_efectivos,
    cargar_pueblo, config_criterio_de, crear_manifiesto, crear_pueblo, elegir_combinacion,
    elegir_tasa_entrada, generar_pueblo, guardar_manifiesto, guardar_pueblo, parametros_pueblo,
    resumir_calibracion, resumir_entrada, semillas_split, registro_sin_inspeccion, CLAVES_PUEBLO, ConfigCriterio,
    ConfigRegla, CriterioActual, DatasetHistorial, ReglaPuntaje,
)
from robo_energia.datos import TIPOS_PUEBLO
from robo_energia.metodos import BC, ConfigBC, IQL
from robo_energia.metodos.comun import entrenar
from robo_energia.pueblo import (
    NOMBRES_FEATURES, NOMBRES_FEATURES_HISTORIA, ConfiguracionPueblo, Observacion, PoliticaAzar, Pueblo,
)
from robo_energia.registro import cargar_config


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


def test_la_factura_del_mes_13_es_propia_y_difiere_de_la_del_mes_1():
    pueblo = Pueblo(**_CHICO, anios=2)
    _correr(pueblo, 3)
    assert pueblo._facturas.shape[0] == 24
    assert not np.array_equal(pueblo._facturas[12], pueblo._facturas[0])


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


def _obs(denuncia, antecedente=None, zona=None, memoria=None, disponibles=None):
    n = len(denuncia)
    columnas = [
        np.zeros(n), np.zeros(n), np.zeros(n), np.asarray(denuncia, dtype=float),
        np.zeros(n) if antecedente is None else np.asarray(antecedente, dtype=float),
        np.full(n, 0.05) if zona is None else np.asarray(zona, dtype=float),
    ]
    if memoria is not None:
        columnas.append(np.asarray(memoria, dtype=float))
    disp = np.ones(n, dtype=bool) if disponibles is None else np.asarray(disponibles, dtype=bool)
    return Observacion(np.column_stack(columnas).astype(np.float32), disp, 3)


def _criterio(memoria=False, **config):
    nombres = NOMBRES_FEATURES + (("inspeccion_sin_hallazgo_reciente",) if memoria else ())
    return CriterioActual(nombres, ConfigCriterio(**config), np.random.default_rng(0))


def test_probabilidades_suman_uno_y_son_cero_en_no_disponibles():
    criterio = _criterio(epsilon=0.1)
    obs = _obs([1, 0, 0, 1, 0], antecedente=[0, 1, 0, 0, 0], disponibles=[1, 1, 1, 0, 1])
    probabilidades = criterio.probabilidades(obs)
    assert probabilidades.sum() == pytest.approx(1.0)
    assert probabilidades[3] == 0
    assert (probabilidades[obs.disponibles] > 0).all()
    casa = criterio.elegir(obs)
    assert criterio.ultima_prob == probabilidades[casa]


def test_epsilon_uno_es_uniforme_y_empates_se_reparten():
    obs = _obs([0, 0, 1, 0], disponibles=[1, 1, 1, 0])
    np.testing.assert_allclose(_criterio(epsilon=1.0).probabilidades(obs), [1 / 3, 1 / 3, 1 / 3, 0])
    # Tres casas empatadas en el máximo: cada una recibe 1/3 con temperatura chica.
    empate = _obs([1, 1, 1, 0, 0])
    esperado = np.array([1 / 3, 1 / 3, 1 / 3, 0, 0])
    np.testing.assert_allclose(_criterio().probabilidades(empate), esperado, atol=1e-6)


def test_el_puntaje_usa_denuncia_antecedente_zona_y_memoria():
    obs = _obs([1, 0, 0, 0], antecedente=[0, 1, 0, 0], zona=[0.05, 0.05, 0.10, 0.05], memoria=[0, 0, 0, 1])
    sin_zona = _criterio(memoria=True).probabilidades(obs)
    assert sin_zona.argmax() == 0 and sin_zona[3] < sin_zona[2]
    con_zona = _criterio(memoria=True, peso_zona=30.0).probabilidades(obs)
    assert con_zona.argmax() == 2
    # Sin la columna de memoria el término vale 0 aunque haya peso.
    sin_columna = _criterio(memoria=False).probabilidades(_obs([0, 0, 0]))
    np.testing.assert_allclose(sin_columna, 1 / 3, atol=1e-6)


def test_frecuencia_empirica_coincide_con_la_propensión():
    criterio = _criterio(epsilon=0.2, temperatura=1.0)
    obs = _obs([1, 0, 0, 0], antecedente=[0, 1, 1, 0], disponibles=[1, 1, 1, 1])
    teorica = criterio.probabilidades(obs)
    sorteos = []
    for _ in range(20_000):
        sorteos.append(criterio.elegir(obs))
    sorteos = np.array(sorteos)
    empirica = np.bincount(sorteos, minlength=4) / sorteos.size
    assert np.abs(empirica - teorica).max() < 0.01


@pytest.mark.parametrize(
    "parametros",
    [
        dict(temperatura=0.0), dict(epsilon=1.5), dict(epsilon=-0.1), dict(peso_zona=float("nan")),
        dict(peso_caida=float("inf")), dict(peso_balance=float("nan")), dict(escala_balance_kwh=-1.0),
        dict(peso_balance=1.0, escala_balance_kwh=0.0),
    ],
)
def test_config_criterio_invalida(parametros):
    with pytest.raises(ValueError):
        ConfigCriterio(**parametros)


_PARAMETROS = dict(_CHICO, anios=2)


_CRITERIO = ConfigCriterio(epsilon=0.1)


def test_misma_semilla_da_arrays_identicos_y_otra_semilla_cambia_la_accion():
    uno = generar_pueblo(_PARAMETROS, _CRITERIO, 5, 7)
    dos = generar_pueblo(_PARAMETROS, _CRITERIO, 5, 7, verificar=False)
    otro = generar_pueblo(_PARAMETROS, _CRITERIO, 5, 8)
    for clave in CLAVES_PUEBLO:
        np.testing.assert_array_equal(uno[clave], dos[clave])
    assert not np.array_equal(uno["accion"], otro["accion"])


def test_huella_del_historial_sintetico():
    # Huella tomada antes de conectar ECD-UY, en ad4582a.
    raiz = Path(__file__).resolve().parents[1]
    parametros = cargar_config(raiz / "configs" / "pueblo_dinamica.yaml")["pueblo"]
    parametros.update(anios=2, n_transformadores=2, casas_por_transformador=16)
    arrays = generar_pueblo(parametros, ConfigCriterio(epsilon=0.05), 0, 7)
    huella = sha256()
    # Los float64 de recompensa económica y propensión pueden variar con libm.
    for clave in ("fotos", "accion", "hallazgo", "r_simple", "gamma", "done"):
        datos = arrays[clave]
        huella.update(datos.astype(datos.dtype.newbyteorder("<")).tobytes())
    assert huella.hexdigest() == "a97b3e24c36499dc891078dd9598bf56c8f45c88a58379f21923610bde6d137c"


def test_forma_de_los_arrays_y_propension():
    pueblo = Pueblo(**_PARAMETROS)
    arrays = generar_pueblo(_PARAMETROS, _CRITERIO, 5, 7)
    n_pasos = pueblo.configuracion.visitas_por_episodio
    assert arrays["fotos"].shape == (
        len(pueblo.nombres_features), pueblo.configuracion.semanas_por_episodio + 1, pueblo.configuracion.n_casas,
    )
    assert arrays["fotos"].dtype == np.float32
    for clave in ("paso", "accion", "r_simple", "r_economica", "gamma", "done", "prob_accion", "hallazgo"):
        assert arrays[clave].shape == (n_pasos,)
    assert arrays["done"].sum() == 1 and arrays["done"][-1]
    assert ((arrays["prob_accion"] > 0) & (arrays["prob_accion"] <= 1)).all()
    assert not np.isnan(arrays["r_economica"]).any()
    assert (arrays["fotos"][pueblo.nombres_features.index("visitada_esta_semana")] == 0).all()


def test_claves_del_npz_son_la_lista_blanca_sin_verdad(tmp_path):
    arrays = generar_pueblo(_PARAMETROS, _CRITERIO, 5, 7)
    ruta = tmp_path / "pueblo_5.npz"
    guardar_pueblo(ruta, arrays)
    with np.load(ruta) as archivo:
        assert set(archivo.files) == set(CLAVES_PUEBLO)
    cargado = cargar_pueblo(ruta)
    for clave in CLAVES_PUEBLO:
        np.testing.assert_array_equal(cargado[clave], arrays[clave])
    assert arrays["fotos"].shape[0] == len(Pueblo(**_PARAMETROS).nombres_features)

    with pytest.raises(ValueError):
        guardar_pueblo(tmp_path / "x.npz", {**arrays, "robando": np.zeros(3, dtype=bool)})
    np.savez(tmp_path / "con_verdad.npz", **arrays, robando=np.zeros(3, dtype=bool))
    with pytest.raises(ValueError):
        cargar_pueblo(tmp_path / "con_verdad.npz")


def test_semillas_split_sin_solape_y_con_error_si_solapan():
    config = {"semillas": {"entrenamiento": {"inicio": 1000, "n": 50}, "test": {"inicio": 900000, "n": 10}}}
    split = semillas_split(config)
    assert len(split["entrenamiento"]) == 50 and len(split["test"]) == 10
    assert not set(split["entrenamiento"]) & set(split["test"])
    config["semillas"]["test"]["inicio"] = 1049
    with pytest.raises(ValueError):
        semillas_split(config)


def test_splits_efectivos_separa_la_validacion_del_final_del_entrenamiento():
    manifiesto = {"splits": {"entrenamiento": list(range(1000, 1050)), "test": list(range(900000, 900010))}}
    splits = splits_efectivos(manifiesto)
    assert splits["entrenamiento"] == list(range(1000, 1040))
    assert splits["validacion"] == list(range(1040, 1050))
    assert splits["test"] == list(range(900000, 900010))
    chico = splits_efectivos({"splits": {"entrenamiento": [5, 6], "test": [99]}})
    assert chico == {"entrenamiento": [5], "validacion": [6], "test": [99]}


def test_splits_efectivos_exige_pueblos_para_los_tres_grupos():
    with pytest.raises(ValueError, match="separados"):
        splits_efectivos({"splits": {"entrenamiento": [5], "test": [99]}})
    with pytest.raises(ValueError, match="separados"):
        splits_efectivos({"splits": {"entrenamiento": [5, 6], "test": []}})


def test_carpeta_de_split():
    assert carpeta_de_split("validacion") == "entrenamiento"
    assert carpeta_de_split("entrenamiento") == "entrenamiento"
    assert carpeta_de_split("test") == "test"
    with pytest.raises(ValueError):
        carpeta_de_split("otro")


def test_el_test_nuevo_de_historial_yaml_no_se_solapa_con_el_viejo_ni_con_entrenamiento():
    config = cargar_config(Path(__file__).resolve().parent.parent / "configs" / "historial.yaml")
    split = semillas_split(config)  # lanza ValueError si entrenamiento y test se solapan
    viejo = set(range(900000, 900010))
    assert not set(split["test"]) & viejo
    assert len(split["test"]) == 10 and min(split["test"]) == 910000


def test_crear_pueblo_valida_fuente_y_grupo():
    assert isinstance(crear_pueblo(_PARAMETROS, grupo_hogares="cualquiera"), Pueblo)
    with pytest.raises(ValueError, match="fuente_consumos desconocida"):
        crear_pueblo(_PARAMETROS, fuente_consumos="otra")
    with pytest.raises(ValueError, match="Indicá grupo_hogares"):
        crear_pueblo(_PARAMETROS, fuente_consumos="ecd_uy")


def _escribir_historial(carpeta, semillas=(5, 6), parametros=_PARAMETROS):
    for semilla in semillas:
        guardar_pueblo(
            carpeta / "entrenamiento" / f"pueblo_{semilla}.npz",
            generar_pueblo(parametros, _CRITERIO, semilla, 7),
        )
    guardar_manifiesto(
        carpeta, crear_manifiesto(parametros, _CRITERIO, 7, {"entrenamiento": list(semillas), "test": [99]})
    )
    return list(semillas)


def _vivas(semilla, acciones, parametros=_PARAMETROS):
    """Repite el episodio con las acciones guardadas y devuelve (obs, siguiente, info) vivas."""
    pueblo = Pueblo(**parametros)
    obs = pueblo.reset(semilla)
    for casa in acciones:
        siguiente, _, _, _, info = pueblo.step(int(casa))
        yield obs, siguiente, info
        obs = siguiente


def _iguales(transicion, obs, siguiente):
    for dataset_obs, viva in ((transicion.obs, obs), (transicion.siguiente_obs, siguiente)):
        np.testing.assert_array_equal(dataset_obs.features, viva.features)
        np.testing.assert_array_equal(dataset_obs.disponibles, viva.disponibles)
        assert dataset_obs.visitas_restantes == viva.visitas_restantes


@pytest.mark.parametrize("historia", [False, True])
def test_el_dataset_reconstruye_las_observaciones_vivas(tmp_path, historia):
    parametros = dict(_PARAMETROS, usar_historia_casa=historia)
    semillas = _escribir_historial(tmp_path, parametros=parametros)
    dataset = DatasetHistorial(tmp_path)
    pasos = Pueblo(**parametros).configuracion.visitas_por_episodio
    assert len(dataset) == len(semillas) * pasos
    assert dataset.n_features == len(Pueblo(**parametros).nombres_features)

    cambios_de_semana = fines = 0
    vivas_por_indice = {}
    for p, semilla in enumerate(semillas):
        acciones = cargar_pueblo(tmp_path / "entrenamiento" / f"pueblo_{semilla}.npz")["accion"]
        for t, (obs, siguiente, info) in enumerate(_vivas(semilla, acciones, parametros)):
            i = p * pasos + t
            transicion = dataset.transicion(i)
            _iguales(transicion, obs, siguiente)
            assert transicion.accion == info["casa"] and transicion.obs.disponibles[transicion.accion]
            assert transicion.r_simple == pytest.approx(info["r_simple"])
            assert transicion.r_economica == pytest.approx(info["r_economica"])
            assert transicion.done == (t == pasos - 1)
            cambios_de_semana += t % 3 == 2 and not transicion.done
            fines += transicion.done
            vivas_por_indice[i] = (obs, siguiente)
    assert cambios_de_semana > 0 and fines == len(semillas)

    # Lo mismo vía muestrear, con los índices que sortea el generador.
    esperados = torch.randint(len(dataset), (64,), generator=torch.Generator().manual_seed(3)).numpy()
    lote = dataset.muestrear(64, torch.Generator().manual_seed(3))
    for fila, i in enumerate(esperados):
        obs, siguiente = vivas_por_indice[int(i)]
        np.testing.assert_array_equal(lote.casas[fila].numpy(), obs.features)
        np.testing.assert_array_equal(lote.disponibles[fila].numpy(), obs.disponibles)
        assert lote.visitas[fila].item() == obs.visitas_restantes
        np.testing.assert_array_equal(lote.sig_casas[fila].numpy(), siguiente.features)
        np.testing.assert_array_equal(lote.sig_disponibles[fila].numpy(), siguiente.disponibles)
        assert lote.sig_visitas[fila].item() == siguiente.visitas_restantes
        assert lote.done[fila].item() == float(i % pasos == pasos - 1)


def test_criterio_no_cambia_con_la_historia_de_la_casa():
    parametros = dict(_PARAMETROS, usar_historia_casa=True)
    sin = generar_pueblo(_PARAMETROS, _CRITERIO, 5, 7)
    con = generar_pueblo(parametros, _CRITERIO, 5, 7, verificar=True)
    for clave in ("accion", "prob_accion", "hallazgo", "r_simple", "r_economica", "gamma", "done"):
        np.testing.assert_array_equal(con[clave], sin[clave])
    viejo = sin["fotos"].shape[0]
    assert con["fotos"].shape[0] == viejo + 4
    np.testing.assert_array_equal(con["fotos"][:viejo], sin["fotos"])

    pueblo_sin, pueblo_con = Pueblo(**_PARAMETROS), Pueblo(**parametros)
    criterio_sin = CriterioActual(pueblo_sin.nombres_features, _CRITERIO, np.random.default_rng(1))
    criterio_con = CriterioActual(pueblo_con.nombres_features, _CRITERIO, np.random.default_rng(1))
    obs_sin, obs_con = pueblo_sin.reset(5), pueblo_con.reset(5)
    done = False
    while not done:
        np.testing.assert_array_equal(
            criterio_con.probabilidades(obs_con), criterio_sin.probabilidades(obs_sin)
        )
        casa = criterio_sin.elegir(obs_sin)
        obs_sin, _, _, done, _ = pueblo_sin.step(casa)
        obs_con, _, _, _, _ = pueblo_con.step(casa)


_CAMPOS_DEL_LOTE = (
    "casas", "disponibles", "visitas", "accion", "recompensa", "gamma", "sig_casas", "sig_disponibles",
    "sig_visitas", "done",
)


def test_truncar_final_solo_cambia_la_ultima_transicion(tmp_path):
    semillas = _escribir_historial(tmp_path)
    pasos = Pueblo(**_PARAMETROS).configuracion.visitas_por_episodio
    visitas_semana = _PARAMETROS["visitas_por_semana"]
    a = DatasetHistorial(tmp_path)
    b = DatasetHistorial(tmp_path, truncar_final=True)
    assert a.truncar_final is False and b.truncar_final is True
    indices = np.arange(len(a))
    lote_a, lote_b = a.lote(indices), b.lote(indices)
    es_final = indices % pasos == pasos - 1
    assert es_final.sum() == len(semillas)

    for campo in _CAMPOS_DEL_LOTE:
        tensor_a, tensor_b = getattr(lote_a, campo), getattr(lote_b, campo)
        torch.testing.assert_close(tensor_a[~es_final], tensor_b[~es_final], rtol=0, atol=0)

    final = torch.from_numpy(es_final)
    assert (lote_a.done[final] == 1).all() and (lote_b.done[final] == 0).all()
    assert not lote_a.sig_disponibles[final].any() and lote_b.sig_disponibles[final].all()
    assert (lote_a.sig_visitas[final] == 0).all() and (lote_b.sig_visitas[final] == visitas_semana).all()
    torch.testing.assert_close(lote_b.gamma, lote_a.gamma, rtol=0, atol=0)
    assert (lote_b.gamma[final] == pytest.approx(0.98))

    columna_visitada = list(NOMBRES_FEATURES).index("visitada_esta_semana")
    for p, semilla in enumerate(semillas):
        foto_final = cargar_pueblo(tmp_path / "entrenamiento" / f"pueblo_{semilla}.npz")["fotos"][:, -1, :]
        esperada = foto_final.T.copy()
        esperada[:, columna_visitada] = 0
        np.testing.assert_array_equal(lote_b.sig_casas[p * pasos + pasos - 1].numpy(), esperada)
    assert a.transicion(pasos - 1).done is True
    assert b.transicion(pasos - 1).done is False
    assert DatasetHistorial(tmp_path).truncar_final is False


def test_truncar_final_debe_ser_booleano(tmp_path):
    for valor in (1, "true"):
        with pytest.raises(ValueError, match="truncar_final"):
            DatasetHistorial(tmp_path, truncar_final=valor)


def test_objetivo_iql_con_el_final_truncado_usa_la_foto_final(tmp_path):
    _escribir_historial(tmp_path)
    pasos = Pueblo(**_PARAMETROS).configuracion.visitas_por_episodio
    a = DatasetHistorial(tmp_path)
    b = DatasetHistorial(tmp_path, truncar_final=True)
    indices = np.array([pasos - 1])
    lote_a, lote_b = a.lote(indices), b.lote(indices)
    torch.manual_seed(0)
    iql = IQL(a.n_features)

    assert iql.objetivo_q(lote_a).item() == lote_a.recompensa.item()
    with torch.no_grad():
        v_final = iql.v(lote_b.sig_casas, lote_b.sig_visitas).item()
    esperado = lote_b.recompensa.item() + 0.98 * v_final
    assert iql.objetivo_q(lote_b).item() == pytest.approx(esperado, rel=1e-5, abs=1e-6)
    assert abs(v_final) > 0


def test_dataset_elige_semillas_y_rechaza_economica_faltante(tmp_path):
    _escribir_historial(tmp_path)
    assert DatasetHistorial(tmp_path, semillas=[6]).semillas == [6]
    with pytest.raises(ValueError):
        DatasetHistorial(tmp_path, semillas=[6, 123])
    economica = DatasetHistorial(tmp_path, recompensa="economica")
    assert economica.lote(np.array([0, 1])).recompensa.dtype == torch.float32


def test_recompensa_cobro_usa_tarifa_y_costo_del_historial(tmp_path):
    parametros = {**_PARAMETROS, "tarifa_kwh": 17.0, "costo_visita": 31.0}
    pueblo = generar_pueblo(parametros, _CRITERIO, 5, 7)
    guardar_pueblo(tmp_path / "entrenamiento" / "pueblo_5.npz", pueblo)
    guardar_manifiesto(tmp_path, crear_manifiesto(parametros, _CRITERIO, 7, {"entrenamiento": [5], "test": []}))

    dataset = DatasetHistorial(tmp_path, recompensa="cobro")
    recompensas = dataset.lote(np.arange(len(dataset))).recompensa.numpy()
    np.testing.assert_allclose(recompensas, 17 * pueblo["cobro_kwh"] - 31)
    assert (pueblo["cobro_kwh"] > 0).any()
    assert (recompensas[pueblo["cobro_kwh"] == 0] == -31).all()


@pytest.mark.parametrize("ausente", [False, True])
def test_recompensa_cobro_rechaza_historial_sin_kwh_validos(tmp_path, ausente):
    _escribir_historial(tmp_path, semillas=(5,))
    ruta = tmp_path / "entrenamiento" / "pueblo_5.npz"
    pueblo = cargar_pueblo(ruta)
    if ausente:
        pueblo.pop("cobro_kwh")
    else:
        pueblo["cobro_kwh"][0] = np.nan
    np.savez(ruta, **pueblo)
    with pytest.raises(ValueError, match="requiere cobro_kwh"):
        DatasetHistorial(tmp_path, recompensa="cobro")
    for recompensa in ("simple", "economica"):
        lote = DatasetHistorial(tmp_path, recompensa=recompensa).lote(np.array([0]))
        assert torch.isfinite(lote.recompensa).all()


@pytest.mark.parametrize("recompensa", ["simple", "cobro", "economica"])
def test_escala_iguala_el_desvio_de_entrenamiento_sin_desplazar(tmp_path, escribir_historial, recompensa):
    escribir_historial(tmp_path)
    simple = DatasetHistorial(tmp_path)
    original = DatasetHistorial(tmp_path, recompensa=recompensa)
    escalado = DatasetHistorial(tmp_path, recompensa=recompensa, escala_recompensa=None)
    indices = np.arange(len(original))
    r_simple = simple.lote(indices).recompensa.numpy()
    r_original = original.lote(indices).recompensa.numpy()
    r_escalada = escalado.lote(indices).recompensa.numpy()

    escala = r_simple.std(dtype=np.float64) / r_original.std(dtype=np.float64)
    assert escalado.escala_recompensa == pytest.approx(escala)
    np.testing.assert_allclose(r_escalada, escala * r_original, rtol=1e-6)
    assert r_escalada.std(dtype=np.float64) == pytest.approx(r_simple.std(dtype=np.float64))
    assert escalado.transicion(0).r_economica == original.transicion(0).r_economica
    assert escalado.transicion(0).r_simple == original.transicion(0).r_simple
    with pytest.raises(ValueError, match="solo se calcula con el split de entrenamiento"):
        DatasetHistorial(tmp_path, "test", recompensa, escala_recompensa=None)
    test_crudo = DatasetHistorial(tmp_path, "test", recompensa)
    test_escalado = DatasetHistorial(tmp_path, "test", recompensa, escala_recompensa=escalado.escala_recompensa)
    indices_test = np.arange(len(test_crudo))
    np.testing.assert_allclose(
        test_escalado.lote(indices_test).recompensa.numpy(),
        escala * test_crudo.lote(indices_test).recompensa.numpy(),
        rtol=1e-6,
    )


def test_escala_automatica_rechaza_una_recompensa_sin_variacion(tmp_path):
    _escribir_historial(tmp_path, semillas=(5,))
    ruta = tmp_path / "entrenamiento" / "pueblo_5.npz"
    pueblo = cargar_pueblo(ruta)
    pueblo["cobro_kwh"][:] = 0
    guardar_pueblo(ruta, pueblo)
    with pytest.raises(ValueError, match="desvío finito y positivo"):
        DatasetHistorial(tmp_path, recompensa="cobro", escala_recompensa=None)


def test_entrenar_bc_con_el_dataset_historial(tmp_path):
    _escribir_historial(tmp_path)
    dataset = DatasetHistorial(tmp_path)
    pasos = Pueblo(**_PARAMETROS).configuracion.visitas_por_episodio
    assert len(dataset) == 2 * pasos
    historia = entrenar(BC(dataset.n_features, ConfigBC()), dataset, 5, 16, torch.Generator().manual_seed(0), cada=5)
    assert len(historia) == 1 and np.isfinite(historia[0]["perdida_pi"])


def test_calibracion_chica_subir_la_denuncia_sube_la_media_y_gana_al_azar():
    parametros = dict(
        n_transformadores=10, casas_por_transformador=20, semanas_por_anio=20, visitas_por_semana=3,
        usar_memoria_inspeccion=True, anios=1,
    )
    semillas = list(range(20))
    filas = calibrar(parametros, {"prob_denuncia_con_robo": [0.05, 0.5]}, semillas)
    assert len(filas) == 2 * 20
    resumen = {}
    for fila in resumir_calibracion(filas):
        resumen[fila["prob_denuncia_con_robo"]] = fila
    assert resumen[0.5]["media_aciertos"] > resumen[0.05]["media_aciertos"]
    assert resumen[0.5]["n_pueblos"] == 20

    azar = []
    for semilla in semillas:
        pueblo, politica = Pueblo(**parametros), PoliticaAzar(np.random.default_rng(semilla))
        obs, done, hallazgos, visitas = pueblo.reset(semilla), False, 0, 0
        while not done:
            obs, _, _, done, info = pueblo.step(politica.elegir(obs))
            hallazgos, visitas = hallazgos + info["hallazgo"], visitas + 1
        azar.append(100 * hallazgos / visitas)
    assert resumen[0.5]["media_aciertos"] > np.mean(azar) + 5


def test_regla_de_seleccion_exige_ambas_variantes_de_vecinos():
    def fila(p, vecinos, media, pct):
        return dict(
            prob_denuncia_con_robo=p, peso_zona=0.0, efecto_vecinos=vecinos, n_pueblos=50,
            media_aciertos=media, desvio=2.0, minimo=0.0, maximo=0.0, pct_en_rango=pct,
        )

    resumen = [
        fila(0.15, True, 19.0, 95), fila(0.15, False, 30.0, 95),  # una variante fuera de rango
        fila(0.20, True, 18.0, 92), fila(0.20, False, 18.5, 91),  # cumple, promedio 18,25
        fila(0.25, True, 19.0, 80), fila(0.25, False, 19.0, 95),  # pocos pueblos en rango
    ]
    elegida, cumple = elegir_combinacion(resumen)
    assert cumple and elegida["prob_denuncia_con_robo"] == 0.20
    elegida, cumple = elegir_combinacion([resumen[0], resumen[1], resumen[4], resumen[5]])
    assert not cumple


def test_parametros_elegidos_dan_aciertos_en_rango_con_2000_casas():
    raiz = Path(__file__).resolve().parent.parent
    config = cargar_config(raiz / "configs" / "historial.yaml")
    parametros = parametros_pueblo(config, raiz)
    assert parametros["n_transformadores"] * parametros["casas_por_transformador"] == 2000
    assert parametros["anios"] == 2
    criterio = replace(config_criterio_de(config), epsilon=0.0)
    semillas = semillas_split(config)["entrenamiento"][:10]
    filas = calibrar(parametros, {}, semillas, criterio, config["semillas"]["criterio"])
    assert len(filas) == 10
    rango = config["calibracion"]["rango"]
    aciertos = []
    for fila in filas:
        aciertos.append(fila["aciertos_pct"])
    assert rango[0] <= np.mean(aciertos) <= rango[1]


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


def _fila_resumen(tasa, media, final):
    return {"tasa_entrada_ladrones": tasa, "prevalencia_media_pct": media, "prevalencia_final_pct": final}


def test_calibrar_entrada_mas_lambda_mas_prevalencia():
    parametros = dict(
        n_transformadores=10, casas_por_transformador=20, semanas_por_anio=20, anios=2,
        usar_memoria_inspeccion=True, frenar_hallados=True, tasa_salida_ladrones=0.02,
    )
    claves = {
        "tasa_entrada_ladrones", "semilla", "aciertos_pct", "prevalencia_media_pct",
        "prevalencia_final_pct", "robo_kwh_total",
    }
    filas = calibrar_entrada(parametros, [0.0, 0.02], range(5), ConfigCriterio(epsilon=0.05), 7)
    assert len(filas) == 10
    for fila in filas:
        assert set(fila) == claves
    resumen = resumir_entrada(filas)
    tasas = []
    for fila in resumen:
        tasas.append(fila["tasa_entrada_ladrones"])
    assert tasas == [0.0, 0.02]
    assert resumen[1]["prevalencia_final_pct"] > resumen[0]["prevalencia_final_pct"]
    en_paralelo = calibrar_entrada(parametros, [0.0, 0.02], range(5), ConfigCriterio(epsilon=0.05), 7, procesos=2)
    assert en_paralelo == filas


def test_regla_de_la_tasa_de_entrada():
    # (a) gana la que cumple con la media más cercana, aunque otra tenga la final más cercana.
    resumen = [_fila_resumen(0.1, 5.5, 5.0), _fila_resumen(0.2, 5.1, 5.9), _fila_resumen(0.3, 9.0, 5.0)]
    assert elegir_tasa_entrada(resumen) == (0.2, True)
    # (b) media 5,0 y final 6,5: no cumple.
    assert elegir_tasa_entrada([_fila_resumen(0.1, 5.0, 6.5)]) == (0.1, False)
    # (c) si ninguna cumple, gana la de menor desvío máximo.
    resumen = [_fila_resumen(0.1, 5.0, 7.0), _fila_resumen(0.2, 6.5, 6.5), _fila_resumen(0.3, 3.0, 5.0)]
    assert elegir_tasa_entrada(resumen) == (0.2, False)
    # (d) empate exacto: la λ más chica.
    resumen = [_fila_resumen(0.2, 5.5, 5.5), _fila_resumen(0.1, 5.5, 5.5)]
    assert elegir_tasa_entrada(resumen) == (0.1, True)


def test_pueblo_produccion_solo_cambia_dinamica_robo_y_denuncias():
    raiz = Path(__file__).resolve().parent.parent
    dinamica = cargar_config(raiz / "configs" / "pueblo_dinamica.yaml")["pueblo"]
    produccion = cargar_config(raiz / "configs" / "pueblo_produccion.yaml")["pueblo"]
    nuevas = set(produccion) - set(dinamica)
    assert nuevas == {
        "tasa_entrada_ladrones", "tasa_salida_ladrones", "robo_por_casa", "fraccion_conexion_directa",
        "concentracion_intensidad", "prob_denuncia_conexion_directa", "prob_denuncia_medidor",
        "usar_cambio_consumo", "usar_historia_casa",
    }
    assert set(dinamica) <= set(produccion)
    assert produccion["reponer_ladrones"] is False
    for clave in dinamica:
        if clave not in ("reponer_ladrones", "prob_denuncia_sin_robo"):
            assert produccion[clave] == dinamica[clave]


def test_produccion_tiene_tipo_para_cada_feature():
    raiz = Path(__file__).resolve().parent.parent
    config = cargar_config(raiz / "configs" / "historial_produccion.yaml")
    nombres = Pueblo(**parametros_pueblo(config, raiz)).nombres_features
    assert len(nombres) == 14
    assert nombres[-4:] == NOMBRES_FEATURES_HISTORIA
    for nombre in nombres:
        assert nombre in TIPOS_PUEBLO


def test_niveles_de_denuncias_dan_el_volumen_supuesto():
    raiz = Path(__file__).resolve().parent.parent
    produccion = cargar_config(raiz / "configs" / "pueblo_produccion.yaml")["pueblo"]
    niveles = cargar_config(raiz / "configs" / "historial_produccion.yaml")["barrido_denuncias"]["niveles"]
    prevalencia = produccion["prevalencia"]
    directa = produccion["fraccion_conexion_directa"]
    for nombre, nivel in niveles.items():
        p = nivel["pueblo"]
        por_tipo = directa * p["prob_denuncia_conexion_directa"] + (1 - directa) * p["prob_denuncia_medidor"]
        verdaderas = prevalencia * por_tipo
        falsas = (1 - prevalencia) * p["prob_denuncia_sin_robo"]
        assert 1000 * (verdaderas + falsas) == pytest.approx(nivel["denuncias_por_mil"], rel=0.01, abs=1e-9)
        if nombre in ("media", "baja"):
            assert verdaderas / (verdaderas + falsas) == pytest.approx(1 / 3, abs=0.01)
            assert p["prob_denuncia_conexion_directa"] == pytest.approx(10 * p["prob_denuncia_medidor"])
    baja = niveles["baja"]["pueblo"]
    for clave in baja:
        assert produccion[clave] == baja[clave]


def test_criterio_de_produccion_da_aciertos_en_rango():
    raiz = Path(__file__).resolve().parent.parent
    config = cargar_config(raiz / "configs" / "historial_produccion.yaml")
    parametros = parametros_pueblo(config, raiz)
    criterio = replace(config_criterio_de(config), epsilon=0.0)
    semillas = splits_efectivos({"splits": semillas_split(config)})["entrenamiento"][:10]
    filas = calibrar(parametros, {}, semillas, criterio, config["semillas"]["criterio"])
    aciertos = []
    for fila in filas:
        aciertos.append(fila["aciertos_pct"])
    rango = config["calibracion"]["rango"]
    assert rango[0] <= np.mean(aciertos) <= rango[1]


def test_tasa_de_produccion_da_prevalencia_en_rango():
    raiz = Path(__file__).resolve().parent.parent
    config = cargar_config(raiz / "configs" / "historial_produccion.yaml")
    calibracion = config["calibracion_entrada"]
    parametros = parametros_pueblo(config, raiz, calibracion["variante"])
    criterio = config_criterio_de(config, calibracion["variante"])
    ajuste = splits_efectivos({"splits": semillas_split(config)})["entrenamiento"][:10]
    filas = calibrar_entrada(
        parametros, [parametros["tasa_entrada_ladrones"]], ajuste, criterio, config["semillas"]["criterio"]
    )
    resumen = resumir_entrada(filas)[0]
    objetivo, tolerancia = calibracion["objetivo"], calibracion["tolerancia"]
    assert abs(resumen["prevalencia_media_pct"] - objetivo) <= tolerancia
    assert abs(resumen["prevalencia_final_pct"] - objetivo) <= tolerancia
    assert 13 <= resumen["aciertos_pct"] <= 25


# Caída de consumo y balance en el criterio (#58)

def _features_caida_y_balance():
    pueblo = Pueblo(**dict(PARAMETROS_CHICO, usar_balance=True, usar_cambio_consumo=True))
    obs = pueblo.reset(5)
    nombres = pueblo.nombres_features
    features = np.repeat(obs.features[:1].astype(np.float64), 4, axis=0)
    features[:, nombres.index("cambio_consumo_propio")] = [0.5, 1.2, 0.9, 1.0]
    features[:, nombres.index("balance_transformador_kwh")] = [50, 150, -25, 150]
    features[:, nombres.index("balance_disponible")] = [1, 1, 1, 0]
    return nombres, features


def test_criterio_suma_caida_y_balance_a_mano():
    nombres, features = _features_caida_y_balance()
    base = CriterioActual(nombres, ConfigCriterio(), np.random.default_rng(7))
    config = ConfigCriterio(peso_caida=2.0, peso_balance=1.0, escala_balance_kwh=100.0)
    criterio = CriterioActual(nombres, config, np.random.default_rng(7))
    diferencia = criterio._puntaje(features) - base._puntaje(features)
    np.testing.assert_allclose(diferencia, [1.5, 1.0, 0.2, 0.0])


def test_criterio_con_caida_o_balance_sin_la_feature_falla():
    with pytest.raises(ValueError, match="usar_cambio_consumo"):
        CriterioActual(NOMBRES_FEATURES, ConfigCriterio(peso_caida=1.0), np.random.default_rng(0))
    with pytest.raises(ValueError, match="usar_balance"):
        config = ConfigCriterio(peso_balance=1.0, escala_balance_kwh=100.0)
        CriterioActual(NOMBRES_FEATURES, config, np.random.default_rng(0))


def test_desempate_prefiere_menos_peso_nuevo():
    def fila(caida, balance, media):
        return dict(
            peso_caida=caida, peso_balance=balance, n_pueblos=40,
            media_aciertos=media, desvio=2.0, minimo=0.0, maximo=0.0, pct_en_rango=95,
        )

    # Las tres a la misma distancia de 19 (18 y 20) y dentro de la regla.
    resumen = [fila(2.0, 0.0, 20.0), fila(0.5, 1.0, 18.0), fila(1.0, 1.5, 20.0)]
    elegida, cumple = elegir_combinacion(resumen)
    assert cumple and elegida["peso_caida"] == 0.5
    resumen = [fila(1.0, 1.0, 18.0), fila(2.0, 0.0, 20.0), fila(0.0, 2.0, 20.0)]
    elegida, cumple = elegir_combinacion(resumen)
    assert cumple and elegida["peso_balance"] == 0.0


def test_pisar_gamma(tmp_path):
    _escribir_historial(tmp_path)
    visitas = _PARAMETROS["visitas_por_semana"]
    base = DatasetHistorial(tmp_path)
    indices = np.arange(len(base))
    posicion = indices % base._pasos % visitas
    fin_semana = torch.from_numpy(posicion == visitas - 1)

    todo_cero = DatasetHistorial(tmp_path, gamma_entre_semanas=0.0, gamma_dentro_semana=0.0)
    assert (todo_cero.lote(indices).gamma == 0).all()

    solo_entre = DatasetHistorial(tmp_path, gamma_entre_semanas=0.0).lote(indices).gamma
    assert (solo_entre[fin_semana] == 0).all() and (solo_entre[~fin_semana] == 1).all()

    sin_nada = DatasetHistorial(tmp_path)
    assert sin_nada._gamma.dtype == base._gamma.dtype
    assert np.array_equal(sin_nada._gamma, base._gamma)
    for malo in (1.5, True, -0.1, "0"):
        with pytest.raises(ValueError, match="gamma_entre_semanas"):
            DatasetHistorial(tmp_path, gamma_entre_semanas=malo)
        with pytest.raises(ValueError, match="gamma_dentro_semana"):
            DatasetHistorial(tmp_path, gamma_dentro_semana=malo)


def test_registro_sin_inspeccion_a_mano():
    config = ConfiguracionPueblo(
        n_transformadores=2, casas_por_transformador=20, visitas_por_semana=3, semanas_por_anio=12,
        usar_memoria_inspeccion=True, memoria_inspeccion_semanas=26,
    )
    accion = np.array([0, 21, 5, 21, 7, 8, 1, 2, 0, 21, 22, 23])
    hallazgo = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=bool)
    memoria, anios, tasa = registro_sin_inspeccion(accion, hallazgo, 3, config)
    assert memoria.dtype == anios.dtype == tasa.dtype == np.float32

    # Una casa nunca inspeccionada antes: memoria 0 y años 1.
    assert memoria[0] == 0 and anios[0] == 1
    # Casa 0: negativa en la semana 0 y otra vez en el último lugar de la semana 2.
    assert memoria[8] == np.float32(1 - 2 / 26)
    # Casa 21: hallazgo en la semana 1 y otra vez en la 3.
    assert anios[9] == np.float32(min(3 / 12, 1))
    # Zona 0 hasta la semana 2: 7 visitas y 1 hallazgo (el del paso 6).
    assert tasa[6] == np.float32((1 - 1 + 1) / (7 - 1 + 20))
    assert tasa[7] == np.float32((1 - 0 + 1) / (7 - 1 + 20))


_COLUMNAS_ULTIMO_LUGAR = (
    "visitada_esta_semana", "antecedente_positivo", "tasa_hallazgos_zona", "inspeccion_sin_hallazgo_reciente",
    "anios_desde_hallazgo", "inspecciones_previas",
)


@pytest.mark.parametrize(
    "historia, factura_cerrada", [(False, True), (True, True), (True, False)],
)
@pytest.mark.parametrize("truncar", [False, True])
def test_contrafactica_igual_al_simulador(tmp_path, historia, factura_cerrada, truncar):
    parametros = dict(
        _PARAMETROS, usar_historia_casa=historia, usar_cambio_consumo=historia, factura_mes_cerrado=factura_cerrada,
    )
    semillas = _escribir_historial(tmp_path, semillas=(5, 6, 7), parametros=parametros)
    dataset = DatasetHistorial(tmp_path, recompensa="economica", truncar_final=truncar, contrafacticas=True)
    config = Pueblo(**parametros).configuracion
    pasos, visitas_semana, n_casas = config.visitas_por_episodio, config.visitas_por_semana, config.n_casas
    nombres = dataset.nombres_features
    exactas = hallazgo_ultimo = sin_hallazgo_ultimo = 0
    for p, semilla in enumerate(semillas):
        guardado = cargar_pueblo(tmp_path / "entrenamiento" / f"pueblo_{semilla}.npz")
        pueblo = Pueblo(**parametros)
        obs = pueblo.reset(semilla)
        for t, casa in enumerate(guardado["accion"]):
            copia = copy.deepcopy(pueblo)
            obs_no, _, _, _, info_no = copia.step(n_casas)
            siguiente, _, _, _, _ = pueblo.step(int(casa))
            gemela = dataset.transicion_contrafactica(p * pasos + t)
            real = dataset.transicion(p * pasos + t)
            assert gemela.accion == n_casas and gemela.r_simple == 0
            assert gemela.r_economica == pytest.approx(info_no["r_economica"], rel=1e-9, abs=1e-6)
            assert gemela.gamma == real.gamma and gemela.done == real.done
            np.testing.assert_array_equal(gemela.obs.features, obs.features)
            np.testing.assert_array_equal(gemela.obs.disponibles, real.obs.disponibles)
            if t == pasos - 1:
                np.testing.assert_array_equal(gemela.siguiente_obs.features, real.siguiente_obs.features)
                np.testing.assert_array_equal(gemela.siguiente_obs.disponibles, real.siguiente_obs.disponibles)
                assert gemela.siguiente_obs.visitas_restantes == real.siguiente_obs.visitas_restantes
            else:
                np.testing.assert_array_equal(gemela.siguiente_obs.disponibles, obs_no.disponibles)
                assert gemela.siguiente_obs.visitas_restantes == obs_no.visitas_restantes
                ultimo_lugar = t % visitas_semana == visitas_semana - 1
                if ultimo_lugar and guardado["hallazgo"][t]:
                    hallazgo_ultimo += 1
                    for nombre in _COLUMNAS_ULTIMO_LUGAR:
                        if nombre in nombres:
                            columna = nombres.index(nombre)
                            np.testing.assert_array_equal(
                                gemela.siguiente_obs.features[:, columna], obs_no.features[:, columna], err_msg=nombre
                            )
                else:
                    exactas += 1
                    sin_hallazgo_ultimo += ultimo_lugar
                    np.testing.assert_array_equal(gemela.siguiente_obs.features, obs_no.features)
            obs = siguiente
    assert exactas > 0 and hallazgo_ultimo > 0 and sin_hallazgo_ultimo > 0


@pytest.mark.parametrize("recompensa", ["simple", "cobro", "economica"])
def test_contrafacticas_por_defecto_no_cambian_el_lote(tmp_path, recompensa):
    _escribir_historial(tmp_path)
    base = DatasetHistorial(tmp_path, recompensa=recompensa, escala_recompensa=None)
    con = DatasetHistorial(tmp_path, recompensa=recompensa, escala_recompensa=None, contrafacticas=True)
    assert base.contrafacticas is False and con.contrafacticas is True
    assert con.escala_recompensa == base.escala_recompensa
    lote_base = base.muestrear(64, torch.Generator().manual_seed(1))
    lote_con = con.muestrear(64, torch.Generator().manual_seed(1))
    assert lote_base.sig_casas_no is None and lote_base.sig_visitas_no is None and lote_base.recompensa_no is None
    for campo in _CAMPOS_DEL_LOTE:
        assert torch.equal(getattr(lote_base, campo), getattr(lote_con, campo)), campo
    with pytest.raises(ValueError, match="contrafacticas"):
        base.transicion_contrafactica(0)


@pytest.mark.parametrize("recompensa", ["simple", "economica"])
def test_lote_contrafactico_coincide_con_la_transicion(tmp_path, recompensa):
    _escribir_historial(tmp_path)
    dataset = DatasetHistorial(tmp_path, recompensa=recompensa, escala_recompensa=None, contrafacticas=True)
    indices = torch.randint(len(dataset), (64,), generator=torch.Generator().manual_seed(3)).numpy()
    lote = dataset.muestrear(64, torch.Generator().manual_seed(3))
    for fila, i in enumerate(indices):
        gemela = dataset.transicion_contrafactica(int(i))
        np.testing.assert_array_equal(lote.sig_casas_no[fila].numpy(), gemela.siguiente_obs.features)
        assert lote.sig_visitas_no[fila].item() == gemela.siguiente_obs.visitas_restantes
        esperada = 0.0
        if recompensa == "economica":
            esperada = gemela.r_economica * dataset.escala_recompensa
        assert lote.recompensa_no[fila].item() == pytest.approx(esperada, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("recompensa", ["simple", "cobro", "economica"])
def test_recompensa_contrafactica(tmp_path, recompensa):
    parametros = dict(_PARAMETROS, tarifa_kwh=17.0, costo_visita=31.0)
    _escribir_historial(tmp_path, semillas=(5,), parametros=parametros)
    pueblo = cargar_pueblo(tmp_path / "entrenamiento" / "pueblo_5.npz")
    dataset = DatasetHistorial(tmp_path, recompensa=recompensa, escala_recompensa=2.0, contrafacticas=True)
    lote = dataset.lote(np.arange(len(dataset)))
    if recompensa == "economica":
        # −tarifa·pérdida imputada: la económica sin el costo de la visita ni el cobro, por la escala.
        esperada = (pueblo["r_economica"] + 31.0 - 17.0 * pueblo["cobro_kwh"]) * 2.0
        assert (esperada <= 1e-9).all() and (esperada < 0).any()
        np.testing.assert_allclose(lote.recompensa_no.numpy(), esperada, rtol=1e-5, atol=1e-5)
    else:
        assert (lote.recompensa_no == 0).all()


def test_contrafacticas_debe_ser_booleano(tmp_path):
    for valor in (1, "true"):
        with pytest.raises(ValueError, match="contrafacticas"):
            DatasetHistorial(tmp_path, contrafacticas=valor)
