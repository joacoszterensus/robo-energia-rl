import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from robo_energia import historial
from robo_energia.evaluacion import correr_episodio, pueblos_de_test, referencias
from robo_energia.historial import cargar_pueblo, crear_pueblo
from robo_energia.registro import cargar_config

_PARAMETROS = dict(
    n_transformadores=1, casas_por_transformador=2, visitas_por_semana=1, semanas_por_anio=12, anios=2,
)
_RAIZ = Path(__file__).resolve().parents[1]
_ESPEC = importlib.util.spec_from_file_location("generar_historial", _RAIZ / "scripts" / "generar_historial.py")
generador = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(generador)


@pytest.fixture
def series_ecd(tmp_path, monkeypatch):
    hogares, mensual, series = [], [], {}
    meses = [*range(201901, 201913), *range(202001, 202011)]
    for grupo, ids in {"entrenamiento": range(101, 105), "test": range(201, 205), "chico": (301,)}.items():
        series[grupo] = {}
        for id_hogar in ids:
            identificador = f"{id_hogar:04d}"
            hogares.append(dict(id=identificador, grupo=grupo, tarifa="TCB", departamento="Salto"))
            kwh = np.arange(len(meses), dtype=float) + id_hogar
            kwh[1] = 0
            series[grupo][id_hogar] = kwh
            for mes, valor in zip(meses, kwh):
                mensual.append(dict(
                    id=identificador, mes=mes, kwh=valor, n_registros=1, n_ceros=int(valor == 0), n_outliers=0,
                ))
    carpeta = tmp_path / "ecd_uy"
    carpeta.mkdir()
    # Los parquets pueden venir desordenados por ID y mes.
    pd.DataFrame(hogares[::-1]).to_parquet(carpeta / "hogares.parquet", index=False)
    pd.DataFrame(mensual[::-1]).to_parquet(carpeta / "consumo_mensual.parquet", index=False)
    monkeypatch.setattr(historial, "RUTA_ECD_UY", carpeta)
    return series


def test_sorteo_reproducible_sin_reposicion_y_meses_ciclicos(series_ecd):
    pueblo = crear_pueblo(_PARAMETROS, "entrenamiento", fuente_consumos="ecd_uy")
    pueblo.reset(0)
    consumo = pueblo._consumo_base.copy()
    hogares = consumo[0].astype(int)
    assert len(set(hogares)) == 2
    columnas = []
    for id_hogar in hogares:
        columnas.append(series_ecd["entrenamiento"][id_hogar])
    serie = np.column_stack(columnas)
    np.testing.assert_array_equal(consumo[:22], serie)
    np.testing.assert_array_equal(consumo[22:], serie[:2])
    np.testing.assert_array_equal(consumo[1], 0)
    np.testing.assert_allclose(pueblo._consumo_tipico, serie.mean(axis=0))

    pueblo.reset(1)
    assert not np.array_equal(pueblo._consumo_base, consumo)
    pueblo.reset(0)
    np.testing.assert_array_equal(pueblo._consumo_base, consumo)
    otro = crear_pueblo(_PARAMETROS, "entrenamiento", fuente_consumos="ecd_uy")
    assert otro._consumos_hogares is pueblo._consumos_hogares
    otro.reset(0)
    np.testing.assert_array_equal(otro._consumo_base, consumo)


def test_grupo_con_pocos_hogares_da_error(series_ecd):
    with pytest.raises(ValueError, match="necesita 2 hogares y el grupo solo tiene 1"):
        crear_pueblo(_PARAMETROS, "chico", fuente_consumos="ecd_uy")


def test_factura_fija_descuenta_del_consumo_real_y_conserva_ceros(series_ecd):
    pueblo = crear_pueblo(dict(_PARAMETROS, prevalencia=0.5), "entrenamiento", fuente_consumos="ecd_uy")
    obs = pueblo.reset(0)
    verdad = pueblo.verdad_oraculo()
    assert verdad.sum() == 1
    esperado = pueblo._consumo_base[0] * np.where(verdad, 0.65, 1)
    np.testing.assert_allclose(obs.features[:, 0], esperado)
    np.testing.assert_allclose(pueblo._robo_previo_kwh, 0.35 * pueblo._consumo_tipico)
    obs, *_ = pueblo.step(int(np.flatnonzero(~verdad)[0]))
    np.testing.assert_array_equal(obs.features[:, 0], 0)


def test_hogares_reales_no_mueven_los_otros_sorteos(series_ecd):
    parametros = dict(_PARAMETROS, prevalencia=0.5, usar_balance=True, cobro_retroactivo=True)
    real = crear_pueblo(parametros, "entrenamiento", fuente_consumos="ecd_uy")
    sintetico = crear_pueblo(parametros)
    denuncia = real.nombres_features.index("denuncia_semana")
    np.testing.assert_array_equal(real.reset(3).features[:, denuncia], sintetico.reset(3).features[:, denuncia])
    np.testing.assert_array_equal(real.verdad_oraculo(), sintetico.verdad_oraculo())
    np.testing.assert_array_equal(real._ruido_estandar, sintetico._ruido_estandar)
    np.testing.assert_array_equal(real._meses_previos, sintetico._meses_previos)


def test_historial_y_evaluacion_usan_grupos_disjuntos(series_ecd, tmp_path, monkeypatch):
    config = cargar_config(_RAIZ / "configs" / "historial.yaml")
    base = tmp_path / "pueblo.yaml"
    base.write_text(yaml.safe_dump({"pueblo": dict(_PARAMETROS, prevalencia=0.0)}), encoding="utf-8")
    config["pueblo_base"] = str(base)
    config["semillas"]["entrenamiento"] = dict(inicio=5, n=1)
    config["semillas"]["test"] = dict(inicio=99, n=1)
    ruta_config = tmp_path / "historial.yaml"
    ruta_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    destino = tmp_path / "historial"
    monkeypatch.setattr(generador, "RAIZ", tmp_path)
    monkeypatch.setattr(generador, "DESTINO", destino)
    # Los trabajadores comparten el parche que apunta a los parquets de prueba.
    monkeypatch.setattr(generador, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(
        sys, "argv", ["generar_historial.py", "--config", str(ruta_config), "--variantes", "e005_ecd", "e005_ecd_recetas"],
    )
    generador.main()

    for variante in ("e005_ecd", "e005_ecd_recetas"):
        carpeta = destino / variante
        manifiesto = cargar_config(carpeta / "manifiesto.yaml")
        assert manifiesto["fuente_consumos"] == "ecd_uy"
        assert manifiesto["grupo_hogares"] == {"entrenamiento": "entrenamiento", "test": "test"}
        assert ("cambio_consumo_propio" in manifiesto["features"]) == (variante == "e005_ecd_recetas")
        pueblos = {}
        conjuntos = {}
        for split, semillas in manifiesto["splits"].items():
            semilla, = semillas
            pueblos[split] = cargar_pueblo(carpeta / split / f"pueblo_{semilla}.npz")
            conjuntos[split] = set(pueblos[split]["fotos"][0, 0])
            assert conjuntos[split] <= series_ecd[split].keys()
        assert conjuntos["entrenamiento"].isdisjoint(conjuntos["test"])

        crear, semillas = pueblos_de_test(manifiesto)
        semilla, = semillas
        arrays = pueblos["test"]
        pueblo = crear()
        np.testing.assert_array_equal(pueblo.reset(semilla).features[:, 0], arrays["fotos"][0, 0])
        _, pasos = correr_episodio(pueblo, semilla, referencias(manifiesto)["criterio"])
        acciones = []
        for paso in pasos:
            acciones.append(paso["accion"])
        assert acciones == arrays["accion"].tolist()
        crear_anterior, _ = pueblos_de_test(dict(manifiesto, grupo_hogares="test"))
        np.testing.assert_array_equal(crear_anterior().reset(semilla).features, pueblo.reset(semilla).features)
