"""Prueba los puntajes con contexto fijo y los dos scripts con checkpoints chicos."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from robo_energia.contrato import NOMBRES_FEATURES_CONTRATO
from robo_energia.datos import Normalizador
from robo_energia.metodos import cargar_modelo, crear_metodo, guardar_modelo
from robo_energia.motivos_red import PuntuadorRed, cargar_modelo_red
from robo_energia.pueblo import NOMBRE_FEATURE_MEMORIA, Observacion

RAIZ = Path(__file__).resolve().parent.parent


def _script(nombre):
    espec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(modulo)
    return modulo


def _guardar(ruta, tipo, params, metodo, normalizador):
    guardar_modelo(
        ruta, nombre=tipo, tipo=tipo, params=params, metodo=metodo, normalizador=normalizador,
        nombres_features=normalizador.nombres, semilla=0, pasos=0,
    )


@pytest.mark.parametrize(("tipo", "pedido", "modo"), [
    ("iql", None, "argmax_q"),
    ("iql", "greedy", "greedy"),
    ("bc", None, "greedy"),
])
def test_puntajes_reales_identicos_a_la_politica(tmp_path, tipo, pedido, modo):
    nombres = ("denuncia_semana", "balance_transformador_kwh", "cambio_consumo_propio", NOMBRE_FEATURE_MEMORIA)
    crudas = np.random.default_rng(8).uniform(0, 5, size=(19, len(nombres))).astype(np.float32)
    tipos = dict(zip(nombres, ("log_z", "z", "identidad", "oculta"), strict=True))
    normalizador = Normalizador.ajustar(crudas, nombres, tipos)
    params = {"dim_oculta": 7}
    if tipo == "iql":
        params["no_inspeccionar"] = True
    ruta = tmp_path / "modelo.pt"
    _guardar(ruta, tipo, params, crear_metodo(tipo, params, len(nombres)), normalizador)
    cargado = cargar_modelo_red(ruta, pedido, nombres)
    assert cargado.modo == modo
    assert cargado.indice_memoria is None
    if tipo == "bc":
        with pytest.raises(ValueError, match="inválido para bc"):
            cargar_modelo_red(ruta, "argmax_q", nombres)
    metodo, _, _ = cargar_modelo(ruta)
    politica = metodo.politica_q() if modo == "argmax_q" else metodo.politica()
    disponibles = np.arange(len(crudas)) % 2 == 0
    normalizadas = normalizador.aplicar(crudas)
    obs = Observacion(crudas, disponibles, 2)
    esperado = politica.puntajes_crudos(Observacion(normalizadas, disponibles, 2))[:len(crudas)]

    resumenes = []
    gancho = cargado.red.resumen.register_forward_hook(lambda _, entradas, salidas: resumenes.append(salidas[1]))
    puntuador = PuntuadorRed(cargado.red, cargado.normalizador, obs)
    np.testing.assert_array_equal(puntuador.puntajes_reales, esperado)
    np.testing.assert_array_equal(puntuador.puntajes(crudas.copy()), esperado)
    contrafactuales = crudas[[3, 0, 3]].copy()
    contrafactuales[0, 0] = 0
    contrafactuales[2, 1] = 13
    calculados = puntuador.puntajes(contrafactuales)
    gancho.remove()
    contexto, = resumenes
    np.testing.assert_array_equal(cargado.puntajes_foto(obs), puntuador.puntajes_reales)
    with torch.no_grad():
        casas = torch.from_numpy(normalizador.aplicar(contrafactuales))[None]
        por_casa = cargado.red.resumen.phi(casas)
        esperado = cargado.red._cabeza(por_casa, contexto)[0].numpy()
    np.testing.assert_array_equal(calculados, esperado)


@pytest.fixture
def checkpoint(tmp_path):
    nombres = NOMBRES_FEATURES_CONTRATO
    normalizador = Normalizador.ajustar(np.zeros((1, len(nombres))), nombres, dict.fromkeys(nombres, "identidad"))
    params = {"dim_oculta": 3}
    metodo = crear_metodo("iql", params, len(nombres))
    denuncia = nombres.index("denuncia_semana")
    memoria = nombres.index(NOMBRE_FEATURE_MEMORIA)
    with torch.no_grad():
        for red, peso in ((metodo.q1, 2), (metodo.pi.red_puntajes, 1)):
            for parametro in red.parameters():
                parametro.zero_()
            red.resumen.phi[0].weight[0, denuncia] = peso
            red.resumen.phi[0].weight[0, memoria] = 20
            red.resumen.phi[2].weight[0, 0] = 1
            red.cabeza[0].weight[0, 0] = 1
            red.cabeza[2].weight[0, 0] = 1
    ruta = tmp_path / "iql_s0.pt"
    _guardar(ruta, "iql", params, metodo, normalizador)
    return ruta


@pytest.mark.parametrize(("args", "puntaje"), [([], 2), (["--modo", "greedy"], 1)])
def test_lista_con_checkpoint_postergando_las_limpias(tmp_path, checkpoint, args, puntaje):
    tablas = {
        "suministros": "id_suministro,id_transformador\nA,Z\nB,Z\nC,Z\n",
        "lecturas": "id_suministro,periodo,kwh_facturado\n",
        "macromedicion": "id_transformador,periodo,kwh_entrada\n",
        "denuncias": "id_suministro,fecha\nA,2024-02-01\nB,2024-02-01\n",
        "inspecciones": "id_suministro,fecha,resultado\nA,2024-02-01,negativo\n",
    }
    for nombre, contenido in tablas.items():
        (tmp_path / f"{nombre}.csv").write_text(contenido, encoding="utf-8")

    lista = _script("lista_semana")
    salida = tmp_path / "lista.csv"
    base = [str(tmp_path), "--semana", "2024-02-05", "--modelo", str(checkpoint), "--salida", str(salida), *args]
    lista.main([*base, "--visitas", "1"])
    with salida.open(encoding="utf-8") as archivo:
        fila, = csv.DictReader(archivo)
    assert fila["id_suministro"] == "B"
    assert float(fila["puntaje"]) == puntaje
    assert fila["motivo"].startswith("Denuncia esta semana")

    lista.main([*base, "--visitas", "3"])
    with salida.open(encoding="utf-8") as archivo:
        assert [fila["id_suministro"] for fila in csv.DictReader(archivo)] == ["B", "C", "A"]


def test_motivos_con_checkpoint_en_validacion(tmp_path, checkpoint):
    script = _script("motivos")
    ruta = tmp_path / "manifiesto.yaml"
    manifiesto = {
        "features": list(NOMBRES_FEATURES_CONTRATO),
        "splits": {"entrenamiento": [1000, 1040], "test": [910000]},
        "fuente_consumos": "sintetica",
        "parametros": {
            "n_transformadores": 2, "casas_por_transformador": 4, "visitas_por_semana": 2, "anios": 1,
            "usar_balance": True, "usar_memoria_inspeccion": True, "usar_cambio_consumo": True,
            "usar_historia_casa": True,
        },
    }
    ruta.write_text(yaml.safe_dump(manifiesto), encoding="utf-8")
    script.main([str(checkpoint), str(ruta), "--salida", str(tmp_path)])

    csv_salida = tmp_path / "motivos_iql_s0_argmax_q_sin_revisita.csv"
    with csv_salida.open(encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    assert len(filas) == 104
    assert {fila["pueblo"] for fila in filas} == {"1040"}
    assert len({fila["semana"] for fila in filas}) == 52
    assert "Fidelidad:" in csv_salida.with_suffix(".md").read_text(encoding="utf-8")


def test_motivos_en_test_exigen_una_corrida_congelada_evaluada_en_test(tmp_path, checkpoint):
    script = _script("motivos")
    ruta = tmp_path / "manifiesto.yaml"
    manifiesto = {
        "features": list(NOMBRES_FEATURES_CONTRATO),
        "splits": {"entrenamiento": [1000, 1040], "test": [910000]},
        "fuente_consumos": "sintetica",
        "parametros": {
            "n_transformadores": 2, "casas_por_transformador": 4, "visitas_por_semana": 2, "anios": 1,
            "usar_balance": True, "usar_memoria_inspeccion": True, "usar_cambio_consumo": True,
            "usar_historia_casa": True,
        },
    }
    ruta.write_text(yaml.safe_dump(manifiesto), encoding="utf-8")
    corrida = tmp_path / "corrida"
    (corrida / "modelos").mkdir(parents=True)
    modelo = corrida / "modelos" / checkpoint.name
    modelo.write_bytes(checkpoint.read_bytes())
    argumentos = [str(modelo), str(ruta), "--salida", str(tmp_path), "--split", "test"]

    with pytest.raises(SystemExit):  # sin config de la corrida
        script.main(argumentos)
    (corrida / "config.yaml").write_text(
        yaml.safe_dump({"congelada": False, "evaluacion": {"split": "validacion"}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        script.main(argumentos)
    (corrida / "config.yaml").write_text(
        yaml.safe_dump({"congelada": True, "evaluacion": {"split": "test"}}), encoding="utf-8")
    script.main(argumentos)

    csv_salida = tmp_path / "motivos_test_iql_s0_argmax_q_sin_revisita.csv"
    with csv_salida.open(encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    assert {fila["pueblo"] for fila in filas} == {"910000"} and len(filas) == 104
    assert "Pueblos de test: 910000" in csv_salida.with_suffix(".md").read_text(encoding="utf-8")
