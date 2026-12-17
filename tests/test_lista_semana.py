"""Prueba el corte de fechas, los pesos y el desempate de la lista semanal."""

import csv
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from robo_energia.contrato import NOMBRES_FEATURES_CONTRATO
from robo_energia.historial import ConfigCriterio
from robo_energia.metodos.clasificador import PoliticaTopK
from robo_energia.motivos import SIN_MOTIVO
from robo_energia.pueblo import Observacion

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("lista_semana", RAIZ / "scripts" / "lista_semana.py")
lista = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(lista)


@pytest.fixture
def carpeta(tmp_path):
    tablas = {
        "suministros": "id_suministro,id_transformador\nB,Z\nA,Z\n001,Z\nC,Z\nD,Q\n",
        "lecturas": "id_suministro,periodo,kwh_facturado\nD,2023-12,100\nD,2024-01,50\nD,2024-02,1000\n",
        "macromedicion": "id_transformador,periodo,kwh_entrada\nQ,2024-01,100\n",
        "denuncias": "id_suministro,fecha\nA,2024-02-01\n001,2024-02-05\nB,2024-02-06\n",
        "inspecciones": (
            "id_suministro,fecha,resultado\nC,2024-01-15,positivo\nC,2024-02-01,negativo\n"
            "B,2024-02-05,positivo\n"
        ),
    }
    for nombre, contenido in tablas.items():
        (tmp_path / f"{nombre}.csv").write_text(contenido, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(("visitas", "esperadas"), [
    ([], ["A", "001", "D"]),
    (["--visitas", "8"], ["A", "001", "D", "B", "C"]),
    (["--visitas", "1"], ["A"]),
])
def test_lista_ordenada_con_pesos_de_produccion(carpeta, visitas, esperadas):
    ruta = carpeta / "lista_semana.csv"
    lista.main([str(carpeta), "--semana", "2024-02-05", "--salida", str(ruta), *visitas])
    with ruta.open(encoding="utf-8") as archivo:
        lector = csv.DictReader(archivo)
        filas = list(lector)
    assert lector.fieldnames == ["semana", "orden", "id_suministro", "id_transformador", "puntaje", "motivo"]
    assert [fila["id_suministro"] for fila in filas] == esperadas
    assert [int(fila["orden"]) for fila in filas] == list(range(1, len(esperadas) + 1))
    assert all(fila["semana"] == "2024-02-05" for fila in filas)
    if len(filas) == 5:
        assert all(fila["motivo"] == SIN_MOTIVO for fila in filas)
    else:
        assert filas[0]["motivo"].startswith("Denuncia esta semana")
    assert float(filas[0]["puntaje"]) == pytest.approx(2 + 0.1 * (2 / 22) / 0.05)
    if len(filas) >= 3:
        assert filas[0]["puntaje"] == filas[1]["puntaje"]
        assert filas[2]["id_transformador"] == "Q"
        assert float(filas[2]["puntaje"]) == pytest.approx(0.1 + 0.5 * 0.5 + 0.5 * 43 / 200)


def test_criterio_ordena_solo_las_disponibles():
    criterio = lista.CriterioPorPuntaje(NOMBRES_FEATURES_CONTRATO, ConfigCriterio(), np.random.default_rng(0))
    obs = Observacion(np.zeros((4, 14), dtype=np.float32), np.array([False, True, False, True]), 2)
    obs.features[0, 3] = 1
    casas, _ = criterio.ordenar(obs)
    np.testing.assert_array_equal(casas, [1, 3])
    assert criterio.elegir(obs) == 1


def test_lista_rechaza_una_semana_que_no_arranca_en_lunes(carpeta, capsys):
    with pytest.raises(SystemExit, match="2"):
        lista.main([str(carpeta), "--semana", "2024-02-06"])
    assert "debe empezar un lunes" in capsys.readouterr().err


@pytest.mark.parametrize("diccionario", [True, False])
def test_lista_con_topk_entrenado(carpeta, diccionario):
    x = np.zeros((4, len(NOMBRES_FEATURES_CONTRATO)), dtype=np.float32)
    factura = NOMBRES_FEATURES_CONTRATO.index("consumo_facturado_kwh")
    x[:, factura] = [0, 10, 45, 50]
    politica = PoliticaTopK(LogisticRegression().fit(x, [0, 0, 1, 1]))
    modelo = carpeta / "logistica_s0.joblib"
    joblib.dump({"prob": politica} if diccionario else politica, modelo)
    ruta = carpeta / "lista_modelo.csv"

    lista.main([
        str(carpeta), "--semana", "2024-02-05", "--visitas", "1",
        "--modelo", str(modelo), "--salida", str(ruta),
    ])

    with ruta.open(encoding="utf-8") as archivo:
        fila, = csv.DictReader(archivo)
    assert fila["id_suministro"] == "D"
    assert float(fila["puntaje"]) == pytest.approx(politica.puntajes(x[-1:])[0])
    assert "Factura: 1,00 del promedio de su transformador" in fila["motivo"]
