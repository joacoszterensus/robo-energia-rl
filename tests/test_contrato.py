"""Valida los CSV y compara las fotos semanales con las del pueblo en memoria."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from robo_energia.contrato import (
    FECHA_BASE, NOMBRES_FEATURES_CONTRATO, Calendario, exportar_pueblo, leer_exportacion,
)
from robo_energia.historial import CriterioActual, config_criterio_de, parametros_pueblo
from robo_energia.pueblo import Pueblo
from robo_energia.registro import cargar_config

RAIZ = Path(__file__).resolve().parent.parent


class _PoliticaDeterminista(CriterioActual):
    def elegir(self, obs):
        candidatas = np.flatnonzero(obs.disponibles)
        puntajes = self._puntaje(obs.features[candidatas].astype(np.float64))
        return int(candidatas[puntajes.argmax()])


class _GuardarFotos:
    def __init__(self, politica):
        self.politica = politica
        self.fotos = []
        self.visitas = []

    def elegir(self, obs):
        if obs.disponibles.all():
            self.fotos.append(obs.features.copy())
            self.visitas.append([])
        casa = self.politica.elegir(obs)
        self.visitas[-1].append(casa)
        return casa


def test_ida_y_vuelta_con_las_104_fotos_y_visitas_del_pueblo(tmp_path):
    config = cargar_config(RAIZ / "configs" / "historial_produccion.yaml")
    parametros = parametros_pueblo(config, RAIZ)
    parametros.update(n_transformadores=4, casas_por_transformador=15, prevalencia=0.20)
    pueblo = Pueblo(**parametros)
    politica = _PoliticaDeterminista(pueblo.nombres_features, config_criterio_de(config), np.random.default_rng(0))
    registro = _GuardarFotos(politica)
    exportar_pueblo(pueblo, registro, 29, tmp_path)
    datos = leer_exportacion(tmp_path)
    calendario = Calendario("simulador")

    assert pueblo.nombres_features == NOMBRES_FEATURES_CONTRATO
    assert len(registro.fotos) == 104
    assert len(datos.lecturas) == 24 * parametros["n_transformadores"] * parametros["casas_por_transformador"]
    assert len(datos.inspecciones) == 104 * parametros["visitas_por_semana"]
    assert set(datos.inspecciones["resultado"]) == {"positivo", "negativo"}

    enteras = [2, 3, 4, 7, 10, 11, 13]
    continuas = [0, 1, 5, 6, 8, 9, 12]
    for w, (foto, visitas) in enumerate(zip(registro.fotos, registro.visitas)):
        obs = datos.observacion(calendario.inicio_semana(w), calendario=calendario)
        assert obs.features.dtype == np.float32
        np.testing.assert_array_equal(obs.features[:, enteras], foto[:, enteras])
        # Dos épsilon de float32 para reducciones y un margen absoluto para la resta del balance cerca de cero.
        np.testing.assert_allclose(obs.features[:, continuas], foto[:, continuas], rtol=2.4e-7, atol=1e-6)
        assert obs.disponibles.all()
        reconstruidas = []
        for _ in visitas:
            casa = politica.elegir(obs)
            reconstruidas.append(casa)
            obs.disponibles[casa] = False
        assert reconstruidas == visitas


@pytest.fixture
def carpeta(tmp_path):
    tablas = {
        "suministros": "id_suministro,id_transformador\n001,Z\nB,Z\nC,\nD,Otra\n",
        "lecturas": (
            "id_suministro,periodo,kwh_facturado,lectura_estimada,id_medidor\n"
            "001,2023-12,100,false,m1\n001,2024-01,50,1,m1\nB,2024-01,90,,\n"
            "001,2024-02,999,no,m2\nD,2024-01,50,,\n"
        ),
        "macromedicion": "id_transformador,periodo,kwh_entrada\nZ,2024-01,200\nOtra,2024-02,100\n",
        "denuncias": "id_suministro,fecha\n001,2024-01-29\n001,2024-01-30\n001,2024-02-05\nB,2024-02-06\n",
        "inspecciones": (
            "id_suministro,fecha,resultado\n001,2024-01-28,positivo\n"
            "001,2024-02-02,negativo\nB,2024-02-05,positivo\n"
        ),
    }
    for nombre, contenido in tablas.items():
        (tmp_path / f"{nombre}.csv").write_text(contenido, encoding="utf-8")
    return tmp_path


def test_calendario_real_y_corte_de_los_registros(carpeta):
    datos = leer_exportacion(carpeta)
    obs = datos.observacion(date(2024, 2, 5))
    np.testing.assert_allclose(
        obs.features[0],
        [50, 70, 0, 1, 1, 2 / 22, 46, 1, 1, 0.5, 2, 2, 2 / 52, 2],
    )
    np.testing.assert_allclose(obs.features[1], [90, 70, 0, 0, 0, 2 / 22, 46, 1, 0, 1, 0, 0, 1, 0])
    np.testing.assert_allclose(obs.features[2], [0, 0, 0, 0, 0, 1 / 20, 0, 0, 0, 1, 0, 0, 1, 0])
    assert obs.features[3, 7] == 0
    assert obs.disponibles.all()
    assert list(datos.suministros["id_suministro"]) == ["001", "B", "C", "D"]

    semana_siguiente = datos.observacion(date(2024, 2, 12))
    assert semana_siguiente.features[1, 3] == semana_siguiente.features[1, 4] == 1
    assert semana_siguiente.features[0, 8] == np.float32(25 / 26)

    obs_marzo = datos.observacion(date(2024, 3, 4))
    assert obs_marzo.features[3, 7] == 0  # Hay entrada, pero falta la factura de esa zona en febrero.


def test_macromedicion_opcional(carpeta):
    (carpeta / "macromedicion.csv").unlink()
    obs = leer_exportacion(carpeta).observacion(date(2024, 2, 5))
    np.testing.assert_array_equal(obs.features[:, 6:8], 0)


def test_calendario_sintetico_puede_diferir_del_mes_civil():
    calendario = Calendario("simulador")
    assert calendario.mes_abierto(FECHA_BASE + timedelta(weeks=4)) == date(2024, 1, 1)
    assert calendario.mes_abierto(FECHA_BASE + timedelta(weeks=5)) == date(2024, 2, 1)
    assert calendario.mes_abierto(FECHA_BASE + timedelta(weeks=52)) == date(2025, 1, 1)
    with pytest.raises(ValueError, match="anterior a la fecha base"):
        calendario.mes_abierto(date(2023, 12, 25))
    with pytest.raises(ValueError, match="empezar un lunes"):
        calendario.mes_abierto(date(2024, 1, 2))
    with pytest.raises(ValueError, match="fecha base debe ser lunes"):
        Calendario("simulador", date(2024, 1, 2))
    with pytest.raises(ValueError, match="debe ser real o simulador"):
        Calendario("otro")


@pytest.mark.parametrize(("nombre", "contenido", "mensaje"), [
    ("lecturas", None, "Falta la tabla obligatoria lecturas.csv"),
    ("lecturas", "id_suministro,periodo\n", "faltan columnas obligatorias: kwh_facturado"),
    ("suministros", "id_suministro,id_transformador,id_transformador\n", "columnas repetidas"),
    ("suministros", "id_suministro,id_transformador\n", "al menos un suministro"),
    ("suministros", "id_suministro,id_transformador\n,Z\n", "id_suministro está vacío"),
    ("suministros", "id_suministro,id_transformador\n001,Z\n001,Z\n", "registro duplicado"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\nX,2024-01,0\n", "id_suministro desconocido"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-13,0\n", "periodo inválido"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-1,0\n", "periodo inválido"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-01,-1\n", "kwh_facturado debe ser"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-01,inf\n", "kwh_facturado debe ser"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-01,NaN\n", "kwh_facturado debe ser"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-01,cero\n", "kwh_facturado debe ser"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-01\n", "cantidad de campos"),
    ("lecturas", "id_suministro,periodo,kwh_facturado\n001,2024-01,0\n001,2024-01,1\n", "registro duplicado"),
    (
        "lecturas", "id_suministro,periodo,kwh_facturado,lectura_estimada\n001,2024-01,0,quizá\n",
        "lectura_estimada debe ser booleano",
    ),
    ("macromedicion", "id_transformador,periodo,kwh_entrada\nX,2024-01,10\n", "id_transformador desconocido"),
    ("macromedicion", "id_transformador,periodo,kwh_entrada\n,2024-01,10\n", "id_transformador desconocido"),
    ("macromedicion", "id_transformador,periodo,kwh_entrada\nZ,2024-01,-1\n", "kwh_entrada debe ser"),
    ("macromedicion", "id_transformador,periodo,kwh_entrada\nZ,2024-01,0\nZ,2024-01,1\n", "registro duplicado"),
    ("denuncias", "id_suministro,fecha\nX,2024-02-28\n", "id_suministro desconocido"),
    ("denuncias", "id_suministro,fecha\n001,2024-02-30\n", "fecha inválida"),
    ("denuncias", "id_suministro,fecha\n001,2024-02-05\n001,2024-02-05\n", "registro duplicado"),
    ("inspecciones", "id_suministro,fecha,resultado\nX,2024-01-10,negativo\n", "id_suministro desconocido"),
    ("inspecciones", "id_suministro,fecha,resultado\n001,2024-01-10,pendiente\n", "resultado inválido"),
    ("inspecciones", "id_suministro,fecha,resultado\n001,2024-01-32,negativo\n", "fecha inválida"),
    (
        "inspecciones", "id_suministro,fecha,resultado\n001,2024-01-10,negativo\n001,2024-01-10,positivo\n",
        "registro duplicado",
    ),
])
def test_errores_de_validacion(carpeta, nombre, contenido, mensaje):
    ruta = carpeta / f"{nombre}.csv"
    if contenido is None:
        ruta.unlink()
    else:
        ruta.write_text(contenido, encoding="utf-8")
    with pytest.raises(ValueError, match=mensaje) as error:
        leer_exportacion(carpeta)
    assert ruta.name in str(error.value)
