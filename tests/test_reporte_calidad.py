"""El reporte mide problemas conocidos de facturación, denuncias e inspecciones."""

import csv
import importlib.util
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("reporte_calidad", RAIZ / "scripts" / "reporte_calidad.py")
reporte = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(reporte)


@pytest.mark.parametrize("con_negativas", [False, True])
def test_reporte_con_problemas_conocidos(tmp_path, con_negativas):
    tablas = {
        "suministros": "id_suministro,id_transformador\na,z1\nb,z2\nc,\nd,z2\n",
        "lecturas": (
            "id_suministro,periodo,kwh_facturado,lectura_estimada,id_medidor\n"
            "a,2024-01,0,true,m1\na,2024-02,0,false,\na,2024-03,0,true,m2\n"
            "b,2024-01,0,,n1\nb,2024-03,0,0,n1\nb,2024-04,0,0,n1\nc,2024-02,45,,\n"
        ),
        "macromedicion": "id_transformador,periodo,kwh_entrada\nz1,2024-01,100\nz2,2024-03,50\n",
        "denuncias": "id_suministro,fecha\na,2024-01-02\na,2024-01-03\nb,2024-01-18\n",
        "inspecciones": "id_suministro,fecha,resultado\na,2024-01-05,positivo\n",
    }
    if con_negativas:
        tablas["inspecciones"] += "b,2024-01-16,negativo\n"
    for nombre, contenido in tablas.items():
        (tmp_path / f"{nombre}.csv").write_text(contenido, encoding="utf-8")

    salida = tmp_path / "salida"
    reporte.main([str(tmp_path), "--salida", str(salida)])
    with (salida / "reporte_calidad.csv").open(encoding="utf-8") as archivo:
        valores = {(fila["metrica"], fila["periodo"]): fila["valor"] for fila in csv.DictReader(archivo)}

    assert valores["lecturas_con_estimacion_informada", ""] == "5"
    assert float(valores["lecturas_estimadas_pct", ""]) == 40
    assert valores["suministros_mes_en_cero", ""] == "6"
    assert valores["suministros_con_3_meses_seguidos_en_cero", ""] == "1"
    assert valores["cambios_de_medidor", ""] == "1"
    assert valores["suministros_con_cambio_de_medidor", ""] == "1"
    assert valores["suministros_sin_lecturas", ""] == "1"
    assert valores["suministros_sin_transformador", ""] == "1"
    assert float(valores["cobertura_macromedicion_pct", ""]) == 25
    assert float(valores["cobertura_macromedicion_pct", "2024-01"]) == 50
    assert float(valores["cobertura_macromedicion_pct", "2024-02"]) == 0
    assert [
        float(valores["denuncias_por_mil_suministros", lunes])
        for lunes in ("2024-01-01", "2024-01-08", "2024-01-15")
    ] == [500, 0, 250]
    assert valores["inspecciones_positivas", "2024-01"] == "1"
    assert valores["inspecciones", "2024-02"] == "0"
    assert valores["acierto_pct", "2024-02"] == ""

    markdown = (salida / "reporte_calidad.md").read_text(encoding="utf-8")
    assert "## Por semana" in markdown
    assert "## Por mes" in markdown
    if con_negativas:
        assert valores["hay_inspecciones_negativas", ""] == "sí"
        assert valores["inspecciones", "2024-01"] == "2"
        assert float(valores["acierto_pct", "2024-01"]) == 50
        assert "No se puede estimar el acierto" not in markdown
    else:
        assert valores["hay_inspecciones_negativas", ""] == "no"
        assert valores["inspecciones", "2024-01"] == "1"
        assert valores["acierto_pct", "2024-01"] == ""
        assert "**Sin inspecciones negativas registradas. No se puede estimar el acierto.**" in markdown
