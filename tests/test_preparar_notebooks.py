import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robo_energia.evaluacion import pueblos_de_test, referencias
from robo_energia.historial import DatasetHistorial

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("preparar_notebooks", RAIZ / "scripts" / "preparar_notebooks.py")
modulo = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(modulo)


@pytest.fixture
def historial(tmp_path, escribir_historial):
    """Historial chico (2 pueblos de entrenamiento y 1 de test) y su manifiesto."""
    manifiesto = escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    return tmp_path / "hist", manifiesto


def _contar_visita_por_visita(dataset, n_pueblos=None):
    """Visitas y hallazgos por (memoria alta, antecedente), recorriendo cada visita."""
    pueblos = dataset._accion.shape[0] if n_pueblos is None else n_pueblos
    columna_memoria = dataset.nombres_features.index("inspeccion_sin_hallazgo_reciente")
    columna_antecedente = dataset.nombres_features.index("antecedente_positivo")
    visitas = {}
    hallazgos = {}
    for pueblo in range(pueblos):
        for paso in range(dataset._accion.shape[1]):
            semana = paso // dataset._visitas_semana
            casa = dataset._accion[pueblo, paso]
            memoria_alta = bool(dataset._fotos[pueblo, semana, casa, columna_memoria] > 0.5)
            antecedente = bool(dataset._fotos[pueblo, semana, casa, columna_antecedente] > 0)
            celda = (memoria_alta, antecedente)
            visitas[celda] = visitas.get(celda, 0) + 1
            hallazgos[celda] = hallazgos.get(celda, 0) + int(dataset._r_simple[pueblo, paso] > 0)
    return visitas, hallazgos


def _sumar(filas, clave):
    total = 0
    for fila in filas:
        total += fila[clave]
    return total


def test_fila_senales_deja_en_nan_lo_que_no_se_mide():
    fila = modulo.fila_senales("honestas", tasa_denuncia_pct=5.0)
    assert fila["grupo"] == "honestas"
    assert fila["tasa_denuncia_pct"] == 5.0
    assert np.isnan(fila["tasa_acierto_visita_pct"])


def test_las_recetas_escriben_un_ano_de_cada_serie(tmp_path, monkeypatch):
    monkeypatch.setattr(modulo, "RESULTADOS", tmp_path)
    (ruta,) = modulo.preparar_recetas()
    datos = pd.read_csv(ruta)
    assert list(datos.columns) == ["mes", "real_kwh", "h1_kwh", "h2_kwh", "h3_kwh", "h4_kwh"]
    assert datos["mes"].tolist() == list(range(1, 13))
    assert (datos["real_kwh"] > 0).all()
    assert (datos["h1_kwh"] < datos["real_kwh"]).all()  # h1 factura una fracción fija


def test_los_consumos_comparan_dos_muestras_del_mismo_tamano(tmp_path, monkeypatch):
    # ECD-UY no está en el repo: se reemplaza por consumos mensuales al azar (5.000 hogares × 22 meses).
    rng = np.random.default_rng(0)
    falsos = {"entrenamiento": rng.uniform(50, 500, (2500, 22)), "test": rng.uniform(50, 500, (2500, 22))}
    monkeypatch.setattr(modulo, "cargar_consumos", lambda carpeta: falsos)
    monkeypatch.setattr(modulo, "RESULTADOS", tmp_path)
    muestra, estacionalidad = modulo.preparar_consumos()
    datos = pd.read_csv(muestra)
    assert datos["fuente"].value_counts().to_dict() == {"sintetico": 2000, "ecd_uy": 2000}
    assert datos.loc[datos["fuente"] == "ecd_uy", "hogar"].is_unique  # sorteo sin reposición
    meses = pd.read_csv(estacionalidad)
    assert meses["mes_calendario"].tolist() == list(range(1, 13))


def test_el_hueco_coincide_con_contar_visita_por_visita(historial):
    carpeta, _ = historial
    dataset = DatasetHistorial(carpeta, split="entrenamiento")
    filas = modulo.contar_celdas_hueco("e005", dataset)
    esperadas, hallazgos = _contar_visita_por_visita(dataset)
    assert len(filas) == 4
    for fila in filas:
        celda = (fila["memoria_alta"], fila["antecedente"])
        assert fila["visitas"] == esperadas.get(celda, 0)
        assert fila["hallazgos"] == hallazgos.get(celda, 0)
    assert _sumar(filas, "visitas") == dataset._accion.size
    assert _sumar(filas, "poblacion_pct") == pytest.approx(100.0)


def test_el_hueco_puede_limitarse_a_los_primeros_pueblos(historial):
    carpeta, _ = historial
    dataset = DatasetHistorial(carpeta, split="entrenamiento")
    filas = modulo.contar_celdas_hueco("e005_ajuste", dataset, n_pueblos=1)
    esperadas, _ = _contar_visita_por_visita(dataset, n_pueblos=1)
    for fila in filas:
        assert fila["visitas"] == esperadas.get((fila["memoria_alta"], fila["antecedente"]), 0)
    assert _sumar(filas, "visitas") == dataset._pasos


def test_reproducir_el_criterio_mide_las_visitas_del_historial(historial):
    carpeta, manifiesto = historial
    dataset = DatasetHistorial(carpeta, split="entrenamiento")
    fila = modulo.reproducir_criterio("e005", dataset)
    assert fila["visitas_totales"] == dataset._accion.size
    assert fila["epsilon"] == manifiesto["criterio"]["epsilon"]
    assert 0 <= fila["pct_elegida_azar"] <= 100
    assert 0 <= fila["pct_con_denuncia"] <= 100
    assert 0 <= fila["casas_nunca_visitadas_pct_media"] <= 100


def test_reproducir_el_criterio_falla_si_el_historial_no_coincide(historial):
    carpeta, _ = historial
    dataset = DatasetHistorial(carpeta, split="entrenamiento")
    dataset._accion[0, 0] = (dataset._accion[0, 0] + 1) % dataset._n_casas
    with pytest.raises(RuntimeError, match="Desfase"):
        modulo.reproducir_criterio("e005", dataset)


def test_jugar_una_referencia_da_la_curva_de_ladrones_por_semana(historial):
    _, manifiesto = historial
    crear, semillas = pueblos_de_test(manifiesto)
    fabricas = referencias(manifiesto)
    curvas, pct_hueco = modulo.jugar_referencia(fabricas["oraculo"], crear, semillas, manifiesto["visitas_por_semana"])
    assert curvas.shape == (len(semillas), manifiesto["semanas"])
    assert 0 <= pct_hueco <= 100
    repetidas, _ = modulo.jugar_referencia(fabricas["oraculo"], crear, semillas, manifiesto["visitas_por_semana"])
    np.testing.assert_array_equal(curvas, repetidas)


def test_medir_senales_cuenta_todas_las_casas_cada_semana(historial):
    _, manifiesto = historial
    crear, semillas = pueblos_de_test(manifiesto)
    fabricas = referencias(manifiesto)
    ladrones, honestas, con_denuncia, con_antecedente = modulo.medir_senales(
        fabricas["criterio"], crear, semillas, manifiesto["visitas_por_semana"]
    )
    assert ladrones["total"] + honestas["total"] == len(semillas) * manifiesto["semanas"] * manifiesto["n_casas"]
    assert ladrones["denunciadas"] <= ladrones["total"]
    assert honestas["denunciadas"] <= honestas["total"]
    assert con_denuncia["hallazgos"] <= con_denuncia["visitas"]
    assert con_antecedente["hallazgos"] <= con_antecedente["visitas"]
    assert con_denuncia["visitas"] > 0


def test_las_referencias_escriben_senales_dinamica_y_bucle(historial, tmp_path, monkeypatch):
    carpeta, manifiesto = historial
    monkeypatch.setattr(modulo, "CARPETA_HISTORIAL", carpeta.parent)
    monkeypatch.setattr(modulo, "RESULTADOS", tmp_path / "salida")
    carpeta.rename(carpeta.parent / "e005")
    senales, dinamica, bucle = modulo.preparar_referencias()
    assert pd.read_csv(senales)["grupo"].tolist() == [
        "ladrones", "honestas", "visita_con_denuncia", "visita_con_antecedente",
    ]
    assert len(pd.read_csv(dinamica)) == 4 * manifiesto["semanas"]  # azar, criterio, criterio_e0 y oráculo
    assert len(pd.read_csv(bucle)) == 4 + len(modulo.BUCLE_CLASIFICADORES)


def test_los_historiales_escriben_visitas_y_hueco(historial, tmp_path, monkeypatch):
    carpeta, _ = historial
    raiz_historiales = tmp_path / "historiales"
    for variante in modulo.VARIANTES:
        (raiz_historiales / variante).parent.mkdir(exist_ok=True)
    carpeta.rename(raiz_historiales / "e000")
    monkeypatch.setattr(modulo, "VARIANTES", ("e000",))
    monkeypatch.setattr(modulo, "CARPETA_HISTORIAL", raiz_historiales)
    monkeypatch.setattr(modulo, "RESULTADOS", tmp_path / "salida")
    visitas, hueco = modulo.preparar_historiales()
    assert pd.read_csv(visitas)["variante"].tolist() == ["e000"]
    assert len(pd.read_csv(hueco)) == 4
