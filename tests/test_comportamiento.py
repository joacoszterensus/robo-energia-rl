import numpy as np
import pytest

import pandas as pd

from robo_energia.analisis import neto_semanal
from robo_energia.evaluacion import PoliticaConRegistro, evaluar_comportamiento
from robo_energia.evaluacion import correr_episodio, pueblos_de_test, referencias
from robo_energia.pueblo import Observacion


@pytest.fixture
def mundo(tmp_path, escribir_historial):
    return escribir_historial(tmp_path, test=(99, 100))


def test_envoltorio_respeta_elecciones_y_registra_features_crudas(mundo):
    crear, semillas = pueblos_de_test(mundo)
    semilla = semillas[0]
    fabrica = referencias(mundo)["criterio"]
    pueblo = crear()
    obs = pueblo.reset(semilla)
    original = fabrica(pueblo, semilla)
    envuelta = PoliticaConRegistro(fabrica(pueblo, semilla), pueblo.nombres_features)

    terminado = False
    while not terminado:
        casa = envuelta.elegir(obs)
        assert casa == original.elegir(obs)
        fila = envuelta.visitas[-1]
        assert fila["casa"] == casa
        for i, nombre in enumerate(pueblo.nombres_features):
            assert fila[nombre] == obs.features[casa, i]
            assert fila[f"poblacion_{nombre}"] == pytest.approx(
                obs.features[obs.disponibles, i].mean(dtype=np.float64)
            )
        obs, _, _, terminado, _ = pueblo.step(casa)


def test_evaluar_registra_una_fila_por_visita_y_reinicia_revisitas(mundo):
    class PrimeraDisponible:
        def elegir(self, obs):
            return int(np.flatnonzero(obs.disponibles)[0])

    def fabrica(pueblo, semilla):
        return PrimeraDisponible()

    crear, semillas = pueblos_de_test(mundo)
    filas = evaluar_comportamiento(crear, semillas, {"primera": fabrica}, semilla_modelo=3)
    config = crear().configuracion
    assert len(filas) == len(semillas) * config.visitas_por_episodio
    for semilla in semillas:
        episodio = [f for f in filas if f["semilla_pueblo"] == semilla]
        _, pasos = correr_episodio(crear(), semilla, fabrica)
        assert len(episodio) == len(pasos)
        assert [f["casa"] for f in episodio] == [p["accion"] for p in pasos]
        assert [f["hallazgo"] for f in episodio] == [p["r_simple"] > 0 for p in pasos]
        assert [f["paso"] for f in episodio] == list(range(len(pasos)))
        assert all(f["politica"] == "primera" and f["semilla_modelo"] == 3 for f in episodio)
        assert [f["visitas_previas"] for f in episodio] == [
            p // config.visitas_por_semana for p in range(len(pasos))
        ]
        assert [f["revisita"] for f in episodio] == [p >= config.visitas_por_semana for p in range(len(pasos))]


def test_derivadas_usan_casas_disponibles_y_mediciones_definidas():
    nombres = (
        "consumo_facturado_kwh", "consumo_facturado_promedio_transformador_kwh", "denuncia_semana",
        "antecedente_positivo", "inspeccion_sin_hallazgo_reciente", "balance_transformador_kwh",
        "balance_disponible", "cambio_consumo_propio",
    )
    obs = Observacion(
        np.array([[20, 10, 1, 0, 0.6, 0, 0, 1], [0, 0, 0, 0, 0.5, 5, 1, 3],
                  [30, 10, 0, 1, 1, 7, 1, 5], [10, 10, 1, 1, 1, 9, 1, 7]], dtype=np.float32),
        np.array([True, True, True, False]), 1,
    )

    class PrimeraCasa:
        def elegir(self, obs):
            return 0

    politica = PoliticaConRegistro(PrimeraCasa(), nombres)
    politica.elegir(obs)
    fila = politica.visitas[0]
    assert fila["factura_relativa_zona"] == 2
    assert fila["poblacion_factura_relativa_zona"] == 2.5
    assert fila["denuncia"] is True
    assert fila["antecedente"] is False
    assert fila["memoria_sin_antecedente"] is True
    assert fila["poblacion_memoria_sin_antecedente"] == pytest.approx(1 / 3)
    assert np.isnan(fila["balance"])
    assert fila["poblacion_balance"] == 6
    assert fila["cambio_consumo_propio"] == 1
    assert fila["poblacion_cambio_consumo_propio"] == 3


def test_neto_semanal_acumula_la_recompensa_economica_del_episodio(mundo):
    crear, semillas = pueblos_de_test(mundo)
    fabrica = referencias(mundo)["criterio"]
    filas = pd.DataFrame(evaluar_comportamiento(crear, semillas, {"criterio": fabrica}))
    config = crear().configuracion
    semanas = config.visitas_por_episodio // config.visitas_por_semana
    assert sorted(filas["semana"].unique()) == list(range(1, semanas + 1))

    resumen = neto_semanal(filas)
    assert len(resumen) == semanas
    totales = []
    for semilla in semillas:
        metricas, _ = correr_episodio(crear(), semilla, fabrica)
        totales.append(metricas["recompensa_economica_total"])
    assert np.isfinite(totales).all()
    ultimo = resumen.loc[resumen["semana"] == semanas, "neto_acumulado_ars_media"].item()
    assert ultimo == pytest.approx(np.mean(totales))
