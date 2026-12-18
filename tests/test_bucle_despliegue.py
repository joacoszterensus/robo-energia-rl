"""Propensiones y protocolo del despliegue simulado por rondas."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robo_energia.historial import (
    CriterioActual, DatasetHistorial, config_criterio_de, crear_manifiesto, generar_pueblo, generar_pueblo_con_politica,
    guardar_manifiesto, guardar_pueblo, parametros_pueblo,
)
from robo_energia.pueblo import Pueblo
from robo_energia.registro import cargar_config

RAIZ = Path(__file__).resolve().parents[1]
CONFIG = RAIZ / "configs" / "bucle_despliegue.yaml"


@pytest.fixture(scope="module")
def bucle():
    spec = importlib.util.spec_from_file_location("bucle_despliegue", RAIZ / "scripts" / "bucle_despliegue.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


class PrimeraDisponible:
    def elegir(self, obs):
        return int(np.flatnonzero(obs.disponibles)[0])


def test_propension_de_politica_determinista_con_epsilon(tmp_path):
    pueblo = Pueblo(n_transformadores=1, casas_por_transformador=8, visitas_por_semana=3, semanas_por_anio=16)
    opciones = {"epsilon": 0.5, "semilla_mezcla": 79}
    registro = generar_pueblo_con_politica(pueblo, lambda p, s: PrimeraDisponible(), 13, **opciones)
    n_casas = pueblo.configuracion.n_casas
    esperadas = []
    coincide = []
    for t, casa in enumerate(registro["accion"]):
        pos = t % 3
        usadas = set(registro["accion"][t - pos:t])
        primera = min(set(range(n_casas)) - usadas)
        coincide.append(casa == primera)
        esperadas.append(0.5 / (n_casas - pos) + 0.5 * coincide[-1])
        assert casa not in usadas
    assert any(coincide) and not all(coincide)
    np.testing.assert_array_equal(registro["prob_accion"], esperadas)

    repetido = generar_pueblo_con_politica(pueblo, lambda p, s: PrimeraDisponible(), 13, **opciones)
    guardar_pueblo(tmp_path / "pueblo.npz", registro)
    assert all(registro[k].tobytes() == repetido[k].tobytes() for k in registro)


def test_propension_de_politica_con_distribucion():
    class Distribucion:
        def probabilidades(self, obs):
            pesos = np.arange(1, len(obs.disponibles) + 1) * obs.disponibles
            return pesos / pesos.sum()

        def elegir(self, obs):
            pytest.fail("La política declara su distribución y el sorteo lo hace la mezcla.")

    pueblo = Pueblo(n_transformadores=1, casas_por_transformador=8, visitas_por_semana=3, semanas_por_anio=4)
    registro = generar_pueblo_con_politica(pueblo, lambda p, s: Distribucion(), 13, epsilon=0.25, semilla_mezcla=79)
    pesos = np.arange(1, 9)
    for t, casa in enumerate(registro["accion"]):
        pos = t % 3
        suma = pesos.sum() - pesos[registro["accion"][t - pos:t]].sum()
        assert registro["prob_accion"][t] == pytest.approx(0.75 * pesos[casa] / suma + 0.25 / (8 - pos))


@pytest.mark.parametrize(("variante", "semilla"), [
    ("prod_e005", 1000), ("prod_e000", 1001), ("prod_e020", 1002),
])
def test_historial_del_criterio_conserva_todos_los_bytes(variante, semilla):
    config = cargar_config(RAIZ / "configs" / "historial_produccion.yaml")
    parametros = parametros_pueblo(config, RAIZ, variante)
    config_criterio = config_criterio_de(config, variante)
    episodio = generar_pueblo(parametros, config_criterio, semilla, 7)

    # Reproduce el recorrido previo (criterio directo, con su rng) en la misma
    # máquina. Así se comparan incluso los últimos bits que dependen de libm.
    pueblo = Pueblo(**parametros)
    rng = np.random.default_rng([7, semilla])
    criterio = CriterioActual(pueblo.nombres_features, config_criterio, rng)
    visitada = pueblo.nombres_features.index("visitada_esta_semana")
    obs = pueblo.reset(semilla)
    fotos, filas = [], []
    for t in range(pueblo.configuracion.visitas_por_episodio):
        if t % pueblo.configuracion.visitas_por_semana == 0:
            fotos.append(obs.features.T.copy())
        accion = criterio.elegir(obs)
        obs, _, gamma, done, info = pueblo.step(accion)
        filas.append((accion, info["r_simple"], info["r_economica"], info["cobro_kwh"],
                      gamma, done, criterio.ultima_prob, info["hallazgo"]))
    final = obs.features.T.copy()
    final[visitada] = 0
    fotos.append(final)
    esperado = {
        "fotos": np.stack(fotos, axis=1), "paso": np.arange(len(filas), dtype=np.int16),
        "semilla_pueblo": np.array(semilla, dtype=np.int64),
    }
    columnas = (
        ("accion", np.int16), ("r_simple", np.float32), ("r_economica", np.float64), ("cobro_kwh", np.float64),
        ("gamma", np.float32), ("done", bool), ("prob_accion", np.float64), ("hallazgo", bool),
    )
    for (nombre, dtype), valores in zip(columnas, zip(*filas)):
        esperado[nombre] = np.asarray(valores, dtype=dtype)
    assert episodio.keys() == esperado.keys()
    for nombre, anterior in esperado.items():
        assert episodio[nombre].shape == anterior.shape
        assert episodio[nombre].dtype == anterior.dtype
        assert episodio[nombre].tobytes() == anterior.tobytes()


def test_bucle_chico_de_punta_a_punta(bucle, tmp_path):
    historial = tmp_path / "prod_e005"
    config = cargar_config(RAIZ / "configs" / "historial_produccion.yaml")
    parametros = parametros_pueblo(config, RAIZ, "prod_e005")
    parametros.update(n_transformadores=4, casas_por_transformador=10, semanas_por_anio=8, prevalencia=0.25)
    criterio = config_criterio_de(config, "prod_e005")
    ajuste = [1000, 1001]
    validacion = list(range(1040, 1050))
    manifiesto = crear_manifiesto(
        parametros, criterio, 7, {"entrenamiento": ajuste + validacion, "test": [910000]},
    )
    guardar_manifiesto(historial, manifiesto)
    for s in ajuste:
        guardar_pueblo(historial / "entrenamiento" / f"pueblo_{s}.npz", generar_pueblo(parametros, criterio, s, 7))

    salida, figura = tmp_path / "bucle.csv", tmp_path / "bucle.png"
    corrida = bucle.main([
        "--config", str(CONFIG), "--historial", str(historial), "--rondas", "2", "--pueblos-por-ronda", "2",
        "--pasos", "2", "--semillas", "0", "--dispositivo", "cpu", "--trabajos", "1", "--hilos", "1",
        "--salida", str(salida), "--figura", str(figura), "--raiz-runs", str(tmp_path / "runs"),
    ])
    with salida.open() as archivo:
        datos = csv.DictReader(archivo)
        assert set(datos.fieldnames) == {
            "ronda", "estrategia", "epsilon", "control", "semilla_modelo", "semilla_pueblo", "split", "pueblos_historial",
            "aciertos_pct", "infractores_distintos", "recompensa_economica_total", "cobertura",
            "delta_aciertos_pct_criterio_e0", "delta_aciertos_pct_ronda_0",
            "delta_infractores_distintos_criterio_e0", "delta_infractores_distintos_ronda_0",
            "delta_recompensa_economica_total_criterio_e0", "delta_recompensa_economica_total_ronda_0",
            "delta_cobertura_criterio_e0", "delta_cobertura_ronda_0",
        }
        filas = list(datos)
    assert len(filas) == 3 * 2 * (2 + 2) * 10
    assert {int(f["semilla_pueblo"]) for f in filas} == set(validacion)
    assert {f["split"] for f in filas} == {"validacion"}
    iniciales = {}
    for f in filas:
        ronda = int(f["ronda"])
        clave = (f["estrategia"], f["epsilon"], f["control"], f["semilla_pueblo"])
        if ronda == 0:
            iniciales[clave] = f
        assert 0 <= float(f["cobertura"]) <= 1
        inicial = iniciales[clave]
        assert float(f["delta_aciertos_pct_ronda_0"]) == pytest.approx(
            float(f["aciertos_pct"]) - float(inicial["aciertos_pct"]),
        )
        congelado = f["control"] == "congelado"
        assert int(f["pueblos_historial"]) == (2 if congelado else 2 + 2 * ronda)
        if congelado:
            assert all(f[m] == inicial[m] for m in bucle.METRICAS)

    propio = DatasetHistorial(corrida / "historiales" / "iql_propio_e0_s0")
    assert propio.semillas == [1000, 1001, 2000, 2001, 2002, 2003]
    assert "Primera ronda con menos aciertos" in salida.with_suffix(".md").read_text()
    assert figura.read_bytes().startswith(b"\x89PNG")


def test_bucle_rechaza_evaluar_en_test(bucle, tmp_path, capsys):
    ruta = tmp_path / "bucle.yaml"
    ruta.write_text("split: test\n")
    for args in (["--config", str(CONFIG), "--split", "test"], ["--config", str(ruta)]):
        with pytest.raises(SystemExit, match="2"):
            bucle.main(args)
        assert "solo en validación" in capsys.readouterr().err
