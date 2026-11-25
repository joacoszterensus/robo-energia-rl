import math

import numpy as np
import pytest
import torch

from robo_energia.evaluacion import (
    SEMILLA_AZAR, correr_episodio, es_visita_de_memoria_sin_antecedente, evaluar_politicas, politicas_de_modelo, pueblos_de_test,
    referencias, resumir,
)
from robo_energia.historial import DatasetHistorial, cargar_pueblo
from robo_energia.metodos.comun import entrenar
from robo_energia.metodos.fabrica import crear_metodo
from robo_energia.normalizacion import DatasetNormalizado, Normalizador, TIPOS_PUEBLO
from robo_energia.interfaces import Observacion
from robo_energia.pueblo import PoliticaAzar


@pytest.fixture
def mundo(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path, entrenamiento=(5, 6), test=(99, 100))
    return tmp_path, manifiesto


def test_episodio_termina_y_metricas_consistentes(mundo):
    _, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)
    assert manifiesto["parametros"]["recompensa"] == "economica"
    azar = referencias(manifiesto)["azar"]
    pueblo = crear()
    metricas, pasos = correr_episodio(pueblo, semillas[0], azar)
    visitas_por_episodio = pueblo.configuracion.visitas_por_episodio
    assert metricas["visitas"] == visitas_por_episodio == len(pasos)
    assert metricas["aciertos_pct"] == pytest.approx(100 * metricas["hallazgos"] / metricas["visitas"])
    assert metricas["infractores_distintos"] <= metricas["hallazgos"]
    assert metricas["casas_distintas"] <= metricas["visitas"]
    h, v = metricas["hallazgos"], metricas["visitas"]
    assert metricas["recompensa_total"] == pytest.approx(h * 1.0 - (v - h) * 0.1)

    # Pueblo paralelo con la misma política: retorno simple a mano con los γ de cada paso.
    paralelo = crear()
    obs = paralelo.reset(semillas[0])
    politica = PoliticaAzar(np.random.default_rng([SEMILLA_AZAR, semillas[0]]))
    retorno, descuento, done, r_dev = 0.0, 1.0, False, []
    while not done:
        obs, r, gamma, done, info = paralelo.step(politica.elegir(obs))
        retorno += descuento * info["r_simple"]
        descuento *= gamma
        r_dev.append(r)
    assert metricas["retorno"] == pytest.approx(retorno)
    # El `r` devuelto es el económico: si se hubiera usado, el retorno no coincidiría.
    assert not math.isclose(sum(r_dev), metricas["recompensa_total"], rel_tol=1e-3)


def test_criterio_reproduce_el_historial_de_test(mundo):
    carpeta, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)
    criterio = referencias(manifiesto)["criterio"]
    pueblo = crear()
    for semilla in semillas:
        arrays = cargar_pueblo(carpeta / "test" / f"pueblo_{semilla}.npz")
        metricas, pasos = correr_episodio(pueblo, semilla, criterio)
        assert metricas["hallazgos"] == arrays["hallazgo"].sum()
        assert [p["accion"] for p in pasos] == arrays["accion"].tolist()


def test_oraculo_supera_al_azar_y_azar_es_reproducible(mundo):
    _, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)
    refs = {k: (v, None) for k, v in referencias(manifiesto).items()}
    m1, _ = evaluar_politicas(crear, semillas, refs)
    m2, _ = evaluar_politicas(crear, semillas, refs)
    claves = [k for k in m1[0] if k not in ("segundos", "valor_inicial_v", "valor_inicial_q")]
    for a, b in zip(m1, m2):
        assert {k: a[k] for k in claves} == {k: b[k] for k in claves}
    media = {n: np.mean([f["aciertos_pct"] for f in m1 if f["politica"] == n]) for n in refs}
    assert media["oraculo"] > media["azar"]


@pytest.mark.parametrize("tipo", ["bc", "iql", "dqn"])
def test_valores_e2(mundo, tipo):
    carpeta, manifiesto = mundo
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(carpeta, "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, TIPOS_PUEBLO)
    torch.manual_seed(0)
    metodo = crear_metodo(tipo, {}, len(nombres))
    entrenar(metodo, DatasetNormalizado(ds, norm), 2, 8, torch.Generator().manual_seed(0))
    politicas = politicas_de_modelo(tipo, tipo, metodo, norm, 0, ["greedy", "muestreada"])
    assert sorted(politicas) == sorted({
        "bc": ["bc_greedy", "bc_muestreada"],
        "iql": ["iql_greedy", "iql_muestreada", "iql_argmax_q"],
        "dqn": ["dqn_greedy"],
    }[tipo])
    crear, semillas = pueblos_de_test(manifiesto)
    metricas, valores = evaluar_politicas(crear, semillas[:1], politicas, {"semilla_modelo": 0})
    assert len(valores) == 72 * len(politicas)
    assert all(f["semilla_modelo"] == 0 for f in metricas)
    for nombre in politicas:
        filas = [v for v in valores if v["politica"] == nombre]
        fila_metricas = next(m for m in metricas if m["politica"] == nombre)
        assert len(filas) == 72
        assert filas[0]["retorno_real_desde_t"] == pytest.approx(fila_metricas["retorno"])
        for t, f in enumerate(filas[:-1]):
            assert f["retorno_real_desde_t"] == pytest.approx(
                f["r_simple"] + f["gamma"] * filas[t + 1]["retorno_real_desde_t"]
            )
        assert filas[-1]["retorno_real_desde_t"] == pytest.approx(filas[-1]["r_simple"])
        if tipo == "bc":
            assert all(math.isnan(f["v"]) and math.isnan(f["q"]) for f in filas)
        elif tipo == "iql":
            assert all(np.isfinite(f["v"]) and np.isfinite(f["q"]) for f in filas)
            assert fila_metricas["valor_inicial_v"] == filas[0]["v"]
        else:
            assert all(math.isnan(f["v"]) and np.isfinite(f["q"]) for f in filas)


def test_resumir():
    filas = []
    for semilla_modelo, base in ((0, 10.0), (1, 20.0)):
        for pueblo, extra in ((7, 0.0), (8, 4.0)):
            filas.append({
                "politica": "x", "semilla_modelo": semilla_modelo, "semilla_pueblo": pueblo,
                "aciertos_pct": base + extra, "retorno": 1.0, "infractores_distintos": 2.0,
                "recompensa_economica_total": 0.0,
            })
    filas.append({
        "politica": "ref", "semilla_pueblo": 7, "aciertos_pct": 5.0, "retorno": 0.0,
        "infractores_distintos": 1.0, "recompensa_economica_total": 0.0,
    })
    filas.append({**filas[-1], "semilla_pueblo": 8, "aciertos_pct": 9.0})
    por_nombre = {r["politica"]: r for r in resumir(filas)}
    x = por_nombre["x"]
    assert (x["n_semillas"], x["n_pueblos"]) == (2, 2)
    assert x["aciertos_pct_media"] == pytest.approx(17.0)
    assert x["aciertos_pct_desvio_semillas"] == pytest.approx(5.0)  # medias por semilla 12 y 22
    assert x["aciertos_pct_desvio_pueblos"] == pytest.approx(2.0)  # medias por pueblo 15 y 19
    ref = por_nombre["ref"]
    assert ref["n_semillas"] == 1 and ref["aciertos_pct_media"] == pytest.approx(7.0)
    assert ref["aciertos_pct_desvio_semillas"] == 0.0
    assert ref["aciertos_pct_desvio_pueblos"] == pytest.approx(2.0)


def test_fraccion_de_visitas_memoria_sin_antecedente(mundo):
    nombres = ("antecedente_positivo", "inspeccion_sin_hallazgo_reciente")
    features = np.array([[0, 0.9], [1, 0.9], [0, 0.4], [0, 0.0]], np.float32)
    obs = Observacion(features, np.ones(4, bool), 1)
    assert [es_visita_de_memoria_sin_antecedente(obs, i, nombres) for i in range(4)] == [True, False, False, False]

    _, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)

    class SiempreLaMisma:
        def elegir(self, obs):
            return int(np.flatnonzero(obs.disponibles)[0])

    pueblo = crear()
    metricas, pasos = correr_episodio(pueblo, semillas[0], lambda p, s: SiempreLaMisma())
    # Recalculo a mano con un pueblo paralelo.
    paralelo = crear()
    obs, esperado, done = paralelo.reset(semillas[0]), 0, False
    while not done:
        casa = int(np.flatnonzero(obs.disponibles)[0])
        esperado += es_visita_de_memoria_sin_antecedente(obs, casa, paralelo.nombres_features)
        obs, _, _, done, _ = paralelo.step(casa)
    assert metricas["frac_visitas_memoria_sin_antecedente"] == pytest.approx(esperado / 72)
