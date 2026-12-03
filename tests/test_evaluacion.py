import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robo_energia.evaluacion import (
    SEMILLA_AZAR, correr_episodio, es_visita_de_memoria_sin_antecedente, evaluar_politicas, politicas_de_modelo, pueblos_de_test,
    referencias, resumir,
)
from robo_energia.historial import DatasetHistorial, cargar_pueblo
from robo_energia.juguete import PuebloJuguete
from robo_energia.metodos.comun import entrenar
from robo_energia.metodos.fabrica import crear_metodo
from robo_energia.normalizacion import DatasetNormalizado, Normalizador, TIPOS_PUEBLO
from robo_energia.interfaces import Observacion
from robo_energia.pueblo import PoliticaAzar, Pueblo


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


def test_metricas_economicas_y_tramos_a_mano():
    visitas = [
        # semana, casa visitada, casas que robaban al abrir la semana
        (1, 3, [1, 0, 0, 0]),
        (2, 3, [1, 0, 1, 0]),
        (3, 0, [1, 1, 1, 0]),
        (3, 3, [1, 1, 1, 0]),
        (4, 0, [1, 1, 1, 0]),
        (5, 1, [0, 1, 1, 0]),
        (6, 0, [1, 1, 1, 0]),
    ]
    obs = Observacion(np.zeros((4, 0), np.float32), np.ones(4, bool), 1)

    class PuebloFalso:
        nombres_features = ()
        configuracion = SimpleNamespace(tarifa_kwh=10.0, costo_visita=3.0)

        def reset(self, seed):
            self.paso = 0
            return obs

        def step(self, casa):
            semana, esperada, verdad = visitas[self.paso]
            assert casa == esperada
            hallazgo = bool(verdad[casa])
            cierres = {1: {1: [2, 3], 2: [-1, 4]}, 6: {3: [3, 1]}}
            cobros = {2: 2, 5: 8, 6: 4}
            r_simple = 1.0 if hallazgo else -0.1
            info = {
                "semana": semana, "verdad": np.array(verdad, dtype=bool),
                "hallazgo": hallazgo, "casa": casa, "r_simple": r_simple,
                "cobro_kwh": cobros.get(self.paso, 0),
                "balances_cerrados_kwh": cierres.get(self.paso, {}),
            }
            self.paso += 1
            return obs, r_simple, 1.0, self.paso == len(visitas), info

    acciones = iter(casa for _, casa, _ in visitas)
    metricas, _ = correr_episodio(PuebloFalso(), 0, lambda p, s: SimpleNamespace(elegir=lambda o: next(acciones)))
    assert metricas["hallazgos"] == 4  # uno repite el tramo inicial
    assert metricas["semanas_hasta_encontrar"] == pytest.approx((2 + 2 + 0) / 3)
    assert metricas["semanas_hasta_encontrar_nuevos"] == 1  # la casa 0 vuelve a robar en la semana 6
    assert metricas["pct_tramos_encontrados"] == 75  # la casa 2 queda sin encontrar
    assert metricas["semanas_hasta_encontrar_censurada"] == pytest.approx((2 + 2 + 0 + 104) / 4)
    assert metricas["cobro_kwh_total"] == 14
    assert metricas["perdida_kwh_total"] == 12
    assert metricas["energia_no_recuperada_kwh"] == -2
    assert metricas["ingreso_cobro_ars"] == 140
    assert metricas["costo_visitas_ars"] == 21
    assert metricas["resultado_inspecciones_ars"] == 119


def test_metricas_con_y_sin_diagnosticos_del_pueblo(mundo):
    _, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)
    refs = referencias(manifiesto)
    pueblo = crear()
    for semilla in semillas:
        azar, pasos = correr_episodio(pueblo, semilla, refs["azar"])
        pueblo.reset(semilla)
        balances = {}
        for paso in pasos:
            _, _, _, _, info = pueblo.step(paso["accion"])
            balances.update(info["balances_cerrados_kwh"])
        assert set(balances) == set(range(1, 25))
        assert azar["perdida_kwh_total"] == pytest.approx(np.sum(list(balances.values())))
        assert azar["recompensa_economica_total"] == pytest.approx(
            azar["resultado_inspecciones_ars"] - pueblo.configuracion.tarifa_kwh * azar["perdida_kwh_total"]
        )
        oraculo, _ = correr_episodio(pueblo, semilla, refs["oraculo"])
        # Acá el freno dura más que el episodio, así que cada hallazgo es de un tramo distinto.
        assert oraculo["hallazgos"] > azar["hallazgos"]
        assert oraculo["pct_tramos_encontrados"] > azar["pct_tramos_encontrados"]


def test_metricas_con_diagnosticos_ausentes():
    def azar(pueblo, semilla):
        return PoliticaAzar(np.random.default_rng(semilla))

    juguete = PuebloJuguete(semanas=1)
    v0 = Pueblo(n_transformadores=1, casas_por_transformador=10, prevalencia=0.2, semanas_por_anio=1)
    metricas_juguete, _ = correr_episodio(juguete, 0, azar)
    metricas_v0, _ = correr_episodio(v0, 0, azar)
    for clave in ("cobro_kwh_total", "perdida_kwh_total", "energia_no_recuperada_kwh",
                  "ingreso_cobro_ars", "resultado_inspecciones_ars"):
        assert math.isnan(metricas_juguete[clave]) and math.isnan(metricas_v0[clave])
    for clave in ("costo_visitas_ars", "semanas_hasta_encontrar", "semanas_hasta_encontrar_nuevos",
                  "pct_tramos_encontrados"):
        assert math.isnan(metricas_juguete[clave])
    assert metricas_v0["costo_visitas_ars"] == v0.configuracion.costo_visita * metricas_v0["visitas"]
    assert math.isfinite(metricas_v0["pct_tramos_encontrados"])
    assert math.isnan(metricas_v0["semanas_hasta_encontrar_nuevos"])


def test_resumir_ic95_de_student_y_demoras_indefinidas():
    filas = [
        dict(politica="bc", semilla_modelo=semilla, semilla_pueblo=pueblo,
             aciertos_pct=2 * semilla, semanas_hasta_encontrar=demora)
        for semilla, demoras in enumerate(((1, 3), (np.nan, 4), (5, 7)))
        for pueblo, demora in enumerate(demoras)
    ]
    filas.append(dict(politica="ref", semilla_pueblo=0, aciertos_pct=10, semanas_hasta_encontrar=5))
    modelo, referencia = resumir(filas)
    margen = 4.3026527297 * 2 / math.sqrt(3)  # t(0,975; 2) × s / √n
    assert modelo["aciertos_pct_ic95"] == pytest.approx(margen)
    assert modelo["aciertos_pct_desvio_semillas"] == pytest.approx(math.sqrt(8 / 3))
    assert modelo["semanas_hasta_encontrar_media"] == 4  # medias por semilla: 2, 4 y 6
    assert modelo["semanas_hasta_encontrar_ic95"] == pytest.approx(margen)
    assert math.isnan(modelo["semanas_hasta_encontrar_nuevos_media"])
    assert math.isnan(referencia["aciertos_pct_ic95"])
    assert math.isnan(referencia["semanas_hasta_encontrar_ic95"])


def test_politicas_sin_revisita_se_suman_sin_cambiar_los_nombres_actuales(mundo):
    carpeta, manifiesto = mundo
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(carpeta, "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, TIPOS_PUEBLO)
    metodo = crear_metodo("iql", {}, len(nombres))
    modos = ["greedy", "muestreada"]
    base = politicas_de_modelo("iql", "iql", metodo, norm, 0, modos)
    indice = nombres.index("inspeccion_sin_hallazgo_reciente")
    con_regla = politicas_de_modelo("iql", "iql", metodo, norm, 0, modos, indice_memoria=indice)
    assert list(con_regla)[: len(base)] == list(base)
    assert set(con_regla) - set(base) == {f"{n}_sin_revisita" for n in base}
    crear, semillas = pueblos_de_test(manifiesto)
    metricas, _ = evaluar_politicas(crear, semillas[:1], con_regla, {"semilla_modelo": 0})
    assert {f["politica"] for f in metricas} == set(con_regla)
