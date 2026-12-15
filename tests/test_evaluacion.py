import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy.stats import t

from conftest import tipos_de
from robo_energia.datos import DatasetNormalizado, Normalizador
from robo_energia.evaluacion import (
    correr_episodio, diferencia_pareada, es_visita_de_memoria_sin_antecedente,
    evaluar_comportamiento, evaluar_politicas, fabrica_de_pueblos, media_por_pueblo, nombre_muestreada, politicas_de_modelo,
    pueblos_de_test, referencias, resumir, sin_estimador, PoliticaConRegistro, SEMILLA_AZAR,
)
from robo_energia import evaluacion
from robo_energia.historial import cargar_pueblo, splits_efectivos, ConfigCriterio, CriterioActual, DatasetHistorial
from robo_energia.juguete import PuebloJuguete
from robo_energia.metodos import crear_metodo
from robo_energia.metodos.comun import entrenar
from robo_energia.pueblo import Observacion, PoliticaAzar, Pueblo, no_inspeccionar

RAIZ = Path(__file__).resolve().parent.parent


def _columna(filas, clave):
    """Los valores de `clave` de cada fila."""
    valores = []
    for fila in filas:
        valores.append(fila[clave])
    return valores


def _donde(filas, clave, valor):
    """Las filas cuyo `clave` vale `valor`."""
    elegidas = []
    for fila in filas:
        if fila[clave] == valor:
            elegidas.append(fila)
    return elegidas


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
    assert metricas["inspecciones"] == metricas["visitas"]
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
        assert _columna(pasos, "accion") == arrays["accion"].tolist()


def test_referencias_incluye_criterio_e0_con_los_pesos_del_manifiesto(mundo):
    _, manifiesto = mundo
    fabricas = referencias(manifiesto)
    assert list(fabricas) == ["azar", "criterio", "criterio_e0", "oraculo"]
    pueblo = fabrica_de_pueblos(manifiesto, "test")()
    pueblo.reset(99)
    con_azar = fabricas["criterio"](pueblo, 99).config
    sin_azar = fabricas["criterio_e0"](pueblo, 99).config
    assert con_azar.epsilon == manifiesto["criterio"]["epsilon"] > 0
    assert sin_azar.epsilon == 0
    assert replace(con_azar, epsilon=0.0) == sin_azar  # los demás pesos son los del manifiesto


def test_evaluar_dos_veces_el_mismo_modelo_da_las_mismas_metricas(mundo):
    carpeta, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)
    dataset = DatasetHistorial(carpeta, "entrenamiento")
    normalizador = Normalizador.ajustar(dataset.matriz_features(), dataset.nombres_features, tipos_de(dataset.nombres_features))
    metodo = crear_metodo("iql", {}, dataset.n_features)
    capa_final = metodo.pi.red_puntajes.cabeza[2]
    torch.nn.init.zeros_(capa_final.weight)  # π da el mismo puntaje a todas las casas: todo empata
    torch.nn.init.zeros_(capa_final.bias)
    politicas = politicas_de_modelo("iql", "iql", metodo, normalizador, 0, ["greedy"])
    resultados = []
    for repeticion in range(2):
        metricas, _ = evaluar_politicas(crear, semillas, politicas)
        for fila in metricas:
            del fila["segundos"]
        resultados.append(metricas)
    assert resultados[0] == resultados[1]


def test_criterio_reproduce_el_historial_de_validacion(mundo):
    carpeta, manifiesto = mundo
    crear = fabrica_de_pueblos(manifiesto, "validacion")
    semillas = splits_efectivos(manifiesto)["validacion"]
    assert semillas == [6]
    criterio = referencias(manifiesto)["criterio"]
    pueblo = crear()
    for semilla in semillas:
        arrays = cargar_pueblo(carpeta / "entrenamiento" / f"pueblo_{semilla}.npz")
        metricas, pasos = correr_episodio(pueblo, semilla, criterio)
        assert metricas["hallazgos"] == arrays["hallazgo"].sum()
        assert _columna(pasos, "accion") == arrays["accion"].tolist()


def test_fabrica_de_pueblos_usa_el_grupo_de_hogares_del_split(monkeypatch):
    usados = []

    def falso(parametros, grupo_hogares=None, fuente_consumos="sintetica"):
        usados.append(grupo_hogares)

    monkeypatch.setattr(evaluacion, "crear_pueblo", falso)
    manifiesto = {
        "parametros": {}, "fuente_consumos": "ecd_uy", "grupo_hogares": {"entrenamiento": "A", "test": "B"},
    }
    fabrica_de_pueblos(manifiesto, "validacion")()
    fabrica_de_pueblos(manifiesto, "entrenamiento")()
    fabrica_de_pueblos(manifiesto, "test")()
    assert usados == ["A", "A", "B"]


def test_oraculo_supera_al_azar_y_azar_es_reproducible(mundo):
    _, manifiesto = mundo
    crear, semillas = pueblos_de_test(manifiesto)
    refs = {}
    for nombre, fabrica in referencias(manifiesto).items():
        refs[nombre] = (fabrica, None)
    m1, _ = evaluar_politicas(crear, semillas, refs)
    m2, _ = evaluar_politicas(crear, semillas, refs)
    claves = []
    for clave in m1[0]:
        if clave not in ("segundos", "valor_inicial_v", "valor_inicial_q"):
            claves.append(clave)
    for a, b in zip(m1, m2):
        primera, segunda = {}, {}
        for clave in claves:
            primera[clave], segunda[clave] = a[clave], b[clave]
        assert primera == segunda
    media = {}
    for nombre in refs:
        media[nombre] = np.mean(_columna(_donde(m1, "politica", nombre), "aciertos_pct"))
    assert media["oraculo"] > media["azar"]


@pytest.mark.parametrize("tipo", ["bc", "iql", "dqn"])
def test_valores_e2(mundo, tipo):
    carpeta, manifiesto = mundo
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(carpeta, "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, tipos_de(nombres))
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
    for fila in metricas:
        assert fila["semilla_modelo"] == 0
    for nombre in politicas:
        filas = _donde(valores, "politica", nombre)
        fila_metricas = _donde(metricas, "politica", nombre)[0]
        assert len(filas) == 72
        assert filas[0]["retorno_real_desde_t"] == pytest.approx(fila_metricas["retorno"])
        for paso, f in enumerate(filas[:-1]):
            assert f["retorno_real_desde_t"] == pytest.approx(
                f["r_simple"] + f["gamma"] * filas[paso + 1]["retorno_real_desde_t"]
            )
        assert filas[-1]["retorno_real_desde_t"] == pytest.approx(filas[-1]["r_simple"])
        if tipo == "bc":
            for f in filas:
                assert math.isnan(f["v"]) and math.isnan(f["q"])
        elif tipo == "iql":
            for f in filas:
                assert np.isfinite(f["v"]) and np.isfinite(f["q"])
            assert fila_metricas["valor_inicial_v"] == filas[0]["v"]
        else:
            for f in filas:
                assert math.isnan(f["v"]) and np.isfinite(f["q"])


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
    por_nombre = {}
    for fila in resumir(filas):
        por_nombre[fila["politica"]] = fila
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
    es_trampa = []
    for casa in range(4):
        es_trampa.append(es_visita_de_memoria_sin_antecedente(obs, casa, nombres))
    assert es_trampa == [True, False, False, False]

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

    casas_a_visitar = []
    for _, casa, _ in visitas:
        casas_a_visitar.append(casa)
    acciones = iter(casas_a_visitar)
    metricas, _ = correr_episodio(PuebloFalso(), 0, lambda p, s: SimpleNamespace(elegir=lambda o: next(acciones)))
    assert metricas["hallazgos"] == 4  # uno repite el tramo inicial
    assert metricas["semanas_hasta_encontrar"] == pytest.approx((2 + 2 + 0) / 3)
    assert metricas["semanas_hasta_encontrar_nuevos"] == 1  # la casa 0 vuelve a robar en la semana 6
    assert metricas["pct_tramos_encontrados"] == 75  # la casa 2 queda sin encontrar
    assert metricas["pct_tramos_terminados_solos"] == 0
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
        for clave in ("prevalencia_media_pct", "prevalencia_final_pct", "robo_kwh_total"):
            assert math.isfinite(azar[clave]) and math.isfinite(oraculo[clave])
        assert oraculo["prevalencia_final_pct"] <= azar["prevalencia_final_pct"]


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
    for clave in ("prevalencia_media_pct", "prevalencia_final_pct", "robo_kwh_total"):
        assert math.isnan(metricas_juguete[clave])
        assert math.isfinite(metricas_v0[clave])
    for clave in ("pct_visitas_denunciadas", "denuncias_por_mil_semana", "pct_denuncias_con_robo",
                  "pct_hallazgos_conexion_directa"):
        assert math.isnan(metricas_juguete[clave])


def test_metricas_de_prevalencia_son_las_del_resumen_del_pueblo():
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, semanas_por_anio=12,
        tasa_entrada_ladrones=0.05, tasa_salida_ladrones=0.05,
    )
    metricas, _ = correr_episodio(
        pueblo, 3, lambda pueblo, semilla: PoliticaAzar(np.random.default_rng(semilla))
    )
    resumen = pueblo.resumen_robo()
    for clave in ("prevalencia_media_pct", "prevalencia_final_pct", "robo_kwh_total"):
        assert metricas[clave] == resumen[clave]


def test_resumir_ic95_de_student_y_demoras_indefinidas():
    filas = []
    for semilla, demoras in enumerate(((1, 3), (np.nan, 4), (5, 7))):
        for pueblo, demora in enumerate(demoras):
            filas.append(dict(
                politica="bc", semilla_modelo=semilla, semilla_pueblo=pueblo,
                aciertos_pct=2 * semilla, semanas_hasta_encontrar=demora,
            ))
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
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, tipos_de(nombres))
    metodo = crear_metodo("iql", {}, len(nombres))
    modos = ["greedy", "muestreada"]
    base = politicas_de_modelo("iql", "iql", metodo, norm, 0, modos)
    indice = nombres.index("inspeccion_sin_hallazgo_reciente")
    con_regla = politicas_de_modelo("iql", "iql", metodo, norm, 0, modos, indice_memoria=indice)
    assert list(con_regla)[: len(base)] == list(base)
    nuevas = set()
    for nombre in base:
        nuevas.add(f"{nombre}_sin_revisita")
    assert set(con_regla) - set(base) == nuevas
    crear, semillas = pueblos_de_test(manifiesto)
    metricas, _ = evaluar_politicas(crear, semillas[:1], con_regla, {"semilla_modelo": 0})
    assert set(_columna(metricas, "politica")) == set(con_regla)


def _metricas():
    # 3 pueblos × 2 semillas de modelo para "a"; las referencias tienen una sola fila por pueblo.
    filas = []
    for pueblo, (m0, m1, b) in {10: (10.0, 14.0, 8.0), 11: (20.0, 22.0, 15.0), 12: (6.0, 10.0, 9.0)}.items():
        filas += [
            {"politica": "a", "semilla_modelo": 0, "semilla_pueblo": pueblo, "aciertos_pct": m0},
            {"politica": "a", "semilla_modelo": 1, "semilla_pueblo": pueblo, "aciertos_pct": m1},
            {"politica": "b", "semilla_pueblo": pueblo, "aciertos_pct": b},
        ]
    return filas


@pytest.mark.parametrize("como", [list, pd.DataFrame])
def test_diferencia_pareada_contra_cuenta_a_mano(como):
    # Medias de a por pueblo: 12, 21, 8; b: 8, 15, 9 ⇒ d = 4, 6, −1.
    resultado = diferencia_pareada(como(_metricas()), "a", "b", "aciertos_pct")
    d = np.array([4.0, 6.0, -1.0])
    assert resultado["n_pueblos"] == 3
    assert resultado["media"] == pytest.approx(3.0)
    assert resultado["desvio"] == pytest.approx(np.sqrt(((d - 3) ** 2).sum() / 2))
    assert resultado["ic95"] == pytest.approx(4.302652729911275 * resultado["desvio"] / np.sqrt(3))
    assert resultado["ic95"] == pytest.approx(t.ppf(0.975, 2) * resultado["desvio"] / np.sqrt(3))


def test_diferencia_pareada_solo_usa_pueblos_comunes():
    filas = []
    for fila in _metricas():
        if not (fila["politica"] == "b" and fila["semilla_pueblo"] == 12):
            filas.append(fila)
    resultado = diferencia_pareada(filas, "a", "b", "aciertos_pct")
    assert resultado["n_pueblos"] == 2
    assert resultado["media"] == pytest.approx(5.0)


def test_diferencia_pareada_sin_pueblos_comunes_falla_claro():
    filas = [
        {"politica": "a", "semilla_pueblo": 1, "aciertos_pct": 1.0},
        {"politica": "b", "semilla_pueblo": 2, "aciertos_pct": 2.0},
    ]
    with pytest.raises(ValueError, match="No hay pueblos comunes"):
        diferencia_pareada(filas, "a", "b", "aciertos_pct")


def test_media_por_pueblo_ignora_nan():
    filas = [
        {"politica": "a", "semilla_modelo": 0, "semilla_pueblo": 1, "x": 2.0},
        {"politica": "a", "semilla_modelo": 1, "semilla_pueblo": 1, "x": float("nan")},
    ]
    assert media_por_pueblo(filas, "a", "x") == {1: 2.0}


@pytest.fixture
def historial_test(tmp_path, escribir_historial):
    return escribir_historial(tmp_path, test=(99, 100))


def test_envoltorio_respeta_elecciones_y_registra_features_crudas(historial_test):
    crear, semillas = pueblos_de_test(historial_test)
    semilla = semillas[0]
    fabrica = referencias(historial_test)["criterio"]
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


def test_evaluar_registra_una_fila_por_visita_y_reinicia_revisitas(historial_test):
    class PrimeraDisponible:
        def elegir(self, obs):
            return int(np.flatnonzero(obs.disponibles)[0])

    def fabrica(pueblo, semilla):
        return PrimeraDisponible()

    crear, semillas = pueblos_de_test(historial_test)
    filas = evaluar_comportamiento(crear, semillas, {"primera": fabrica}, semilla_modelo=3)
    config = crear().configuracion
    assert len(filas) == len(semillas) * config.visitas_por_episodio
    for semilla in semillas:
        episodio = _donde(filas, "semilla_pueblo", semilla)
        _, pasos = correr_episodio(crear(), semilla, fabrica)
        assert len(episodio) == len(pasos)
        hallazgos, previas, revisitas = [], [], []
        for paso in range(len(pasos)):
            hallazgos.append(pasos[paso]["r_simple"] > 0)
            previas.append(paso // config.visitas_por_semana)
            revisitas.append(paso >= config.visitas_por_semana)
        assert _columna(episodio, "casa") == _columna(pasos, "accion")
        assert _columna(episodio, "hallazgo") == hallazgos
        assert _columna(episodio, "paso") == list(range(len(pasos)))
        for fila in episodio:
            assert fila["politica"] == "primera" and fila["semilla_modelo"] == 3
        assert _columna(episodio, "visitas_previas") == previas
        assert _columna(episodio, "revisita") == revisitas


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


def test_sin_estimador_agrega_none_a_cada_fabrica():
    fabrica = object()

    assert sin_estimador({"azar": fabrica}) == {"azar": (fabrica, None)}


def _azar(pueblo, semilla):
    return PoliticaAzar(np.random.default_rng(semilla))


def test_metricas_de_denuncias_con_denuncia_perfecta():
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, prevalencia=0.5, semanas_por_anio=12,
        prob_denuncia_con_robo=1.0, prob_denuncia_sin_robo=0.0,
    )
    metricas, _ = correr_episodio(pueblo, 0, _azar)
    assert metricas["pct_denuncias_con_robo"] == 100
    assert metricas["pct_visitas_denunciadas"] == pytest.approx(metricas["aciertos_pct"])
    assert metricas["denuncias_por_mil_semana"] == pytest.approx(10 * metricas["prevalencia_media_pct"])


@pytest.mark.parametrize("fraccion", [1.0, 0.0])
def test_hallazgos_de_conexion_directa(fraccion):
    pueblo = Pueblo(
        n_transformadores=2, casas_por_transformador=10, prevalencia=0.5, semanas_por_anio=12,
        robo_por_casa=True, fraccion_conexion_directa=fraccion,
    )
    metricas, _ = correr_episodio(pueblo, 0, _azar)
    assert metricas["pct_hallazgos_conexion_directa"] == 100 * fraccion
    sin = Pueblo(n_transformadores=2, casas_por_transformador=10, prevalencia=0.5, semanas_por_anio=12)
    metricas, _ = correr_episodio(sin, 0, _azar)
    assert math.isnan(metricas["pct_hallazgos_conexion_directa"])


def test_resumir_por_paso_y_elegir_corte():
    valores = {1: 10.0, 2: 14.7, 3: 15.0}
    filas = []
    for paso, acierto in valores.items():
        for semilla in (0, 1):
            filas.append({
                "politica": "iql_greedy", "paso": paso, "semilla_modelo": semilla, "semilla_pueblo": 6,
                "aciertos_pct": acierto,
            })
    curva = evaluacion.resumir_por_paso(filas)
    pasos = []
    for fila in curva:
        pasos.append(fila["paso"])
    assert pasos == [1, 2, 3]
    assert curva[1]["aciertos_pct_media"] == pytest.approx(14.7)

    elegido = evaluacion.elegir_corte(curva, "aciertos_pct", 0.5)
    assert len(elegido) == 1
    assert elegido[0]["paso_elegido"] == 2 and elegido[0]["paso_maximo"] == 3 and elegido[0]["n_cortes"] == 3
    assert evaluacion.elegir_corte(curva, "aciertos_pct", 0.0)[0]["paso_elegido"] == 3

    con_nan = []
    for fila in curva:
        con_nan.append(dict(fila))
    con_nan[2]["aciertos_pct_media"] = float("nan")
    assert evaluacion.elegir_corte(con_nan, "aciertos_pct", 0.0)[0]["paso_elegido"] == 2
    with pytest.raises(ValueError, match="métrica"):
        evaluacion.elegir_corte(curva, "retorno", 0.5)


@pytest.mark.parametrize("metrica, valores, tolerancia", [
    ("recompensa_total", {1: -30.0, 2: -11.0, 3: -10.0}, 1.7),
    ("recompensa_economica_total", {1: -5.0e6, 2: -3.05e6, 3: -3.0e6}, 1.0e5),
])
def test_elegir_corte_por_recompensa(metrica, valores, tolerancia):
    curva = []
    for paso, valor in valores.items():
        curva.append({"politica": "iql_no_argmax_q_sin_revisita", "paso": paso, f"{metrica}_media": valor})
    elegido = evaluacion.elegir_corte(curva, metrica, tolerancia)
    assert elegido[0]["paso_elegido"] == 2 and elegido[0]["paso_maximo"] == 3
    assert evaluacion.elegir_corte(curva, metrica, 0.0)[0]["paso_elegido"] == 3


def test_tramo_que_termina_por_salida_cuenta_aparte():
    visitas = [
        # semana, casa visitada, casas que robaban al abrir la semana, casas que dejan al cerrarla
        (1, 0, [1, 1, 0], None),
        (2, 2, [0, 1, 0], [1]),
        (3, 2, [0, 0, 0], None),
    ]
    obs = Observacion(np.zeros((3, 0), np.float32), np.ones(3, bool), 1)

    class PuebloFalso:
        nombres_features = ()
        configuracion = SimpleNamespace(tarifa_kwh=10.0, costo_visita=3.0)

        def reset(self, seed):
            self.paso = 0
            return obs

        def step(self, casa):
            semana, esperada, verdad, salieron = visitas[self.paso]
            assert casa == esperada
            hallazgo = bool(verdad[casa])
            info = {
                "semana": semana, "verdad": np.array(verdad, dtype=bool), "hallazgo": hallazgo, "casa": casa,
                "r_simple": 1.0 if hallazgo else -0.1, "cobro_kwh": 0, "balances_cerrados_kwh": {},
            }
            if salieron is not None:
                info["salieron"] = np.array(salieron)
            self.paso += 1
            return obs, info["r_simple"], 1.0, self.paso == len(visitas), info

    acciones = iter([0, 2, 2])
    metricas, _ = correr_episodio(PuebloFalso(), 0, lambda p, s: SimpleNamespace(elegir=lambda o: next(acciones)))
    assert metricas["pct_tramos_encontrados"] == 50
    assert metricas["pct_tramos_terminados_solos"] == 50
    assert metricas["semanas_hasta_encontrar_censurada"] == pytest.approx((0 + (2 + 1 - 1)) / 2)


def test_tramos_con_salida_en_el_pueblo_de_produccion(monkeypatch):
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_produccion.yaml").read_text(encoding="utf-8"))
    pueblo = Pueblo(**{**config["pueblo"], "anios": 1})
    tramos = []
    original = evaluacion._TramosRobo

    def espiar():
        tramos.append(original())
        return tramos[-1]

    monkeypatch.setattr(evaluacion, "_TramosRobo", espiar)
    azar = np.random.default_rng(0)
    metricas, _ = correr_episodio(pueblo, 1040, lambda p, s: PoliticaAzar(azar))

    assert metricas["pct_tramos_terminados_solos"] > 0
    assert metricas["pct_tramos_encontrados"] + metricas["pct_tramos_terminados_solos"] <= 100
    seguidor = tramos[0]
    viejo = (sum(seguidor._demoras) + 104 * (seguidor._total - len(seguidor._demoras))) / seguidor._total
    assert metricas["semanas_hasta_encontrar_censurada"] < viejo


def test_politicas_de_modelo_suma_temperaturas_sin_cambiar_las_actuales(mundo):
    carpeta, manifiesto = mundo
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(carpeta, "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, tipos_de(nombres))
    metodo = crear_metodo("iql", {}, len(nombres))
    modos = ["greedy", "muestreada"]
    base = politicas_de_modelo("iql", "iql", metodo, norm, 0, modos)
    con_t = politicas_de_modelo("iql", "iql", metodo, norm, 0, modos, temperaturas=(0.5, 1.0, 2.0))
    assert set(con_t) - set(base) == {"iql_muestreada_t0.5", "iql_muestreada_t2"}
    anteriores = []
    for clave in con_t:
        if "_t" not in clave:
            anteriores.append(clave)
    assert anteriores == list(base)

    crear, semillas = pueblos_de_test(manifiesto)
    sin, _ = evaluar_politicas(crear, semillas[:1], base, {"semilla_modelo": 0})
    con, _ = evaluar_politicas(crear, semillas[:1], con_t, {"semilla_modelo": 0})
    filas_con = []
    for fila in con:
        if fila["politica"] in base:
            filas_con.append(fila)
    pd.testing.assert_frame_equal(
        pd.DataFrame(filas_con).drop(columns="segundos"), pd.DataFrame(sin).drop(columns="segundos")
    )

    dqn = politicas_de_modelo(
        "dqn", "dqn", crear_metodo("dqn", {}, len(nombres)), norm, 0, modos, temperaturas=(0.5, 2.0)
    )
    for clave in dqn:
        assert "_muestreada_t" not in clave


def test_nombre_muestreada():
    assert nombre_muestreada("iql", 1.0) == "iql_muestreada"
    assert nombre_muestreada("iql", 0.5) == "iql_muestreada_t0.5"
    assert nombre_muestreada("bc", 2.0) == "bc_muestreada_t2"


def test_registro_guarda_la_propension_del_criterio(historial_test):
    crear, semillas = pueblos_de_test(historial_test)
    semilla = semillas[0]
    fabrica = referencias(historial_test)["criterio"]
    pueblo = crear()
    obs = pueblo.reset(semilla)
    original = fabrica(pueblo, semilla)
    config = ConfigCriterio(**historial_test["criterio"])
    criterios = {
        "prop_criterio": CriterioActual(pueblo.nombres_features, config, np.random.default_rng(0)),
        "prop_criterio_e0": CriterioActual(pueblo.nombres_features, replace(config, epsilon=0.0), np.random.default_rng(0)),
    }
    envuelta = PoliticaConRegistro(fabrica(pueblo, semilla), pueblo.nombres_features, criterios)

    terminado = False
    while not terminado:
        casa = envuelta.elegir(obs)
        assert casa == original.elegir(obs)
        fila = envuelta.visitas[-1]
        assert fila["prop_criterio"] == pytest.approx(original.ultima_prob, abs=0)
        assert fila["n_disponibles"] == obs.disponibles.sum()
        assert 0 < fila["prop_criterio_e0"] <= 1
        obs, _, _, terminado, _ = pueblo.step(casa)


def test_comportamiento_con_criterio_no_cambia_las_columnas_existentes(historial_test):
    crear, semillas = pueblos_de_test(historial_test)
    fabricas = {"azar": referencias(historial_test)["azar"]}
    sin = pd.DataFrame(evaluar_comportamiento(crear, semillas, fabricas))
    config = ConfigCriterio(**historial_test["criterio"])
    con = pd.DataFrame(evaluar_comportamiento(crear, semillas, fabricas, config_criterio=config))
    assert set(con.columns) - set(sin.columns) == {"prop_criterio", "prop_criterio_e0", "n_disponibles"}
    pd.testing.assert_frame_equal(con[list(sin.columns)], sin)


# --- #60: acción de no inspeccionar ---


class _SalteaLugares:
    """Saltea los primeros `cuantos` lugares de las semanas elegidas por `semanas`; en los demás azar."""

    def __init__(self, azar, semanas, cuantos):
        self.azar = azar
        self.semanas = semanas
        self.cuantos = cuantos
        self.semana = 0
        self.saltos = 0

    def elegir(self, obs):
        lugar = 3 - obs.visitas_restantes
        if lugar == 0:
            self.semana += 1
        if self.semana in self.semanas and lugar < self.cuantos:
            self.saltos += 1
            return no_inspeccionar(obs)
        return self.azar.elegir(obs)


def _pueblo_produccion(**cambios):
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_produccion.yaml").read_text(encoding="utf-8"))
    return Pueblo(**{**config["pueblo"], "anios": 1, **cambios})


def test_correr_episodio_con_saltos_cuenta_inspecciones():
    pueblo = _pueblo_produccion()
    semanas_impares = range(1, 53, 2)
    politicas = []

    def fabrica(p, semilla):
        politicas.append(_SalteaLugares(PoliticaAzar(np.random.default_rng(semilla)), semanas_impares, 1))
        return politicas[-1]

    metricas, pasos = correr_episodio(pueblo, 1040, fabrica)
    saltos = politicas[0].saltos
    assert saltos == 26
    assert metricas["visitas"] == 156
    assert metricas["inspecciones"] == 156 - saltos
    assert metricas["aciertos_pct"] == pytest.approx(100 * metricas["hallazgos"] / metricas["inspecciones"])
    costo = pueblo.configuracion.costo_visita
    assert metricas["costo_visitas_ars"] == costo * metricas["inspecciones"]
    assert metricas["resultado_inspecciones_ars"] == pytest.approx(
        metricas["ingreso_cobro_ars"] - costo * metricas["inspecciones"]
    )
    assert metricas["casas_distintas"] <= metricas["inspecciones"]
    salteados = 0
    for fila in pasos:
        if not fila["inspeccion"]:
            salteados += 1
    assert salteados == saltos
    assert list(pasos[0])[-1] == "inspeccion"


def test_saltos_no_duplican_las_denuncias():
    parametros = dict(
        n_transformadores=4, casas_por_transformador=25, semanas_por_anio=12, prevalencia=0.2,
        prob_denuncia_con_robo=0.5, prob_denuncia_sin_robo=0.1,
    )
    resultados = []
    for saltea in (False, True):
        pueblo = Pueblo(**parametros)
        semanas = range(1, 13, 2) if saltea else ()

        def fabrica(p, semilla):
            return _SalteaLugares(PoliticaAzar(np.random.default_rng(semilla)), semanas, 3)

        metricas, _ = correr_episodio(pueblo, 5, fabrica)
        resultados.append(metricas)
    assert resultados[1]["inspecciones"] == 18
    assert resultados[0]["denuncias_por_mil_semana"] == resultados[1]["denuncias_por_mil_semana"]
    assert resultados[0]["pct_denuncias_con_robo"] == resultados[1]["pct_denuncias_con_robo"]


def test_politica_que_nunca_inspecciona():
    pueblo = _pueblo_produccion()
    metricas, pasos = correr_episodio(pueblo, 1040, lambda p, s: SimpleNamespace(elegir=no_inspeccionar))
    assert metricas["visitas"] == len(pasos) == 156
    assert metricas["inspecciones"] == 0
    assert metricas["hallazgos"] == 0
    assert math.isnan(metricas["aciertos_pct"])
    assert metricas["costo_visitas_ars"] == 0
    assert metricas["casas_distintas"] == 0
