"""Fixtures compartidas: un historial chico en disco con la misma forma que el real."""

import numpy as np
import pytest
import torch

from robo_energia.datos import TIPOS_PUEBLO
from robo_energia.historial import (
    ConfigCriterio, crear_manifiesto, generar_pueblo, guardar_manifiesto, guardar_pueblo,
)
from robo_energia.pueblo import PoliticaAzar, PoliticaOraculo, PoliticaReglaFija, Pueblo

_DINAMICA = dict(
    usar_balance=True, usar_memoria_inspeccion=True, frenar_hallados=True, efecto_vecinos=True,
    reponer_ladrones=True, cobro_retroactivo=True, factura_mes_cerrado=True,
)
# 5 transformadores × 20 casas, 12 semanas por año, 3 visitas por semana, 2 años ⇒ 72 pasos.
# Con recompensa económica como el pueblo real: así se caza el uso del `r` del step en vez de r_simple.
PARAMETROS_CHICO = dict(
    n_transformadores=5, casas_por_transformador=20, semanas_por_anio=12, visitas_por_semana=3,
    **_DINAMICA, anios=2, recompensa="economica",
)
CRITERIO_CHICO = ConfigCriterio(epsilon=0.1)
SEMILLA_CRITERIO_CHICO = 7


def tipos_de(nombres):
    """Tipos de normalización de `TIPOS_PUEBLO` para las features `nombres`, en orden."""
    tipos = {}
    for nombre in nombres:
        tipos[nombre] = TIPOS_PUEBLO[nombre]
    return tipos


@pytest.fixture(autouse=True)
def restaurar_modo_determinista():
    """`fijar_determinismo` prende un modo global de torch: que no se filtre a otros tests."""
    antes = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(antes)


@pytest.fixture
def escribir_historial():
    """Devuelve una función que genera y guarda pueblos en ambos splits y el manifiesto."""

    def _escribir(carpeta, entrenamiento=(5, 6), test=(99,), parametros=PARAMETROS_CHICO):
        for split, semillas in (("entrenamiento", entrenamiento), ("test", test)):
            for semilla in semillas:
                arrays = generar_pueblo(parametros, CRITERIO_CHICO, semilla, SEMILLA_CRITERIO_CHICO)
                guardar_pueblo(carpeta / split / f"pueblo_{semilla}.npz", arrays)
        manifiesto = crear_manifiesto(
            parametros, CRITERIO_CHICO, SEMILLA_CRITERIO_CHICO,
            {"entrenamiento": list(entrenamiento), "test": list(test)},
        )
        guardar_manifiesto(carpeta, manifiesto)
        return manifiesto

    return _escribir


def comparar_politicas(semilla, **parametros):
    """Corre azar, regla fija y oráculo un año en el mismo pueblo y resume cada episodio."""
    pueblo = Pueblo(**parametros)
    semilla_azar = np.random.SeedSequence(semilla).spawn(1)[0]
    resultados = []
    for nombre in ("azar", "regla_fija", "oraculo"):
        obs = pueblo.reset(semilla)
        if nombre == "azar":
            politica = PoliticaAzar(np.random.default_rng(semilla_azar))
        elif nombre == "regla_fija":
            politica = PoliticaReglaFija(pueblo.nombres_features)
        else:
            politica = PoliticaOraculo(pueblo.verdad_oraculo)
        visitas = hallazgos = 0
        casas_visitadas = set()
        infractores_visitados = set()
        retorno = recompensa_total = 0.0
        retorno_economico = recompensa_economica_total = 0.0
        descuento = 1.0
        done = False
        while not done:
            obs, recompensa, gamma, done, info = pueblo.step(politica.elegir(obs))
            visitas += 1
            casas_visitadas.add(info["casa"])
            if info["hallazgo"]:
                hallazgos += 1
                infractores_visitados.add(info["casa"])
            recompensa_total += recompensa
            retorno += descuento * recompensa
            if pueblo.configuracion.usar_balance:
                recompensa_economica_total += info["r_economica"]
                retorno_economico += descuento * info["r_economica"]
            descuento *= gamma

        fila = {
            "politica": nombre,
            "semilla": semilla,
            "visitas": visitas,
            "hallazgos": hallazgos,
            "casas_distintas": len(casas_visitadas),
            "infractores_distintos": len(infractores_visitados),
            "aciertos_pct": 100 * hallazgos / visitas,
            "retorno": retorno,
            "recompensa_total": recompensa_total,
        }
        if pueblo.configuracion.usar_balance:
            fila["recompensa_economica_total"] = recompensa_economica_total
            fila["retorno_economico"] = retorno_economico
        resultados.append(fila)
    return resultados
