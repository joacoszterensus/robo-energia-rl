import numpy as np
import pytest
import torch

from robo_energia.historial import DatasetHistorial
from robo_energia.metodos.comun import a_tensores, entrenar
from robo_energia.metodos.fabrica import (
    cargar_modelo, crear_metodo, guardar_modelo, resolver_dispositivo,
)
from robo_energia.normalizacion import DatasetNormalizado, Normalizador, TIPOS_PUEBLO

_PARAMS = {"bc": {"tipo": "bc"}, "dqn": {"tipo": "dqn"}, "iql": {"tipo": "iql", "tau": 0.7, "beta": 10.0}}


@pytest.mark.parametrize("tipo", ["bc", "dqn", "iql"])
def test_guardar_cargar_da_la_misma_politica(tipo, tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path / "hist")
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(tmp_path / "hist", "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, TIPOS_PUEBLO)

    torch.manual_seed(0)
    metodo = crear_metodo(tipo, _PARAMS[tipo], len(nombres))
    entrenar(metodo, DatasetNormalizado(ds, norm), 3, 16, torch.Generator().manual_seed(0))
    ruta = tmp_path / "modelos" / f"{tipo}_s0.pt"
    guardar_modelo(
        ruta, nombre=tipo, tipo=tipo, params=_PARAMS[tipo], metodo=metodo, normalizador=norm,
        nombres_features=nombres, semilla=0, pasos=3,
    )
    cargado, norm2, meta = cargar_modelo(ruta)
    assert norm2 == norm
    assert meta["tipo"] == tipo and meta["semilla"] == 0 and meta["pasos"] == 3

    observaciones = [ds.transicion(i).obs for i in (0, 10, 40, 100, 140)]
    for obs in observaciones:
        obs = type(obs)(norm.aplicar(obs.features), obs.disponibles, obs.visitas_restantes)
        casas, visitas, _ = a_tensores(obs)
        for nombre, red in metodo.modulos().items():
            red.eval()
            a = red.red_puntajes(casas, visitas) if nombre == "pi" else red(casas, visitas)
            otra = cargado.modulos()[nombre]
            b = otra.red_puntajes(casas, visitas) if nombre == "pi" else otra(casas, visitas)
            assert torch.equal(a, b)
        assert metodo.politica().elegir(obs) == cargado.politica().elegir(obs)
        if tipo == "iql":
            assert metodo.politica_q().elegir(obs) == cargado.politica_q().elegir(obs)
        if tipo != "bc":
            casas, visitas, _ = a_tensores(obs)
            accion = torch.tensor([metodo.politica().elegir(obs)])
            va, vb = metodo.estimar_valor(casas, visitas, accion), cargado.estimar_valor(casas, visitas, accion)
            assert set(va) == set(vb) and all(torch.equal(va[k], vb[k]) for k in va)
        if tipo != "dqn":
            pa = metodo.politica_muestreada(np.random.default_rng(1))
            pb = cargado.politica_muestreada(np.random.default_rng(1))
            assert [pa.elegir(obs) for _ in range(5)] == [pb.elegir(obs) for _ in range(5)]


def test_clasificador_pendiente():
    with pytest.raises(NotImplementedError):
        crear_metodo("clasificador", {}, 9)
    with pytest.raises(ValueError):
        crear_metodo("raro", {}, 9)


def test_resolver_dispositivo():
    assert resolver_dispositivo("auto") in ("cpu", "cuda")
    assert resolver_dispositivo("cpu") == "cpu"


@pytest.mark.skipif(torch.cuda.is_available(), reason="hay CUDA")
def test_cuda_sin_cuda_es_error():
    with pytest.raises(ValueError):
        resolver_dispositivo("cuda")
