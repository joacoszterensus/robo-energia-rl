import numpy as np
import pytest
import torch

from robo_energia.datos import DatasetOffline
from robo_energia.interfaces import Observacion, Transicion
from robo_energia.juguete import PuebloJuguete, generar_historial
from robo_energia.metodos import BC, IQL, ConfigDQN, ConfigIQL, DQNOffline, perdida_expectil
from robo_energia.metodos.iql import pesos_awr
from robo_energia.metodos.comun import PoliticaGreedy, PoliticaMuestreada, entrenar
from robo_energia.redes import RedPolitica


@pytest.fixture(scope="module")
def dataset():
    return DatasetOffline(generar_historial(4, 0.2, 0))


def test_dataset_apila_formas_y_tipos(dataset):
    lote = dataset.muestrear(16, torch.Generator().manual_seed(0))
    assert lote.casas.shape == (16, 50, 5) and lote.sig_casas.shape == (16, 50, 5)
    assert lote.disponibles.dtype == torch.bool
    assert lote.disponibles.gather(1, lote.accion[:, None]).all()
    assert len(dataset) == 120 and dataset.datos.done.sum() == 4


def test_dataset_rechaza_economica_faltante_y_accion_no_disponible():
    t = generar_historial(1, 0.2, 0)
    with pytest.raises(ValueError):
        DatasetOffline(t, recompensa="economica")
    obs = Observacion(np.zeros((3, 1), np.float32), np.array([True, False, True]), 1)
    mala = Transicion(obs, 1, 0.0, None, 1.0, obs, False, None)
    with pytest.raises(ValueError):
        DatasetOffline([mala])


def test_perdida_expectil():
    d = torch.tensor([1.0, -1.0, 2.0])
    torch.testing.assert_close(perdida_expectil(d, 0.5), 0.5 * d.square().mean())
    assert perdida_expectil(torch.tensor([1.0]), 0.9) == pytest.approx(0.9)
    assert perdida_expectil(torch.tensor([-1.0]), 0.9) == pytest.approx(0.1)


def test_expectil_de_v_converge_al_valor_teorico():
    # Un solo estado y recompensas 0 o 1 con prob. 1/2: el expectil τ de {0, 1} es τ.
    torch.manual_seed(0)
    for tau in (0.5, 0.9):
        v = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.05)
        muestras = torch.tensor([0.0, 1.0]).repeat(64)
        for _ in range(500):
            opt.zero_grad()
            perdida_expectil(muestras - v, tau).backward()
            opt.step()
        assert v.item() == pytest.approx(tau, abs=0.02)


@pytest.mark.parametrize("crear", [lambda: BC(5), lambda: DQNOffline(5), lambda: IQL(5)])
def test_metodos_entrenan_sin_nan_y_eligen_casas_validas(dataset, crear):
    torch.manual_seed(0)
    metodo = crear()
    historia = entrenar(metodo, dataset, 20, 32, torch.Generator().manual_seed(0), cada=10)
    assert len(historia) == 2
    assert all(np.isfinite(v) for fila in historia for v in fila.values())
    ambiente = PuebloJuguete()
    obs, politica, done = ambiente.reset(0), metodo.politica(), False
    while not done:
        casa = politica.elegir(obs)
        assert obs.disponibles[casa]
        obs, _, _, done, _ = ambiente.step(casa)


def test_pesos_awr():
    ventaja = torch.tensor([-1.0, 0.0, 0.5, 1e4])
    pesos = pesos_awr(ventaja, beta=2.0, peso_max=100.0)
    torch.testing.assert_close(pesos[:3], torch.exp(2.0 * ventaja[:3]))
    assert pesos[3].item() == pytest.approx(100.0)
    assert torch.isfinite(pesos).all()
    torch.testing.assert_close(pesos_awr(ventaja, beta=0.0, peso_max=100.0), torch.ones(4))


def test_dqn_ignora_siguiente_estado_terminal():
    # Episodio de un paso: el objetivo es solo la recompensa.
    obs = Observacion(np.ones((2, 1), np.float32), np.array([True, True]), 1)
    fin = Observacion(np.ones((2, 1), np.float32), np.array([False, False]), 0)
    ds = DatasetOffline([Transicion(obs, 0, 1.0, None, 0.98, fin, True, None)] * 8)
    torch.manual_seed(0)
    dqn = DQNOffline(1)
    entrenar(dqn, ds, 300, 8, torch.Generator().manual_seed(0))
    q = dqn.q(ds.datos.casas[:1], ds.datos.visitas[:1])[0, 0].item()
    assert q == pytest.approx(1.0, abs=0.1)


def test_politica_greedy_respeta_mascara():
    politica = PoliticaGreedy(lambda casas, visitas: torch.tensor([[5.0, 1.0, 3.0]]))
    obs = Observacion(np.zeros((3, 1), np.float32), np.array([False, True, True]), 1)
    assert politica.elegir(obs) == 2


def test_modulos_de_cada_metodo():
    assert set(BC(5).modulos()) == {"pi"}
    assert set(DQNOffline(5).modulos()) == {"q"}
    assert set(IQL(5).modulos()) == {"q1", "q2", "v", "pi"}


def test_politica_muestreada_respeta_mascara_y_es_reproducible():
    torch.manual_seed(0)
    red = RedPolitica(1)
    obs = Observacion(
        np.random.default_rng(0).normal(size=(6, 1)).astype(np.float32),
        np.array([True, False, True, True, False, True]),
        2,
    )
    a = PoliticaMuestreada(red, np.random.default_rng(7))
    b = PoliticaMuestreada(red, np.random.default_rng(7))
    sec_a = [a.elegir(obs) for _ in range(100)]
    sec_b = [b.elegir(obs) for _ in range(100)]
    assert sec_a == sec_b
    assert all(obs.disponibles[c] for c in sec_a)
    assert len(set(sec_a)) > 1


def test_politica_muestreada_con_logit_enorme_elige_siempre_esa_casa():
    class RedFalsa:
        def logits(self, casas, visitas, mascara):
            return torch.tensor([[0.0, 0.0, 1e4, 0.0]]).masked_fill(~mascara, -torch.inf)

    obs = Observacion(np.zeros((4, 1), np.float32), np.array([True, True, True, True]), 1)
    politica = PoliticaMuestreada(RedFalsa(), np.random.default_rng(0))
    assert all(politica.elegir(obs) == 2 for _ in range(30))


def test_dqn_doble_ignora_siguiente_estado_terminal():
    obs = Observacion(np.ones((2, 1), np.float32), np.array([True, True]), 1)
    fin = Observacion(np.ones((2, 1), np.float32), np.array([False, False]), 0)
    ds = DatasetOffline([Transicion(obs, 0, 1.0, None, 0.98, fin, True, None)] * 8)
    torch.manual_seed(0)
    dqn = DQNOffline(1, ConfigDQN(doble=True))
    entrenar(dqn, ds, 300, 8, torch.Generator().manual_seed(0))
    q = dqn.q(ds.datos.casas[:1], ds.datos.visitas[:1])[0, 0].item()
    assert q == pytest.approx(1.0, abs=0.1)
