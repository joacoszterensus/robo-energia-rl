import numpy as np
import pytest
import torch

from conftest import tipos_de
from robo_energia.datos import DatasetNormalizado, DatasetOffline, Lote, Normalizador
from robo_energia.historial import DatasetHistorial
from robo_energia.juguete import generar_historial, PuebloJuguete
from robo_energia.metodos import (
    cargar_modelo, crear_metodo, guardar_modelo, perdida_expectil, resolver_dispositivo, BC,
    ConfigDQN, ConfigIQL, DQNOffline, IQL,
)
from robo_energia.metodos.comun import (
    a_tensores, elegir_maximo, entrenar, rng_desempate, PoliticaGreedy, PoliticaMuestreada, PoliticaSinRevisita,
)
from robo_energia.metodos.iql import pesos_awr
from robo_energia.pueblo import Observacion, Transicion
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
    for fila in historia:
        for valor in fila.values():
            assert np.isfinite(valor)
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


def _lote_terminal_y_truncado(n_features=2):
    """Dos filas con el mismo s y s′: la 0 termina el episodio y la 1 lo trunca (r = 1, γ = 0,98)."""
    casas = torch.randn(2, 3, n_features)
    return Lote(
        casas=casas, disponibles=torch.ones(2, 3, dtype=torch.bool), visitas=torch.full((2,), 3.0),
        accion=torch.zeros(2, dtype=torch.long), recompensa=torch.ones(2), gamma=torch.full((2,), 0.98),
        sig_casas=casas.clone(), sig_disponibles=torch.tensor([[False] * 3, [True] * 3]),
        sig_visitas=torch.tensor([0.0, 3.0]), done=torch.tensor([1.0, 0.0]),
    )


def test_objetivo_iql_terminal_y_truncado():
    torch.manual_seed(0)
    iql = IQL(2)
    lote = _lote_terminal_y_truncado()
    objetivo = iql.objetivo_q(lote)
    with torch.no_grad():
        v_sig = iql.v(lote.sig_casas[1:], lote.sig_visitas[1:])
    assert objetivo[0].item() == 1.0
    assert objetivo[1].item() == pytest.approx(1 + 0.98 * v_sig.item(), rel=1e-5)


@pytest.mark.parametrize("doble", [False, True])
def test_objetivo_dqn_terminal_y_truncado(doble):
    torch.manual_seed(0)
    dqn = DQNOffline(2, ConfigDQN(doble=doble))
    with torch.no_grad():
        for parametro in dqn.q.parameters():
            parametro.add_(0.1)  # la red en línea difiere de la objetivo
    lote = _lote_terminal_y_truncado()
    objetivo = dqn.objetivo_q(lote)
    assert objetivo[0].item() == 1.0
    with torch.no_grad():
        if doble:
            elegida = dqn.q(lote.sig_casas[1:], lote.sig_visitas[1:]).argmax(dim=-1)
            siguiente = dqn.q_obj.puntaje_de(lote.sig_casas[1:], lote.sig_visitas[1:], elegida).item()
        else:
            siguiente = dqn.q_obj(lote.sig_casas[1:], lote.sig_visitas[1:]).max().item()
    assert objetivo[1].item() == pytest.approx(1 + 0.98 * siguiente, rel=1e-5)


def test_politica_greedy_respeta_mascara():
    politica = PoliticaGreedy(lambda casas, visitas: torch.tensor([[5.0, 1.0, 3.0]]))
    obs = Observacion(np.zeros((3, 1), np.float32), np.array([False, True, True]), 1)
    assert politica.elegir(obs) == 2


def _politica_con_empate(rng):
    return PoliticaGreedy(lambda casas, visitas: torch.tensor([[3.0, 5.0, 5.0, 1.0]]), rng=rng)


def test_politica_greedy_sin_rng_desempata_por_menor_indice():
    obs = Observacion(np.zeros((4, 1), np.float32), np.ones(4, dtype=bool), 1)
    assert _politica_con_empate(None).elegir(obs) == 1


def test_politica_greedy_con_rng_sortea_entre_las_empatadas_y_es_reproducible():
    obs = Observacion(np.zeros((4, 1), np.float32), np.ones(4, dtype=bool), 1)
    elegidas = set()
    for semilla in range(20):
        primera = _politica_con_empate(rng_desempate(0, semilla)).elegir(obs)
        segunda = _politica_con_empate(rng_desempate(0, semilla)).elegir(obs)
        assert primera == segunda
        elegidas.add(primera)
    assert elegidas == {1, 2}


def test_politica_greedy_nunca_elige_una_empatada_enmascarada():
    obs = Observacion(np.zeros((4, 1), np.float32), np.array([True, True, False, True]), 1)
    for semilla in range(20):
        assert _politica_con_empate(rng_desempate(0, semilla)).elegir(obs) == 1


def test_elegir_maximo_sin_rng_es_argmax():
    puntajes = np.array([1.0, 4.0, 4.0, 2.0])
    assert elegir_maximo(puntajes, None) == int(np.argmax(puntajes)) == 1
    assert elegir_maximo(np.array([1.0, 4.0, 2.0]), np.random.default_rng(0)) == 1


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
    sec_a, sec_b = [], []
    for _ in range(100):
        sec_a.append(a.elegir(obs))
        sec_b.append(b.elegir(obs))
    assert sec_a == sec_b
    for casa in sec_a:
        assert obs.disponibles[casa]
    assert len(set(sec_a)) > 1


def test_politica_muestreada_con_logit_enorme_elige_siempre_esa_casa():
    class RedFalsa:
        def logits(self, casas, visitas, mascara):
            return torch.tensor([[0.0, 0.0, 1e4, 0.0]]).masked_fill(~mascara, -torch.inf)

    obs = Observacion(np.zeros((4, 1), np.float32), np.array([True, True, True, True]), 1)
    politica = PoliticaMuestreada(RedFalsa(), np.random.default_rng(0))
    for _ in range(30):
        assert politica.elegir(obs) == 2


def test_dqn_doble_ignora_siguiente_estado_terminal():
    obs = Observacion(np.ones((2, 1), np.float32), np.array([True, True]), 1)
    fin = Observacion(np.ones((2, 1), np.float32), np.array([False, False]), 0)
    ds = DatasetOffline([Transicion(obs, 0, 1.0, None, 0.98, fin, True, None)] * 8)
    torch.manual_seed(0)
    dqn = DQNOffline(1, ConfigDQN(doble=True))
    entrenar(dqn, ds, 300, 8, torch.Generator().manual_seed(0))
    q = dqn.q(ds.datos.casas[:1], ds.datos.visitas[:1])[0, 0].item()
    assert q == pytest.approx(1.0, abs=0.1)


def test_sin_revisita_nunca_elige_casa_con_memoria_si_hay_otra():
    from robo_energia.metodos.comun import PoliticaGreedy, PoliticaSinRevisita

    # La casa 0 tiene el mayor puntaje pero memoria > 0; la 2 es la mejor sin memoria.
    features = np.array([[9.0, 1.0], [5.0, 0.0], [7.0, 0.0], [8.0, 0.5]], np.float32)
    obs = Observacion(features, np.array([True, True, True, True]), 1)
    base = PoliticaGreedy(lambda casas, visitas: casas[..., 0])
    assert base.elegir(obs) == 0
    politica = PoliticaSinRevisita(base, indice_memoria=1)
    assert politica.elegir(obs) == 2
    # Si la única sin memoria no está disponible, queda otra sin memoria o, si no, elige entre todas.
    obs_sin_limpias = Observacion(features, np.array([True, False, False, True]), 1)
    assert politica.elegir(obs_sin_limpias) == 0
    obs_una = Observacion(features, np.array([True, True, False, True]), 1)
    assert politica.elegir(obs_una) == 1
    # No modifica la observación original.
    assert obs.disponibles.all()


_PARAMS = {"bc": {"tipo": "bc"}, "dqn": {"tipo": "dqn"}, "iql": {"tipo": "iql", "tau": 0.7, "beta": 10.0}}


def test_checkpoint_verifica_las_features(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path / "hist")
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(tmp_path / "hist", "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, tipos_de(nombres))
    metodo = crear_metodo("bc", _PARAMS["bc"], len(nombres))
    ruta = tmp_path / "modelo.pt"
    datos = dict(nombre="bc", tipo="bc", params=_PARAMS["bc"], metodo=metodo, normalizador=norm, semilla=0, pasos=1)
    with pytest.raises(ValueError, match="features distintas"):
        guardar_modelo(ruta, nombres_features=nombres[::-1], **datos)

    guardar_modelo(ruta, nombres_features=nombres, **datos)
    cargar_modelo(ruta, nombres_features=nombres)
    with pytest.raises(ValueError, match="otras features"):
        cargar_modelo(ruta, nombres_features=nombres[::-1])
    with pytest.raises(ValueError, match="otras features"):
        cargar_modelo(ruta, nombres_features=nombres[:-1])


@pytest.mark.parametrize("tipo", ["bc", "dqn", "iql"])
def test_guardar_cargar_da_la_misma_politica(tipo, tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path / "hist")
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(tmp_path / "hist", "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, tipos_de(nombres))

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

    observaciones = []
    for i in (0, 10, 40, 100, 140):
        observaciones.append(ds.transicion(i).obs)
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
            assert set(va) == set(vb)
            for clave in va:
                assert torch.equal(va[clave], vb[clave])
        if tipo != "dqn":
            pa = metodo.politica_muestreada(np.random.default_rng(1))
            pb = cargado.politica_muestreada(np.random.default_rng(1))
            sec_a, sec_b = [], []
            for _ in range(5):
                sec_a.append(pa.elegir(obs))
                sec_b.append(pb.elegir(obs))
            assert sec_a == sec_b


def test_tipo_desconocido_es_error():
    with pytest.raises(ValueError):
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


def test_objetivo_q_con_gamma_cero_es_la_recompensa(tmp_path, escribir_historial):
    escribir_historial(tmp_path)
    dataset = DatasetHistorial(
        tmp_path, "entrenamiento", semillas=[5], truncar_final=True,
        gamma_entre_semanas=0.0, gamma_dentro_semana=0.0,
    )
    lote = dataset.lote(np.arange(len(dataset)))
    torch.manual_seed(0)
    for metodo in (IQL(dataset.n_features), DQNOffline(dataset.n_features)):
        torch.testing.assert_close(metodo.objetivo_q(lote), lote.recompensa, rtol=0, atol=0)


def _observaciones_al_azar(n_obs, n_casas, n_features, semilla):
    g = np.random.default_rng(semilla)
    observaciones = []
    for _ in range(n_obs):
        disponibles = g.random(n_casas) < 0.7
        disponibles[0] = True
        observaciones.append(Observacion(g.normal(size=(n_casas, n_features)).astype(np.float32), disponibles, 5))
    return observaciones


@pytest.mark.parametrize("tipo", ["bc", "iql"])
def test_muestreada_con_temperatura_chica_elige_como_la_greedy(tipo):
    torch.manual_seed(0)
    metodo = crear_metodo(tipo, {}, 3)
    for k, obs in enumerate(_observaciones_al_azar(50, 40, 3, 1)):
        muestreada = metodo.politica_muestreada(np.random.default_rng(k), temperatura=1e-6)
        assert metodo.politica().elegir(obs) == muestreada.elegir(obs)


def test_muestreada_con_temperatura_uno_es_la_de_siempre():
    torch.manual_seed(0)
    red = RedPolitica(3)
    observaciones = _observaciones_al_azar(20, 40, 3, 2)
    for semilla in range(3):
        nueva = PoliticaMuestreada(red, np.random.default_rng(semilla), temperatura=1.0)
        rng_viejo = np.random.default_rng(semilla)
        for obs in observaciones:
            casas, visitas, mascara = a_tensores(obs)
            with torch.no_grad():
                p = red.logits(casas, visitas, mascara)[0].double().softmax(dim=-1).numpy()
            p = p / p.sum()
            esperado = int(rng_viejo.choice(p.size, p=p))  # la cuenta de antes de #44
            assert nueva.elegir(obs) == esperado


def test_muestreada_rechaza_temperatura_invalida():
    red = RedPolitica(3)
    for temperatura in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            PoliticaMuestreada(red, np.random.default_rng(0), temperatura=temperatura)


def test_muestreada_con_temperatura_alta_reparte_mas():
    torch.manual_seed(0)
    red = RedPolitica(3)
    g = np.random.default_rng(3)
    casas = (200 * g.normal(size=(6, 3))).astype(np.float32)  # escala grande: con T = 1 ya hay una favorita
    obs = Observacion(casas, np.ones(6, dtype=bool), 5)
    elegidas = {}
    for temperatura in (100.0, 1.0, 0.01):
        politica = PoliticaMuestreada(red, np.random.default_rng(0), temperatura=temperatura)
        elegidas[temperatura] = set()
        for _ in range(300):
            elegidas[temperatura].add(politica.elegir(obs))
    assert len(elegidas[100.0]) >= 5
    assert len(elegidas[100.0]) > len(elegidas[1.0])
    assert len(elegidas[0.01]) <= 2


_N_CASAS_NO = 5


def _lote_con_no(n_features=3, filas=4):
    """Lote a mano con la gemela contrafáctica de no inspeccionar (#60)."""
    casas = torch.randn(filas, _N_CASAS_NO, n_features)
    return Lote(
        casas=casas, disponibles=torch.ones(filas, _N_CASAS_NO, dtype=torch.bool), visitas=torch.full((filas,), 3.0),
        accion=torch.arange(filas) % _N_CASAS_NO, recompensa=torch.randn(filas), gamma=torch.full((filas,), 0.98),
        sig_casas=torch.randn(filas, _N_CASAS_NO, n_features), sig_disponibles=torch.ones(filas, _N_CASAS_NO, dtype=torch.bool),
        sig_visitas=torch.full((filas,), 2.0), done=torch.tensor([0.0, 1.0, 0.0, 0.0][:filas]),
        sig_casas_no=torch.randn(filas, _N_CASAS_NO, n_features), sig_visitas_no=torch.full((filas,), 2.0),
        recompensa_no=torch.randn(filas),
    )


def _iql_con_no(n_features=3):
    torch.manual_seed(0)
    return IQL(n_features, ConfigIQL(tau=0.7, beta=10.0, no_inspeccionar=True))


def test_objetivo_q_no_inspeccionar_a_mano():
    iql, lote = _iql_con_no(), _lote_con_no()
    with torch.no_grad():
        v_sig = iql.v(lote.sig_casas_no, lote.sig_visitas_no)
    esperado = lote.recompensa_no + lote.gamma * (1 - lote.done) * v_sig
    torch.testing.assert_close(iql.objetivo_q_no(lote), esperado)
    assert iql.objetivo_q_no(lote)[1].item() == lote.recompensa_no[1].item()  # done = 1: sin bootstrap


def test_v_de_iql_con_no_inspeccionar_usa_el_maximo():
    iql, lote = _iql_con_no(), _lote_con_no()
    with torch.no_grad():
        for parametro in iql.v.parameters():
            parametro.zero_()
    q, q_no = torch.tensor([1.0, -2.0, 0.5, 3.0]), torch.tensor([0.0, 1.0, 0.5, -1.0])
    iql._q_objetivo = lambda lote: (q, q_no)
    perdida = iql.actualizar(lote)["perdida_v"]
    assert perdida == pytest.approx(perdida_expectil(torch.maximum(q, q_no), 0.7).item(), rel=1e-6)


def test_iql_con_no_inspeccionar_entrena_las_cabezas():
    iql, lote = _iql_con_no(), _lote_con_no()
    antes_q = iql.q1.cabeza_no[2].weight.detach().clone()
    antes_pi = iql.pi.red_puntajes.cabeza_no[2].weight.detach().clone()
    metricas = iql.actualizar(lote)
    assert not torch.equal(iql.q1.cabeza_no[2].weight, antes_q)
    assert not torch.equal(iql.pi.red_puntajes.cabeza_no[2].weight, antes_pi)
    assert list(metricas)[-3:] == ["q_no_medio", "frac_no_mejor", "peso_no_medio"]
    for valor in metricas.values():
        assert np.isfinite(valor)


def test_iql_con_no_inspeccionar_sin_contrafacticas_falla():
    iql, lote = _iql_con_no(), _lote_con_no()
    lote.sig_casas_no = lote.sig_visitas_no = lote.recompensa_no = None
    with pytest.raises(ValueError, match="contrafacticas"):
        iql.actualizar(lote)


def test_no_inspeccionar_debe_ser_booleano():
    with pytest.raises(ValueError, match="no_inspeccionar"):
        ConfigIQL(no_inspeccionar=1)


def test_iql_por_defecto_no_tiene_cabeza_no():
    torch.manual_seed(0)
    iql = IQL(3)
    for red in iql.modulos().values():
        for clave in red.state_dict():
            assert "cabeza_no" not in clave
    lote = _lote_con_no()
    lote.sig_casas_no = lote.sig_visitas_no = lote.recompensa_no = None
    assert list(iql.actualizar(lote)) == [
        "perdida_v", "perdida_q", "perdida_pi", "q_medio", "v_medio", "ventaja_media", "peso_medio",
        "frac_peso_recortado",
    ]


def _fijar_puntaje_no(red, valor):
    """Deja el puntaje de no inspeccionar de `red` constante en `valor`."""
    with torch.no_grad():
        red.cabeza_no[2].weight.zero_()
        red.cabeza_no[2].bias.fill_(valor)


def _obs_para_no():
    features = torch.randn(_N_CASAS_NO, 3).numpy()
    features[:, 0] = 0  # sin memoria
    return Observacion(features, np.ones(_N_CASAS_NO, dtype=bool), 2)


def test_politica_q_saltea_si_la_cabeza_no_domina():
    obs = _obs_para_no()
    obs.features[0, 0] = 0.5  # la casa 0 tiene memoria: el filtro de revisita la quita
    for valor, saltea in ((1e3, True), (-1e3, False)):
        iql = _iql_con_no()
        _fijar_puntaje_no(iql.q1, valor)
        _fijar_puntaje_no(iql.pi.red_puntajes, valor)
        for politica in (iql.politica_q(), PoliticaSinRevisita(iql.politica_q(), 0), iql.politica()):
            eleccion = politica.elegir(obs)
            assert (eleccion == _N_CASAS_NO) == saltea
            assert 0 <= eleccion <= _N_CASAS_NO
            if not saltea and isinstance(politica, PoliticaSinRevisita):
                assert eleccion != 0


def test_muestreada_puede_no_inspeccionar():
    iql = _iql_con_no()
    _fijar_puntaje_no(iql.pi.red_puntajes, 1e3)
    politica = iql.politica_muestreada(np.random.default_rng(0))
    for _ in range(5):
        assert politica.elegir(_obs_para_no()) == _N_CASAS_NO


def test_checkpoint_con_no_inspeccionar_se_recarga(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path / "hist")
    nombres = tuple(manifiesto["features"])
    ds = DatasetHistorial(tmp_path / "hist", "entrenamiento")
    norm = Normalizador.ajustar(ds.matriz_features(), nombres, tipos_de(nombres))
    obs = ds.transicion(10).obs
    casas, visitas, _ = a_tensores(obs)
    for params, con_cabeza in (({"tipo": "iql", "no_inspeccionar": True}, True), ({"tipo": "iql"}, False)):
        torch.manual_seed(0)
        metodo = crear_metodo("iql", params, len(nombres))
        ruta = tmp_path / f"modelo_{con_cabeza}.pt"
        guardar_modelo(
            ruta, nombre="iql", tipo="iql", params=params, metodo=metodo, normalizador=norm,
            nombres_features=nombres, semilla=0, pasos=0,
        )
        cargado, _, _ = cargar_modelo(ruta)
        assert (cargado.q1.cabeza_no is not None) == con_cabeza
        assert cargado.config.no_inspeccionar == con_cabeza
        assert torch.equal(cargado.q1(casas, visitas), metodo.q1(casas, visitas))
        assert cargado.q1(casas, visitas).shape[-1] == casas.shape[1] + int(con_cabeza)
