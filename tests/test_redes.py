import pytest
import torch

from robo_energia.redes import RedPolitica, RedQ, RedV


def test_permutar_casas_preserva_v_y_permuta_q_y_politica():
    torch.manual_seed(12)
    casas = torch.randn(3, 50, 8)
    visitas = torch.tensor([1, 2, 3])
    mascara = torch.rand(3, 50) > 0.25
    permutacion = torch.randperm(50)
    casas_permutadas = casas[:, permutacion]
    mascara_permutada = mascara[:, permutacion]

    q, v, politica = RedQ(8), RedV(8), RedPolitica(8)
    torch.testing.assert_close(
        q(casas_permutadas, visitas[:, None]), q(casas, visitas)[:, permutacion]
    )
    torch.testing.assert_close(v(casas_permutadas, visitas[:, None]), v(casas, visitas))
    torch.testing.assert_close(
        politica(casas_permutadas, visitas[:, None], mascara_permutada),
        politica(casas, visitas, mascara)[:, permutacion],
    )


def test_politica_normaliza_solo_sobre_casas_elegibles():
    torch.manual_seed(25)
    casas = torch.randn(2, 50, 8)
    visitas = torch.tensor([1, 2])
    mascara = torch.zeros(2, 50, dtype=torch.bool)
    mascara[0, 4] = True
    mascara[1, 9:15] = True
    politica = RedPolitica(8)

    logits = politica.logits(casas, visitas, mascara)
    probabilidades = politica(casas, visitas, mascara)

    assert torch.isneginf(logits[~mascara]).all()
    assert torch.isfinite(logits[mascara]).all()
    assert torch.count_nonzero(probabilidades[~mascara]) == 0
    assert probabilidades[0, 4] == 1
    assert (probabilidades[mascara] > 0).all()
    torch.testing.assert_close(probabilidades.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(probabilidades, logits.softmax(dim=1))


def test_politica_rechaza_fila_sin_acciones_validas():
    casas = torch.zeros(2, 50, 8)
    visitas = torch.tensor([1, 0])
    mascara = torch.ones(2, 50, dtype=torch.bool)
    mascara[1] = False
    politica = RedPolitica(8)

    with pytest.raises(ValueError, match="al menos una acción válida"):
        politica(casas, visitas, mascara)
    with pytest.raises(ValueError, match="al menos una acción válida"):
        politica.logits(casas, visitas, mascara)


def test_visitas_y_casas_no_elegibles_aportan_al_contexto():
    torch.manual_seed(36)
    casas = torch.randn(1, 50, 8)
    casas_modificadas = casas.clone()
    casas_modificadas[:, 0] += 10.0
    visitas = torch.tensor([1])
    mascara = torch.ones(1, 50, dtype=torch.bool)
    mascara[:, 0] = False
    q, v, politica = RedQ(8), RedV(8), RedPolitica(8)
    assert not torch.allclose(
        politica.logits(casas_modificadas, visitas, mascara)[mascara],
        politica.logits(casas, visitas, mascara)[mascara],
    )
    assert not torch.allclose(q(casas, visitas), q(casas, visitas + 1))
    assert not torch.allclose(v(casas, visitas), v(casas, visitas + 1))
    assert not torch.allclose(
        politica.logits(casas, visitas, mascara)[mascara],
        politica.logits(casas, visitas + 1, mascara)[mascara],
    )


def test_forward_y_backward_en_cpu_con_2000_casas():
    torch.manual_seed(47)
    casas = torch.randn(16, 2000, 8, device="cpu")
    visitas = torch.randint(1, 4, (16,), device="cpu")
    mascara = torch.ones(16, 2000, dtype=torch.bool, device="cpu")
    mascara[:, -2:] = False
    q, v, politica = RedQ(8).cpu(), RedV(8).cpu(), RedPolitica(8).cpu()

    valores_q = q(casas, visitas)
    valores_v = v(casas, visitas)
    probabilidades = politica(casas, visitas, mascara)

    assert valores_q.shape == probabilidades.shape == (16, 2000)
    assert valores_v.shape == (16,)
    for salida in (valores_q, valores_v, probabilidades):
        assert torch.isfinite(salida).all()

    perdida = (
        valores_q.square().mean()
        + valores_v.square().mean()
        - probabilidades[:, 0].log().mean()
    )
    perdida.backward()
    for red in (q, v, politica):
        for parametro in red.parameters():
            assert parametro.grad is not None
            assert torch.isfinite(parametro.grad).all()


def test_cabeza_factorizada_igual_a_la_concatenacion():
    torch.manual_seed(3)
    red = RedQ(8)
    casas = torch.randn(4, 30, 8)
    visitas = torch.tensor([1, 2, 3, 1])
    por_casa, contexto = red.resumen(casas, visitas)
    entrada = torch.cat((por_casa, contexto.unsqueeze(1).expand(-1, 30, -1)), dim=-1)
    esperado = red.cabeza(entrada).squeeze(-1)
    torch.testing.assert_close(red(casas, visitas), esperado, atol=1e-5, rtol=0)


@pytest.mark.parametrize("crear", [lambda: RedQ(8), lambda: RedPolitica(8).red_puntajes])
def test_puntaje_de_igual_a_gather(crear):
    torch.manual_seed(4)
    red = crear()
    casas = torch.randn(5, 20, 8)
    visitas = torch.tensor([1, 2, 3, 1, 2])
    accion = torch.randint(20, (5,))
    elegido = red.puntaje_de(casas, visitas, accion)
    completo = red(casas, visitas).gather(1, accion[:, None]).squeeze(1)
    torch.testing.assert_close(elegido, completo, atol=1e-5, rtol=0)

    g1 = torch.autograd.grad(elegido.sum(), list(red.parameters()), allow_unused=True)
    g2 = torch.autograd.grad(completo.sum(), list(red.parameters()), allow_unused=True)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


def test_sin_cabeza_no_el_state_dict_es_el_de_siempre():
    red = RedQ(8)
    assert red.cabeza_no is None
    for clave in red.state_dict():
        assert "cabeza_no" not in clave
    parametros = 0
    for parametro in red.parameters():
        parametros += parametro.numel()
    assert parametros == 25_537  # h = 64, F = 8: φ (4.736) + ρ (12.416) + cabeza (8.385), como antes de #60
    for clave in RedPolitica(8).state_dict():
        assert "cabeza_no" not in clave


def test_cabeza_no_no_cambia_lo_demas():
    casas, visitas = torch.randn(3, 20, 8), torch.tensor([1.0, 2.0, 3.0])
    torch.manual_seed(5)
    sin = RedQ(8)
    torch.manual_seed(5)
    con = RedQ(8, con_no_inspeccionar=True)
    estado_con = con.state_dict()
    for clave, valor in sin.state_dict().items():
        assert torch.equal(valor, estado_con[clave]), clave
    assert "cabeza_no.0.weight" in estado_con
    salida_sin, salida_con = sin(casas, visitas), con(casas, visitas)
    assert salida_con.shape == (3, 21)
    assert torch.equal(salida_con[:, :20], salida_sin)


def test_puntaje_de_con_no_inspeccionar():
    torch.manual_seed(3)
    red = RedQ(8, con_no_inspeccionar=True)
    casas, visitas = torch.randn(4, 12, 8), torch.tensor([1.0, 2.0, 3.0, 1.0])
    accion = torch.tensor([0, 12, 5, 12])
    completa = red(casas, visitas)
    esperado = completa.gather(1, accion.unsqueeze(1)).squeeze(1)
    torch.testing.assert_close(red.puntaje_de(casas, visitas, accion), esperado)
    casa, no = red.puntaje_y_no(casas, visitas, torch.tensor([0, 1, 5, 7]))
    torch.testing.assert_close(casa, completa[[0, 1, 2, 3], [0, 1, 5, 7]])
    torch.testing.assert_close(no, completa[:, 12])
    with pytest.raises(ValueError, match="con_no_inspeccionar"):
        RedQ(8).puntaje_y_no(casas, visitas, accion)


def test_logits_de_politica_con_no_inspeccionar():
    torch.manual_seed(4)
    politica = RedPolitica(8, con_no_inspeccionar=True)
    casas, visitas = torch.randn(2, 10, 8), torch.tensor([1.0, 2.0])
    mascara = torch.zeros(2, 10, dtype=torch.bool)
    mascara[:, 3] = True
    logits = politica.logits(casas, visitas, mascara)
    assert logits.shape == (2, 11) and torch.isfinite(logits[:, 10]).all()
    assert torch.isneginf(logits[:, :10][~mascara]).all()
    torch.testing.assert_close(politica(casas, visitas, mascara).sum(dim=-1), torch.ones(2))
