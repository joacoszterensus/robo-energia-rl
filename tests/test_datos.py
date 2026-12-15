import numpy as np
import pytest
import torch

from conftest import CRITERIO_CHICO, PARAMETROS_CHICO, SEMILLA_CRITERIO_CHICO, tipos_de
from robo_energia.datos import DatasetNormalizado, Lote, Normalizador, PoliticaNormalizada, TIPOS_PUEBLO
from robo_energia.historial import generar_pueblo, guardar_pueblo, DatasetHistorial
from robo_energia.pueblo import NOMBRES_FEATURES_HISTORIA, Observacion, Pueblo


@pytest.fixture
def historial(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path, entrenamiento=(5, 6), test=(99,))
    return tmp_path, tuple(manifiesto["features"])


def _ajustar(carpeta, nombres, split="entrenamiento"):
    matriz = DatasetHistorial(carpeta, split).matriz_features()
    return matriz, Normalizador.ajustar(matriz, nombres, tipos_de(nombres))


def test_estadisticas_solo_de_entrenamiento(historial):
    carpeta, nombres = historial
    matriz, norm = _ajustar(carpeta, nombres)
    j = nombres.index("consumo_facturado_kwh")
    k = nombres.index("tasa_hallazgos_zona")
    assert norm.centro[j] == pytest.approx(np.log1p(matriz[:, j].astype(np.float64)).mean())
    assert norm.centro[k] == pytest.approx(matriz[:, k].astype(np.float64).mean())

    _, norm_test = _ajustar(carpeta, nombres, split="test")
    assert norm_test.centro[j] != norm.centro[j]

    # Pisar el .npz de test con otro pueblo no cambia el normalizador de entrenamiento.
    otro = generar_pueblo(PARAMETROS_CHICO, CRITERIO_CHICO, 123, SEMILLA_CRITERIO_CHICO)
    otro["semilla_pueblo"] = np.array(99, dtype=np.int64)
    guardar_pueblo(carpeta / "test" / "pueblo_99.npz", otro)
    _, norm_despues = _ajustar(carpeta, nombres)
    assert norm_despues == norm


def test_aplicar_numpy_y_tensor_coinciden_y_no_modifican_la_entrada(historial):
    carpeta, nombres = historial
    matriz, norm = _ajustar(carpeta, nombres)
    x = matriz[:500]
    t = torch.from_numpy(x.copy())
    antes = t.clone()
    y = norm.aplicar(t)
    assert isinstance(y, torch.Tensor) and y.dtype == torch.float32
    assert torch.equal(t, antes)
    np.testing.assert_allclose(y.numpy(), norm.aplicar(x), rtol=1e-5, atol=1e-5)


def test_binarias_y_visitada_no_se_desplazan(historial):
    carpeta, nombres = historial
    matriz, norm = _ajustar(carpeta, nombres)
    y = norm.aplicar(matriz)
    for nombre in nombres:
        tipo = TIPOS_PUEBLO[nombre]
        j = nombres.index(nombre)
        if tipo == "identidad":
            np.testing.assert_array_equal(y[:, j], matriz[:, j])
        else:
            assert y[:, j].mean() == pytest.approx(0, abs=1e-4)
            assert y[:, j].std() == pytest.approx(1, abs=1e-3)
    j = nombres.index("visitada_esta_semana")
    assert matriz[:, j].std() == 0
    visitada = np.zeros((1, len(nombres)), np.float32)
    visitada[0, j] = 1
    assert norm.aplicar(visitada)[0, j] == 1


def test_tipos_pueblo_es_el_catalogo_de_features():
    pueblo = Pueblo(
        usar_balance=True, usar_memoria_inspeccion=True, usar_cambio_consumo=True, usar_historia_casa=True,
    )
    assert set(TIPOS_PUEBLO) == set(pueblo.nombres_features)
    for nombre in NOMBRES_FEATURES_HISTORIA:
        assert TIPOS_PUEBLO[nombre] == "identidad"


def test_normalizador_con_historia_de_la_casa(tmp_path, escribir_historial):
    manifiesto = escribir_historial(
        tmp_path, entrenamiento=(5,), test=(), parametros={**PARAMETROS_CHICO, "usar_historia_casa": True},
    )
    nombres = tuple(manifiesto["features"])
    assert nombres[-4:] == NOMBRES_FEATURES_HISTORIA
    matriz = DatasetHistorial(tmp_path).matriz_features()
    norm = Normalizador.ajustar(matriz, nombres, tipos_de(nombres))
    for nombre in NOMBRES_FEATURES_HISTORIA:
        j = nombres.index(nombre)
        np.testing.assert_array_equal(norm.aplicar(matriz)[:, j], matriz[:, j])
    with pytest.raises(ValueError, match="faltan"):
        Normalizador.ajustar(matriz, nombres, tipos_de(nombres[:-1]))


def test_falta_o_sobra_tipo_es_error():
    matriz = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError):
        Normalizador.ajustar(matriz, ["a", "b"], {"a": "z"})
    with pytest.raises(ValueError):
        Normalizador.ajustar(matriz, ["a", "b"], {"a": "z", "b": "z", "c": "z"})
    with pytest.raises(ValueError):
        Normalizador.ajustar(matriz, ["a", "b"], {"a": "z", "b": "raro"})
    with pytest.raises(ValueError):
        Normalizador.ajustar(matriz - 5, ["a", "b"], {"a": "log_z", "b": "z"})


def test_desvio_cero_no_divide_por_cero():
    matriz = np.column_stack([np.full(10, 3.0), np.arange(10.0)])
    norm = Normalizador.ajustar(matriz, ["a", "b"], {"a": "z", "b": "z"})
    assert norm.escala[0] == 1.0
    assert np.isfinite(norm.aplicar(matriz)).all()


def test_a_dict_desde_dict_y_json(historial, tmp_path):
    carpeta, nombres = historial
    _, norm = _ajustar(carpeta, nombres)
    assert Normalizador.desde_dict(norm.a_dict()) == norm
    ruta = tmp_path / "normalizador.json"
    norm.guardar(ruta)
    assert Normalizador.cargar(ruta) == norm


def test_dataset_normalizado(historial):
    carpeta, nombres = historial
    _, norm = _ajustar(carpeta, nombres)
    ds = DatasetHistorial(carpeta, "entrenamiento")
    envuelto = DatasetNormalizado(ds, norm)
    assert envuelto.n_features == ds.n_features
    lote = envuelto.muestrear(8, torch.Generator().manual_seed(3))
    crudo = ds.muestrear(8, torch.Generator().manual_seed(3))
    torch.testing.assert_close(lote.casas, norm.aplicar(crudo.casas))
    torch.testing.assert_close(lote.sig_casas, norm.aplicar(crudo.sig_casas))
    for campo in ("disponibles", "visitas", "accion", "recompensa", "gamma", "sig_disponibles", "sig_visitas", "done"):
        assert torch.equal(getattr(lote, campo), getattr(crudo, campo))


def test_politica_normalizada_aplica_el_normalizador(historial):
    carpeta, nombres = historial
    _, norm = _ajustar(carpeta, nombres)
    vistas = []

    class Interna:
        def elegir(self, obs):
            vistas.append(obs.features)
            return 0

    feats = DatasetHistorial(carpeta, "entrenamiento").matriz_features()[:20].copy()
    obs = Observacion(feats, np.ones(20, bool), 2)
    assert PoliticaNormalizada(Interna(), norm).elegir(obs) == 0
    np.testing.assert_array_equal(vistas[0], norm.aplicar(feats))


def _lote_a_mano(**extra):
    casas = torch.randn(2, 3, 4)
    return Lote(
        casas=casas, disponibles=torch.ones(2, 3, dtype=torch.bool), visitas=torch.full((2,), 3.0),
        accion=torch.zeros(2, dtype=torch.long), recompensa=torch.ones(2), gamma=torch.full((2,), 0.98),
        sig_casas=casas.clone(), sig_disponibles=torch.ones(2, 3, dtype=torch.bool),
        sig_visitas=torch.full((2,), 2.0), done=torch.zeros(2), **extra,
    )


def test_lote_sin_contrafacticas_tiene_none_y_a_los_respeta():
    lote = _lote_a_mano()
    assert lote.sig_casas_no is None and lote.sig_visitas_no is None and lote.recompensa_no is None
    movido = lote.a("cpu")
    assert movido.sig_casas_no is None and movido.recompensa_no is None
    con = _lote_a_mano(sig_casas_no=torch.zeros(2, 3, 4), sig_visitas_no=torch.ones(2), recompensa_no=torch.zeros(2))
    assert con.a("cpu").sig_casas_no.shape == (2, 3, 4)



def test_dataset_normalizado_normaliza_sig_casas_no(historial):
    carpeta, nombres = historial
    _, norm = _ajustar(carpeta, nombres)
    ds = DatasetHistorial(carpeta, "entrenamiento", contrafacticas=True)
    lote = DatasetNormalizado(ds, norm).muestrear(8, torch.Generator().manual_seed(3))
    crudo = ds.muestrear(8, torch.Generator().manual_seed(3))
    torch.testing.assert_close(lote.sig_casas_no, norm.aplicar(crudo.sig_casas_no))
    assert torch.equal(lote.recompensa_no, crudo.recompensa_no)
