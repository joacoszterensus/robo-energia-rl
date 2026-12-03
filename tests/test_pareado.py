import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from robo_energia.evaluacion import diferencia_pareada, media_por_pueblo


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
    filas = [f for f in _metricas() if not (f["politica"] == "b" and f["semilla_pueblo"] == 12)]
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
