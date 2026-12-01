import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("tabla_pareada", RAIZ / "scripts" / "tabla_pareada.py")
modulo = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(modulo)


def _filas(politica, valores, semilla_modelo=None, censurada=True):
    return [
        {
            "politica": politica, "semilla_modelo": semilla_modelo, "semilla_pueblo": 100 + i,
            "aciertos_pct": v, "infractores_distintos": 2 * v, "pct_tramos_encontrados": v + 1,
            **({"semanas_hasta_encontrar_censurada": 50 - v} if censurada else {}),
        }
        for i, v in enumerate(valores)
    ]


def _corridas(tmp_path):
    referencias = _filas("criterio", [10, 12, 14, 16]) + _filas("azar", [5, 5, 5, 5])
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir(), b.mkdir()
    filas_a = referencias + _filas("iql_muestreada", [20, 22, 24, 30], 0) + _filas("iql_muestreada", [22, 22, 26, 30], 1)
    pd.DataFrame(filas_a).to_csv(a / "metricas.csv", index=False)
    filas_b = referencias + _filas("clf_logistica_prob_sin_revisita", [15, 17, 18, 21], 0)
    pd.DataFrame(filas_b).to_csv(b / "metricas.csv", index=False)
    return a, b


def test_humo_escribe_csv_y_md_con_diferencias_pareadas(tmp_path):
    a, b = _corridas(tmp_path)
    salida = tmp_path / "salida" / "e1_pareado"
    modulo.main([str(a), str(b), "--salida", str(salida)])
    tabla = pd.read_csv(salida.with_suffix(".csv")).set_index("politica")
    # IQL promedia sus dos semillas por pueblo: 21, 22, 25, 30 contra 10, 12, 14, 16 ⇒ d = 11, 10, 11, 14.
    d = np.array([11.0, 10.0, 11.0, 14.0])
    assert tabla.loc["iql_muestreada", "aciertos_pct_dif"] == pytest.approx(d.mean())
    assert tabla.loc["iql_muestreada", "aciertos_pct_ic95"] == pytest.approx(3.182446305284263 * d.std(ddof=1) / 2)
    assert tabla.loc["iql_muestreada", "infractores_distintos_dif"] == pytest.approx(2 * d.mean())
    assert tabla.loc["iql_muestreada", "semanas_hasta_encontrar_censurada_dif"] == pytest.approx(-d.mean())
    assert np.isnan(tabla.loc["criterio", "aciertos_pct_dif"])  # el criterio no se compara consigo mismo
    assert list(tabla.index).count("criterio") == 1  # la referencia repetida en las dos corridas cuenta una vez
    texto = salida.with_suffix(".md").read_text(encoding="utf-8")
    assert "`iql_muestreada`" in texto and "gl sobre 4 pueblos" in texto
    assert "menos cada clasificador" in texto
    assert (tmp_path / "salida" / "e1_pareado_iql_vs_clasificadores.csv").exists()


def test_sin_columna_censurada_se_anota_y_no_se_inventa(tmp_path):
    carpeta = tmp_path / "c"
    carpeta.mkdir()
    pd.DataFrame(_filas("criterio", [1, 2, 3], censurada=False) + _filas("x", [2, 3, 5], 0, censurada=False)).to_csv(
        carpeta / "metricas.csv", index=False
    )
    modulo.main([str(carpeta), "--salida", str(tmp_path / "s")])
    texto = (tmp_path / "s.md").read_text(encoding="utf-8")
    assert "Demora censurada" not in texto.split("\n\n")[1]
    assert "no se muestra" in texto


def test_referencia_inexistente_falla_claro(tmp_path):
    a, _ = _corridas(tmp_path)
    with pytest.raises(ValueError, match="no está en las métricas"):
        modulo.main([str(a), "--contra", "nada", "--salida", str(tmp_path / "s")])
