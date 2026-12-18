"""Tabla de #46 con diferencias conocidas y semillas de modelo desbalanceadas."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from robo_energia.analisis import tabla_valor_datos

_ESPEC = importlib.util.spec_from_file_location(
    "valor_datos", Path(__file__).resolve().parents[1] / "scripts" / "valor_datos.py",
)
_MODULO = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(_MODULO)
main = _MODULO.main

POLITICA = "clf_logistica_valor_sin_revisita"


def _fila(politica, pueblo, aciertos, modelo=None):
    return {
        "politica": politica, "semilla_pueblo": pueblo, "semilla_modelo": modelo,
        "aciertos_pct": aciertos, "infractores_distintos": 2 * aciertos,
    }


def test_valor_datos_parea_pueblos_y_promedia_semillas_antes_del_ic():
    base, degradado = [], []
    for pueblo in range(1, 11):
        base.append(_fila("criterio", pueblo, 10 + pueblo))
        degradado.append(_fila("criterio", pueblo, 8 + pueblo))
        for semilla, desvio in enumerate((-1, 0, 1)):
            base.append(_fila(POLITICA, pueblo, 12 + pueblo + desvio, semilla))
            if pueblo > 1 or semilla == 1:
                degradado.append(_fila(POLITICA, pueblo, 8 + 2 * pueblo + desvio, semilla))
    degradado.append(_fila("otra", 1, 7, 0))
    tabla = tabla_valor_datos({
        "base": pd.DataFrame(base), "balance_degradado": pd.DataFrame(degradado[::-1]),
    }).set_index(["brazo", "politica"])
    fila = tabla.loc["balance_degradado", POLITICA]
    ic95 = t.ppf(.975, 9) * np.std(range(1, 11), ddof=1) / np.sqrt(10)
    for metrica, factor in (("aciertos_pct", 1), ("infractores_distintos", 2)):
        assert fila[f"{metrica}_media"] == 19 * factor
        assert fila[f"{metrica}_dif_criterio"] == 5.5 * factor
        assert fila[f"{metrica}_dif_base"] == 1.5 * factor
        for contra in ("criterio", "base"):
            assert fila[f"{metrica}_n_pueblos_{contra}"] == 10
            assert fila[f"{metrica}_ic95_{contra}"] == pytest.approx(ic95 * factor)

    criterio = tabla.loc["balance_degradado", "criterio"]
    assert criterio["aciertos_pct_dif_criterio"] == 0
    assert criterio["aciertos_pct_dif_base"] == -2 and criterio["aciertos_pct_ic95_base"] == 0
    otra = tabla.loc["balance_degradado", "otra"]
    assert otra["aciertos_pct_n_pueblos_criterio"] == 1 and np.isnan(otra["aciertos_pct_ic95_criterio"])
    assert otra["aciertos_pct_n_pueblos_base"] == 0 and np.isnan(otra["aciertos_pct_dif_base"])


def test_valor_datos_lee_rutas_explicitas_o_la_corrida_completa_mas_reciente(tmp_path):
    raiz = tmp_path / "runs"
    fecha = "20261217T192500Z"
    for sufijo, valor in (("", 10), ("_2", 20), ("_10", 30), ("_11", 40)):
        ruta = raiz / f"{fecha}_datos46_base{sufijo}"
        ruta.mkdir(parents=True)
        pd.DataFrame([_fila("criterio", 1, valor)]).to_csv(ruta / "metricas.csv", index=False)
        if sufijo != "_11":
            (ruta / "resumen.csv").touch()
    salida = tmp_path / "tabla.csv"
    main(["--raiz-runs", str(raiz), "--salida", str(salida)])
    assert pd.read_csv(salida)["aciertos_pct_media"].to_list() == [30]
    main([f"base={raiz / (fecha + '_datos46_base')}", "--salida", str(salida)])
    assert pd.read_csv(salida)["aciertos_pct_media"].to_list() == [10]


def test_valor_datos_suma_iql_al_brazo_y_deja_las_referencias_del_clasificador(tmp_path):
    raiz = tmp_path / "runs"
    fecha = "20261218T160000Z"
    for nombre, filas in (
        ("datos46_base", [_fila("criterio", p, 10) for p in range(1, 4)]
         + [_fila(POLITICA, p, 12, 0) for p in range(1, 4)]),
        ("datos46_iql_base", [_fila("criterio", p, 99) for p in range(1, 4)]
         + [_fila("iql_argmax_q_sin_revisita", p, 14 + p, s) for p in range(1, 4) for s in (0, 1)]),
    ):
        ruta = raiz / f"{fecha}_{nombre}"
        ruta.mkdir(parents=True)
        pd.DataFrame(filas).to_csv(ruta / "metricas.csv", index=False)
        (ruta / "resumen.csv").touch()
    salida = tmp_path / "tabla.csv"
    tabla = main(["--raiz-runs", str(raiz), "--salida", str(salida)]).set_index(["brazo", "politica"])

    assert set(tabla.index.get_level_values("brazo")) == {"base"}
    assert tabla.loc[("base", "criterio"), "aciertos_pct_media"] == 10
    iql = tabla.loc[("base", "iql_argmax_q_sin_revisita")]
    assert iql["aciertos_pct_media"] == 16 and iql["aciertos_pct_dif_criterio"] == 6
    assert iql["aciertos_pct_n_pueblos_criterio"] == 3


def test_valor_datos_rechaza_iql_sin_el_clasificador_del_brazo(tmp_path):
    ruta = tmp_path / "iql"
    ruta.mkdir()
    pd.DataFrame([_fila("iql_greedy", 1, 5, 0)]).to_csv(ruta / "metricas.csv", index=False)
    base = tmp_path / "base"
    base.mkdir()
    pd.DataFrame([_fila("criterio", 1, 5)]).to_csv(base / "metricas.csv", index=False)
    with pytest.raises(SystemExit):
        main([f"base={base}", f"iql_sin_balance={ruta}", "--salida", str(tmp_path / "t.csv")])
