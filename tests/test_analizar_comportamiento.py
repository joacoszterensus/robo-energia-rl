"""Tests de #44: temperatura, soporte y quintiles de greedy contra muestreada."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import t

from robo_energia import analisis
from robo_energia.evaluacion import correr_episodio, evaluar_comportamiento, pueblos_de_test, referencias


def test_metricas_por_episodio_coinciden_con_correr_episodio(tmp_path, escribir_historial):
    manifiesto = escribir_historial(tmp_path, test=(99, 100))
    crear, semillas = pueblos_de_test(manifiesto)
    fabricas = referencias(manifiesto)
    elegidas = {"azar": fabricas["azar"], "criterio": fabricas["criterio"]}
    visitas = pd.DataFrame(evaluar_comportamiento(crear, semillas, elegidas))
    desde_visitas = analisis.metricas_por_episodio(visitas)
    assert len(desde_visitas) == len(elegidas) * len(semillas)
    for fila in desde_visitas.to_dict("records"):
        metricas, _ = correr_episodio(crear(), fila["semilla_pueblo"], elegidas[fila["politica"]])
        assert fila["aciertos_pct"] == pytest.approx(metricas["aciertos_pct"])
        assert fila["infractores_distintos"] == metricas["infractores_distintos"]


def test_tabla_temperaturas_a_mano():
    valores = {
        "iql_greedy": {10: (8, 8), 11: (15, 17), 12: (9, 9)},
        "iql_muestreada": {10: (10, 14), 11: (20, 22), 12: (6, 10)},
        "iql_muestreada_t0.5": {10: (12, 14), 11: (18, 22), 12: (9, 11)},
        "bc_greedy": {10: (1, 1), 11: (2, 2), 12: (3, 3)},
    }
    filas = []
    for politica, por_pueblo in valores.items():
        for pueblo, por_semilla in por_pueblo.items():
            for semilla, valor in enumerate(por_semilla):
                filas.append({
                    "politica": politica, "semilla_modelo": semilla, "semilla_pueblo": pueblo,
                    "aciertos_pct": float(valor), "infractores_distintos": valor / 2,
                })
    tabla = analisis.tabla_temperaturas(pd.DataFrame(filas), ["iql", "bc"], [0.5, 2.0])
    assert set(tabla["metodo"]) == {"iql"}  # bc no tiene la oficial
    assert list(tabla["politica"]) == ["iql_greedy", "iql_muestreada_t0.5", "iql_muestreada"]
    assert list(tabla["temperatura"]) == [0.0, 0.5, 1.0]  # t2 no está en los datos

    oficial = tabla[tabla["politica"] == "iql_muestreada"].iloc[0]
    assert oficial["aciertos_pct_dif"] == 0
    assert oficial["aciertos_pct_media"] == pytest.approx(np.mean([12, 21, 8]))
    for politica, medias, esperado in (
        ("iql_greedy", [8, 16, 9], [-4, -5, 1]),
        ("iql_muestreada_t0.5", [13, 20, 10], [1, -1, 2]),
    ):
        fila = tabla[tabla["politica"] == politica].iloc[0]
        d = np.array(esperado, dtype=float)
        assert fila["aciertos_pct_media"] == pytest.approx(np.mean(medias))
        assert fila["aciertos_pct_dif"] == pytest.approx(d.mean())
        assert fila["aciertos_pct_ic95"] == pytest.approx(t.ppf(0.975, 2) * d.std(ddof=1) / np.sqrt(3))
        assert fila["infractores_distintos_dif"] == pytest.approx(d.mean() / 2)
        assert fila["n_pueblos"] == 3


def test_tabla_soporte_a_mano():
    visitas = pd.DataFrame({
        "politica": "p",
        "prop_criterio_e0": [0.5, 0.001, 0.01, 0.2],
        "prop_criterio": [0.5, 0.002, 0.02, 0.2],
        "n_disponibles": 10,
        "revisita": [False, True, False, False],
        "inspeccion_sin_hallazgo_reciente": [0.0, 0.5, 0.0, 0.25],
        "antecedente": [True, False, False, True],
        "memoria_sin_antecedente": [False, True, False, False],
        "hallazgo": [True, False, False, True],
    })
    tabla = analisis.tabla_soporte(visitas)
    todas = tabla[tabla["visitas"] == "todas"].iloc[0]
    primeras = tabla[tabla["visitas"] == "primeras"].iloc[0]
    assert todas["n_visitas"] == 4 and primeras["n_visitas"] == 3
    assert todas["log10_prop_relativa_e0_mediana"] == pytest.approx(np.median(np.log10([5, 0.01, 0.1, 2])))
    assert todas["prop_bajo_azar_e0_pct"] == 50
    assert todas["con_memoria_pct"] == 50
    assert todas["memoria_media"] == pytest.approx(0.1875)
    assert todas["antecedente_pct"] == 50
    assert todas["memoria_sin_antecedente_pct"] == 25
    assert todas["aciertos_pct"] == 50
    assert primeras["log10_prop_relativa_e0_mediana"] == pytest.approx(np.median(np.log10([5, 0.1, 2])))
    assert primeras["prop_bajo_azar_e0_pct"] == pytest.approx(100 / 3)
    assert primeras["con_memoria_pct"] == pytest.approx(100 / 3)
    assert primeras["aciertos_pct"] == pytest.approx(200 / 3)


def test_tabla_soporte_sin_memoria_ni_antecedente_da_nan():
    visitas = pd.DataFrame({
        "politica": "p", "prop_criterio_e0": [0.5, 0.01], "prop_criterio": [0.5, 0.02], "n_disponibles": 10,
        "revisita": [False, False], "hallazgo": [True, False],
    })
    fila = analisis.tabla_soporte(visitas).iloc[0]
    for columna in ("con_memoria_pct", "memoria_media", "antecedente_pct", "memoria_sin_antecedente_pct"):
        assert np.isnan(fila[columna])
    assert fila["aciertos_pct"] == 50


def test_tabla_quintiles_bordes_comunes():
    filas = []
    for politica, desde in (("a", 1), ("b", 11)):
        for k in range(10):
            filas.append({
                "politica": politica, "semilla_modelo": 0, "semilla_pueblo": 1, "revisita": False,
                "x": float(desde + k), "hallazgo": k % 2 == 0,
            })
    filas.append({"politica": "a", "semilla_modelo": 0, "semilla_pueblo": 1, "revisita": True, "x": 5.0, "hallazgo": True})
    filas.append({"politica": "b", "semilla_modelo": 0, "semilla_pueblo": 1, "revisita": False, "x": np.nan, "hallazgo": True})
    tabla = analisis.tabla_quintiles(pd.DataFrame(filas), ["a", "b", "no_esta"], "x")
    assert set(tabla["politica"]) == {"a", "b"}
    a = tabla[tabla["politica"] == "a"]
    b = tabla[tabla["politica"] == "b"]
    bordes = np.quantile(np.arange(1, 21), [0, 0.2, 0.4, 0.6, 0.8, 1])
    assert list(a["desde"]) == pytest.approx(list(bordes[:-1]))
    assert list(a["hasta"]) == pytest.approx(list(bordes[1:]))
    # Bordes 1; 4,8; 8,6; 12,4; 16,2; 20: a (1…10) cae en los quintiles 1 a 3 y b (11…20) en los 3 a 5.
    assert list(a["visitas"]) == [4, 4, 2, 0, 0]
    assert list(b["visitas"]) == [0, 0, 2, 4, 4]
    assert a["visitas_por_episodio"].iloc[0] == 4
    assert a["aciertos_pct"].iloc[0] == 50  # x = 1, 2, 3, 4 con hallazgo en k par: 1 y 3
    assert np.isnan(a["aciertos_pct"].iloc[3])
    assert b["aciertos_pct"].iloc[4] == 50


RAIZ = Path(__file__).resolve().parent.parent


def _cargar(nombre):
    espec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(modulo)
    return modulo


def _entrenar_chica(tmp_path, escribir_historial):
    """Corrida chica con IQL y BC que guarda checkpoints cada 2 pasos (como `_config_con_checkpoints`)."""
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    metodos = {"iql": {"tipo": "iql", "tau": 0.7, "beta": 10.0}, "bc": {"tipo": "bc"}}
    config.update(historial=str(tmp_path / "hist"), semillas=[0], hilos=1, trabajos=1, metodos=metodos)
    config["entrenamiento"]["pasos"] = 4
    config["entrenamiento"]["cada_checkpoint"] = 2
    ruta = tmp_path / "config.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    entrenar = _cargar("entrenar_pueblo")
    return entrenar.main([
        "--config", str(ruta), "--dispositivo", "cpu", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia",
    ])


@pytest.fixture
def script(tmp_path, monkeypatch):
    modulo = _cargar("analizar_comportamiento")
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)
    return modulo


def test_script_corte_y_temperaturas_de_punta_a_punta(tmp_path, escribir_historial, script):
    corrida = _entrenar_chica(tmp_path, escribir_historial)
    cortes = pd.read_csv(corrida / "corte_validacion.csv").set_index("politica")
    nueva = script.main(["--corrida", str(corrida), "--corte", "--temperaturas", "0.5", "2"])

    usados = yaml.safe_load((nueva / "config.yaml").read_text(encoding="utf-8"))["checkpoints_torch"]
    assert len(usados) == 2
    for ruta in usados:
        ruta = Path(ruta)
        metodo = ruta.stem.split("_s")[0]
        assert ruta.parent.name == "checkpoints"
        assert ruta.name.endswith(f"_p{cortes.loc[f'{metodo}_muestreada', 'paso_elegido']:06d}.pt")

    temperaturas = pd.read_csv(nueva / "temperaturas.csv")
    for metodo in ("iql", "bc"):
        del_metodo = temperaturas[temperaturas["metodo"] == metodo]
        assert list(del_metodo["temperatura"]) == [0, 0.5, 1, 2]
        oficial = del_metodo[del_metodo["temperatura"] == 1].iloc[0]
        assert oficial["aciertos_pct_media"] == pytest.approx(cortes.loc[f"{metodo}_muestreada", "valor_elegido"])

    soporte = pd.read_csv(nueva / "soporte_criterio.csv")
    for politica in ("iql_greedy", "iql_muestreada"):
        for visitas in ("todas", "primeras"):
            assert len(soporte[(soporte["politica"] == politica) & (soporte["visitas"] == visitas)]) == 1
    quintiles = pd.read_csv(nueva / "quintiles.csv")
    assert set(quintiles["variable"]) == {"factura_relativa_zona", "balance"}
    comportamiento = pd.read_csv(corrida / "comportamiento.csv")
    assert {"prop_criterio", "prop_criterio_e0", "n_disponibles"} <= set(comportamiento.columns)
    for nombre in ("temperaturas", "soporte_criterio", "quintiles"):
        assert (tmp_path / "outputs" / "results" / f"{nombre}_{corrida.name}.csv").exists()


def _rechaza(script, capsys, argumentos, mensaje):
    with pytest.raises(SystemExit):
        script.main(argumentos)
    assert mensaje in capsys.readouterr().err


def test_script_rechaza_opciones_invalidas(tmp_path, escribir_historial, script, capsys):
    corrida = _entrenar_chica(tmp_path, escribir_historial)
    base = ["--corrida", str(corrida)]
    _rechaza(script, capsys, base + ["--temperaturas", "0"], "finitos mayores que 0")
    _rechaza(script, capsys, base + ["--temperaturas", "nan"], "finitos mayores que 0")
    _rechaza(script, capsys, base + ["--temperaturas", "0.5", "0.5"], "repetida")
    _rechaza(script, capsys, base + ["--temperaturas", "1.0000001"], "indistinguible de 1")

    (corrida / "corte_validacion.csv").unlink()
    _rechaza(script, capsys, base + ["--corte"], "corte_validacion.csv")

    config = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    config["evaluacion"]["split"] = "test"
    (corrida / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    _rechaza(script, capsys, base + ["--temperaturas", "0.5"], "#62")
    _rechaza(script, capsys, base + ["--corte"], "#62")


def test_script_en_test_no_escribe_las_tablas_de_44(tmp_path, escribir_historial, script):
    corrida = _entrenar_chica(tmp_path, escribir_historial)
    config = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    config["evaluacion"]["split"] = "test"
    (corrida / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    nueva = script.main(["--corrida", str(corrida)])
    assert (nueva / "resumen.csv").exists()
    for nombre in ("soporte_criterio", "quintiles", "temperaturas"):
        assert not (nueva / f"{nombre}.csv").exists()
