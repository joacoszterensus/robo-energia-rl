import csv
import importlib.util
from pathlib import Path

import yaml

from robo_energia.historial import DatasetHistorial

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("entrenar_pueblo", RAIZ / "scripts" / "entrenar_pueblo.py")
modulo = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(modulo)


def _leer(ruta):
    with Path(ruta).open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def _sin_segundos(filas):
    """Las filas de métricas sin la columna de tiempo, que cambia en cada corrida."""
    sin_tiempo = []
    for fila in filas:
        copia = dict(fila)
        del copia["segundos"]
        sin_tiempo.append(copia)
    return sin_tiempo


def test_script_entrena_evalua_y_reevalua(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(tmp_path / "hist"), semillas=[0], hilos=1)
    ruta_config = tmp_path / "config.yaml"
    ruta_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    corrida = modulo.main([
        "--config", str(ruta_config), "--pasos", "2", "--dispositivo", "cpu",
        "--raiz-runs", str(tmp_path / "runs"), "--sin-copia",
    ])

    registrada = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    assert {"commit", "semilla", "dirty", "entorno"} <= set(registrada)
    assert registrada["entorno"]["dispositivo"] == "cpu"
    for nombre in ("normalizador.json", "entrenamiento.csv", "metricas.csv", "resumen.csv", "valores.csv",
                   "modelos/bc_s0.pt", "modelos/dqn_s0.pt", "modelos/iql_s0.pt"):
        assert (corrida / nombre).exists(), nombre

    metricas = _leer(corrida / "metricas.csv")
    politicas = {
        "azar", "criterio", "criterio_e0", "oraculo", "bc_greedy", "bc_muestreada", "iql_greedy", "iql_muestreada",
        "iql_argmax_q", "dqn_greedy",
    }
    por_politica = {}
    for fila in metricas:
        assert fila["politica"] not in por_politica
        por_politica[fila["politica"]] = float(fila["aciertos_pct"])
    assert set(por_politica) == politicas
    assert por_politica["oraculo"] >= por_politica["azar"]
    for fila in _leer(corrida / "entrenamiento.csv"):
        assert "seg_por_paso" in fila

    antes = _sin_segundos(metricas)
    modulo.main(["--reevaluar", str(corrida), "--sin-copia"])
    despues = _sin_segundos(_leer(corrida / "metricas.csv"))
    assert antes == despues


def test_corrida_registra_la_escala_y_copia_con_el_nombre_configurado(tmp_path, escribir_historial, monkeypatch):
    historial = tmp_path / "hist"
    escribir_historial(historial)
    ruta_config = tmp_path / "config.yaml"
    config = yaml.safe_load((RAIZ / "configs" / "e6_recompensa_cobro.yaml").read_text(encoding="utf-8"))
    config.update(historial="hist", semillas=[0], hilos=1)
    ruta_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)

    corrida = modulo.main(["--config", str(ruta_config), "--pasos", "2", "--dispositivo", "cpu"])

    assert corrida.name.endswith("_e6_recompensa_cobro")
    registrada = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    dataset = DatasetHistorial(historial, recompensa="cobro", escala_recompensa=None)
    assert registrada["escala_recompensa"] == dataset.escala_recompensa
    copia = tmp_path / "outputs" / "results" / "e6_recompensa_cobro.csv"
    assert copia.read_bytes() == (corrida / "resumen.csv").read_bytes()
