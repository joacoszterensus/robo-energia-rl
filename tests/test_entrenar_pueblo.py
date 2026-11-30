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
    assert {"commit", "semilla", "dirty"} <= set(registrada)
    for nombre in ("normalizador.json", "entrenamiento.csv", "metricas.csv", "resumen.csv", "valores.csv",
                   "modelos/bc_s0.pt", "modelos/dqn_s0.pt", "modelos/iql_s0.pt"):
        assert (corrida / nombre).exists(), nombre

    metricas = _leer(corrida / "metricas.csv")
    politicas = {
        "azar", "criterio", "oraculo", "bc_greedy", "bc_muestreada", "iql_greedy", "iql_muestreada",
        "iql_argmax_q", "dqn_greedy",
    }
    assert {f["politica"] for f in metricas} == politicas
    for politica in politicas:
        assert sum(f["politica"] == politica for f in metricas) == 1
    por_politica = {f["politica"]: float(f["aciertos_pct"]) for f in metricas}
    assert por_politica["oraculo"] >= por_politica["azar"]
    assert all("seg_por_paso" in f for f in _leer(corrida / "entrenamiento.csv"))

    antes = [{k: v for k, v in f.items() if k != "segundos"} for f in metricas]
    modulo.main(["--reevaluar", str(corrida), "--sin-copia"])
    despues = [{k: v for k, v in f.items() if k != "segundos"} for f in _leer(corrida / "metricas.csv")]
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
