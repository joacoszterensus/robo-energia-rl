import csv
import importlib.util
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("generar_historial", RAIZ / "scripts" / "generar_historial.py")
modulo = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(modulo)


def _leer(ruta):
    with ruta.open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def test_calibrar_entrada_deja_las_tablas_de_la_corrida(tmp_path, monkeypatch):
    dinamica = yaml.safe_load((RAIZ / "configs" / "pueblo_dinamica.yaml").read_text(encoding="utf-8"))
    pueblo = {
        **dinamica["pueblo"], "n_transformadores": 5, "casas_por_transformador": 20, "semanas_por_anio": 12,
        "reponer_ladrones": False, "tasa_salida_ladrones": 0.05,
    }
    base = tmp_path / "pueblo.yaml"
    base.write_text(yaml.safe_dump({"pueblo": pueblo}), encoding="utf-8")
    config = {
        "pueblo_base": str(base),
        "pueblo_overrides": {"anios": 2},
        "semillas": {"criterio": 7, "entrenamiento": {"inicio": 5, "n": 12}, "test": {"inicio": 99, "n": 1}},
        "criterio": {"peso_denuncia": 2.0, "peso_antecedente": 1.0, "peso_zona": 0.1, "peso_memoria": 2.0,
                     "temperatura": 0.05},
        "variantes": {"prod": {"epsilon": 0.05}},
        "calibracion_entrada": {"variante": "prod", "objetivo": 5.0, "tolerancia": 1.0, "tasas": [0.0, 0.05]},
    }
    ruta = tmp_path / "historial.yaml"
    ruta.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)

    modulo.main(["--config", str(ruta), "--calibrar-entrada", "--procesos", "1", "--sin-copia"])

    corridas = list((tmp_path / "runs").glob("*_calibracion_entrada"))
    assert len(corridas) == 1
    assert (corridas[0] / "metricas.csv").exists()
    resumen = _leer(corridas[0] / "calibracion_entrada.csv")
    assert len(resumen) == 2
    elegidas = 0
    for fila in resumen:
        if fila["elegida"] == "True":
            elegidas += 1
    assert elegidas == 1
    politicas = set()
    for fila in _leer(corridas[0] / "referencias.csv"):
        politicas.add(fila["politica"])
        assert fila["prevalencia_final_pct"] != ""
    assert politicas == {"azar", "criterio", "criterio_e0", "oraculo"}
