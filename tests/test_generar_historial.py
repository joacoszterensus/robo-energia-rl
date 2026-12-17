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



def test_calibrar_entrada_copia_con_la_salida_de_la_config(tmp_path, monkeypatch):
    # #76: la variante de baja prevalencia no pisa las tablas de producción.
    dinamica = yaml.safe_load((RAIZ / "configs" / "pueblo_dinamica.yaml").read_text(encoding="utf-8"))
    pueblo = {
        **dinamica["pueblo"], "n_transformadores": 5, "casas_por_transformador": 20, "semanas_por_anio": 12,
        "reponer_ladrones": False, "tasa_salida_ladrones": 0.05, "concentracion_zonas": 2.0,
    }
    base = tmp_path / "pueblo.yaml"
    base.write_text(yaml.safe_dump({"pueblo": pueblo}), encoding="utf-8")
    config = {
        "pueblo_base": str(base),
        "pueblo_overrides": {"anios": 1},
        "semillas": {"criterio": 7, "entrenamiento": {"inicio": 5, "n": 12}, "test": {"inicio": 99, "n": 1}},
        "criterio": {"peso_denuncia": 2.0, "peso_antecedente": 1.0, "peso_zona": 0.1, "peso_memoria": 2.0,
                     "temperatura": 0.05},
        "variantes": {"baja": {"epsilon": 0.05}},
        "calibracion_entrada": {"variante": "baja", "objetivo": 1.0, "tolerancia": 0.5, "tasas": [0.0, 0.01],
                                "salida": "calibracion_entrada_baja"},
    }
    ruta = tmp_path / "historial.yaml"
    ruta.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)

    modulo.main(["--config", str(ruta), "--calibrar-entrada", "--procesos", "1", "--pueblos", "2"])

    resultados = tmp_path / "outputs" / "results"
    assert sorted(p.name for p in resultados.iterdir()) == [
        "calibracion_entrada_baja.csv", "calibracion_entrada_baja_referencias.csv",
    ]

def _config_chica(tmp_path, **extra):
    dinamica = yaml.safe_load((RAIZ / "configs" / "pueblo_dinamica.yaml").read_text(encoding="utf-8"))
    pueblo = {
        **dinamica["pueblo"], "n_transformadores": 5, "casas_por_transformador": 20, "semanas_por_anio": 12,
        "reponer_ladrones": False, "tasa_salida_ladrones": 0.05, "robo_por_casa": True,
        "usar_cambio_consumo": True, "usar_balance": True,
    }
    base = tmp_path / "pueblo.yaml"
    base.write_text(yaml.safe_dump({"pueblo": pueblo}), encoding="utf-8")
    config = {
        "pueblo_base": str(base),
        "pueblo_overrides": {"anios": 2},
        "semillas": {"criterio": 7, "entrenamiento": {"inicio": 5, "n": 12}, "test": {"inicio": 99, "n": 1}},
        "criterio": {"peso_denuncia": 2.0, "peso_antecedente": 1.0, "peso_zona": 0.1, "peso_memoria": 2.0,
                     "temperatura": 0.05, "escala_balance_kwh": 100.0},
        "variantes": {"prod": {"epsilon": 0.05}},
        **extra,
    }
    ruta = tmp_path / "historial.yaml"
    ruta.write_text(yaml.safe_dump(config), encoding="utf-8")
    return ruta


def test_barrido_denuncias_deja_una_fila_por_nivel_y_politica(tmp_path, monkeypatch):
    niveles = {
        "alto": {"denuncias_por_mil": 100.0, "pueblo": {
            "prob_denuncia_conexion_directa": 0.3, "prob_denuncia_medidor": 0.3, "prob_denuncia_sin_robo": 0.05}},
        "nulo": {"denuncias_por_mil": 0.0, "pueblo": {
            "prob_denuncia_conexion_directa": 0.0, "prob_denuncia_medidor": 0.0, "prob_denuncia_sin_robo": 0.0}},
    }
    ruta = _config_chica(tmp_path, barrido_denuncias={"variante": "prod", "niveles": niveles})
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)

    modulo.main(["--config", str(ruta), "--barrido-denuncias", "--sin-copia"])

    corridas = list((tmp_path / "runs").glob("*_barrido_denuncias"))
    assert len(corridas) == 1
    assert (corridas[0] / "metricas.csv").exists()
    resumen = _leer(corridas[0] / "barrido_denuncias.csv")
    assert len(resumen) == 8
    niveles_vistos, politicas_vistas = set(), set()
    for fila in resumen:
        niveles_vistos.add(fila["nivel"])
        politicas_vistas.add(fila["politica"])
        assert fila["pct_visitas_denunciadas_media"] != ""
    assert niveles_vistos == {"alto", "nulo"}
    assert politicas_vistas == {"azar", "criterio", "criterio_e0", "oraculo"}


def test_calibrar_criterio_usa_ajuste_y_la_salida_de_la_config(tmp_path, monkeypatch):
    calibracion = {
        "rango": [13.0, 25.0], "objetivo": 19.0, "minimo_pct_en_rango": 90.0, "salida": "otra",
        "grilla": {"peso_caida": [0.0, 1.0]},
    }
    ruta = _config_chica(tmp_path, calibracion=calibracion)
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)

    modulo.main(["--config", str(ruta), "--calibrar", "--procesos", "1"])

    assert (tmp_path / "outputs" / "results" / "otra.csv").exists()
    corridas = list((tmp_path / "runs").glob("*_calibracion_criterio"))
    assert len(corridas) == 1
    semillas = set()
    for fila in _leer(corridas[0] / "metricas.csv"):
        semillas.add(int(fila["semilla"]))
    assert semillas == set(range(5, 5 + 12 - 10))


def test_calibrar_con_pueblos_entrenamiento_usa_todo_el_split(tmp_path, monkeypatch):
    calibracion = {
        "rango": [13.0, 25.0], "objetivo": 19.0, "minimo_pct_en_rango": 90.0, "pueblos": "entrenamiento",
        "grilla": {"peso_zona": [0.0, 0.1], "efecto_vecinos": [True, False]},
    }
    ruta = _config_chica(tmp_path, calibracion=calibracion)
    monkeypatch.setattr(modulo, "RAIZ", tmp_path)

    modulo.main(["--config", str(ruta), "--calibrar", "--procesos", "1", "--sin-copia"])

    corridas = list((tmp_path / "runs").glob("*_calibracion_criterio"))
    assert len(corridas) == 1
    semillas = set()
    for fila in _leer(corridas[0] / "metricas.csv"):
        semillas.add(int(fila["semilla"]))
    assert semillas == set(range(5, 17))
