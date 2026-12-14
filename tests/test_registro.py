import csv
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from robo_energia import registro


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / ".gitignore").write_text("runs/\n", encoding="utf-8")
    (tmp_path / "fuente.txt").write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "fuente.txt"], check=True)
    subprocess.run(
        [
            "git",
            "-c", "user.name=Pruebas",
            "-c", "user.email=pruebas@example.com",
            "-c", "commit.gpgsign=false",
            "-c", "core.hooksPath=" + str(tmp_path / "sin-hooks"),
            "commit", "-qm", "Inicial",
        ],
        check=True,
    )
    return tmp_path


def test_crear_corrida_registra_config_semilla_y_commit(repo, monkeypatch):
    class Reloj:
        @staticmethod
        def now(zona):
            return datetime(2026, 11, 19, 12, 30, tzinfo=zona)

    monkeypatch.setattr(registro, "datetime", Reloj)
    config = {
        "metodo": {"nombre": "imitación"},
        "semilla": 0,
        "commit": "anterior",
        "dirty": True,
    }
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    primera = registro.crear_corrida("prueba", config, 42)
    segunda = registro.crear_corrida("prueba", config, 84)

    assert primera.parent == segunda.parent == Path("runs")
    assert primera.name == "20261119T123000Z_prueba"
    assert segunda.name == "20261119T123000Z_prueba_2"
    registrada = registro.cargar_config(primera / "config.yaml")
    entorno = registrada.pop("entorno")
    assert {"python", "numpy", "torch", "scikit_learn", "plataforma", "procesador", "dispositivo"} <= set(entorno)
    assert entorno["torch"] == torch.__version__ and entorno["dispositivo"] == "cpu"
    assert registrada == {
        "metodo": {"nombre": "imitación"},
        "semilla": 42,
        "commit": commit,
        "dirty": False,
    }
    assert registro.cargar_config(segunda / "config.yaml")["semilla"] == 84
    assert config["semilla"] == 0


def test_entorno_registra_gpu_solo_con_cuda(monkeypatch):
    assert "gpu" not in registro.entorno("cpu")
    monkeypatch.setattr(registro.torch.cuda, "get_device_name", lambda: "GPU de prueba")
    datos = registro.entorno("cuda")
    assert datos["gpu"] == "GPU de prueba" and datos["dispositivo"] == "cuda" and "cuda" in datos


@pytest.mark.parametrize(
    ("archivo", "staged"),
    [("fuente.txt", False), ("fuente.txt", True), ("nuevo.txt", False)],
)
def test_crear_corrida_detecta_cambios_en_el_repo(repo, archivo, staged):
    (repo / archivo).write_text("modificación\n", encoding="utf-8")
    if staged:
        subprocess.run(["git", "add", archivo], check=True)

    corrida = registro.crear_corrida("prueba", {}, 0, raiz=repo / "salidas")

    assert corrida.parent == repo / "salidas"
    assert registro.cargar_config(corrida / "config.yaml")["dirty"] is True


@pytest.mark.parametrize("nombre", ["", ".", "..", "../afuera", "/absoluto", r"a\b"])
def test_crear_corrida_rechaza_nombres_invalidos(tmp_path, nombre):
    with pytest.raises(ValueError, match="nombre de la corrida"):
        registro.crear_corrida(nombre, {}, 1, raiz=tmp_path / "runs")

    assert not (tmp_path / "runs").exists()


def test_crear_corrida_requiere_un_commit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)

    with pytest.raises(RuntimeError, match="commit y el estado de Git"):
        registro.crear_corrida("sin_commit", {}, 0)

    assert not (tmp_path / "runs").exists()


def test_cargar_config_requiere_un_mapa(tmp_path):
    ruta = tmp_path / "config.yaml"
    ruta.write_text("- item\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapa YAML"):
        registro.cargar_config(ruta)


def test_fijar_determinismo_prende_el_modo_determinista_y_la_variable_de_cublas(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    registro.fijar_determinismo(3)
    assert torch.are_deterministic_algorithms_enabled()
    assert registro.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    registro.os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def test_fijar_semilla_repite_numpy_python_y_torch():
    registro.fijar_semilla(42)
    esperados = (np.random.rand(), random.random(), torch.rand(3).tolist())

    registro.fijar_semilla(42)

    assert (np.random.rand(), random.random(), torch.rand(3).tolist()) == esperados


def test_guardar_metricas_serializa_y_reemplaza_filas(tmp_path):
    registro.guardar_metricas(
        tmp_path, [{"visitas": 3, "nota": "zona céntrica, norte"}, {"visitas": 6, "aciertos": 2}]
    )

    ruta = tmp_path / "metricas.csv"
    with ruta.open(encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        assert lector.fieldnames == ["visitas", "nota", "aciertos"]
        assert list(lector) == [
            {"visitas": "3", "nota": "zona céntrica, norte", "aciertos": ""},
            {"visitas": "6", "nota": "", "aciertos": "2"},
        ]

    registro.guardar_metricas(tmp_path, [])

    assert ruta.read_text(encoding="utf-8") == ""


def test_guardar_csv_une_las_columnas_en_orden_de_aparicion(tmp_path):
    ruta = tmp_path / "tabla.csv"

    registro.guardar_csv(ruta, [{"a": 1, "b": "x"}, {"a": 2, "c": 3.5}])

    assert ruta.read_text(encoding="utf-8").splitlines() == ["a,b,c", "1,x,", "2,,3.5"]


def _commitear(*archivos):
    subprocess.run(["git", "add", *archivos], check=True)
    subprocess.run(
        ["git", "-c", "user.name=Pruebas", "-c", "user.email=pruebas@example.com",
         "-c", "commit.gpgsign=false", "commit", "-qm", "Config"],
        check=True,
    )


def test_config_congelada_exige_la_marca(repo):
    ruta = repo / "config.yaml"
    ruta.write_text("congelada: false\n", encoding="utf-8")
    _commitear("config.yaml")
    with pytest.raises(ValueError, match="congelada: true"):
        registro.verificar_config_congelada(ruta, {"congelada": False})
    with pytest.raises(ValueError, match="congelada: true"):
        registro.verificar_config_congelada(ruta, {})


@pytest.mark.parametrize("agregada_al_indice", [False, True])
def test_config_congelada_exige_archivo_commiteado(repo, agregada_al_indice):
    ruta = repo / "config.yaml"
    ruta.write_text("congelada: true\n", encoding="utf-8")
    if agregada_al_indice:
        subprocess.run(["git", "add", "config.yaml"], check=True)  # en el índice, nunca commiteada
    with pytest.raises(ValueError, match="no está commiteada|cambios sin commitear"):
        registro.verificar_config_congelada(ruta, {"congelada": True})


@pytest.mark.parametrize("staged", [False, True])
def test_config_congelada_rechaza_cambios_sin_commitear(repo, staged):
    ruta = repo / "config.yaml"
    ruta.write_text("congelada: true\n", encoding="utf-8")
    _commitear("config.yaml")
    ruta.write_text("congelada: true\nhilos: 2\n", encoding="utf-8")
    if staged:
        subprocess.run(["git", "add", "config.yaml"], check=True)
    with pytest.raises(ValueError, match="cambios sin commitear"):
        registro.verificar_config_congelada(ruta, {"congelada": True})


def test_config_congelada_commiteada_y_limpia_devuelve_el_hash(repo):
    ruta = repo / "config.yaml"
    ruta.write_text("congelada: true\n", encoding="utf-8")
    _commitear("config.yaml")
    hash_config = registro.verificar_config_congelada(ruta, {"congelada": True})
    esperado = subprocess.check_output(["git", "hash-object", "config.yaml"], text=True).strip()
    assert hash_config == esperado and len(hash_config) == 40


def test_revisar_protocolo_en_validacion_solo_rechaza_pisar_una_config_congelada():
    registro.revisar_protocolo({"congelada": False}, "c.yaml", "validacion", ["pasos"])
    registro.revisar_protocolo({"congelada": True}, "c.yaml", "validacion", [])
    with pytest.raises(ValueError, match="no se pisa"):
        registro.revisar_protocolo({"congelada": True}, "c.yaml", "validacion", ["pasos"])


def test_revisar_protocolo_en_test_verifica_la_config_y_deja_el_hash(monkeypatch):
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")
    config = {"congelada": True, "evaluacion": {"pueblos_test": None}}
    registro.revisar_protocolo(config, "c.yaml", "test", [])
    assert config["hash_config"] == "abc" and config["ruta_config"] == "c.yaml"
    with pytest.raises(ValueError, match="pueblos_test"):
        registro.revisar_protocolo({"congelada": True, "evaluacion": {"pueblos_test": 2}}, "c.yaml", "test", [])


def test_revisar_protocolo_propaga_el_error_de_la_config_no_congelada():
    with pytest.raises(ValueError, match="congelada: true"):
        registro.revisar_protocolo({"congelada": False}, "c.yaml", "test", [])


def test_revisar_protocolo_al_reevaluar_pide_corrida_congelada_con_hash():
    registro.revisar_protocolo({"congelada": True, "hash_config": "abc"}, None, "test", [])
    with pytest.raises(ValueError, match="no es de una config congelada"):
        registro.revisar_protocolo({"congelada": True}, None, "test", [])


def test_test_rechaza_cada_checkpoint(monkeypatch):
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")
    con_cortes = {"congelada": True, "entrenamiento": {"cada_checkpoint": 5000}}
    with pytest.raises(ValueError, match="cada_checkpoint"):
        registro.revisar_protocolo(con_cortes, "c.yaml", "test", [])
    sin_cortes = {"congelada": True, "entrenamiento": {"cada_checkpoint": None}}
    registro.revisar_protocolo(sin_cortes, "c.yaml", "test", [])
    assert sin_cortes["hash_config"] == "abc"


def test_diferencias_entre_corridas(tmp_path):
    carpetas = []
    for nombre, segundos in (("a", "1.5"), ("b", "9.9")):
        carpeta = tmp_path / nombre
        (carpeta / "modelos").mkdir(parents=True)
        torch.save({"estado": {"w": torch.ones(3)}, "pasos": 4}, carpeta / "modelos" / "m.pt")
        (carpeta / "entrenamiento.csv").write_text("metodo,paso,seg_por_paso\niql,2,0.1\n", encoding="utf-8")
        (carpeta / "metricas.csv").write_text(f"politica,aciertos_pct,segundos\nazar,10,{segundos}\n", encoding="utf-8")
        carpetas.append(carpeta)
    a, b = carpetas
    assert registro.diferencias_entre_corridas(a, b) == []

    torch.save({"estado": {"w": torch.zeros(3)}, "pasos": 4}, b / "modelos" / "m.pt")
    assert registro.diferencias_entre_corridas(a, b) == ["modelos/m.pt"]


def test_diferencias_entre_corridas_no_da_falso_positivo(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert registro.diferencias_entre_corridas(tmp_path / "a", tmp_path / "b") != []
    assert registro.diferencias_entre_corridas(tmp_path / "x", tmp_path / "y") != []


def test_test_rechaza_dos_metodos_iguales_salvo_los_pasos(monkeypatch):
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")
    config = {"congelada": True, "metodos": {"iql": {"tipo": "iql", "beta": 10.0, "pasos": 5000},
                                             "iql_otro": {"tipo": "iql", "beta": 10.0, "pasos": 10000}}}
    with pytest.raises(ValueError, match="varios cortes"):
        registro.revisar_protocolo(config, "c.yaml", "test", [])
    config["metodos"]["iql_otro"]["beta"] = 30.0
    registro.revisar_protocolo(config, "c.yaml", "test", [])
