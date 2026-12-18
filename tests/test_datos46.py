"""Máscara, submuestra y compatibilidad de las dos entradas de entrenamiento (#46)."""

import importlib
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
import yaml
from threadpoolctl import threadpool_limits

from robo_energia import registro
from robo_energia.datos import Normalizador
from robo_energia.evaluacion import politicas_de_modelo
from robo_energia.historial import DatasetHistorial, config_criterio_de, parametros_pueblo, splits_efectivos
from robo_energia.metodos import cargar_modelo
from robo_energia.metodos import clasificador
from robo_energia.pueblo import Observacion

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCRIPTS = ("entrenar_clasificador", "entrenar_pueblo")


def _cargar_script(nombre):
    """Carga scripts/<nombre>.py como módulo, como el resto de los tests de scripts."""
    espec = importlib.util.spec_from_file_location(nombre, Path(__file__).resolve().parents[1] / "scripts" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(espec)
    espec.loader.exec_module(modulo)
    return modulo

def _ajustar_original(cls, matriz, nombres, tipos):
    """Estadísticas de referencia de los tres tipos anteriores a #46."""
    centro, escala = [], []
    for j, nombre in enumerate(nombres):
        tipo = tipos[nombre]
        if tipo == "identidad":
            centro.append(0.0)
            escala.append(1.0)
            continue
        columna = matriz[:, j].astype(np.float64)
        if tipo == "log_z":
            columna = np.log1p(columna)
        desvio = float(columna.std())
        centro.append(float(columna.mean()))
        escala.append(desvio if desvio >= 1e-8 else 1.0)
    return cls(tuple(nombres), tuple(tipos[nombre] for nombre in nombres), tuple(centro), tuple(escala))


def _aplicar_original(normalizador, x):
    log = [j for j, tipo in enumerate(normalizador.tipos) if tipo == "log_z"]
    if isinstance(x, torch.Tensor):
        centro = torch.tensor(normalizador.centro, dtype=torch.float64, device=x.device)
        escala = torch.tensor(normalizador.escala, dtype=torch.float64, device=x.device)
        y = x.to(torch.float64)
        if log:
            y = y.clone()
            y[..., log] = torch.log1p(y[..., log])
        return ((y - centro) / escala).to(torch.float32)
    y = np.array(x, dtype=np.float64)
    if log:
        y[..., log] = np.log1p(y[..., log])
    return ((y - np.array(normalizador.centro)) / np.array(normalizador.escala)).astype(np.float32)


def _splits_original(manifiesto, pueblos_validacion, *, pueblos_ajuste):
    assert pueblos_ajuste is None
    splits = manifiesto["splits"]
    n_val = min(pueblos_validacion, len(splits["entrenamiento"]) - 1)
    return {
        "entrenamiento": splits["entrenamiento"][:-n_val], "validacion": splits["entrenamiento"][-n_val:],
        "test": splits["test"],
    }


def _config_chica(script, historial):
    nombre = "clasificador_e005" if script == "entrenar_clasificador" else "pueblo_e005"
    config = registro.cargar_config(CONFIGS / f"{nombre}.yaml")
    config.update(historial=str(historial), pueblos_validacion=2, semillas=[0], hilos=1)
    if script == "entrenar_pueblo":
        config.update(dispositivo="cpu", metodos={"bc": {"tipo": "bc"}, "iql": {"tipo": "iql"}})
        config["entrenamiento"].update(pasos=4, cada=2, cada_checkpoint=2)
        config["evaluacion"]["sin_revisita"] = True
    return config


def _correr(modulo, config, carpeta):
    carpeta.mkdir()
    ruta = carpeta / "config.yaml"
    ruta.write_text(yaml.safe_dump(config), encoding="utf-8")
    return modulo.main(["--config", str(ruta), "--raiz-runs", str(carpeta), "--sin-copia"])


def _puntajes_clasificador(corrida, crudas):
    puntajes = {}
    with threadpool_limits(limits=1):
        for ruta in (corrida / "modelos").glob("*.joblib"):
            for nombre, politica in joblib.load(ruta).items():
                assert "indices_ocultos" not in vars(politica)
                puntajes[ruta.name, nombre] = politica.puntajes(crudas).tobytes()
    return puntajes


@pytest.mark.parametrize("script", SCRIPTS)
def test_sin_mascara_ni_submuestra_igual_bit_a_bit(script, tmp_path, escribir_historial, monkeypatch):
    historial = tmp_path / "historial"
    manifiesto = escribir_historial(historial, entrenamiento=(5, 7, 6, 8))
    modulo = _cargar_script(script)
    config = _config_chica(script, historial)
    crudas = clasificador.armar_dataset(historial, "entrenamiento", [6]).features
    nueva = _correr(modulo, config, tmp_path / "nueva")

    with monkeypatch.context() as parches:
        parches.setattr(modulo, "splits_efectivos", _splits_original)
        parches.setattr(Normalizador, "ajustar", classmethod(_ajustar_original))
        parches.setattr(Normalizador, "aplicar", _aplicar_original)
        parches.setattr(clasificador, "_ocultar_columnas", lambda crudas, _: crudas)
        anterior = _correr(modulo, config, tmp_path / "anterior")
        if script == "entrenar_clasificador":
            puntajes_anteriores = _puntajes_clasificador(anterior, crudas)

    assert (nueva / "normalizador.json").read_bytes() == (anterior / "normalizador.json").read_bytes()
    for corrida in (nueva, anterior):
        assert registro.cargar_config(corrida / "config.yaml")["splits_efectivos"] == {
            "entrenamiento": [5, 7], "validacion": [6, 8], "test": [99],
        }
    if script == "entrenar_clasificador":
        assert _puntajes_clasificador(nueva, crudas) == puntajes_anteriores
        for ruta in (nueva / "modelos").glob("*.joblib"):
            assert ruta.read_bytes() == (anterior / "modelos" / ruta.name).read_bytes()
        for nombre in ("metricas.csv", "resumen.csv", "empates.csv", "clasificacion.csv"):
            assert registro._filas_sin_tiempo(nueva / nombre) == registro._filas_sin_tiempo(anterior / nombre)
    else:
        assert registro.diferencias_entre_corridas(nueva, anterior) == []
        for ruta in (nueva / "modelos").glob("*.pt"):
            metodo, normalizador, _ = cargar_modelo(ruta, nombres_features=manifiesto["features"])
            previo, norm_original, _ = cargar_modelo(anterior / "modelos" / ruta.name)
            con_red = torch.from_numpy(normalizador.aplicar(crudas)).unsqueeze(0)
            sin_cambios = torch.from_numpy(_aplicar_original(norm_original, crudas)).unsqueeze(0)
            with torch.no_grad():
                pred = metodo.pi.red_puntajes(con_red, torch.ones(1))
                esperada = previo.pi.red_puntajes(sin_cambios, torch.ones(1))
            assert pred.numpy().tobytes() == esperada.numpy().tobytes()


def test_normalizador_oculta_numpy_y_torch(tmp_path):
    matriz = np.array([[12, -np.inf, 4], [15, np.nan, 5]], dtype=np.float64)
    nombres = ("consumo", "denuncia", "previas")
    tipos = {"previas": "identidad", "denuncia": "oculta", "consumo": "log_z"}
    normalizador = Normalizador.ajustar(matriz, nombres, tipos)
    ruta = tmp_path / "normalizador.json"
    normalizador.guardar(ruta)
    normalizador = Normalizador.cargar(ruta)
    assert normalizador.nombres == nombres and normalizador.tipos == ("log_z", "oculta", "identidad")
    assert normalizador.indices_ocultos == (1,)
    assert normalizador.centro[1] == 0 and normalizador.escala[1] == 1
    np.testing.assert_array_equal(normalizador.aplicar(matriz[None, ...]), [[[-1, 0, 4], [1, 0, 5]]])
    entrada = torch.from_numpy(matriz).unsqueeze(0)
    salida = normalizador.aplicar(entrada)
    torch.testing.assert_close(salida, torch.tensor([[[-1., 0., 4.], [1., 0., 5.]]]))
    assert torch.isneginf(entrada[0, 0, 1]) and torch.isnan(entrada[0, 1, 1])


@pytest.mark.parametrize("script", SCRIPTS)
def test_mascara_y_submuestra_en_checkpoint(script, tmp_path, escribir_historial):
    historial = tmp_path / "historial"
    manifiesto = escribir_historial(historial, entrenamiento=(5, 7, 6, 8), test=(99, 100))
    modulo = _cargar_script(script)
    config = _config_chica(script, historial)
    config["normalizacion"]["denuncia_semana"] = "oculta"
    config["pueblos_ajuste"] = 1
    corrida = _correr(modulo, config, tmp_path / "runs")
    registrada = registro.cargar_config(corrida / "config.yaml")
    assert registrada["pueblos_ajuste"] == 1
    assert registrada["splits_efectivos"] == {"entrenamiento": [5], "validacion": [6, 8], "test": [99, 100]}

    datos = clasificador.armar_dataset(historial, "entrenamiento", [5])
    normalizador = Normalizador.cargar(corrida / "normalizador.json")
    assert normalizador.nombres == tuple(manifiesto["features"]) == datos.nombres_features
    oculta = normalizador.nombres.index("denuncia_semana")
    assert normalizador.indices_ocultos == (oculta,)
    crudas = datos.features
    cambiadas = crudas.copy()
    cambiadas[:, oculta] = np.linspace(-1e9, 1e9, len(crudas))

    if script == "entrenar_clasificador":
        esperado = Normalizador.ajustar(datos.features, datos.nombres_features, config["normalizacion"])
        assert normalizador == esperado
        with threadpool_limits(limits=1):
            for tipo in ("logistica", "gbm"):
                politicas = joblib.load(corrida / "modelos" / f"{tipo}_s0.joblib")
                for politica in politicas.values():
                    assert politica.indices_ocultos == (oculta,)
                    if tipo == "logistica":
                        assert politica.normalizador == normalizador
                        assert politica.clasificador.coef_[0, oculta] == 0
                    else:
                        assert not politica.clasificador._bin_mapper.bin_thresholds_[oculta].size
                    if politica.regresor is not None:
                        assert not politica.regresor._bin_mapper.bin_thresholds_[oculta].size
                    assert politica.probabilidades(crudas).tobytes() == politica.probabilidades(cambiadas).tobytes()
                    assert politica.puntajes(crudas).tobytes() == politica.puntajes(cambiadas).tobytes()
    else:
        dataset = DatasetHistorial(historial, "entrenamiento", semillas=[5])
        assert normalizador == Normalizador.ajustar(
            dataset.matriz_features(), datos.nombres_features, config["normalizacion"],
        )
        for ruta in [*(corrida / "modelos").glob("*.pt"), *(corrida / "checkpoints").glob("*.pt")]:
            metodo, guardado, meta = cargar_modelo(ruta, nombres_features=datos.nombres_features)
            assert guardado == normalizador
            politicas = politicas_de_modelo(meta["nombre"], meta["tipo"], metodo, guardado, 0, ["greedy"])
            fabrica, _ = politicas[f"{meta['nombre']}_greedy"]
            disponibles = np.ones(len(crudas), dtype=bool)
            assert fabrica(None, 6).elegir(Observacion(crudas, disponibles, 3)) == fabrica(None, 6).elegir(
                Observacion(cambiadas, disponibles, 3),
            )


@pytest.mark.parametrize("valor", [0, -1, 3, True, "1", 1.0])
def test_pueblos_ajuste_rechaza_valores_invalidos(valor):
    manifiesto = {"splits": {"entrenamiento": [5, 7, 6], "test": [99]}}
    with pytest.raises(ValueError, match="pueblos_ajuste debe ser un entero entre 1 y 2"):
        splits_efectivos(manifiesto, 1, pueblos_ajuste=valor)


def test_submuestra_no_se_puede_evaluar_en_test():
    config = {"pueblos_ajuste": 1, "congelada": True, "hash_config": "registrado"}
    with pytest.raises(ValueError, match="En test.*pueblos_ajuste"):
        registro.revisar_protocolo(config, None, "test", [])


def test_configs_de_datos46_son_coherentes():
    original = registro.cargar_config(CONFIGS / "clasificador_prod_e005.yaml")
    denuncias = {"denuncia_semana", "denuncias_4_semanas", "denuncias_12_semanas"}
    balance = {"balance_transformador_kwh", "balance_disponible"}
    mascaras = {"sin_denuncia": denuncias, "sin_balance": balance, "sin_ambas": denuncias | balance}
    tamanos = {"ajuste01": 1, "ajuste03": 3, "ajuste10": 10, "ajuste25": 25}
    for brazo in ("base", "balance_degradado", *mascaras, *tamanos):
        config = registro.cargar_config(CONFIGS / f"datos46_{brazo}.yaml")
        assert config["nombre"] == f"datos46_{brazo}"
        assert config["semillas"] == [0, 1, 2] and config["pueblos_validacion"] == 10
        assert "soporte" not in config and config["congelada"] is False
        assert config.get("pueblos_ajuste") == tamanos.get(brazo)
        assert config["clasificadores"] == original["clasificadores"] and config["regresor"] == original["regresor"]
        assert config["normalizacion"] == dict(original["normalizacion"], **dict.fromkeys(mascaras.get(brazo, ()), "oculta"))
        variante = "prod_degradado_e005" if brazo == "balance_degradado" else "prod_e005"
        assert Path(config["historial"]).name == variante

    produccion = registro.cargar_config(CONFIGS / "historial_produccion.yaml")
    degradado = registro.cargar_config(CONFIGS / "historial_produccion_degradado.yaml")
    assert degradado["semillas"] == produccion["semillas"]
    assert config_criterio_de(degradado, "prod_degradado_e005") == config_criterio_de(produccion, "prod_e005")
    actual = parametros_pueblo(produccion, CONFIGS.parent, "prod_e005")
    esperado = dict(actual, n_transformadores=20, casas_por_transformador=100, ruido_balance_relativo=0.05)
    assert parametros_pueblo(degradado, CONFIGS.parent, "prod_degradado_e005") == esperado


def test_configs_de_iql_de_datos46_cambian_solo_el_brazo():
    """#46 con IQL: prod_e005_fino con solo IQL a 4.000 pasos y la misma máscara, tamaño o historial que el clasificador."""
    fino = registro.cargar_config(CONFIGS / "prod_e005_fino.yaml")
    for ruta in sorted(CONFIGS.glob("datos46_iql_*.yaml")):
        brazo = ruta.stem.removeprefix("datos46_iql_")
        config = registro.cargar_config(ruta)
        clasificador = registro.cargar_config(CONFIGS / f"datos46_{brazo}.yaml")
        assert config["nombre"] == f"datos46_iql_{brazo}" and config["congelada"] is False
        assert config["metodos"] == {"iql": fino["metodos"]["iql"]}
        sin_corte = {k: v for k, v in fino["entrenamiento"].items() if k != "corte"}
        assert config["entrenamiento"] == dict(sin_corte, pasos=4000, cada_checkpoint=None)
        assert config["historial"] == clasificador["historial"]
        assert config.get("pueblos_ajuste") == clasificador.get("pueblos_ajuste")
        assert config["normalizacion"] == clasificador["normalizacion"]
        assert config["evaluacion"] == dict(fino["evaluacion"], modos=["greedy"])
        for clave in ("pueblos_validacion", "recompensa", "semillas", "dispositivo", "hilos", "trabajos"):
            assert config[clave] == fino[clave], clave
    assert len(list(CONFIGS.glob("datos46_iql_*.yaml"))) == 9
