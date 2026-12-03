import hashlib
import importlib.util
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from robo_energia.historial import parametros_pueblo
from robo_energia.pueblo import ConfiguracionPueblo
from robo_energia.registro import cargar_config

RAIZ = Path(__file__).resolve().parent.parent
_ESPEC = importlib.util.spec_from_file_location("descargar_ecd_uy", RAIZ / "scripts" / "descargar_ecd_uy.py")
ecd = importlib.util.module_from_spec(_ESPEC)
_ESPEC.loader.exec_module(ecd)


def _epoch(mes, dia, hora=0):
    return int(datetime(2019, mes, dia, hora, tzinfo=timezone.utc).timestamp())


def _escribir_tar(ruta, filas):
    contenido = "datetime,id,value\n"
    for fecha, id_hogar, valor in filas:
        contenido += f"{fecha},{id_hogar},{valor}\n"
    datos = contenido.encode("utf-8")
    with tarfile.open(ruta, "w:gz") as tar:
        miembro = tarfile.TarInfo("mediciones/consumo.csv")
        miembro.size = len(datos)
        tar.addfile(miembro, io.BytesIO(datos))
    return ruta


def _configurar(tmp_path, monkeypatch, raiz_runs):
    for variable, valor in {
        "CRUDOS": tmp_path / "crudos", "PROCESADOS": tmp_path / "procesados", "RAIZ_RUNS": raiz_runs,
        "MESES_FUENTE": (201901, 201902), "MESES_COMPLETOS": (201901, 201902), "N_HOGARES": 2, "N_TEST": 1,
    }.items():
        monkeypatch.setattr(ecd, variable, valor)


def _mock_figshare(monkeypatch, archivos):
    api = {}
    articulos = []
    descargas = []
    for numero, ruta in enumerate(archivos, start=1):
        url = f"https://figshare.invalid/{ruta.name}"
        contenido = ruta.read_bytes()
        api[url] = contenido
        articulos.append({"title": ruta.name if ruta.suffix != ".csv" else "Customer metadata", "id": numero})
        # Como en Figshare: el archivo del artículo THC-consumption_data_AAAAMM se llama sin "THC-".
        api[f"{ecd.API}/articles/{numero}"] = json.dumps({"files": [{
            "name": ruta.name.removeprefix("THC-"), "computed_md5": hashlib.md5(contenido).hexdigest(),
            "size": len(contenido), "download_url": url,
        }]}).encode()
    api[f"{ecd.API}/collections/{ecd.COLECCION}/articles?page_size=100"] = json.dumps(articulos).encode()

    def abrir(url, *, timeout):
        assert timeout > 0
        if url.startswith("https://figshare.invalid/"):
            descargas.append(url.rsplit("/", 1)[1])
        return io.BytesIO(api[url])

    monkeypatch.setattr(ecd, "urlopen", abrir)
    return descargas


def _sin_red(url, **kwargs):
    raise AssertionError(f"Se intentó abrir {url}")


def _preparar_sintetico(tmp_path, monkeypatch, raiz_runs):
    _configurar(tmp_path, monkeypatch, raiz_runs)
    enero, febrero = [], []
    for id_hogar, kwh_enero, kwh_febrero in (
        ("001", 1, 0), ("002", 0, 2), ("003", 1, 1), ("004", 0, 0), ("005", 1, 1),
    ):
        for intervalo in range(31 * 96):
            fecha = _epoch(1, 1, 3) + intervalo * 900
            filas = enero if fecha < _epoch(2, 1) else febrero
            valor = 11 if (id_hogar, intervalo) == ("001", 0) else kwh_enero
            filas.append((fecha, id_hogar, valor))
        # 2554 registros es el mínimo válido para febrero de 2019.
        for intervalo in range(2554 if id_hogar in {"002", "003"} else 28 * 96):
            fecha = _epoch(2, 1, 3) + intervalo * 900
            valor = 11 if (id_hogar, intervalo) == ("003", 0) else kwh_febrero
            febrero.append((fecha, id_hogar, valor))
    archivos = []
    for mes, filas in zip(ecd.MESES_FUENTE, (enero, febrero)):
        archivos.append(_escribir_tar(tmp_path / f"{ecd.PREFIJO_THC}{mes}.csv.tar.gz", filas))
    clientes = tmp_path / "customers.csv"
    clientes.write_text(
        "customer_id,tariff,department\n001,TCBT,Montevideo\n002,TRS,Canelones\n003,TCB,Salto\n004,TCB,Rocha\n",
        encoding="utf-8",
    )
    archivos.append(clientes)
    return archivos, _mock_figshare(monkeypatch, archivos)


def test_agrega_tar_por_mes_de_montevideo(tmp_path, monkeypatch):
    monkeypatch.setattr(ecd, "BLOQUE_CSV", 60)
    ruta = _escribir_tar(tmp_path / "consumo.tar.gz", [
        (_epoch(1, 31, 23), "001", 1.5),
        (_epoch(2, 1, 1), "001", 2.5),
        (_epoch(2, 1, 3), "001", 0),
        (_epoch(2, 1, 4), "001", 11),
        (_epoch(2, 1, 1), "002", 10),  # Falta este hogar en febrero.
    ])
    datos = ecd.agregar_tar(ruta).to_pandas().set_index(["id", "mes"])
    assert datos.to_dict("index") == {
        ("001", 201901): {"kwh": 4.0, "n_registros": 2, "n_ceros": 0, "n_outliers": 0},
        ("001", 201902): {"kwh": 0.0, "n_registros": 2, "n_ceros": 1, "n_outliers": 1},
        ("002", 201901): {"kwh": 10.0, "n_registros": 1, "n_ceros": 0, "n_outliers": 0},
    }


def test_cada_grupo_alcanza_para_un_pueblo_sin_reposicion():
    config = cargar_config(RAIZ / "configs" / "historial.yaml")
    n_casas = ConfiguracionPueblo(**parametros_pueblo(config, RAIZ)).n_casas
    assert min(ecd.N_TEST, ecd.N_HOGARES - ecd.N_TEST) >= n_casas


def test_cuenta_lecturas_invalidas_sin_sumarlas(tmp_path):
    fecha = _epoch(1, 2)
    filas = []
    for intervalo, valor in enumerate(("", -1, "inf", 0, 2)):
        filas.append((fecha + intervalo * 900, "001", valor))
    ruta = _escribir_tar(tmp_path / "consumo.tar.gz", filas)
    assert ecd.agregar_tar(ruta).to_pylist() == [
        {"id": "001", "mes": 201901, "kwh": 2.0, "n_registros": 5, "n_ceros": 1, "n_outliers": 3},
    ]


def test_listar_muestra_metadatos_sin_bajar_archivos(tmp_path, monkeypatch, capsys):
    archivos, descargas = _preparar_sintetico(tmp_path, monkeypatch, tmp_path / "runs")
    ecd.main(["--listar"])
    assert not descargas
    assert not ecd.CRUDOS.exists()
    esperadas = ["mes\tbytes\tmd5"]
    for mes, ruta in zip(ecd.MESES_FUENTE, archivos[:2]):
        esperadas.append(f"{mes}\t{ruta.stat().st_size}\t{hashlib.md5(ruta.read_bytes()).hexdigest()}")
    assert capsys.readouterr().out.splitlines() == esperadas


def test_descarga_rechaza_md5_incorrecto(tmp_path, monkeypatch):
    monkeypatch.setattr(ecd, "urlopen", lambda url, **kwargs: io.BytesIO(b"consumo"))
    destino = tmp_path / "consumo.tar.gz"
    with pytest.raises(ValueError, match="MD5"):
        ecd.descargar({"url": "https://figshare.invalid/tar", "bytes": 7, "md5": "0" * 32}, destino)
    assert not list(tmp_path.iterdir())


def test_reanuda_y_consolida_con_hogares_disjuntos(tmp_path, monkeypatch):
    archivos, descargas = _preparar_sintetico(tmp_path, monkeypatch, tmp_path / "runs")
    ecd.main(["--meses", "201901"])
    assert descargas == ["customers.csv", archivos[0].name]
    assert not list(ecd.CRUDOS.glob("*.tar.gz"))
    ecd.main([])
    assert descargas == ["customers.csv", archivos[0].name, archivos[1].name]
    assert not list(ecd.CRUDOS.glob("*.tar.gz"))

    monkeypatch.setattr(ecd, "urlopen", _sin_red)
    assert ecd.main([]) is None
    corrida = ecd.main(["--consolidar"])
    config = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    assert config["semilla"] == ecd.SEMILLA
    assert config["commit"]
    md5_fuentes = {}
    for ruta in archivos:
        md5_fuentes[ruta.name] = hashlib.md5(ruta.read_bytes()).hexdigest()
    assert config["md5_fuentes"] == md5_fuentes
    md5_agregados = {}
    for ruta in ecd.PROCESADOS.glob("mensual_*.parquet"):
        md5_agregados[ruta.name] = hashlib.md5(ruta.read_bytes()).hexdigest()
    assert config["md5_agregados_mensuales"] == md5_agregados

    hogares = pd.read_parquet(ecd.PROCESADOS / "hogares.parquet")
    entrenamiento = set(hogares.loc[hogares["grupo"] == "entrenamiento", "id"])
    test = set(hogares.loc[hogares["grupo"] == "test", "id"])
    assert len(entrenamiento) == len(test) == 1
    assert entrenamiento.isdisjoint(test)
    assert entrenamiento | test == {"001", "002"}
    assert hogares.set_index("id").loc["001", "tarifa"] == "TCBT"

    consumo = pd.read_parquet(ecd.PROCESADOS / "consumo_mensual.parquet").set_index(["id", "mes"])
    assert consumo["kwh"].to_dict() == {("001", 201901): 2975.0, ("001", 201902): 0.0,
                                        ("002", 201901): 0.0, ("002", 201902): 5108.0}
    assert consumo.loc[("001", 201901), "n_registros"] == 31 * 96
    assert consumo.loc[("001", 201901), "n_outliers"] == 1
    estadisticas = pd.read_csv(ecd.PROCESADOS / "estadisticas.csv")
    valores = estadisticas[estadisticas["mes_calendario"].isna()].set_index("metrica")["valor"]
    assert valores["hogares_descartados_cobertura"] == 1
    assert valores["hogares_descartados_media_cero"] == 1
    assert valores["hogares_descartados_sin_metadatos"] == 1
    assert valores["meses_en_cero_pct"] == 50
    assert valores["registros_outliers_muestra"] == 1
    assert valores["registros_outliers_totales"] == 2
    ecd.main(["--consolidar"])
    pd.testing.assert_frame_equal(hogares, pd.read_parquet(ecd.PROCESADOS / "hogares.parquet"))
