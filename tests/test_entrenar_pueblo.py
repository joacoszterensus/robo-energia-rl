import csv
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from conftest import PARAMETROS_CHICO, tipos_de
from robo_energia import registro
from robo_energia.datos import Normalizador
from robo_energia.evaluacion import METRICAS_CORTE
from robo_energia.historial import DatasetHistorial, parametros_pueblo
from robo_energia.metodos import cargar_modelo, crear_metodo
from robo_energia.pueblo import Pueblo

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


def nombres_del_manifiesto(historial):
    """Nombres de las features del manifiesto del historial."""
    return yaml.safe_load((historial / "manifiesto.yaml").read_text(encoding="utf-8"))["features"]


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
    assert registrada["splits_efectivos"] == {"entrenamiento": [5], "validacion": [6], "test": [99]}
    assert registrada["evaluacion"]["split"] == "validacion"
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
    for fila in metricas:
        assert fila["semilla_pueblo"] == "6"  # se evalúa en validación, no en test
    assert por_politica["oraculo"] >= por_politica["azar"]
    for fila in _leer(corrida / "entrenamiento.csv"):
        assert "seg_por_paso" in fila

    esperado = Normalizador.ajustar(
        DatasetHistorial(tmp_path / "hist", "entrenamiento", semillas=[5]).matriz_features(),
        nombres_del_manifiesto(tmp_path / "hist"), config["normalizacion"],
    )
    assert Normalizador.cargar(corrida / "normalizador.json").a_dict() == esperado.a_dict()

    antes = _sin_segundos(metricas)
    modulo.main(["--reevaluar", str(corrida), "--sin-copia"])
    despues = _sin_segundos(_leer(corrida / "metricas.csv"))
    assert antes == despues


def test_script_entrena_con_historia_de_la_casa_y_final_truncado(tmp_path, escribir_historial, monkeypatch):
    historial = tmp_path / "hist"
    escribir_historial(
        historial, entrenamiento=(5, 6), test=(99,), parametros={**PARAMETROS_CHICO, "usar_historia_casa": True},
    )
    nombres = nombres_del_manifiesto(historial)
    assert len(nombres) == 13
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(historial), semillas=[0], hilos=1, trabajos=1, normalizacion=tipos_de(nombres))
    config["entrenamiento"]["truncar_final"] = True
    config["metodos"] = {"iql": config["metodos"]["iql"], "dqn": config["metodos"]["dqn"]}
    ruta_config = tmp_path / "config.yaml"
    ruta_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    recibidos = []
    original = modulo.DatasetHistorial

    def espiar(*args, **kwargs):
        recibidos.append(kwargs.get("truncar_final", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(modulo, "DatasetHistorial", espiar)
    corrida = modulo.main([
        "--config", str(ruta_config), "--pasos", "2", "--dispositivo", "cpu",
        "--raiz-runs", str(tmp_path / "runs"), "--sin-copia",
    ])

    # El primero es el dataset del normalizador y la escala; los otros, iql y dqn.
    assert recibidos == [False, True, True]
    for nombre in ("iql", "dqn"):
        checkpoint = torch.load(corrida / "modelos" / f"{nombre}_s0.pt", weights_only=True)
        assert checkpoint["nombres_features"] == nombres
    assert (corrida / "metricas.csv").exists()


def test_armar_tareas_no_trunca_por_defecto():
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(hilos=1, escala_recompensa=1.0, splits_efectivos={"entrenamiento": [5]})
    tareas = modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu")
    assert tareas
    for tarea in tareas:
        assert tarea["truncar_final"] is False
        assert tarea["gamma_entre_semanas"] is None and tarea["gamma_dentro_semana"] is None


def test_script_pasa_gamma_a_los_datasets_de_entrenamiento(tmp_path, escribir_historial, monkeypatch):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    ruta = _config_con_checkpoints(tmp_path, 2, None, ("bc",))
    config = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    config["entrenamiento"]["gamma_entre_semanas"] = 0.0
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    recibidos = []
    original = modulo.DatasetHistorial

    def espiar(*args, **kwargs):
        recibidos.append((kwargs.get("gamma_entre_semanas"), kwargs.get("gamma_dentro_semana")))
        return original(*args, **kwargs)

    monkeypatch.setattr(modulo, "DatasetHistorial", espiar)
    _correr_chica(tmp_path, ruta, "gamma")

    # El primero es el dataset del normalizador; el segundo, la tarea de bc.
    assert recibidos == [(None, None), (0.0, None)]


def test_armar_tareas_rechaza_truncar_final_no_booleano():
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(hilos=1, escala_recompensa=1.0, splits_efectivos={"entrenamiento": [5]})
    config["entrenamiento"]["truncar_final"] = "true"
    with pytest.raises(ValueError, match="truncar_final"):
        modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu")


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
    dataset = DatasetHistorial(historial, recompensa="cobro", semillas=[5], escala_recompensa=None)
    assert registrada["escala_recompensa"] == dataset.escala_recompensa
    copia = tmp_path / "outputs" / "results" / "e6_recompensa_cobro_validacion.csv"
    assert copia.read_bytes() == (corrida / "resumen.csv").read_bytes()


def test_misma_corrida_dos_veces_en_cpu_da_lo_mismo(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(
        historial=str(tmp_path / "hist"), semillas=[0], hilos=1,
        metodos={"bc": {"tipo": "bc"}, "iql": {"tipo": "iql", "tau": 0.7, "beta": 10.0}},
    )
    config["entrenamiento"]["cada_checkpoint"] = 10
    ruta_config = tmp_path / "config.yaml"
    ruta_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    corridas = []
    for repeticion in range(2):
        corridas.append(modulo.main([
            "--config", str(ruta_config), "--pasos", "20", "--dispositivo", "cpu",
            "--raiz-runs", str(tmp_path / f"runs{repeticion}"), "--sin-copia",
        ]))
    primera, segunda = corridas

    curvas = []
    for corrida in corridas:
        filas = _leer(corrida / "entrenamiento.csv")
        for fila in filas:
            del fila["seg_por_paso"]
        curvas.append(filas)
    assert curvas[0] == curvas[1]
    assert _sin_segundos(_leer(primera / "metricas.csv")) == _sin_segundos(_leer(segunda / "metricas.csv"))
    assert _leer(primera / "valores.csv") == _leer(segunda / "valores.csv")
    for ruta in sorted((primera / "modelos").glob("*.pt")):
        a = torch.load(ruta, weights_only=True)
        b = torch.load(segunda / "modelos" / ruta.name, weights_only=True)
        assert registro.estructuras_iguales(a, b), ruta.name
    assert registro.diferencias_entre_corridas(primera, segunda) == []


def _config_con_checkpoints(tmp_path, pasos, cada_checkpoint, metodos=("iql", "bc")):
    """Config de pueblo_e005 achicada; escribe el yaml en una carpeta propia y devuelve su ruta."""
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    todos = {"bc": {"tipo": "bc"}, "iql": {"tipo": "iql", "tau": 0.7, "beta": 10.0}}
    elegidos = {}
    for nombre in metodos:
        elegidos[nombre] = todos[nombre]
    config.update(historial=str(tmp_path / "hist"), semillas=[0], hilos=1, trabajos=1, metodos=elegidos)
    config["entrenamiento"]["pasos"] = pasos
    config["entrenamiento"]["cada_checkpoint"] = cada_checkpoint
    ruta = tmp_path / f"config_{pasos}_{cada_checkpoint}.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def _correr_chica(tmp_path, ruta, nombre_runs):
    return modulo.main([
        "--config", str(ruta), "--dispositivo", "cpu", "--raiz-runs", str(tmp_path / nombre_runs), "--sin-copia",
    ])


def _sin_seg_por_paso(corrida):
    filas = _leer(corrida / "entrenamiento.csv")
    for fila in filas:
        del fila["seg_por_paso"]
    return filas


def test_checkpoints_no_cambian_el_entrenamiento(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    con = _correr_chica(tmp_path, _config_con_checkpoints(tmp_path, 4, 2), "con")
    sin = _correr_chica(tmp_path, _config_con_checkpoints(tmp_path, 4, None), "sin")

    for nombre in ("iql_s0_p000002.pt", "iql_s0_p000004.pt", "bc_s0_p000002.pt", "bc_s0_p000004.pt"):
        assert (con / "checkpoints" / nombre).exists(), nombre
    assert not (sin / "checkpoints").exists()
    for nombre in ("iql_s0.pt", "bc_s0.pt"):
        a = torch.load(con / "modelos" / nombre, weights_only=True)
        b = torch.load(sin / "modelos" / nombre, weights_only=True)
        assert registro.estructuras_iguales(a, b), nombre
    assert _sin_seg_por_paso(con) == _sin_seg_por_paso(sin)


def test_entrenar_k_pasos_da_el_checkpoint_k(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    larga = _correr_chica(tmp_path, _config_con_checkpoints(tmp_path, 4, 2, ("iql",)), "larga")
    corta = _correr_chica(tmp_path, _config_con_checkpoints(tmp_path, 2, None, ("iql",)), "corta")

    corte = torch.load(larga / "checkpoints" / "iql_s0_p000002.pt", weights_only=True)
    final = torch.load(corta / "modelos" / "iql_s0.pt", weights_only=True)
    assert registro.estructuras_iguales(corte["estado"], final["estado"])


def test_armar_tareas_rechaza_cada_checkpoint_invalido():
    for invalido in (0, -5, True, "5000"):
        config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
        config.update(hilos=1, escala_recompensa=1.0, splits_efectivos={"entrenamiento": [5]})
        config["entrenamiento"]["cada_checkpoint"] = invalido
        with pytest.raises(ValueError, match="cada_checkpoint"):
            modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu")


def test_armar_tareas_rechaza_corte_invalido():
    for invalido in ("aciertos_pct", {"metrica": "retorno"}, {"tolerancia": -1}, {"tolerancia": True}):
        config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
        config.update(hilos=1, escala_recompensa=1.0, splits_efectivos={"entrenamiento": [5]})
        config["entrenamiento"]["corte"] = invalido
        with pytest.raises(ValueError, match="corte"):
            modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu")


@pytest.mark.parametrize("metrica", ["recompensa_total", "recompensa_economica_total"])
def test_validar_corte_acepta_las_metricas_de_recompensa(metrica):
    modulo.validar_corte({"metrica": metrica, "tolerancia": 1.7})


def test_pasos_por_metodo():
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(
        hilos=1, escala_recompensa=1.0, splits_efectivos={"entrenamiento": [5]}, semillas=[0],
        metodos={"iql": {"tipo": "iql", "pasos": 3}, "bc": {"tipo": "bc"}},
    )
    config["entrenamiento"]["pasos"] = 2
    tareas = modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu")
    por_nombre = {}
    for tarea in tareas:
        por_nombre[tarea["nombre"]] = tarea
    assert por_nombre["iql"]["pasos"] == 3 and por_nombre["bc"]["pasos"] == 2
    assert "pasos" not in por_nombre["iql"]["params"]

    args = modulo.construir_parser().parse_args(["--pasos", "1"])
    modulo.aplicar_opciones(config, args)
    for tarea in modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu"):
        assert tarea["pasos"] == 1


def test_validacion_evalua_los_cortes_y_elige(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    corrida = _correr_chica(tmp_path, _config_con_checkpoints(tmp_path, 4, 2), "cortes")

    archivos = ("cortes_metricas.csv", "curva_validacion.csv", "corte_validacion.csv")
    for nombre in archivos:
        assert (corrida / nombre).exists(), nombre
    pasos = set()
    for fila in _leer(corrida / "curva_validacion.csv"):
        pasos.add(fila["paso"])
    assert pasos == {"2", "4"}
    for fila in _leer(corrida / "cortes_metricas.csv"):
        assert fila["semilla_pueblo"] == "6"  # validación
    politicas = []
    for fila in _leer(corrida / "corte_validacion.csv"):
        politicas.append(fila["politica"])
    assert sorted(politicas) == ["bc_greedy", "bc_muestreada", "iql_argmax_q", "iql_greedy", "iql_muestreada"]

    antes = {}
    for nombre in archivos:
        antes[nombre] = _leer(corrida / nombre)
    modulo.main(["--reevaluar", str(corrida), "--sin-copia"])
    for nombre in archivos:
        despues = _leer(corrida / nombre)
        if nombre == "cortes_metricas.csv":
            despues = _sin_segundos(despues)
            antes[nombre] = _sin_segundos(antes[nombre])
        assert despues == antes[nombre], nombre


def _config_chica(tmp_path, **extra):
    """Config de `pueblo_e005.yaml` achicada para correr en segundos sobre el historial de prueba."""
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(
        historial=str(tmp_path / "hist"), semillas=[0], hilos=1,
        metodos={"iql": {"tipo": "iql", "tau": 0.7, "beta": 10.0}}, **extra,
    )
    config["entrenamiento"]["pasos"] = 2
    ruta = tmp_path / "config_chica.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return ruta


def _argumentos(ruta, tmp_path, *extra):
    return ["--config", str(ruta), "--dispositivo", "cpu", "--raiz-runs", str(tmp_path / "runs"), "--sin-copia", *extra]


def test_test_exige_config_congelada_y_commiteada(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    sin_marca = _config_chica(tmp_path, congelada=False)
    with pytest.raises(SystemExit):
        modulo.main(_argumentos(sin_marca, tmp_path, "--split", "test"))
    fuera_de_git = _config_chica(tmp_path, congelada=True)  # tmp_path no es un repositorio
    with pytest.raises(SystemExit):
        modulo.main(_argumentos(fuera_de_git, tmp_path, "--split", "test"))
    assert not (tmp_path / "runs").exists()


def test_config_congelada_no_se_pisa_desde_la_linea_de_comandos(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    ruta = _config_chica(tmp_path, congelada=True)
    with pytest.raises(SystemExit):
        modulo.main(_argumentos(ruta, tmp_path, "--pasos", "2"))


def test_test_con_config_congelada_evalua_en_los_pueblos_de_test(tmp_path, escribir_historial, monkeypatch):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    ruta = _config_chica(tmp_path, congelada=True)
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")

    corrida = modulo.main(_argumentos(ruta, tmp_path, "--split", "test"))

    registrada = yaml.safe_load((corrida / "config.yaml").read_text(encoding="utf-8"))
    assert registrada["hash_config"] == "abc" and registrada["evaluacion"]["split"] == "test"
    pueblos = set()
    for fila in _leer(corrida / "metricas.csv"):
        pueblos.add(fila["semilla_pueblo"])
    assert pueblos == {"99"}


def test_reevaluar_una_corrida_de_validacion_no_se_acepta_en_test(tmp_path, escribir_historial):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    ruta = _config_chica(tmp_path)
    corrida = modulo.main(_argumentos(ruta, tmp_path))
    with pytest.raises(SystemExit):
        modulo.main(["--reevaluar", str(corrida), "--split", "test", "--sin-copia"])


def test_reevaluar_una_corrida_de_test_exige_el_mismo_split(tmp_path, escribir_historial, monkeypatch):
    escribir_historial(tmp_path / "hist", entrenamiento=(5, 6), test=(99,))
    ruta = _config_chica(tmp_path, congelada=True)
    monkeypatch.setattr(registro, "verificar_config_congelada", lambda ruta, config: "abc")
    corrida = modulo.main(_argumentos(ruta, tmp_path, "--split", "test"))
    antes = (corrida / "metricas.csv").read_text(encoding="utf-8")

    with pytest.raises(SystemExit):
        modulo.main(["--reevaluar", str(corrida), "--sin-copia"])  # el split por defecto es validación

    assert (corrida / "metricas.csv").read_text(encoding="utf-8") == antes
    modulo.main(["--reevaluar", str(corrida), "--split", "test", "--sin-copia"])


def _configs_de_produccion():
    return sorted(r for r in (RAIZ / "configs").glob("prod_*.yaml") if not r.stem.endswith("_congelada"))


def test_configs_de_produccion_son_coherentes():
    nombres = {}
    # La variante de baja prevalencia (#76) vive en su propia config de historial.
    for archivo in ("historial_produccion.yaml", "historial_produccion_baja.yaml"):
        historial = yaml.safe_load((RAIZ / "configs" / archivo).read_text(encoding="utf-8"))
        for variante in historial["variantes"]:
            nombres[variante] = Pueblo(**parametros_pueblo(historial, RAIZ, variante)).nombres_features
    assert len(_configs_de_produccion()) == 15
    for ruta in _configs_de_produccion():
        config = yaml.safe_load(ruta.read_text(encoding="utf-8"))
        variante = Path(config["historial"]).name
        assert variante in nombres, ruta.name
        assert config["normalizacion"] == tipos_de(nombres[variante]), ruta.name
        assert len(nombres[variante]) == 14
        ent = config["entrenamiento"]
        assert config["congelada"] is False and ent["truncar_final"] is True
        assert ent["pasos"] % ent["cada_checkpoint"] == 0
        assert ent["corte"]["metrica"] in METRICAS_CORTE
        for params in config["metodos"].values():
            assert "pasos" not in params
            crear_metodo(params["tipo"], params, 14)


def test_configs_congeladas_solo_cambian_lo_que_fija_el_protocolo():
    """Una congelada (#62) es su config de validación con el corte como `pasos` de cada método y sin cortes."""
    congeladas = sorted((RAIZ / "configs").glob("prod_*_congelada.yaml"))
    assert congeladas
    for ruta in congeladas:
        config = yaml.safe_load(ruta.read_text(encoding="utf-8"))
        original = yaml.safe_load((ruta.parent / ruta.name.replace("_congelada", "")).read_text(encoding="utf-8"))
        assert config["congelada"] is True and config["entrenamiento"]["cada_checkpoint"] is None
        assert "corte" not in config["entrenamiento"]
        for nombre, params in config["metodos"].items():
            assert params.pop("pasos") > 0, (ruta.name, nombre)
            assert params == original["metodos"][nombre], (ruta.name, nombre)
        for clave in ("nombre", "congelada", "dispositivo", "entrenamiento", "metodos"):
            config.pop(clave)
            original.pop(clave)
        assert config == original, ruta.name


def test_tanda_lanza_el_clasificador_con_su_script():
    texto = (RAIZ / "scripts" / "tanda.sh").read_text(encoding="utf-8")
    assert "clasificador_*" in texto and "scripts/entrenar_clasificador.py" in texto


def test_tanda_usa_configs_que_existen():
    texto = (RAIZ / "scripts" / "tanda.sh").read_text(encoding="utf-8")
    encontradas = 0
    for linea in texto.splitlines():
        linea = linea.strip()
        if linea.startswith("configs/prod_"):
            encontradas += 1
            assert (RAIZ / linea).exists(), linea
    assert encontradas == 5


@pytest.mark.skipif(shutil.which("bash") is None, reason="no hay bash")
def test_tanda_es_bash_valido():
    subprocess.run(["bash", "-n", str(RAIZ / "scripts" / "tanda.sh")], check=True)


def _correr_config_de_produccion(tmp_path, escribir_historial, nombre, monkeypatch, metodo="iql"):
    historial = tmp_path / "hist"
    manifiesto = escribir_historial(
        historial, parametros={**PARAMETROS_CHICO, "usar_historia_casa": True, "usar_cambio_consumo": True},
    )
    config = yaml.safe_load((RAIZ / "configs" / f"{nombre}.yaml").read_text(encoding="utf-8"))
    config.update(historial=str(historial), semillas=[0], hilos=1, trabajos=1)
    config["normalizacion"] = tipos_de(manifiesto["features"])
    config["entrenamiento"].update(pasos=4, cada_checkpoint=2)
    config["metodos"] = {metodo: config["metodos"][metodo]}
    ruta = tmp_path / "config.yaml"
    ruta.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    tareas = []
    original = modulo.armar_tareas

    def espiar(*args, **kwargs):
        tareas.extend(original(*args, **kwargs))
        return tareas

    monkeypatch.setattr(modulo, "armar_tareas", espiar)
    corrida = _correr_chica(tmp_path, ruta, "runs")
    assert (corrida / "checkpoints" / f"{metodo}_s0_p000002.pt").exists()
    assert (corrida / "curva_validacion.csv").exists() and (corrida / "corte_validacion.csv").exists()
    return tareas


def test_config_de_produccion_corre_en_un_historial_chico(tmp_path, escribir_historial, monkeypatch):
    tareas = _correr_config_de_produccion(tmp_path, escribir_historial, "prod_e005", monkeypatch)
    assert tareas[0]["truncar_final"] is True and tareas[0]["gamma_entre_semanas"] is None


@pytest.mark.parametrize("nombre, metodo, metrica", [
    ("prod_e005_no_inspeccionar", "iql_no", "recompensa_total"),
    ("prod_e005_no_inspeccionar_cobro", "iql_cobro_no", "recompensa_economica_total"),
])
def test_config_no_inspeccionar_corre_en_un_historial_chico(
    tmp_path, escribir_historial, monkeypatch, nombre, metodo, metrica
):
    tareas = _correr_config_de_produccion(tmp_path, escribir_historial, nombre, monkeypatch, metodo)
    assert tareas[0]["params"]["no_inspeccionar"] is True
    corrida = next((tmp_path / "runs").iterdir())
    metricas_del_corte = set()
    for fila in _leer(corrida / "corte_validacion.csv"):
        metricas_del_corte.add(fila["metrica"])
    assert metricas_del_corte == {metrica}
    politicas = set()
    for fila in _leer(corrida / "cortes_metricas.csv"):
        politicas.add(fila["politica"])
    assert f"{metodo}_argmax_q_sin_revisita" in politicas
    modelo, _, _ = cargar_modelo(corrida / "modelos" / f"{metodo}_s0.pt")
    assert modelo.config.no_inspeccionar is True and modelo.q1.cabeza_no is not None


def test_no_inspeccionar_solo_con_iql():
    config = yaml.safe_load((RAIZ / "configs" / "pueblo_e005.yaml").read_text(encoding="utf-8"))
    config.update(hilos=1, escala_recompensa=1.0, splits_efectivos={"entrenamiento": [5]}, semillas=[0])
    config["metodos"] = {"dqn": {"tipo": "dqn", "no_inspeccionar": True}}
    with pytest.raises(ValueError, match="solo vale para IQL"):
        modulo.armar_tareas(config, Path("hist"), Path("corrida"), "cpu")


def test_config_de_produccion_con_gamma_cero_corre_en_un_historial_chico(tmp_path, escribir_historial, monkeypatch):
    tareas = _correr_config_de_produccion(tmp_path, escribir_historial, "prod_e005_gamma0", monkeypatch)
    assert tareas[0]["gamma_entre_semanas"] == 0.0 and tareas[0]["gamma_dentro_semana"] == 0.0
