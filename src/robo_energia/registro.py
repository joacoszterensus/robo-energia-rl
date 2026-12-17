"""Configuración, semillas y artefactos reproducibles de una corrida."""

import csv
import os
import platform
import random
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
import yaml


def cargar_config(ruta: str | Path) -> dict[str, Any]:
    """Leer un mapa YAML desde una ruta explícita, por ejemplo en `configs/`."""
    with Path(ruta).open(encoding="utf-8") as archivo:
        config = yaml.safe_load(archivo)
    if not isinstance(config, dict):
        raise ValueError(f"La configuración de {ruta} debe ser un mapa YAML con claves de texto")
    for clave in config:
        if not isinstance(clave, str):
            raise ValueError(f"La configuración de {ruta} debe ser un mapa YAML con claves de texto")
    return config


def fijar_semilla(semilla: int) -> None:
    """Sembrar los generadores globales de NumPy, Python y PyTorch.

    La semilla debe estar entre 0 y 2**32 - 1, inclusive. Los generadores
    independientes se inicializan con su propia semilla al crearlos.
    """
    np.random.seed(semilla)
    random.seed(semilla)
    torch.manual_seed(semilla)


def fijar_determinismo(semilla: int) -> None:
    """Sembrar como `fijar_semilla` y pedirle a PyTorch operaciones deterministas.

    Con la misma máquina y las mismas versiones, la misma corrida da el mismo resultado.
    No garantiza lo mismo entre hardware distinto (por eso `entorno` registra dónde corrió).
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    fijar_semilla(semilla)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def entorno(dispositivo: str = "cpu") -> dict[str, Any]:
    """Versiones, plataforma y dispositivo donde corre la corrida."""
    datos = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "scikit_learn": version("scikit-learn"),
        "plataforma": platform.platform(),
        "procesador": platform.machine(),
        "dispositivo": dispositivo,
    }
    if dispositivo.startswith("cuda"):
        datos["gpu"] = torch.cuda.get_device_name()
        datos["cuda"] = str(torch.version.cuda)
    return datos


def crear_corrida(
    nombre: str,
    config: Mapping[str, Any],
    semilla: int,
    *,
    raiz: str | Path = Path("runs"),
    dispositivo: str = "cpu",
) -> Path:
    """Crear una carpeta única y guardar `config.yaml` con su procedencia.

    El nombre comienza con una letra ASCII o un dígito y puede contener
    además guiones y guiones bajos. La fecha de la carpeta usa UTC.
    El repositorio Git se resuelve desde el directorio de ejecución.
    `semilla`, `commit`, `dirty` y `entorno` (versiones y dispositivo) son claves reservadas. `dirty` registra
    los cambios sin commitear, incluidos los archivos nuevos sin ignorar,
    antes de crear la carpeta de la corrida.
    """
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", nombre) is None:
        raise ValueError(
            "El nombre de la corrida debe comenzar con una letra ASCII o un dígito "
            "y solo puede contener letras ASCII, dígitos, guiones y guiones bajos"
        )

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        estado = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v1", "--untracked-files=all"],
            check=True,
            capture_output=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "No se pudo registrar el commit y el estado de Git "
            "desde el directorio de ejecución de la corrida"
        ) from error

    datos = dict(config, semilla=semilla, commit=commit, dirty=bool(estado), entorno=entorno(dispositivo))
    contenido = yaml.safe_dump(datos, allow_unicode=True, sort_keys=False)

    raiz = Path(raiz)
    raiz.mkdir(parents=True, exist_ok=True)
    fecha = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for numero in count(1):
        sufijo = f"_{numero}" if numero > 1 else ""
        corrida = raiz / f"{fecha}_{nombre}{sufijo}"
        try:
            corrida.mkdir()
        except FileExistsError:
            continue
        break

    try:
        (corrida / "config.yaml").write_text(contenido, encoding="utf-8")
    except OSError:
        shutil.rmtree(corrida, ignore_errors=True)
        raise
    return corrida


def _git(ruta: Path, *argumentos: str) -> str:
    """Corre git desde la carpeta de `ruta` y devuelve la salida; los errores de Git son `ValueError`."""
    try:
        return subprocess.run(
            ["git", *argumentos], check=True, capture_output=True, text=True, cwd=ruta.resolve().parent,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise ValueError(f"No se pudo consultar Git sobre {ruta}: {error}") from error


def verificar_config_congelada(ruta: str | Path, config: Mapping[str, Any]) -> str:
    """Exige una config congelada (`congelada: true`) y commiteada sin cambios; devuelve su hash de Git.

    Es la condición para evaluar en test: la config se elige en validación, se commitea y recién
    entonces se mira el test. Lanza `ValueError` si no está congelada, no está commiteada o tiene cambios.
    """
    ruta = Path(ruta)
    if config.get("congelada") is not True:
        raise ValueError(
            "Para evaluar en test la config tiene que decir congelada: true "
            "(se elige en validación y se commitea antes de mirar el test)."
        )
    try:
        _git(ruta, "ls-files", "--error-unmatch", "--", ruta.name)
    except ValueError as error:
        raise ValueError(f"La config {ruta} no está commiteada.") from error
    if _git(ruta, "status", "--porcelain", "--", ruta.name):
        raise ValueError(f"La config {ruta} tiene cambios sin commitear.")
    return _git(ruta, "hash-object", "--", ruta.name)


def _rechazar_cortes_repetidos(metodos: Mapping[str, Any]) -> None:
    """En test, dos métodos iguales salvo `pasos` serían dos cortes del mismo modelo con otro nombre."""
    vistos = []
    for nombre, params in metodos.items():
        sin_pasos = {}
        for clave, valor in params.items():
            if clave != "pasos":
                sin_pasos[clave] = valor
        if sin_pasos in vistos:
            raise ValueError(
                f"En test no se miran varios cortes: {nombre} repite un método con otros pasos."
            )
        vistos.append(sin_pasos)


def revisar_protocolo(
    config: dict[str, Any], ruta_config: str | Path | None, split: str, pisadas: Sequence[str],
) -> None:
    """Reglas del protocolo: una config congelada no se pisa y el test solo se mira con una congelada.

    `pisadas` son las opciones de la línea de comandos que cambian la config. En test exige que se
    usen todos los pueblos de ajuste y de test y verifica la config con `verificar_config_congelada` (y deja
    `hash_config` y `ruta_config` en `config`). Con `ruta_config=None` (reevaluar una corrida) pide
    en cambio que la config de la corrida ya sea congelada y tenga `hash_config`.
    Lanza `ValueError` si algo no se cumple.
    """
    if config.get("congelada") and pisadas:
        raise ValueError(f"Una config congelada no se pisa desde la línea de comandos: {', '.join(pisadas)}.")
    if split != "test":
        return
    if config.get("pueblos_ajuste") is not None:
        raise ValueError("En test se usan todos los pueblos de ajuste: pueblos_ajuste tiene que estar vacío.")
    if config.get("evaluacion", {}).get("pueblos_test") is not None:
        raise ValueError("En test se evalúan todos los pueblos: evaluacion.pueblos_test tiene que ser null.")
    if config.get("entrenamiento", {}).get("cada_checkpoint") is not None:
        raise ValueError(
            "En test no se guardan ni se evalúan cortes: entrenamiento.cada_checkpoint tiene que ser null."
        )
    _rechazar_cortes_repetidos(config.get("metodos", {}))
    if ruta_config is None:
        if config.get("congelada") is not True or not config.get("hash_config"):
            raise ValueError(
                "La corrida no es de una config congelada (congelada: true y hash_config): no se evalúa en test."
            )
        return
    config["hash_config"] = verificar_config_congelada(ruta_config, config)
    config["ruta_config"] = str(ruta_config)


def guardar_metricas(corrida: str | Path, filas: Sequence[Mapping[str, Any]]) -> None:
    """Guardar las filas en `metricas.csv`, sustituyendo la versión anterior.

    Las columnas siguen el orden en que aparecen en las filas. Los campos
    ausentes quedan vacíos y una secuencia vacía produce un archivo vacío.
    """
    corrida = Path(corrida)
    columnas = []
    for fila in filas:
        for clave in fila:
            if clave not in columnas:
                columnas.append(clave)
    archivo = NamedTemporaryFile(
        dir=corrida, mode="w", encoding="utf-8", newline="", prefix=".metricas-", delete=False
    )
    temporal = Path(archivo.name)
    try:
        with archivo:
            if columnas:
                escritor = csv.DictWriter(archivo, fieldnames=columnas)
                escritor.writeheader()
                escritor.writerows(filas)
        temporal.replace(corrida / "metricas.csv")
    finally:
        temporal.unlink(missing_ok=True)


def guardar_csv(ruta: str | Path, filas: Sequence[Mapping[str, Any]]) -> None:
    """Escribir las filas en un CSV; las columnas siguen el orden en que aparecen en las filas."""
    columnas = []
    for fila in filas:
        for clave in fila:
            if clave not in columnas:
                columnas.append(clave)
    with Path(ruta).open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


CSV_COMPARABLES = (
    "entrenamiento.csv", "metricas.csv", "valores.csv", "resumen.csv",
    "cortes_metricas.csv", "curva_validacion.csv", "corte_validacion.csv",
)
COLUMNAS_DE_TIEMPO = ("segundos", "seg_por_paso")


def estructuras_iguales(a: Any, b: Any) -> bool:
    """Compara recursivamente dos estructuras de checkpoint (dicts, listas y tensores), tensor a tensor."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            return False
        for clave in a:
            if not estructuras_iguales(a[clave], b[clave]):
                return False
        return True
    if isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if not estructuras_iguales(x, y):
                return False
        return True
    return a == b


def _filas_sin_tiempo(ruta: Path) -> list[dict]:
    filas = []
    with ruta.open(encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            for columna in COLUMNAS_DE_TIEMPO:
                fila.pop(columna, None)
            filas.append(fila)
    return filas


def diferencias_entre_corridas(a: Path, b: Path) -> list[str]:
    """Archivos de la corrida `a` que faltan o difieren en `b` (modelos, checkpoints y CSV sin los tiempos).

    No compara bytes: `torch.save` no da el mismo archivo dos veces con los mismos tensores. Una carpeta que
    no existe, sin modelos o sin `entrenamiento.csv` no cuenta como igual: devuelve el motivo.
    """
    a, b = Path(a), Path(b)
    diferentes = []
    for carpeta in (a, b):
        if not carpeta.is_dir():
            diferentes.append(f"{carpeta} no es una carpeta de corrida")
    if diferentes:
        return diferentes
    comparados = 0
    for carpeta in ("modelos", "checkpoints"):
        for ruta in sorted((a / carpeta).glob("*.pt")):
            otra = b / carpeta / ruta.name
            if carpeta == "modelos":
                comparados += 1
            if not otra.exists():
                diferentes.append(f"{carpeta}/{ruta.name} (falta en {b})")
            elif not estructuras_iguales(
                torch.load(ruta, weights_only=True), torch.load(otra, weights_only=True)
            ):
                diferentes.append(f"{carpeta}/{ruta.name}")
        for ruta in sorted((b / carpeta).glob("*.pt")):
            if not (a / carpeta / ruta.name).exists():
                diferentes.append(f"{carpeta}/{ruta.name} (falta en {a})")
    if comparados == 0:
        diferentes.append("modelos/ (sin modelos que comparar)")
    for carpeta in (a, b):
        if not (carpeta / "entrenamiento.csv").exists():
            diferentes.append(f"entrenamiento.csv (falta en {carpeta})")
    for nombre in CSV_COMPARABLES:
        if not (a / nombre).exists() and not (b / nombre).exists():
            continue
        if not (a / nombre).exists() or not (b / nombre).exists():
            diferentes.append(f"{nombre} (falta en una de las dos)")
        elif _filas_sin_tiempo(a / nombre) != _filas_sin_tiempo(b / nombre):
            diferentes.append(nombre)
    return diferentes
