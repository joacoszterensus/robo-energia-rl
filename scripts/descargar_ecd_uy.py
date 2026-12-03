"""Descarga y agregación mensual del consumo residencial de ECD-UY.

Uso:
    PYTHONPATH=src python scripts/descargar_ecd_uy.py --listar        # mes, bytes y MD5, sin bajar nada
    PYTHONPATH=src python scripts/descargar_ecd_uy.py                 # baja y agrega todos los meses
    PYTHONPATH=src python scripts/descargar_ecd_uy.py --meses 201901  # solo ese mes
    PYTHONPATH=src python scripts/descargar_ecd_uy.py --consolidar    # arma la muestra con los agregados locales

Cada mes se descarga de Figshare, se verifica por MD5, se agrega por hogar y mes de Montevideo y se borra
el crudo. `--consolidar` filtra los hogares con cobertura suficiente, sortea la muestra de entrenamiento y
test y deja `consumo_mensual.parquet`, `hogares.parquet` y `estadisticas.csv` en `data/processed/ecd_uy/`.
Necesita `pyarrow` y red; cada paso queda registrado en `runs/`.
"""

import argparse
import calendar
import fcntl
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv_arrow
import pyarrow.parquet as parquet

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.registro import crear_corrida, guardar_metricas  # noqa: E402

# Los crudos pesan hasta 1,4 GB por mes; con ECD_UY_CRUDOS se pueden bajar fuera de la carpeta
# del repo (por ejemplo, si el repo vive en una carpeta sincronizada con la nube).
CRUDOS = Path(os.environ.get("ECD_UY_CRUDOS", RAIZ / "data" / "raw" / "ecd_uy"))
PROCESADOS = RAIZ / "data" / "processed" / "ecd_uy"
RAIZ_RUNS = RAIZ / "runs"
API = "https://api.figshare.com/v2"
COLECCION = 5428608
PREFIJO_THC = "THC-consumption_data_"
MESES_COMPLETOS = tuple(range(201901, 201913)) + tuple(range(202001, 202011))
MESES_FUENTE = (*MESES_COMPLETOS, 202011)
SEMILLA = 20261129
N_HOGARES = 10_000  # de 14.680 elegibles; cada pueblo de 2.000 casas sortea de su grupo
N_TEST = 4_000  # el grupo de test alcanza para un pueblo completo sin reposición
COBERTURA_PCT = 95
LIMITE_KWH = 10.0
DESFASE_SEGUNDOS = -3 * 3600  # Montevideo en todo el período de ECD-UY.
MEDIDAS = ("kwh", "n_registros", "n_ceros", "n_outliers")
BLOQUE_CSV = 16 * 1024**2
BLOQUE_DESCARGA = 4 * 1024**2


def _leer_json(url: str):
    with urlopen(url, timeout=60) as respuesta:
        return json.load(respuesta)


def _articulos() -> list[dict]:
    url = f"{API}/collections/{COLECCION}/articles?page_size=100"
    pagina = _leer_json(url)
    articulos = list(pagina)
    numero = 1
    while len(pagina) == 100:
        numero += 1
        pagina = _leer_json(f"{url}&page={numero}")
        articulos.extend(pagina)
    return articulos


def _archivo_de(articulo: dict, nombre: str) -> dict | None:
    detalle = _leer_json(f"{API}/articles/{articulo['id']}")
    for archivo in detalle["files"]:
        if archivo["name"] == nombre:
            return {
                "articulo": articulo["id"], "nombre": nombre, "bytes": archivo["size"],
                "md5": archivo["computed_md5"].lower(), "url": archivo["download_url"],
            }
    return None


def _archivos_mensuales(articulos: list[dict], meses: tuple[int, ...]):
    por_titulo = {}
    for articulo in articulos:
        por_titulo[articulo["title"]] = articulo
    for mes in meses:
        titulo = f"{PREFIJO_THC}{mes}.csv.tar.gz"
        articulo = por_titulo.get(titulo)
        # Adentro del artículo el archivo se llama sin el prefijo THC- del título.
        archivo = _archivo_de(articulo, f"consumption_data_{mes}.csv.tar.gz") if articulo else None
        if archivo is None:
            raise ValueError(f"No se encontró {titulo} en la colección de Figshare")
        yield mes, {**archivo, "nombre": titulo}


def _archivo_clientes(articulos: list[dict]) -> dict:
    candidatos = []
    for articulo in articulos:
        if not articulo["title"].startswith((PREFIJO_THC, "THC-REDUCED-")):
            candidatos.append(articulo)
    for articulo in sorted(candidatos, key=lambda a: "customer" not in a["title"].lower()):
        archivo = _archivo_de(articulo, "customers.csv")
        if archivo is not None:
            return archivo
    raise ValueError("No se encontró customers.csv en la colección de Figshare")


def _md5(ruta: Path) -> str:
    with ruta.open("rb") as archivo:
        return hashlib.file_digest(archivo, "md5").hexdigest()


def descargar(archivo: dict, destino: Path) -> None:
    """Descarga por bloques y publica el crudo recién después de verificarlo."""
    temporal = destino.with_name(destino.name + ".part")
    temporal.unlink(missing_ok=True)
    if destino.is_file() and destino.stat().st_size == archivo["bytes"] and _md5(destino) == archivo["md5"]:
        return
    destino.unlink(missing_ok=True)
    suma = hashlib.md5()
    recibidos = 0
    try:
        with urlopen(archivo["url"], timeout=60) as respuesta, temporal.open("wb") as salida:
            while bloque := respuesta.read(BLOQUE_DESCARGA):
                salida.write(bloque)
                suma.update(bloque)
                recibidos += len(bloque)
        if recibidos != archivo["bytes"] or suma.hexdigest() != archivo["md5"]:
            raise ValueError(f"El tamaño o el MD5 de {destino.name} no coincide con Figshare")
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)


def _sumar(tabla: pa.Table) -> pa.Table:
    sumas = []
    for columna in MEDIDAS:
        sumas.append((columna, "sum"))
    return tabla.group_by(["id", "mes"], use_threads=False).aggregate(sumas).rename_columns(["id", "mes", *MEDIDAS])


def _agregar_lote(lote: pa.RecordBatch) -> pa.Table:
    fechas = lote["datetime"]
    if fechas.null_count:
        raise ValueError("Hay registros sin datetime en el CSV de ECD-UY")
    locales = (fechas.to_numpy() + DESFASE_SEGUNDOS).astype("datetime64[s]")
    meses = locales.astype("datetime64[M]").astype(np.int32)
    meses = (1970 + meses // 12) * 100 + meses % 12 + 1
    valores = lote["value"].to_numpy(zero_copy_only=False)
    outliers = ~np.isfinite(valores) | (valores < 0) | (valores > LIMITE_KWH)
    tabla = pa.table({
        "id": lote["id"], "mes": meses, "kwh": np.where(outliers, 0.0, valores),
        "n_registros": np.ones(len(lote), dtype=np.int8), "n_ceros": (valores == 0).astype(np.int8),
        "n_outliers": outliers.astype(np.int8),
    })
    return _sumar(tabla)


def _agregar_csv(archivo) -> pa.Table:
    lector = csv_arrow.open_csv(
        archivo, read_options=csv_arrow.ReadOptions(block_size=BLOQUE_CSV),
        convert_options=csv_arrow.ConvertOptions(
            include_columns=["datetime", "id", "value"],
            column_types={"datetime": pa.int64(), "id": pa.string(), "value": pa.float64()},
        ),
    )
    parciales = []
    for lote in lector:
        parciales.append(_agregar_lote(lote))
        if len(parciales) == 8:
            parciales = [_sumar(pa.concat_tables(parciales))]
    if not parciales:
        raise ValueError("El CSV de ECD-UY no tiene registros")
    return _sumar(pa.concat_tables(parciales))


def agregar_tar(ruta: Path) -> pa.Table:
    """Lee el único CSV del tar y agrupa por hogar y mes de Montevideo."""
    agregado = None
    with tarfile.open(ruta, "r|gz", bufsize=1024**2) as tar:
        for entrada in tar:
            if entrada.isfile() and entrada.name.lower().endswith(".csv"):
                if agregado is not None:
                    raise ValueError(f"Hay más de un CSV en {ruta.name}")
                with tar.extractfile(entrada) as archivo:
                    agregado = _agregar_csv(archivo)
    if agregado is None:
        raise ValueError(f"No se encontró un CSV en {ruta.name}")
    return agregado


def _config() -> dict:
    return {
        "coleccion_figshare": COLECCION, "zona": "America/Montevideo",
        "desfase_segundos": DESFASE_SEGUNDOS, "limite_kwh_15_min": LIMITE_KWH,
    }


def _registrar(nombre: str, config: dict) -> Path:
    corrida = crear_corrida(nombre, {**_config(), **config}, semilla=SEMILLA, raiz=RAIZ_RUNS)
    print(f"Corrida: {corrida}", flush=True)
    return corrida


def _ruta_mensual(mes: int) -> Path:
    return PROCESADOS / f"mensual_{mes}.parquet"


def _procesar_mes(mes: int, archivo: dict) -> None:
    crudo = CRUDOS / archivo["nombre"]
    print(f"{mes}: preparando {archivo['bytes'] / 1e6:,.1f} MB", flush=True)
    descargar(archivo, crudo)
    datos = agregar_tar(crudo)
    destino = _ruta_mensual(mes)
    temporal = destino.with_suffix(".parquet.part")
    try:
        parquet.write_table(datos.replace_schema_metadata({b"figshare": json.dumps(archivo)}), temporal)
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)
    crudo.unlink()


def descargar_meses(meses: tuple[int, ...]) -> Path | None:
    """Procesa los meses pendientes y conserva customers.csv para consolidar sin red."""
    pendientes = []
    for mes in meses:
        if _ruta_mensual(mes).is_file():
            (CRUDOS / f"{PREFIJO_THC}{mes}.csv.tar.gz").unlink(missing_ok=True)
            print(f"{mes}: agregado existente", flush=True)
        else:
            pendientes.append(mes)
    clientes = CRUDOS / "customers.csv"
    if clientes.is_file() and not pendientes:
        return None

    PROCESADOS.mkdir(parents=True, exist_ok=True)
    articulos = _articulos()
    fuentes = {}
    corrida = None
    try:
        if not clientes.is_file():
            archivo = _archivo_clientes(articulos)
            descargar(archivo, clientes)
            fuentes[archivo["nombre"]] = archivo["md5"]
        for mes, archivo in _archivos_mensuales(articulos, tuple(pendientes)):
            _procesar_mes(mes, archivo)
            fuentes[archivo["nombre"]] = archivo["md5"]
    finally:
        if fuentes:
            corrida = _registrar("ecd_uy_descarga", {"meses_solicitados": list(meses), "md5_fuentes": fuentes})
    return corrida


def _leer_mensuales(rutas: list[Path]) -> tuple[pd.DataFrame, dict, dict]:
    parciales, md5_fuentes, md5_mensuales = [], {}, {}
    for ruta in rutas:
        tabla = parquet.read_table(ruta)
        archivo = json.loads(tabla.schema.metadata[b"figshare"])
        md5_fuentes[archivo["nombre"]] = archivo["md5"]
        md5_mensuales[ruta.name] = _md5(ruta)
        parciales.append(tabla.to_pandas())
    datos = pd.concat(parciales, ignore_index=True)
    completos = datos.loc[datos["mes"].isin(MESES_COMPLETOS)]
    # Un mes local puede tener lecturas de dos archivos de origen.
    consumo = completos.groupby(["id", "mes"], as_index=False)[list(MEDIDAS)].sum()
    return consumo, md5_fuentes, md5_mensuales


def _seleccionar_hogares(consumo: pd.DataFrame, clientes: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    minimos = {}
    for mes in MESES_COMPLETOS:
        minimos[mes] = (COBERTURA_PCT * 96 * calendar.monthrange(*divmod(mes, 100))[1] + 99) // 100
    cobertura = consumo["n_registros"] - consumo["n_outliers"]
    meses_validos = consumo.loc[cobertura >= consumo["mes"].map(minimos)].groupby("id").size()
    suficientes = meses_validos.index[meses_validos == len(MESES_COMPLETOS)]
    medias = consumo.loc[consumo["id"].isin(suficientes)].groupby("id")["kwh"].mean()
    positivos = medias.index[medias > 0]
    elegibles = positivos.intersection(clientes.index, sort=True)
    conteos = {
        "hogares_observados": consumo["id"].nunique(),
        "hogares_descartados_cobertura": consumo["id"].nunique() - len(suficientes),
        "hogares_descartados_media_cero": len(suficientes) - len(positivos),
        "hogares_descartados_sin_metadatos": len(positivos) - len(elegibles),
        "hogares_elegibles": len(elegibles),
    }
    if len(elegibles) < N_HOGARES:
        raise ValueError(f"Se necesitan {N_HOGARES} hogares para la muestra. Conteos del filtro: {conteos}")
    muestra = np.random.default_rng(SEMILLA).permutation(elegibles.to_numpy())[:N_HOGARES]
    hogares = clientes.loc[muestra].copy()
    hogares.insert(0, "grupo", ["entrenamiento"] * (N_HOGARES - N_TEST) + ["test"] * N_TEST)
    return hogares.sort_index().reset_index(), conteos


def _estadisticas(consumo: pd.DataFrame, conteos: dict) -> list[dict]:
    valores = {
        **conteos, "consumo_medio_kwh": consumo["kwh"].mean(), "consumo_mediano_kwh": consumo["kwh"].median(),
        "meses_en_cero_pct": 100 * consumo["kwh"].eq(0).mean(),
        "registros_outliers_muestra": consumo["n_outliers"].sum(),
    }
    filas = []
    for metrica, valor in valores.items():
        filas.append({"metrica": metrica, "mes_calendario": "", "valor": valor})
    for mes, media in consumo.groupby(consumo["mes"] % 100)["kwh"].mean().items():
        filas.append({"metrica": "estacionalidad_kwh", "mes_calendario": mes, "valor": media})
    return filas


def consolidar() -> Path:
    """Filtra, sortea hogares y guarda consumos de los meses completos."""
    clientes_csv = CRUDOS / "customers.csv"
    rutas = []
    for mes in MESES_FUENTE:
        rutas.append(_ruta_mensual(mes))
    faltantes = []
    for ruta in [clientes_csv, *rutas]:
        if not ruta.is_file():
            faltantes.append(ruta.name)
    if faltantes:
        raise ValueError(f"Faltan archivos para consolidar. Corré primero la descarga: {', '.join(faltantes)}")
    consumo, md5_fuentes, md5_mensuales = _leer_mensuales(rutas)
    md5_fuentes[clientes_csv.name] = _md5(clientes_csv)
    clientes = pd.read_csv(
        clientes_csv, usecols=["customer_id", "tariff", "department"], dtype={"customer_id": str},
        keep_default_na=False,
    ).rename(columns={"customer_id": "id", "tariff": "tarifa", "department": "departamento"})
    clientes = clientes.set_index("id")[["tarifa", "departamento"]]
    if not clientes.index.is_unique:
        raise ValueError("Hay identificadores repetidos en customers.csv")
    hogares, conteos = _seleccionar_hogares(consumo, clientes)
    muestra = consumo.loc[consumo["id"].isin(hogares["id"])]
    filas = _estadisticas(muestra, {
        **conteos, "hogares_entrenamiento": N_HOGARES - N_TEST, "hogares_test": N_TEST,
        "registros_outliers_totales": consumo["n_outliers"].sum(),
    })

    with TemporaryDirectory(dir=PROCESADOS) as temporal:
        carpeta = Path(temporal)
        muestra.to_parquet(carpeta / "consumo_mensual.parquet", index=False, engine="pyarrow")
        hogares.to_parquet(carpeta / "hogares.parquet", index=False, engine="pyarrow")
        pd.DataFrame(filas).to_csv(carpeta / "estadisticas.csv", index=False)
        for ruta in carpeta.iterdir():
            ruta.replace(PROCESADOS / ruta.name)

    corrida = _registrar("ecd_uy_consolidacion", {
        "meses_completos": list(MESES_COMPLETOS), "cobertura_valida_minima_pct": COBERTURA_PCT,
        "consumo_medio_minimo_exclusivo_kwh": 0, "hogares_entrenamiento": N_HOGARES - N_TEST,
        "hogares_test": N_TEST, "md5_fuentes": md5_fuentes, "md5_agregados_mensuales": md5_mensuales,
    })
    guardar_metricas(corrida, filas)
    return corrida


def main(argv: list[str] | None = None) -> Path | None:
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--listar", action="store_true", help="mostrar mes, tamaño en bytes y MD5 sin bajar archivos")
    modo.add_argument("--meses", nargs="+", type=int, choices=MESES_FUENTE, metavar="AAAAMM",
                      help="tar.gz a procesar (por defecto, todos)")
    modo.add_argument("--consolidar", action="store_true", help="armar la muestra con los agregados locales")
    args = parser.parse_args(argv)

    try:
        if args.listar:
            print("mes\tbytes\tmd5")
            for mes, archivo in _archivos_mensuales(_articulos(), MESES_FUENTE):
                print(f"{mes}\t{archivo['bytes']}\t{archivo['md5']}")
            return None
        CRUDOS.mkdir(parents=True, exist_ok=True)
        with (CRUDOS / ".lock").open("a") as candado:
            try:
                fcntl.flock(candado, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Ya hay otra descarga o consolidación de ECD-UY en ejecución") from None
            if args.consolidar:
                return consolidar()
            return descargar_meses(tuple(dict.fromkeys(args.meses or MESES_FUENTE)))
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"ECD-UY: {error}\n")


if __name__ == "__main__":
    main()
