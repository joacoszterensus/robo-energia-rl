"""Calcula los CSV chicos que los notebooks no pueden armar solos.

Los notebooks leen CSV de `outputs/results/` y arman tablas y figuras con pandas y matplotlib. Estos
cinco necesitan simular pueblos, recorrer los historiales o muestrear ECD-UY, así que se calculan
acá una sola vez:

    p1_consumos_muestra.csv, p1_estacionalidad_sintetica.csv   consumos sintéticos vs ECD-UY
    p1_recetas_robo.csv                                        un hogar bajo las 4 recetas de TDD2022
    p1_senales.csv, p1_dinamica_2anios.csv, p4_bucle_memoria.csv   las referencias en los 10 pueblos de test
    p2_historial_visitas.csv, p2_hueco_historial.csv           composición de los historiales e000/e005/e020

Uso, desde la raíz:
    PYTHONPATH=src python scripts/preparar_notebooks.py

Hace falta `data/processed/ecd_uy/` (con `scripts/descargar_ecd_uy.py --consolidar`) y los historiales
`data/processed/historial/{e000,e005,e020}`; si faltan estos últimos, los genera. Registra la corrida
en `runs/`.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.ecd_uy import cargar_consumos  # noqa: E402
from robo_energia.evaluacion import es_visita_de_memoria_sin_antecedente, pueblos_de_test, referencias  # noqa: E402
from robo_energia.historial import (  # noqa: E402
    ConfigCriterio,
    CriterioActual,
    DatasetHistorial,
    RUTA_ECD_UY,
    crear_pueblo,
    grupo_hogares_de_split,
)
from robo_energia.pueblo import Pueblo, h1, h2, h3, h4  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402

RESULTADOS = RAIZ / "outputs" / "results"
CARPETA_HISTORIAL = RAIZ / "data" / "processed" / "historial"
SEMILLA = 20261130
SEMILLA_RECETAS = 29
SEMILLA_PUEBLO_SINTETICO = 900000
VARIANTES = ("e000", "e005", "e020")

# Visitas de los clasificadores a la celda "memoria alta sin antecedente" (bitácora del 29/11, corrida
# runs/20261129T183952Z_clasificador_e005). No se simulan acá: se copian tal cual.
BUCLE_CLASIFICADORES = (
    ("clf_logistica_prob", 97.8),
    ("clf_logistica_valor", 96.6),
    ("clf_gbm_prob", 55.3),
    ("clf_gbm_valor", 58.7),
    ("clf_logistica_prob_sin_revisita", 0.0),
    ("clf_logistica_valor_sin_revisita", 0.0),
    ("clf_gbm_prob_sin_revisita", 0.0),
    ("clf_gbm_valor_sin_revisita", 0.0),
)


def asegurar_insumos() -> None:
    """Chequea ECD-UY y genera los historiales que falten."""
    for nombre in ("consumo_mensual.parquet", "hogares.parquet"):
        if not (RUTA_ECD_UY / nombre).is_file():
            raise FileNotFoundError(f"Falta {RUTA_ECD_UY / nombre}. Corré scripts/descargar_ecd_uy.py --consolidar.")
    faltantes = []
    for variante in VARIANTES:
        if not (CARPETA_HISTORIAL / variante / "manifiesto.yaml").is_file():
            faltantes.append(variante)
    if faltantes:
        comando = [sys.executable, str(RAIZ / "scripts" / "generar_historial.py")]
        comando += ["--config", str(RAIZ / "configs" / "historial.yaml"), "--variantes", *faltantes]
        subprocess.run(comando, check=True)


def escribir_csv(nombre: str, filas: pd.DataFrame) -> Path:
    ruta = RESULTADOS / nombre
    ruta.parent.mkdir(parents=True, exist_ok=True)
    filas.to_csv(ruta, index=False, na_rep="nan", lineterminator="\r\n")  # igual que los CSV ya versionados
    return ruta


# --- Consumos y recetas -------------------------------------------------------------------------


def preparar_consumos() -> list[Path]:
    """Consumo medio por hogar (2.000 sintéticos y 2.000 de ECD-UY) y estacionalidad del sintético."""
    config = cargar_config(RAIZ / "configs" / "pueblo_dinamica.yaml")
    pueblo = Pueblo(**{**config["pueblo"], "anios": 2})
    pueblo.reset(SEMILLA_PUEBLO_SINTETICO)
    consumo = pueblo._consumo_base  # [24 meses, 2000 casas]
    medios_sinteticos = consumo.mean(axis=0)
    estacional = consumo.reshape(2, 12, -1).mean(axis=(0, 2))

    grupos = cargar_consumos(RUTA_ECD_UY)
    ecd = np.vstack([grupos["entrenamiento"], grupos["test"]])
    elegidos = np.random.default_rng(SEMILLA).choice(ecd.shape[0], size=medios_sinteticos.size, replace=False)
    medios_ecd = ecd[elegidos].mean(axis=1)

    sintetico = pd.DataFrame({"fuente": "sintetico", "hogar": np.arange(medios_sinteticos.size), "consumo_medio_kwh": medios_sinteticos})
    real = pd.DataFrame({"fuente": "ecd_uy", "hogar": elegidos, "consumo_medio_kwh": medios_ecd})
    estacionalidad = pd.DataFrame({"mes_calendario": np.arange(1, 13), "consumo_medio_kwh": estacional})
    return [
        escribir_csv("p1_consumos_muestra.csv", pd.concat([sintetico, real], ignore_index=True)),
        escribir_csv("p1_estacionalidad_sintetica.csv", estacionalidad),
    ]


def preparar_recetas() -> list[Path]:
    """Un año de un hogar sintético y cómo lo facturan las cuatro recetas de TDD2022."""
    tipico, amplitud, sigma = 250.0, 0.18, 0.15
    semillas = np.random.SeedSequence(SEMILLA_RECETAS).spawn(5)
    rng_base = np.random.default_rng(semillas[0])
    meses = np.arange(1, 13)
    real = tipico * (1 + amplitud * np.cos(2 * np.pi * (meses - 1) / meses.size))
    real *= rng_base.lognormal(sigma=sigma, size=meses.size)
    series = pd.DataFrame({
        "mes": meses,
        "real_kwh": real,
        "h1_kwh": h1(real, np.random.default_rng(semillas[1])),
        "h2_kwh": h2(real, np.random.default_rng(semillas[2])),
        "h3_kwh": h3(real, np.random.default_rng(semillas[3])),
        "h4_kwh": h4(real, tipico, np.random.default_rng(semillas[4])),
    })
    return [escribir_csv("p1_recetas_robo.csv", series)]


# --- Referencias en los pueblos de test ---------------------------------------------------------


def jugar_referencia(fabrica, crear, semillas, visitas_semana):
    """Juega una referencia en cada pueblo de test.

    Devuelve los ladrones activos al inicio de cada semana (una fila por pueblo) y el % de visitas
    a casas con memoria alta y sin antecedente.
    """
    curvas = []
    visitas_hueco = 0
    visitas = 0
    for semilla in semillas:
        pueblo = crear()
        obs = pueblo.reset(semilla)
        politica = fabrica(pueblo, semilla)
        semanal = []
        paso = 0
        terminado = False
        while not terminado:
            if paso % visitas_semana == 0:
                semanal.append(int(pueblo.verdad_oraculo().sum()))
            casa = politica.elegir(obs)
            visitas_hueco += int(es_visita_de_memoria_sin_antecedente(obs, casa, pueblo.nombres_features))
            visitas += 1
            obs, _, _, terminado, _ = pueblo.step(casa)
            paso += 1
        curvas.append(semanal)
    return np.array(curvas, dtype=np.float64), 100.0 * visitas_hueco / visitas


def medir_senales(fabrica_criterio, crear, semillas, visitas_semana):
    """Denuncias de ladrones y honestas, y aciertos de las visitas con denuncia y con antecedente.

    Cuenta en los pueblos de test con el criterio actual. Devuelve cuatro grupos de contadores.
    """
    ladrones = {"denunciadas": 0, "total": 0}
    honestas = {"denunciadas": 0, "total": 0}
    con_denuncia = {"visitas": 0, "hallazgos": 0}
    con_antecedente = {"visitas": 0, "hallazgos": 0}
    for semilla in semillas:
        pueblo = crear()
        obs = pueblo.reset(semilla)
        politica = fabrica_criterio(pueblo, semilla)
        columna_denuncia = pueblo.nombres_features.index("denuncia_semana")
        columna_antecedente = pueblo.nombres_features.index("antecedente_positivo")
        paso = 0
        terminado = False
        while not terminado:
            if paso % visitas_semana == 0:
                roba = pueblo.verdad_oraculo()
                denuncia = obs.features[:, columna_denuncia] > 0
                ladrones["denunciadas"] += int((roba & denuncia).sum())
                ladrones["total"] += int(roba.sum())
                honestas["denunciadas"] += int((~roba & denuncia).sum())
                honestas["total"] += int((~roba).sum())
            casa = politica.elegir(obs)
            tenia_denuncia = bool(obs.features[casa, columna_denuncia] > 0)
            tenia_antecedente = bool(obs.features[casa, columna_antecedente] > 0)
            obs, _, _, terminado, info = pueblo.step(casa)
            if tenia_denuncia:
                con_denuncia["visitas"] += 1
                con_denuncia["hallazgos"] += int(info["hallazgo"])
            if tenia_antecedente:
                con_antecedente["visitas"] += 1
                con_antecedente["hallazgos"] += int(info["hallazgo"])
            paso += 1
    return ladrones, honestas, con_denuncia, con_antecedente


def fila_senales(grupo, **valores):
    """Una fila de p1_senales.csv: lo que no se mide para ese grupo queda en NaN."""
    fila = {
        "grupo": grupo,
        "tasa_denuncia_pct": np.nan,
        "fraccion_denuncias_pct": np.nan,
        "casas_denunciadas_por_semana": np.nan,
        "tasa_acierto_visita_pct": np.nan,
    }
    fila.update(valores)
    return fila


def preparar_referencias() -> list[Path]:
    """Dinámica de ladrones, visitas al hueco y señales de denuncia en los 10 pueblos de test de e005."""
    manifiesto = cargar_config(CARPETA_HISTORIAL / "e005" / "manifiesto.yaml")
    crear, semillas = pueblos_de_test(manifiesto)
    n_semanas = int(manifiesto["semanas"])
    visitas_semana = int(manifiesto["visitas_por_semana"])
    fabricas = referencias(manifiesto)

    dinamica = []
    bucle = []
    for nombre, fabrica in fabricas.items():
        curvas, pct_hueco = jugar_referencia(fabrica, crear, semillas, visitas_semana)
        for semana in range(n_semanas):
            dinamica.append({
                "politica": nombre,
                "semana": semana + 1,
                "ladrones_activos_media": float(curvas[:, semana].mean()),
                "ladrones_activos_desvio": float(curvas[:, semana].std(ddof=0)),
            })
        bucle.append({"politica": nombre, "memoria_sin_antecedente_pct": pct_hueco, "fuente": "simulacion_e005_test"})
    for politica, pct in BUCLE_CLASIFICADORES:
        bucle.append({"politica": politica, "memoria_sin_antecedente_pct": pct, "fuente": "bitacora_20261129_clasificador_e005"})

    ladrones, honestas, con_denuncia, con_antecedente = medir_senales(fabricas["criterio"], crear, semillas, visitas_semana)
    denuncias = ladrones["denunciadas"] + honestas["denunciadas"]
    pueblos_semana = len(semillas) * n_semanas
    senales = [
        fila_senales(
            "ladrones",
            tasa_denuncia_pct=100.0 * ladrones["denunciadas"] / ladrones["total"],
            fraccion_denuncias_pct=100.0 * ladrones["denunciadas"] / denuncias,
            casas_denunciadas_por_semana=ladrones["denunciadas"] / pueblos_semana,
        ),
        fila_senales(
            "honestas",
            tasa_denuncia_pct=100.0 * honestas["denunciadas"] / honestas["total"],
            fraccion_denuncias_pct=100.0 * honestas["denunciadas"] / denuncias,
            casas_denunciadas_por_semana=honestas["denunciadas"] / pueblos_semana,
        ),
        fila_senales("visita_con_denuncia", tasa_acierto_visita_pct=100.0 * con_denuncia["hallazgos"] / con_denuncia["visitas"]),
        fila_senales("visita_con_antecedente", tasa_acierto_visita_pct=100.0 * con_antecedente["hallazgos"] / con_antecedente["visitas"]),
    ]
    return [
        escribir_csv("p1_senales.csv", pd.DataFrame(senales)),
        escribir_csv("p1_dinamica_2anios.csv", pd.DataFrame(dinamica)),
        escribir_csv("p4_bucle_memoria.csv", pd.DataFrame(bucle)),
    ]


# --- Historiales --------------------------------------------------------------------------------


def contar_celdas_hueco(variante, dataset, n_pueblos=None):
    """Visitas y población en cada celda de memoria de inspección (alta o baja) × antecedente (sí o no)."""
    hasta = slice(None) if n_pueblos is None else slice(0, n_pueblos)
    fotos = dataset._fotos[hasta, :-1]  # [pueblos, semanas, casas, features]
    acciones = dataset._accion[hasta]
    hallazgos = (dataset._r_simple[hasta] > 0).ravel()
    columna_memoria = dataset.nombres_features.index("inspeccion_sin_hallazgo_reciente")
    columna_antecedente = dataset.nombres_features.index("antecedente_positivo")

    # Features de la casa visitada en cada paso, con la foto de su semana
    pueblos = np.arange(acciones.shape[0])[:, None]
    semanas = (np.arange(acciones.shape[1]) // dataset._visitas_semana)[None, :]
    memoria_visita = (fotos[pueblos, semanas, acciones, columna_memoria] > 0.5).ravel()
    antecedente_visita = (fotos[pueblos, semanas, acciones, columna_antecedente] > 0).ravel()
    memoria_poblacion = fotos[..., columna_memoria] > 0.5
    antecedente_poblacion = fotos[..., columna_antecedente] > 0

    celdas = (
        ("Memoria baja (<= 0,5), sin antecedente", False, False),
        ("Memoria baja (<= 0,5), con antecedente", False, True),
        ("Memoria alta (> 0,5), con antecedente", True, True),
        ("Memoria alta (> 0,5), sin antecedente", True, False),
    )
    filas = []
    for etiqueta, memoria_alta, con_antecedente in celdas:
        en_celda = (memoria_visita == memoria_alta) & (antecedente_visita == con_antecedente)
        poblacion = (memoria_poblacion == memoria_alta) & (antecedente_poblacion == con_antecedente)
        visitas = int(en_celda.sum())
        encontrados = int(hallazgos[en_celda].sum())
        filas.append({
            "variante": variante,
            "celda": etiqueta,
            "memoria_alta": memoria_alta,
            "antecedente": con_antecedente,
            "visitas": visitas,
            "visitas_pct": 100.0 * visitas / memoria_visita.size,
            "hallazgos": encontrados,
            "aciertos_pct": 100.0 * encontrados / visitas if visitas else float("nan"),
            "poblacion_casas_semana": int(poblacion.sum()),
            "poblacion_pct": 100.0 * poblacion.sum() / memoria_poblacion.size,
        })
    return filas


def reproducir_criterio(variante, dataset):
    """Vuelve a jugar el criterio sobre los pueblos de entrenamiento y mide qué visitó.

    Devuelve la fila de p2_historial_visitas.csv. Falla si el criterio no repite las acciones guardadas.
    """
    manifiesto = dataset.manifiesto
    config_criterio = ConfigCriterio(**manifiesto["criterio"])
    semilla_criterio = int(manifiesto["semilla_criterio"])
    columna_denuncia = dataset.nombres_features.index("denuncia_semana")
    columna_antecedente = dataset.nombres_features.index("antecedente_positivo")
    grupo = grupo_hogares_de_split(manifiesto.get("grupo_hogares"), "entrenamiento")

    al_azar = []
    hallazgos = []
    con_denuncia = []
    con_antecedente = []
    nunca_visitadas_pct = []
    for indice, semilla_pueblo in enumerate(dataset.semillas):
        pueblo = crear_pueblo(manifiesto["parametros"], grupo, manifiesto["fuente_consumos"])
        obs = pueblo.reset(semilla_pueblo)
        rng = np.random.default_rng([semilla_criterio, semilla_pueblo])
        criterio = CriterioActual(pueblo.nombres_features, config_criterio, rng)
        visitadas = set()
        for paso in range(dataset._pasos):
            # El criterio sortea primero si explora: se mira en una copia del generador, sin consumirlo
            copia = np.random.default_rng()
            copia.bit_generator.state = rng.bit_generator.state
            al_azar.append(bool(copia.random() < config_criterio.epsilon))

            casa = criterio.elegir(obs)
            if casa != int(dataset._accion[indice, paso]):
                raise RuntimeError(f"Desfase al reproducir {variante} pueblo {semilla_pueblo} paso {paso}")
            con_denuncia.append(obs.features[casa, columna_denuncia] > 0)
            con_antecedente.append(obs.features[casa, columna_antecedente] > 0)
            visitadas.add(casa)
            obs, _, _, _, info = pueblo.step(casa)
            hallazgos.append(bool(info["hallazgo"]))
        nunca_visitadas_pct.append(100.0 * (1.0 - len(visitadas) / dataset._n_casas))

    al_azar = np.array(al_azar)
    hallazgos = np.array(hallazgos)
    con_denuncia = np.array(con_denuncia)
    con_antecedente = np.array(con_antecedente)
    aciertos_al_azar = float("nan")
    if al_azar.any():
        aciertos_al_azar = 100.0 * float(hallazgos[al_azar].mean())
    return {
        "variante": variante,
        "epsilon": float(config_criterio.epsilon),
        "visitas_totales": int(hallazgos.size),
        "pct_con_denuncia": 100.0 * float(con_denuncia.mean()),
        "pct_con_antecedente": 100.0 * float(con_antecedente.mean()),
        "pct_elegida_azar": 100.0 * float(al_azar.mean()),
        "aciertos_pct_total": 100.0 * float(hallazgos.mean()),
        "aciertos_pct_con_denuncia": 100.0 * float(hallazgos[con_denuncia].mean()),
        "aciertos_pct_con_antecedente": 100.0 * float(hallazgos[con_antecedente].mean()),
        "aciertos_pct_elegida_azar": aciertos_al_azar,
        "casas_nunca_visitadas_pct_media": float(np.mean(nunca_visitadas_pct)),
        "casas_nunca_visitadas_pct_desvio": float(np.std(nunca_visitadas_pct, ddof=0)),
    }


def preparar_historiales() -> list[Path]:
    """Composición de las visitas y el hueco de memoria en e000, e005 y e020."""
    visitas = []
    hueco = []
    for variante in VARIANTES:
        dataset = DatasetHistorial(CARPETA_HISTORIAL / variante, split="entrenamiento")
        visitas.append(reproducir_criterio(variante, dataset))
        hueco += contar_celdas_hueco(variante, dataset)
        if variante == "e005":
            # Los 40 pueblos con los que se ajusta el clasificador
            hueco += contar_celdas_hueco("e005_ajuste", dataset, n_pueblos=40)
    return [
        escribir_csv("p2_historial_visitas.csv", pd.DataFrame(visitas)),
        escribir_csv("p2_hueco_historial.csv", pd.DataFrame(hueco)),
    ]


def main() -> Path:
    asegurar_insumos()
    parametros = {
        "variantes_historial": list(VARIANTES),
        "semilla_muestra_ecd": SEMILLA,
        "semilla_recetas": SEMILLA_RECETAS,
        "semilla_pueblo_sintetico": SEMILLA_PUEBLO_SINTETICO,
    }
    corrida = crear_corrida("preparar_notebooks", parametros, semilla=SEMILLA, raiz=RAIZ / "runs")
    rutas = preparar_consumos() + preparar_recetas() + preparar_referencias() + preparar_historiales()
    metricas = []
    for ruta in rutas:
        metricas.append({"archivo": str(ruta.relative_to(RAIZ)), "bytes": ruta.stat().st_size})
    guardar_metricas(corrida, metricas)
    print(f"Corrida: {corrida.relative_to(RAIZ)}")
    for fila in metricas:
        print(f"  {fila['archivo']} ({fila['bytes']} B)")
    return corrida


if __name__ == "__main__":
    main()
