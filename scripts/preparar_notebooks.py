"""Prepara los CSV resumidos que consumen los 4 notebooks de recorrido.

Calcula las estadísticas que requieren simulación, lectura de historiales o
muestreo de ECD-UY una sola vez, registra la corrida con `crear_corrida` en
`runs/` y escribe archivos chicos y versionables en `outputs/results/p<N>_*.csv`.

Requisitos previos en disco:
- `data/processed/ecd_uy/{consumo_mensual,hogares}.parquet`
  (generados con `scripts/descargar_ecd_uy.py --consolidar`).
- `data/processed/historial/{e000,e005,e020}/`
  (generados con `scripts/generar_historial.py --config configs/historial.yaml`).
  Si falta alguna de estas tres variantes, el script la genera automáticamente.
"""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.ecd_uy import cargar_consumos  # noqa: E402
from robo_energia.evaluacion import (  # noqa: E402
    es_visita_de_memoria_sin_antecedente,
    pueblos_de_test,
    referencias,
)
from robo_energia.historial import (  # noqa: E402
    ConfigCriterio,
    CriterioActual,
    DatasetHistorial,
    RUTA_ECD_UY,
    crear_pueblo,
    grupo_hogares_de_split,
)
from robo_energia.pueblo import Pueblo  # noqa: E402
from robo_energia.registro import cargar_config, crear_corrida, guardar_metricas  # noqa: E402
from robo_energia.pueblo import h1, h2, h3, h4  # noqa: E402

RESULTADOS = RAIZ / "outputs" / "results"
SEMILLA_PREP = 20261130
VARIANTES_HISTORIAL = ("e000", "e005", "e020")

# Valores medidos en runs/20261129T183952Z_clasificador_e005 (bitácora 29/11).
_BUCLE_CLASIFICADOR_BITACORA = (
    ("clf_logistica_prob", 97.8),
    ("clf_logistica_valor", 96.6),
    ("clf_gbm_prob", 55.3),
    ("clf_gbm_valor", 58.7),
    ("clf_logistica_prob_sin_revisita", 0.0),
    ("clf_logistica_valor_sin_revisita", 0.0),
    ("clf_gbm_prob_sin_revisita", 0.0),
    ("clf_gbm_valor_sin_revisita", 0.0),
)


def _asegurar_insumos() -> None:
    for nombre in ("consumo_mensual.parquet", "hogares.parquet"):
        ruta = RUTA_ECD_UY / nombre
        if not ruta.is_file():
            raise FileNotFoundError(
                f"Falta {ruta}. Ejecutá primero scripts/descargar_ecd_uy.py --consolidar."
            )
    faltantes = [
        v for v in VARIANTES_HISTORIAL
        if not (RAIZ / "data" / "processed" / "historial" / v / "manifiesto.yaml").is_file()
    ]
    if faltantes:
        subprocess.run(
            [
                sys.executable,
                str(RAIZ / "scripts" / "generar_historial.py"),
                "--config", str(RAIZ / "configs" / "historial.yaml"),
                "--variantes", *faltantes,
            ],
            check=True,
        )


def _escribir_csv(ruta: Path, filas: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def preparar_consumos(semilla: int = SEMILLA_PREP) -> tuple[Path, Path]:
    """Genera muestra de consumos medios por hogar (sintético vs ECD-UY) y estacionalidad sintética."""
    config = cargar_config(RAIZ / "configs" / "pueblo_dinamica.yaml")
    parametros = {**config["pueblo"], "anios": 2}
    pueblo = Pueblo(**parametros)
    pueblo.reset(900000)
    consumo_sint = pueblo._consumo_base  # [24, 2000]
    medios_sint = consumo_sint.mean(axis=0)

    estacional_sint = consumo_sint.reshape(2, 12, -1).mean(axis=(0, 2))
    filas_est = [
        {"mes_calendario": mes + 1, "consumo_medio_kwh": float(estacional_sint[mes])}
        for mes in range(12)
    ]

    grupos = cargar_consumos(RUTA_ECD_UY)
    ecd_todos = np.vstack([grupos["entrenamiento"], grupos["test"]])
    rng = np.random.default_rng(semilla)
    indices = rng.choice(ecd_todos.shape[0], size=medios_sint.size, replace=False)
    medios_ecd = ecd_todos[indices].mean(axis=1)

    filas_muestra = [
        {"fuente": "sintetico", "hogar": i, "consumo_medio_kwh": float(v)}
        for i, v in enumerate(medios_sint)
    ] + [
        {"fuente": "ecd_uy", "hogar": int(idx), "consumo_medio_kwh": float(v)}
        for idx, v in zip(indices, medios_ecd)
    ]

    ruta_muestra = RESULTADOS / "p1_consumos_muestra.csv"
    ruta_est = RESULTADOS / "p1_estacionalidad_sintetica.csv"
    _escribir_csv(ruta_muestra, filas_muestra)
    _escribir_csv(ruta_est, filas_est)
    return ruta_muestra, ruta_est


def preparar_recetas(semilla: int = 29) -> Path:
    """Genera las series mensuales del ejemplo de recetas TDD2022 (igual a graficar_recetas.py)."""
    tipico, amplitud, sigma = 250.0, 0.18, 0.15
    rng_base, rng_h1, rng_h2, rng_h3, rng_h4 = (
        np.random.default_rng(s) for s in np.random.SeedSequence(semilla).spawn(5)
    )
    meses = np.arange(1, 13)
    real = tipico * (1 + amplitud * np.cos(2 * np.pi * (meses - 1) / meses.size))
    real *= rng_base.lognormal(sigma=sigma, size=meses.size)
    s_h1 = h1(real, rng_h1)
    s_h2 = h2(real, rng_h2)
    s_h3 = h3(real, rng_h3)
    s_h4 = h4(real, tipico, rng_h4)
    filas = [
        {
            "mes": int(m),
            "real_kwh": float(real[i]),
            "h1_kwh": float(s_h1[i]),
            "h2_kwh": float(s_h2[i]),
            "h3_kwh": float(s_h3[i]),
            "h4_kwh": float(s_h4[i]),
        }
        for i, m in enumerate(meses)
    ]
    ruta = RESULTADOS / "p1_recetas_robo.csv"
    _escribir_csv(ruta, filas)
    return ruta


def preparar_senales_y_dinamica() -> tuple[Path, Path, Path]:
    """Mide denuncias, dinámica semanal de ladrones y bucle de referencias en los pueblos de test."""
    manifiesto = cargar_config(RAIZ / "data" / "processed" / "historial" / "e005" / "manifiesto.yaml")
    crear, semillas = pueblos_de_test(manifiesto)
    refs = referencias(manifiesto)
    n_semanas = int(manifiesto["semanas"])
    visitas_semana = int(manifiesto["visitas_por_semana"])

    # 1. Dinámica de ladrones activos + bucle de memoria en referencias
    filas_dinamica = []
    filas_bucle = []
    for nombre, fabrica in refs.items():
        curvas = []
        trampa = 0
        total = 0
        for semilla in semillas:
            pueblo = crear()
            obs = pueblo.reset(semilla)
            politica = fabrica(pueblo, semilla)
            semanal = []
            paso = 0
            done = False
            while not done:
                if paso % visitas_semana == 0:
                    semanal.append(int(pueblo.verdad_oraculo().sum()))
                accion = politica.elegir(obs)
                trampa += int(es_visita_de_memoria_sin_antecedente(obs, accion, pueblo.nombres_features))
                total += 1
                obs, _, _, done, _ = pueblo.step(accion)
                paso += 1
            curvas.append(semanal)
        matriz = np.array(curvas, dtype=np.float64)
        for semana in range(n_semanas):
            filas_dinamica.append({
                "politica": nombre,
                "semana": semana + 1,
                "ladrones_activos_media": float(matriz[:, semana].mean()),
                "ladrones_activos_desvio": float(matriz[:, semana].std(ddof=0)),
            })
        filas_bucle.append({
            "politica": nombre,
            "memoria_sin_antecedente_pct": 100.0 * trampa / total,
            "fuente": "simulacion_e005_test",
        })

    for politica, pct in _BUCLE_CLASIFICADOR_BITACORA:
        filas_bucle.append({
            "politica": politica,
            "memoria_sin_antecedente_pct": pct,
            "fuente": "bitacora_20261129_clasificador_e005",
        })

    # 2. Señales semanales bajo el criterio en los mismos 10 pueblos de test
    rob_den = rob_total = hon_den = hon_total = 0
    vis_den = vis_den_hit = vis_ant = vis_ant_hit = 0
    for semilla in semillas:
        pueblo = crear()
        obs = pueblo.reset(semilla)
        politica = refs["criterio"](pueblo, semilla)
        idx_den = pueblo.nombres_features.index("denuncia_semana")
        idx_ant = pueblo.nombres_features.index("antecedente_positivo")
        done = False
        paso = 0
        while not done:
            if paso % visitas_semana == 0:
                verdad = pueblo.verdad_oraculo()
                den = obs.features[:, idx_den] > 0
                rob_den += int((verdad & den).sum())
                rob_total += int(verdad.sum())
                hon_den += int((~verdad & den).sum())
                hon_total += int((~verdad).sum())
            accion = politica.elegir(obs)
            tiene_den = bool(obs.features[accion, idx_den] > 0)
            tiene_ant = bool(obs.features[accion, idx_ant] > 0)
            obs, _, _, done, info = pueblo.step(accion)
            if tiene_den:
                vis_den += 1
                vis_den_hit += int(info["hallazgo"])
            if tiene_ant:
                vis_ant += 1
                vis_ant_hit += int(info["hallazgo"])
            paso += 1

    total_den = rob_den + hon_den
    n_pueblos_sem = len(semillas) * n_semanas
    filas_senales = [
        {
            "grupo": "ladrones",
            "tasa_denuncia_pct": 100.0 * rob_den / rob_total,
            "fraccion_denuncias_pct": 100.0 * rob_den / total_den,
            "casas_denunciadas_por_semana": rob_den / n_pueblos_sem,
            "tasa_acierto_visita_pct": float("nan"),
        },
        {
            "grupo": "honestas",
            "tasa_denuncia_pct": 100.0 * hon_den / hon_total,
            "fraccion_denuncias_pct": 100.0 * hon_den / total_den,
            "casas_denunciadas_por_semana": hon_den / n_pueblos_sem,
            "tasa_acierto_visita_pct": float("nan"),
        },
        {
            "grupo": "visita_con_denuncia",
            "tasa_denuncia_pct": float("nan"),
            "fraccion_denuncias_pct": float("nan"),
            "casas_denunciadas_por_semana": float("nan"),
            "tasa_acierto_visita_pct": 100.0 * vis_den_hit / vis_den,
        },
        {
            "grupo": "visita_con_antecedente",
            "tasa_denuncia_pct": float("nan"),
            "fraccion_denuncias_pct": float("nan"),
            "casas_denunciadas_por_semana": float("nan"),
            "tasa_acierto_visita_pct": 100.0 * vis_ant_hit / vis_ant,
        },
    ]

    ruta_sen = RESULTADOS / "p1_senales.csv"
    ruta_din = RESULTADOS / "p1_dinamica_2anios.csv"
    ruta_buc = RESULTADOS / "p4_bucle_memoria.csv"
    _escribir_csv(ruta_sen, filas_senales)
    _escribir_csv(ruta_din, filas_dinamica)
    _escribir_csv(ruta_buc, filas_bucle)
    return ruta_sen, ruta_din, ruta_buc


def _celdas_hueco(variante: str, ds: DatasetHistorial, n_pueblos: int | None = None) -> list[dict]:
    pueblos_sl = slice(None) if n_pueblos is None else slice(0, n_pueblos)
    fotos = ds._fotos[pueblos_sl, :-1]  # [P, S, N, F]
    acciones = ds._accion[pueblos_sl]
    hallazgos = ds._r_simple[pueblos_sl] > 0
    idx_mem = ds.nombres_features.index("inspeccion_sin_hallazgo_reciente")
    idx_ant = ds.nombres_features.index("antecedente_positivo")
    vs = ds._visitas_semana

    mem_vis = []
    ant_vis = []
    hal_vis = []
    for p in range(acciones.shape[0]):
        for t in range(acciones.shape[1]):
            w = t // vs
            casa = acciones[p, t]
            mem_vis.append(fotos[p, w, casa, idx_mem] > 0.5)
            ant_vis.append(fotos[p, w, casa, idx_ant] > 0)
            hal_vis.append(bool(hallazgos[p, t]))
    mem_vis = np.array(mem_vis)
    ant_vis = np.array(ant_vis)
    hal_vis = np.array(hal_vis)

    mem_pop = fotos[..., idx_mem] > 0.5
    ant_pop = fotos[..., idx_ant] > 0
    total_vis = mem_vis.size
    total_pop = mem_pop.size

    definicion = (
        ("Memoria baja (<= 0,5), sin antecedente", False, False),
        ("Memoria baja (<= 0,5), con antecedente", False, True),
        ("Memoria alta (> 0,5), con antecedente", True, True),
        ("Memoria alta (> 0,5), sin antecedente", True, False),
    )
    filas = []
    for etiqueta, m_hi, a_hi in definicion:
        m_v = (mem_vis == m_hi) & (ant_vis == a_hi)
        m_p = (mem_pop == m_hi) & (ant_pop == a_hi)
        n_v = int(m_v.sum())
        n_h = int(hal_vis[m_v].sum())
        n_p = int(m_p.sum())
        filas.append({
            "variante": variante,
            "celda": etiqueta,
            "memoria_alta": m_hi,
            "antecedente": a_hi,
            "visitas": n_v,
            "visitas_pct": 100.0 * n_v / total_vis,
            "hallazgos": n_h,
            "aciertos_pct": 100.0 * n_h / n_v if n_v else float("nan"),
            "poblacion_casas_semana": n_p,
            "poblacion_pct": 100.0 * n_p / total_pop,
        })
    return filas


def preparar_historial() -> tuple[Path, Path]:
    """Extrae composición de visitas, tasas por tipo y el hueco de memoria en e000/e005/e020."""
    filas_visitas = []
    filas_hueco = []

    for variante in VARIANTES_HISTORIAL:
        carpeta = RAIZ / "data" / "processed" / "historial" / variante
        ds = DatasetHistorial(carpeta, split="entrenamiento")
        m = ds.manifiesto
        cfg_crit = ConfigCriterio(**m["criterio"])
        sem_crit = int(m["semilla_criterio"])
        idx_den = ds.nombres_features.index("denuncia_semana")
        idx_ant = ds.nombres_features.index("antecedente_positivo")
        grupo = grupo_hogares_de_split(m.get("grupo_hogares"), "entrenamiento")

        fue_azar, hallazgos, con_den, con_ant = [], [], [], []
        nunca_pct = []
        for p_idx, sem_pueblo in enumerate(ds.semillas):
            pueblo = crear_pueblo(m["parametros"], grupo, m["fuente_consumos"])
            obs = pueblo.reset(sem_pueblo)
            rng = np.random.default_rng([sem_crit, sem_pueblo])
            crit = CriterioActual(pueblo.nombres_features, cfg_crit, rng)
            visitadas = set()
            for t in range(ds._pasos):
                rng_espejo = np.random.default_rng()
                rng_espejo.bit_generator.state = rng.bit_generator.state
                es_azar = bool(rng_espejo.random() < cfg_crit.epsilon)

                casa = crit.elegir(obs)
                if casa != int(ds._accion[p_idx, t]):
                    raise RuntimeError(f"Desfase al reproducir {variante} pueblo {sem_pueblo} paso {t}")
                con_den.append(obs.features[casa, idx_den] > 0)
                con_ant.append(obs.features[casa, idx_ant] > 0)
                fue_azar.append(es_azar)
                visitadas.add(casa)
                obs, _, _, _, info = pueblo.step(casa)
                hallazgos.append(bool(info["hallazgo"]))
            nunca_pct.append(100.0 * (1.0 - len(visitadas) / ds._n_casas))

        fue_azar_arr = np.array(fue_azar)
        hal_arr = np.array(hallazgos)
        den_arr = np.array(con_den)
        ant_arr = np.array(con_ant)
        filas_visitas.append({
            "variante": variante,
            "epsilon": float(cfg_crit.epsilon),
            "visitas_totales": int(hal_arr.size),
            "pct_con_denuncia": 100.0 * float(den_arr.mean()),
            "pct_con_antecedente": 100.0 * float(ant_arr.mean()),
            "pct_elegida_azar": 100.0 * float(fue_azar_arr.mean()),
            "aciertos_pct_total": 100.0 * float(hal_arr.mean()),
            "aciertos_pct_con_denuncia": 100.0 * float(hal_arr[den_arr].mean()),
            "aciertos_pct_con_antecedente": 100.0 * float(hal_arr[ant_arr].mean()),
            "aciertos_pct_elegida_azar": (
                100.0 * float(hal_arr[fue_azar_arr].mean()) if fue_azar_arr.any() else float("nan")
            ),
            "casas_nunca_visitadas_pct_media": float(np.mean(nunca_pct)),
            "casas_nunca_visitadas_pct_desvio": float(np.std(nunca_pct, ddof=0)),
        })
        filas_hueco.extend(_celdas_hueco(variante, ds))
        if variante == "e005":
            filas_hueco.extend(_celdas_hueco("e005_ajuste", ds, n_pueblos=40))

    ruta_visitas = RESULTADOS / "p2_historial_visitas.csv"
    ruta_hueco = RESULTADOS / "p2_hueco_historial.csv"
    _escribir_csv(ruta_visitas, filas_visitas)
    _escribir_csv(ruta_hueco, filas_hueco)
    return ruta_visitas, ruta_hueco


def main() -> Path:
    _asegurar_insumos()
    corrida = crear_corrida(
        "preparar_notebooks",
        {
            "variantes_historial": list(VARIANTES_HISTORIAL),
            "semilla_muestra_ecd": SEMILLA_PREP,
            "semilla_recetas": 29,
            "semilla_pueblo_sintetico": 900000,
        },
        semilla=SEMILLA_PREP,
        raiz=RAIZ / "runs",
    )
    rutas = [
        *preparar_consumos(),
        preparar_recetas(),
        *preparar_senales_y_dinamica(),
        *preparar_historial(),
    ]
    guardar_metricas(
        corrida,
        [{"archivo": str(r.relative_to(RAIZ)), "bytes": r.stat().st_size} for r in rutas],
    )
    print(f"Corrida: {corrida.relative_to(RAIZ)}")
    for r in rutas:
        print(f"  {r.relative_to(RAIZ)} ({r.stat().st_size} B)")
    return corrida


if __name__ == "__main__":
    main()
