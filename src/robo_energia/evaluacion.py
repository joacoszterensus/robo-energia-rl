"""Evaluación en vivo en los pueblos de validación o de test del historial.

Los pueblos se recrean con los parámetros del manifiesto y se corre cada
política un episodio completo. Ojo: con la recompensa económica configurada, el
`r` que devuelve `step` es el económico; las métricas de recompensa simple salen
de `info["r_simple"]`. En el juguete `step` devuelve la simple directamente.
También registra las features de cada visita (comportamiento) y compara
políticas pueblo a pueblo (diferencia pareada).
"""

import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from .datos import Normalizador, PoliticaNormalizada
from .historial import (
    ConfigCriterio, CriterioActual, carpeta_de_split, crear_pueblo, grupo_hogares_de_split,
)
from .metodos.comun import PoliticaSinRevisita, rng_desempate
from .pueblo import NOMBRE_FEATURE_MEMORIA, Observacion, Politica, PoliticaAzar, PoliticaOraculo, Pueblo

SEMILLA_AZAR = 20261124  # independiente de las semillas de entrenamiento ⇒ mismo azar en todos los barridos
SEMILLA_MUESTREO = 20261125
FabricaPolitica = Callable[[Pueblo, int], Politica]  # (pueblo ya reseteado, semilla_pueblo)
Estimador = Callable[[Observacion, int], dict[str, float]]  # (obs, accion) → {"v": ..., "q": ...}
_METRICAS_ANTERIORES = ("aciertos_pct", "retorno", "infractores_distintos", "recompensa_economica_total")
METRICAS_RESUMEN = _METRICAS_ANTERIORES + (
    "cobro_kwh_total", "perdida_kwh_total", "energia_no_recuperada_kwh",
    "ingreso_cobro_ars", "costo_visitas_ars", "resultado_inspecciones_ars",
    "semanas_hasta_encontrar", "semanas_hasta_encontrar_nuevos", "pct_tramos_encontrados",
    "semanas_hasta_encontrar_censurada",
    "prevalencia_media_pct", "prevalencia_final_pct", "robo_kwh_total",
    "pct_visitas_denunciadas", "denuncias_por_mil_semana", "pct_denuncias_con_robo",
    "pct_hallazgos_conexion_directa", "pct_tramos_terminados_solos",
    "inspecciones", "hallazgos", "recompensa_total",
)
METRICAS_CORTE = (
    "aciertos_pct", "infractores_distintos", "resultado_inspecciones_ars",
    "recompensa_total", "recompensa_economica_total",  # #60: con saltos el corte va por recompensa, no por aciertos
)
METRICA_CORTE = "aciertos_pct"  # métrica y tolerancia por defecto de la regla de corte (#61)
TOLERANCIA_CORTE = 0.5
SEMANAS_CENSURA = 104  # demora que se le asigna a un tramo que nunca se encontró (dos años)

_FACTURA = "consumo_facturado_kwh"
_FACTURA_ZONA = "consumo_facturado_promedio_transformador_kwh"
_BALANCE = "balance_transformador_kwh"


# --- Políticas a evaluar -------------------------------------------------------------------------


def es_visita_de_memoria_sin_antecedente(
    obs: Observacion, accion: int, nombres: Sequence[str]
) -> bool:
    """True si la casa tiene memoria de inspección > 0,5 y antecedente 0 (features crudas).

    Es la zona donde argmax Q extrapola mal (bucle visita negativa → memoria 1 → Q la vuelve a elegir).
    """
    if NOMBRE_FEATURE_MEMORIA not in nombres:
        return False
    memoria = obs.features[accion, list(nombres).index(NOMBRE_FEATURE_MEMORIA)]
    antecedente = obs.features[accion, list(nombres).index("antecedente_positivo")]
    return bool(memoria > 0.5 and antecedente == 0)


def fabrica_de_pueblos(manifiesto: Mapping[str, Any], split: str) -> Callable[[], Pueblo]:
    """Fábrica del pueblo (parámetros y fuente del manifiesto, grupo de hogares del `split`)."""
    grupo = grupo_hogares_de_split(manifiesto.get("grupo_hogares"), carpeta_de_split(split))

    def crear() -> Pueblo:
        return crear_pueblo(manifiesto["parametros"], grupo, manifiesto["fuente_consumos"])

    return crear


def pueblos_de_test(manifiesto: Mapping[str, Any]) -> tuple[Callable[[], Pueblo], list[int]]:
    """Fábrica del pueblo (parámetros, grupo y fuente del manifiesto) y semillas de test."""
    semillas = []
    for semilla in manifiesto["splits"]["test"]:
        semillas.append(int(semilla))
    return fabrica_de_pueblos(manifiesto, "test"), semillas


def referencias(manifiesto: Mapping[str, Any]) -> dict[str, FabricaPolitica]:
    """Azar, criterio actual, criterio sin azar y oráculo, con las semillas de la evaluación.

    `criterio` (ε del manifiesto) sortea con `default_rng([semilla_criterio, semilla_pueblo])` como
    al generar el historial, así que reproduce exactamente las acciones guardadas.
    `criterio_e0` es el mismo criterio con ε = 0 (y la misma semilla): es lo que haría una
    cooperativa y es el comparador principal de los resultados.
    """
    config_criterio = ConfigCriterio(**manifiesto["criterio"])
    config_sin_azar = replace(config_criterio, epsilon=0.0)
    semilla_criterio = int(manifiesto["semilla_criterio"])
    return {
        "azar": lambda pueblo, semilla: PoliticaAzar(np.random.default_rng([SEMILLA_AZAR, semilla])),
        "criterio": lambda pueblo, semilla: CriterioActual(
            pueblo.nombres_features, config_criterio, np.random.default_rng([semilla_criterio, semilla])
        ),
        "criterio_e0": lambda pueblo, semilla: CriterioActual(
            pueblo.nombres_features, config_sin_azar, np.random.default_rng([semilla_criterio, semilla])
        ),
        "oraculo": lambda pueblo, semilla: PoliticaOraculo(pueblo.verdad_oraculo),
    }


def _estimador(metodo, normalizador: Normalizador) -> Estimador | None:
    """Función que estima V y Q de una acción con las redes del método (None si no tiene)."""
    if not hasattr(metodo, "estimar_valor"):
        return None

    def estimar(obs: Observacion, accion: int) -> dict[str, float]:
        casas = torch.from_numpy(normalizador.aplicar(obs.features)).unsqueeze(0)
        visitas = torch.tensor([float(obs.visitas_restantes)])
        valores = metodo.estimar_valor(casas, visitas, torch.tensor([accion], dtype=torch.long))
        estimado = {}
        for clave, valor in valores.items():
            estimado[clave] = float(valor.item())
        return estimado

    return estimar


def nombre_muestreada(nombre: str, temperatura: float = 1.0) -> str:
    """`<nombre>_muestreada` con T = 1 (la oficial) y `<nombre>_muestreada_t<T>` con otra temperatura (#44)."""
    if temperatura == 1:
        return f"{nombre}_muestreada"
    return f"{nombre}_muestreada_t{temperatura:g}"


def politicas_de_modelo(
    nombre: str, tipo: str, metodo, normalizador: Normalizador, semilla_modelo: int, modos: Sequence[str],
    indice_memoria: int | None = None, temperaturas: Sequence[float] = (),
) -> dict[str, tuple[FabricaPolitica, Estimador | None]]:
    """Políticas a evaluar de un método entrenado, ya envueltas en PoliticaNormalizada.

    Las greedy sortean los empates con `rng_desempate(semilla_modelo, semilla_pueblo)`.
    bc: `<nombre>_greedy`, `<nombre>_muestreada`; iql: además `<nombre>_argmax_q` (diagnóstico);
    dqn: `<nombre>_greedy`. Las de IQL y DQN llevan estimador de valor.
    Con `indice_memoria` (columna de la memoria de inspección), agrega de cada una la versión
    `<nombre>_<modo>_sin_revisita`, envuelta en `PoliticaSinRevisita` (sin reentrenar).
    Con `temperaturas`, suma `<nombre>_muestreada_t<T>` (BC e IQL) con el mismo rng que la muestreada;
    T = 1 se saltea porque es la muestreada.
    El clasificador arma sus políticas en su propio script y llama a `evaluar_politicas`.
    """
    if tipo not in ("bc", "dqn", "iql"):
        raise NotImplementedError(f"tipo '{tipo}' sin política de evaluación para métodos de torch")

    estimador = _estimador(metodo, normalizador)

    def envolver(politica: Politica) -> Politica:
        return PoliticaNormalizada(politica, normalizador)

    politicas: dict[str, tuple[FabricaPolitica, Estimador | None]] = {}
    if "greedy" in modos:
        politicas[f"{nombre}_greedy"] = (
            lambda pueblo, semilla: envolver(metodo.politica(rng_desempate(semilla_modelo, semilla))), estimador,
        )
    if "muestreada" in modos and tipo in ("bc", "iql"):
        politicas[f"{nombre}_muestreada"] = (
            lambda pueblo, semilla: envolver(
                metodo.politica_muestreada(np.random.default_rng([SEMILLA_MUESTREO, semilla_modelo, semilla]))
            ),
            estimador,
        )
        for temperatura in temperaturas:
            if temperatura == 1:
                continue
            politicas[nombre_muestreada(nombre, temperatura)] = (
                lambda pueblo, semilla, temp=temperatura: envolver(
                    metodo.politica_muestreada(np.random.default_rng([SEMILLA_MUESTREO, semilla_modelo, semilla]), temp)
                ),
                estimador,
            )
    if tipo == "iql":
        politicas[f"{nombre}_argmax_q"] = (
            lambda pueblo, semilla: envolver(metodo.politica_q(rng_desempate(semilla_modelo, semilla))), estimador,
        )
    if indice_memoria is not None:
        for clave, (fabrica, est) in list(politicas.items()):
            con_regla = fabrica
            if indice_memoria not in normalizador.indices_ocultos:
                # La regla mira la memoria cruda: va por fuera de PoliticaNormalizada.
                con_regla = lambda pueblo, semilla, f=fabrica: PoliticaSinRevisita(f(pueblo, semilla), indice_memoria)
            politicas[f"{clave}_sin_revisita"] = (con_regla, est)
    return politicas


# --- Un episodio ----------------------------------------------------------------------------------


class _TramosRobo:
    """Sigue los tramos semana a semana y registra el primer hallazgo de cada uno."""

    def __init__(self) -> None:
        self._semana = 0
        self._completo = True
        self._total = 0
        self._activos: dict[int, int | None] = {}  # casa → semana de inicio, None si ya se encontró
        self._demoras: list[int] = []
        self._demoras_nuevos: list[int] = []
        self._terminados: list[int] = []  # lo que robaron los tramos que terminaron solos (μ) sin ser encontrados

    def registrar(self, info: Mapping[str, Any]) -> None:
        """Actualiza los tramos con lo que pasó en una visita."""
        if "semana" not in info or "verdad" not in info:
            self._completo = False
            return

        semana = info["semana"]
        if semana != self._semana:
            activos = {}
            for casa in np.flatnonzero(info["verdad"]):
                activos[casa] = self._activos.get(casa, semana)
            self._activos = activos
            for inicio in activos.values():
                self._total += inicio == semana
            self._semana = semana

        if info["hallazgo"]:
            casa = info["casa"]
            inicio = self._activos.get(casa)
            if inicio is not None:
                self._activos[casa] = None
                self._demoras.append(semana - inicio)
                if inicio > 1:
                    self._demoras_nuevos.append(semana - inicio)

        for casa in info.get("salieron", ()):
            inicio = self._activos.get(int(casa))
            if inicio is not None:
                self._activos[int(casa)] = None
                self._terminados.append(semana + 1 - inicio)

    def metricas(self) -> dict[str, float]:
        """Demora media en encontrar los tramos y porcentaje encontrado (NaN si faltan datos)."""
        return {
            "semanas_hasta_encontrar": (
                float(np.mean(self._demoras)) if self._completo and self._demoras else np.nan
            ),
            "semanas_hasta_encontrar_nuevos": (
                float(np.mean(self._demoras_nuevos)) if self._completo and self._demoras_nuevos else np.nan
            ),
            "pct_tramos_encontrados": (
                100 * len(self._demoras) / self._total if self._completo and self._total else np.nan
            ),
            # Todos los tramos cuentan: el no encontrado vale SEMANAS_CENSURA, así que encontrar más no castiga.
            # El que terminó solo (μ) vale lo que robó sin ser encontrado, que es mayor que cualquier demora con
            # la que se lo habría encontrado. El que frena un vecino sigue valiendo SEMANAS_CENSURA.
            "semanas_hasta_encontrar_censurada": (
                (
                    sum(self._demoras) + sum(self._terminados)
                    + SEMANAS_CENSURA * (self._total - len(self._demoras) - len(self._terminados))
                ) / self._total
                if self._completo and self._total else np.nan
            ),
            "pct_tramos_terminados_solos": (
                100 * len(self._terminados) / self._total if self._completo and self._total else np.nan
            ),
        }


def correr_episodio(
    pueblo: Pueblo, semilla: int, politica_de: FabricaPolitica, estimador: Estimador | None = None
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Devuelve métricas del episodio y filas por paso con el retorno simple futuro.

    La energía no recuperada es una medida contable. El cobro puede incluir meses
    previos al episodio y solo representa una fracción del robo. La demora de los
    tramos activos en la semana 1 se mide desde esa semana y se excluye de la media
    de tramos nuevos por censura a izquierda. Las métricas de prevalencia y de kWh
    robados dependen de la política solo si el pueblo tiene dinámica.
    Un tramo que termina solo (μ, `info["salieron"]`) sigue contando como no encontrado, se informa aparte en
    `pct_tramos_terminados_solos` (0 y no NaN si μ = 0) y en la demora censurada vale lo que
    robó sin ser encontrado (no 104).
    Sobre las denuncias (#58, NaN si no se pueden calcular): `pct_visitas_denunciadas` es el % de visitas
    a casas denunciadas esa semana; `denuncias_por_mil_semana` y `pct_denuncias_con_robo` salen de las
    denuncias de cada semana (volumen cada 1000 casas y P(roba | denuncia)); `pct_hallazgos_conexion_directa`
    es el % de hallazgos que eran conexiones directas (solo con `robo_por_casa`).
    `visitas` son los lugares de la semana usados (pasos) e `inspecciones`, los que inspeccionaron una casa (#60):
    la acción `n_casas` no inspecciona. `aciertos_pct` es por inspección (NaN si no hubo ninguna); ojo: la
    `aciertos_pct_media` de `resumir` queda NaN para toda la política si en un solo episodio no hubo ninguna
    inspección (usar el cociente de `hallazgos_media` e `inspecciones_media`).
    """
    inicio = time.perf_counter()
    obs = pueblo.reset(semilla)
    politica = politica_de(pueblo, semilla)
    pasos: list[dict[str, float]] = []
    casas: set[int] = set()
    infractores: set[int] = set()
    hallazgos = 0
    r_economicas: list[float] = []
    cobros: list[float] = []
    perdidas: list[float] = []
    tramos = _TramosRobo()
    done = False
    trampa = 0
    nombres = pueblo.nombres_features
    indice_denuncia = None
    if "denuncia_semana" in nombres:
        indice_denuncia = nombres.index("denuncia_semana")
    visitas_denunciadas = denuncias = denuncias_con_robo = semanas_contadas = hallazgos_directa = 0
    semana_contada = 0
    inspeccionados: list[bool] = []
    con_tipo = False
    n_casas = obs.disponibles.size
    while not done:
        accion = politica.elegir(obs)
        salta = int(accion) == obs.disponibles.size
        if indice_denuncia is not None:
            denunciadas = obs.features[:, indice_denuncia] > 0
            if not salta:
                visitas_denunciadas += bool(denunciadas[accion])
        if not salta:
            trampa += es_visita_de_memoria_sin_antecedente(obs, accion, nombres)
        estimado = {}
        if estimador is not None and not salta:
            estimado = estimador(obs, accion)
        obs, r, gamma, done, info = pueblo.step(accion)
        inspecciono = info.get("inspeccion", True)
        inspeccionados.append(bool(inspecciono))
        if inspecciono:
            casas.add(int(info["casa"]))
        if info["hallazgo"]:
            hallazgos += 1
            infractores.add(int(info["casa"]))
        if "r_economica" in info:
            r_economicas.append(float(info["r_economica"]))
        if "cobro_kwh" in info:
            cobros.append(float(info["cobro_kwh"]))
        if "balances_cerrados_kwh" in info:
            perdida = 0.0
            for balance in info["balances_cerrados_kwh"].values():
                perdida += float(np.sum(balance))
            perdidas.append(perdida)
        if (
            indice_denuncia is not None and "verdad" in info
            and "semana" in info and info["semana"] != semana_contada
        ):
            semana_contada = info["semana"]
            denuncias += int(denunciadas.sum())
            denuncias_con_robo += int((denunciadas & info["verdad"]).sum())
            semanas_contadas += 1
        if "conexion_directa" in info:
            con_tipo = True
            if info["hallazgo"] and info["conexion_directa"]:
                hallazgos_directa += 1
        tramos.registrar(info)
        pasos.append({
            "paso": len(pasos),
            "accion": int(accion),
            "v": estimado.get("v", float("nan")),
            "q": estimado.get("q", float("nan")),
            "r_simple": float(info.get("r_simple", r)),
            "gamma": float(gamma),
        })
    # G_t = r_t + γ_t·G_{t+1}, hacia atrás; G_0 es el retorno descontado del episodio.
    futuro = 0.0
    for fila in reversed(pasos):
        futuro = fila["r_simple"] + fila["gamma"] * futuro
        fila["retorno_real_desde_t"] = futuro
    for fila, inspecciono in zip(pasos, inspeccionados):
        fila["inspeccion"] = inspecciono
    visitas = len(pasos)
    inspecciones = sum(inspeccionados)
    retorno_economico = float("nan")
    if r_economicas:
        descuento, retorno_economico = 1.0, 0.0
        for fila, r in zip(pasos, r_economicas):
            retorno_economico += descuento * r
            descuento *= fila["gamma"]
    recompensa_total = 0.0
    for fila in pasos:
        recompensa_total += fila["r_simple"]
    cobro_kwh = sum(cobros) if cobros else np.nan
    perdida_kwh = sum(perdidas) if perdidas else np.nan
    resumen_robo = {
        "prevalencia_media_pct": np.nan, "prevalencia_final_pct": np.nan, "robo_kwh_total": np.nan,
    }
    if hasattr(pueblo, "resumen_robo"):
        resumen_robo = pueblo.resumen_robo()
    config = getattr(pueblo, "configuracion", None)
    ingreso_cobro = getattr(config, "tarifa_kwh", np.nan) * cobro_kwh
    costo_visitas = getattr(config, "costo_visita", np.nan) * inspecciones
    metricas = {
        "visitas": visitas,
        "hallazgos": hallazgos,
        "aciertos_pct": 100 * hallazgos / inspecciones if inspecciones else np.nan,
        "retorno": pasos[0]["retorno_real_desde_t"],
        "recompensa_total": float(recompensa_total),
        "infractores_distintos": len(infractores),
        "casas_distintas": len(casas),
        "frac_visitas_memoria_sin_antecedente": trampa / inspecciones if inspecciones else np.nan,
        "recompensa_economica_total": float(sum(r_economicas)) if r_economicas else float("nan"),
        "retorno_economico": retorno_economico,
        "valor_inicial_v": pasos[0]["v"],
        "valor_inicial_q": pasos[0]["q"],
        "cobro_kwh_total": cobro_kwh,
        "perdida_kwh_total": perdida_kwh,
        "energia_no_recuperada_kwh": perdida_kwh - cobro_kwh,
        "ingreso_cobro_ars": ingreso_cobro,
        "costo_visitas_ars": costo_visitas,
        "resultado_inspecciones_ars": ingreso_cobro - costo_visitas,
        **resumen_robo,
        "pct_visitas_denunciadas": (
            100 * visitas_denunciadas / inspecciones
            if indice_denuncia is not None and inspecciones else np.nan
        ),
        "denuncias_por_mil_semana": (
            1000 * denuncias / (semanas_contadas * n_casas) if semanas_contadas else np.nan
        ),
        "pct_denuncias_con_robo": 100 * denuncias_con_robo / denuncias if denuncias else np.nan,
        "pct_hallazgos_conexion_directa": (
            100 * hallazgos_directa / hallazgos if con_tipo and hallazgos else np.nan
        ),
        **tramos.metricas(),
        "inspecciones": inspecciones,
        "segundos": time.perf_counter() - inicio,
    }
    return metricas, pasos


def sin_estimador(fabricas: Mapping[str, FabricaPolitica]) -> dict[str, tuple[FabricaPolitica, None]]:
    """Arma el formato de `evaluar_politicas` para políticas que no estiman valor: (fábrica, None)."""
    politicas = {}
    for nombre, fabrica in fabricas.items():
        politicas[nombre] = (fabrica, None)
    return politicas


def evaluar_politicas(
    crear_pueblo: Callable[[], Pueblo],
    semillas: Sequence[int],
    politicas: Mapping[str, tuple[FabricaPolitica, Estimador | None]],
    etiqueta: Mapping[str, Any] = {},
) -> tuple[list[dict], list[dict]]:
    """Para cada política y semilla de pueblo corre un episodio.

    Agrega `politica`, `semilla_pueblo` y la etiqueta (p. ej. `semilla_modelo`) a cada fila.
    Devuelve (métricas por episodio, valores por paso).
    """
    pueblo = crear_pueblo()
    metricas, valores = [], []
    for nombre, (politica_de, estimador) in politicas.items():
        for semilla in semillas:
            base = {"politica": nombre, **etiqueta, "semilla_pueblo": int(semilla)}
            fila, pasos = correr_episodio(pueblo, int(semilla), politica_de, estimador)
            metricas.append({**base, **fila})
            for paso in pasos:
                valores.append({**base, **paso})
    return metricas, valores


# --- Resumen entre semillas y pueblos --------------------------------------------------------------


def resumir(metricas: Sequence[Mapping]) -> list[dict]:
    """Por política: media y desvío entre semillas del modelo (de la media por pueblo) y desvío entre pueblos.

    Las métricas nuevas promedian los valores definidos, con igual peso por semilla.
    `<m>_ic95` guarda el margen ± de Student con desvío muestral (Bessel).
    Con menos de dos semillas válidas, como en las referencias, el margen es NaN.
    """
    por_politica: dict[str, list[Mapping]] = defaultdict(list)
    for fila in metricas:
        por_politica[fila["politica"]].append(fila)
    resumen = []
    for politica, filas in por_politica.items():
        conjunto_semillas, conjunto_pueblos = set(), set()
        for f in filas:
            conjunto_semillas.add(f.get("semilla_modelo", -1))
            conjunto_pueblos.add(f["semilla_pueblo"])
        semillas, pueblos = sorted(conjunto_semillas), sorted(conjunto_pueblos)
        fila_resumen: dict[str, Any] = {
            "politica": politica, "n_semillas": len(semillas), "n_pueblos": len(pueblos),
        }
        intervalos = {}
        for m in METRICAS_RESUMEN:
            anterior = m in _METRICAS_ANTERIORES
            tabla = np.full((len(semillas), len(pueblos)), np.nan)
            for f in filas:
                tabla[semillas.index(f.get("semilla_modelo", -1)), pueblos.index(f["semilla_pueblo"])] = f.get(m, np.nan)
            if not anterior:
                tabla = np.ma.masked_invalid(tabla)
            medias_semillas = tabla.mean(axis=1)
            medias_pueblos = tabla.mean(axis=0)
            media = tabla.mean() if anterior else medias_semillas.mean()
            fila_resumen[f"{m}_media"] = float(np.ma.filled(media, np.nan))
            fila_resumen[f"{m}_desvio_semillas"] = float(np.ma.filled(medias_semillas.std(), np.nan))
            fila_resumen[f"{m}_desvio_pueblos"] = float(np.ma.filled(medias_pueblos.std(), np.nan))
            medias_ic = np.ma.compressed(medias_semillas)
            n = len(medias_ic)
            margen = np.nan
            if n > 1:
                margen = float(t.ppf(0.975, n - 1) * medias_ic.std(ddof=1) / np.sqrt(n))
            intervalos[f"{m}_ic95"] = margen
        fila_resumen.update(intervalos)
        resumen.append(fila_resumen)
    return resumen


def resumir_por_paso(metricas: Sequence[Mapping]) -> list[dict]:
    """`resumir` por separado para cada `paso` de checkpoint; cada fila lleva `paso` primero."""
    pasos = []
    for fila in metricas:
        if fila["paso"] not in pasos:
            pasos.append(fila["paso"])
    curva = []
    for paso in sorted(pasos):
        del_paso = []
        for fila in metricas:
            if fila["paso"] == paso:
                del_paso.append(fila)
        for resumen in resumir(del_paso):
            curva.append({"paso": paso, **resumen})
    return curva


def elegir_corte(curva: Sequence[Mapping], metrica: str, tolerancia: float) -> list[dict]:
    """Por política, el primer paso cuya media de `metrica` queda a `tolerancia` o menos del máximo de la curva.

    Prefiere menos pasos y no persigue un máximo aislado. Las cinco métricas permitidas son "más es mejor".
    """
    if metrica not in METRICAS_CORTE:
        raise ValueError(f"La métrica del corte debe ser una de {METRICAS_CORTE}, no {metrica!r}.")
    if tolerancia < 0:
        raise ValueError("La tolerancia del corte no puede ser negativa.")
    politicas = []
    for fila in curva:
        if fila["politica"] not in politicas:
            politicas.append(fila["politica"])
    cortes = []
    for politica in politicas:
        puntos = []
        for fila in curva:
            valor = fila.get(f"{metrica}_media", np.nan)
            if fila["politica"] == politica and np.isfinite(valor):
                puntos.append((fila["paso"], float(valor)))
        if not puntos:
            continue
        puntos.sort()
        paso_maximo, maximo = puntos[0]
        for paso, valor in puntos:
            if valor > maximo:
                paso_maximo, maximo = paso, valor
        for paso, valor in puntos:
            if valor >= maximo - tolerancia:
                break
        cortes.append({
            "politica": politica, "metrica": metrica, "tolerancia": tolerancia, "paso_elegido": paso,
            "valor_elegido": valor, "paso_maximo": paso_maximo, "valor_maximo": maximo, "n_cortes": len(puntos),
        })
    return cortes


# --- Diferencia pareada por pueblo ------------------------------------------------------------------
# Todas las políticas se evalúan en los mismos pueblos de test, así que la unidad de análisis es el
# pueblo: se promedian las semillas de modelo dentro de cada pueblo y se compara pueblo a pueblo. El
# intervalo refleja la variación entre pueblos (n − 1 grados de libertad), mucho mayor que la que hay
# entre semillas.


def media_por_pueblo(
    metricas: pd.DataFrame | Sequence[Mapping[str, Any]], politica: str, metrica: str
) -> dict[int, float]:
    """Valor de `metrica` de `politica` en cada pueblo, promediando las semillas de modelo."""
    filas = metricas.to_dict("records") if isinstance(metricas, pd.DataFrame) else metricas
    valores: dict[int, list[float]] = defaultdict(list)
    for fila in filas:
        if fila["politica"] == politica and np.isfinite(fila.get(metrica, np.nan)):
            valores[int(fila["semilla_pueblo"])].append(float(fila[metrica]))
    medias = {}
    for pueblo, v in valores.items():
        medias[pueblo] = float(np.mean(v))
    return medias


def diferencia_pareada(
    metricas: pd.DataFrame | Sequence[Mapping[str, Any]], politica_a: str, politica_b: str, metrica: str,
    *, metricas_b: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, float]:
    """Diferencia `a − b` de `metrica` sobre los pueblos comunes, con su IC95.

    Con `metricas_b`, toma la política de referencia de esa otra corrida.
    Devuelve `media`, `ic95` (margen ±: t(0,975; n−1)·desvío/√n), `desvio` (muestral, ddof=1)
    y `n_pueblos`. Con un solo pueblo común, `desvio` e `ic95` son NaN.
    """
    a = media_por_pueblo(metricas, politica_a, metrica)
    b = media_por_pueblo(metricas if metricas_b is None else metricas_b, politica_b, metrica)
    comunes = sorted(set(a) & set(b))
    if not comunes:
        raise ValueError(f"No hay pueblos comunes entre '{politica_a}' y '{politica_b}' para '{metrica}'.")
    diferencias = []
    for pueblo in comunes:
        diferencias.append(a[pueblo] - b[pueblo])
    d = np.array(diferencias)
    n = len(d)
    desvio = float(d.std(ddof=1)) if n > 1 else float("nan")
    ic95 = float(t.ppf(0.975, n - 1) * desvio / np.sqrt(n)) if n > 1 else float("nan")
    return {"media": float(d.mean()), "ic95": ic95, "n_pueblos": n, "desvio": desvio}


# --- Comportamiento: features de las casas visitadas -------------------------------------------------


def _features_derivadas(columnas: dict) -> dict:
    """Indicadores sencillos (denuncia, antecedente, factura relativa, balance) a partir de las columnas."""
    derivadas = {}
    if _FACTURA in columnas and _FACTURA_ZONA in columnas:
        zona = columnas[_FACTURA_ZONA]
        derivadas["factura_relativa_zona"] = np.divide(
            columnas[_FACTURA], zona, out=np.full(zona.shape, np.nan), where=zona > 0,
        )
    if "denuncia_semana" in columnas:
        derivadas["denuncia"] = columnas["denuncia_semana"] > 0
    if "antecedente_positivo" in columnas:
        derivadas["antecedente"] = columnas["antecedente_positivo"] > 0
        if NOMBRE_FEATURE_MEMORIA in columnas:
            derivadas["memoria_sin_antecedente"] = (
                (columnas[NOMBRE_FEATURE_MEMORIA] > 0.5) & (columnas["antecedente_positivo"] == 0)
            )
    if _BALANCE in columnas:
        disponible = columnas.get("balance_disponible", True)
        derivadas["balance"] = np.where(disponible, columnas[_BALANCE], np.nan)
    return derivadas


def _media_disponible(columna: np.ndarray, disponibles: np.ndarray) -> float:
    """Media de la columna entre las casas disponibles con valor finito."""
    valores = columna[disponibles & np.isfinite(columna)]
    return float(valores.mean(dtype=np.float64)) if valores.size else np.nan


class PoliticaConRegistro:
    """Delega la elección y guarda la observación cruda de cada visita de un episodio.

    Con `criterios`, guarda la propensión de la casa elegida según cada criterio (`probabilidades` no sortea).
    """

    def __init__(
        self, politica: Politica, nombres_features: Sequence[str], criterios: Mapping[str, CriterioActual] = {},
    ) -> None:
        self._politica = politica
        self._criterios = criterios
        self._nombres_features = tuple(nombres_features)
        self._visitas_por_casa: Counter[int] = Counter()
        self.visitas: list[dict] = []

    def elegir(self, obs: Observacion) -> int:
        """Elige con la política interna y registra las features de la casa y de la población disponible."""
        accion = self._politica.elegir(obs)
        casa = int(accion)
        anteriores = self._visitas_por_casa[casa]
        columnas = dict(zip(self._nombres_features, obs.features.T, strict=True))
        columnas.update(_features_derivadas(columnas))
        visita = {
            "paso": len(self.visitas),
            "casa": casa,
            "revisita": anteriores > 0,
            "visitas_previas": anteriores,
        }
        for nombre, valores in columnas.items():
            visita[nombre] = valores[casa].item()
        for nombre, valores in columnas.items():
            visita[f"poblacion_{nombre}"] = _media_disponible(valores, obs.disponibles)
        for columna, criterio in self._criterios.items():
            visita[columna] = float(criterio.probabilidades(obs)[casa])
        if self._criterios:
            visita["n_disponibles"] = int(obs.disponibles.sum())
        self.visitas.append(visita)
        self._visitas_por_casa[casa] += 1
        return accion


def evaluar_comportamiento(
    crear_pueblo: Callable[[], Pueblo],
    semillas_pueblo: Sequence[int],
    politicas: Mapping[str, FabricaPolitica],
    semilla_modelo: int | None = None,
    config_criterio: ConfigCriterio | None = None,
) -> list[dict]:
    """Corre un episodio por política y pueblo, y devuelve una fila por visita.

    Además de las features, cada fila guarda la semana, el hallazgo, la recompensa económica y el cobro
    de esa visita, para poder acumular el resultado neto semana a semana.
    Con `config_criterio` (el del manifiesto), cada fila guarda `prop_criterio` (π_β con el ε del historial),
    `prop_criterio_e0` (ε = 0) y `n_disponibles` (#44).
    """
    pueblo = crear_pueblo()
    criterios = {}
    if config_criterio is not None:
        rng = np.random.default_rng(0)  # `probabilidades` no sortea: este rng no se usa
        criterios["prop_criterio"] = CriterioActual(pueblo.nombres_features, config_criterio, rng)
        criterios["prop_criterio_e0"] = CriterioActual(
            pueblo.nombres_features, replace(config_criterio, epsilon=0.0), rng
        )
    filas = []
    for nombre, fabrica in politicas.items():
        for semilla in semillas_pueblo:
            semilla = int(semilla)
            obs = pueblo.reset(semilla)
            politica = PoliticaConRegistro(fabrica(pueblo, semilla), pueblo.nombres_features, criterios)
            terminado = False
            while not terminado:
                casa = politica.elegir(obs)
                obs, _, _, terminado, info = pueblo.step(casa)
                visita = politica.visitas[-1]
                visita["hallazgo"] = bool(info["hallazgo"])
                visita["semana"] = int(info["semana"])
                # Sin balance el pueblo no calcula la recompensa económica: quedan en NaN.
                visita["r_economica"] = float(info.get("r_economica", np.nan))
                visita["cobro_kwh"] = float(info.get("cobro_kwh", np.nan))
            etiqueta = {"politica": nombre, "semilla_modelo": semilla_modelo, "semilla_pueblo": semilla}
            for visita in politica.visitas:
                filas.append({**etiqueta, **visita})
    return filas
