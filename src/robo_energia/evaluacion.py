"""Evaluación en vivo en los pueblos de test del historial (#15).

Los pueblos de test se recrean con los parámetros del manifiesto y se corre cada
política un episodio completo. Ojo: con la recompensa económica configurada, el
`r` que devuelve `step` es el económico; las métricas de recompensa simple salen
de `info["r_simple"]`. En el juguete `step` devuelve la simple directamente.
"""

import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from scipy.stats import t

from .historial import ConfigCriterio, CriterioActual, crear_pueblo, grupo_hogares_de_split
from .interfaces import Observacion, Politica
from .metodos.comun import PoliticaSinRevisita
from .normalizacion import Normalizador, PoliticaNormalizada
from .pueblo import PoliticaAzar, PoliticaOraculo, Pueblo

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
)
SEMANAS_CENSURA = 104  # demora que se le asigna a un tramo que nunca se encontró (dos años)


def es_visita_de_memoria_sin_antecedente(
    obs: Observacion, accion: int, nombres: Sequence[str]
) -> bool:
    """True si la casa tiene memoria de inspección > 0,5 y antecedente 0 (features crudas).

    Es la zona donde argmax Q extrapola mal (bucle visita negativa → memoria 1 → Q la vuelve a elegir).
    """
    if "inspeccion_sin_hallazgo_reciente" not in nombres:
        return False
    memoria = obs.features[accion, list(nombres).index("inspeccion_sin_hallazgo_reciente")]
    antecedente = obs.features[accion, list(nombres).index("antecedente_positivo")]
    return bool(memoria > 0.5 and antecedente == 0)


def pueblos_de_test(manifiesto: Mapping[str, Any]) -> tuple[Callable[[], Pueblo], list[int]]:
    """Fábrica del pueblo (parámetros, grupo y fuente del manifiesto) y semillas de test."""
    grupo = grupo_hogares_de_split(manifiesto.get("grupo_hogares"), "test")

    def crear() -> Pueblo:
        return crear_pueblo(manifiesto["parametros"], grupo, manifiesto["fuente_consumos"])

    return crear, [int(s) for s in manifiesto["splits"]["test"]]


def referencias(manifiesto: Mapping[str, Any]) -> dict[str, FabricaPolitica]:
    """Azar, criterio actual y oráculo, con las semillas de la evaluación.

    El criterio sortea con `default_rng([semilla_criterio, semilla_pueblo])` como al generar
    el historial, así que reproduce exactamente las acciones guardadas del test.
    """
    config_criterio = ConfigCriterio(**manifiesto["criterio"])
    semilla_criterio = int(manifiesto["semilla_criterio"])
    return {
        "azar": lambda pueblo, semilla: PoliticaAzar(np.random.default_rng([SEMILLA_AZAR, semilla])),
        "criterio": lambda pueblo, semilla: CriterioActual(
            pueblo.nombres_features, config_criterio, np.random.default_rng([semilla_criterio, semilla])
        ),
        "oraculo": lambda pueblo, semilla: PoliticaOraculo(pueblo.verdad_oraculo),
    }


def _estimador(metodo, normalizador: Normalizador) -> Estimador | None:
    if not hasattr(metodo, "estimar_valor"):
        return None

    def estimar(obs: Observacion, accion: int) -> dict[str, float]:
        casas = torch.from_numpy(normalizador.aplicar(obs.features)).unsqueeze(0)
        visitas = torch.tensor([float(obs.visitas_restantes)])
        valores = metodo.estimar_valor(casas, visitas, torch.tensor([accion], dtype=torch.long))
        return {clave: float(v.item()) for clave, v in valores.items()}

    return estimar


def politicas_de_modelo(
    nombre: str, tipo: str, metodo, normalizador: Normalizador, semilla_modelo: int, modos: Sequence[str],
    indice_memoria: int | None = None,
) -> dict[str, tuple[FabricaPolitica, Estimador | None]]:
    """Políticas a evaluar de un método entrenado, ya envueltas en PoliticaNormalizada.

    bc: `<nombre>_greedy`, `<nombre>_muestreada`; iql: además `<nombre>_argmax_q` (diagnóstico);
    dqn: `<nombre>_greedy`. Las de IQL y DQN llevan estimador de valor (E2).
    Con `indice_memoria` (columna de la memoria de inspección), agrega de cada una la versión
    `<nombre>_<modo>_sin_revisita`, envuelta en `PoliticaSinRevisita` (sin reentrenar).
    El clasificador arma sus políticas en su propio script y llama a `evaluar_politicas`.
    """
    estimador = _estimador(metodo, normalizador)

    def envolver(politica: Politica) -> Politica:
        return PoliticaNormalizada(politica, normalizador)

    politicas: dict[str, tuple[FabricaPolitica, Estimador | None]] = {}
    if tipo not in ("bc", "dqn", "iql"):
        raise NotImplementedError(f"tipo '{tipo}' sin política de evaluación para métodos de torch")
    if "greedy" in modos:
        politicas[f"{nombre}_greedy"] = (lambda pueblo, semilla: envolver(metodo.politica()), estimador)
    if "muestreada" in modos and tipo in ("bc", "iql"):
        politicas[f"{nombre}_muestreada"] = (
            lambda pueblo, semilla: envolver(
                metodo.politica_muestreada(np.random.default_rng([SEMILLA_MUESTREO, semilla_modelo, semilla]))
            ),
            estimador,
        )
    if tipo == "iql":
        politicas[f"{nombre}_argmax_q"] = (lambda pueblo, semilla: envolver(metodo.politica_q()), estimador)
    if indice_memoria is not None:
        # La regla mira la feature cruda: el envoltorio va por fuera de PoliticaNormalizada.
        for clave, (fabrica, est) in list(politicas.items()):
            politicas[f"{clave}_sin_revisita"] = (
                lambda pueblo, semilla, f=fabrica: PoliticaSinRevisita(f(pueblo, semilla), indice_memoria), est,
            )
    return politicas


class _TramosRobo:
    """Sigue los tramos semana a semana y registra el primer hallazgo de cada uno."""

    def __init__(self) -> None:
        self._semana = 0
        self._completo = True
        self._total = 0
        self._activos: dict[int, int | None] = {}  # casa → semana de inicio, None si ya se encontró
        self._demoras: list[int] = []
        self._demoras_nuevos: list[int] = []

    def registrar(self, info: Mapping[str, Any]) -> None:
        if "semana" not in info or "verdad" not in info:
            self._completo = False
            return

        semana = info["semana"]
        if semana != self._semana:
            self._activos = {
                casa: self._activos.get(casa, semana) for casa in np.flatnonzero(info["verdad"])
            }
            self._total += sum(inicio == semana for inicio in self._activos.values())
            self._semana = semana

        if info["hallazgo"]:
            casa = info["casa"]
            inicio = self._activos.get(casa)
            if inicio is not None:
                self._activos[casa] = None
                self._demoras.append(semana - inicio)
                if inicio > 1:
                    self._demoras_nuevos.append(semana - inicio)

    def metricas(self) -> dict[str, float]:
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
            "semanas_hasta_encontrar_censurada": (
                (sum(self._demoras) + SEMANAS_CENSURA * (self._total - len(self._demoras))) / self._total
                if self._completo and self._total else np.nan
            ),
        }


def correr_episodio(
    pueblo: Pueblo, semilla: int, politica_de: FabricaPolitica, estimador: Estimador | None = None
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Devuelve métricas del episodio y filas por paso con el retorno simple futuro.

    La energía no recuperada es una medida contable. El cobro puede incluir meses
    previos al episodio y solo representa una fracción del robo. La demora de los
    tramos activos en la semana 1 se mide desde esa semana y se excluye de la media
    de tramos nuevos por censura a izquierda.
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
    while not done:
        accion = politica.elegir(obs)
        trampa += es_visita_de_memoria_sin_antecedente(obs, accion, nombres)
        estimado = estimador(obs, accion) if estimador is not None else {}
        obs, r, gamma, done, info = pueblo.step(accion)
        casas.add(int(info["casa"]))
        if info["hallazgo"]:
            hallazgos += 1
            infractores.add(int(info["casa"]))
        if "r_economica" in info:
            r_economicas.append(float(info["r_economica"]))
        if "cobro_kwh" in info:
            cobros.append(float(info["cobro_kwh"]))
        if "balances_cerrados_kwh" in info:
            balances = info["balances_cerrados_kwh"].values()
            perdidas.append(sum((float(np.sum(balance)) for balance in balances), 0.0))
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
    visitas = len(pasos)
    retorno_economico = float("nan")
    if r_economicas:
        descuento, retorno_economico = 1.0, 0.0
        for fila, r in zip(pasos, r_economicas):
            retorno_economico += descuento * r
            descuento *= fila["gamma"]
    cobro_kwh = sum(cobros) if cobros else np.nan
    perdida_kwh = sum(perdidas) if perdidas else np.nan
    config = getattr(pueblo, "configuracion", None)
    ingreso_cobro = getattr(config, "tarifa_kwh", np.nan) * cobro_kwh
    costo_visitas = getattr(config, "costo_visita", np.nan) * visitas
    metricas = {
        "visitas": visitas,
        "hallazgos": hallazgos,
        "aciertos_pct": 100 * hallazgos / visitas,
        "retorno": pasos[0]["retorno_real_desde_t"],
        "recompensa_total": float(sum(f["r_simple"] for f in pasos)),
        "infractores_distintos": len(infractores),
        "casas_distintas": len(casas),
        "frac_visitas_memoria_sin_antecedente": trampa / visitas,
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
        **tramos.metricas(),
        "segundos": time.perf_counter() - inicio,
    }
    return metricas, pasos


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
            valores.extend({**base, **paso} for paso in pasos)
    return metricas, valores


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
        semillas = sorted({f.get("semilla_modelo", -1) for f in filas})
        pueblos = sorted({f["semilla_pueblo"] for f in filas})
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
