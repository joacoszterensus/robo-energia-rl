"""Clasificación supervisada de visitas y políticas top-k para el pueblo."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from ..historial import CriterioActual, cargar_pueblo, carpeta_de_split
from ..pueblo import Observacion
from ..datos import Normalizador
from ..registro import cargar_config
from .comun import PoliticaSinRevisita, elegir_maximo, rng_desempate

_CLASIFICADORES = {"logistica": LogisticRegression, "gbm": HistGradientBoostingClassifier}
VARIANTES = ("prob", "valor")
SOPORTES = {"top_n": "top", "umbral": "umbral", "alfa": "alfa"}  # tipo de soporte (#63) → prefijo del nombre


@dataclass(frozen=True)
class DatasetSupervisado:
    """Una fila por visita: features previas, si hubo hallazgo y el cobro en kWh."""

    features: NDArray[np.float32]
    hallazgo: NDArray[np.bool_]
    cobro_kwh: NDArray[np.float64]
    nombres_features: tuple[str, ...]


def armar_dataset(
    carpeta: str | Path, split: str, semillas: Sequence[int] | None = None,
) -> DatasetSupervisado:
    """Una fila por visita, con las features crudas previas de la casa inspeccionada.

    Hay sesgo de selección: solo tienen etiqueta las casas que el criterio actual
    decidió inspeccionar. `hallazgo` y `cobro_kwh` vienen del historial de visitas.
    """
    carpeta = Path(carpeta)
    manifiesto = cargar_config(carpeta / "manifiesto.yaml")
    semillas = manifiesto["splits"][split] if semillas is None else semillas
    if not semillas:
        raise ValueError(f"No hay pueblos pedidos para el split {split}.")
    visitas_semana = manifiesto["visitas_por_semana"]
    features, hallazgos, cobros = [], [], []
    for semilla in semillas:
        pueblo = cargar_pueblo(carpeta / split / f"pueblo_{semilla}.npz")
        semanas = pueblo["paso"] // visitas_semana
        # La casa elegida todavía está disponible: su marca semanal sigue en cero.
        features.append(pueblo["fotos"][:, semanas, pueblo["accion"]].T)
        hallazgos.append(pueblo["hallazgo"])
        cobros.append(pueblo["cobro_kwh"])
    return DatasetSupervisado(
        np.concatenate(features), np.concatenate(hallazgos), np.concatenate(cobros),
        tuple(manifiesto["features"]),
    )


def entrenar_clasificador(
    tipo: str, dataset: DatasetSupervisado, params: Mapping[str, Any], semilla: int,
    normalizador: Normalizador,
) -> LogisticRegression | HistGradientBoostingClassifier:
    """Ajusta p(hallazgo) sobre visitas, con normalización para la logística."""
    if not dataset.hallazgo.any() or dataset.hallazgo.all():
        raise ValueError("El entrenamiento necesita visitas con y sin hallazgo.")
    features = dataset.features
    if tipo == "logistica":
        features = normalizador.aplicar(features)
    return _CLASIFICADORES[tipo](random_state=semilla, **params).fit(features, dataset.hallazgo)


def entrenar_regresor(
    dataset: DatasetSupervisado, params: Mapping[str, Any], semilla: int,
) -> HistGradientBoostingRegressor:
    """Ajusta E[cobro en kWh | hallazgo, features] con los cobros conocidos."""
    conocidas = dataset.hallazgo & np.isfinite(dataset.cobro_kwh)
    if not conocidas.any():
        raise ValueError("Faltan cobros conocidos con hallazgo; generá un historial con cobro_kwh.")
    return HistGradientBoostingRegressor(random_state=semilla, **params).fit(
        dataset.features[conocidas], dataset.cobro_kwh[conocidas],
    )


def _validar_parametro(tipo: str, valor: float) -> None:
    """Falla con un mensaje claro si `valor` no sirve para el soporte `tipo` (#63)."""
    if not np.isfinite(valor):
        raise ValueError(f"{tipo} debe ser finito, no {valor}.")
    if tipo == "top_n" and (valor != int(valor) or valor < 1):
        raise ValueError(f"top_n debe ser un entero mayor o igual que 1, no {valor}.")
    if tipo == "umbral" and not 0 < valor <= 1:
        raise ValueError(f"umbral debe estar en (0, 1], no {valor}.")
    if tipo == "alfa" and valor < 0:
        raise ValueError(f"alfa debe ser mayor o igual que 0, no {valor}.")


@dataclass(frozen=True)
class PoliticaTopK:
    """Elige el mayor puntaje disponible; en empate sortea con `rng` (sin `rng`, gana el menor índice).

    El ambiente enmascara las elegidas, así que tres llamadas completan el top-3
    con el presupuesto semanal del pueblo. `valor` puntúa en kWh esperados.
    Con `indice_memoria`, aplica `PoliticaSinRevisita`: saltea las casas inspeccionadas
    sin hallazgo hace poco (memoria > 0), salvo que no quede ninguna otra.

    Con `soporte` (#63) se queda cerca de lo que el criterio inspecciona, según su propensión π (con ε = 0):
    `top_n` deja solo las N de mayor π, `umbral` las de π ≥ umbral y `alfa` pondera el puntaje por π^α.
    Se aplica en `elegir` y no en `puntajes` (así `medir_empates` no cambia); con la regla de no revisitar
    se aplica sobre las casas que la regla permite (π se renormaliza sobre ellas).
    """

    clasificador: LogisticRegression | HistGradientBoostingClassifier
    variante: str = "prob"
    regresor: HistGradientBoostingRegressor | None = None
    normalizador: Normalizador | None = None
    indice_memoria: int | None = None
    rng: np.random.Generator | None = None  # desempate; los .joblib viejos cargan con rng=None
    criterio: CriterioActual | None = None  # criterio sin azar del historial (#63); solo lo usa el soporte
    soporte: str | None = None  # None (como antes), "top_n", "umbral" o "alfa"
    parametro_soporte: float = 0.0  # N, umbral de π o α

    def __post_init__(self) -> None:
        if self.variante not in VARIANTES:
            raise ValueError(f"Variante desconocida: {self.variante}; opciones: {VARIANTES}.")
        if self.variante == "valor" and self.regresor is None:
            raise ValueError("La variante valor necesita un regresor de energía.")
        if self.soporte is not None:
            self._validar_soporte()

    def _validar_soporte(self) -> None:
        """Falla con un mensaje claro si el soporte o su parámetro no sirven."""
        if self.soporte not in SOPORTES:
            raise ValueError(f"Soporte desconocido: {self.soporte}; opciones: {tuple(SOPORTES)}.")
        if self.criterio is None:
            raise ValueError("El soporte necesita el criterio del historial.")
        if self.criterio.config.epsilon != 0:
            raise ValueError("El soporte usa el criterio sin azar (epsilon = 0).")
        _validar_parametro(self.soporte, self.parametro_soporte)

    def probabilidades(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        """Probabilidad de hallazgo por casa, a partir de features crudas."""
        if self.normalizador is not None:
            features = self.normalizador.aplicar(features)
        return self.clasificador.predict_proba(features)[:, 1]

    def puntajes(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        """Puntaje por casa: la probabilidad, o la probabilidad por los kWh esperados (variante valor)."""
        puntajes = self.probabilidades(features)
        if self.variante == "valor":
            energia = np.maximum(self.regresor.predict(features), 0.0)
            puntajes = puntajes * energia
        return puntajes

    def restringir(self, puntajes, obs: Observacion, disponibles) -> NDArray[np.float64]:
        """Aplica el soporte del criterio (#63) a los puntajes de las casas `disponibles` de `obs`.

        top_n: solo las N de mayor propensión (los empates en la N-ésima entran); umbral: solo las de π ≥ umbral
        (o la de π máxima si ninguna llega); alfa: puntaje·π^α. Las de afuera quedan en −inf.
        """
        propension = self.criterio.probabilidades(obs)[disponibles]
        if self.soporte == "alfa":
            return puntajes * propension ** self.parametro_soporte
        if self.soporte == "top_n":
            n = min(int(self.parametro_soporte), propension.size)
            corte = np.sort(propension)[::-1][n - 1]
        else:
            corte = min(self.parametro_soporte, propension.max())
        return np.where(propension >= corte, puntajes, -np.inf)

    def elegir(self, obs: Observacion) -> int:
        """Elige la casa disponible de mayor puntaje; los empates se sortean con `rng`."""
        if self.indice_memoria is not None:
            return PoliticaSinRevisita(replace(self, indice_memoria=None), self.indice_memoria).elegir(obs)
        disponibles = np.flatnonzero(obs.disponibles)
        if not disponibles.size:
            raise ValueError("No hay casas disponibles.")
        puntajes = self.puntajes(obs.features[disponibles])
        if self.soporte is not None:
            puntajes = self.restringir(puntajes, obs, disponibles)
        return int(disponibles[elegir_maximo(puntajes, self.rng)])


def fabrica_topk(politica: PoliticaTopK, semilla_modelo: int):
    """Fábrica de política para `evaluar_politicas`: la misma política con su desempate sembrado."""

    def crear(pueblo, semilla_pueblo: int) -> PoliticaTopK:
        return replace(politica, rng=rng_desempate(semilla_modelo, semilla_pueblo))

    return crear


def variantes_de_soporte(soporte: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Las variantes de soporte (#63) de la config: una por base, tipo y valor, en el orden de la config.

    Sin `soporte` devuelve []. Falla si hay claves o bases desconocidas o valores que no son números
    (PyYAML lee `1e-8` como texto: en la config va `1.0e-8`).
    """
    if not soporte:
        return []
    desconocidas = set(soporte) - {"bases", *SOPORTES}
    if desconocidas:
        raise ValueError(f"Claves desconocidas en soporte: {sorted(desconocidas)}.")
    variantes = []
    for base in soporte.get("bases", ["prob"]):
        if base not in VARIANTES:
            raise ValueError(f"Base desconocida en soporte: {base}; opciones: {VARIANTES}.")
        for tipo in SOPORTES:
            for valor in soporte.get(tipo, []):
                if isinstance(valor, bool) or not isinstance(valor, (int, float)):
                    raise ValueError(f"{tipo} necesita números (en YAML 1.0e-8, con punto), no {valor!r}.")
                _validar_parametro(tipo, valor)
                variantes.append({
                    "nombre": f"{base}_{SOPORTES[tipo]}{valor:g}", "base": base, "soporte": tipo, "parametro": valor,
                })
    return variantes


def elegir_soporte(
    resumen: Sequence[Mapping[str, Any]], familias: Mapping[str, Mapping[str, Any]], metrica: str = "aciertos_pct",
) -> list[dict[str, Any]]:
    """Por familia, el valor del soporte con mayor `<metrica>_media` en validación (empate: el primero).

    `resumen` son las filas de `evaluacion.resumir` en el orden de la grilla; las políticas que no están
    en `familias` se saltean. Una fila por familia con el valor elegido y sus métricas.
    """
    elegidas = {}
    cuantas = {}
    for fila in resumen:
        familia = familias.get(fila["politica"])
        if familia is None:
            continue
        nombre = familia["familia"]
        cuantas[nombre] = cuantas.get(nombre, 0) + 1
        if nombre in elegidas and fila[f"{metrica}_media"] <= elegidas[nombre][f"{metrica}_media"]:
            continue
        elegidas[nombre] = {
            "familia": nombre, "soporte": familia["soporte"], "parametro": familia["parametro"],
            "politica": fila["politica"],
            "aciertos_pct_media": fila["aciertos_pct_media"],
            "infractores_distintos_media": fila.get("infractores_distintos_media", float("nan")),
            "recompensa_economica_total_media": fila.get("recompensa_economica_total_media", float("nan")),
        }
    filas = []
    for nombre, fila in elegidas.items():
        filas.append({**fila, "n_valores": cuantas[nombre]})
    return filas


def contar_empates(puntajes: NDArray[np.float64], k: int) -> dict[str, int]:
    """Cuántas casas empatan en el máximo y en el corte del top-k, y cuántos puntajes distintos hay."""
    ordenados = np.sort(puntajes)[::-1]
    corte = ordenados[min(k, ordenados.size) - 1]
    return {
        "empatadas_en_maximo": int(np.sum(puntajes == ordenados[0])),
        "casas_hasta_el_corte": int(np.sum(puntajes >= corte)),
        "puntajes_distintos": int(np.unique(puntajes).size),
        "casas": int(puntajes.size),
    }


def medir_empates(
    politicas: Mapping[str, PoliticaTopK], carpeta: str | Path, split: str, semillas: Sequence[int], k: int,
) -> list[dict[str, Any]]:
    """Qué tan seguido hay empates en los puntajes de cada variante (una fila por variante).

    Es una medida barata y aproximada: no simula, mira los puntajes de todas las casas al inicio
    de cada semana (sin la máscara de las visitas de la semana ni la regla de no revisitar).
    """
    filas = []
    for variante, politica in politicas.items():
        semanas = 0
        empate_maximo = 0
        empate_top_k = 0
        suma_distintos = 0.0
        for semilla in semillas:
            ruta = Path(carpeta) / carpeta_de_split(split) / f"pueblo_{semilla}.npz"
            fotos = cargar_pueblo(ruta)["fotos"]  # [F, S + 1, N]
            for semana in range(fotos.shape[1] - 1):
                cuentas = contar_empates(politica.puntajes(fotos[:, semana, :].T), k)
                semanas += 1
                if cuentas["empatadas_en_maximo"] > 1:
                    empate_maximo += 1
                if cuentas["casas_hasta_el_corte"] > k:
                    empate_top_k += 1
                suma_distintos += cuentas["puntajes_distintos"] / cuentas["casas"]
        filas.append({
            "variante": variante,
            "semanas": semanas,
            "pct_semanas_empate_maximo": 100 * empate_maximo / semanas,
            "pct_semanas_empate_top_k": 100 * empate_top_k / semanas,
            "frac_puntajes_distintos": suma_distintos / semanas,
        })
    return filas
