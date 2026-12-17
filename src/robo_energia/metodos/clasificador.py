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
from ..evaluacion import METRICAS_RESUMEN
from ..pueblo import Observacion, no_inspeccionar
from ..datos import Normalizador
from ..registro import cargar_config
from .comun import PoliticaSinRevisita, elegir_maximo, rng_desempate

_CLASIFICADORES = {"logistica": LogisticRegression, "gbm": HistGradientBoostingClassifier}
VARIANTES = ("prob", "valor")
SOPORTES = {"top_n": "top", "umbral": "umbral", "alfa": "alfa"}  # tipo de soporte (#63) → prefijo del nombre
# SUPUESTO de diseño de la recompensa simple (Pueblo.step): +1 con hallazgo y −0,1 sin hallazgo. Inspeccionar
# conviene si P·1 − (1 − P)·0,1 > 0, o sea P > 0,1/1,1 (#60).
UMBRAL_SIMPLE = 0.1 / 1.1
OBJETIVOS_UMBRAL = {"prob": "recompensa_total", "valor": "recompensa_economica_total"}  # por defecto, por base (#60)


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


def _ocultar_columnas(features: NDArray[np.float32], ocultas: tuple[int, ...]) -> NDArray[np.float32]:
    """Enmascara las columnas crudas sin modificar la entrada."""
    if not ocultas:
        return features
    features = features.copy()
    features[..., ocultas] = 0.0
    return features


def entrenar_clasificador(
    tipo: str, dataset: DatasetSupervisado, params: Mapping[str, Any], semilla: int,
    normalizador: Normalizador,
) -> LogisticRegression | HistGradientBoostingClassifier:
    """Ajusta p(hallazgo) sobre visitas, con normalización para la logística."""
    if not dataset.hallazgo.any() or dataset.hallazgo.all():
        raise ValueError("El entrenamiento necesita visitas con y sin hallazgo.")
    if tipo == "logistica":
        features = normalizador.aplicar(dataset.features)
    else:
        features = _ocultar_columnas(dataset.features, normalizador.indices_ocultos)
    return _CLASIFICADORES[tipo](random_state=semilla, **params).fit(features, dataset.hallazgo)


def entrenar_regresor(
    dataset: DatasetSupervisado, params: Mapping[str, Any], semilla: int,
    normalizador: Normalizador | None = None,
) -> HistGradientBoostingRegressor:
    """Ajusta E[cobro en kWh | hallazgo, features] con los cobros conocidos."""
    conocidas = dataset.hallazgo & np.isfinite(dataset.cobro_kwh)
    if not conocidas.any():
        raise ValueError("Faltan cobros conocidos con hallazgo; generá un historial con cobro_kwh.")
    features = dataset.features[conocidas]
    if normalizador is not None:
        features = _ocultar_columnas(features, normalizador.indices_ocultos)
    return HistGradientBoostingRegressor(random_state=semilla, **params).fit(features, dataset.cobro_kwh[conocidas])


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

    Con `umbral_inspeccion` (#60) la regla elige la casa como siempre y después compara su puntaje calibrado
    contra el umbral: si no llega, devuelve `no_inspeccionar(obs)`. `calibracion` = (a, b): Platt sobre la
    probabilidad (`prob`) o recta sobre p̂·k̂ en kWh de cobro (`valor`); sin ella el umbral usa el puntaje crudo.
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
    umbral_inspeccion: float | None = None  # #60: None = siempre inspecciona (como antes)
    calibracion: tuple[float, float] | None = None  # (a, b) de Platt (prob) o lineal (valor); None = puntaje crudo
    indices_ocultos: tuple[int, ...] = ()  # máscara de las features crudas

    def __post_init__(self) -> None:
        if self.normalizador is not None and not self.indices_ocultos:
            object.__setattr__(self, "indices_ocultos", self.normalizador.indices_ocultos)
        if self.variante not in VARIANTES:
            raise ValueError(f"Variante desconocida: {self.variante}; opciones: {VARIANTES}.")
        if self.variante == "valor" and self.regresor is None:
            raise ValueError("La variante valor necesita un regresor de energía.")
        if self.soporte is not None:
            self._validar_soporte()
        umbral = self.umbral_inspeccion
        if umbral is not None and (isinstance(umbral, bool) or not np.isfinite(umbral) or umbral < 0):
            raise ValueError(f"umbral_inspeccion debe ser un número finito mayor o igual que 0, no {umbral!r}.")

    def _validar_soporte(self) -> None:
        """Falla con un mensaje claro si el soporte o su parámetro no sirven."""
        if self.soporte not in SOPORTES:
            raise ValueError(f"Soporte desconocido: {self.soporte}; opciones: {tuple(SOPORTES)}.")
        if self.criterio is None:
            raise ValueError("El soporte necesita el criterio del historial.")
        if self.criterio.config.epsilon != 0:
            raise ValueError("El soporte usa el criterio sin azar (epsilon = 0).")
        _validar_parametro(self.soporte, self.parametro_soporte)

    def __getstate__(self) -> dict:
        """Conserva los mismos bytes en joblib para políticas sin máscara."""
        estado = vars(self).copy()
        if not self.indices_ocultos:
            estado.pop("indices_ocultos", None)
        return estado

    def probabilidades(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        """Probabilidad de hallazgo por casa, a partir de features crudas."""
        if self.normalizador is not None:
            features = self.normalizador.aplicar(features)
        else:
            features = _ocultar_columnas(features, self.indices_ocultos)
        return self.clasificador.predict_proba(features)[:, 1]

    def puntajes(self, features: NDArray[np.float32]) -> NDArray[np.float64]:
        """Puntaje por casa: la probabilidad, o la probabilidad por los kWh esperados (variante valor)."""
        puntajes = self.probabilidades(features)
        if self.variante == "valor":
            crudas = _ocultar_columnas(features, self.indices_ocultos)
            energia = np.maximum(self.regresor.predict(crudas), 0.0)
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
        """Elige la casa disponible de mayor puntaje; los empates se sortean con `rng`.

        Con `umbral_inspeccion`, si el puntaje calibrado de esa casa no llega al umbral devuelve `no_inspeccionar`.
        """
        if self.indice_memoria is not None and self.indice_memoria not in self.indices_ocultos:
            return PoliticaSinRevisita(replace(self, indice_memoria=None), self.indice_memoria).elegir(obs)
        disponibles = np.flatnonzero(obs.disponibles)
        if not disponibles.size:
            raise ValueError("No hay casas disponibles.")
        puntajes = self.puntajes(obs.features[disponibles])
        elegibles = puntajes
        if self.soporte is not None:
            elegibles = self.restringir(puntajes, obs, disponibles)
        indice = elegir_maximo(elegibles, self.rng)
        if self.umbral_inspeccion is not None and aplicar_calibracion(float(puntajes[indice]), self.calibracion, self.variante) < self.umbral_inspeccion:
            return no_inspeccionar(obs)
        return int(disponibles[indice])


def aplicar_calibracion(puntaje: float, calibracion: tuple[float, float] | None, variante: str) -> float:
    """Platt (`prob`: σ(a + b·logit p̂)) o recta recortada en 0 (`valor`: a + b·p̂·k̂) de un puntaje crudo."""
    if calibracion is None:
        return puntaje
    a, b = calibracion
    if variante == "valor":
        return max(0.0, a + b * puntaje)
    p = min(max(puntaje, 1e-6), 1 - 1e-6)
    return float(1 / (1 + np.exp(-(a + b * np.log(p / (1 - p))))))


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


# --- No inspeccionar (#60): calibración, grilla de umbrales y elección en validación ----------------------------


def puntajes_en_vivo(
    politica: PoliticaTopK, crear_pueblo, semillas: Sequence[int], semilla_modelo: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Corre un episodio por semilla y devuelve, por paso, el puntaje crudo de la casa elegida y lo que rindió.

    Rinde 1 o 0 (hallazgo) con `prob` y los kWh cobrados con `valor`. La política no puede llevar umbral.
    """
    puntajes = []
    rindes = []
    for semilla in semillas:
        pueblo = crear_pueblo()
        obs = pueblo.reset(semilla)
        propia = replace(politica, rng=rng_desempate(semilla_modelo, semilla))
        done = False
        while not done:
            casa = propia.elegir(obs)
            if casa == obs.disponibles.size:
                raise ValueError("La política base no puede llevar umbral: la calibración es de las que inspeccionan.")
            puntajes.append(float(propia.puntajes(obs.features[[casa]])[0]))
            obs, _, _, done, info = pueblo.step(casa)
            if politica.variante == "valor":
                rindes.append(float(info["cobro_kwh"]))
            else:
                rindes.append(float(info["hallazgo"]))
    return np.array(puntajes), np.array(rindes)


def ajustar_calibracion(puntajes, rinde, variante: str) -> tuple[float, float]:
    """(a, b) de Platt (`prob`, rinde 0/1) o de la recta de mínimos cuadrados (`valor`, rinde en kWh)."""
    puntajes = np.asarray(puntajes, dtype=float)
    rinde = np.asarray(rinde, dtype=float)
    if variante == "valor":
        b, a = np.polyfit(puntajes, rinde, 1)
    else:
        p = np.clip(puntajes, 1e-6, 1 - 1e-6)
        logit = np.log(p / (1 - p))
        modelo = LogisticRegression(C=1e6, max_iter=1000).fit(logit[:, None], rinde > 0.5)
        a, b = modelo.intercept_[0], modelo.coef_[0, 0]
    if b <= 0:
        raise ValueError(f"El puntaje no ordena: la pendiente de la calibración es {b:.4g}, no positiva.")
    return float(a), float(b)


def tabla_de_calibracion(puntajes, rinde, calibracion: tuple[float, float], variante: str) -> list[dict[str, Any]]:
    """Por decil del puntaje crudo: casos, puntaje crudo medio, calibrado medio y real medio."""
    puntajes = np.asarray(puntajes, dtype=float)
    rinde = np.asarray(rinde, dtype=float)
    filas = []
    for decil, indices in enumerate(np.array_split(np.argsort(puntajes), 10), start=1):
        if not indices.size:
            continue
        calibrados = []
        for puntaje in puntajes[indices]:
            calibrados.append(aplicar_calibracion(float(puntaje), calibracion, variante))
        filas.append({
            "decil": decil, "n": int(indices.size), "crudo_medio": float(puntajes[indices].mean()),
            "calibrado_medio": float(np.mean(calibrados)), "real_medio": float(rinde[indices].mean()),
        })
    return filas


def _numeros_positivos(nombre: str, valores) -> None:
    """Falla si `valores` no es una lista de números mayores que 0 (en YAML con punto: 1.0e-8)."""
    if not isinstance(valores, (list, tuple)):
        raise ValueError(f"{nombre} debe ser una lista de números.")
    for valor in valores:
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not valor > 0:
            raise ValueError(f"{nombre} necesita números mayores que 0 (en YAML con punto), no {valor!r}.")


def variantes_de_umbral(bloque: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Las variantes de no inspeccionar (#60) de la config: una por base y umbral, en el orden de la config.

    Lee `bases` (`prob`, `valor` o un nombre de soporte con esas raíces, como `prob_top10`), `umbrales` por raíz,
    `objetivos` por raíz y `costos_sensibilidad`. Sin bloque devuelve [].
    """
    if not bloque:
        return []
    desconocidas = set(bloque) - {"bases", "umbrales", "objetivos", "costos_sensibilidad"}
    if desconocidas:
        raise ValueError(f"Claves desconocidas en no_inspeccionar: {sorted(desconocidas)}.")
    for raiz, objetivo in (bloque.get("objetivos") or {}).items():
        if raiz not in VARIANTES or objetivo not in METRICAS_RESUMEN:
            raise ValueError(f"Objetivo inválido en no_inspeccionar: {raiz}: {objetivo!r}.")
        if objetivo == "aciertos_pct":
            raise ValueError("aciertos_pct no sirve de objetivo: se infla inspeccionando poco.")
    for costo in bloque.get("costos_sensibilidad", []):
        if isinstance(costo, bool) or not isinstance(costo, (int, float)) or not costo >= 0:
            raise ValueError(f"costos_sensibilidad necesita números mayores o iguales que 0, no {costo!r}.")
    variantes = []
    for base in bloque.get("bases", list(VARIANTES)):
        raiz = base.split("_")[0]
        if raiz not in VARIANTES:
            raise ValueError(f"Base desconocida en no_inspeccionar: {base}; debe empezar con {VARIANTES}.")
        umbrales = bloque.get("umbrales", {}).get(raiz, [])
        _numeros_positivos(f"umbrales de {raiz}", umbrales)
        for umbral in umbrales:
            variantes.append({"nombre": f"{base}_u{umbral:g}", "base": base, "umbral": umbral})
    if not variantes:
        raise ValueError("no_inspeccionar no tiene umbrales para ninguna base.")
    return variantes


def _objetivo_con_costo(fila: Mapping[str, Any], objetivo: str, costo: float | None, costo_actual: float | None) -> float:
    """`<objetivo>_media`, o el neto al costo `costo` por visita (lineal en el costo; no vuelve a simular)."""
    if costo is None:
        return fila[f"{objetivo}_media"]
    return fila["recompensa_economica_total_media"] + (costo_actual - costo) * fila["inspecciones_media"]


def elegir_umbral(
    resumen: Sequence[Mapping[str, Any]], familias: Mapping[str, Mapping[str, Any]], objetivo: str,
    costo: float | None = None, costo_actual: float | None = None,
) -> list[dict[str, Any]]:
    """Por familia, el umbral con mayor `<objetivo>_media` en validación (empate: el menor).

    `familias` da, para cada política, su `familia` y su `umbral` (0 = la base sin umbral). Con `costo`, el
    objetivo es el neto si la visita costara `costo` en vez de `costo_actual`:
    `recompensa_economica_total_media + (costo_actual − costo)·inspecciones_media`.
    """
    elegidas = {}
    cuantas = {}
    for fila in resumen:
        familia = familias.get(fila["politica"])
        if familia is None:
            continue
        nombre = familia["familia"]
        cuantas[nombre] = cuantas.get(nombre, 0) + 1
        valor = _objetivo_con_costo(fila, objetivo, costo, costo_actual)
        if np.isnan(valor):
            continue
        if nombre in elegidas:
            mejor = elegidas[nombre]
            if valor < mejor["valor"] or (valor == mejor["valor"] and familia["umbral"] >= mejor["umbral_elegido"]):
                continue
        elegidas[nombre] = {
            "familia": nombre, "politica": fila["politica"], "umbral_elegido": familia["umbral"],
            "objetivo": objetivo, "costo_visita": costo, "valor": valor,
        }
    filas = []
    for nombre, fila in elegidas.items():
        filas.append({**fila, "n_umbrales": cuantas[nombre]})
    return filas


def curva_de_umbral(resumen: Sequence[Mapping[str, Any]], familias: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Una fila por política de cada familia, por umbral creciente: lo que se ahorra y lo que cuesta.

    `hallazgos_por_inspeccion` es el cociente de las medias (la media de `aciertos_pct` puede ser NaN).
    """
    filas = []
    for fila in resumen:
        familia = familias.get(fila["politica"])
        if familia is None:
            continue
        inspecciones = fila["inspecciones_media"]
        filas.append({
            "familia": familia["familia"], "politica": fila["politica"], "umbral": familia["umbral"],
            "inspecciones_media": inspecciones, "hallazgos_media": fila["hallazgos_media"],
            "hallazgos_por_inspeccion": fila["hallazgos_media"] / inspecciones if inspecciones else float("nan"),
            "recompensa_total_media": fila["recompensa_total_media"],
            "resultado_inspecciones_ars_media": fila["resultado_inspecciones_ars_media"],
            "recompensa_economica_total_media": fila["recompensa_economica_total_media"],
            "cobro_kwh_total_media": fila["cobro_kwh_total_media"],
        })
    return sorted(filas, key=lambda f: (f["familia"], f["umbral"]))
