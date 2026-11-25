"""Historial offline de inspecciones generado con el criterio actual de la empresa (#7).

El criterio actual puntúa cada casa disponible con las señales que ve hoy un
inspector (denuncia, antecedente positivo, tasa de hallazgos de la zona y, si
existe, la memoria de inspecciones negativas) y elige con una softmax de
temperatura chica, más una fracción `epsilon` de visitas uniformes. Como la
elección es estocástica, la propensión exacta de cada visita queda registrada.

El historial se guarda por pueblo en un `.npz` comprimido con el estado
observable compacto (una foto de las features por semana) y las visitas
elegidas. La verdad del pueblo (quién roba) no se guarda.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .interfaces import Observacion
from .pueblo import NOMBRES_FEATURES, Pueblo

_NOMBRE_MEMORIA = "inspeccion_sin_hallazgo_reciente"
_ESCALA_TASA_ZONA = 0.05  # tasa de hallazgos de la zona que equivale a un punto de puntaje
_VISITADA = NOMBRES_FEATURES.index("visitada_esta_semana")
# Claves del .npz: nada de la verdad del pueblo (quién roba) se guarda.
CLAVES_PUEBLO = (
    "fotos", "paso", "accion", "r_simple", "r_economica", "gamma", "done", "prob_accion",
    "hallazgo", "semilla_pueblo",
)


@dataclass(frozen=True, kw_only=True)
class ConfigCriterio:
    """Pesos y ruido del criterio actual.

    El puntaje de una casa es `peso_denuncia·denuncia + peso_antecedente·antecedente
    + peso_zona·tasa_zona/0,05 − peso_memoria·memoria`. `temperatura` controla
    cuánto reparte entre casas de puntaje parecido; `epsilon` es la fracción de
    visitas elegidas uniformemente entre las disponibles.
    """

    peso_denuncia: float = 2.0
    peso_antecedente: float = 1.0
    peso_zona: float = 0.0
    peso_memoria: float = 2.0
    temperatura: float = 0.05
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        for nombre in ("peso_denuncia", "peso_antecedente", "peso_zona", "peso_memoria"):
            if not np.isfinite(getattr(self, nombre)):
                raise ValueError(f"{nombre} debe ser finito.")
        if not np.isfinite(self.temperatura) or self.temperatura <= 0:
            raise ValueError("temperatura debe ser finita y mayor que 0.")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon debe estar entre 0 y 1.")


class CriterioActual:
    """Criterio de comportamiento: softmax de puntajes mezclada con elección uniforme.

    `probabilidades` devuelve la propensión exacta de cada casa (suma 1, vale 0
    en las no disponibles). `elegir` sortea con ella y deja la propensión de la
    casa elegida en `ultima_prob`. Si falta la feature de memoria, su término
    es 0.
    """

    def __init__(
        self, nombres: tuple[str, ...], config: ConfigCriterio, rng: np.random.Generator
    ) -> None:
        self.config = config
        self._rng = rng
        self._denuncia = NOMBRES_FEATURES.index("denuncia_semana")
        self._antecedente = NOMBRES_FEATURES.index("antecedente_positivo")
        self._zona = NOMBRES_FEATURES.index("tasa_hallazgos_zona")
        self._memoria = nombres.index(_NOMBRE_MEMORIA) if _NOMBRE_MEMORIA in nombres else None
        self.ultima_prob = float("nan")

    def _softmax(self, obs: Observacion) -> NDArray[np.float64]:
        """Distribución de la parte softmax, con 0 en las casas no disponibles."""
        config = self.config
        disponibles = obs.disponibles
        if not disponibles.any():
            raise ValueError("No hay casas disponibles.")
        features = obs.features[disponibles].astype(np.float64)
        puntaje = (
            config.peso_denuncia * features[:, self._denuncia]
            + config.peso_antecedente * features[:, self._antecedente]
            + config.peso_zona * features[:, self._zona] / _ESCALA_TASA_ZONA
        )
        if self._memoria is not None:
            puntaje -= config.peso_memoria * features[:, self._memoria]
        pesos = np.exp((puntaje - puntaje.max()) / config.temperatura)
        distribucion = np.zeros(disponibles.size)
        distribucion[disponibles] = pesos / pesos.sum()
        return distribucion

    def probabilidades(self, obs: Observacion) -> NDArray[np.float64]:
        """Propensión de cada casa: `(1 − ε)·softmax + ε/n_disponibles`."""
        epsilon = self.config.epsilon
        uniforme = obs.disponibles / obs.disponibles.sum()
        probabilidades = (1 - epsilon) * self._softmax(obs) + epsilon * uniforme
        return probabilidades / probabilidades.sum()

    def elegir(self, obs: Observacion) -> int:
        probabilidades = self.probabilidades(obs)
        if self._rng.random() < self.config.epsilon:
            casa = int(self._rng.choice(np.flatnonzero(obs.disponibles)))
        else:
            softmax = self._softmax(obs)
            casa = int(self._rng.choice(softmax.size, p=softmax))
        self.ultima_prob = float(probabilidades[casa])
        return casa


def semillas_split(config: Mapping[str, Any]) -> dict[str, list[int]]:
    """Semillas de los pueblos de entrenamiento y de test según `config["semillas"]`.

    Cada grupo es un rango `inicio, inicio + 1, ..., inicio + n − 1`. Lanza
    `ValueError` si los dos grupos comparten alguna semilla.
    """
    semillas = config["semillas"]
    split = {
        nombre: list(range(int(semillas[nombre]["inicio"]), int(semillas[nombre]["inicio"]) + int(semillas[nombre]["n"])))
        for nombre in ("entrenamiento", "test")
    }
    if set(split["entrenamiento"]) & set(split["test"]):
        raise ValueError("Los pueblos de entrenamiento y de test comparten semillas.")
    return split


def crear_pueblo(
    parametros: Mapping[str, Any],
    grupo_hogares: str | None = None,
    fuente_consumos: str = "sintetica",
) -> Pueblo:
    """Crea el pueblo del historial.

    Es el punto de enganche para los consumos reales de ECD-UY (#2). Hoy solo
    existe la fuente sintética y `grupo_hogares` se ignora: queda en el
    manifiesto para cuando haya grupos de hogares.
    """
    if fuente_consumos != "sintetica":
        raise ValueError(f"fuente_consumos desconocida: {fuente_consumos}")
    return Pueblo(**parametros)


def _reconstruir(
    foto: NDArray[np.float32], marcadas: NDArray[np.intp], visitas: int, todo_ocupado: bool
) -> Observacion:
    """Observación a partir de la foto semanal (`[N, F]`) y las casas ya visitadas de la semana."""
    features = foto.copy()
    visitadas = np.zeros(foto.shape[0], dtype=bool)
    visitadas[marcadas] = True
    features[:, _VISITADA] = visitadas
    disponibles = np.zeros_like(visitadas) if todo_ocupado else ~visitadas
    return Observacion(features, disponibles, visitas)


def _afirmar_igual(vivo: Observacion, reconstruido: Observacion, donde: str) -> None:
    if not (
        np.array_equal(vivo.features, reconstruido.features)
        and np.array_equal(vivo.disponibles, reconstruido.disponibles)
        and vivo.visitas_restantes == reconstruido.visitas_restantes
    ):
        raise RuntimeError(f"La foto semanal no reconstruye la observación viva ({donde}).")


def generar_pueblo(
    parametros: Mapping[str, Any],
    config_criterio: ConfigCriterio,
    semilla_pueblo: int,
    semilla_criterio: int,
    grupo_hogares: str | None = None,
    verificar: bool = True,
    fuente_consumos: str = "sintetica",
) -> dict[str, NDArray]:
    """Corre un episodio del criterio actual y devuelve los arrays del historial.

    El criterio sortea con `default_rng([semilla_criterio, semilla_pueblo])`.
    `fotos` tiene forma `[F, S + 1, N]`: `fotos[:, w]` son las features al
    empezar la semana `w` con `visitada = 0` y `fotos[:, S]`, las de la
    observación final. Con `verificar`, cada paso comprueba que la foto y las
    visitas previas de la semana reconstruyen exactamente la observación viva
    antes y después de la visita; así se detecta cualquier feature que cambie
    dentro de la semana.
    """
    pueblo = crear_pueblo(parametros, grupo_hogares, fuente_consumos)
    config = pueblo.configuracion
    semanas, visitas_semana, n_casas = (
        config.semanas_por_episodio, config.visitas_por_semana, config.n_casas
    )
    pasos = config.visitas_por_episodio
    if pasos > np.iinfo(np.int16).max:
        raise ValueError("El episodio es demasiado largo para guardar el paso como int16.")
    nombres = pueblo.nombres_features
    criterio = CriterioActual(nombres, config_criterio, np.random.default_rng([semilla_criterio, semilla_pueblo]))

    fotos = np.zeros((semanas + 1, n_casas, len(nombres)), dtype=np.float32)
    dtype_accion = np.int16 if n_casas < np.iinfo(np.int16).max + 1 else np.int32
    accion = np.zeros(pasos, dtype=dtype_accion)
    r_simple = np.zeros(pasos, dtype=np.float32)
    r_economica = np.full(pasos, np.nan)
    gamma = np.zeros(pasos, dtype=np.float32)
    done = np.zeros(pasos, dtype=bool)
    prob_accion = np.zeros(pasos)
    hallazgo = np.zeros(pasos, dtype=bool)

    obs = pueblo.reset(semilla_pueblo)
    for t in range(pasos):
        semana, pos = divmod(t, visitas_semana)
        if pos == 0:
            fotos[semana] = obs.features
            fotos[semana, :, _VISITADA] = 0
        marcadas = accion[t - pos:t].astype(np.intp)
        if verificar:
            _afirmar_igual(
                obs, _reconstruir(fotos[semana], marcadas, visitas_semana - pos, False),
                f"paso {t}, antes",
            )
        casa = criterio.elegir(obs)
        obs, recompensa, descuento, fin, info = pueblo.step(casa)
        accion[t] = casa
        r_simple[t] = info["r_simple"]
        r_economica[t] = info.get("r_economica", np.nan)
        gamma[t] = descuento
        done[t] = fin
        prob_accion[t] = criterio.ultima_prob
        hallazgo[t] = info["hallazgo"]
        if verificar and pos < visitas_semana - 1:
            _afirmar_igual(
                obs, _reconstruir(fotos[semana], accion[t - pos:t + 1].astype(np.intp), visitas_semana - pos - 1, False),
                f"paso {t}, después",
            )
        elif verificar and not fin:
            _afirmar_igual(
                obs, _reconstruir(obs.features, np.empty(0, dtype=np.intp), visitas_semana, False),
                f"paso {t}, cambio de semana",
            )
    fotos[semanas] = obs.features
    fotos[semanas, :, _VISITADA] = 0
    if verificar:
        _afirmar_igual(
            obs, _reconstruir(fotos[semanas], accion[-visitas_semana:].astype(np.intp), 0, True),
            "fin del episodio",
        )
    return {
        "fotos": np.ascontiguousarray(fotos.transpose(2, 0, 1)),
        "paso": np.arange(pasos, dtype=np.int16),
        "accion": accion,
        "r_simple": r_simple,
        "r_economica": r_economica,
        "gamma": gamma,
        "done": done,
        "prob_accion": prob_accion,
        "hallazgo": hallazgo,
        "semilla_pueblo": np.array(semilla_pueblo, dtype=np.int64),
    }


def guardar_pueblo(ruta: str | Path, arrays: Mapping[str, NDArray]) -> None:
    """Guarda un pueblo en un `.npz` comprimido; las claves deben ser exactamente `CLAVES_PUEBLO`."""
    if set(arrays) != set(CLAVES_PUEBLO):
        raise ValueError(f"El pueblo debe tener exactamente las claves {CLAVES_PUEBLO}.")
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("wb") as archivo:
        np.savez_compressed(archivo, **{clave: arrays[clave] for clave in CLAVES_PUEBLO})


def cargar_pueblo(ruta: str | Path) -> dict[str, NDArray]:
    """Carga un `.npz` de `guardar_pueblo`; falla si las claves no son exactamente la lista blanca."""
    with np.load(ruta, allow_pickle=False) as archivo:
        if set(archivo.files) != set(CLAVES_PUEBLO):
            raise ValueError(f"{ruta} no tiene exactamente las claves {CLAVES_PUEBLO}.")
        return {clave: archivo[clave] for clave in CLAVES_PUEBLO}
