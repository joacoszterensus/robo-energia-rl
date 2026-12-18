"""Historial offline de inspecciones generado con el criterio actual de la empresa.

El criterio actual puntúa cada casa disponible con las señales que ve hoy un
inspector (denuncia, antecedente positivo, tasa de hallazgos de la zona y, si
existe, la memoria de inspecciones negativas) y elige con una softmax de
temperatura chica, más una fracción `epsilon` de visitas uniformes. Como la
elección es estocástica, la propensión exacta de cada visita queda registrada.

El historial se guarda por pueblo en un `.npz` comprimido con el estado
observable compacto (una foto de las features por semana) y las visitas
elegidas. La verdad del pueblo (quién roba) no se guarda.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray

from .datos import Lote
from .ecd_uy import cargar_consumos
from .pueblo import (
    HALLAZGOS_PREVIOS_PRIOR, NOMBRE_FEATURE_MEMORIA, NOMBRES_FEATURES, VISITAS_PREVIAS_PRIOR, ConfiguracionPueblo,
    Observacion, Politica, Pueblo, Transicion,
)
from .registro import cargar_config

RUTA_ECD_UY = Path(__file__).resolve().parents[2] / "data" / "processed" / "ecd_uy"
_ESCALA_TASA_ZONA = 0.05  # tasa de hallazgos de la zona que equivale a un punto de puntaje
_VISITADA = NOMBRES_FEATURES.index("visitada_esta_semana")
# Claves del .npz: nada de la verdad del pueblo (quién roba) se guarda.
_COLUMNAS_RESUMEN = ("n_pueblos", "media_aciertos", "desvio", "minimo", "maximo", "pct_en_rango")
_CLAVES_PUEBLO_ORIGINALES = (
    "fotos", "paso", "accion", "r_simple", "r_economica", "gamma", "done", "prob_accion",
    "hallazgo", "semilla_pueblo",
)
CLAVES_PUEBLO = (*_CLAVES_PUEBLO_ORIGINALES, "cobro_kwh")


_FACTURA = "consumo_facturado_kwh"
_PROMEDIO_FACTURA = "consumo_facturado_promedio_transformador_kwh"
_BALANCE = "balance_transformador_kwh"
_BALANCE_DISPONIBLE = "balance_disponible"
_CAMBIO = "cambio_consumo_propio"


@dataclass(frozen=True, kw_only=True)
class ConfigCriterio:
    """Pesos y ruido del criterio actual.

    El puntaje de una casa es `peso_denuncia·denuncia + peso_antecedente·antecedente
    + peso_zona·tasa_zona/0,05 − peso_memoria·memoria
    + peso_caida·clip(1 − cambio, 0, 1) + peso_balance·disponible·clip(balance/escala, 0, 1)`
    (#58: los dos últimos términos valen 0 con los pesos en 0). `temperatura` controla
    cuánto reparte entre casas de puntaje parecido; `epsilon` es la fracción de
    visitas elegidas uniformemente entre las disponibles.
    """

    peso_denuncia: float = 2.0
    peso_antecedente: float = 1.0
    peso_zona: float = 0.0
    peso_memoria: float = 2.0
    temperatura: float = 0.05
    epsilon: float = 0.0
    peso_caida: float = 0.0
    peso_balance: float = 0.0
    escala_balance_kwh: float = 0.0

    def __post_init__(self) -> None:
        for nombre in ("peso_denuncia", "peso_antecedente", "peso_zona", "peso_memoria", "peso_caida", "peso_balance"):
            if not np.isfinite(getattr(self, nombre)):
                raise ValueError(f"{nombre} debe ser finito.")
        escala = self.escala_balance_kwh
        if not np.isfinite(escala) or escala < 0 or (self.peso_balance != 0 and escala == 0):
            raise ValueError("escala_balance_kwh debe ser finita y positiva si se usa el balance.")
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
        self._memoria = nombres.index(NOMBRE_FEATURE_MEMORIA) if NOMBRE_FEATURE_MEMORIA in nombres else None
        if config.peso_caida:
            if _CAMBIO not in nombres:
                raise ValueError("peso_caida necesita la feature cambio_consumo_propio (usar_cambio_consumo).")
            self._cambio = nombres.index(_CAMBIO)
        if config.peso_balance:
            if _BALANCE not in nombres:
                raise ValueError("peso_balance necesita las features del balance (usar_balance).")
            self._balance = nombres.index(_BALANCE)
            self._balance_disponible = nombres.index(_BALANCE_DISPONIBLE)
        self.ultima_prob = float("nan")

    def _puntaje(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Puntaje de cada casa disponible."""
        config = self.config
        puntaje = (
            config.peso_denuncia * features[:, self._denuncia]
            + config.peso_antecedente * features[:, self._antecedente]
            + config.peso_zona * features[:, self._zona] / _ESCALA_TASA_ZONA
        )
        if self._memoria is not None:
            puntaje -= config.peso_memoria * features[:, self._memoria]
        if config.peso_caida:
            puntaje += config.peso_caida * np.clip(1 - features[:, self._cambio], 0, 1)
        if config.peso_balance:
            balance = np.clip(features[:, self._balance] / config.escala_balance_kwh, 0, 1)
            puntaje += config.peso_balance * features[:, self._balance_disponible] * balance
        return puntaje

    def puntajes(self, features: NDArray) -> NDArray[np.float64]:
        """Puntaje crudo por casa, antes del softmax y del azar del criterio."""
        return self._puntaje(features.astype(np.float64))

    def _softmax(self, obs: Observacion) -> NDArray[np.float64]:
        """Distribución de la parte softmax, con 0 en las casas no disponibles."""
        disponibles = obs.disponibles
        if not disponibles.any():
            raise ValueError("No hay casas disponibles.")
        features = obs.features[disponibles].astype(np.float64)
        puntaje = self._puntaje(features)
        pesos = np.exp((puntaje - puntaje.max()) / self.config.temperatura)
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
        """Sortea una casa disponible y guarda su propensión en `ultima_prob`."""
        probabilidades = self.probabilidades(obs)
        if self._rng.random() < self.config.epsilon:
            casa = int(self._rng.choice(np.flatnonzero(obs.disponibles)))
        else:
            softmax = self._softmax(obs)
            casa = int(self._rng.choice(softmax.size, p=softmax))
        self.ultima_prob = float(probabilidades[casa])
        return casa


def criterio_sin_azar(manifiesto: Mapping[str, Any]) -> CriterioActual:
    """El criterio del historial con ε = 0, para recalcular la propensión en vivo (#63)."""
    config = replace(ConfigCriterio(**manifiesto["criterio"]), epsilon=0.0)
    return CriterioActual(tuple(manifiesto["features"]), config, None)  # solo se usan las probabilidades


PERCENTIL_BALANCE = 90


@dataclass(frozen=True, kw_only=True)
class ConfigRegla(ConfigCriterio):
    """Pesos del criterio más el de factura baja (el balance es del criterio desde #58)."""

    peso_factura: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite(self.peso_factura):
            raise ValueError("peso_factura debe ser finito.")


class ReglaPuntaje(CriterioActual):
    """Suma al criterio el término de factura baja; sortea igual que él."""

    config: ConfigRegla

    def __init__(
        self, nombres: tuple[str, ...], config: ConfigRegla, rng: np.random.Generator
    ) -> None:
        super().__init__(nombres, config, rng)
        if config.peso_factura:
            self._factura = nombres.index(_FACTURA)
            self._promedio_factura = nombres.index(_PROMEDIO_FACTURA)

    def _puntaje(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Puntaje del criterio más el término de factura."""
        puntaje = super()._puntaje(features)
        config = self.config
        if config.peso_factura:
            promedio = features[:, self._promedio_factura]
            proporcion = np.divide(
                features[:, self._factura], promedio, out=np.ones_like(promedio), where=promedio != 0,
            )
            puntaje += config.peso_factura * np.clip(1 - proporcion, 0, 1)
        return puntaje


def calcular_escala_balance(historial: Path, manifiesto: Mapping[str, Any]) -> float:
    """Percentil 90 de los balances disponibles en las fotos de entrenamiento."""
    nombres = manifiesto["features"]
    balance = nombres.index(_BALANCE)
    disponible = nombres.index(_BALANCE_DISPONIBLE)
    muestras = []
    for semilla in manifiesto["splits"]["entrenamiento"]:
        fotos = cargar_pueblo(historial / "entrenamiento" / f"pueblo_{semilla}.npz")["fotos"]
        muestras.append(fotos[balance][fotos[disponible] == 1])
    todas = np.concatenate(muestras)
    if not todas.size:
        raise ValueError("No hay balances disponibles en las fotos de entrenamiento.")
    return float(np.percentile(todas, PERCENTIL_BALANCE))


def semillas_split(config: Mapping[str, Any]) -> dict[str, list[int]]:
    """Semillas de los pueblos de entrenamiento y de test según `config["semillas"]`.

    Cada grupo es un rango `inicio, inicio + 1, ..., inicio + n − 1`. Lanza
    `ValueError` si los dos grupos comparten alguna semilla.
    """
    split = {}
    for nombre in ("entrenamiento", "test"):
        inicio = int(config["semillas"][nombre]["inicio"])
        split[nombre] = list(range(inicio, inicio + int(config["semillas"][nombre]["n"])))
    if set(split["entrenamiento"]) & set(split["test"]):
        raise ValueError("Los pueblos de entrenamiento y de test comparten semillas.")
    return split


PUEBLOS_VALIDACION = 10


def splits_efectivos(
    manifiesto: Mapping[str, Any], pueblos_validacion: int = PUEBLOS_VALIDACION,
    *, pueblos_ajuste: int | None = None,
) -> dict[str, list[int]]:
    """Semillas de ajuste, validación y test que usan las corridas.

    La validación son los últimos `pueblos_validacion` del split `entrenamiento` del
    manifiesto; el ajuste son los demás, en el orden del manifiesto. Si se pide
    `pueblos_ajuste`, elige los primeros N de ese grupo.
    Lanza `ValueError` si no quedan pueblos para alguno de los tres grupos.
    """
    entrenamiento = []
    for semilla in manifiesto["splits"]["entrenamiento"]:
        entrenamiento.append(int(semilla))
    test = []
    for semilla in manifiesto["splits"]["test"]:
        test.append(int(semilla))
    n_val = min(int(pueblos_validacion), len(entrenamiento) - 1)
    if n_val < 1 or not test:
        raise ValueError("Hacen falta pueblos separados para entrenamiento, validación y test.")
    ajuste = entrenamiento[:-n_val]
    if pueblos_ajuste is not None:
        if type(pueblos_ajuste) is not int or not 1 <= pueblos_ajuste <= len(ajuste):
            raise ValueError(f"pueblos_ajuste debe ser un entero entre 1 y {len(ajuste)}.")
        ajuste = ajuste[:pueblos_ajuste]
    return {
        "entrenamiento": ajuste,
        "validacion": entrenamiento[-n_val:],
        "test": test,
    }


def carpeta_de_split(split: str) -> str:
    """Carpeta del historial donde están los pueblos de `split` (validación está en entrenamiento)."""
    if split in ("validacion", "entrenamiento"):
        return "entrenamiento"
    if split == "test":
        return "test"
    raise ValueError(f"split desconocido: {split}")


def crear_pueblo(
    parametros: Mapping[str, Any],
    grupo_hogares: str | None = None,
    fuente_consumos: str = "sintetica",
) -> Pueblo:
    """Crea un pueblo sintético o uno que sortea hogares del grupo de ECD-UY."""
    if fuente_consumos == "sintetica":
        return Pueblo(**parametros)
    if fuente_consumos != "ecd_uy":
        raise ValueError(f"fuente_consumos desconocida: {fuente_consumos}")
    if grupo_hogares is None:
        raise ValueError("Indicá grupo_hogares para usar la fuente ecd_uy.")
    grupos = cargar_consumos(RUTA_ECD_UY)
    if grupo_hogares not in grupos:
        raise ValueError(f"No hay un grupo '{grupo_hogares}' en hogares.parquet de ECD-UY.")
    return Pueblo(consumos_hogares=grupos[grupo_hogares], **parametros)


def grupo_hogares_de_split(grupos: Mapping[str, str] | str | None, split: str) -> str | None:
    """Lee el grupo del split o el valor común de un manifiesto anterior."""
    return grupos[split] if isinstance(grupos, Mapping) else grupos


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
    """Falla si la observación reconstruida no es idéntica a la viva."""
    if not (
        np.array_equal(vivo.features, reconstruido.features)
        and np.array_equal(vivo.disponibles, reconstruido.disponibles)
        and vivo.visitas_restantes == reconstruido.visitas_restantes
    ):
        raise RuntimeError(f"La foto semanal no reconstruye la observación viva ({donde}).")


class PoliticaConExploracion:
    """Mezcla una política con azar uniforme entre las casas disponibles.

    La política puede dar una distribución por casa con `probabilidades(obs)`
    o una acción determinista con `elegir(obs)`. El sorteo usa el rng de la mezcla.
    """

    def __init__(self, politica: Politica, epsilon: float, rng: np.random.Generator) -> None:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon debe estar entre 0 y 1.")
        self.politica = politica
        self.epsilon = epsilon
        self.rng = rng
        self.ultima_prob = float("nan")

    def elegir(self, obs: Observacion) -> int:
        disponibles = np.flatnonzero(obs.disponibles)
        if not disponibles.size:
            raise ValueError("No hay casas disponibles.")
        explorar = self.epsilon > 0 and self.rng.random() < self.epsilon
        probabilidades = getattr(self.politica, "probabilidades", None)
        if probabilidades is None:
            base = self.politica.elegir(obs)
            if not 0 <= base < obs.disponibles.size or not obs.disponibles[base]:
                raise ValueError("La política eligió una casa que no está disponible.")
            casa = int(self.rng.choice(disponibles)) if explorar else base
            prob_base = float(casa == base)
        else:
            distribucion = np.asarray(probabilidades(obs), dtype=np.float64)
            if (distribucion.shape != obs.disponibles.shape or not np.isfinite(distribucion).all()
                or np.any(distribucion < 0) or np.any(distribucion[~obs.disponibles] != 0)
                or not np.isclose(distribucion.sum(), 1.0)):
                raise ValueError("probabilidades(obs) debe dar una distribución sobre las casas disponibles.")
            distribucion = distribucion / distribucion.sum()
            casa = int(self.rng.choice(disponibles)) if explorar else int(
                self.rng.choice(distribucion.size, p=distribucion)
            )
            prob_base = distribucion[casa]
        self.ultima_prob = float((1 - self.epsilon) * prob_base + self.epsilon / disponibles.size)
        return casa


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
    criterio = CriterioActual(
        pueblo.nombres_features, config_criterio, np.random.default_rng([semilla_criterio, semilla_pueblo]),
    )
    return _generar_episodio(pueblo, semilla_pueblo, lambda pueblo, semilla: criterio, verificar)


def generar_pueblo_con_politica(
    pueblo: Pueblo,
    politica_de: Callable[[Pueblo, int], Politica],
    semilla_pueblo: int,
    *,
    epsilon: float,
    semilla_mezcla: int,
    verificar: bool = True,
) -> dict[str, NDArray]:
    """Genera el mismo historial con otra política y registra su propensión con exploración."""
    def crear(pueblo: Pueblo, semilla: int) -> PoliticaConExploracion:
        rng = np.random.default_rng([semilla_mezcla, semilla])
        return PoliticaConExploracion(politica_de(pueblo, semilla), epsilon, rng)

    return _generar_episodio(pueblo, semilla_pueblo, crear, verificar)


def _generar_episodio(pueblo: Pueblo, semilla_pueblo: int, politica_de, verificar: bool) -> dict[str, NDArray]:
    config = pueblo.configuracion
    semanas, visitas_semana, n_casas = (
        config.semanas_por_episodio, config.visitas_por_semana, config.n_casas
    )
    pasos = config.visitas_por_episodio
    if pasos > np.iinfo(np.int16).max:
        raise ValueError("El episodio es demasiado largo para guardar el paso como int16.")
    nombres = pueblo.nombres_features
    fotos = np.zeros((semanas + 1, n_casas, len(nombres)), dtype=np.float32)
    dtype_accion = np.int16 if n_casas < np.iinfo(np.int16).max + 1 else np.int32
    accion = np.zeros(pasos, dtype=dtype_accion)
    r_simple = np.zeros(pasos, dtype=np.float32)
    r_economica = np.full(pasos, np.nan)
    cobro_kwh = np.full(pasos, np.nan)
    gamma = np.zeros(pasos, dtype=np.float32)
    done = np.zeros(pasos, dtype=bool)
    prob_accion = np.zeros(pasos)
    hallazgo = np.zeros(pasos, dtype=bool)

    obs = pueblo.reset(semilla_pueblo)
    politica = politica_de(pueblo, semilla_pueblo)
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
        casa = politica.elegir(obs)
        obs, recompensa, descuento, fin, info = pueblo.step(casa)
        accion[t] = casa
        r_simple[t] = info["r_simple"]
        r_economica[t] = info.get("r_economica", np.nan)
        cobro_kwh[t] = info.get("cobro_kwh", np.nan)
        gamma[t] = descuento
        done[t] = fin
        prob_accion[t] = politica.ultima_prob
        hallazgo[t] = info["hallazgo"]
        if verificar and pos < visitas_semana - 1:
            _afirmar_igual(
                obs, _reconstruir(fotos[semana], accion[t - pos:t + 1].astype(np.intp), visitas_semana - pos - 1, False),
                f"paso {t}, después",
            )
        elif verificar and not fin:
            # Solo comprueba que la visitada vale 0 y todo está disponible: la foto se tomó de esta
            # misma obs. La verificación real es el chequeo "antes" del paso siguiente.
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
        "cobro_kwh": cobro_kwh,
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
    en_orden = {}
    for clave in CLAVES_PUEBLO:
        en_orden[clave] = arrays[clave]
    with ruta.open("wb") as archivo:
        np.savez_compressed(archivo, **en_orden)


def cargar_pueblo(ruta: str | Path) -> dict[str, NDArray]:
    """Carga un pueblo; completa con NaN el cobro ausente en historiales viejos."""
    with np.load(ruta, allow_pickle=False) as archivo:
        claves = set(archivo.files)
        if claves not in (set(CLAVES_PUEBLO), set(_CLAVES_PUEBLO_ORIGINALES)):
            raise ValueError(f"{ruta} no tiene las claves del historial (cobro_kwh es opcional).")
        pueblo = {}
        for clave in archivo.files:
            pueblo[clave] = archivo[clave]
    if "cobro_kwh" not in pueblo:
        pueblo["cobro_kwh"] = np.full(pueblo["accion"].shape, np.nan)
    return pueblo


def crear_manifiesto(
    parametros: Mapping[str, Any],
    config_criterio: ConfigCriterio,
    semilla_criterio: int,
    splits: Mapping[str, Sequence[int]],
    grupo_hogares: str | None = None,
    fuente_consumos: str = "sintetica",
) -> dict[str, Any]:
    """Describe una variante del historial: formato, features, calendario, criterio y semillas."""
    grupos = grupo_hogares
    if fuente_consumos == "ecd_uy":
        grupos = {"entrenamiento": "entrenamiento", "test": "test"}
        # Validar el tamaño de test antes de generar cualquier historial.
        crear_pueblo(parametros, grupos["test"], fuente_consumos)
    pueblo = crear_pueblo(parametros, grupo_hogares_de_split(grupos, "entrenamiento"), fuente_consumos)
    config = pueblo.configuracion
    splits_enteros = {}
    for nombre, valores in splits.items():
        splits_enteros[nombre] = []
        for semilla in valores:
            splits_enteros[nombre].append(int(semilla))
    return {
        "formato": 1,
        "features": list(pueblo.nombres_features),
        "visitas_por_semana": config.visitas_por_semana,
        "semanas": config.semanas_por_episodio,
        "n_casas": config.n_casas,
        "criterio": asdict(config_criterio),
        "parametros": dict(parametros),
        "semilla_criterio": int(semilla_criterio),
        "splits": splits_enteros,
        "grupo_hogares": grupos,
        "fuente_consumos": fuente_consumos,
    }


def guardar_manifiesto(carpeta: str | Path, manifiesto: Mapping[str, Any]) -> None:
    """Escribe `manifiesto.yaml` en la carpeta del historial."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "manifiesto.yaml").write_text(
        yaml.safe_dump(dict(manifiesto), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def pisar_gamma(gamma, visitas_semana, entre_semanas=None, dentro_semana=None):
    """γ por paso con los overrides de #43: el último paso de cada semana toma `entre_semanas` y los demás
    `dentro_semana`; None deja el del historial (devuelve el mismo array, sin copiar)."""
    if entre_semanas is None and dentro_semana is None:
        return gamma
    gamma = gamma.copy()
    fin_semana = np.arange(gamma.shape[1]) % visitas_semana == visitas_semana - 1
    if entre_semanas is not None:
        gamma[:, fin_semana] = entre_semanas
    if dentro_semana is not None:
        gamma[:, ~fin_semana] = dentro_semana
    return gamma


def _validar_gamma(valor, nombre: str) -> None:
    """γ de un override: None o un número en [0, 1] que no sea booleano."""
    if valor is None:
        return
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not 0 <= valor <= 1:
        raise ValueError(f"{nombre} debe ser null o estar en [0, 1].")


def registro_sin_inspeccion(
    accion: NDArray, hallazgo: NDArray, visitas_semana: int, config: ConfiguracionPueblo,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Memoria, años desde el hallazgo y tasa de la zona que tendría la casa del paso t en la foto de la semana
    siguiente si ese paso no hubiera inspeccionado (#60).

    Repite las cuentas de `Pueblo._cerrar_semana` con el registro de inspecciones del historial (`accion` y
    `hallazgo` de un pueblo, forma [T]), en float64 y con el mismo pasaje a float32 que el simulador, así los valores
    son idénticos. Se usan solo en el último lugar de cada semana: dentro de la semana el registro no cambia.
    """
    pasos = accion.size
    memoria = np.zeros(pasos, dtype=np.float32)
    anios = np.zeros(pasos, dtype=np.float32)
    tasa = np.zeros(pasos, dtype=np.float32)
    ultima_negativa = np.full(config.n_casas, -1, dtype=np.int64)
    ultimo_hallazgo = np.full(config.n_casas, -1, dtype=np.int64)
    visitas_zona = np.zeros(config.n_transformadores, dtype=np.int64)
    hallazgos_zona = np.zeros(config.n_transformadores, dtype=np.int64)
    for semana in range(pasos // visitas_semana):
        pasos_semana = range(semana * visitas_semana, (semana + 1) * visitas_semana)
        for t in pasos_semana:  # la tasa de la semana siguiente ya cuenta las inspecciones de esta
            zona = accion[t] // config.casas_por_transformador
            visitas_zona[zona] += 1
            hallazgos_zona[zona] += int(hallazgo[t])
        for t in pasos_semana:
            casa = accion[t]
            zona = casa // config.casas_por_transformador
            tasa[t] = (hallazgos_zona[zona] - int(hallazgo[t]) + HALLAZGOS_PREVIOS_PRIOR) / (
                visitas_zona[zona] - 1 + VISITAS_PREVIAS_PRIOR
            )
            if ultima_negativa[casa] >= 0:  # semanas desde la negativa vistas en la semana siguiente
                memoria[t] = max(0.0, 1 - (semana - ultima_negativa[casa]) / config.memoria_inspeccion_semanas)
            anios[t] = 1.0
            if ultimo_hallazgo[casa] >= 0:
                anios[t] = min((semana + 1 - ultimo_hallazgo[casa]) / config.semanas_por_anio, 1.0)
        for t in pasos_semana:  # cierre de la semana, como `_cerrar_semana`
            casa = accion[t]
            if hallazgo[t]:
                ultima_negativa[casa] = -1
                ultimo_hallazgo[casa] = semana
            else:
                ultima_negativa[casa] = semana
    return memoria, anios, tasa


class DatasetHistorial:
    """Historial en disco como dataset de entrenamiento, reconstruido paso a paso en memoria.

    Carga `carpeta/<split>/pueblo_*.npz` (o solo las `semillas` pedidas) y
    `carpeta/manifiesto.yaml`. En RAM guarda las fotos semanales
    `[P, S + 1, N, F]` y los arrays por paso `[P, T]`. El índice `i` es el paso
    `t = i % T` del pueblo `p = i // T`, en la semana `w = t // V` y la posición
    `pos = t % V` dentro de ella. La observación se arma con la foto de la semana,
    marcando como visitadas las acciones previas de la semana; la siguiente
    observación abre la foto de la semana siguiente (sin marcas) en el último
    paso de la semana, y usa la foto final con todo ocupado al terminar.
    Con `truncar_final`, el último paso no es terminal: la observación siguiente es la foto final sin
    marcas, con todas las casas disponibles y una semana entera de visitas, y `done = 0` (en producción
    la cooperativa sigue operando). La foto final no incluye lo que pasó en las visitas de la última semana.
    La escala multiplica la recompensa de los lotes. Con `escala_recompensa=None`,
    se calcula en entrenamiento para igualar el desvío de la recompensa simple.
    `gamma_entre_semanas` y `gamma_dentro_semana` (#43) pisan el γ del historial: el primero en el último
    paso de cada semana y el segundo en los demás; None deja el del historial.

    Con `contrafacticas` (#60), cada transición trae su gemela de no inspeccionar: `(s, no, r_no, s′_no)` con la
    misma `s`, `γ` y `done`. La s′ es la misma semana sin la marca del paso, o la foto de la semana siguiente con
    el registro de esa casa y de su zona sin esa inspección (`registro_sin_inspeccion`). Es exacta salvo, cuando
    el último lugar de la semana encontró un ladrón, lo latente de la semana siguiente que no depende de la
    inspección pero sí de que el ladrón siga robando: las denuncias de la semana siguiente (de esa casa y, por el
    efecto vecinos y los frenos, de alguna otra; 0,024 % de las gemelas en producción) y, sin `factura_mes_cerrado`,
    la factura del mes que abre. Sacar el hallazgo cambia el contador de la zona y el consumo de `_rng_dinamica`. La recompensa es 0 con `simple` y
    `cobro`, y `−tarifa·pérdida` con `economica`; se multiplica por la misma escala, que se calcula solo con las
    transiciones reales.
    """

    def __init__(
        self,
        carpeta: str | Path,
        split: str = "entrenamiento",
        recompensa: str = "simple",
        semillas: Sequence[int] | None = None,
        *,
        escala_recompensa: float | None = 1.0,
        truncar_final: bool = False,
        gamma_entre_semanas: float | None = None,
        gamma_dentro_semana: float | None = None,
        contrafacticas: bool = False,
    ) -> None:
        _validar_gamma(gamma_entre_semanas, "gamma_entre_semanas")
        _validar_gamma(gamma_dentro_semana, "gamma_dentro_semana")
        if not isinstance(truncar_final, bool):
            raise ValueError("truncar_final debe ser booleano.")
        if not isinstance(contrafacticas, bool):
            raise ValueError("contrafacticas debe ser booleano.")
        self.truncar_final = truncar_final
        self.contrafacticas = contrafacticas
        if recompensa not in ("simple", "cobro", "economica"):
            raise ValueError("recompensa debe ser 'simple', 'cobro' o 'economica'.")
        if escala_recompensa is None and split != "entrenamiento":
            raise ValueError("La escala de la recompensa solo se calcula con el split de entrenamiento.")
        carpeta = Path(carpeta)
        manifiesto = yaml.safe_load((carpeta / "manifiesto.yaml").read_text(encoding="utf-8"))
        rutas = sorted((carpeta / split).glob("pueblo_*.npz"))
        if semillas is not None:
            pedidas = set()
            for semilla in semillas:
                pedidas.add(f"pueblo_{int(semilla)}.npz")
            elegidas = []
            for ruta in rutas:
                if ruta.name in pedidas:
                    elegidas.append(ruta)
            rutas = elegidas
            if len(rutas) != len(pedidas):
                raise ValueError("Faltan pueblos pedidos en la carpeta del historial.")
        if not rutas:
            raise ValueError(f"No hay pueblos en {carpeta / split}.")

        fotos, accion, r_simple, r_economica = [], [], [], []
        gamma, done, prob_accion, cobros, hallazgo = [], [], [], [], []
        self.semillas = []
        for ruta in rutas:
            pueblo = cargar_pueblo(ruta)
            self.semillas.append(int(pueblo["semilla_pueblo"]))
            fotos.append(pueblo["fotos"].transpose(1, 2, 0))
            accion.append(pueblo["accion"])
            r_simple.append(pueblo["r_simple"])
            r_economica.append(pueblo["r_economica"])
            gamma.append(pueblo["gamma"])
            done.append(pueblo["done"])
            prob_accion.append(pueblo["prob_accion"])
            cobros.append(pueblo["cobro_kwh"])
            hallazgo.append(pueblo["hallazgo"])

        self.manifiesto = manifiesto
        self.nombres_features = tuple(manifiesto["features"])
        self.n_features = len(self.nombres_features)
        self._visitas_semana = int(manifiesto["visitas_por_semana"])
        self._semanas = int(manifiesto["semanas"])
        self._pasos = self._visitas_semana * self._semanas
        self._n_casas = int(manifiesto["n_casas"])
        self._fotos = np.stack(fotos)
        if self._fotos.shape[1:] != (self._semanas + 1, self._n_casas, self.n_features):
            raise ValueError("Las fotos no coinciden con el manifiesto.")
        self._accion = np.stack(accion).astype(np.int64)
        self._r_simple = np.stack(r_simple)
        self._r_economica = np.stack(r_economica)
        self._gamma = pisar_gamma(np.stack(gamma), self._visitas_semana, gamma_entre_semanas, gamma_dentro_semana)
        self._done = np.stack(done)
        self._prob_accion = np.stack(prob_accion)
        self._hallazgo = np.stack(hallazgo)
        if recompensa == "economica" and np.isnan(self._r_economica).any():
            raise ValueError("Hay transiciones sin recompensa económica.")
        if recompensa == "cobro":
            cobros = np.stack(cobros)
            if not np.isfinite(cobros).all():
                raise ValueError("La recompensa 'cobro' requiere cobro_kwh válido en todas las transiciones.")
            config = ConfiguracionPueblo(**manifiesto["parametros"])
            recompensas = config.tarifa_kwh * cobros - config.costo_visita
        else:
            recompensas = self._r_simple if recompensa == "simple" else self._r_economica

        if escala_recompensa is None:
            escala_recompensa = 1.0
            if recompensa != "simple":
                desvio_simple = self._r_simple.std(dtype=np.float64)
                desvio = recompensas.std(dtype=np.float64)
                if not np.isfinite([desvio_simple, desvio]).all() or min(desvio_simple, desvio) <= 0:
                    raise ValueError("Para calcular la escala, ambas recompensas necesitan desvío finito y positivo.")
                escala_recompensa = desvio_simple / desvio
        self.escala_recompensa = float(escala_recompensa)
        if not np.isfinite(self.escala_recompensa) or self.escala_recompensa <= 0:
            raise ValueError("La escala de la recompensa debe ser finita y positiva.")
        self._recompensa = recompensas if self.escala_recompensa == 1 else recompensas * self.escala_recompensa
        if self.contrafacticas:
            self._preparar_contrafacticas(recompensa, np.stack(cobros))

    def _preparar_contrafacticas(self, recompensa: str, cobros: NDArray) -> None:
        """Registro sin la inspección de cada paso, columnas a corregir y recompensa del salto (#60)."""
        config = ConfiguracionPueblo(**self.manifiesto["parametros"])
        self._casas_zona = config.casas_por_transformador
        self._columnas = {}
        for nombre in ("antecedente_positivo", "tasa_hallazgos_zona", NOMBRE_FEATURE_MEMORIA,
                       "anios_desde_hallazgo", "inspecciones_previas"):
            self._columnas[nombre] = None
            if nombre in self.nombres_features:
                self._columnas[nombre] = self.nombres_features.index(nombre)
        for nombre in ("antecedente_positivo", "tasa_hallazgos_zona"):
            if self._columnas[nombre] is None:
                raise ValueError(f"Las contrafácticas necesitan la feature {nombre}.")
        self._memoria_no = np.zeros(self._accion.shape, dtype=np.float32)
        self._anios_no = np.zeros(self._accion.shape, dtype=np.float32)
        self._tasa_no = np.zeros(self._accion.shape, dtype=np.float32)
        for p in range(self._accion.shape[0]):
            memoria, anios, tasa = registro_sin_inspeccion(
                self._accion[p], self._hallazgo[p], self._visitas_semana, config
            )
            self._memoria_no[p], self._anios_no[p], self._tasa_no[p] = memoria, anios, tasa
        # Sin inspección no hay cobro ni costo de visita: solo queda la pérdida imputada (NaN sin cobro_kwh válido).
        self._r_economica_no = self._r_economica + config.costo_visita - config.tarifa_kwh * cobros
        self._recompensa_no = np.zeros(self._r_simple.shape)  # simple y cobro no ven la pérdida del pueblo
        if recompensa == "economica":
            if not np.isfinite(self._r_economica_no).all():
                raise ValueError("La recompensa contrafáctica 'economica' requiere cobro_kwh válido.")
            self._recompensa_no = self._r_economica_no * self.escala_recompensa

    def __len__(self) -> int:
        """Cantidad de transiciones (pasos de todos los pueblos cargados)."""
        return self._accion.size

    def matriz_features(self) -> NDArray[np.float32]:
        """Fotos semanales de los pueblos cargados como matriz [P·(S+1)·N, F] (vista, sin copia)."""
        return self._fotos.reshape(-1, self.n_features)

    def _observaciones(
        self, p: NDArray[np.intp], semana: NDArray[np.intp], inicio: NDArray[np.intp],
        marcas: NDArray[np.intp], visitas: NDArray[np.intp], ocupado: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.float32]]:
        """Features, máscara y visitas de un lote.

        Marca como visitadas las `marcas` acciones desde el paso `inicio` del pueblo `p`.
        """
        lote = p.size
        casas = self._fotos[p, semana]
        ks = np.arange(self._visitas_semana)[None, :]
        pasos = np.minimum(inicio[:, None] + ks, self._pasos - 1)
        validas = ks < marcas[:, None]
        filas = np.broadcast_to(np.arange(lote)[:, None], validas.shape)
        visitadas = np.zeros((lote, self._n_casas), dtype=bool)
        visitadas[filas[validas], self._accion[p[:, None], pasos][validas]] = True
        casas[:, :, _VISITADA] = visitadas
        disponibles = ~visitadas & ~ocupado[:, None]
        return casas, disponibles, visitas.astype(np.float32)

    def _lote_numpy(self, indices: NDArray[np.intp]) -> dict[str, NDArray]:
        """Arrays de un lote: observaciones antes y después de cada paso, acción y recompensas."""
        visitas_semana = self._visitas_semana
        p, t = indices // self._pasos, indices % self._pasos
        semana, pos = t // visitas_semana, t % visitas_semana
        inicio = t - pos
        sin_ocupar = np.zeros(p.size, dtype=bool)
        casas, disponibles, visitas = self._observaciones(
            p, semana, inicio, pos, visitas_semana - pos, sin_ocupar
        )
        fin = self._done[p, t]
        if self.truncar_final:
            # El último paso se arma como un cambio de semana más: foto final sin marcas, todo disponible, done = 0.
            fin = np.zeros_like(fin)
        cambia_semana = pos == visitas_semana - 1
        # Al cambiar de semana la foto siguiente abre sin marcas; al terminar, todo queda ocupado.
        marcas = np.where(cambia_semana, np.where(fin, visitas_semana, 0), pos + 1)
        sig_casas, sig_disponibles, sig_visitas = self._observaciones(
            p, semana + cambia_semana, inicio, marcas,
            np.where(cambia_semana, np.where(fin, 0, visitas_semana), visitas_semana - pos - 1),
            fin,
        )
        datos = {
            "casas": casas, "disponibles": disponibles, "visitas": visitas,
            "accion": self._accion[p, t], "recompensa": self._recompensa[p, t],
            "r_simple": self._r_simple[p, t], "r_economica": self._r_economica[p, t],
            "gamma": self._gamma[p, t], "sig_casas": sig_casas,
            "sig_disponibles": sig_disponibles, "sig_visitas": sig_visitas, "done": fin,
            "prob_accion": self._prob_accion[p, t],
        }
        if self.contrafacticas:
            datos.update(self._contrafactica(p, t, semana, pos, inicio, cambia_semana, fin))
        return datos

    def _contrafactica(self, p, t, semana, pos, inicio, cambia_semana, fin) -> dict[str, NDArray]:
        """s′ y recompensa si el paso t no inspeccionaba (#60): la misma semana sin la marca de t, o la foto
        siguiente con el registro de esa casa y de su zona sin esa inspección (ver `registro_sin_inspeccion`)."""
        visitas_semana = self._visitas_semana
        marcas = np.where(cambia_semana, np.where(fin, visitas_semana, 0), pos)
        visitas = np.where(cambia_semana, np.where(fin, 0, visitas_semana), visitas_semana - pos - 1)
        casas, disponibles, sig_visitas = self._observaciones(
            p, semana + cambia_semana, inicio, marcas, visitas, fin
        )
        for fila in np.flatnonzero(cambia_semana & (semana < self._semanas - 1)):
            self._deshacer_inspeccion(casas[fila], p[fila], t[fila], semana[fila])
        return {
            "sig_casas_no": casas, "sig_disponibles_no": disponibles, "sig_visitas_no": sig_visitas,
            "recompensa_no": self._recompensa_no[p, t], "r_economica_no": self._r_economica_no[p, t],
        }

    def _deshacer_inspeccion(self, foto: NDArray, p: int, t: int, semana: int) -> None:
        """Corrige en el lugar la foto de la semana siguiente: la casa del paso t y su zona sin esa inspección."""
        casa = self._accion[p, t]
        zona = casa // self._casas_zona
        columnas = self._columnas
        # Una casa se inspecciona a lo sumo una vez por semana: antecedente e inspecciones son los de la semana t.
        foto[casa, columnas["antecedente_positivo"]] = self._fotos[p, semana, casa, columnas["antecedente_positivo"]]
        if columnas["inspecciones_previas"] is not None:
            foto[casa, columnas["inspecciones_previas"]] = self._fotos[p, semana, casa, columnas["inspecciones_previas"]]
        if columnas[NOMBRE_FEATURE_MEMORIA] is not None:
            foto[casa, columnas[NOMBRE_FEATURE_MEMORIA]] = self._memoria_no[p, t]
        if columnas["anios_desde_hallazgo"] is not None:
            foto[casa, columnas["anios_desde_hallazgo"]] = self._anios_no[p, t]
        foto[zona * self._casas_zona:(zona + 1) * self._casas_zona, columnas["tasa_hallazgos_zona"]] = self._tasa_no[p, t]

    def transicion(self, i: int) -> Transicion:
        """Transición `i` con observaciones armadas igual que las vivas del simulador."""
        if not 0 <= i < len(self):
            raise IndexError(i)
        d = self._lote_numpy(np.array([i]))
        economica = float(d["r_economica"][0])
        return Transicion(
            obs=Observacion(d["casas"][0], d["disponibles"][0], int(d["visitas"][0])),
            accion=int(d["accion"][0]),
            r_simple=float(d["r_simple"][0]),
            r_economica=None if np.isnan(economica) else economica,
            gamma=float(d["gamma"][0]),
            siguiente_obs=Observacion(d["sig_casas"][0], d["sig_disponibles"][0], int(d["sig_visitas"][0])),
            done=bool(d["done"][0]),
            prob_accion=float(d["prob_accion"][0]),
        )

    def transicion_contrafactica(self, i: int) -> Transicion:
        """Gemela de no inspeccionar de la transición `i` (#60): misma `s`, `γ` y `done`, acción `n_casas`."""
        if not self.contrafacticas:
            raise ValueError("El dataset se creó sin contrafacticas=True.")
        if not 0 <= i < len(self):
            raise IndexError(i)
        d = self._lote_numpy(np.array([i]))
        economica = float(d["r_economica_no"][0])
        return Transicion(
            obs=Observacion(d["casas"][0], d["disponibles"][0], int(d["visitas"][0])),
            accion=self._n_casas,
            r_simple=0.0,
            r_economica=None if np.isnan(economica) else economica,
            gamma=float(d["gamma"][0]),
            siguiente_obs=Observacion(d["sig_casas_no"][0], d["sig_disponibles_no"][0], int(d["sig_visitas_no"][0])),
            done=bool(d["done"][0]),
            prob_accion=None,
        )

    def lote(self, indices: NDArray[np.intp]) -> Lote:
        """Lote con las transiciones de los `indices` dados."""
        d = self._lote_numpy(np.asarray(indices, dtype=np.intp))
        lote = Lote(
            casas=torch.from_numpy(d["casas"]),
            disponibles=torch.from_numpy(d["disponibles"]),
            visitas=torch.from_numpy(d["visitas"]),
            accion=torch.from_numpy(d["accion"]),
            recompensa=torch.from_numpy(d["recompensa"].astype(np.float32)),
            gamma=torch.from_numpy(d["gamma"].astype(np.float32)),
            sig_casas=torch.from_numpy(d["sig_casas"]),
            sig_disponibles=torch.from_numpy(d["sig_disponibles"]),
            sig_visitas=torch.from_numpy(d["sig_visitas"]),
            done=torch.from_numpy(d["done"].astype(np.float32)),
        )
        if self.contrafacticas:
            lote.sig_casas_no = torch.from_numpy(d["sig_casas_no"])
            lote.sig_visitas_no = torch.from_numpy(d["sig_visitas_no"])
            lote.recompensa_no = torch.from_numpy(d["recompensa_no"].astype(np.float32))
        return lote

    def muestrear(self, n: int, generador: torch.Generator) -> Lote:
        """Lote de `n` transiciones con reposición."""
        indices = torch.randint(len(self), (n,), generator=generador).numpy()
        return self.lote(indices)


def parametros_pueblo(
    config: Mapping[str, Any], raiz: str | Path = ".", variante: str | None = None
) -> dict[str, Any]:
    """Parámetros del pueblo: `pueblo_base` (relativo a `raiz`), `pueblo_overrides` y los de la variante."""
    parametros = dict(cargar_config(Path(raiz) / config["pueblo_base"])["pueblo"])
    parametros.update(config.get("pueblo_overrides", {}))
    if variante is not None:
        parametros.update(config["variantes"][variante].get("pueblo", {}))
    return parametros


def config_criterio_de(config: Mapping[str, Any], variante: str | None = None) -> ConfigCriterio:
    """Criterio base de la config, con el `epsilon` de la variante si se pide una."""
    valores = dict(config["criterio"])
    if variante is not None:
        valores["epsilon"] = config["variantes"][variante]["epsilon"]
    return ConfigCriterio(**valores)


def _episodio_calibracion(argumentos: tuple) -> dict[str, Any]:
    """Un pueblo de la calibración: devuelve la fila con aciertos, visitas y propensión media."""
    parametros, config_criterio, semilla_criterio, semilla, etiqueta = argumentos
    arrays = generar_pueblo(parametros, config_criterio, semilla, semilla_criterio, verificar=False)
    return {
        **etiqueta,
        "semilla": semilla,
        "visitas": int(arrays["hallazgo"].size),
        "aciertos_pct": 100 * float(arrays["hallazgo"].mean()),
        "prob_media": float(arrays["prob_accion"].mean()),
    }


def calibrar(
    parametros: Mapping[str, Any],
    grilla: Mapping[str, Sequence[Any]],
    semillas: Sequence[int],
    config_criterio: ConfigCriterio = ConfigCriterio(),
    semilla_criterio: int = 7,
    procesos: int = 1,
) -> list[dict[str, Any]]:
    """Corre el criterio en cada combinación de la grilla y cada pueblo.

    Cada clave de `grilla` es un parámetro del pueblo o del criterio. Devuelve una
    fila por combinación y pueblo, con `aciertos_pct`, `visitas` y `prob_media`.
    """
    campos_criterio = set()
    for campo in fields(ConfigCriterio):
        campos_criterio.add(campo.name)
    nombres = list(grilla)
    opciones = []
    for nombre in nombres:
        opciones.append(grilla[nombre])
    tareas = []
    for valores in product(*opciones):
        etiqueta = dict(zip(nombres, valores))
        del_pueblo, del_criterio = {}, {}
        for clave, valor in etiqueta.items():
            if clave in campos_criterio:
                del_criterio[clave] = valor
            else:
                del_pueblo[clave] = valor
        for semilla in semillas:
            tareas.append((
                {**parametros, **del_pueblo}, ConfigCriterio(**{**asdict(config_criterio), **del_criterio}),
                semilla_criterio, int(semilla), etiqueta,
            ))
    if procesos > 1:
        with ProcessPoolExecutor(procesos) as pool:
            return list(pool.map(_episodio_calibracion, tareas, chunksize=4))
    filas = []
    for tarea in tareas:
        filas.append(_episodio_calibracion(tarea))
    return filas


def resumir_calibracion(
    filas: Sequence[Mapping[str, Any]], rango: tuple[float, float] = (13.0, 25.0)
) -> list[dict[str, Any]]:
    """Agrega las filas por combinación: media, desvío, extremos y % de pueblos dentro de `rango`."""
    metricas = {"visitas", "aciertos_pct", "prob_media", "semilla"}
    grupos: dict[tuple, list[float]] = defaultdict(list)
    etiquetas: dict[tuple, dict[str, Any]] = {}
    for fila in filas:
        etiqueta = {}
        for k, v in fila.items():
            if k not in metricas:
                etiqueta[k] = v
        clave = tuple(etiqueta.items())
        grupos[clave].append(fila["aciertos_pct"])
        etiquetas[clave] = etiqueta
    resumen = []
    for clave, valores in grupos.items():
        aciertos = np.array(valores)
        resumen.append({
            **etiquetas[clave],
            "n_pueblos": aciertos.size,
            "media_aciertos": float(aciertos.mean()),
            "desvio": float(aciertos.std()),
            "minimo": float(aciertos.min()),
            "maximo": float(aciertos.max()),
            "pct_en_rango": 100 * float(((aciertos >= rango[0]) & (aciertos <= rango[1])).mean()),
        })
    return resumen


def elegir_combinacion(
    resumen: Sequence[Mapping[str, Any]],
    rango: tuple[float, float] = (13.0, 25.0),
    objetivo: float = 19.0,
    minimo_pct: float = 90.0,
    variantes: str = "efecto_vecinos",
) -> tuple[dict[str, Any], bool]:
    """Aplica la regla de selección y devuelve `(combinación, cumple)`.

    Una combinación (todas las claves salvo `variantes`) cumple si en todas sus
    variantes la media está dentro de `rango` y al menos `minimo_pct` % de los
    pueblos también. Entre las que cumplen gana la media promedio más cercana a
    `objetivo`; el empate lo desempata el menor `prob_denuncia_con_robo`, después
    el mayor `peso_zona`, después el menor `peso_caida + peso_balance` y el menor `peso_balance`.
    Si ninguna cumple, devuelve la más cercana (mayor mínimo de `pct_en_rango` entre variantes,
    después media más cercana a
    `objetivo`) con `cumple=False`.
    """
    combinaciones: dict[tuple, list[Mapping[str, Any]]] = defaultdict(list)
    for fila in resumen:
        clave = []
        for k, v in fila.items():
            if k not in _COLUMNAS_RESUMEN and k != variantes:
                clave.append((k, v))
        combinaciones[tuple(clave)].append(fila)
    candidatas = []
    for clave, filas in combinaciones.items():
        medias, cumple, min_pct = [], True, float("inf")
        for f in filas:
            medias.append(f["media_aciertos"])
            if not (rango[0] <= f["media_aciertos"] <= rango[1] and f["pct_en_rango"] >= minimo_pct):
                cumple = False
            min_pct = min(min_pct, f["pct_en_rango"])
        media = float(np.mean(medias))
        combinacion = dict(clave)
        candidatas.append({
            "combinacion": combinacion, "cumple": cumple, "media": media,
            "min_pct": min_pct,
            "orden": (
                abs(media - objetivo), combinacion.get("prob_denuncia_con_robo", 0.0),
                -combinacion.get("peso_zona", 0.0),
                combinacion.get("peso_caida", 0.0) + combinacion.get("peso_balance", 0.0),
                combinacion.get("peso_balance", 0.0),
            ),
        })
    cumplen = []
    for candidata in candidatas:
        if candidata["cumple"]:
            cumplen.append(candidata)
    if cumplen:
        return min(cumplen, key=lambda c: c["orden"])["combinacion"], True
    return min(candidatas, key=lambda c: (-c["min_pct"], *c["orden"]))["combinacion"], False


def _episodio_prevalencia(argumentos: tuple) -> dict[str, Any]:
    """Un pueblo de la calibración de la entrada: corre el criterio y devuelve la prevalencia y los aciertos.

    El criterio sortea con `default_rng([semilla_criterio, semilla])`, igual que al generar el historial.
    """
    parametros, config_criterio, semilla_criterio, semilla = argumentos
    pueblo = crear_pueblo(parametros)
    obs = pueblo.reset(semilla)
    criterio = CriterioActual(
        pueblo.nombres_features, config_criterio, np.random.default_rng([semilla_criterio, semilla])
    )
    hallazgos, done = 0, False
    while not done:
        obs, _, _, done, info = pueblo.step(criterio.elegir(obs))
        hallazgos += info["hallazgo"]
    fila = {"tasa_entrada_ladrones": parametros["tasa_entrada_ladrones"], "semilla": semilla}
    fila["aciertos_pct"] = 100 * hallazgos / pueblo.configuracion.visitas_por_episodio
    fila.update(pueblo.resumen_robo())
    return fila


def calibrar_entrada(
    parametros: Mapping[str, Any],
    tasas: Sequence[float],
    semillas: Sequence[int],
    config_criterio: ConfigCriterio,
    semilla_criterio: int,
    procesos: int = 1,
) -> list[dict[str, Any]]:
    """Corre el criterio con cada tasa de entrada en cada pueblo: una fila por tasa y pueblo."""
    tareas = []
    for tasa in tasas:
        for semilla in semillas:
            tareas.append((
                {**parametros, "tasa_entrada_ladrones": float(tasa)}, config_criterio,
                semilla_criterio, int(semilla),
            ))
    if procesos > 1:
        with ProcessPoolExecutor(procesos) as pool:
            return list(pool.map(_episodio_prevalencia, tareas, chunksize=4))
    filas = []
    for tarea in tareas:
        filas.append(_episodio_prevalencia(tarea))
    return filas


def resumir_entrada(filas: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Una fila por tasa (en orden de aparición): medias entre pueblos y extremos de la prevalencia final."""
    grupos: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for fila in filas:
        grupos[fila["tasa_entrada_ladrones"]].append(fila)
    resumen = []
    for tasa, pueblos in grupos.items():
        medias = {}
        for nombre in ("prevalencia_media_pct", "prevalencia_final_pct", "aciertos_pct", "robo_kwh_total"):
            valores = []
            for fila in pueblos:
                valores.append(fila[nombre])
            medias[nombre] = float(np.mean(valores))
        finales = []
        for fila in pueblos:
            finales.append(fila["prevalencia_final_pct"])
        resumen.append({
            "tasa_entrada_ladrones": tasa,
            "n_pueblos": len(pueblos),
            **medias,
            "prevalencia_final_min_pct": float(np.min(finales)),
            "prevalencia_final_max_pct": float(np.max(finales)),
        })
    return resumen


def elegir_tasa_entrada(
    resumen: Sequence[Mapping[str, Any]], objetivo: float = 5.0, tolerancia: float = 1.0
) -> tuple[float, bool]:
    """Aplica la regla de la tasa de entrada y devuelve `(λ, cumple)`.

    Cumple la λ cuya prevalencia media y final (promedios entre pueblos) están las dos en
    `objetivo ± tolerancia`. Entre las que cumplen gana la de media más cercana al objetivo;
    el empate lo desempata la final más cercana y después la λ más chica. Si ninguna cumple,
    gana la de menor desvío máximo al objetivo (mismo desempate) con `cumple=False`.
    """
    mejor_cumple, mejor_otra = None, None
    for fila in resumen:
        desvio_media = abs(fila["prevalencia_media_pct"] - objetivo)
        desvio_final = abs(fila["prevalencia_final_pct"] - objetivo)
        tasa = fila["tasa_entrada_ladrones"]
        if max(desvio_media, desvio_final) <= tolerancia:
            orden = (desvio_media, desvio_final, tasa)
            if mejor_cumple is None or orden < mejor_cumple[0]:
                mejor_cumple = (orden, tasa)
        orden = (max(desvio_media, desvio_final), desvio_media, desvio_final, tasa)
        if mejor_otra is None or orden < mejor_otra[0]:
            mejor_otra = (orden, tasa)
    if mejor_cumple is not None:
        return float(mejor_cumple[1]), True
    return float(mejor_otra[1]), False
