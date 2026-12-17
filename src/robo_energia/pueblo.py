"""Simulador del pueblo: observaciones, recetas de robo, el pueblo y las políticas de referencia."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass
class Observacion:
    """Información disponible para elegir la próxima visita.

    `features` tiene forma `[n_casas, n_features]` y dtype `float32`.
    `disponibles` es una máscara booleana de forma `[n_casas]`; `True`
    indica que se puede visitar esa casa. El índice de cada casa empieza
    en cero y corresponde a su fila durante todo el episodio.
    `visitas_restantes` cuenta las visitas pendientes de la semana actual.
    """

    features: NDArray[np.float32]
    disponibles: NDArray[np.bool_]
    visitas_restantes: int


class Politica(Protocol):
    """Regla de decisión que recibe la observación del ambiente."""

    def elegir(self, obs: Observacion) -> int:
        """Devolver el índice de una casa disponible en `obs` o `no_inspeccionar(obs)`."""
        ...


@dataclass
class Transicion:
    """Una visita del historial: la observación antes y después de elegir `accion`.

    `r_simple` es la recompensa de detección y `r_economica`, la económica
    (`None` si no se puede calcular). `prob_accion` es la probabilidad con la
    que el criterio de la empresa eligió esa casa (`None` si se desconoce).
    """

    obs: Observacion
    accion: int
    r_simple: float
    r_economica: float | None
    gamma: float
    siguiente_obs: Observacion
    done: bool
    prob_accion: float | None


def no_inspeccionar(obs: Observacion) -> int:
    """Acción que deja el lugar de la semana sin usar (#60): el índice que sigue a la última casa."""
    return obs.disponibles.size


_FACTOR = (0.1, 0.8)
_PROB_CORTE = 0.5
_DURACION_CORTE = (0.1, 0.6)
_FRECUENCIAS = np.array([51_083, 22_973, 44_349, 41_460])  # filas Theft1..Theft4 de df.csv
_PESOS = _FRECUENCIAS / _FRECUENCIAS.sum()


def h1(
    consumo: NDArray, rng: np.random.Generator, *, alfa: float | None = None,
) -> NDArray[np.float64]:
    """TDD2022 usa un único factor U(0,1; 0,8) para todo el tramo."""
    if alfa is None:
        alfa = rng.uniform(*_FACTOR)
    elif not _FACTOR[0] <= alfa <= _FACTOR[1]:
        raise ValueError("alfa debe estar entre 0,1 y 0,8.")
    return consumo * alfa


def h2(
    consumo: NDArray, rng: np.random.Generator, *,
    p_corte: float = _PROB_CORTE, duracion: tuple[float, float] = _DURACION_CORTE,
) -> NDArray[np.float64]:
    """TDD2022 usa cortes horarios; suponemos p=0,5 y d~U(0,1; 0,6) por mes.

    Suponemos que la fracción de energía omitida es la fracción de tiempo d.
    Con d=1 se omite todo el consumo del mes si hay corte.
    """
    desde, hasta = duracion
    if not 0 <= p_corte <= 1 or not 0 <= desde <= hasta <= 1:
        raise ValueError("La probabilidad y las duraciones de corte deben estar entre 0 y 1.")
    corte = rng.random(consumo.shape) < p_corte
    fraccion_omitida = rng.uniform(desde, hasta, size=consumo.shape)
    return consumo * (1 - fraccion_omitida * corte)


def h3(consumo: NDArray, rng: np.random.Generator) -> NDArray[np.float64]:
    """TDD2022 sortea U(0,1; 0,8) por hora; acá lo sorteamos por mes.

    Con sorteos horarios la suma mensual se concentraría cerca de 0,45 del total.
    """
    return consumo * rng.uniform(*_FACTOR, size=consumo.shape)


def h4(
    consumo: NDArray, consumo_tipico: float, rng: np.random.Generator,
) -> NDArray[np.float64]:
    """TDD2022 aplica U(0,1; 0,8) al promedio; acá usamos el típico de la casa.

    Sorteamos por mes y limitamos el resultado al consumo real de ese mes.
    """
    factura = consumo_tipico * rng.uniform(*_FACTOR, size=consumo.shape)
    return np.minimum(consumo, factura)


def sortear_tramo(
    consumo: NDArray, consumo_tipico: float, rng: np.random.Generator,
) -> tuple[NDArray[np.float64], float]:
    """Sortea la receta y devuelve facturas y fracción esperada en un mes típico."""
    receta = rng.choice(len(_PESOS), p=_PESOS)
    if receta == 0:
        alfa = rng.uniform(*_FACTOR)
        return h1(consumo, rng, alfa=alfa), alfa
    if receta == 1:
        fraccion_esperada = 1 - _PROB_CORTE * (sum(_DURACION_CORTE) / 2)
        return h2(consumo, rng), fraccion_esperada
    if receta == 2:
        return h3(consumo, rng), sum(_FACTOR) / 2
    # En el mes típico el tope de h4 nunca entra porque el factor es menor que 1.
    return h4(consumo, consumo_tipico, rng), sum(_FACTOR) / 2


NOMBRES_FEATURES = (
    "consumo_facturado_kwh",
    "consumo_facturado_promedio_transformador_kwh",
    "visitada_esta_semana",
    "denuncia_semana",
    "antecedente_positivo",
    "tasa_hallazgos_zona",
)
_NOMBRES_FEATURES_BALANCE = ("balance_transformador_kwh", "balance_disponible")
NOMBRE_FEATURE_MEMORIA = "inspeccion_sin_hallazgo_reciente"
_NOMBRE_FEATURE_CAMBIO = "cambio_consumo_propio"
NOMBRES_FEATURES_HISTORIA = (
    "denuncias_4_semanas", "denuncias_12_semanas", "anios_desde_hallazgo", "inspecciones_previas",
)
_VENTANAS_DENUNCIAS = (4, 12)  # semanas, contando la actual; en el orden de NOMBRES_FEATURES_HISTORIA
# 8 es el máximo que alcanza el criterio en producción; sin tope, una política que vuelve a los reincidentes
# llega a 30 en un episodio y sale del rango visto en entrenamiento (columna identidad, pooling por máximo).
_TOPE_INSPECCIONES = 8

_MESES_POR_ANIO = 12
# También los usa `historial.registro_sin_inspeccion` (#60).
HALLAZGOS_PREVIOS_PRIOR = 1
VISITAS_PREVIAS_PRIOR = 20


@dataclass(frozen=True, kw_only=True)
class ConfiguracionPueblo:
    """Parámetros del episodio y de la receta de robo.

    `fraccion_robo_sin_medidor` y `prob_denuncia_con_robo` solo se usan sin `robo_por_casa`
    (la segunda, con `robo_por_casa`, es el valor por defecto de las dos probabilidades por tipo).
    """

    n_transformadores: int = 20
    casas_por_transformador: int = 100
    visitas_por_semana: int = 3
    semanas_por_anio: int = 52
    anios: int = 1
    prevalencia: float = 0.05
    fraccion_facturada: float = 0.65
    descuento_entre_semanas: float = 0.98
    prob_denuncia_con_robo: float = 0.15
    prob_denuncia_sin_robo: float = 0.05
    usar_balance: bool = False
    fraccion_robo_sin_medidor: float = 0.30
    perdida_tecnica: float = 0.07
    ruido_balance_relativo: float = 0.01
    usar_memoria_inspeccion: bool = False
    memoria_inspeccion_semanas: int = 26
    frenar_hallados: bool = False
    semanas_freno_hallado: int = 26
    prob_retorno_hallado: float = 0.5
    efecto_vecinos: bool = False
    hallazgos_por_vecino_frenado: int = 3
    semanas_freno_vecino: int = 8
    reponer_ladrones: bool = False
    tasa_entrada_ladrones: float = 0.0  # λ: prob. semanal de que una casa libre empiece a robar
    tasa_salida_ladrones: float = 0.0  # μ: prob. semanal de que un ladrón activo deje por su cuenta
    cobro_retroactivo: bool = False
    factura_mes_cerrado: bool = False
    fraccion_cobro: float = 0.5
    meses_cobro: int = 12
    recompensa: str = "simple"
    tarifa_kwh: float = 150.0  # ARS/kWh, a confirmar
    costo_visita: float = 30000.0  # ARS por visita, a confirmar
    recetas_robo: str = "fija"
    usar_cambio_consumo: bool = False
    usar_historia_casa: bool = False  # #59: denuncias en 4 y 12 semanas, años desde el hallazgo e inspecciones previas
    robo_por_casa: bool = False  # #58: tipo (medidor o conexión directa) e intensidad por casa
    fraccion_conexion_directa: float = 0.30  # con robo_por_casa: fracción de casas que roban colgándose de la red
    # con robo_por_casa: κ de la Beta de la intensidad (media 1 − fraccion_facturada)
    concentracion_intensidad: float = 10.0
    prob_denuncia_conexion_directa: float | None = None  # None ⇒ prob_denuncia_con_robo
    prob_denuncia_medidor: float | None = None  # None ⇒ prob_denuncia_con_robo
    # #76: recargo sobre lo cobrado (OCEBA, Subanexo E: 0,4). 0 ⇒ sin recargo.
    recargo_cobro: float = 0.0
    # #76: focos por zona. κ de la Gamma(κ, 1/κ) del riesgo de cada transformador (media 1, varianza 1/κ),
    # que pondera los ladrones iniciales y multiplica λ. None ⇒ riesgo igual en todas las zonas.
    concentracion_zonas: float | None = None

    def __post_init__(self) -> None:
        for nombre in (
            "n_transformadores", "casas_por_transformador", "visitas_por_semana", "semanas_por_anio",
            "anios",
            "memoria_inspeccion_semanas", "semanas_freno_hallado", "hallazgos_por_vecino_frenado",
            "semanas_freno_vecino", "meses_cobro",
        ):
            valor = getattr(self, nombre)
            if isinstance(valor, (bool, np.bool_)) or not isinstance(valor, (int, np.integer)):
                raise ValueError(f"{nombre} debe ser entero.")
        if min(self.n_transformadores, self.casas_por_transformador, self.semanas_por_anio, self.anios) < 1:
            raise ValueError("El pueblo y el episodio deben tener tamaño positivo.")
        if min(
            self.memoria_inspeccion_semanas, self.semanas_freno_hallado,
            self.hallazgos_por_vecino_frenado, self.semanas_freno_vecino,
        ) < 1:
            raise ValueError("Las memorias, los frenos y el umbral de vecinos deben ser positivos.")
        if not 1 <= self.meses_cobro <= _MESES_POR_ANIO:
            raise ValueError("meses_cobro debe estar entre 1 y 12.")
        if not 1 <= self.visitas_por_semana <= self.n_casas:
            raise ValueError("Las visitas por semana deben estar entre 1 y el número de casas.")
        for nombre in (
            "prevalencia", "fraccion_facturada", "descuento_entre_semanas",
            "prob_denuncia_con_robo", "prob_denuncia_sin_robo", "fraccion_robo_sin_medidor",
            "prob_retorno_hallado", "fraccion_cobro", "tasa_entrada_ladrones", "tasa_salida_ladrones",
            "fraccion_conexion_directa",
        ):
            if not 0 <= getattr(self, nombre) <= 1:
                raise ValueError(f"{nombre} debe estar entre 0 y 1.")
        entrada_salida = self.tasa_entrada_ladrones > 0 or self.tasa_salida_ladrones > 0
        if self.reponer_ladrones and entrada_salida:
            raise ValueError("reponer_ladrones y la entrada y salida de ladrones son excluyentes.")
        for nombre in (
            "usar_balance", "usar_memoria_inspeccion", "frenar_hallados", "efecto_vecinos",
            "reponer_ladrones", "cobro_retroactivo",
            "factura_mes_cerrado", "usar_cambio_consumo", "robo_por_casa", "usar_historia_casa",
        ):
            if not isinstance(getattr(self, nombre), (bool, np.bool_)):
                raise ValueError(f"{nombre} debe ser booleano.")
        if self.recompensa not in ("simple", "economica"):
            raise ValueError("recompensa debe ser 'simple' o 'economica'.")
        if self.recetas_robo not in ("fija", "tdd2022"):
            raise ValueError("recetas_robo debe ser 'fija' o 'tdd2022'.")
        if self.recompensa == "economica" and not self.usar_balance:
            raise ValueError("La recompensa económica requiere usar_balance.")
        for nombre in ("tarifa_kwh", "costo_visita"):
            if not np.isfinite(getattr(self, nombre)) or getattr(self, nombre) < 0:
                raise ValueError(f"{nombre} debe ser finito y mayor o igual a 0.")
        for nombre in ("prob_denuncia_conexion_directa", "prob_denuncia_medidor"):
            valor = getattr(self, nombre)
            if valor is None:
                continue
            if not 0 <= valor <= 1:
                raise ValueError(f"{nombre} debe estar entre 0 y 1.")
            if not self.robo_por_casa:
                raise ValueError("Las probabilidades de denuncia por tipo requieren robo_por_casa.")
        if not np.isfinite(self.concentracion_intensidad) or self.concentracion_intensidad <= 0:
            raise ValueError("concentracion_intensidad debe ser finita y mayor que 0.")
        if not np.isfinite(self.recargo_cobro) or self.recargo_cobro < 0:
            raise ValueError("recargo_cobro debe ser finito y mayor o igual a 0.")
        zonas = self.concentracion_zonas
        if zonas is not None and (not np.isfinite(zonas) or zonas <= 0):
            raise ValueError("concentracion_zonas debe ser None o finita y mayor que 0.")
        if self.robo_por_casa and self.recetas_robo == "tdd2022":
            raise ValueError("robo_por_casa y las recetas tdd2022 son excluyentes.")
        if self.robo_por_casa and not 0 < self.fraccion_facturada < 1:
            raise ValueError("robo_por_casa necesita una fraccion_facturada entre 0 y 1 (sin los extremos).")
        if not 0 <= self.perdida_tecnica < 1:
            raise ValueError("perdida_tecnica debe ser mayor o igual a 0 y menor que 1.")
        if not np.isfinite(self.ruido_balance_relativo) or self.ruido_balance_relativo < 0:
            raise ValueError("ruido_balance_relativo debe ser finito y mayor o igual a 0.")

    @property
    def n_casas(self) -> int:
        """Casas del pueblo."""
        return self.n_transformadores * self.casas_por_transformador

    @property
    def semanas_por_episodio(self) -> int:
        """Semanas que dura un episodio."""
        return self.semanas_por_anio * self.anios

    @property
    def meses_por_episodio(self) -> int:
        """Meses que dura un episodio."""
        return _MESES_POR_ANIO * self.anios

    @property
    def visitas_por_episodio(self) -> int:
        """Visitas (pasos) que dura un episodio."""
        return self.visitas_por_semana * self.semanas_por_episodio

    @property
    def dinamica_activa(self) -> bool:
        """Indica si el robo puede cambiar durante el episodio (frenos, vecinos, reposición o entrada y salida)."""
        return (
            self.frenar_hallados or self.efecto_vecinos or self.reponer_ladrones
            or self.tasa_entrada_ladrones > 0 or self.tasa_salida_ladrones > 0
        )


class Pueblo:
    """Un paso por visita y un episodio de `anios` años (uno por defecto).

    Las columnas de `features` siguen el orden de `nombres_features`.
    El calendario reparte las semanas de cada año proporcionalmente entre
    sus 12 meses; con varios años los meses siguen numerándose sin reiniciar. La factura visible cambia al entrar en un mes nuevo.
    Con `usar_balance`, el balance visible corresponde al último mes cerrado.
    Cada inspección revela si la casa roba. Los robos persisten todo el episodio
    (salvo que haya dinámica: frenos, reposición o entrada y salida de ladrones)
    y la casa vuelve a estar disponible al comenzar la siguiente semana.
    Con `robo_por_casa`, cada casa tiene un tipo de robo fijo (medidor o conexión directa) y una
    intensidad Beta; las denuncias dependen del tipo (#58).
    Las denuncias se generan al comenzar cada semana. Los antecedentes y la
    tasa de la zona resumen las inspecciones de las semanas anteriores.
    Con `usar_historia_casa` (#59), cada casa suma sus denuncias de las últimas 4 y 12 semanas, los años
    desde su último hallazgo (tope 1) y sus inspecciones previas (tope 8); hallazgos e inspecciones entran al cerrar
    la semana.
    La acción `n_casas` no inspecciona (#60): consume el lugar y no cambia el registro de las casas.
    """

    def __init__(
        self, *, consumos_hogares: NDArray[np.float64] | None = None, **parametros: int | float | bool | str
    ) -> None:
        self.configuracion = ConfiguracionPueblo(**parametros)
        if consumos_hogares is not None:
            if consumos_hogares.ndim != 2 or not consumos_hogares.shape[1]:
                raise ValueError("Los consumos deben tener forma [hogares, meses] y al menos un mes.")
            n_hogares = consumos_hogares.shape[0]
            if n_hogares < self.configuracion.n_casas:
                raise ValueError(
                    f"El pueblo necesita {self.configuracion.n_casas} hogares y el grupo solo tiene {n_hogares}."
                )
        self._consumos_hogares = consumos_hogares
        self._visitas: int | None = None

    @property
    def nombres_features(self) -> tuple[str, ...]:
        """Nombres de las columnas de `features`, en orden."""
        nombres = NOMBRES_FEATURES
        if self.configuracion.usar_balance:
            nombres += _NOMBRES_FEATURES_BALANCE
        if self.configuracion.usar_memoria_inspeccion:
            nombres += (NOMBRE_FEATURE_MEMORIA,)
        if self.configuracion.usar_cambio_consumo:
            nombres += (_NOMBRE_FEATURE_CAMBIO,)
        if self.configuracion.usar_historia_casa:
            nombres += NOMBRES_FEATURES_HISTORIA
        return nombres

    def reset(self, seed: int) -> Observacion:
        """Arranca el episodio y, si hay consumos reales, sortea hogares sin reposición.

        La serie real empieza en el primer mes disponible y se repite desde el
        principio si el episodio dura más meses que la serie.
        """
        config = self.configuracion
        rng = np.random.default_rng(seed)
        n_ladrones = round(config.n_casas * config.prevalencia)
        self._robando = np.zeros(config.n_casas, dtype=bool)
        self._robando[rng.choice(config.n_casas, size=n_ladrones, replace=False)] = True
        self._prevalencias = [float(self._robando.mean())]
        self._robo_total_kwh = 0.0

        # La séptima semilla es para ECD-UY, la octava para la entrada y salida de ladrones, la
        # novena para el tipo y la intensidad del robo y la décima para los focos por zona (#76);
        # las anteriores conservan su posición.
        semillas = np.random.SeedSequence(seed).spawn(10)
        self._tasa_entrada_casa = config.tasa_entrada_ladrones
        if config.concentracion_zonas is not None:
            self._sortear_focos(np.random.default_rng(semillas[9]), n_ladrones)
        if self._consumos_hogares is None:
            consumo_tipico = rng.lognormal(mean=np.log(250), sigma=0.45, size=config.n_casas)
            meses = np.arange(config.meses_por_episodio)[:, None]
            estacionalidad = 1 + 0.18 * np.cos(2 * np.pi * meses / _MESES_POR_ANIO)
            variacion_mensual = rng.lognormal(sigma=0.15, size=(config.meses_por_episodio, config.n_casas))
            consumo_base = consumo_tipico * estacionalidad * variacion_mensual
        else:
            rng_hogares = np.random.default_rng(semillas[6])
            indices = rng_hogares.choice(self._consumos_hogares.shape[0], size=config.n_casas, replace=False)
            series = self._consumos_hogares[indices]
            consumo_tipico = series.mean(axis=1)
            meses = np.arange(config.meses_por_episodio) % series.shape[1]
            consumo_base = series[:, meses].T

        self._rng_dinamica = np.random.default_rng(semillas[3])
        self._rng_entrada_salida = np.random.default_rng(semillas[7])
        if config.robo_por_casa:
            self._sortear_tipo_e_intensidad(np.random.default_rng(semillas[8]))
        self._consumo_base = consumo_base
        self._consumo_tipico = consumo_tipico
        forma = (config.meses_por_episodio, config.n_casas)
        self._facturas = np.zeros(forma, dtype=np.float32)
        self._promedios = np.zeros(forma, dtype=np.float32)
        self._robo_kwh = np.zeros(forma)
        self._meses_facturados = 0
        if config.usar_balance:
            rng_balance = np.random.default_rng(semillas[2])
            self._ruido_estandar = rng_balance.standard_normal(
                (config.meses_por_episodio, config.n_transformadores)
            )
            self._balances = np.zeros((config.meses_por_episodio, config.n_transformadores))
        self._semana_ultima_negativa = np.full(config.n_casas, -1, dtype=np.int64)
        self._cupos = n_ladrones
        # Antigüedad del robo previo al episodio; los ladrones nuevos tienen 0.
        # `_robo_previo_kwh` es el robo mensual de la casa antes del episodio.
        self._meses_previos = np.zeros(config.n_casas, dtype=np.int64)
        iniciales = np.flatnonzero(self._robando)
        if config.recetas_robo == "tdd2022":
            self._rng_recetas = np.random.default_rng(semillas[5])
            self._facturas_receta = np.zeros(forma)
            self._robo_previo_kwh = np.zeros(config.n_casas)
            self._asignar_recetas(iniciales)
        elif config.robo_por_casa:
            self._robo_previo_kwh = consumo_tipico * self._intensidad
        else:
            self._robo_previo_kwh = consumo_tipico * (1 - config.fraccion_facturada)
        if config.cobro_retroactivo:
            rng_antiguedad = np.random.default_rng(semillas[4])
            self._meses_previos[iniciales] = rng_antiguedad.integers(
                0, 25, size=iniciales.size
            )
        self._frenada_hasta = np.full(config.n_casas, -1, dtype=np.int64)
        self._salieron = np.empty(0, dtype=np.intp)
        self._volvera = np.zeros(config.n_casas, dtype=bool)
        self._frenada_por_vecino = np.zeros(config.n_casas, dtype=bool)
        self._hallazgos_transformador = np.zeros(config.n_transformadores, dtype=np.int64)
        self._facturar_hasta(0)
        self._visitadas = np.zeros(config.n_casas, dtype=bool)
        self._hallazgos_semana = np.zeros_like(self._visitadas)
        self._antecedentes_positivos = np.zeros_like(self._visitadas)
        self._visitas_por_zona = np.zeros(config.n_transformadores, dtype=np.int64)
        self._hallazgos_por_zona = np.zeros_like(self._visitas_por_zona)
        self._tasas_por_casa = np.full(
            config.n_casas, HALLAZGOS_PREVIOS_PRIOR / VISITAS_PREVIAS_PRIOR, dtype=np.float32
        )
        self._denuncias_por_semana = np.zeros((config.semanas_por_episodio, config.n_casas), dtype=bool)
        self._semana_ultimo_hallazgo = np.full(config.n_casas, -1, dtype=np.int64)
        self._inspecciones = np.zeros(config.n_casas, dtype=np.int64)
        self._rng_denuncias = np.random.default_rng(semillas[1])
        self._refrescar_denuncias(0)
        self._visitas = 0
        return self._observacion(0)

    def _sortear_focos(self, rng: np.random.Generator, n_ladrones: int) -> None:
        """Sortea el riesgo de cada zona y vuelve a elegir los ladrones iniciales con ese peso (#76).

        Usa su propio generador: el sorteo uniforme de los ladrones iniciales ya consumió el principal,
        así los consumos, el ruido del balance y el resto de los sorteos no cambian al prender los focos.
        """
        config = self.configuracion
        kappa = config.concentracion_zonas
        self._riesgo_zona = rng.gamma(kappa, 1 / kappa, size=config.n_transformadores)
        peso = np.repeat(self._riesgo_zona, config.casas_por_transformador)
        self._robando[:] = False
        self._robando[rng.choice(config.n_casas, size=n_ladrones, replace=False, p=peso / peso.sum())] = True
        self._prevalencias = [float(self._robando.mean())]
        self._tasa_entrada_casa = np.minimum(1.0, config.tasa_entrada_ladrones * peso)

    def _sortear_tipo_e_intensidad(self, rng: np.random.Generator) -> None:
        """Sortea el tipo de robo, la intensidad y la prob. de denuncia de cada casa (fijos en el episodio)."""
        config = self.configuracion
        self._conexion_directa = rng.random(config.n_casas) < config.fraccion_conexion_directa
        media = 1 - config.fraccion_facturada
        k = config.concentracion_intensidad
        self._intensidad = rng.beta(media * k, (1 - media) * k, size=config.n_casas)
        directa = config.prob_denuncia_conexion_directa
        if directa is None:
            directa = config.prob_denuncia_con_robo
        medidor = config.prob_denuncia_medidor
        if medidor is None:
            medidor = config.prob_denuncia_con_robo
        self._prob_denuncia_robo = np.where(self._conexion_directa, directa, medidor)

    def step(self, casa: int) -> tuple[Observacion, float, float, bool, dict]:
        """Inspecciona una casa disponible y devuelve la transición.

        `info` contiene el hallazgo de la visita, su semana y mes numerados
        desde uno, y la verdad completa para evaluación oracular. Con
        `usar_balance`, `balances_cerrados_kwh` contiene un vector por cada mes
        que se acaba de cerrar, con un valor por transformador. `r_simple` es
        siempre la recompensa de detección. Con `usar_balance`, `r_economica`
        y `cobro_kwh` informan la recompensa económica y la energía cobrada, y
        la recompensa devuelta es la que indica `configuracion.recompensa`.
        La `verdad` se arma antes del cierre de semana, sin los cambios de esa semana.
        Con `robo_por_casa`, `conexion_directa` dice si la casa visitada roba colgándose de la red.
        Con `tasa_salida_ladrones > 0`, en el último paso de cada semana (salvo el del episodio) `salieron`
        trae las casas cuyo ladrón dejó de robar solo (μ) al cerrar la semana.
        Con la acción `n_casas` (#60) no se inspecciona: consume el lugar, la recompensa es 0 más la pérdida
        imputada (sin pagar la visita), no se sortea nada nuevo e `info["inspeccion"]` es `False`.
        """
        config = self.configuracion
        if self._visitas is None or self._visitas == config.visitas_por_episodio:
            raise RuntimeError("Llamá a reset antes de iniciar un año de inspecciones.")
        if isinstance(casa, (bool, np.bool_)) or not isinstance(casa, (int, np.integer)):
            raise TypeError("La casa debe ser un índice entero.")
        if not 0 <= casa <= config.n_casas:
            raise ValueError("La casa está fuera del pueblo.")
        inspecciona = casa != config.n_casas
        if inspecciona and self._visitadas[casa]:
            raise ValueError("La casa ya fue inspeccionada esta semana.")

        semana = self._visitas // config.visitas_por_semana
        verdad = self.verdad_oraculo()
        mes = self._mes(semana)
        hallazgo = False
        r_simple = 0.0
        cobro_kwh = 0.0
        if inspecciona:
            hallazgo = bool(self._robando[casa])
            r_simple = 1.0 if hallazgo else -0.1
            cobro_kwh = self._cobrar(int(casa), mes) if hallazgo and config.cobro_retroactivo else 0.0
            self._visitadas[casa] = True
            self._hallazgos_semana[casa] = hallazgo
        self._visitas += 1
        fin_semana = self._visitas % config.visitas_por_semana == 0
        done = self._visitas == config.visitas_por_episodio
        gamma = config.descuento_entre_semanas if fin_semana else 1.0

        semana_siguiente = semana
        if fin_semana and not done:
            self._cerrar_semana(semana)
            semana_siguiente += 1
        elif done:
            self._facturar_hasta(config.meses_por_episodio - 1)

        info = {
            "casa": int(casa),
            "semana": semana + 1,
            "mes": mes + 1,
            "hallazgo": hallazgo,
            "verdad": verdad,
            "r_simple": r_simple,
            "inspeccion": inspecciona,
        }
        if config.robo_por_casa and inspecciona:
            info["conexion_directa"] = bool(self._conexion_directa[casa])
        if fin_semana and not done and config.tasa_salida_ladrones > 0:
            info["salieron"] = self._salieron.copy()  # ladrones que dejaron solos (μ) al cerrar esta semana
        recompensa = r_simple
        if config.usar_balance:
            info["balances_cerrados_kwh"] = {}
            # La energía perdida de los meses que cierra la visita se le imputa a ella.
            perdida_kwh = 0.0
            if fin_semana:
                for mes_cerrado in range(mes, self._mes(semana + 1)):
                    balance = self._balances[mes_cerrado].copy()
                    info["balances_cerrados_kwh"][mes_cerrado + 1] = balance
                    perdida_kwh += float(balance.sum())
            costo = config.costo_visita if inspecciona else 0.0
            r_economica = (
                config.tarifa_kwh * cobro_kwh - costo
                - config.tarifa_kwh * perdida_kwh
            )
            info["r_economica"] = r_economica
            info["cobro_kwh"] = cobro_kwh
            if config.recompensa == "economica":
                recompensa = r_economica
        return self._observacion(semana_siguiente, done), recompensa, gamma, done, info

    def verdad_oraculo(self) -> NDArray[np.bool_]:
        """Devuelve una copia de las etiquetas latentes para el oráculo y la evaluación."""
        if self._visitas is None:
            raise RuntimeError("Llamá a reset para generar la verdad del pueblo.")
        return self._robando.copy()

    def registros_facturacion(self) -> tuple[NDArray[np.float32], NDArray[np.float64] | None]:
        """Devuelve copias de las facturas por casa y los balances por transformador, por mes."""
        if self._visitas is None:
            raise RuntimeError("Llamá a reset antes de pedir las facturas del pueblo.")
        meses = self._meses_facturados
        balances = self._balances[:meses].copy() if self.configuracion.usar_balance else None
        return self._facturas[:meses].copy(), balances

    def registros_denuncias(self) -> NDArray[np.bool_]:
        """Devuelve una copia de los indicadores de denuncia por semana abierta y por casa."""
        if self._visitas is None:
            raise RuntimeError("Llamá a reset antes de pedir las denuncias del pueblo.")
        abiertas = min(
            self._visitas // self.configuracion.visitas_por_semana + 1,
            self.configuracion.semanas_por_episodio,
        )
        return self._denuncias_por_semana[:abiertas].copy()

    def resumen_robo(self) -> dict[str, float]:
        """Prevalencia media y final (% de casas que roban en cada semana) y kWh robados en el pueblo.

        La prevalencia de una semana es la de la foto con que se hacen sus visitas (la de `info["verdad"]`).
        Los kWh suman el robo de los meses ya facturados (todos al terminar), antes de cobrar nada.
        """
        if self._visitas is None:
            raise RuntimeError("Llamá a reset antes de pedir el resumen del robo.")
        return {
            "prevalencia_media_pct": 100 * float(np.mean(self._prevalencias)),
            "prevalencia_final_pct": 100 * self._prevalencias[-1],
            "robo_kwh_total": self._robo_total_kwh,
        }

    def _cobrar(self, casa: int, mes: int) -> float:
        """Cobra la fracción del robo de los meses cerrados y de la antigüedad previa.

        Cuenta hasta `meses_cobro` meses antes de `mes`. Los meses cobrados
        quedan en cero para no cobrarlos dos veces.
        """
        config = self.configuracion
        desde = max(0, mes - config.meses_cobro)
        previos = min(int(self._meses_previos[casa]), config.meses_cobro - (mes - desde))
        robo_kwh = self._robo_kwh[desde:mes, casa].sum() + previos * self._robo_previo_kwh[casa]
        self._robo_kwh[desde:mes, casa] = 0
        self._meses_previos[casa] = 0
        return float(config.fraccion_cobro * (1 + config.recargo_cobro) * robo_kwh)

    def _mes(self, semana: int) -> int:
        """Mes del calendario (desde cero) al que pertenece la semana."""
        return semana * _MESES_POR_ANIO // self.configuracion.semanas_por_anio

    def _asignar_recetas(self, casas: NDArray[np.intp]) -> None:
        """Sortea un tramo por casa a partir del próximo mes que se vaya a facturar."""
        desde = self._meses_facturados
        for casa in casas:
            tipico = self._consumo_tipico[casa]
            facturas, fraccion_esperada = sortear_tramo(
                self._consumo_base[desde:, casa], tipico, self._rng_recetas,
            )
            self._facturas_receta[desde:, casa] = facturas
            if desde == 0:
                self._robo_previo_kwh[casa] = tipico * (1 - fraccion_esperada)

    def _facturar_hasta(self, mes: int) -> None:
        """Factura los meses pendientes hasta `mes` inclusive."""
        while self._meses_facturados <= mes:
            self._facturar_mes(self._meses_facturados)
            self._meses_facturados += 1

    def _facturar_mes(self, mes: int) -> None:
        """Fija factura, promedio, balance y robo del mes con la foto de quién roba al abrirlo.

        Con `robo_por_casa`, la intensidad `q` de cada casa es kWh robados por kWh base: el medidor
        adulterado factura (1 − q)·base y el colgado factura la base, pero se le entrega (1 + q)·base.
        """
        config = self.configuracion
        foto = self._robando.copy()
        base = self._consumo_base[mes]
        forma = (config.n_transformadores, config.casas_por_transformador)
        factura = base.copy()
        if config.recetas_robo == "tdd2022":
            factura[foto] = self._facturas_receta[mes, foto]
            robo = base - factura
            self._robo_kwh[mes] = robo
            if config.usar_balance:
                fuera_medidor = config.fraccion_robo_sin_medidor * robo
                consumo_entregado = base + fuera_medidor
                factura = base - (1 - config.fraccion_robo_sin_medidor) * robo
        elif config.robo_por_casa:
            robo = base * self._intensidad * foto
            self._robo_kwh[mes] = robo
            # El medidor adulterado factura menos; el colgado factura normal y consume por fuera del medidor.
            adulterado = foto & ~self._conexion_directa
            factura[adulterado] -= robo[adulterado]
            consumo_entregado = base + robo * self._conexion_directa
        else:
            self._robo_kwh[mes] = base * (1 - config.fraccion_facturada) * foto
            if config.usar_balance:
                fraccion_sin_medidor = config.fraccion_robo_sin_medidor * (1 - config.fraccion_facturada)
                consumo_entregado = base.copy()
                consumo_entregado[foto] *= 1 + fraccion_sin_medidor
                # Solo la parte adulterada reduce la factura del consumo base.
                factura[foto] *= config.fraccion_facturada + fraccion_sin_medidor
            else:
                factura[foto] *= config.fraccion_facturada

        self._robo_total_kwh += float(self._robo_kwh[mes].sum())

        if config.usar_balance:
            eficiencia = 1 - config.perdida_tecnica
            entrada = consumo_entregado.reshape(forma).sum(axis=1) / eficiencia
            facturado = factura.reshape(forma).sum(axis=1)
            ruido = (config.ruido_balance_relativo * entrada) * self._ruido_estandar[mes]
            self._balances[mes] = entrada * eficiencia - facturado + ruido
        self._facturas[mes] = factura.astype(np.float32)
        self._promedios[mes] = np.repeat(
            self._facturas[mes].reshape(forma).mean(axis=1), config.casas_por_transformador
        )

    def _aplicar_dinamica(self, semana: int) -> None:
        """Cambia quién roba al cierre de la semana: frenos, vecinos, vencimientos y reposición o entrada y salida.

        El orden es el de los comentarios numerados. Los hallazgos de la semana
        se leen de `_hallazgos_semana`, que todavía no se reinició.
        """
        config = self.configuracion
        rng = self._rng_dinamica
        # 1. Los hallados dejan de robar y quizá vuelvan al terminar el freno.
        if config.frenar_hallados:
            hallados = np.flatnonzero(self._hallazgos_semana)
            if hallados.size:
                self._robando[hallados] = False
                self._frenada_hasta[hallados] = semana + config.semanas_freno_hallado
                self._volvera[hallados] = rng.random(hallados.size) < config.prob_retorno_hallado
                self._frenada_por_vecino[hallados] = False

        # 2. Cada múltiplo de hallazgos en un transformador frena a un ladrón activo de la misma
        # zona. Sin candidatos, el cruce se pierde.
        if config.efecto_vecinos:
            forma = (config.n_transformadores, config.casas_por_transformador)
            anteriores = self._hallazgos_transformador.copy()
            self._hallazgos_transformador += self._hallazgos_semana.reshape(forma).sum(axis=1)
            umbral = config.hallazgos_por_vecino_frenado
            cruces = self._hallazgos_transformador // umbral - anteriores // umbral
            casas_zona = config.casas_por_transformador
            for zona in np.flatnonzero(cruces):
                inicio = zona * casas_zona
                for _ in range(cruces[zona]):
                    # Las casas halladas esta semana no se frenan también como vecinas.
                    elegibles = self._robando[inicio:inicio + casas_zona] & ~self._hallazgos_semana[
                        inicio:inicio + casas_zona
                    ]
                    activos = inicio + np.flatnonzero(elegibles)
                    if activos.size == 0:
                        break
                    vecina = int(rng.choice(activos))
                    self._robando[vecina] = False
                    self._frenada_hasta[vecina] = semana + config.semanas_freno_vecino
                    self._volvera[vecina] = True
                    self._frenada_por_vecino[vecina] = True

        # 3. Al terminar el freno, la casa vuelve a robar solo si le tocaba volver.
        vencidas = np.flatnonzero(self._frenada_hasta == semana)
        if vencidas.size:
            self._robando[vencidas] = self._volvera[vencidas]
            if config.recetas_robo == "tdd2022":
                self._asignar_recetas(vencidas[self._volvera[vencidas]])
            self._frenada_hasta[vencidas] = -1
            self._volvera[vencidas] = False
            self._frenada_por_vecino[vencidas] = False

        # 4. La reposición llena solo los cupos libres: activas, frenadas por vecino o
        # frenadas con retorno ocupan cupo. Sin reposición, y si hay tasas, entran y salen
        # ladrones sin cupo.
        if config.reponer_ladrones:
            frenadas = self._frenada_hasta >= 0
            ocupadas = self._robando | (frenadas & (self._frenada_por_vecino | self._volvera))
            libres = np.flatnonzero(~self._robando & ~frenadas)
            faltan = min(self._cupos - int(ocupadas.sum()), libres.size)
            if faltan > 0:
                nuevas = rng.choice(libres, size=faltan, replace=False)
                self._robando[nuevas] = True
                if config.recetas_robo == "tdd2022":
                    self._asignar_recetas(nuevas)
        elif config.tasa_entrada_ladrones > 0 or config.tasa_salida_ladrones > 0:
            self._entrada_y_salida()

    def _entrada_y_salida(self) -> None:
        """Cada casa libre empieza a robar con prob. λ y cada ladrón activo deja con prob. μ.

        Libre = no roba y no está frenada. Se sortea un uniforme por casa y por semana con un generador
        propio, así todas las políticas ven los mismos números en el mismo pueblo. Los dos grupos se arman
        antes de cambiar nada: una casa que sale no entra la misma semana. El que sale pierde la antigüedad
        previa al episodio; el que entra arranca sin antigüedad y, con recetas, sortea su tramo.
        """
        config = self.configuracion
        self._salieron = np.empty(0, dtype=np.intp)
        sorteo = self._rng_entrada_salida.random(config.n_casas)
        libres = ~self._robando & (self._frenada_hasta < 0)
        salen = np.flatnonzero(self._robando & (sorteo < config.tasa_salida_ladrones))
        entran = np.flatnonzero(libres & (sorteo < self._tasa_entrada_casa))
        self._salieron = salen
        self._robando[salen] = False
        self._meses_previos[salen] = 0
        self._robando[entran] = True
        self._meses_previos[entran] = 0
        if config.recetas_robo == "tdd2022":
            self._asignar_recetas(entran)

    def _cerrar_semana(self, semana: int) -> None:
        """Cierra la semana: actualiza el historial, factura el mes que abre y sortea denuncias."""
        self._semana_ultima_negativa[self._visitadas & ~self._hallazgos_semana] = semana
        self._semana_ultima_negativa[self._hallazgos_semana] = -1
        self._semana_ultimo_hallazgo[self._hallazgos_semana] = semana
        self._inspecciones += self._visitadas
        if self.configuracion.dinamica_activa:
            self._aplicar_dinamica(semana)
        self._actualizar_historial()
        self._facturar_hasta(self._mes(semana + 1))
        self._refrescar_denuncias(semana + 1)
        self._prevalencias.append(float(self._robando.mean()))

    def _refrescar_denuncias(self, semana: int) -> None:
        """Sortea las denuncias de la semana que abre (más probables en las casas que roban) y las anota."""
        config = self.configuracion
        con_robo = config.prob_denuncia_con_robo
        if config.robo_por_casa:
            con_robo = self._prob_denuncia_robo
        probabilidades = np.where(self._robando, con_robo, config.prob_denuncia_sin_robo)
        self._denuncias = self._rng_denuncias.random(config.n_casas) < probabilidades
        self._denuncias_por_semana[semana] = self._denuncias

    def _actualizar_historial(self) -> None:
        """Suma las inspecciones de la semana a los antecedentes y a la tasa de hallazgos de la zona."""
        config = self.configuracion
        forma = (config.n_transformadores, config.casas_por_transformador)
        self._antecedentes_positivos |= self._hallazgos_semana
        self._visitas_por_zona += self._visitadas.reshape(forma).sum(axis=1)
        self._hallazgos_por_zona += self._hallazgos_semana.reshape(forma).sum(axis=1)
        tasas = (
            (self._hallazgos_por_zona + HALLAZGOS_PREVIOS_PRIOR)
            / (self._visitas_por_zona + VISITAS_PREVIAS_PRIOR)
        )
        self._tasas_por_casa = np.repeat(tasas.astype(np.float32), config.casas_por_transformador)
        self._visitadas.fill(False)
        self._hallazgos_semana.fill(False)

    def _memoria_sin_hallazgo(self, semana: int) -> NDArray[np.float32]:
        """Vale 1 la semana siguiente a una inspección negativa y decae 1/H por semana."""
        negativa = self._semana_ultima_negativa
        semanas_desde = semana - negativa - 1
        memoria = 1 - semanas_desde / self.configuracion.memoria_inspeccion_semanas
        return np.where(negativa >= 0, np.maximum(0, memoria), 0).astype(np.float32)

    def _historia_casa(self, semana: int) -> tuple[NDArray[np.float32], ...]:
        """Denuncias en las últimas 4 y 12 semanas (con la actual), años desde el último hallazgo e inspecciones (con tope).

        Solo usa el registro de la cooperativa: denuncias de las semanas ya abiertas e inspecciones (y su
        resultado) de las semanas ya cerradas. Las inspecciones previas se topan en 8. Sin hallazgo, o si pasó un año o más, los años valen 1.
        """
        columnas = ()
        for ventana in _VENTANAS_DENUNCIAS:
            desde = max(0, semana - ventana + 1)
            denuncias = self._denuncias_por_semana[desde:semana + 1].sum(axis=0)
            columnas += (denuncias.astype(np.float32),)
        anios = np.minimum((semana - self._semana_ultimo_hallazgo) / self.configuracion.semanas_por_anio, 1.0)
        anios[self._semana_ultimo_hallazgo < 0] = 1.0
        columnas += (anios.astype(np.float32), np.minimum(self._inspecciones, _TOPE_INSPECCIONES).astype(np.float32))
        return columnas

    def _cambio_consumo_propio(self, mes: int) -> NDArray[np.float32]:
        """Compara el último mes cerrado visible con las facturas que lo preceden."""
        cambio = np.ones(self.configuracion.n_casas, dtype=np.float32)
        if mes > 0:
            media = self._facturas[:mes].mean(axis=0, dtype=np.float64)
            np.divide(self._facturas[mes], media, out=cambio, where=media > 0)
        return cambio

    def _observacion(self, semana: int, done: bool = False) -> Observacion:
        """Arma lo que ve el inspector al comenzar la visita siguiente."""
        config = self.configuracion
        mes = self._mes(semana)
        meses_cerrados = config.meses_por_episodio if done else mes
        # Con `factura_mes_cerrado` se muestra el último mes cerrado, que ya no depende
        # de los cambios de quién roba al abrir el mes.
        mes_factura = mes - 1 if config.factura_mes_cerrado and mes > 0 else mes
        columnas = (
            self._facturas[mes_factura], self._promedios[mes_factura], self._visitadas,
            self._denuncias, self._antecedentes_positivos, self._tasas_por_casa,
        )
        if config.usar_balance:
            if meses_cerrados:
                balance = np.repeat(
                    self._balances[meses_cerrados - 1].astype(np.float32),
                    config.casas_por_transformador,
                )
            else:
                balance = np.zeros(config.n_casas, dtype=np.float32)
            balance_disponible = np.full(config.n_casas, bool(meses_cerrados), dtype=bool)
            columnas += (balance, balance_disponible)
        if config.usar_memoria_inspeccion:
            columnas += (self._memoria_sin_hallazgo(semana),)
        if config.usar_cambio_consumo:
            ultimo_cerrado_visible = min(mes_factura, meses_cerrados - 1)
            columnas += (self._cambio_consumo_propio(ultimo_cerrado_visible),)
        if config.usar_historia_casa:
            columnas += self._historia_casa(semana)
        features = np.column_stack(columnas)
        disponibles = np.zeros_like(self._visitadas) if done else ~self._visitadas
        visitas_por_semana = config.visitas_por_semana
        visitas_restantes = 0 if done else visitas_por_semana - self._visitas % visitas_por_semana
        return Observacion(features, disponibles, visitas_restantes)


class PoliticaAzar:
    """Elige uniformemente entre las casas disponibles."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def elegir(self, obs: Observacion) -> int:
        """Sortea una casa entre las disponibles."""
        return int(self._rng.choice(np.flatnonzero(obs.disponibles)))


class PoliticaReglaFija:
    """Prioriza las denuncias, el antecedente positivo y la tasa de hallazgos de la zona."""

    def __init__(self, nombres: tuple[str, ...] = NOMBRES_FEATURES) -> None:
        self._orden: NDArray[np.intp] | None = None
        self._memoria = (
            nombres.index(NOMBRE_FEATURE_MEMORIA) if NOMBRE_FEATURE_MEMORIA in nombres else None
        )
        self._denuncia = NOMBRES_FEATURES.index("denuncia_semana")
        self._antecedente = NOMBRES_FEATURES.index("antecedente_positivo")
        self._tasa_zona = NOMBRES_FEATURES.index("tasa_hallazgos_zona")

    def elegir(self, obs: Observacion) -> int:
        """Elige la casa disponible de mayor puntaje; desempata con un orden fijo."""
        if self._orden is None or self._orden.size != obs.disponibles.size:
            self._orden = np.random.default_rng(0).permutation(obs.disponibles.size)

        candidatas = self._orden[obs.disponibles[self._orden]]
        puntajes = (
            2 * obs.features[candidatas, self._denuncia]
            + obs.features[candidatas, self._antecedente]
            + obs.features[candidatas, self._tasa_zona]
        )
        if self._memoria is not None:
            puntajes -= 2 * obs.features[candidatas, self._memoria]
        return int(candidatas[np.argmax(puntajes)])


class PoliticaOraculo:
    """Prioriza los robos disponibles a partir de la verdad del pueblo.

    Si recibe una función, la llama en cada decisión para seguir la dinámica.
    """

    def __init__(self, verdad: NDArray[np.bool_] | Callable[[], NDArray[np.bool_]]) -> None:
        self._verdad = verdad if callable(verdad) else verdad.copy()

    def elegir(self, obs: Observacion) -> int:
        """Elige un robo disponible, o la primera casa disponible si no queda ninguno."""
        verdad = self._verdad() if callable(self._verdad) else self._verdad
        robos_disponibles = verdad & obs.disponibles
        candidatas = robos_disponibles if robos_disponibles.any() else obs.disponibles
        return int(np.flatnonzero(candidatas)[0])
