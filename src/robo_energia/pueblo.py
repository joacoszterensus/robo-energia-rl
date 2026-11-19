"""Pueblo v0 con consumos sintéticos e inspecciones semanales."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .interfaces import Observacion

NOMBRES_FEATURES = (
    "consumo_facturado_kwh",
    "consumo_facturado_promedio_transformador_kwh",
    "visitada_esta_semana",
    "denuncia_semana",
    "antecedente_positivo",
    "tasa_hallazgos_zona",
)

_MESES_POR_ANIO = 12
_HALLAZGOS_PREVIOS_PRIOR = 1
_VISITAS_PREVIAS_PRIOR = 20


@dataclass(frozen=True, kw_only=True)
class ConfiguracionPueblo:
    """Parámetros del episodio y de la receta de robo."""

    n_transformadores: int = 20
    casas_por_transformador: int = 100
    visitas_por_semana: int = 3
    semanas_por_anio: int = 52
    prevalencia: float = 0.05
    fraccion_facturada: float = 0.65
    descuento_entre_semanas: float = 0.98
    prob_denuncia_con_robo: float = 0.15
    prob_denuncia_sin_robo: float = 0.05

    def __post_init__(self) -> None:
        for nombre in (
            "n_transformadores", "casas_por_transformador", "visitas_por_semana", "semanas_por_anio"
        ):
            valor = getattr(self, nombre)
            if isinstance(valor, (bool, np.bool_)) or not isinstance(valor, (int, np.integer)):
                raise ValueError(f"{nombre} debe ser entero.")
        if min(self.n_transformadores, self.casas_por_transformador, self.semanas_por_anio) < 1:
            raise ValueError("El pueblo y el año deben tener tamaño positivo.")
        if not 1 <= self.visitas_por_semana <= self.n_casas:
            raise ValueError("Las visitas por semana deben estar entre 1 y el número de casas.")
        for nombre in (
            "prevalencia", "fraccion_facturada", "descuento_entre_semanas",
            "prob_denuncia_con_robo", "prob_denuncia_sin_robo",
        ):
            if not 0 <= getattr(self, nombre) <= 1:
                raise ValueError(f"{nombre} debe estar entre 0 y 1.")

    @property
    def n_casas(self) -> int:
        return self.n_transformadores * self.casas_por_transformador

    @property
    def visitas_por_anio(self) -> int:
        return self.visitas_por_semana * self.semanas_por_anio


class Pueblo:
    """Un paso por visita y un episodio por año.

    Las columnas de `features` siguen el orden de `NOMBRES_FEATURES`.
    El calendario reparte las semanas del episodio proporcionalmente entre
    los 12 meses. La factura visible cambia al entrar en un mes nuevo.
    Cada inspección revela si la casa roba. Los robos persisten todo el año
    y la casa vuelve a estar disponible al comenzar la siguiente semana.
    Las denuncias se generan al comenzar cada semana. Los antecedentes y la
    tasa de la zona resumen las inspecciones de las semanas anteriores.
    """

    def __init__(self, **parametros: int | float) -> None:
        self.configuracion = ConfiguracionPueblo(**parametros)
        self._visitas: int | None = None

    def reset(self, seed: int) -> Observacion:
        """Genera el pueblo con la semilla dada y arranca en la primera semana."""
        config = self.configuracion
        rng = np.random.default_rng(seed)
        n_ladrones = round(config.n_casas * config.prevalencia)
        self._verdad = np.zeros(config.n_casas, dtype=bool)
        self._verdad[rng.choice(config.n_casas, size=n_ladrones, replace=False)] = True

        consumo_tipico = rng.lognormal(mean=np.log(250), sigma=0.45, size=config.n_casas)
        meses = np.arange(_MESES_POR_ANIO)[:, None]
        estacionalidad = 1 + 0.18 * np.cos(2 * np.pi * meses / _MESES_POR_ANIO)
        variacion_mensual = rng.lognormal(sigma=0.15, size=(_MESES_POR_ANIO, config.n_casas))
        facturas = consumo_tipico * estacionalidad * variacion_mensual
        facturas[:, self._verdad] *= config.fraccion_facturada
        self._facturas = facturas.astype(np.float32)

        facturas_por_transformador = self._facturas.reshape(
            _MESES_POR_ANIO, config.n_transformadores, config.casas_por_transformador
        )
        self._promedios = np.repeat(
            facturas_por_transformador.mean(axis=2), config.casas_por_transformador, axis=1
        )
        self._visitadas = np.zeros(config.n_casas, dtype=bool)
        self._hallazgos_semana = np.zeros_like(self._visitadas)
        self._antecedentes_positivos = np.zeros_like(self._visitadas)
        self._visitas_por_zona = np.zeros(config.n_transformadores, dtype=np.int64)
        self._hallazgos_por_zona = np.zeros_like(self._visitas_por_zona)
        self._tasas_por_casa = np.full(
            config.n_casas, _HALLAZGOS_PREVIOS_PRIOR / _VISITAS_PREVIAS_PRIOR, dtype=np.float32
        )
        semilla_denuncias = np.random.SeedSequence(seed).spawn(2)[1]
        self._rng_denuncias = np.random.default_rng(semilla_denuncias)
        self._probabilidades_denuncia = np.where(
            self._verdad, config.prob_denuncia_con_robo, config.prob_denuncia_sin_robo
        )
        self._refrescar_denuncias()
        self._visitas = 0
        return self._observacion(0)

    def step(self, casa: int) -> tuple[Observacion, float, float, bool, dict]:
        """Inspecciona una casa disponible y devuelve la transición.

        `info` contiene el hallazgo de la visita, su semana y mes numerados
        desde uno, y la verdad completa para evaluación oracular.
        """
        config = self.configuracion
        if self._visitas is None or self._visitas == config.visitas_por_anio:
            raise RuntimeError("Llamá a reset antes de iniciar un año de inspecciones.")
        if isinstance(casa, (bool, np.bool_)) or not isinstance(casa, (int, np.integer)):
            raise TypeError("La casa debe ser un índice entero.")
        if not 0 <= casa < config.n_casas:
            raise ValueError("La casa está fuera del pueblo.")
        if self._visitadas[casa]:
            raise ValueError("La casa ya fue inspeccionada esta semana.")

        semana = self._visitas // config.visitas_por_semana
        hallazgo = bool(self._verdad[casa])
        recompensa = 1.0 if hallazgo else -0.1
        self._visitadas[casa] = True
        self._hallazgos_semana[casa] = hallazgo
        self._visitas += 1
        fin_semana = self._visitas % config.visitas_por_semana == 0
        done = self._visitas == config.visitas_por_anio
        gamma = config.descuento_entre_semanas if fin_semana else 1.0

        semana_siguiente = semana
        if fin_semana and not done:
            self._actualizar_historial()
            self._refrescar_denuncias()
            semana_siguiente += 1

        info = {
            "casa": int(casa),
            "semana": semana + 1,
            "mes": self._mes(semana) + 1,
            "hallazgo": hallazgo,
            "verdad": self.verdad_oraculo(),
        }
        return self._observacion(semana_siguiente, done), recompensa, gamma, done, info

    def verdad_oraculo(self) -> NDArray[np.bool_]:
        """Devuelve una copia de las etiquetas latentes para el oráculo y la evaluación."""
        if self._visitas is None:
            raise RuntimeError("Llamá a reset para generar la verdad del pueblo.")
        return self._verdad.copy()

    def _mes(self, semana: int) -> int:
        return semana * _MESES_POR_ANIO // self.configuracion.semanas_por_anio

    def _refrescar_denuncias(self) -> None:
        self._denuncias = (
            self._rng_denuncias.random(self.configuracion.n_casas) < self._probabilidades_denuncia
        )

    def _actualizar_historial(self) -> None:
        config = self.configuracion
        forma = (config.n_transformadores, config.casas_por_transformador)
        self._antecedentes_positivos |= self._hallazgos_semana
        self._visitas_por_zona += self._visitadas.reshape(forma).sum(axis=1)
        self._hallazgos_por_zona += self._hallazgos_semana.reshape(forma).sum(axis=1)
        tasas = (
            (self._hallazgos_por_zona + _HALLAZGOS_PREVIOS_PRIOR)
            / (self._visitas_por_zona + _VISITAS_PREVIAS_PRIOR)
        )
        self._tasas_por_casa = np.repeat(tasas.astype(np.float32), config.casas_por_transformador)
        self._visitadas.fill(False)
        self._hallazgos_semana.fill(False)

    def _observacion(self, semana: int, done: bool = False) -> Observacion:
        mes = self._mes(semana)
        features = np.column_stack((
            self._facturas[mes], self._promedios[mes], self._visitadas,
            self._denuncias, self._antecedentes_positivos, self._tasas_por_casa,
        ))
        disponibles = np.zeros_like(self._visitadas) if done else ~self._visitadas
        visitas_por_semana = self.configuracion.visitas_por_semana
        visitas_restantes = 0 if done else visitas_por_semana - self._visitas % visitas_por_semana
        return Observacion(features, disponibles, visitas_restantes)


class PoliticaAzar:
    """Elige uniformemente entre las casas disponibles."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def elegir(self, obs: Observacion) -> int:
        return int(self._rng.choice(np.flatnonzero(obs.disponibles)))


class PoliticaReglaFija:
    """Prioriza las denuncias, el antecedente positivo y la tasa de hallazgos de la zona."""

    def __init__(self) -> None:
        self._orden: NDArray[np.intp] | None = None
        self._denuncia = NOMBRES_FEATURES.index("denuncia_semana")
        self._antecedente = NOMBRES_FEATURES.index("antecedente_positivo")
        self._tasa_zona = NOMBRES_FEATURES.index("tasa_hallazgos_zona")

    def elegir(self, obs: Observacion) -> int:
        if self._orden is None or self._orden.size != obs.disponibles.size:
            self._orden = np.random.default_rng(0).permutation(obs.disponibles.size)

        candidatas = self._orden[obs.disponibles[self._orden]]
        puntajes = (
            2 * obs.features[candidatas, self._denuncia]
            + obs.features[candidatas, self._antecedente]
            + obs.features[candidatas, self._tasa_zona]
        )
        return int(candidatas[np.argmax(puntajes)])


class PoliticaOraculo:
    """Prioriza los robos disponibles a partir de la verdad del pueblo."""

    def __init__(self, verdad: NDArray[np.bool_]) -> None:
        self._verdad = verdad.copy()

    def elegir(self, obs: Observacion) -> int:
        robos_disponibles = self._verdad & obs.disponibles
        candidatas = robos_disponibles if robos_disponibles.any() else obs.disponibles
        return int(np.flatnonzero(candidatas)[0])


def comparar_politicas(semilla: int, **parametros: int | float) -> list[dict]:
    """Evalúa azar, regla fija y oráculo un año cada uno en el mismo pueblo.

    `retorno` aplica el descuento acumulado de las transiciones previas.
    `recompensa_total` suma las recompensas sin descuento.
    `aciertos_pct` es el porcentaje de visitas con hallazgo.
    """
    pueblo = Pueblo(**parametros)
    semilla_azar = np.random.SeedSequence(semilla).spawn(1)[0]
    resultados = []
    for nombre in ("azar", "regla_fija", "oraculo"):
        obs = pueblo.reset(semilla)
        if nombre == "azar":
            politica = PoliticaAzar(np.random.default_rng(semilla_azar))
        elif nombre == "regla_fija":
            politica = PoliticaReglaFija()
        else:
            politica = PoliticaOraculo(pueblo.verdad_oraculo())
        visitas = hallazgos = 0
        casas_visitadas: set[int] = set()
        infractores_visitados: set[int] = set()
        retorno = recompensa_total = 0.0
        descuento = 1.0
        done = False
        while not done:
            obs, recompensa, gamma, done, info = pueblo.step(politica.elegir(obs))
            visitas += 1
            casas_visitadas.add(info["casa"])
            if info["hallazgo"]:
                hallazgos += 1
                infractores_visitados.add(info["casa"])
            recompensa_total += recompensa
            retorno += descuento * recompensa
            descuento *= gamma

        resultados.append({
            "politica": nombre,
            "semilla": semilla,
            "visitas": visitas,
            "hallazgos": hallazgos,
            "casas_distintas": len(casas_visitadas),
            "infractores_distintos": len(infractores_visitados),
            "aciertos_pct": 100 * hallazgos / visitas,
            "retorno": retorno,
            "recompensa_total": recompensa_total,
        })
    return resultados
