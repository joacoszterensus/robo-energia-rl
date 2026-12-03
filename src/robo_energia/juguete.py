"""Pueblo de juguete de 50 casas para validar los métodos offline.

La mejor política con la información observable es conocida: visitar casas con
`senal` encendida que todavía no fueron encontradas. El criterio de
comportamiento que genera el historial prioriza las denuncias, que en el
juguete no dicen nada sobre el robo. Así, imitar el historial (BC) rinde poco y
un método offline que aprende de las recompensas debería acercarse a la
política óptima observable.

Mecanismo
- 50 casas, 3 visitas por semana, 10 semanas por episodio (30 pasos).
- Siempre hay 5 ladrones. Un ladrón encontrado deja de robar para siempre y se
  elige otro ladrón al azar entre las casas nunca encontradas.
- `senal` se enciende con prob. 0,8 en un ladrón y 0,1 en una casa honesta, y
  queda fija mientras la casa no cambie de estado.
- `denuncia` se sortea cada semana con prob. 0,3 en todas las casas.
- `inspeccionada_limpia` queda en 1 si la casa se inspeccionó sin hallazgo.
  Sin esta memoria el estado es ambiguo: una política determinista vuelve
  cada semana a las mismas casas honestas con señal (ver bitácora).
- Recompensa simple: +1 por robo encontrado, −0,1 por visita vacía.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .pueblo import Observacion, Transicion

NOMBRES_FEATURES_JUGUETE = (
    "senal", "denuncia", "visitada_esta_semana", "ya_encontrada", "inspeccionada_limpia"
)
_SENAL, _DENUNCIA, _VISITADA, _ENCONTRADA, _LIMPIA = range(len(NOMBRES_FEATURES_JUGUETE))


@dataclass(frozen=True, kw_only=True)
class ConfiguracionJuguete:
    """Tamaño del pueblo de juguete y probabilidades de señal y denuncia."""

    n_casas: int = 50
    n_ladrones: int = 5
    visitas_por_semana: int = 3
    semanas: int = 10
    prob_senal_ladron: float = 0.8
    prob_senal_honesta: float = 0.1
    prob_denuncia: float = 0.3
    descuento_entre_semanas: float = 0.98

    def __post_init__(self) -> None:
        if not 0 < self.n_ladrones < self.n_casas:
            raise ValueError("Tiene que haber entre 1 y n_casas - 1 ladrones.")
        if not 1 <= self.visitas_por_semana <= self.n_casas:
            raise ValueError("Las visitas por semana deben estar entre 1 y n_casas.")
        if self.semanas < 1:
            raise ValueError("El episodio necesita al menos una semana.")

    @property
    def pasos(self) -> int:
        """Visitas (pasos) que dura un episodio."""
        return self.visitas_por_semana * self.semanas


class PuebloJuguete:
    """Implementa el contrato contrato de ambiente de `pueblo.py` (`reset` y `step`)."""

    nombres_features = NOMBRES_FEATURES_JUGUETE

    def __init__(self, **parametros: Any) -> None:
        self.configuracion = ConfiguracionJuguete(**parametros)
        self._paso: int | None = None

    def reset(self, seed: int) -> Observacion:
        """Empieza un episodio: sortea ladrones, señales y denuncias."""
        c = self.configuracion
        self._rng = np.random.default_rng(seed)
        self._ladron = np.zeros(c.n_casas, dtype=bool)
        self._ladron[self._rng.choice(c.n_casas, size=c.n_ladrones, replace=False)] = True
        self._encontrada = np.zeros(c.n_casas, dtype=bool)
        self._limpia = np.zeros(c.n_casas, dtype=bool)
        self._senal = np.zeros(c.n_casas, dtype=bool)
        self._sortear_senal(np.arange(c.n_casas))
        self._visitada = np.zeros(c.n_casas, dtype=bool)
        self._sortear_denuncias()
        self._paso = 0
        return self._observacion(done=False)

    def step(self, casa: int) -> tuple[Observacion, float, float, bool, dict[str, Any]]:
        """Inspecciona una casa y devuelve `(obs, recompensa, gamma, done, info)`."""
        c = self.configuracion
        if self._paso is None or self._paso >= c.pasos:
            raise RuntimeError("Llamá a reset antes de iniciar un episodio.")
        casa = int(casa)
        if not 0 <= casa < c.n_casas:
            raise ValueError("La casa está fuera del pueblo.")
        if self._visitada[casa]:
            raise ValueError("La casa ya fue inspeccionada esta semana.")

        hallazgo = bool(self._ladron[casa])
        self._visitada[casa] = True
        if hallazgo:
            self._ladron[casa] = False
            self._encontrada[casa] = True
            self._senal[casa] = False
            candidatas = np.flatnonzero(~self._ladron & ~self._encontrada)
            nueva = int(self._rng.choice(candidatas))
            self._ladron[nueva] = True
            self._sortear_senal(np.array([nueva]))
        else:
            self._limpia[casa] = True

        self._paso += 1
        fin_semana = self._paso % c.visitas_por_semana == 0
        done = self._paso == c.pasos
        if fin_semana and not done:
            self._visitada.fill(False)
            self._sortear_denuncias()
        gamma = c.descuento_entre_semanas if fin_semana else 1.0
        info = {"casa": casa, "hallazgo": hallazgo, "verdad": self._ladron.copy()}
        return self._observacion(done), (1.0 if hallazgo else -0.1), gamma, done, info

    def verdad_oraculo(self) -> NDArray[np.bool_]:
        """Copia de quién roba hoy, para el oráculo."""
        return self._ladron.copy()

    def _sortear_senal(self, casas: NDArray[np.intp]) -> None:
        """Sortea la señal de las casas dadas: más probable si la casa roba."""
        c = self.configuracion
        prob = np.where(self._ladron[casas], c.prob_senal_ladron, c.prob_senal_honesta)
        self._senal[casas] = self._rng.random(casas.size) < prob

    def _sortear_denuncias(self) -> None:
        """Sortea las denuncias de la semana, iguales para ladrones y honestas."""
        c = self.configuracion
        self._denuncia = self._rng.random(c.n_casas) < c.prob_denuncia

    def _observacion(self, done: bool) -> Observacion:
        """Arma lo que ve el inspector antes de la próxima visita."""
        c = self.configuracion
        features = np.column_stack(
            (self._senal, self._denuncia, self._visitada, self._encontrada, self._limpia)
        ).astype(np.float32)
        disponibles = np.zeros(c.n_casas, dtype=bool) if done else ~self._visitada
        restantes = 0 if done else c.visitas_por_semana - self._paso % c.visitas_por_semana
        return Observacion(features, disponibles, restantes)


class PoliticaComportamientoJuguete:
    """Criterio que genera el historial: denuncias primero, con ε de visitas al azar.

    Con prob. 1 − ε elige el máximo de `denuncia + 0,2·senal + U(0, 0,5)`
    entre las disponibles; con prob. ε elige una disponible al azar.
    `ultima_prob` guarda la probabilidad de la última acción elegida.
    """

    def __init__(self, epsilon: float, rng: np.random.Generator) -> None:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon debe estar entre 0 y 1.")
        self.epsilon = epsilon
        self._rng = rng
        self.ultima_prob: float | None = None

    def elegir(self, obs: Observacion) -> int:
        """Sortea una casa del criterio y guarda su probabilidad en `ultima_prob`."""
        candidatas = np.flatnonzero(obs.disponibles)
        f = obs.features[candidatas]
        puntaje = f[:, _DENUNCIA] + 0.2 * f[:, _SENAL] + self._rng.uniform(0, 0.5, candidatas.size)
        favorita = int(candidatas[np.argmax(puntaje)])
        azar = self._rng.random() < self.epsilon
        casa = int(self._rng.choice(candidatas)) if azar else favorita
        uniforme = self.epsilon / candidatas.size
        self.ultima_prob = uniforme + (1 - self.epsilon) * (casa == favorita)
        return casa


class PoliticaOptimaObservable:
    """Visita casas con señal nunca inspeccionadas; desempata al azar."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def elegir(self, obs: Observacion) -> int:
        """Elige la casa disponible con señal que nunca se inspeccionó."""
        f = obs.features
        puntaje = (
            2 * f[:, _SENAL] - f[:, _ENCONTRADA] - f[:, _LIMPIA]
            + self._rng.uniform(0, 0.1, len(f))
        )
        puntaje[~obs.disponibles] = -np.inf
        return int(np.argmax(puntaje))


class PoliticaOraculoJuguete:
    """Lee la verdad actual del ambiente antes de cada visita."""

    def __init__(self, ambiente: PuebloJuguete) -> None:
        self._ambiente = ambiente

    def elegir(self, obs: Observacion) -> int:
        """Elige un ladrón disponible, o la primera casa disponible si no queda ninguno."""
        candidatas = self._ambiente.verdad_oraculo() & obs.disponibles
        if not candidatas.any():
            candidatas = obs.disponibles
        return int(np.flatnonzero(candidatas)[0])


def generar_historial(
    n_episodios: int, epsilon: float, semilla: int, **parametros: Any
) -> list[Transicion]:
    """Corre el criterio de comportamiento y devuelve las transiciones offline."""
    ambiente = PuebloJuguete(**parametros)
    semillas = np.random.SeedSequence(semilla).spawn(n_episodios + 1)
    politica = PoliticaComportamientoJuguete(epsilon, np.random.default_rng(semillas[-1]))
    transiciones = []
    for episodio in range(n_episodios):
        obs = ambiente.reset(int(semillas[episodio].generate_state(1)[0]))
        done = False
        while not done:
            accion = politica.elegir(obs)
            siguiente, r, gamma, done, _ = ambiente.step(accion)
            transiciones.append(
                Transicion(obs, accion, r, None, gamma, siguiente, done, politica.ultima_prob)
            )
            obs = siguiente
    return transiciones
