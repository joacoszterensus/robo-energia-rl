"""Propensiones y OPE por decisión sobre los estados que dejó el historial.

La aproximación de bandido estima el hallazgo inmediato al cambiar la acción
en esas fotos. Ignora cómo cambiarían las fotos y las visitas siguientes.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize


def softmax_disponibles(puntajes: NDArray, disponibles: NDArray, temperatura: float = 1.0) -> NDArray:
    """Distribución por casa. Con T = 0 elige el máximo, con desempate por índice."""
    if not np.isfinite(temperatura) or temperatura < 0:
        raise ValueError("La temperatura debe ser finita y mayor o igual que cero.")
    if not np.all(disponibles.any(axis=-1)):
        raise ValueError("Tiene que haber alguna casa disponible en cada decisión.")
    elegibles = np.where(disponibles, puntajes, -np.inf)
    if temperatura == 0:
        maximo = elegibles.argmax(axis=-1, keepdims=True)
        prob = np.zeros(elegibles.shape)
        np.put_along_axis(prob, maximo, 1.0, axis=-1)
        return prob
    pesos = np.exp((elegibles - elegibles.max(axis=-1, keepdims=True)) / temperatura)
    return pesos / pesos.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class LogitCondicional:
    """Mezcla el softmax de un puntaje lineal con una fracción ε de uniforme."""

    coeficientes: NDArray
    epsilon: float

    def probabilidades(self, features: NDArray, disponibles: NDArray) -> NDArray:
        suave = softmax_disponibles(features @ self.coeficientes, disponibles)
        uniforme = disponibles / disponibles.sum(axis=-1, keepdims=True)
        return (1 - self.epsilon) * suave + self.epsilon * uniforme

    @classmethod
    def ajustar(
        cls, fotos: NDArray, acciones: NDArray, *, epsilon: float | None = 0.0,
        columnas: tuple[int, ...] | None = None,
    ) -> "LogitCondicional":
        """Máxima verosimilitud sobre elecciones sucesivas sin reposición.

        `fotos` tiene forma [semanas, casas, features] y `acciones` [semanas, visitas].
        La foto queda fija en la semana y cada acción sale del conjunto elegible.
        Con `epsilon=None` también se ajusta la fracción uniforme. Conviene llevar
        las columnas a escalas comparables antes de ajustar.
        """
        if fotos.ndim != 3 or acciones.ndim != 2 or len(fotos) != len(acciones) or not acciones.size:
            raise ValueError("Las fotos y acciones deben compartir el eje de semanas y tener visitas.")
        n_casas, n_features = fotos.shape[1:]
        if (
            not np.issubdtype(acciones.dtype, np.integer)
            or np.any(acciones < 0)
            or np.any(acciones >= n_casas)
            or np.any(np.diff(np.sort(acciones, axis=1), axis=1) == 0)
        ):
            raise ValueError("Las acciones de cada semana deben ser índices de casas distintos.")
        if epsilon is not None and not 0 <= epsilon <= 1:
            raise ValueError("Epsilon debe estar entre 0 y 1.")
        if epsilon == 1:
            return cls(np.zeros(n_features), 1.0)
        columnas = tuple(range(n_features)) if columnas is None else columnas
        n_coef = len(columnas)
        ajustar_epsilon = epsilon is None

        def objetivo(parametros: NDArray) -> tuple[float, NDArray]:
            epsilon_actual = float(parametros[-1]) if ajustar_epsilon else epsilon
            coef = np.zeros(n_features)
            coef[list(columnas)] = parametros[:n_coef]
            perdida = 0.0
            gradiente = np.zeros(n_features)
            gradiente_epsilon = 0.0
            # Los bloques acotan el espacio de trabajo aun con miles de casas por semana.
            for inicio in range(0, len(fotos), 128):
                bloque = fotos[inicio:inicio + 128]
                elegidas = acciones[inicio:inicio + 128]
                matriz = bloque.reshape(-1, n_features)
                puntaje = (matriz @ coef).reshape(bloque.shape[:2])
                filas = np.arange(len(bloque))
                residual = np.zeros_like(puntaje)
                for visita, accion in enumerate(elegidas.T):
                    centrado = puntaje - puntaje.max(axis=1, keepdims=True)
                    pesos = np.exp(centrado)
                    suma = pesos.sum(axis=1)
                    log_suave = centrado[filas, accion] - np.log(suma)
                    responsabilidad = 1.0
                    log_propension = log_suave
                    if epsilon_actual:
                        log_uniforme = -np.log(n_casas - visita)
                        log_parte_suave = np.log1p(-epsilon_actual) + log_suave
                        log_propension = np.logaddexp(log_parte_suave, np.log(epsilon_actual) + log_uniforme)
                        responsabilidad = np.exp(log_parte_suave - log_propension)
                        if ajustar_epsilon:
                            gradiente_epsilon += np.sum(
                                np.exp(log_suave - log_propension) - np.exp(log_uniforme - log_propension)
                            )
                    perdida -= log_propension.sum()
                    residual += pesos * (responsabilidad / suma)[:, None]
                    residual[filas, accion] -= responsabilidad
                    puntaje[filas, accion] = -np.inf
                gradiente += matriz.T @ residual.ravel()
            derivadas = gradiente[list(columnas)]
            if ajustar_epsilon:
                derivadas = np.append(derivadas, gradiente_epsilon)
            return perdida / acciones.size, derivadas / acciones.size

        inicial = np.zeros(n_coef + int(ajustar_epsilon))
        cotas = [(None, None)] * n_coef
        if ajustar_epsilon:
            # Evita evaluar log(0) en los bordes y permite estimar ε prácticamente nulo.
            inicial[-1] = 0.05
            cotas.append((1e-8, 1 - 1e-8))
        ajuste = minimize(
            objetivo, inicial, jac=True, method="L-BFGS-B", bounds=cotas,
            options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-7},
        )
        if not ajuste.success:
            raise RuntimeError(f"No convergió el logit condicional: {ajuste.message}")
        coef = np.zeros(n_features)
        coef[list(columnas)] = ajuste.x[:n_coef]
        return cls(coef, float(ajuste.x[-1]) if ajustar_epsilon else float(epsilon))


@dataclass(frozen=True)
class DecisionesOPE:
    """Contribuciones por decisión para resumir sin perder la unidad de análisis."""

    cobertura: NDArray
    pesos: NDArray
    ips: NDArray
    dr: NDArray


def estimar_decisiones(
    objetivo: NDArray, propension: NDArray, acciones: NDArray, hallazgos: NDArray, resultado: NDArray,
    *, umbral: float, truncar: float = np.inf,
) -> DecisionesOPE:
    """Cobertura, IPS y DR por visita, con aciertos y probabilidades en escala 0–1.

    Recorta el cociente π(a|s)/μ(a|s) desde arriba. La cobertura suma la masa
    objetivo de las casas con μ estrictamente mayor que el umbral.
    """
    if not 0 <= umbral < 1 or not truncar > 0:
        raise ValueError("El umbral debe estar en [0, 1) y el truncamiento debe ser positivo.")
    indices = np.asarray(acciones)[..., None]
    mu = np.take_along_axis(propension, indices, axis=-1)[..., 0]
    if not np.all(np.isfinite(mu) & (mu > 0)):
        raise ValueError("La propensión de la casa elegida debe ser finita y positiva.")
    pi = np.take_along_axis(objetivo, indices, axis=-1)[..., 0]
    pesos = np.minimum(pi / mu, truncar)
    q_elegida = np.take_along_axis(resultado, indices, axis=-1)[..., 0]
    return DecisionesOPE(
        cobertura=np.sum(objetivo * (propension > umbral), axis=-1),
        pesos=pesos,
        ips=pesos * hallazgos,
        dr=np.sum(objetivo * resultado, axis=-1) + pesos * (hallazgos - q_elegida),
    )
