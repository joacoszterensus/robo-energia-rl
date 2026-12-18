"""Motivos contrastivos para un ranking semanal de inspecciones."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .metodos.clasificador import PoliticaTopK

REFERENCIA = 50
SIN_MOTIVO = "Puntaje alto sin un motivo dominante"
GRUPOS = {
    "denuncias": ("denuncia_semana", "denuncias_4_semanas", "denuncias_12_semanas"),
    "factura": ("consumo_facturado_kwh", "consumo_facturado_promedio_transformador_kwh"),
    "balance": ("balance_transformador_kwh", "balance_disponible"),
    "caida_consumo": ("cambio_consumo_propio",),
    "zona": ("tasa_hallazgos_zona",),
    "historia_inspecciones": (
        "antecedente_positivo", "anios_desde_hallazgo", "inspecciones_previas",
        "inspeccion_sin_hallazgo_reciente",
    ),
}


class Puntuador(Protocol):
    def puntajes(self, features: NDArray) -> NDArray: ...


@dataclass(frozen=True)
class MotivoVisita:
    casa: int
    puntaje: float
    motivo: str = SIN_MOTIVO
    grupo_principal: str = ""
    contribucion: float = 0.0
    sale_del_top_k: bool = False
    puestos_que_cae: int = 0
    # Control de la fidelidad: el grupo que menos aporta entre los que cambian (sin el principal).
    grupo_control: str = ""
    sale_del_top_k_control: bool = False


def _numero(valor: float, decimales: int = 2, *, signo: bool = False) -> str:
    formato = f"{'+' if signo else ''}.{decimales}f"
    return format(valor, formato).replace(".", ",")


def _conteo(valor: float) -> str:
    return _numero(valor, 0 if valor == int(valor) else 1)


def _inspecciones(valor: float) -> str:
    return "8 o más" if valor == 8 else _conteo(valor)


def _factura_relativa(factura: float, promedio: float) -> str:
    if promedio <= 0:
        return "sin promedio disponible"
    return f"{_numero(factura / promedio)} del promedio de su transformador"


def _balance(kwh: float, disponible: float) -> str:
    if disponible == 0:
        return "sin balance disponible"
    texto = f"{_numero(kwh, 0, signo=kwh > 0)} kWh"
    return f"{texto} sin explicar" if kwh > 0 else texto


def _denuncias(casa: dict, referencia: dict, valores: dict) -> str:
    partes = []
    semana, cuatro, doce = GRUPOS["denuncias"]
    mostrados = set()
    if semana in casa and casa[semana] != referencia[semana]:
        actual = "Denuncia" if casa[semana] else "Sin denuncia"
        partes.append(f"{actual} esta semana ({np.count_nonzero(valores[semana])} de las "
                      f"{len(valores[semana])} siguientes con denuncia)")
        mostrados.add((casa[semana], referencia[semana]))
    for nombre, semanas in ((cuatro, 4), (doce, 12)):
        if nombre not in casa:
            continue
        cuentas = (casa[nombre], referencia[nombre])
        if cuentas[0] != cuentas[1] and cuentas not in mostrados:
            partes.append(f"Denuncias en {semanas} semanas: {_conteo(casa[nombre])} "
                          f"(mediana de las siguientes: {_conteo(referencia[nombre])})")
            mostrados.add(cuentas)
    return ". ".join(partes)


def _historia(casa: dict, referencia: dict, valores: dict) -> str:
    partes = []
    antecedente, anios, previas, memoria = GRUPOS["historia_inspecciones"]
    if antecedente in casa and casa[antecedente] != referencia[antecedente]:
        actual = "Con" if casa[antecedente] else "Sin"
        partes.append(f"{actual} hallazgo previo ({np.count_nonzero(valores[antecedente])} de las "
                      f"{len(valores[antecedente])} siguientes con hallazgo previo)")
    if anios in casa and casa[anios] != referencia[anios]:
        edad = f"hace {_numero(casa[anios])} años" if casa[anios] < 1 else "hace un año o más"
        actual = f"Último hallazgo {edad}" if casa.get(antecedente, 1) else "Sin hallazgo previo"
        base = ("hace un año o más, o sin hallazgo" if referencia[anios] >= 1
                else f"hace {_numero(referencia[anios])} años")
        if not partes or casa.get(antecedente, 1):
            partes.append(f"{actual} (mediana de las siguientes: {base})")
    if previas in casa and casa[previas] != referencia[previas]:
        partes.append(f"Inspecciones previas: {_inspecciones(casa[previas])} "
                      f"(mediana de las siguientes: {_inspecciones(referencia[previas])})")
    if memoria in casa and casa[memoria] != referencia[memoria]:
        con_memoria = np.count_nonzero(valores[memoria])
        actual = "Con" if casa[memoria] else "Sin"
        if casa[memoria] and referencia[memoria]:
            reciente = "más" if casa[memoria] > referencia[memoria] else "menos"
            partes.append(f"Inspección sin hallazgo {reciente} reciente que la mediana de las siguientes")
        else:
            partes.append(f"{actual} inspección reciente sin hallazgo "
                          f"({con_memoria} de las {len(valores[memoria])} siguientes con una)")
    return ". ".join(partes)


def _texto(grupo: str, casa: dict, referencia: dict, valores: dict) -> str:
    nombres = GRUPOS[grupo]
    if grupo == "denuncias":
        return _denuncias(casa, referencia, valores)
    if grupo == "factura":
        actual = _factura_relativa(*(casa[nombre] for nombre in nombres))
        base = _factura_relativa(*(referencia[nombre] for nombre in nombres))
        if actual == base:
            factura, promedio = nombres
            actual = f"{_numero(casa[factura], 1)} kWh sobre {_numero(casa[promedio], 1)} kWh de promedio"
            base = f"{_numero(referencia[factura], 1)} kWh sobre {_numero(referencia[promedio], 1)} kWh de promedio"
        return f"Factura: {actual} (las siguientes: {base})"
    if grupo == "balance":
        saldo, disponible = nombres
        actual = _balance(casa[saldo], casa.get(disponible, 1))
        base = _balance(referencia[saldo], referencia.get(disponible, 1))
        if disponible in valores:
            faltan = np.count_nonzero(valores[disponible] == 0)
            if 0 < faltan < len(valores[disponible]):
                base += f", {faltan} de {len(valores[disponible])} sin balance"
        return f"Balance del transformador: {actual} (las siguientes: {base})"
    if grupo == "caida_consumo":
        actual = casa[nombres[0]]
        movimiento = "cayó a" if actual < 1 else "subió a" if actual > 1 else "se mantuvo en"
        return (f"Su consumo {movimiento} {_numero(actual)} de su promedio "
                f"(las siguientes: {_numero(referencia[nombres[0]])})")
    if grupo == "zona":
        actual = _numero(100 * casa[nombres[0]])
        base = _numero(100 * referencia[nombres[0]])
        return f"Tasa de hallazgos en su zona: {actual} % (las siguientes: {base} %)"
    return _historia(casa, referencia, valores)


def explicar_semana(
    puntuador: Puntuador, features: NDArray, nombres: Sequence[str], disponibles: NDArray, k: int,
    *, n_referencia: int = REFERENCIA, postergadas: NDArray | None = None, puntajes_reales: NDArray | None = None,
) -> list[MotivoVisita]:
    """Explica las elegidas contra hasta N candidatas que siguen al top-k.

    Desempata por índice. Las postergadas se ordenan detrás de las demás y solo
    entran al top-k si queda lugar. La fidelidad vuelve a ubicar cada casa con su
    puntaje neutralizado, manteniendo fijos el resto del ranking y la elegibilidad.
    Si ya se puntuó el pueblo completo, `puntajes_reales` los trae por índice de casa.
    """
    if k < 1 or n_referencia < 1:
        raise ValueError("La cantidad de visitas y de candidatas de referencia debe ser positiva.")
    candidatas = np.flatnonzero(disponibles)
    if not candidatas.size:
        return []
    crudas = features[candidatas]
    if not np.issubdtype(crudas.dtype, np.floating):
        crudas = crudas.astype(np.float64)
    puntajes = np.asarray(puntuador.puntajes(crudas)) if puntajes_reales is None else puntajes_reales[candidatas]
    prioridad = np.zeros(len(candidatas), dtype=bool) if postergadas is None else postergadas[candidatas]
    ranking = np.lexsort((candidatas, -puntajes, prioridad))
    elegidas, referencia = ranking[:k], ranking[k:k + n_referencia]
    indices = {nombre: i for i, nombre in enumerate(nombres)}
    grupos = [
        (grupo, [indices[nombre] for nombre in columnas if nombre in indices])
        for grupo, columnas in GRUPOS.items()
        if columnas[0] in indices and (grupo != "factura" or columnas[1] in indices)
    ]
    if not referencia.size or not grupos:
        return [MotivoVisita(int(candidatas[i]), float(puntajes[i])) for i in elegidas]

    mediana = np.median(crudas[referencia], axis=0)
    filas_elegidas = crudas[elegidas]
    contrafactuales = np.repeat(filas_elegidas, len(grupos), axis=0)
    cambia = np.empty((len(elegidas), len(grupos)), dtype=bool)
    for g, (_, columnas) in enumerate(grupos):
        contrafactuales[g::len(grupos), columnas] = mediana[columnas]
        cambia[:, g] = (filas_elegidas[:, columnas] != mediana[columnas]).any(axis=1)
    nuevos = np.asarray(puntuador.puntajes(contrafactuales)).reshape(cambia.shape)
    contribuciones = np.where(cambia, puntajes[elegidas, None] - nuevos, 0.0)
    valores_ref = dict(zip(nombres, crudas[referencia].T, strict=True))
    valores_mediana = dict(zip(nombres, mediana, strict=True))
    visitas = []
    for puesto, i in enumerate(elegidas, start=1):
        aportes = contribuciones[puesto - 1]
        positivos = [g for g in np.argsort(-aportes, kind="stable") if aportes[g] > 0][:2]
        visita = MotivoVisita(int(candidatas[i]), float(puntajes[i]))
        if positivos:
            principal = positivos[0]

            def puesto_sin(g: int) -> int:
                ajustado = nuevos[puesto - 1, g]
                por_puntaje = (puntajes > ajustado) | ((puntajes == ajustado) & (candidatas < candidatas[i]))
                adelante = (prioridad < prioridad[i]) | ((prioridad == prioridad[i]) & por_puntaje)
                adelante[i] = False
                return int(adelante.sum()) + 1

            nuevo_puesto = puesto_sin(principal)
            otros = [g for g in np.flatnonzero(cambia[puesto - 1]) if g != principal]
            control, sale_control = "", False
            if otros:
                g_control = min(otros, key=lambda g: (abs(aportes[g]), g))
                control, sale_control = grupos[g_control][0], puesto_sin(g_control) > k
            valores_casa = dict(zip(nombres, crudas[i], strict=True))
            motivo = ". ".join(_texto(grupos[g][0], valores_casa, valores_mediana, valores_ref) for g in positivos)
            visita = MotivoVisita(
                visita.casa, visita.puntaje, motivo, grupos[principal][0], float(aportes[principal]),
                nuevo_puesto > k, nuevo_puesto - puesto, control, sale_control,
            )
        visitas.append(visita)
    return visitas


def cargar_politica(ruta: Path, variante: str | None, nombres: Sequence[str]) -> "PoliticaTopK":
    """Abre una política guardada sola o en el diccionario de entrenamiento."""
    import joblib

    from .metodos.clasificador import PoliticaTopK

    politica = joblib.load(ruta)
    if isinstance(politica, dict):
        clave = variante or "prob"
        if clave not in politica:
            raise ValueError(f"Variante {clave!r} desconocida. Opciones: {', '.join(politica)}.")
        politica = politica[clave]
    if not isinstance(politica, PoliticaTopK):
        raise ValueError("El archivo debe contener una PoliticaTopK.")
    if politica.soporte is not None or politica.umbral_inspeccion is not None:
        raise ValueError("Elegí una variante top-k sin soporte del criterio ni umbral de inspección.")
    nombres_modelo = getattr(politica.normalizador, "nombres", None)
    cantidad = getattr(politica.clasificador, "n_features_in_", len(nombres))
    if cantidad != len(nombres) or (nombres_modelo is not None and tuple(nombres_modelo) != tuple(nombres)):
        raise ValueError("Las features del modelo no coinciden con las de la foto semanal.")
    return politica


def postergadas_por_memoria(politica: "PoliticaTopK", features: NDArray) -> NDArray | None:
    indice = politica.indice_memoria
    if indice is None or indice in politica.indices_ocultos:
        return None
    return features[:, indice] > 0
