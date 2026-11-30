"""Features crudas de las casas elegidas y disponibles en cada visita."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .evaluacion import FabricaPolitica
from .interfaces import Observacion, Politica
from .pueblo import Pueblo

_FACTURA = "consumo_facturado_kwh"
_FACTURA_ZONA = "consumo_facturado_promedio_transformador_kwh"
_MEMORIA = "inspeccion_sin_hallazgo_reciente"
_BALANCE = "balance_transformador_kwh"


def _features_derivadas(columnas: dict) -> dict:
    derivadas = {}
    if _FACTURA in columnas and _FACTURA_ZONA in columnas:
        zona = columnas[_FACTURA_ZONA]
        derivadas["factura_relativa_zona"] = np.divide(
            columnas[_FACTURA], zona, out=np.full(zona.shape, np.nan), where=zona > 0,
        )
    if "denuncia_semana" in columnas:
        derivadas["denuncia"] = columnas["denuncia_semana"] > 0
    if "antecedente_positivo" in columnas:
        derivadas["antecedente"] = columnas["antecedente_positivo"] > 0
        if _MEMORIA in columnas:
            derivadas["memoria_sin_antecedente"] = (
                (columnas[_MEMORIA] > 0.5) & (columnas["antecedente_positivo"] == 0)
            )
    if _BALANCE in columnas:
        disponible = columnas.get("balance_disponible", True)
        derivadas["balance"] = np.where(disponible, columnas[_BALANCE], np.nan)
    return derivadas


def _media_disponible(columna: np.ndarray, disponibles: np.ndarray) -> float:
    valores = columna[disponibles & np.isfinite(columna)]
    return float(valores.mean(dtype=np.float64)) if valores.size else np.nan


class PoliticaConRegistro:
    """Delega la elección y guarda la observación cruda de cada visita de un episodio."""

    def __init__(self, politica: Politica, nombres_features: Sequence[str]) -> None:
        self._politica = politica
        self._nombres_features = tuple(nombres_features)
        self._visitas_por_casa: Counter[int] = Counter()
        self.visitas: list[dict] = []

    def elegir(self, obs: Observacion) -> int:
        accion = self._politica.elegir(obs)
        casa = int(accion)
        anteriores = self._visitas_por_casa[casa]
        columnas = dict(zip(self._nombres_features, obs.features.T, strict=True))
        columnas.update(_features_derivadas(columnas))
        self.visitas.append({
            "paso": len(self.visitas),
            "casa": casa,
            "revisita": anteriores > 0,
            "visitas_previas": anteriores,
            **{nombre: valores[casa].item() for nombre, valores in columnas.items()},
            **{
                f"poblacion_{nombre}": _media_disponible(valores, obs.disponibles)
                for nombre, valores in columnas.items()
            },
        })
        self._visitas_por_casa[casa] += 1
        return accion


def evaluar_comportamiento(
    crear_pueblo: Callable[[], Pueblo],
    semillas_pueblo: Sequence[int],
    politicas: Mapping[str, FabricaPolitica],
    semilla_modelo: int | None = None,
) -> list[dict]:
    """Corre un episodio por política y pueblo, y devuelve una fila por visita.

    Además de las features, cada fila guarda la semana, el hallazgo, la recompensa económica y el cobro
    de esa visita, para poder acumular el resultado neto semana a semana.
    """
    pueblo = crear_pueblo()
    filas = []
    for nombre, fabrica in politicas.items():
        for semilla in semillas_pueblo:
            semilla = int(semilla)
            obs = pueblo.reset(semilla)
            politica = PoliticaConRegistro(fabrica(pueblo, semilla), pueblo.nombres_features)
            terminado = False
            while not terminado:
                casa = politica.elegir(obs)
                obs, _, _, terminado, info = pueblo.step(casa)
                visita = politica.visitas[-1]
                visita["hallazgo"] = bool(info["hallazgo"])
                visita["semana"] = int(info["semana"])
                # Sin balance el pueblo no calcula la recompensa económica: quedan en NaN.
                visita["r_economica"] = float(info.get("r_economica", np.nan))
                visita["cobro_kwh"] = float(info.get("cobro_kwh", np.nan))
            etiqueta = {"politica": nombre, "semilla_modelo": semilla_modelo, "semilla_pueblo": semilla}
            filas.extend({**etiqueta, **visita} for visita in politica.visitas)
    return filas


def neto_semanal(visitas) -> "pd.DataFrame":
    """Resultado neto acumulado por semana: media entre pueblos de cada semilla y después entre semillas.

    `visitas` es la tabla que devuelve `evaluar_comportamiento` (como DataFrame).
    """
    import pandas as pd

    datos = visitas.copy()
    datos["semilla_modelo"] = datos["semilla_modelo"].astype("Int64").fillna(-1)
    claves = ["politica", "semilla_modelo", "semilla_pueblo"]
    por_semana = datos.groupby(claves + ["semana"], sort=False)["r_economica"].sum().reset_index()
    por_semana["neto_acumulado"] = por_semana.groupby(claves, sort=False)["r_economica"].cumsum()
    por_semilla = por_semana.groupby(["politica", "semilla_modelo", "semana"], sort=False)["neto_acumulado"].mean()
    resumen = por_semilla.groupby(["politica", "semana"], sort=False).agg(["mean", "std", "count"]).reset_index()
    resumen.columns = ["politica", "semana", "neto_acumulado_ars_media", "neto_acumulado_ars_desvio_semillas", "n_semillas"]
    resumen["neto_acumulado_ars_desvio_semillas"] = resumen["neto_acumulado_ars_desvio_semillas"].fillna(0.0)
    return resumen
