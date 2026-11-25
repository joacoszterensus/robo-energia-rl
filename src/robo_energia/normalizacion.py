"""Normalización por feature de las observaciones (#15).

Sin normalizar, las redes no aprenden en el pueblo grande: los kWh están en
cientos o miles y las demás features en [0, 1]. La transformación es afín por
feature, `y = (g(x) − centro) / escala`, con `g = log1p` para `log_z` y la
identidad para `z`; para `identidad` el centro es 0 y la escala 1. Las
estadísticas se calculan solo con las fotos del split de entrenamiento.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .datos import DatasetEntrenamiento, Lote
from .interfaces import Observacion, Politica

TIPOS = ("identidad", "z", "log_z")
TIPOS_PUEBLO: dict[str, str] = {
    "consumo_facturado_kwh": "log_z",
    "consumo_facturado_promedio_transformador_kwh": "log_z",
    "visitada_esta_semana": "identidad",  # en las fotos vale siempre 0 (desvío 0)
    "denuncia_semana": "identidad",
    "antecedente_positivo": "identidad",
    "tasa_hallazgos_zona": "z",
    "balance_transformador_kwh": "z",
    "balance_disponible": "identidad",
    "inspeccion_sin_hallazgo_reciente": "identidad",
}
_DESVIO_MINIMO = 1e-8


@dataclass(frozen=True)
class Normalizador:
    nombres: tuple[str, ...]
    tipos: tuple[str, ...]
    centro: tuple[float, ...]
    escala: tuple[float, ...]

    @classmethod
    def ajustar(
        cls, matriz: NDArray, nombres: Sequence[str], tipos: Mapping[str, str]
    ) -> "Normalizador":
        """Media y desvío (float64) de g(x) por columna; identidad ⇒ (0, 1); desvío < 1e-8 ⇒ escala 1.

        Error si falta el tipo de alguna feature, si sobra alguno o si es desconocido,
        y si hay valores < −1 en una columna `log_z` (log1p indefinido).
        """
        nombres = tuple(nombres)
        if set(tipos) != set(nombres):
            faltan, sobran = set(nombres) - set(tipos), set(tipos) - set(nombres)
            raise ValueError(f"Los tipos de normalización no coinciden con las features (faltan {sorted(faltan)}, sobran {sorted(sobran)}).")
        desconocidos = {t for t in tipos.values() if t not in TIPOS}
        if desconocidos:
            raise ValueError(f"Tipo de normalización desconocido: {sorted(desconocidos)}; opciones: {TIPOS}.")
        matriz = np.asarray(matriz)
        if matriz.ndim != 2 or matriz.shape[1] != len(nombres):
            raise ValueError("La matriz debe tener shape [filas, n_features].")

        lista_tipos, centro, escala = [], [], []
        for j, nombre in enumerate(nombres):
            tipo = tipos[nombre]
            lista_tipos.append(tipo)
            if tipo == "identidad":
                centro.append(0.0)
                escala.append(1.0)
                continue
            columna = matriz[:, j].astype(np.float64)
            if tipo == "log_z":
                if (columna < -1).any():
                    raise ValueError(f"'{nombre}' tiene valores < -1: log1p indefinido.")
                columna = np.log1p(columna)
            desvio = float(columna.std())
            centro.append(float(columna.mean()))
            escala.append(desvio if desvio >= _DESVIO_MINIMO else 1.0)
        return cls(nombres, tuple(lista_tipos), tuple(centro), tuple(escala))

    @property
    def _columnas_log(self) -> list[int]:
        return [j for j, tipo in enumerate(self.tipos) if tipo == "log_z"]

    def _transformar(self, x: NDArray | Tensor, inversa: bool) -> NDArray | Tensor:
        if x.shape[-1] != len(self.nombres):
            raise ValueError(f"x debe tener {len(self.nombres)} features en la última dimensión.")
        log = self._columnas_log
        if isinstance(x, Tensor):
            centro = torch.tensor(self.centro, dtype=torch.float64, device=x.device)
            escala = torch.tensor(self.escala, dtype=torch.float64, device=x.device)
            y = x.to(torch.float64)
            if inversa:
                y = y * escala + centro
                if log:
                    y[..., log] = torch.expm1(y[..., log])
            else:
                if log:
                    y = y.clone()
                    y[..., log] = torch.log1p(y[..., log])
                y = (y - centro) / escala
            return y.to(torch.float32)
        centro, escala = np.array(self.centro), np.array(self.escala)
        y = np.array(x, dtype=np.float64)
        if inversa:
            y = y * escala + centro
            if log:
                y[..., log] = np.expm1(y[..., log])
        else:
            if log:
                y[..., log] = np.log1p(y[..., log])
            y = (y - centro) / escala
        return y.astype(np.float32)

    def aplicar(self, x: NDArray | Tensor) -> NDArray | Tensor:
        """Mismo tipo de entrada; [..., F]; float32. No modifica la entrada."""
        return self._transformar(x, inversa=False)

    def invertir(self, y: NDArray | Tensor) -> NDArray | Tensor:
        """Inversa de `aplicar` (expm1 en las `log_z`)."""
        return self._transformar(y, inversa=True)

    def a_dict(self) -> dict[str, list]:
        return {
            "nombres": list(self.nombres),
            "tipos": list(self.tipos),
            "centro": list(self.centro),
            "escala": list(self.escala),
        }

    @classmethod
    def desde_dict(cls, d: Mapping[str, Any]) -> "Normalizador":
        return cls(
            tuple(d["nombres"]), tuple(d["tipos"]),
            tuple(float(c) for c in d["centro"]), tuple(float(e) for e in d["escala"]),
        )

    def guardar(self, ruta: Path) -> None:
        Path(ruta).write_text(
            json.dumps(self.a_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def cargar(cls, ruta: Path) -> "Normalizador":
        return cls.desde_dict(json.loads(Path(ruta).read_text(encoding="utf-8")))


class DatasetNormalizado:
    """Envoltorio de un DatasetEntrenamiento que normaliza casas y sig_casas de cada lote."""

    def __init__(self, dataset: DatasetEntrenamiento, normalizador: Normalizador) -> None:
        self._dataset = dataset
        self._normalizador = normalizador
        self.n_features = dataset.n_features

    def muestrear(self, n: int, generador: torch.Generator) -> Lote:
        lote = self._dataset.muestrear(n, generador)
        lote.casas = self._normalizador.aplicar(lote.casas)
        lote.sig_casas = self._normalizador.aplicar(lote.sig_casas)
        return lote


class PoliticaNormalizada:
    """Aplica el normalizador a obs.features antes de delegar en la política interna."""

    def __init__(self, politica: Politica, normalizador: Normalizador) -> None:
        self._politica = politica
        self._normalizador = normalizador

    def elegir(self, obs: Observacion) -> int:
        return self._politica.elegir(
            Observacion(self._normalizador.aplicar(obs.features), obs.disponibles, obs.visitas_restantes)
        )
