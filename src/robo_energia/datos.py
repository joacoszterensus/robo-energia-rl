"""Dataset offline en tensores y normalización de las features.

Sin normalizar, las redes no aprenden en el pueblo grande: los kWh están en
cientos o miles y las demás features en [0, 1]. La transformación es afín por
feature, `y = (g(x) − centro) / escala`, con `g = log1p` para `log_z` y la
identidad para `z`; para `identidad` y `oculta` el centro es 0 y la escala 1.
Una feature `oculta` se reemplaza por cero y conserva su columna. Las
estadísticas se calculan solo con las fotos del split de entrenamiento.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .pueblo import Observacion, Politica, Transicion

TIPOS = ("identidad", "z", "log_z", "oculta")
# Tipo de cada feature posible del pueblo; una config usa el subconjunto de su historial.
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
    "cambio_consumo_propio": "log_z",
    "denuncias_4_semanas": "identidad",
    "denuncias_12_semanas": "identidad",
    "anios_desde_hallazgo": "identidad",  # en (0, 1]; 1 = nunca o hace un año o más
    "inspecciones_previas": "identidad",
}
_DESVIO_MINIMO = 1e-8


@dataclass
class Lote:
    """Lote de transiciones. B = tamaño del lote, N = casas, F = features."""

    casas: Tensor  # [B, N, F] float
    disponibles: Tensor  # [B, N] bool
    visitas: Tensor  # [B] float
    accion: Tensor  # [B] long
    recompensa: Tensor  # [B] float
    gamma: Tensor  # [B] float
    sig_casas: Tensor  # [B, N, F] float
    sig_disponibles: Tensor  # [B, N] bool
    sig_visitas: Tensor  # [B] float
    done: Tensor  # [B] float (1.0 en el último paso del episodio, salvo con `truncar_final`)
    # #60: la transición contrafáctica de no inspeccionar del mismo estado; None sin contrafácticas
    sig_casas_no: Tensor | None = None  # [B, N, F] float
    sig_visitas_no: Tensor | None = None  # [B] float
    recompensa_no: Tensor | None = None  # [B] float

    def a(self, dispositivo: torch.device | str) -> "Lote":
        """Copia del lote en otro dispositivo."""
        movidos = {}
        for campo in fields(self):
            valor = getattr(self, campo.name)
            if valor is not None:
                valor = valor.to(dispositivo)
            movidos[campo.name] = valor
        return Lote(**movidos)


class DatasetOffline:
    """Apila transiciones con la misma cantidad de casas en tensores en memoria.

    `recompensa` elige `"simple"` o `"economica"`. Con la económica, todas las
    transiciones deben tenerla calculada. No trunca el final (lo usa el juguete); el truncamiento
    está en `DatasetHistorial`.
    """

    def __init__(self, transiciones: Iterable[Transicion], recompensa: str = "simple") -> None:
        transiciones = list(transiciones)
        if not transiciones:
            raise ValueError("El dataset no tiene transiciones.")
        if recompensa not in ("simple", "economica"):
            raise ValueError("recompensa debe ser 'simple' o 'economica'.")

        casas, disponibles, visitas, accion = [], [], [], []
        recompensas, gamma, done = [], [], []
        sig_casas, sig_disponibles, sig_visitas = [], [], []
        for t in transiciones:
            if recompensa == "economica" and t.r_economica is None:
                raise ValueError("Hay transiciones sin recompensa económica.")
        for t in transiciones:
            if not t.obs.disponibles[t.accion]:
                raise ValueError("Una acción del historial elige una casa no disponible.")
            casas.append(t.obs.features)
            disponibles.append(t.obs.disponibles)
            visitas.append(t.obs.visitas_restantes)
            accion.append(t.accion)
            recompensas.append(t.r_simple if recompensa == "simple" else t.r_economica)
            gamma.append(t.gamma)
            sig_casas.append(t.siguiente_obs.features)
            sig_disponibles.append(t.siguiente_obs.disponibles)
            sig_visitas.append(t.siguiente_obs.visitas_restantes)
            done.append(t.done)

        self.datos = Lote(
            casas=torch.from_numpy(np.stack(casas)).to(torch.float32),
            disponibles=torch.from_numpy(np.stack(disponibles)).to(torch.bool),
            visitas=torch.tensor(visitas, dtype=torch.float32),
            accion=torch.tensor(accion, dtype=torch.long),
            recompensa=torch.tensor(recompensas, dtype=torch.float32),
            gamma=torch.tensor(gamma, dtype=torch.float32),
            sig_casas=torch.from_numpy(np.stack(sig_casas)).to(torch.float32),
            sig_disponibles=torch.from_numpy(np.stack(sig_disponibles)).to(torch.bool),
            sig_visitas=torch.tensor(sig_visitas, dtype=torch.float32),
            done=torch.tensor(done, dtype=torch.float32),
        )
        self.n_features = self.datos.casas.shape[2]

    def __len__(self) -> int:
        return self.datos.accion.shape[0]

    def muestrear(self, n: int, generador: torch.Generator) -> Lote:
        """Lote de `n` transiciones con reposición."""
        indices = torch.randint(len(self), (n,), generator=generador)
        elegidos = {}
        for campo in fields(Lote):
            valor = getattr(self.datos, campo.name)
            if valor is not None:
                valor = valor[indices]
            elegidos[campo.name] = valor
        return Lote(**elegidos)


@dataclass(frozen=True)
class Normalizador:
    """Centro y escala por feature, ajustados con las fotos de entrenamiento."""

    nombres: tuple[str, ...]
    tipos: tuple[str, ...]
    centro: tuple[float, ...]
    escala: tuple[float, ...]

    @property
    def indices_ocultos(self) -> tuple[int, ...]:
        """Columnas que se reemplazan por cero, en el orden de las features."""
        return tuple(j for j, tipo in enumerate(self.tipos) if tipo == "oculta")

    @classmethod
    def ajustar(
        cls, matriz: NDArray, nombres: Sequence[str], tipos: Mapping[str, str]
    ) -> "Normalizador":
        """Media y desvío (float64) de g(x) por columna; identidad y oculta ⇒ (0, 1).

        Con desvío < 1e-8 usa escala 1.
        Error si falta el tipo de alguna feature, si sobra alguno o si es desconocido,
        y si hay valores < −1 en una columna `log_z` (log1p indefinido).
        """
        nombres = tuple(nombres)
        if set(tipos) != set(nombres):
            faltan, sobran = set(nombres) - set(tipos), set(tipos) - set(nombres)
            raise ValueError(
                f"Los tipos de normalización no coinciden con las features "
                f"(faltan {sorted(faltan)}, sobran {sorted(sobran)})."
            )
        desconocidos = set()
        for tipo in tipos.values():
            if tipo not in TIPOS:
                desconocidos.add(tipo)
        if desconocidos:
            raise ValueError(f"Tipo de normalización desconocido: {sorted(desconocidos)}; opciones: {TIPOS}.")
        matriz = np.asarray(matriz)
        if matriz.ndim != 2 or matriz.shape[1] != len(nombres):
            raise ValueError("La matriz debe tener shape [filas, n_features].")

        lista_tipos, centro, escala = [], [], []
        for j, nombre in enumerate(nombres):
            tipo = tipos[nombre]
            lista_tipos.append(tipo)
            if tipo in ("identidad", "oculta"):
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

    def aplicar(self, x: NDArray | Tensor) -> NDArray | Tensor:
        """Normaliza `[..., F]` y devuelve el mismo tipo en float32, sin modificar la entrada."""
        if x.shape[-1] != len(self.nombres):
            raise ValueError(f"x debe tener {len(self.nombres)} features en la última dimensión.")
        log = []
        for j, tipo in enumerate(self.tipos):
            if tipo == "log_z":
                log.append(j)
        ocultas = self.indices_ocultos
        if isinstance(x, Tensor):
            centro = torch.tensor(self.centro, dtype=torch.float64, device=x.device)
            escala = torch.tensor(self.escala, dtype=torch.float64, device=x.device)
            y = x.to(torch.float64)
            if log or ocultas:
                y = y.clone()
            if log:
                y[..., log] = torch.log1p(y[..., log])
            if ocultas:
                y[..., ocultas] = 0.0
            return ((y - centro) / escala).to(torch.float32)
        y = np.array(x, dtype=np.float64)
        if log:
            y[..., log] = np.log1p(y[..., log])
        if ocultas:
            y[..., ocultas] = 0.0
        return ((y - np.array(self.centro)) / np.array(self.escala)).astype(np.float32)

    def a_dict(self) -> dict[str, list]:
        """Versión serializable para guardar en JSON o en un checkpoint."""
        return {
            "nombres": list(self.nombres),
            "tipos": list(self.tipos),
            "centro": list(self.centro),
            "escala": list(self.escala),
        }

    @classmethod
    def desde_dict(cls, d: Mapping[str, Any]) -> "Normalizador":
        """Inversa de `a_dict`."""
        centro, escala = [], []
        for c in d["centro"]:
            centro.append(float(c))
        for e in d["escala"]:
            escala.append(float(e))
        return cls(tuple(d["nombres"]), tuple(d["tipos"]), tuple(centro), tuple(escala))

    def guardar(self, ruta: Path) -> None:
        """Escribe el normalizador como JSON."""
        Path(ruta).write_text(
            json.dumps(self.a_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def cargar(cls, ruta: Path) -> "Normalizador":
        """Lee un normalizador guardado con `guardar`."""
        return cls.desde_dict(json.loads(Path(ruta).read_text(encoding="utf-8")))


class DatasetNormalizado:
    """Envuelve un dataset y normaliza `casas` y `sig_casas` de cada lote."""

    def __init__(self, dataset, normalizador: Normalizador) -> None:
        self._dataset = dataset
        self._normalizador = normalizador
        self.n_features = dataset.n_features

    def muestrear(self, n: int, generador: torch.Generator) -> Lote:
        """Lote de `n` transiciones del dataset interno, ya normalizado."""
        lote = self._dataset.muestrear(n, generador)
        lote.casas = self._normalizador.aplicar(lote.casas)
        lote.sig_casas = self._normalizador.aplicar(lote.sig_casas)
        if lote.sig_casas_no is not None:
            lote.sig_casas_no = self._normalizador.aplicar(lote.sig_casas_no)
        return lote


class PoliticaNormalizada:
    """Normaliza `obs.features` antes de delegar en la política interna."""

    def __init__(self, politica: Politica, normalizador: Normalizador) -> None:
        self._politica = politica
        self._normalizador = normalizador

    def elegir(self, obs: Observacion) -> int:
        """Elige con la política interna sobre las features normalizadas."""
        return self._politica.elegir(
            Observacion(self._normalizador.aplicar(obs.features), obs.disponibles, obs.visitas_restantes)
        )
