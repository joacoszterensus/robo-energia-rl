"""Fábrica de métodos, checkpoints y elección de dispositivo para el pueblo grande (#15)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..normalizacion import Normalizador
from .bc import BC, ConfigBC
from .dqn import ConfigDQN, DQNOffline
from .iql import IQL, ConfigIQL

TIPOS_METODO = ("bc", "dqn", "iql")  # "clasificador" reservado para #9
_FORMATO = 1


def crear_metodo(tipo: str, params: Mapping[str, Any], n_features: int, dispositivo: str = "cpu"):
    """BC / DQNOffline / IQL con su Config(**params). 'clasificador' ⇒ NotImplementedError (#9)."""
    params = {k: v for k, v in params.items() if k != "tipo"}
    if tipo == "bc":
        return BC(n_features, ConfigBC(**params), dispositivo)
    if tipo == "dqn":
        return DQNOffline(n_features, ConfigDQN(**params), dispositivo)
    if tipo == "iql":
        return IQL(n_features, ConfigIQL(**params), dispositivo)
    if tipo == "clasificador":
        raise NotImplementedError("tipo 'clasificador' pendiente de #9")
    raise ValueError(f"Tipo de método desconocido: {tipo}; opciones: {TIPOS_METODO}.")


def guardar_modelo(
    ruta: Path, *, nombre: str, tipo: str, params: Mapping[str, Any], metodo, normalizador: Normalizador,
    nombres_features: Sequence[str], semilla: int, pasos: int,
) -> None:
    """torch.save de un dict plano con los state_dict de `metodo.modulos()` pasados a CPU."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    estado = {
        modulo: {k: v.detach().cpu() for k, v in red.state_dict().items()}
        for modulo, red in metodo.modulos().items()
    }
    torch.save(
        {
            "formato": _FORMATO,
            "nombre": nombre,
            "tipo": tipo,
            "params": {k: v for k, v in params.items() if k != "tipo"},
            "n_features": len(nombres_features),
            "nombres_features": list(nombres_features),
            "normalizador": normalizador.a_dict(),
            "estado": estado,
            "semilla": int(semilla),
            "pasos": int(pasos),
        },
        ruta,
    )


def cargar_modelo(ruta: Path, dispositivo: str = "cpu") -> tuple[Any, Normalizador, dict]:
    """Reconstruye el método con `crear_metodo`, carga los state_dict de `modulos()` y pone las redes en eval().

    Devuelve (metodo, normalizador, meta), con `meta` = el resto del checkpoint (nombre, tipo, semilla, pasos…).
    """
    datos = torch.load(Path(ruta), map_location="cpu", weights_only=True)
    if datos.get("formato") != _FORMATO:
        raise ValueError(f"Formato de checkpoint desconocido en {ruta}: {datos.get('formato')}")
    metodo = crear_metodo(datos["tipo"], datos["params"], datos["n_features"], dispositivo)
    modulos = metodo.modulos()
    if set(modulos) != set(datos["estado"]):
        raise ValueError(f"Los módulos de {ruta} no coinciden con los del método {datos['tipo']}.")
    for nombre, red in modulos.items():
        red.load_state_dict(datos["estado"][nombre])
        red.eval()
    normalizador = Normalizador.desde_dict(datos["normalizador"])
    meta = {k: v for k, v in datos.items() if k not in ("estado", "normalizador")}
    return metodo, normalizador, meta


def resolver_dispositivo(pedido: str) -> str:
    """'auto' ⇒ 'cuda' si está disponible, si no 'cpu'. 'mps'/'cuda' pedidos y no disponibles ⇒ ValueError."""
    if pedido == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pedido == "cpu":
        return "cpu"
    if pedido == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Se pidió 'cuda' pero no hay CUDA disponible.")
        return "cuda"
    if pedido == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("Se pidió 'mps' pero no está disponible.")
        return "mps"
    raise ValueError(f"Dispositivo desconocido: {pedido}")
