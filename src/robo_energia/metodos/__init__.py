"""Métodos offline (IQL, behavioral cloning y DQN sin correcciones), su creación y sus checkpoints."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..datos import Normalizador
from .bc import BC, ConfigBC
from .dqn import ConfigDQN, DQNOffline
from .iql import IQL, ConfigIQL, perdida_expectil

__all__ = [
    "BC", "ConfigBC", "ConfigDQN", "DQNOffline", "IQL", "ConfigIQL", "perdida_expectil",
    "crear_metodo", "guardar_modelo", "cargar_modelo", "resolver_dispositivo",
]

_FORMATO = 1


def crear_metodo(tipo: str, params: Mapping[str, Any], n_features: int, dispositivo: str = "cpu"):
    """Crea un BC, DQNOffline o IQL con su configuración (`params` puede traer la clave `tipo`)."""
    configuracion = {}
    for clave, valor in params.items():
        if clave != "tipo":
            configuracion[clave] = valor
    if tipo == "bc":
        return BC(n_features, ConfigBC(**configuracion), dispositivo)
    if tipo == "dqn":
        return DQNOffline(n_features, ConfigDQN(**configuracion), dispositivo)
    if tipo == "iql":
        return IQL(n_features, ConfigIQL(**configuracion), dispositivo)
    raise ValueError(f"Tipo de método desconocido: {tipo}; opciones: bc, dqn, iql.")


def guardar_modelo(
    ruta: Path, *, nombre: str, tipo: str, params: Mapping[str, Any], metodo, normalizador: Normalizador,
    nombres_features: Sequence[str], semilla: int, pasos: int,
) -> None:
    """Guarda con `torch.save` un dict plano con los pesos de `metodo.modulos()` pasados a CPU."""
    if tuple(normalizador.nombres) != tuple(nombres_features):
        raise ValueError("El normalizador y el modelo tienen features distintas.")
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    estado = {}
    for modulo, red in metodo.modulos().items():
        estado[modulo] = {}
        for clave, valor in red.state_dict().items():
            estado[modulo][clave] = valor.detach().cpu()
    configuracion = {}
    for clave, valor in params.items():
        if clave != "tipo":
            configuracion[clave] = valor
    torch.save(
        {
            "formato": _FORMATO,
            "nombre": nombre,
            "tipo": tipo,
            "params": configuracion,
            "n_features": len(nombres_features),
            "nombres_features": list(nombres_features),
            "normalizador": normalizador.a_dict(),
            "estado": estado,
            "semilla": int(semilla),
            "pasos": int(pasos),
        },
        ruta,
    )


def cargar_modelo(
    ruta: Path, dispositivo: str = "cpu", nombres_features: Sequence[str] | None = None
) -> tuple[Any, Normalizador, dict]:
    """Reconstruye el método de un checkpoint, con las redes en `eval()`.

    Si se pasa `nombres_features` (las del pueblo donde se va a evaluar), verifica que el checkpoint se
    entrenó con las mismas, en el mismo orden.

    Devuelve `(metodo, normalizador, meta)`, con `meta` = el resto del checkpoint
    (nombre, tipo, semilla, pasos, nombres de las features).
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
    if nombres_features is not None:
        esperadas = tuple(nombres_features)
        if tuple(datos["nombres_features"]) != esperadas or tuple(normalizador.nombres) != esperadas:
            raise ValueError(f"{ruta} se entrenó con otras features que las del pueblo.")
    meta = {}
    for clave, valor in datos.items():
        if clave not in ("estado", "normalizador"):
            meta[clave] = valor
    return metodo, normalizador, meta


def resolver_dispositivo(pedido: str) -> str:
    """Traduce el dispositivo pedido: `auto` elige `cuda` si hay y `cpu` si no; si lo pedido no está, error."""
    if pedido == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pedido == "cpu":
        return "cpu"
    if pedido == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se pidió 'cuda' pero no hay CUDA disponible.")
    if pedido == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Se pidió 'mps' pero no está disponible.")
    if pedido in ("cuda", "mps"):
        return pedido
    raise ValueError(f"Dispositivo desconocido: {pedido}")
