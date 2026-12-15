"""Redes Deep Sets para las inspecciones, con parámetros independientes por instancia."""

import torch
from torch import Tensor, nn


def _mlp(n_entradas: int, dim_oculta: int, n_salidas: int) -> nn.Sequential:
    """Perceptrón de una capa oculta."""
    return nn.Sequential(
        nn.Linear(n_entradas, dim_oculta),
        nn.ReLU(),
        nn.Linear(dim_oculta, n_salidas),
    )


class _ResumenPueblo(nn.Module):
    """Resume el pueblo: φ por casa, pooling (media y máximo) y ρ, más las visitas restantes."""

    def __init__(self, n_features: int, dim_oculta: int) -> None:
        super().__init__()
        self.n_features = n_features
        self.phi = _mlp(n_features, dim_oculta, dim_oculta)
        self.rho = _mlp(2 * dim_oculta, dim_oculta, dim_oculta)

    def forward(
        self, casas: Tensor, visitas_restantes: Tensor
    ) -> tuple[Tensor, Tensor]:
        if casas.ndim != 3 or casas.shape[2] != self.n_features:
            raise ValueError(f"casas debe tener shape [B, N, {self.n_features}]")
        if casas.shape[1] == 0:
            raise ValueError("cada pueblo debe tener al menos una casa")
        if visitas_restantes.shape not in ((casas.shape[0],), (casas.shape[0], 1)):
            raise ValueError("visitas_restantes debe tener shape [B] o [B, 1]")

        por_casa = self.phi(casas)
        pooling = torch.cat((por_casa.mean(dim=1), por_casa.amax(dim=1)), dim=-1)
        resumen = self.rho(pooling)
        visitas = visitas_restantes.to(resumen).reshape(casas.shape[0], 1)
        return por_casa, torch.cat((resumen, visitas), dim=-1)


class _PuntajesPorCasa(nn.Module):
    """Puntaje por casa a partir de la casa y del resumen del pueblo.

    Con `con_no_inspeccionar` (#60) suma un puntaje más, el de no inspeccionar, calculado solo con el resumen del
    pueblo: `forward` devuelve [B, N + 1] y la última columna es esa acción.
    """

    def __init__(self, n_features: int, dim_oculta: int = 64, con_no_inspeccionar: bool = False) -> None:
        super().__init__()
        self.resumen = _ResumenPueblo(n_features, dim_oculta)
        self.cabeza = _mlp(2 * dim_oculta + 1, dim_oculta, 1)
        self.cabeza_no = None
        if con_no_inspeccionar:
            # #60: puntaje de no inspeccionar a partir del resumen del pueblo (contexto de h + 1). Se crea después de
            # `cabeza` para que, con la misma semilla, el resto de los parámetros arranque igual que sin ella.
            self.cabeza_no = _mlp(dim_oculta + 1, dim_oculta, 1)

    def _cabeza(self, por_casa: Tensor, contexto: Tensor) -> Tensor:
        """Cabeza sobre cat(por_casa, contexto) sin armar la concatenación.

        por_casa [B, M, h], contexto [B, 2h+1] → puntajes [B, M]. Usa los mismos
        parámetros que `self.cabeza` (primera capa partida en columnas de casa y de contexto).
        """
        h = por_casa.shape[-1]
        lineal = self.cabeza[0]
        oculta = torch.nn.functional.linear(por_casa, lineal.weight[:, :h]) + torch.nn.functional.linear(
            contexto, lineal.weight[:, h:], lineal.bias
        ).unsqueeze(1)
        return self.cabeza[2](torch.relu(oculta)).squeeze(-1)

    def forward(self, casas: Tensor, visitas_restantes: Tensor) -> Tensor:
        por_casa, contexto = self.resumen(casas, visitas_restantes)
        puntajes = self._cabeza(por_casa, contexto)
        if self.cabeza_no is None:
            return puntajes
        return torch.cat((puntajes, self.cabeza_no(contexto)), dim=-1)

    def puntaje_de(self, casas: Tensor, visitas_restantes: Tensor, accion: Tensor) -> Tensor:
        """Puntaje [B] de la casa `accion` [B] (long); igual a forward(...).gather(1, accion).

        El resumen mira todas las casas, pero la cabeza se calcula solo en la elegida. Con la cabeza de no
        inspeccionar, `accion = N` es esa acción.
        """
        if self.cabeza_no is not None:
            puntaje_casa, puntaje_no = self.puntaje_y_no(casas, visitas_restantes, accion)
            return torch.where(accion == casas.shape[1], puntaje_no, puntaje_casa)
        por_casa, contexto = self.resumen(casas, visitas_restantes)
        elegida = por_casa[torch.arange(casas.shape[0], device=casas.device), accion].unsqueeze(1)
        return self._cabeza(elegida, contexto).squeeze(1)

    def puntaje_y_no(self, casas: Tensor, visitas_restantes: Tensor, accion: Tensor) -> tuple[Tensor, Tensor]:
        """Puntaje [B] de la casa `accion` y puntaje [B] de no inspeccionar, con un solo resumen del pueblo (#60)."""
        if self.cabeza_no is None:
            raise ValueError("La red se creó sin con_no_inspeccionar.")
        por_casa, contexto = self.resumen(casas, visitas_restantes)
        filas = torch.arange(casas.shape[0], device=casas.device)
        elegida = por_casa[filas, accion.clamp(max=casas.shape[1] - 1)].unsqueeze(1)
        return self._cabeza(elegida, contexto).squeeze(1), self.cabeza_no(contexto).squeeze(-1)


class RedQ(_PuntajesPorCasa):
    """Valores Q(s, i) por casa con salida de shape [B, N].

    `casas` tiene shape [B, N, F] con F = n_features y N casas reales
    por pueblo. N puede variar entre llamadas. `visitas_restantes` tiene
    shape [B] o [B, 1]. Aplicá la máscara de acciones a la salida
    cuando busques una acción válida.

    Con 8 features por casa, `RedQ(8)(casas, visitas)` devuelve los
    valores de Q. `puntaje_de(casas, visitas, accion)` devuelve solo Q(s, a)
    de la casa elegida (shape [B]) y es más barato que calcular todas.
    Con `con_no_inspeccionar=True` (#60) la salida es [B, N + 1]: la última columna es no inspeccionar.
    """


class RedV(nn.Module):
    """Valor V(s) por pueblo con salida de shape [B].

    `casas` tiene shape [B, N, F] con F = n_features y N casas reales
    por pueblo. N puede variar entre llamadas. `visitas_restantes` tiene
    shape [B] o [B, 1].

    Con 8 features por casa, `RedV(8)(casas, visitas)` devuelve los
    valores de V.
    """

    def __init__(self, n_features: int, dim_oculta: int = 64) -> None:
        super().__init__()
        self.resumen = _ResumenPueblo(n_features, dim_oculta)
        self.cabeza = _mlp(dim_oculta + 1, dim_oculta, 1)

    def forward(self, casas: Tensor, visitas_restantes: Tensor) -> Tensor:
        _, contexto = self.resumen(casas, visitas_restantes)
        return self.cabeza(contexto).squeeze(-1)


class RedPolitica(nn.Module):
    """Distribución de acciones por pueblo con salida de shape [B, N].

    `casas` tiene shape [B, N, F] con F = n_features y N casas reales
    por pueblo. `visitas_restantes` tiene shape [B] o [B, 1]. La máscara
    booleana [B, N] vale True para las casas elegibles. Todas las casas
    aportan al resumen del pueblo.

    Con 8 features por casa, `RedPolitica(8)(casas, visitas, mascara)`
    devuelve probabilidades.
    Para entrenar con entropía cruzada usá `politica.logits(casas, visitas, mascara)`.
    Con `con_no_inspeccionar=True` (#60) la salida es [B, N + 1] y la última columna, siempre válida, es no
    inspeccionar.
    """

    def __init__(self, n_features: int, dim_oculta: int = 64, con_no_inspeccionar: bool = False) -> None:
        super().__init__()
        self.red_puntajes = _PuntajesPorCasa(n_features, dim_oculta, con_no_inspeccionar)

    def logits(
        self, casas: Tensor, visitas_restantes: Tensor, mascara: Tensor
    ) -> Tensor:
        """Devuelve puntajes con -inf en las casas excluidas.

        Cada pueblo debe tener al menos una acción válida. Filtrá las
        filas terminales con máscara vacía antes de llamar a la política.
        """
        if mascara.dtype != torch.bool:
            raise TypeError("mascara debe ser un tensor booleano")
        if mascara.shape != casas.shape[:2]:
            raise ValueError("mascara debe tener shape [B, N]")
        if not mascara.any(dim=-1).all():
            raise ValueError("cada pueblo debe tener al menos una acción válida")

        puntajes = self.red_puntajes(casas, visitas_restantes)
        if self.red_puntajes.cabeza_no is not None:
            # La última columna es no inspeccionar (#60): siempre se puede.
            mascara = torch.cat((mascara, torch.ones_like(mascara[:, :1])), dim=-1)
        return puntajes.masked_fill(~mascara, -torch.inf)

    def forward(
        self, casas: Tensor, visitas_restantes: Tensor, mascara: Tensor
    ) -> Tensor:
        """Devuelve probabilidades con cero exacto en las casas excluidas."""
        return self.logits(casas, visitas_restantes, mascara).softmax(dim=-1)
