"""Lee, valida y arma observaciones semanales desde los CSV de la cooperativa."""

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .pueblo import (
    HALLAZGOS_PREVIOS_PRIOR,
    VISITAS_PREVIAS_PRIOR,
    ConfiguracionPueblo,
    Observacion,
    Politica,
    Pueblo,
    _TOPE_INSPECCIONES,
    _VENTANAS_DENUNCIAS,
)

FECHA_BASE = date(2024, 1, 1)
SEMANAS_POR_ANIO = 52
PERDIDA_TECNICA = 0.07
NOMBRES_FEATURES_CONTRATO = Pueblo(
    usar_balance=True, usar_memoria_inspeccion=True,
    usar_cambio_consumo=True, usar_historia_casa=True,
).nombres_features

# Columnas obligatorias, columnas opcionales y clave de cada tabla.
_TABLAS = {
    "suministros": (("id_suministro", "id_transformador"), (), ("id_suministro",)),
    "lecturas": (
        ("id_suministro", "periodo", "kwh_facturado"),
        ("lectura_estimada", "id_medidor"), ("id_suministro", "periodo"),
    ),
    "macromedicion": (
        ("id_transformador", "periodo", "kwh_entrada"), (), ("id_transformador", "periodo"),
    ),
    "denuncias": (("id_suministro", "fecha"), (), ("id_suministro", "fecha")),
    "inspecciones": (
        ("id_suministro", "fecha", "resultado"), ("tipo",), ("id_suministro", "fecha"),
    ),
}
_BOOLEANOS = {"true": True, "1": True, "sí": True, "si": True, "false": False, "0": False, "no": False}


def leer_fecha(valor: str) -> date:
    """Interpreta una fecha AAAA-MM-DD, con validación del calendario gregoriano."""
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", valor):
        try:
            return date.fromisoformat(valor)
        except ValueError:
            pass
    raise ValueError(f"fecha inválida {valor!r}; se espera AAAA-MM-DD.")


def sumar_meses(periodo: date, cantidad: int) -> date:
    """Devuelve el primer día del mes desplazado respecto de `periodo`."""
    anio, mes = divmod(periodo.year * 12 + periodo.month - 1 + cantidad, 12)
    return date(anio, mes + 1, 1)


@dataclass(frozen=True)
class Calendario:
    """Ubica las semanas y determina el mes abierto según el origen de los datos."""

    modo: str = "real"
    fecha_base: date = FECHA_BASE

    def __post_init__(self) -> None:
        if self.modo not in ("real", "simulador"):
            raise ValueError("El calendario debe ser real o simulador.")
        if self.fecha_base.weekday() != 0:
            raise ValueError("La fecha base debe ser lunes.")

    def semana_de(self, fecha: date) -> int:
        """Índice de la semana que contiene la fecha, con inicio en lunes."""
        return (fecha - self.fecha_base).days // 7

    def inicio_semana(self, semana: int) -> date:
        """Lunes de la semana numerada desde cero."""
        return self.fecha_base + timedelta(weeks=semana)

    def mes_abierto(self, fecha: date) -> date:
        """Primer día del mes abierto de un lunes de planificación."""
        if fecha.weekday() != 0:
            raise ValueError("La semana de planificación debe empezar un lunes.")
        if self.modo == "real":
            return fecha.replace(day=1)
        semana = self.semana_de(fecha)
        if semana < 0:
            raise ValueError("La semana del simulador no puede ser anterior a la fecha base.")
        return sumar_meses(self.fecha_base, semana * 12 // SEMANAS_POR_ANIO)


def _convertir(columna: str, valor: str):
    if columna == "fecha":
        return leer_fecha(valor)
    if columna == "periodo":
        try:
            return leer_fecha(valor + "-01")
        except ValueError:
            raise ValueError(f"periodo inválido {valor!r}; se espera AAAA-MM.") from None
    if columna.startswith("kwh_"):
        try:
            numero = float(valor)
            if np.isfinite(numero) and 0 <= numero <= np.finfo(np.float32).max:
                return numero
        except ValueError:
            pass
        raise ValueError(f"{columna} debe ser un número finito entre 0 y el máximo float32; llegó {valor!r}.")
    if columna == "id_suministro" and not valor:
        raise ValueError("id_suministro está vacío.")
    if columna == "resultado" and valor not in ("positivo", "negativo"):
        raise ValueError(f"resultado inválido {valor!r}; se espera positivo o negativo.")
    if columna == "lectura_estimada":
        if not valor:
            return None
        if valor.lower() not in _BOOLEANOS:
            raise ValueError(f"lectura_estimada debe ser booleano; llegó {valor!r}.")
        return _BOOLEANOS[valor.lower()]
    return valor


def _leer_tabla(carpeta: Path, nombre: str, referencias: dict[str, set[str]]) -> pd.DataFrame:
    obligatorias, opcionales, clave = _TABLAS[nombre]
    columnas = obligatorias + opcionales
    ruta = carpeta / f"{nombre}.csv"
    if nombre == "macromedicion" and not ruta.exists():
        return pd.DataFrame(columns=columnas)
    filas, vistas = [], set()
    try:
        with ruta.open(encoding="utf-8-sig", newline="") as archivo:
            lector = csv.reader(archivo, strict=True)
            encabezado = [campo.strip() for campo in next(lector, [])]
            if len(encabezado) != len(set(encabezado)):
                raise ValueError(f"{ruta.name}: hay columnas repetidas en el encabezado.")
            faltan = [campo for campo in obligatorias if campo not in encabezado]
            if faltan:
                raise ValueError(f"{ruta.name}: faltan columnas obligatorias: {', '.join(faltan)}.")
            posiciones = {campo: indice for indice, campo in enumerate(encabezado)}
            for valores in lector:
                if not valores:
                    continue
                try:
                    if len(valores) != len(encabezado):
                        raise ValueError("la cantidad de campos no coincide con el encabezado.")
                    fila = {
                        campo: _convertir(campo, valores[posiciones[campo]].strip() if campo in posiciones else "")
                        for campo in columnas
                    }
                    for campo, ids in referencias.items():
                        if fila[campo] not in ids:
                            raise ValueError(f"{campo} desconocido: {fila[campo]!r}.")
                    llave = tuple(fila[campo] for campo in clave)
                    if llave in vistas:
                        detalle = ", ".join(f"{campo}={fila[campo]}" for campo in clave)
                        raise ValueError(f"registro duplicado ({detalle}).")
                    vistas.add(llave)
                except ValueError as error:
                    raise ValueError(f"{ruta.name}, línea {lector.line_num}: {error}") from error
                filas.append(fila)
    except FileNotFoundError as error:
        raise ValueError(f"Falta la tabla obligatoria {ruta.name} en {carpeta}.") from error
    except (UnicodeError, csv.Error, OSError) as error:
        raise ValueError(f"No se pudo leer {ruta.name}: {error}") from error
    return pd.DataFrame.from_records(filas, columns=columnas)


@dataclass
class Exportacion:
    """Tablas validadas, con los suministros en el orden original del CSV."""

    suministros: pd.DataFrame
    lecturas: pd.DataFrame
    macromedicion: pd.DataFrame
    denuncias: pd.DataFrame
    inspecciones: pd.DataFrame

    def observacion(
        self, semana: date, *, calendario: Calendario = Calendario(), visitas: int = 3,
    ) -> Observacion:
        """Arma la foto de apertura y la máscara de casas disponibles para planificar."""
        mes = calendario.mes_abierto(semana)
        cerrado = sumar_meses(mes, -1) if mes != date.min else None
        visible = cerrado
        if calendario.modo == "simulador" and mes == calendario.fecha_base.replace(day=1):
            cerrado, visible = None, mes

        casas = self.suministros.set_index("id_suministro")
        zona = casas["id_transformador"]
        features = np.zeros((len(casas), len(NOMBRES_FEATURES_CONTRATO)), dtype=np.float32)
        (
            factura, promedio, _, denuncia, antecedente, tasa, balance, disponible, memoria, cambio,
            denuncias_4, denuncias_12, anios, inspecciones,
        ) = features.T

        lecturas = self.lecturas
        facturado = lecturas.loc[lecturas["periodo"] == visible].set_index("id_suministro")["kwh_facturado"]
        por_casa = facturado.reindex(casas.index).astype(float)
        factura[:] = por_casa.fillna(0)
        por_zona = por_casa.groupby(zona)
        promedio[:] = zona.map(por_zona.mean()).where(zona != "", por_casa).fillna(0)

        if cerrado is not None:
            entradas = self.macromedicion.loc[
                self.macromedicion["periodo"] == cerrado
            ].set_index("id_transformador")["kwh_entrada"].astype(float)
            completas = por_zona.count() == por_zona.size()
            entradas = entradas.loc[entradas.index.isin(completas[completas].index)]
            saldo = entradas * (1 - PERDIDA_TECNICA) - por_zona.sum().reindex(entradas.index)
            balance[:] = zona.map(saldo).fillna(0)
            disponible[:] = zona.isin(entradas.index)
        cambio.fill(1)
        if cerrado is not None:
            anteriores = lecturas.loc[lecturas["periodo"] < cerrado]
            media = anteriores.groupby("id_suministro")["kwh_facturado"].mean().reindex(casas.index)
            # El pueblo guarda las facturas como float32; el CSV sintético conserva esos valores.
            con_base = (media > 0) & por_casa.notna()
            np.divide(por_casa.to_numpy(), media.to_numpy(dtype=float), out=cambio, where=con_base.to_numpy())

        avisos = self.denuncias.loc[self.denuncias["fecha"] <= semana].copy()
        avisos["antiguedad"] = [(semana - fecha).days // 7 for fecha in avisos["fecha"]]
        for columna, ventana in zip((denuncia, denuncias_4, denuncias_12), (1, *_VENTANAS_DENUNCIAS)):
            con_denuncia = avisos.loc[avisos["antiguedad"] < ventana]
            conteos = con_denuncia.drop_duplicates(["id_suministro", "antiguedad"])["id_suministro"].value_counts()
            columna[:] = conteos.reindex(casas.index, fill_value=0)

        previas = self.inspecciones.loc[self.inspecciones["fecha"] < semana].sort_values("fecha")
        positivas = previas.loc[previas["resultado"] == "positivo"]
        antecedente[:] = casas.index.isin(positivas["id_suministro"])
        visitas_zona = previas["id_suministro"].map(zona).value_counts().drop(index="", errors="ignore")
        hallazgos_zona = positivas["id_suministro"].map(zona).value_counts().drop(index="", errors="ignore")
        tasa[:] = (
            (zona.map(hallazgos_zona).fillna(0) + HALLAZGOS_PREVIOS_PRIOR)
            / (zona.map(visitas_zona).fillna(0) + VISITAS_PREVIAS_PRIOR)
        )
        inspecciones[:] = previas["id_suministro"].value_counts().reindex(
            casas.index, fill_value=0,
        ).clip(upper=_TOPE_INSPECCIONES)

        indice_semana = calendario.semana_de(semana)
        ultima = previas.drop_duplicates("id_suministro", keep="last").set_index("id_suministro")
        negativas = ultima.loc[ultima["resultado"] == "negativo", "fecha"]
        duracion = ConfiguracionPueblo.memoria_inspeccion_semanas
        memorias = negativas.map(
            lambda fecha: max(0, 1 - (indice_semana - calendario.semana_de(fecha) - 1) / duracion)
        )
        memoria[:] = memorias.reindex(casas.index, fill_value=0)
        hallazgos = positivas.drop_duplicates("id_suministro", keep="last").set_index("id_suministro")["fecha"]
        antiguedad = hallazgos.map(
            lambda fecha: min(1, (indice_semana - calendario.semana_de(fecha)) / SEMANAS_POR_ANIO)
        )
        anios[:] = antiguedad.reindex(casas.index, fill_value=1)
        return Observacion(features, np.ones(len(casas), dtype=bool), min(visitas, len(casas)))


def leer_exportacion(carpeta: str | Path) -> Exportacion:
    """Lee los CSV de una carpeta y valida sus claves y referencias cruzadas."""
    carpeta = Path(carpeta)
    suministros = _leer_tabla(carpeta, "suministros", {})
    if suministros.empty:
        raise ValueError("suministros.csv debe tener al menos un suministro.")
    ids = {"id_suministro": set(suministros["id_suministro"])}
    zonas = {"id_transformador": set(suministros["id_transformador"]) - {""}}
    return Exportacion(
        suministros, _leer_tabla(carpeta, "lecturas", ids), _leer_tabla(carpeta, "macromedicion", zonas),
        _leer_tabla(carpeta, "denuncias", ids), _leer_tabla(carpeta, "inspecciones", ids),
    )


def _escribir_tabla(carpeta: Path, nombre: str, filas: Iterable[tuple]) -> None:
    with (carpeta / f"{nombre}.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(_TABLAS[nombre][0])
        escritor.writerows(filas)


def exportar_pueblo(
    pueblo: Pueblo, politica: Politica, semilla: int, carpeta: str | Path, *, fecha_base: date = FECHA_BASE,
) -> None:
    """Corre un episodio y escribe sus facturas, denuncias, inspecciones y macromedición."""
    calendario = Calendario("simulador", fecha_base)
    config = pueblo.configuracion
    if config.semanas_por_anio != SEMANAS_POR_ANIO:
        raise ValueError("La exportación del pueblo requiere 52 semanas por año.")
    carpeta = Path(carpeta)
    casas = [f"casa_{i}" for i in range(config.n_casas)]
    zonas = [f"transformador_{i}" for i in range(config.n_transformadores)]
    periodos = [sumar_meses(fecha_base, mes).isoformat()[:7] for mes in range(config.meses_por_episodio)]
    semanas = [calendario.inicio_semana(w) for w in range(config.semanas_por_episodio)]
    obs = pueblo.reset(semilla)
    inspecciones = []
    terminado = False
    while not terminado:
        obs, _, _, terminado, info = pueblo.step(politica.elegir(obs))
        if info["inspeccion"]:
            resultado = "positivo" if info["hallazgo"] else "negativo"
            inspecciones.append((casas[info["casa"]], semanas[info["semana"] - 1], resultado))
    facturas, balances = pueblo.registros_facturacion()
    con_denuncia = pueblo.registros_denuncias()

    carpeta.mkdir(parents=True, exist_ok=True)
    _escribir_tabla(carpeta, "suministros", (
        (casa, zonas[i // config.casas_por_transformador]) for i, casa in enumerate(casas)
    ))
    _escribir_tabla(carpeta, "lecturas", (
        (casa, periodo, float(facturas[mes, i]))
        for mes, periodo in enumerate(periodos) for i, casa in enumerate(casas)
    ))
    _escribir_tabla(carpeta, "denuncias", (
        (casas[i], semanas[w]) for w, i in np.argwhere(con_denuncia)
    ))
    _escribir_tabla(carpeta, "inspecciones", inspecciones)
    macromedicion = ()
    if balances is not None:
        facturado = facturas.reshape(
            len(periodos), config.n_transformadores, config.casas_por_transformador,
        ).sum(axis=2, dtype=np.float64)
        entradas = (balances + facturado) / (1 - PERDIDA_TECNICA)
        macromedicion = (
            (zona, periodo, entradas[mes, i])
            for mes, periodo in enumerate(periodos) for i, zona in enumerate(zonas)
        )
    _escribir_tabla(carpeta, "macromedicion", macromedicion)
