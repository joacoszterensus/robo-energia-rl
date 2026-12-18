"""Arma la lista semanal con el criterio de producción o un modelo entrenado."""

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.contrato import (  # noqa: E402
    FECHA_BASE, NOMBRES_FEATURES_CONTRATO, Calendario, Exportacion, leer_exportacion, leer_fecha,
)
from robo_energia.historial import CriterioActual, config_criterio_de  # noqa: E402
from robo_energia.metodos.clasificador import PoliticaTopK  # noqa: E402
from robo_energia.motivos import (  # noqa: E402
    REFERENCIA, cargar_politica, explicar_semana, postergadas_por_memoria,
)
from robo_energia.motivos_red import MODOS, ModeloRed, cargar_modelo_red  # noqa: E402
from robo_energia.pueblo import Observacion  # noqa: E402
from robo_energia.registro import cargar_config  # noqa: E402

_COLUMNAS = ("semana", "orden", "id_suministro", "id_transformador", "puntaje", "motivo")


class CriterioPorPuntaje(CriterioActual):
    """Reutiliza el puntaje del criterio y desempata por índice de suministro."""

    def puntajes(self, features):
        return self._puntaje(features.astype(np.float64))

    def ordenar(self, obs: Observacion):
        candidatas = np.flatnonzero(obs.disponibles)
        puntajes = self.puntajes(obs.features[candidatas])
        orden = np.argsort(-puntajes, kind="stable")
        return candidatas[orden], puntajes[orden]

    def elegir(self, obs: Observacion) -> int:
        """Elige la primera del ranking entre las casas disponibles."""
        casas, _ = self.ordenar(obs)
        return int(casas[0])


def filas_lista(
    datos: Exportacion, semana: date, criterio: CriterioPorPuntaje | PoliticaTopK | ModeloRed, visitas: int,
    *, calendario: Calendario = Calendario(), n_referencia: int = REFERENCIA,
) -> list[tuple]:
    """Devuelve hasta `visitas` recomendaciones en el orden del CSV de salida."""
    if visitas < 1:
        raise ValueError("La cantidad de visitas debe ser positiva.")
    obs = datos.observacion(semana, calendario=calendario, visitas=visitas)
    if isinstance(criterio, ModeloRed):
        explicadas = criterio.explicar(obs, n_referencia=n_referencia)
    else:
        postergadas = None if isinstance(criterio, CriterioPorPuntaje) else postergadas_por_memoria(criterio, obs.features)
        explicadas = explicar_semana(
            criterio, obs.features, NOMBRES_FEATURES_CONTRATO, obs.disponibles, visitas,
            n_referencia=n_referencia, postergadas=postergadas,
        )
    suministros = datos.suministros.iloc[[visita.casa for visita in explicadas]]
    return [
        (semana, orden, casa, zona, visita.puntaje, visita.motivo)
        for orden, (casa, zona, visita) in enumerate(
            zip(suministros["id_suministro"], suministros["id_transformador"], explicadas, strict=True), start=1,
        )
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carpeta", type=Path, help="carpeta con los CSV de la cooperativa")
    parser.add_argument("--semana", required=True, help="lunes de planificación (AAAA-MM-DD)")
    parser.add_argument("--visitas", type=int, default=3)
    parser.add_argument("--modelo", type=Path, help="archivo .joblib o .pt de un entrenamiento propio")
    parser.add_argument("--variante", help="variante del archivo de modelos (por defecto prob)")
    parser.add_argument("--modo", choices=MODOS, help="puntaje del .pt (por defecto argmax_q para IQL y greedy para BC)")
    parser.add_argument("--referencia", type=int, default=REFERENCIA, help="cantidad de candidatas después del corte")
    parser.add_argument("--calendario", choices=("real", "simulador"), default="real")
    parser.add_argument("--fecha-base", default=FECHA_BASE.isoformat())
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "lista_semana.csv")
    args = parser.parse_args(argv)

    try:
        semana = leer_fecha(args.semana)
        calendario = Calendario(args.calendario, leer_fecha(args.fecha_base))
        if args.modelo is not None and args.modelo.suffix == ".pt":
            if args.variante is not None:
                parser.error("--variante se usa con modelos .joblib.")
            criterio = cargar_modelo_red(args.modelo, args.modo, NOMBRES_FEATURES_CONTRATO)
        elif args.modo is not None:
            parser.error("--modo necesita un modelo .pt.")
        elif args.modelo is not None:
            criterio = cargar_politica(args.modelo, args.variante, NOMBRES_FEATURES_CONTRATO)
        else:
            if args.variante is not None:
                parser.error("--variante necesita --modelo.")
            config = cargar_config(RAIZ / "configs" / "historial_produccion.yaml")
            criterio = CriterioPorPuntaje(
                NOMBRES_FEATURES_CONTRATO, config_criterio_de(config), np.random.default_rng(0),
            )
        filas = filas_lista(
            leer_exportacion(args.carpeta), semana, criterio, args.visitas,
            calendario=calendario, n_referencia=args.referencia,
        )
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        with args.salida.open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.writer(archivo, lineterminator="\n")
            escritor.writerow(_COLUMNAS)
            escritor.writerows(filas)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"{len(filas)} visitas en {args.salida}")


if __name__ == "__main__":
    main()
