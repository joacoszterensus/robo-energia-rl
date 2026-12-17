"""Corre el pueblo de producción y exporta un episodio con el criterio elegido."""

import argparse
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.contrato import FECHA_BASE, exportar_pueblo, leer_fecha  # noqa: E402
from robo_energia.historial import CriterioActual, config_criterio_de, parametros_pueblo  # noqa: E402
from robo_energia.pueblo import Pueblo  # noqa: E402
from robo_energia.registro import cargar_config  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RAIZ / "configs" / "historial_produccion.yaml")
    parser.add_argument("--variante", default="prod_e005")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--fecha-base", default=FECHA_BASE.isoformat(), help="lunes de la semana cero")
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "pueblo_exportado")
    args = parser.parse_args(argv)

    try:
        config = cargar_config(args.config)
        if args.variante not in config["variantes"]:
            raise ValueError(f"Variante desconocida: {args.variante!r}.")
        pueblo = Pueblo(**parametros_pueblo(config, RAIZ, args.variante))
        criterio = CriterioActual(
            pueblo.nombres_features, config_criterio_de(config, args.variante),
            np.random.default_rng([config["semillas"]["criterio"], args.semilla]),
        )
        exportar_pueblo(pueblo, criterio, args.semilla, args.salida, fecha_base=leer_fecha(args.fecha_base))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Episodio exportado en {args.salida}")


if __name__ == "__main__":
    main()
