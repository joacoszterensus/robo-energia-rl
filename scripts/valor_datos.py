"""Arma la tabla del valor de los datos para la cooperativa (#46).

Uso:
    python scripts/valor_datos.py
    python scripts/valor_datos.py base=runs/<base> sin_denuncia=runs/<sin_denuncia>

Sin rutas explícitas toma la corrida completa más reciente de cada brazo en `runs/`.
`dif_criterio` resta el criterio con el ε del historial del brazo y `dif_base` resta la
misma política en base. La fila `criterio` del balance degradado mide cuánto cambió el
acierto del propio criterio. Cada `ic95` es el margen ± de la diferencia pareada
por pueblo (t de 9 gl con los 10 pueblos), después de promediar las semillas de modelo.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.analisis import tabla_valor_datos  # noqa: E402


def buscar_corridas(raiz: Path) -> dict[str, Path]:
    """La última corrida de cada brazo que tiene métricas y resumen."""
    ultimas = {}
    for ruta in raiz.glob("*_datos46_*"):
        nombre = re.fullmatch(r"(\d{8}T\d{6}Z)_datos46_([a-z][a-z0-9_]*?)(?:_(\d+))?", ruta.name)
        if nombre is None or not (ruta / "resumen.csv").is_file() or not (ruta / "metricas.csv").is_file():
            continue
        fecha, brazo, numero = nombre.groups()
        orden = (fecha, int(numero or 1))
        if brazo not in ultimas or orden > ultimas[brazo][0]:
            ultimas[brazo] = (orden, ruta)
    return {brazo: ultimas[brazo][1] for brazo in sorted(ultimas, key=lambda b: (b != "base", b))}


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corridas", nargs="*", metavar="BRAZO=RUTA", help="rutas a las carpetas de corrida")
    parser.add_argument("--raiz-runs", type=Path, default=RAIZ / "runs")
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "results" / "valor_datos.csv")
    args = parser.parse_args(argv)

    rutas = {}
    for argumento in args.corridas:
        brazo, igual, ruta = argumento.partition("=")
        if not igual or not brazo or not ruta or brazo in rutas:
            parser.error(f"Indicá cada corrida una vez como BRAZO=RUTA: {argumento!r}.")
        rutas[brazo] = Path(ruta)
    if not rutas:
        rutas = buscar_corridas(args.raiz_runs)

    try:
        metricas = {brazo: pd.read_csv(ruta / "metricas.csv") for brazo, ruta in rutas.items()}
        tabla = tabla_valor_datos(metricas)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(args.salida, index=False)
    print(f"Tabla de {len(rutas)} brazos guardada en {args.salida}")
    return tabla


if __name__ == "__main__":
    main()
