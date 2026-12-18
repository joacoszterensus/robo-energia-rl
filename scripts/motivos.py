"""Evalúa los motivos de un top-k entrenado en los pueblos de validación."""

import argparse
import csv
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path

from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import fabrica_de_pueblos  # noqa: E402
from robo_energia.historial import PUEBLOS_VALIDACION, splits_efectivos  # noqa: E402
from robo_energia.motivos import (  # noqa: E402
    REFERENCIA, MotivoVisita, cargar_politica, explicar_semana, postergadas_por_memoria,
)
from robo_energia.motivos_red import MODOS, ModeloRed, cargar_modelo_red  # noqa: E402
from robo_energia.registro import cargar_config  # noqa: E402

_COLUMNAS = ("pueblo", "semana", *(campo.name for campo in fields(MotivoVisita)), "hallazgo")


def visitas_de_validacion(politica, manifiesto: dict, semillas: list[int], n_referencia: int):
    """Simula episodios en vivo a partir de la foto previa a cada semana."""
    crear = fabrica_de_pueblos(manifiesto, "validacion")
    for semilla in semillas:
        pueblo = crear()
        obs = pueblo.reset(semilla)
        done = False
        while not done:
            if isinstance(politica, ModeloRed):
                visitas = politica.explicar(obs, n_referencia=n_referencia)
            else:
                visitas = explicar_semana(
                    politica, obs.features, pueblo.nombres_features, obs.disponibles, obs.visitas_restantes,
                    n_referencia=n_referencia, postergadas=postergadas_por_memoria(politica, obs.features),
                )
            for visita in visitas:
                obs, _, _, done, info = pueblo.step(visita.casa)
                yield {"pueblo": semilla, "semana": info["semana"], **vars(visita), "hallazgo": info["hallazgo"]}


def guardar_resultados(ruta: Path, filas: list[dict], semillas: list[int], n_referencia: int) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.with_name(f"{ruta.name}.csv").open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, _COLUMNAS, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)

    grupos = Counter(fila["grupo_principal"] or "sin motivo dominante" for fila in filas)
    salen = sum(fila["sale_del_top_k"] for fila in filas)
    porcentaje = f"{100 * salen / len(filas):.2f}".replace(".", ",")
    con_control = sum(bool(fila["grupo_control"]) for fila in filas)
    salen_control = sum(bool(fila["sale_del_top_k_control"]) for fila in filas)
    control_pct = f"{100 * salen_control / max(con_control, 1):.2f}".replace(".", ",")
    resumen = [
        f"# {ruta.name}", "",
        f"Pueblos de validación: {', '.join(map(str, semillas))}. "
        f"Referencia: hasta {n_referencia} candidatas después del corte semanal.", "",
        f"Fidelidad: **{porcentaje} %** ({salen} de {len(filas)} visitas salen del top-k "
        "al neutralizar el grupo principal).",
        f"Control: {control_pct} % ({salen_control} de {con_control} visitas con otro grupo que cambia salen del "
        "top-k al neutralizar el grupo que menos aporta). Si el control se acerca a la fidelidad, la medida no "
        "distingue el motivo de cualquier otro grupo.", "",
        "| Grupo principal | Visitas | Frecuencia |", "|---|---:|---:|",
    ]
    for grupo, cantidad in grupos.most_common():
        frecuencia = f"{100 * cantidad / len(filas):.2f}".replace(".", ",")
        resumen.append(f"| {grupo} | {cantidad} | {frecuencia} % |")
    ruta.with_name(f"{ruta.name}.md").write_text("\n".join(resumen) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modelo", type=Path, help="archivo .joblib o .pt de un entrenamiento propio")
    parser.add_argument("manifiesto", type=Path, help="manifiesto.yaml del historial")
    parser.add_argument("--variante", help="variante del archivo de modelos (por defecto prob)")
    parser.add_argument("--modo", choices=MODOS, help="puntaje del .pt (por defecto argmax_q para IQL y greedy para BC)")
    parser.add_argument("--pueblos-validacion", type=int, default=PUEBLOS_VALIDACION,
                        help="cantidad reservada para validación al final del historial de entrenamiento")
    parser.add_argument("--pueblos", type=int, help="solo los primeros N pueblos de validación")
    parser.add_argument("--referencia", type=int, default=REFERENCIA, help="cantidad de candidatas después del corte")
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "results", help="carpeta de los resultados")
    parser.add_argument("--nombre-salida", help="nombre base para el CSV y el Markdown, sin extensión")
    args = parser.parse_args(argv)
    if args.referencia < 1 or (args.pueblos is not None and args.pueblos < 1):
        parser.error("--referencia y --pueblos deben ser mayores que cero.")
    if args.nombre_salida is not None and Path(args.nombre_salida).name != args.nombre_salida:
        parser.error("--nombre-salida debe ser un nombre de archivo.")

    try:
        manifiesto = cargar_config(args.manifiesto)
        semillas = splits_efectivos(manifiesto, args.pueblos_validacion)["validacion"][:args.pueblos]
        if args.modelo.suffix == ".pt":
            if args.variante is not None:
                parser.error("--variante se usa con modelos .joblib.")
            politica = cargar_modelo_red(args.modelo, args.modo, manifiesto["features"])
            variante_base = politica.modo
        else:
            if args.modo is not None:
                parser.error("--modo necesita un modelo .pt.")
            politica = cargar_politica(args.modelo, args.variante, manifiesto["features"])
            variante_base = politica.variante
        sufijo = "_sin_revisita" if politica.indice_memoria is not None else ""
        variante = args.variante or f"{variante_base}{sufijo}"
        destino = args.salida / (args.nombre_salida or f"motivos_{args.modelo.stem}_{variante}")
        with threadpool_limits(limits=1):
            filas = list(visitas_de_validacion(politica, manifiesto, semillas, args.referencia))
        guardar_resultados(destino, filas, semillas, args.referencia)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"{len(filas)} visitas de validación en {destino}.csv")


if __name__ == "__main__":
    main()
