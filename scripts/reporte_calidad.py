"""Resume la calidad de los registros de una exportación de la cooperativa."""

import argparse
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.contrato import Calendario, Exportacion, leer_exportacion, sumar_meses  # noqa: E402
from robo_energia.registro import guardar_csv  # noqa: E402


def _porcentaje(numerador: int, denominador: int) -> float | None:
    return 100 * numerador / denominador if denominador else None


def _meses(periodos):
    if len(periodos):
        primero, ultimo = min(periodos), max(periodos)
        distancia = (ultimo.year - primero.year) * 12 + ultimo.month - primero.month
        return [sumar_meses(primero, i) for i in range(distancia + 1)]
    return []


def indicadores(datos: Exportacion) -> list[dict]:
    """Calcula indicadores generales y series por semana o mes."""
    filas = []

    def agregar(metrica, valor, periodo=""):
        filas.append({"metrica": metrica, "periodo": periodo, "valor": valor})

    suministros = datos.suministros
    lecturas = datos.lecturas.sort_values("periodo")
    inspecciones = datos.inspecciones
    estimadas = lecturas["lectura_estimada"].dropna()
    ceros = lecturas.loc[lecturas["kwh_facturado"] == 0]
    con_racha = 0
    for _, grupo in ceros.groupby("id_suministro"):
        meses = [fecha.year * 12 + fecha.month for fecha in grupo["periodo"]]
        # En una racha, mes menos posición en la serie se mantiene constante.
        _, largos = np.unique(meses - np.arange(len(meses)), return_counts=True)
        con_racha += bool((largos >= 3).any())

    medidores = lecturas.loc[lecturas["id_medidor"] != ""]
    anterior = medidores.groupby("id_suministro")["id_medidor"].shift()
    cambios = medidores.loc[anterior.notna() & medidores["id_medidor"].ne(anterior)]
    hay_negativas = bool(inspecciones["resultado"].eq("negativo").any())

    agregar("suministros", len(suministros))
    agregar("suministros_sin_transformador", int(suministros["id_transformador"].eq("").sum()))
    agregar("suministros_sin_lecturas", int((~suministros["id_suministro"].isin(lecturas["id_suministro"])).sum()))
    agregar("lecturas", len(lecturas))
    agregar("lecturas_con_estimacion_informada", len(estimadas))
    agregar("lecturas_estimadas", int(estimadas.sum()))
    agregar("lecturas_estimadas_pct", _porcentaje(int(estimadas.sum()), len(estimadas)))
    agregar("suministros_mes_en_cero", len(ceros))
    agregar("suministros_con_3_meses_seguidos_en_cero", con_racha)
    agregar("cambios_de_medidor", len(cambios))
    agregar("suministros_con_cambio_de_medidor", cambios["id_suministro"].nunique())
    agregar("hay_inspecciones_negativas", "sí" if hay_negativas else "no")

    calendario = Calendario()
    semanas_denuncias = datos.denuncias["fecha"].map(calendario.semana_de).value_counts()
    fechas = [*datos.denuncias["fecha"], *inspecciones["fecha"]]
    if fechas:
        desde, hasta = calendario.semana_de(min(fechas)), calendario.semana_de(max(fechas))
        for indice in range(desde, hasta + 1):
            fecha = calendario.inicio_semana(indice).isoformat()
            cantidad = int(semanas_denuncias.get(indice, 0))
            agregar("denuncias", cantidad, fecha)
            agregar("denuncias_por_mil_suministros", 1000 * cantidad / len(suministros), fecha)

    por_mes = inspecciones["fecha"].map(lambda fecha: fecha.replace(day=1))
    visitas = por_mes.value_counts()
    positivos = por_mes[inspecciones["resultado"] == "positivo"].value_counts()
    negativos = por_mes[inspecciones["resultado"] == "negativo"].value_counts()
    for mes in _meses([*lecturas["periodo"], *por_mes]):
        cantidad = int(visitas.get(mes, 0))
        hallazgos = int(positivos.get(mes, 0))
        periodo = mes.isoformat()[:7]
        agregar("inspecciones", cantidad, periodo)
        agregar("inspecciones_positivas", hallazgos, periodo)
        agregar("inspecciones_negativas", int(negativos.get(mes, 0)), periodo)
        agregar("acierto_pct", _porcentaje(hallazgos, cantidad) if hay_negativas else None, periodo)

    zonas = suministros.loc[suministros["id_transformador"] != "", "id_transformador"].nunique()
    meses_facturados = _meses(lecturas["periodo"])
    macro_por_mes = datos.macromedicion["periodo"].value_counts()
    medidas = sum(int(macro_por_mes.get(mes, 0)) for mes in meses_facturados)
    posibles = zonas * len(meses_facturados)
    agregar("transformadores_mes_con_macromedicion", medidas)
    agregar("transformadores_mes_esperados", posibles)
    agregar("cobertura_macromedicion_pct", _porcentaje(medidas, posibles))
    for mes in meses_facturados:
        periodo = mes.isoformat()[:7]
        medidas_mes = int(macro_por_mes.get(mes, 0))
        agregar("transformadores_mes_con_macromedicion", medidas_mes, periodo)
        agregar("transformadores_mes_esperados", zonas, periodo)
        agregar("cobertura_macromedicion_pct", _porcentaje(medidas_mes, zonas), periodo)
    return filas


def armar_markdown(filas: list[dict]) -> str:
    """Presenta los mismos indicadores del CSV como tablas en Markdown."""
    lineas = ["# Reporte de calidad", ""]
    hay_negativas = next(fila["valor"] for fila in filas if fila["metrica"] == "hay_inspecciones_negativas")
    if hay_negativas == "no":
        lineas += [
            "**Sin inspecciones negativas registradas. No se puede estimar el acierto.**",
            "",
        ]
    lineas += [
        "El porcentaje de lecturas estimadas usa las lecturas con ese dato informado.",
        "La cobertura de macromedición usa los transformadores identificados y los meses de facturación.",
        "",
    ]
    for titulo, largo in (("Resumen", 0), ("Por semana", 10), ("Por mes", 7)):
        lineas += [f"## {titulo}", "", "| Período | Indicador | Valor |", "| --- | --- | ---: |"]
        for fila in filas:
            metrica, periodo, valor = fila["metrica"], fila["periodo"], fila["valor"]
            if len(periodo) == largo:
                mostrado = "Sin dato" if valor is None else valor
                if isinstance(valor, float):
                    mostrado = f"{valor:.2f}" + (" %" if metrica.endswith("_pct") else "")
                etiqueta = metrica.removesuffix("_pct").replace("_", " ")
                lineas.append(f"| {periodo or 'Total'} | {etiqueta} | {mostrado} |")
        lineas.append("")
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carpeta", type=Path, help="carpeta con los CSV de la cooperativa")
    parser.add_argument("--salida", type=Path, default=RAIZ / "outputs", help="carpeta para el Markdown y el CSV")
    args = parser.parse_args(argv)
    try:
        filas = indicadores(leer_exportacion(args.carpeta))
        args.salida.mkdir(parents=True, exist_ok=True)
        guardar_csv(args.salida / "reporte_calidad.csv", filas)
        (args.salida / "reporte_calidad.md").write_text(armar_markdown(filas), encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Reportes de calidad en {args.salida}")


if __name__ == "__main__":
    main()
