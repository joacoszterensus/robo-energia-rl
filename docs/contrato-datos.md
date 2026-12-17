# Contrato de datos para la planificación de inspecciones

Entregá los CSV juntos en una carpeta. Usá UTF-8 (se acepta BOM), coma como
separador, punto decimal y una primera fila con los nombres de las columnas.
Las columnas se pueden reordenar y se ignoran las adicionales. El lector
recorta espacios alrededor de los campos. Los identificadores son texto,
distinguen mayúsculas de minúsculas y conservan los ceros a la izquierda.
El orden de las filas de `suministros.csv` fija el índice de cada casa y se
usa para desempatar puntajes.

## Archivos de entrada

| Archivo | Campos obligatorios | Campos opcionales | Clave única |
| --- | --- | --- | --- |
| `suministros.csv` | `id_suministro` (texto no vacío), `id_transformador` (texto, celda vacía si se desconoce) | | `id_suministro` |
| `lecturas.csv` | `id_suministro` (texto), `periodo` (AAAA-MM), `kwh_facturado` (número) | `lectura_estimada` (booleano), `id_medidor` (texto) | `id_suministro` y `periodo` |
| `macromedicion.csv` | `id_transformador` (texto no vacío), `periodo` (AAAA-MM), `kwh_entrada` (número) | | `id_transformador` y `periodo` |
| `denuncias.csv` | `id_suministro` (texto), `fecha` (AAAA-MM-DD) | | `id_suministro` y `fecha` |
| `inspecciones.csv` | `id_suministro` (texto), `fecha` (AAAA-MM-DD), `resultado` (`positivo` o `negativo`) | `tipo` (texto) | `id_suministro` y `fecha` |

`suministros.csv` debe tener al menos una fila. `macromedicion.csv` puede
omitirse. Para las demás tablas sin registros, mandá el encabezado. Los
suministros y transformadores referenciados tienen que figurar en
`suministros.csv`. Consolidá los partes repetidos de un mismo día antes de
exportar. El lector rechaza claves repetidas, incluidas las filas idénticas.

Los kWh deben ser finitos, no negativos y estar dentro del rango de
`float32`. Para el booleano se aceptan `true/false`, `1/0` y
`sí/si/no`, sin distinguir mayúsculas. En los campos opcionales, la columna
ausente o la celda vacía representa un dato desconocido. Una lectura
estimada informada cuenta como factura. El indicador de estimación, el
medidor y el tipo de inspección no intervienen en el puntaje.

## Calendario y corte semanal

La semana de planificación empieza un lunes. En el calendario `real` el
mes abierto es el mes de ese lunes. La semana de una fecha se obtiene
contando bloques de siete días desde la fecha base, que también es lunes.
Se pueden usar datos anteriores a la base. Por defecto la base es
`2024-01-01`.

En `simulador`, la semana `w` empieza `7 × w` días después de la base y
su mes abierto es el mes de la base desplazado `w × 12 // 52` meses. Esto
puede diferir del mes civil del lunes sintético. El exportador fecha las
denuncias y visitas en el lunes sintético de su semana y etiqueta la
facturación según el mes sintético. Para leer ese episodio hay que usar
`--calendario simulador` y la misma fecha base. Durante el primer mes
sintético, el consumo visible es el de ese primer mes, tal como se
entrega en la observación del pueblo antes de su primer cierre.

El corte de inspecciones es estricto: entran las fechadas antes del lunes
de planificación. Las inspecciones de ese lunes quedan para la planificación
siguiente. La facturación y la macromedición reales se toman del mes
inmediatamente anterior al abierto. Como los CSV no incluyen fecha de
publicación, la cooperativa debe enviar para cada corte las facturas y
macromediciones que ya estén disponibles.

Para las denuncias, el corte admite todas las recibidas hasta el lunes
inclusive. La señal `denuncia_semana` usa los siete días terminados en
ese lunes (desde el martes previo). Los acumulados de 4 y 12 semanas
usan bloques consecutivos de siete días que también terminan el lunes y
cuentan como máximo una denuncia por casa y bloque. Así quedan incluidas
las denuncias que el simulador hace visibles al abrir la semana. Para
armar la lista real, la exportación del lunes debe incluir las denuncias
recibidas hasta el momento del armado.

## Observación al comenzar la semana

La matriz tiene una fila por suministro y 14 columnas, en el mismo orden
que `Pueblo.nombres_features` en producción.

| Feature | Cómo se calcula |
| --- | --- |
| `consumo_facturado_kwh` | Factura del mes visible en `lecturas.csv`. Vale 0 si falta esa factura. |
| `consumo_facturado_promedio_transformador_kwh` | Media de las facturas presentes del mismo transformador en el mes visible, incluidos los ceros registrados. Para un suministro sin transformador se usa su propia factura visible. Si la zona no tiene facturas visibles, vale 0. |
| `visitada_esta_semana` | Arranca en 0 para todas las casas. Todas están disponibles en la foto de apertura. |
| `denuncia_semana` | Indicador de al menos una denuncia en el bloque definido arriba. |
| `antecedente_positivo` | Indicador de algún resultado positivo anterior al corte. |
| `tasa_hallazgos_zona` | (Hallazgos previos del transformador + 1) / (Inspecciones previas del transformador + 20). Sin transformador se usa el prior 1/20. |
| `balance_transformador_kwh` | Entrada del último mes cerrado × 0,93 (pérdida técnica de 7 %) menos la suma de las facturas de ese transformador y mes. Vale 0 si no está disponible. |
| `balance_disponible` | Indicador de entrada registrada y factura de todos los suministros identificados en ese transformador y mes cerrado. Sin mes cerrado, sin transformador o sin macromedición, vale 0. |
| `inspeccion_sin_hallazgo_reciente` | Si la última inspección fue negativa, vale 1 en la semana siguiente a esa inspección y baja 1/26 cada semana hasta 0. Un positivo posterior borra la memoria negativa. |
| `cambio_consumo_propio` | Factura del último mes cerrado dividida por la media de las facturas anteriores del suministro. Vale 1 cuando falta la factura del último mes cerrado o no hay una media anterior positiva. |
| `denuncias_4_semanas` | Cantidad de bloques con alguna denuncia de los últimos 4 bloques, incluido el del lunes. |
| `denuncias_12_semanas` | Igual que el anterior, con 12 bloques. |
| `anios_desde_hallazgo` | Semanas desde el último positivo divididas por 52, con tope 1. Sin hallazgo, vale 1. |
| `inspecciones_previas` | Cantidad de inspecciones registradas antes del corte, con tope 8. |

Las fechas de inspección de distintos días cuentan por separado aunque
caigan en la misma semana. La última se determina por fecha. Para el
episodio sintético se exporta la entrada efectiva como (balance del
simulador + suma de las facturas exportadas) / 0,93. Así el cálculo del
lector recupera el balance que vio la política, incluido el ruido
sorteado. La entrada reconstruida sirve para la ida y vuelta y puede
diferir de la entrada física del simulador.

## Lista semanal

`lista_semana.csv` contiene `semana` (lunes, AAAA-MM-DD), `orden` (entero
desde 1), `id_suministro` y `id_transformador` (texto), `puntaje`
(número) y `motivo` (texto, por ahora vacío). El orden es por puntaje
descendente, con desempate por la posición en `suministros.csv`.
Se aplican los pesos de `configs/historial_produccion.yaml` directamente
al puntaje. Se generan hasta tres visitas por defecto, ajustables con
`--visitas`.

## Reporte de calidad

El reporte genera `reporte_calidad.md` y `reporte_calidad.csv`. En el CSV
hay una fila por indicador y período. Un período vacío identifica un
total y un valor vacío indica que el indicador no se pudo calcular.

- El porcentaje de estimadas usa como denominador las lecturas con
  `lectura_estimada` informada. Los ceros se cuentan sobre las facturas
  registradas y un mes faltante corta una racha de ceros.
- Se registra un cambio de medidor cuando dos lecturas sucesivas con
  `id_medidor` informado tienen distinto valor. Las lecturas intermedias
  sin identificador se saltean.
- Para el volumen se cuentan todas las denuncias registradas de lunes a
  domingo, cada 1000 suministros del padrón. Se incluyen las semanas
  intermedias sin denuncias entre el primer y el último parte fechado de
  denuncia o inspección.
- Las inspecciones se agrupan por mes civil de su fecha. El acierto es
  positivos / inspecciones registradas. Si la exportación no trae
  ningún resultado negativo, se omite el acierto de todo el reporte y
  se muestra un aviso destacado. Los meses sin inspecciones tampoco
  tienen acierto.
- La cobertura de macromedición usa como denominador todos los
  transformadores identificados por cada mes entre la primera y la
  última factura, incluidos los meses intermedios. Mide si se informó
  la entrada. Para usarla en el balance también hacen falta las facturas
  de la zona.

## Comandos

Desde la raíz del repositorio:

```sh
python scripts/exportar_pueblo.py --salida outputs/pueblo_exportado
python scripts/reporte_calidad.py outputs/pueblo_exportado --salida outputs
python scripts/lista_semana.py outputs/pueblo_exportado --calendario simulador --semana 2024-02-05
```

El exportador usa por defecto el pueblo de producción de dos años y la
variante estocástica `prod_e005`. Para una exportación de la cooperativa
usá la carpeta que contiene sus CSV y el calendario `real`, que es el
predeterminado para la lista.
