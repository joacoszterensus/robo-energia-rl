# Propuesta de piloto: lista semanal de inspecciones por pérdidas no técnicas

Documento para una distribuidora o cooperativa eléctrica. Resume qué ofrecemos, qué evidencia tenemos hoy, qué datos
necesitamos y cómo mediríamos si funciona. Todo lo cuantitativo sale de `docs/bitacora.md`; acá se cita la entrada.

## El problema

Las cuadrillas visitan pocas casas por semana y la mayoría de las visitas no encuentra nada. Con la forma de elegir
habitual (denuncias, antecedentes, zona) los aciertos publicados están en 13–16 % (EJESA 13,4 %, EPE 13 %), y los
sistemas con aprendizaje automático que se publicaron llegan a 20–31 % (bitácora, 2026-12-16). Cada visita que no
encuentra nada es un día de cuadrilla que no recupera energía.

## Qué entregamos

1. **Una lista semanal** con las casas a inspeccionar, ordenadas por prioridad, y **el motivo de cada visita** en
   palabras simples, comparado con las candidatas que quedaron cerca. Por ejemplo: "Factura en 0,23 del promedio de su
   transformador (las siguientes: 0,58). Su consumo cayó a 0,64 de su promedio (las siguientes: 1,04)". Quien arma la
   lista puede justificar cada visita y corregirla con lo que sabe de la calle (`docs/contrato-datos.md`, #49).
2. **Un reporte de calidad de los datos** antes de entrenar nada: lecturas estimadas, consumos en cero, cambios de
   medidor, si hay inspecciones negativas registradas, volumen de denuncias y acierto actual por mes.
3. **La jornada armada por zona** (opcional): agrupar las visitas de la semana por cercanía para que la cuadrilla haga
   más visitas en el mismo día (#48).

Los dos motores se entrenan y corren en una computadora común, **sin GPU y sin mandar datos afuera** (IQL tarda menos
de media hora en una notebook; el GBM, minutos). Los motivos salen de plantillas, no de un modelo de lenguaje.

## Qué evidencia tenemos hoy

Todo esto es en un **simulador** de un pueblo de 2.000 casas con robo por medidor adulterado y conexión directa,
denuncias, balance por transformador y cuadrillas de 3 visitas por semana, calibrado contra datos públicos de UTE,
EPE, EJESA y OCEBA. Los modelos se eligen en pueblos de validación y la cifra final se mide una sola vez en pueblos
de test reservados, con la configuración congelada antes de mirarlos.

Probamos dos motores que aprenden del historial de inspecciones: un **clasificador** (GBM), que estima la probabilidad
de encontrar robo en cada casa, y **aprendizaje por refuerzo** (IQL), que aprende qué visita rinde más contando también
lo que destapa para las semanas siguientes. Aciertos por visita:

| Escenario | Elección actual (criterio) | Refuerzo (IQL) | Clasificador (GBM) |
|---|---:|---:|---:|
| 1,25 % de casas que roban, con focos por zona (lo más parecido a los datos públicos), **test** | 9,0 % | 14,7 % | 16,0 % |
| 5 % de casas que roban, todos los datos (validación) | 18,6 % | 35,9 % | 37,0 % |
| 5 %, sin registro de denuncias ni macromedición (validación) | 18,6 % | — | 29,3 % |

- **Los dos motores aciertan entre 1,6 y 2 veces más que la elección actual.** Con la prevalencia de los datos públicos,
  en test, eso son **11 a 13 infractores distintos más y unos 1,5 millones de pesos más por pueblo de 2.000 casas en
  dos años**, con las mismas 3 visitas por semana. Los pesos dependen de supuestos de tarifa y costo por visita que hay
  que confirmar con la cooperativa.
- Entre los dos motores no hay una diferencia clara: el GBM acierta algo más (1,4 ± 1,3 puntos) e IQL encuentra algo más
  de infractores distintos (+2,4 ± 2,6, sin confirmar). El GBM tiende a volver a las casas donde ya encontró robo; IQL
  reparte más las visitas.
- La relación entre la elección actual y el azar en el simulador (×3,4) coincide con la que midió UTE entre sus
  expertos y la tasa base (×3,3): es la primera validación externa del simulador (bitácora, 2026-12-16).
- Los dos motores dan el motivo de cada visita con el mismo método. IQL se apoya más en la caída del consumo propio y
  el GBM en la factura baja contra su transformador.

## Qué necesitamos de la cooperativa

| Dato | Para qué | Si falta |
|---|---|---|
| Inspecciones con fecha y resultado, **positivas y negativas**, idealmente más de 900 | Entrenar y medir | Con unas 300 la mejora es chica e incierta; sin negativas no se puede entrenar |
| Facturación mensual por suministro y transformador al que está conectado | Factura relativa y caída de consumo | Imprescindible |
| Denuncias o reclamos por suministro y fecha | Suma 5–6 puntos de acierto | Igual queda por encima de la elección actual |
| Macromedición mensual por transformador | Suma ≈ 4 puntos con el GBM | Igual queda por encima de la elección actual |

El formato está en `docs/contrato-datos.md`. Los identificadores pueden venir anonimizados (alcanza con que sean
estables). Los datos no salen de la máquina donde se procesan.

## Cómo se mide el piloto

Con el propio historial no se puede validar la lista antes de usarla (bitácora, OPE #47): hace falta medir en vivo.

1. **Fase 0 (2–3 semanas).** Reporte de calidad de la exportación y entrenamiento con el historial. Sin tocar la
   operación.
2. **Fase 1 (3 meses).** Se sortean semanas (o zonas) entre la lista nueva y la elección habitual. Métrica principal:
   hallazgos cada 100 visitas; secundarias: kWh recuperados, demora hasta encontrar a cada infractor.
3. **Desde el primer día** se registra qué lista originó cada visita y una franja chica al azar (1 de cada 20 visitas
   cuesta ≈ 0,7 hallazgos cada 100), que sirve para reentrenar sin que el sistema se cierre sobre sí mismo.

## Riesgos que conocemos

- Los aciertos absolutos del simulador dependen de supuestos que solo la cooperativa puede confirmar: costo por visita,
  tasa de denuncias, mezcla de tipos de robo, reincidencia.
- El historial real es de una sola red y lo generó la propia elección actual (sesgo de selección): por eso el piloto se
  mide en vivo.
- Si el inspector ve el motivo, el piloto deja de ser a ciegas: el motivo es para quien arma la lista.
