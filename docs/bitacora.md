# Bitácora

Una entrada por cada problema, decisión o callejón sin salida. Sirve para el desarrollo cronológico
y para el caso de estudio de diagnóstico del informe, que pide síntoma con curva concreta, al
menos 2 hipótesis, experimento discriminante, evidencia con referencia a corridas/commits y lección.

## Plantilla

```
### AAAA-MM-DD — Título corto  (autor)

**Síntoma:** qué se vio (curva, número, gráfico en runs/...).
**Hipótesis:**
1. ...
2. ...
**Experimento discriminante:** qué corrimos para separar las hipótesis.
**Evidencia:** corridas `runs/...`, commit `abc1234`, issue #n.
**Conclusión / lección:** ...
```

---

### 2026-11-12 — Setup del repo  (Joaquin)

Estructura inicial, issues y milestones. Tema aprobado por el profe el 12/11. Pidió
especialmente: (1) pensar bien cómo simular a los que adulteran el medidor y el efecto sobre los
vecinos después de una inspección; (2) comparar contra supervisado + heurística top-k.

### 2026-11-19 — Qué puede ver una política (#1)

El oráculo necesita acceder a las etiquetas del simulador. Para evitar que esas
etiquetas lleguen a los métodos que aprenden del historial, `elegir` recibe solo
la observación. El diagnóstico queda en `info`. La observación que se guarda
antes de una visita debe conservar sus valores después de avanzar el ambiente.
Cada transición conserva su propio descuento y distingue un dato desconocido
de un cero en la recompensa económica y en la propensión.

El contrato, el registro de corridas y las pruebas se desarrollaron con asistencia
de Codex y un subagente GPT-6.2 Sol (xhigh).

### 2026-11-19 — Primer control del pueblo sintético (#4)

En el pueblo v0 fijamos el robo por casa durante las 52 semanas. La casa que
adultera el medidor factura el 65 % de su consumo. Elegimos esa fracción para
probar el mecanismo con una sola receta. La serie mensual es sintética.

Comparamos dos políticas en los mismos pueblos, uno por semilla (0, 1 y 2).
Con 100 infractores en 2.000 casas, el azar tiene una esperanza de 7,8 aciertos
en 156 visitas. El oráculo tiene que acertar todas, incluso al pasar de una semana
a la siguiente. Una visita repetida en una misma semana, una recompensa que no
coincida con el hallazgo o un solo fallo del oráculo invalidaría el control.

El azar consiguió 5, 9 y 7 hallazgos (21 de 468 visitas, 4,49 %). El oráculo
consiguió 156 por semilla, con retorno descontado 97,54. Puede volver a visitar
los mismos tres domicilios al cambiar la semana. El resultado respalda el
funcionamiento de la máscara y de la recompensa simple en este escenario.
La comparación económica entre métodos corresponde a E1.

La tabla se reproduce con [el notebook](../parte1_pueblo.ipynb). Las corridas de
control se hicieron con el código `31f24c1` y el árbol limpio.
[Resultados por semilla](../outputs/results/pueblo_v0.csv).
El simulador, las pruebas y el notebook se desarrollaron con asistencia de Codex
y un subagente GPT-6.2 Sol (xhigh).

### 2026-11-19 — Qué casas entran en el resumen de Deep Sets (#11)

Una casa ya visitada sigue aportando información sobre su transformador.
`RedQ`, `RedV` y `RedPolitica` resumen todas las casas por media y máximo
y reciben las visitas restantes de la semana. La máscara se aplica al elegir
la próxima casa. Al terminar el año, el ambiente devuelve una máscara vacía y
el indicador de fin permite al método cortar el cálculo del retorno.

Las pruebas verifican que reordenar las casas conserva V y reordena Q y las
probabilidades de la misma manera. También calculan gradientes en CPU para
16 pueblos de 2.000 casas. La implementación y las pruebas se desarrollaron
con asistencia de Codex y un subagente GPT-6.2 Sol (xhigh).

### 2026-11-19 — Comparar el azar con una regla fija de inspección (#14)

La unidad de comparación es una visita. Fijamos tres pueblos (semillas 0, 1 y
2), un año por pueblo y el mismo presupuesto de 156 visitas para cada política.
El azar y el oráculo sirven como referencias. Para la regla fija esperamos más
aciertos por visita que con el azar en estos tres pueblos, porque las denuncias
son informativas y las inspecciones pasadas permiten priorizar domicilios.
Volver a domicilios ya detectados también puede subir ese porcentaje. Por eso
registramos cuántos infractores distintos encuentra cada política.

Elegimos los parámetros antes de comparar. Por semana, la probabilidad de
denuncia es 0,15 si hay robo y 0,05 si no lo hay. El puntaje suma dos puntos por
denuncia, uno por antecedente positivo de la casa y la tasa histórica de
aciertos del transformador. Para esa tasa agregamos un acierto y 20 visitas
como punto de partida. El historial se actualiza al cierre de la semana. Estos
parámetros son supuestos de v0. La calibración con pueblos de entrenamiento
está prevista en #7.

Con el código `aa19847` y el árbol limpio, el azar tuvo 21 hallazgos en 468
visitas (4,49 %), la regla fija 85 (18,16 %) y el oráculo 468 (100 %).
El azar encontró 20 infractores distintos, la regla 16 y el oráculo 9. De los
85 aciertos de la regla, 69 fueron reinspecciones positivas. El aumento de
aciertos por visita convivió con una caída en la cantidad de infractores
descubiertos en estos tres pueblos. La persistencia del robo después de la
visita es un supuesto del simulador v0. [Tabla por semilla](../outputs/results/pueblo_v0.csv).

Se usó Codex con dos subagentes GPT-6.2 Sol (xhigh) para implementar y probar
las señales semanales, la regla y el conteo de domicilios distintos.

### 2026-11-19 — Cómo medir el robo sin medidor (#5)

Tomamos el 30 % como fracción de los kWh robados por cada infractor (opción A
de la issue). Sea C el consumo habitual que pasaría por el medidor. Con la
configuración de este experimento, el robo total S equivale al 35 % de C en
una casa infractora. El 70 % de S reduce la factura por adulteración y el otro
30 % se consume como carga adicional fuera del medidor. Así el segundo componente
aparece por primera vez al comparar lo que entra al transformador con lo facturado.

Usamos el 7 % de la energía entrante como pérdida técnica. Sumamos al balance un
error de media cero con desvío igual al 1 % de esa entrada. Elegimos ese nivel
como supuesto de simulación, del mismo orden que el faltante esperado en una
zona con pocos robos. Conservamos los balances negativos que pueden aparecer
por error de medición. La política recibe el último balance mensual cerrado
y una marca que indica si ya hay una lectura disponible.

Para el control mantuvimos 2.000 casas y las semillas 0, 1 y 2. Las agrupamos
en 100 transformadores de 20 casas para tener suficientes zonas con y sin
infractores dentro del mismo pueblo. A la prevalencia del 5 %, una zona de
100 casas casi siempre contiene algún infractor. Comparamos las distribuciones
de los doce balances mensuales de cada transformador. Esperamos una mediana
mayor en las zonas con robo en cada semilla y solapamiento entre ambos grupos.
Los meses de un mismo transformador comparten casas y se interpretan en conjunto.

Con el código `78aface` y el árbol limpio, la mediana fue de −0,5 kWh en las
108 zonas sin robo y de 137,0 kWh en las 192 zonas con robo (doce lecturas por
zona). El orden se mantuvo en cada semilla. Hay lecturas de ambos grupos en el
mismo rango, por lo que una inspección sigue siendo necesaria para identificar
una casa. El balance que corresponde a cada mes queda disponible una vez en
`info["balances_cerrados_kwh"]` para contabilizar la energía perdida en la
recompensa económica de #6. [Gráfico](../outputs/figures/balance_transformador.png).

Usamos Codex y subagentes GPT-6.2 Sol (xhigh) para implementar el mecanismo,
escribir pruebas y construir el diagnóstico.
