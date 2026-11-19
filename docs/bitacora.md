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
