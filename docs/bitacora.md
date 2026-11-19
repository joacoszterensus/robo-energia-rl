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
