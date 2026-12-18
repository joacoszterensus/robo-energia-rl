# Despliegue simulado por rondas (#47)

Evaluación en validación. El criterio sin azar promedió 18.69 % de aciertos.
Cada celda promedia pueblos y semillas de modelo. Las diferencias de aciertos son pareadas por pueblo.
Cobertura estimada con un logit condicional ajustado sobre hasta 2 semanas por pueblo del historial acumulado (propensión > 5e-05).
Las referencias para las diferencias de cobertura en el CSV usan el historial inicial.

| Ronda | Estrategia | ε política | Control | Aciertos % | Δ criterio (pp) | Δ ronda 0 (pp) | Infractores distintos | Neto (ARS) | Cobertura % |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | gbm | 0 | congelado | 36.83 | +18.14 | +0.00 | 75.00 | -36,270,217 | 21.54 |
| 0 | gbm | 0 | produccion | 36.83 | +18.14 | +0.00 | 75.00 | -36,270,217 | 21.54 |
| 0 | gbm | 0 | propio | 36.83 | +18.14 | +0.00 | 75.00 | -36,270,217 | 21.54 |
| 0 | gbm | 0.05 | propio | 35.96 | +17.28 | +0.00 | 73.60 | -36,479,914 | 20.90 |
| 0 | iql | 0 | congelado | 36.03 | +17.34 | +0.00 | 86.30 | -36,004,379 | 17.72 |
| 0 | iql | 0 | produccion | 36.03 | +17.34 | +0.00 | 86.30 | -36,004,379 | 17.72 |
| 0 | iql | 0 | propio | 36.03 | +17.34 | +0.00 | 86.30 | -36,004,379 | 17.72 |
| 0 | iql | 0.05 | propio | 35.29 | +16.60 | +0.00 | 84.90 | -36,161,485 | 17.05 |
| 1 | gbm | 0 | congelado | 36.83 | +18.14 | +0.00 | 75.00 | -36,270,217 | 21.54 |
| 1 | gbm | 0 | produccion | 37.28 | +18.59 | +0.45 | 75.40 | -36,588,828 | 22.15 |
| 1 | gbm | 0 | propio | 41.19 | +22.50 | +4.36 | 83.90 | -34,991,271 | 100.00 |
| 1 | gbm | 0.05 | propio | 39.68 | +20.99 | +3.72 | 80.40 | -35,571,649 | 100.00 |
| 1 | iql | 0 | congelado | 36.03 | +17.34 | +0.00 | 86.30 | -36,004,379 | 17.72 |
| 1 | iql | 0 | produccion | 36.07 | +17.38 | +0.04 | 86.07 | -35,715,488 | 17.96 |
| 1 | iql | 0 | propio | 36.99 | +18.30 | +0.96 | 85.83 | -36,350,013 | 100.00 |
| 1 | iql | 0.05 | propio | 35.96 | +17.28 | +0.67 | 83.23 | -36,826,797 | 100.00 |
| 2 | gbm | 0 | congelado | 36.83 | +18.14 | +0.00 | 75.00 | -36,270,217 | 21.54 |
| 2 | gbm | 0 | produccion | 38.14 | +19.46 | +1.31 | 76.90 | -36,217,861 | 23.91 |
| 2 | gbm | 0 | propio | 42.88 | +24.20 | +6.06 | 86.70 | -34,429,976 | 100.00 |
| 2 | gbm | 0.05 | propio | 40.90 | +22.21 | +4.94 | 82.70 | -35,221,771 | 98.78 |
| 2 | iql | 0 | congelado | 36.03 | +17.34 | +0.00 | 86.30 | -36,004,379 | 17.72 |
| 2 | iql | 0 | produccion | 35.69 | +17.01 | -0.33 | 84.77 | -35,860,008 | 16.13 |
| 2 | iql | 0 | propio | 38.68 | +19.99 | +2.65 | 88.07 | -35,857,276 | 98.94 |
| 2 | iql | 0.05 | propio | 38.48 | +19.80 | +3.19 | 88.57 | -35,750,276 | 92.95 |
| 3 | gbm | 0 | congelado | 36.83 | +18.14 | +0.00 | 75.00 | -36,270,217 | 21.54 |
| 3 | gbm | 0 | produccion | 38.46 | +19.78 | +1.63 | 77.40 | -36,054,747 | 23.17 |
| 3 | gbm | 0 | propio | 42.24 | +23.56 | +5.42 | 85.50 | -34,754,561 | 99.46 |
| 3 | gbm | 0.05 | propio | 41.51 | +22.82 | +5.54 | 84.80 | -34,880,150 | 100.00 |
| 3 | iql | 0 | congelado | 36.03 | +17.34 | +0.00 | 86.30 | -36,004,379 | 17.72 |
| 3 | iql | 0 | produccion | 36.09 | +17.40 | +0.06 | 85.43 | -35,999,361 | 15.78 |
| 3 | iql | 0 | propio | 38.96 | +20.28 | +2.94 | 88.90 | -35,661,618 | 98.89 |
| 3 | iql | 0.05 | propio | 38.92 | +20.24 | +3.63 | 89.90 | -35,818,133 | 98.09 |

## Primera ronda con menos aciertos que el criterio

- gbm, ε = 0 (congelado) — no cae en las rondas evaluadas.
- gbm, ε = 0 (produccion) — no cae en las rondas evaluadas.
- gbm, ε = 0 — no cae en las rondas evaluadas.
- gbm, ε = 0.05 — no cae en las rondas evaluadas.
- iql, ε = 0 (congelado) — no cae en las rondas evaluadas.
- iql, ε = 0 (produccion) — no cae en las rondas evaluadas.
- iql, ε = 0 — no cae en las rondas evaluadas.
- iql, ε = 0.05 — no cae en las rondas evaluadas.
