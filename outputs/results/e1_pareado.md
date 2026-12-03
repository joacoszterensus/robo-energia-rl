Media absoluta y, entre paréntesis, diferencia contra `criterio` ± IC95 pareado por pueblo (t de 9 gl sobre 10 pueblos de test; semillas promediadas dentro de cada pueblo).

| Política | Aciertos (%) | Infractores distintos | Tramos de robo encontrados (%) | Demora censurada (semanas) |
|---|---:|---:|---:|---:|
| `azar` | 5,2 (-13,5 ± 1,7) | 15,6 (-19,5 ± 2,7) | 14,3 (-23,0 ± 2,4) | 95,9 (+22,7 ± 2,8) |
| `criterio` | 18,7 | 35,1 | 37,3 | 73,2 |
| `oraculo` | 100,0 (+81,3 ± 1,6) | 193,0 (+157,9 ± 4,6) | 83,1 (+45,8 ± 2,0) | 23,4 (-49,9 ± 2,4) |
| `bc_greedy` | 8,8 (-9,8 ± 2,2) | 15,9 (-19,2 ± 3,5) | 21,7 (-15,6 ± 3,5) | 85,7 (+12,5 ± 3,5) |
| `bc_muestreada` | 18,9 (+0,2 ± 1,4) | 36,0 (+0,9 ± 2,2) | 37,6 (+0,4 ± 1,8) | 72,9 (-0,4 ± 2,3) |
| `bc_greedy_sin_revisita` | 9,1 (-9,6 ± 1,9) | 17,4 (-17,7 ± 3,3) | 22,2 (-15,1 ± 3,0) | 86,1 (+12,9 ± 3,1) |
| `bc_muestreada_sin_revisita` | 17,5 (-1,2 ± 1,8) | 34,2 (-0,9 ± 3,4) | 35,9 (-1,4 ± 2,3) | 75,3 (+2,0 ± 2,2) |
| `dqn_greedy` | 1,0 (-17,6 ± 1,6) | 3,2 (-31,9 ± 3,0) | 3,1 (-34,2 ± 2,2) | 101,0 (+27,8 ± 2,5) |
| `dqn_greedy_sin_revisita` | 14,4 (-4,3 ± 2,4) | 41,6 (+6,5 ± 4,9) | 30,8 (-6,5 ± 3,3) | 82,4 (+9,1 ± 3,7) |
| `iql_greedy` | 24,6 (+6,0 ± 2,0) | 47,0 (+11,9 ± 3,6) | 43,4 (+6,1 ± 2,3) | 67,0 (-6,3 ± 2,4) |
| `iql_muestreada` | 30,1 (+11,5 ± 1,2) | 58,6 (+23,5 ± 1,9) | 48,2 (+10,9 ± 1,7) | 63,9 (-9,3 ± 2,2) |
| `iql_argmax_q` | 1,3 (-17,4 ± 1,9) | 3,9 (-31,2 ± 3,0) | 3,7 (-33,5 ± 2,8) | 100,4 (+27,2 ± 3,2) |
| `iql_greedy_sin_revisita` | 25,7 (+7,0 ± 2,0) | 52,0 (+16,9 ± 3,9) | 44,8 (+7,5 ± 2,5) | 67,4 (-5,9 ± 2,8) |
| `iql_muestreada_sin_revisita` | 30,9 (+12,2 ± 1,6) | 63,1 (+28,0 ± 2,5) | 49,5 (+12,2 ± 2,2) | 64,4 (-8,8 ± 2,5) |
| `iql_argmax_q_sin_revisita` | 23,7 (+5,0 ± 2,3) | 73,9 (+38,8 ± 5,9) | 43,7 (+6,4 ± 2,9) | 73,3 (+0,1 ± 3,0) |
| `clf_logistica_prob` | 1,2 (-17,5 ± 2,1) | 3,6 (-31,5 ± 4,1) | 3,4 (-33,9 ± 3,5) | 100,7 (+27,4 ± 3,7) |
| `clf_logistica_valor` | 0,9 (-17,8 ± 1,4) | 2,8 (-32,3 ± 2,0) | 2,7 (-34,6 ± 1,7) | 101,9 (+28,6 ± 2,3) |
| `clf_logistica_prob_sin_revisita` | 27,1 (+8,5 ± 2,9) | 61,8 (+26,7 ± 7,2) | 46,5 (+9,2 ± 2,7) | 67,5 (-5,7 ± 3,2) |
| `clf_logistica_valor_sin_revisita` | 23,8 (+5,1 ± 1,6) | 73,9 (+38,8 ± 3,9) | 43,7 (+6,4 ± 1,9) | 74,3 (+1,1 ± 2,5) |
| `clf_gbm_prob` | 13,0 (-5,7 ± 1,5) | 40,5 (+5,4 ± 4,5) | 29,2 (-8,1 ± 2,1) | 83,5 (+10,2 ± 2,5) |
| `clf_gbm_valor` | 9,2 (-9,5 ± 1,4) | 28,7 (-6,4 ± 3,9) | 22,4 (-14,9 ± 1,8) | 87,7 (+14,5 ± 2,6) |
| `clf_gbm_prob_sin_revisita` | 24,3 (+5,6 ± 2,0) | 75,3 (+40,2 ± 5,5) | 44,0 (+6,7 ± 2,7) | 73,4 (+0,1 ± 2,8) |
| `clf_gbm_valor_sin_revisita` | 21,2 (+2,6 ± 2,6) | 66,2 (+31,1 ± 6,6) | 40,6 (+3,3 ± 3,2) | 76,1 (+2,9 ± 3,2) |

`iql_muestreada` menos cada clasificador con la regla de no revisitar (diferencia ± IC95 pareado):

| Contra | Aciertos (puntos) | Infractores distintos |
|---|---:|---:|
| `clf_logistica_prob_sin_revisita` | +3,0 ± 2,6 | -3,2 ± 6,3 |
| `clf_logistica_valor_sin_revisita` | +6,4 ± 1,2 | -15,3 ± 3,5 |
| `clf_gbm_prob_sin_revisita` | +5,8 ± 2,3 | -16,7 ± 6,0 |
| `clf_gbm_valor_sin_revisita` | +8,9 ± 2,0 | -7,6 ± 5,5 |
