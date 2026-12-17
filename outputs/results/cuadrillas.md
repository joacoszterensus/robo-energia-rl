# Cuadrillas por zona y barrido de transformador

Validación de `prod_e005`. Pueblos 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047, 1048, 1049. Semillas de los modelos 0, 1, 2. Modelos en `20261217T224627Z_datos46_base/modelos`.

SUPUESTOS. 5 transformadores contiguos por zona, 20 casas por transformador, 6 unidades por jornada, 1 por visita y 1 por cambio de zona. Las jornadas tienen 6 lugares y la referencia sin restricciones tiene 3.

Medias por pueblo en el episodio completo, con las semillas de modelo promediadas primero por pueblo. El saldo suma `r_economica` (cobro menos visitas y pérdida imputada al cierre de mes). Los IC95 son márgenes de diferencias pareadas por pueblo.

| Puntuador | Estrategia | Visitas | Hallazgos | kWh cobrados | Saldo (ARS) | Infractores distintos | Cambios de zona por jornada | Jornadas barridas | Δ hallazgos vs. libre | Δ saldo vs. libre (ARS) | Δ saldo vs. zona (ARS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| criterio | referencia_3 | 312,0 | 61,8 | 16.574 | -41.338.407 | 44,0 | 1,72 | 0,0 | -5,3 ± 3,4 | +666.939 ± 278.276 | — |
| criterio | libre | 361,5 | 67,1 | 17.651 | -42.005.346 | 47,1 | 1,83 | 0,0 | — | — | — |
| criterio | zona | 535,6 | 86,7 | 24.924 | -44.541.116 | 61,6 | 0,85 | 0,0 | +19,6 ± 5,0 | -2.535.770 ± 747.122 | — |
| criterio | barrido_0 | 620,6 | 52,2 | 23.681 | -49.238.769 | 44,4 | 0,03 | 99,0 | -14,9 ± 4,5 | -7.233.423 ± 772.961 | -4.697.653 ± 769.025 |
| criterio | barrido_100 | 620,6 | 52,2 | 23.681 | -49.238.769 | 44,4 | 0,03 | 99,0 | -14,9 ± 4,5 | -7.233.423 ± 772.961 | -4.697.653 ± 769.025 |
| criterio | barrido_200 | 620,6 | 52,2 | 23.681 | -49.238.769 | 44,4 | 0,03 | 99,0 | -14,9 ± 4,5 | -7.233.423 ± 772.961 | -4.697.653 ± 769.025 |
| criterio | barrido_400 | 594,1 | 67,8 | 25.912 | -47.073.090 | 50,1 | 0,29 | 69,9 | +0,7 ± 7,7 | -5.067.744 ± 1.202.882 | -2.531.974 ± 1.140.722 |
| criterio | barrido_800 | 536,4 | 88,1 | 25.482 | -44.349.027 | 62,6 | 0,84 | 2,9 | +21,0 ± 5,5 | -2.343.680 ± 721.516 | +192.090 ± 393.681 |
| logistica | referencia_3 | 312,0 | 78,8 | 27.330 | -37.616.117 | 60,9 | 1,30 | 0,0 | -14,5 ± 2,8 | +258.130 ± 790.464 | — |
| logistica | libre | 397,4 | 93,3 | 32.569 | -37.874.247 | 71,6 | 1,64 | 0,0 | — | — | — |
| logistica | zona | 599,7 | 106,7 | 37.636 | -41.274.011 | 82,6 | 0,23 | 0,0 | +13,4 ± 6,2 | -3.399.764 ± 862.272 | — |
| logistica | barrido_0 | 568,8 | 66,9 | 29.532 | -45.447.089 | 57,0 | 0,02 | 99,0 | -26,4 ± 5,7 | -7.572.842 ± 977.134 | -4.173.078 ± 992.587 |
| logistica | barrido_100 | 568,8 | 66,9 | 29.532 | -45.447.089 | 57,0 | 0,02 | 99,0 | -26,4 ± 5,7 | -7.572.842 ± 977.134 | -4.173.078 ± 992.587 |
| logistica | barrido_200 | 568,8 | 66,9 | 29.532 | -45.447.089 | 57,0 | 0,02 | 99,0 | -26,4 ± 5,7 | -7.572.842 ± 977.134 | -4.173.078 ± 992.587 |
| logistica | barrido_400 | 581,1 | 90,4 | 34.828 | -43.029.727 | 71,8 | 0,11 | 55,4 | -2,9 ± 7,1 | -5.155.480 ± 1.160.849 | -1.755.716 ± 1.155.116 |
| logistica | barrido_800 | 599,8 | 107,0 | 37.952 | -41.390.181 | 82,9 | 0,22 | 1,9 | +13,7 ± 5,4 | -3.515.933 ± 1.020.217 | -116.170 ± 331.422 |
| gbm | referencia_3 | 312,0 | 115,3 | 19.832 | -36.266.108 | 75,1 | 1,88 | 0,0 | -4,7 ± 2,1 | +217.207 ± 333.676 | — |
| gbm | libre | 332,9 | 120,0 | 20.648 | -36.483.315 | 77,4 | 1,98 | 0,0 | — | — | — |
| gbm | zona | 509,4 | 144,8 | 26.698 | -39.009.649 | 92,9 | 1,10 | 0,0 | +24,9 ± 5,0 | -2.526.335 ± 1.010.352 | — |
| gbm | barrido_0 | 568,3 | 69,7 | 30.376 | -44.976.838 | 60,2 | 0,05 | 99,0 | -50,3 ± 5,9 | -8.493.524 ± 1.253.881 | -5.967.189 ± 1.413.279 |
| gbm | barrido_100 | 568,3 | 69,7 | 30.376 | -44.976.838 | 60,2 | 0,05 | 99,0 | -50,3 ± 5,9 | -8.493.524 ± 1.253.881 | -5.967.189 ± 1.413.279 |
| gbm | barrido_200 | 568,3 | 69,7 | 30.376 | -44.976.838 | 60,2 | 0,05 | 99,0 | -50,3 ± 5,9 | -8.493.524 ± 1.253.881 | -5.967.189 ± 1.413.279 |
| gbm | barrido_400 | 532,7 | 114,1 | 30.285 | -40.565.946 | 82,0 | 0,55 | 55,2 | -5,9 ± 5,3 | -4.082.632 ± 1.009.323 | -1.556.297 ± 1.216.276 |
| gbm | barrido_800 | 509,1 | 143,6 | 26.568 | -38.886.670 | 92,2 | 1,09 | 1,9 | +23,6 ± 5,1 | -2.403.355 ± 1.037.183 | +122.980 ± 438.557 |

Las filas `barrido_N` barren si el balance del último mes cerrado supera N kWh. Las restantes métricas e IC95 están en el CSV, junto con las filas por jornada y por pueblo.
