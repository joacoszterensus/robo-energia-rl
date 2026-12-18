# Evaluar antes de desplegar (#47, parte 1)

Ajuste en los pueblos 1000–1039 y evaluación en 1040–1049. La OPE de bandido usa los estados del historial
e ignora los cambios de estado que produciría la política objetivo. La verdad viene de episodios en vivo.
Las políticas de GBM y logística usan las tres semillas guardadas de la tanda de #46. Las temperaturas
operan sobre la probabilidad de hallazgo cruda. Las mezclas usan el criterio ε = 0 y GBM T = 0,05.
El límite top-k desempata por índice. Los modelos conservan la regla sin revisita.

Umbral de propensión 5e-05, tope de peso 20. «No sé» si la cobertura media queda por debajo de
90% o el tamaño efectivo de muestra (ESS) truncado cae por debajo de 100.
Es una regla de diagnóstico, incluso cuando la propensión es estimada. El CSV conserva IPS y DR también
en esos casos, con el error contra verdad y el margen IC95 pareado por pueblo.

## Propensión en validación

Log-loss de la elección observada y error relativo absoluto contra la propensión registrada de esa casa.
El logit con todas las señales y el que omite las denuncias usan ε conocido. El tercero lo ajusta.
La comparación con todo incluye la caída y el balance recortados que usa el criterio.

| Historial | Propensión | Log-loss | Error relativo medio | Mediano | ε ajustado |
|---|---|---:|---:|---:|---:|
| prod_e000 | verdadera | 1.748 | 0.00 % | 0.00 % | — |
| prod_e000 | todo | 1.748 | 2.12 % | 0.53 % | — |
| prod_e000 | sin_denuncias | 4.958 | 86.06 % | 79.50 % | — |
| prod_e000 | epsilon_desconocido | 1.748 | 2.12 % | 0.53 % | 0.0000 |
| prod_e005 | verdadera | 2.182 | 0.00 % | 0.00 % | — |
| prod_e005 | todo | 2.183 | 1.83 % | 0.41 % | — |
| prod_e005 | sin_denuncias | 5.024 | 50.33 % | 28.15 % | — |
| prod_e005 | epsilon_desconocido | 2.183 | 2.16 % | 0.69 % | 0.0526 |
| prod_e020 | verdadera | 3.085 | 0.00 % | 0.00 % | — |
| prod_e020 | todo | 3.086 | 1.55 % | 0.18 % | — |
| prod_e020 | sin_denuncias | 5.419 | 45.72 % | 13.65 % | — |
| prod_e020 | epsilon_desconocido | 3.086 | 2.22 % | 1.08 % | 0.1943 |

## Error de DR en puntos porcentuales

El asterisco marca «no sé» según el diagnóstico.

### prod_e000

| Política | Acierto vivo | Cobertura verdadera | DR verdadera | DR todo | DR sin denuncias | DR ε ajustado |
|---|---:|---:|---:|---:|---:|---:|
| criterio_e0 | 18.69 % | 99.8 % | +0.14 | +0.19 | -0.43 | +0.19 |
| criterio_t0.1 | 17.60 % | 90.0 % | -0.47 | -0.54 | -13.39 | -0.54 |
| criterio_topk | 19.81 % | 100.0 % | +2.93 | +3.03 | -7.41 | +3.03 |
| gbm_t0.02 | 36.87 % | 38.0 % | -3.73* | -3.39* | +8.49* | -3.39* |
| gbm_t0.05 | 31.94 % | 37.2 % | +0.80* | +1.12* | +13.98 | +1.12* |
| gbm_t0.1 | 24.31 % | 30.5 % | +2.02* | +2.34* | +20.52 | +2.34* |
| gbm_topk | 36.83 % | 38.2 % | -3.98* | -3.70* | +3.52* | -3.70* |
| logistica_t0.05 | 22.59 % | 37.9 % | +6.46* | +6.66* | +2.58 | +6.66* |
| logistica_topk | 32.12 % | 52.6 % | +9.25* | +9.44* | +12.07 | +9.44* |
| mezcla_0.25 | 27.86 % | 84.1 % | -5.21* | -5.02* | -2.81 | -5.02* |
| mezcla_0.5 | 31.06 % | 68.5 % | -4.63* | -4.34* | -3.90 | -4.34* |
| mezcla_0.75 | 32.16 % | 52.8 % | -2.35* | -2.09* | -3.40 | -2.09* |

### prod_e005

| Política | Acierto vivo | Cobertura verdadera | DR verdadera | DR todo | DR sin denuncias | DR ε ajustado |
|---|---:|---:|---:|---:|---:|---:|
| criterio_e0 | 18.69 % | 99.9 % | +0.90 | +0.89 | -11.38* | +0.89 |
| criterio_t0.1 | 17.60 % | 92.3 % | +1.39 | +1.28 | -12.56* | +1.29 |
| criterio_topk | 19.81 % | 100.0 % | +3.96 | +4.06 | -6.23* | +4.06 |
| gbm_t0.02 | 36.87 % | 41.5 % | -1.74* | -1.64* | +0.37* | -1.64* |
| gbm_t0.05 | 31.94 % | 40.4 % | +4.06* | +4.15* | +4.42* | +4.15* |
| gbm_t0.1 | 24.31 % | 33.6 % | +6.35* | +6.37* | +11.20* | +6.36* |
| gbm_topk | 36.83 % | 42.1 % | -3.38* | -3.28* | -1.01* | -3.28* |
| logistica_t0.05 | 22.59 % | 40.1 % | +11.49* | +11.43* | -1.99* | +11.46* |
| logistica_topk | 32.12 % | 51.5 % | +11.12* | +11.15* | +11.56* | +11.15* |
| mezcla_0.25 | 27.86 % | 85.0 % | -2.25* | -2.27* | -14.57* | -2.27* |
| mezcla_0.5 | 31.06 % | 70.1 % | -1.69* | -1.67* | -13.30* | -1.67* |
| mezcla_0.75 | 32.16 % | 55.3 % | +0.59* | +0.65* | -10.69* | +0.65* |

### prod_e020

| Política | Acierto vivo | Cobertura verdadera | DR verdadera | DR todo | DR sin denuncias | DR ε ajustado |
|---|---:|---:|---:|---:|---:|---:|
| criterio_e0 | 18.69 % | 100.0 % | +1.54 | +1.54 | -6.86 | +1.54 |
| criterio_t0.1 | 17.60 % | 100.0 % | +1.11 | +1.07 | -7.65 | +1.07 |
| criterio_topk | 19.81 % | 100.0 % | +3.10 | +3.11 | -6.28 | +3.12 |
| gbm_t0.02 | 36.87 % | 100.0 % | -7.79* | -7.79* | -6.89* | -7.80* |
| gbm_t0.05 | 31.94 % | 100.0 % | -2.92* | -2.91* | -0.41 | -2.92* |
| gbm_t0.1 | 24.31 % | 100.0 % | +0.76 | +0.72 | +8.28 | +0.72 |
| gbm_topk | 36.83 % | 100.0 % | -8.97* | -8.97* | -7.00* | -8.98* |
| logistica_t0.05 | 22.59 % | 100.0 % | +7.29 | +7.22 | +0.17 | +7.24 |
| logistica_topk | 32.12 % | 100.0 % | +6.89* | +6.82* | +8.74 | +6.82* |
| mezcla_0.25 | 27.86 % | 100.0 % | -4.26 | -4.29 | -12.49 | -4.29 |
| mezcla_0.5 | 31.06 % | 100.0 % | -5.46 | -5.51 | -13.55 | -5.51 |
| mezcla_0.75 | 32.16 % | 100.0 % | -4.79 | -4.82 | -12.70 | -4.83 |

## Tamaño de piloto

Varianza muestral por decisión de DR(mezcla_0.5) − DR(criterio_e0), con propensión conocida y
pesos sin recorte para el cálculo de precisión. Visitas totales = techo(1,96² × varianza / 0,05²).
Es la cuenta para un margen IC95 de 5 puntos bajo independencia entre visitas. La fracción ε del
total corresponde a la exploración uniforme. La correlación dentro de un pueblo y los pesos extremos
pueden aumentar el tamaño requerido. Este cálculo no fija la potencia ni corrige el cambio de estados.

| Historial | Varianza DR pareada | Visitas con propensión conocida | De ellas, al azar (esperadas, redondeadas) |
|---|---:|---:|---:|
| prod_e005 | 68.7616 | 105,658 | 5,283 |
| prod_e020 | 931.2183 | 1,430,895 | 286,179 |

En validación de prod_e005, el azar dio 5.42 % y el criterio dio 18.59 %.
Mandar 1 de cada 20 visitas al azar te cuesta 0.66 hallazgos esperados cada 100 visitas,
si cada reemplazo cuesta la diferencia medida de 13.17 puntos. Con 1 de cada 5, cuesta 2.63.
