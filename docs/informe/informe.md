# A qué casas mandar a inspeccionar por robo de energía: RL offline con un historial sesgado

**I404 Aprendizaje por Refuerzo — Proyecto final, 2026**
Martin Bianchi, Joaquin Szterensus, Matias Lein — Código: github.com/joacoszterensus/robo-energia-rl

**Resumen.** Una cooperativa eléctrica tiene que elegir qué casas inspeccionar por robo de energía, y solo
cuenta con un historial sesgado por su propio criterio. Implementamos IQL desde cero y lo comparamos con
imitación (BC), DQN offline, un clasificador supervisado con top-k y el criterio actual, en un simulador
calibrado con datos públicos. Con las mismas visitas, IQL encuentra 23,5 ± 1,9 infractores más que el
criterio en 2 años (+67 %). Un clasificador con la regla de no volver a casas ya inspeccionadas sin
hallazgo encuentra igual o más infractores y obtiene mejor resultado económico. DQN, el argmax de Q y la
logística sin esa regla quedan por debajo del azar: extrapolan a casas que el historial no cubre.

## 1. Introducción

Las cooperativas eléctricas pierden energía por robo: hay usuarios que adulteran el medidor y otros que
se conectan a la red sin pasar por él. Para encontrarlos mandan cuadrillas a inspeccionar casas, pero
solo pueden revisar una fracción chica por año (entre 5 y 10 %), y hoy eligen a dónde ir por zona,
denuncias y reincidencia. Con ese criterio aciertan entre 13 y 25 de cada 100 visitas (Tabla 1).

La forma habitual de mejorar esa elección es entrenar un clasificador con las inspecciones pasadas [1] y mandar las cuadrillas a las casas de mayor probabilidad. El problema
es que las etiquetas solo existen donde la cooperativa ya decidió ir: el historial está sesgado por su
propio criterio, y un modelo puede ordenar bien esas casas y equivocarse con las que nunca se visitaron.
Tampoco se pueden probar estrategias nuevas en la calle para ver cuál funciona.

Por eso planteamos el problema como aprendizaje por refuerzo offline: aprender una política de
inspección solo a partir del historial, sin salir a probar. Usamos IQL [2],
que mejora la política del historial sin evaluar acciones que el historial no contiene. Como no hay
datos públicos que digan quién roba, construimos un simulador calibrado para medir cada política contra
la verdad.

## 2. Objetivos

Nos propusimos:

1. Implementar desde cero, en PyTorch y sin librerías de RL, **IQL** [2],
   un método de RL offline, y compararlo con imitar el historial (BC), con Q-learning offline sin
   correcciones (DQN) y con la alternativa estándar: un **clasificador supervisado que manda a las
   casas de mayor probabilidad** (top-k), como pidió la cátedra.
2. Construir un simulador donde se sepa la verdad (quién roba) para poder medir políticas que nunca
   se probaron, con cada número justificado como dato o como supuesto.
3. Entender **por qué** fallan los métodos que fallan y qué decide la recompensa.

## 3. El ambiente

### 3.1 El pueblo

Un pueblo tiene 2.000 casas conectadas a 100 transformadores de 20 casas. Cada semana se hacen 3
inspecciones (el 7,8 % de las casas por año). **Un paso es una visita** y un episodio son 2 años
(312 pasos). El descuento es 1 dentro de la semana y 0,98 entre semanas.

Cada casa tiene un consumo mensual. Las que roban pagan menos de lo que consumen de dos maneras:
adulterando el medidor (factura menos) o conectándose a la red sin medidor (ese consumo no se registra).
La cooperativa ve la factura de cada mes cerrado y, una vez por mes, el **balance del transformador**:
lo que entró menos lo facturado, menos un 7 % de pérdidas técnicas y con ruido de medición. Por
ejemplo, si en una zona sin robo entran 5.000 kWh y se facturan 4.650, el balance da cerca de cero; si
una casa consume 150 kWh sin pasar por el medidor, el balance sube a unos 150 kWh, pero no dice qué casa
fue.

Cuando una inspección encuentra un robo, la cooperativa cobra la mitad de lo robado en los últimos
12 meses, la casa deja de robar 26 semanas y después vuelve con probabilidad 0,5. Además, por cada 3
robos encontrados en un transformador, un vecino deja de robar 8 semanas. Para que el problema no se
"vacíe", aparecen infractores nuevos y la cantidad total se mantiene estable.

### 3.2 De dónde sale cada número

La Tabla 1 indica, para cada parámetro del simulador, si es un dato publicado, un supuesto o un valor
calibrado.

**Tabla 1.** Parámetros del simulador y su origen.

| Parámetro | Valor | Origen |
|---|---|---|
| Acierto del criterio actual | 13 a 25 de cada 100 visitas | **Dato.** Jujuy 13,4 %; Comodoro Rivadavia 17,5 % en un operativo; EPE Santa Fe 25,1 %. Es el objetivo de la calibración |
| Visitas por año | 7,8 % de las casas | **Dato aproximado.** Las cooperativas revisan entre 5 y 10 % por año |
| Pérdidas técnicas | 7 % de la energía que entra | **Dato de una distribuidora** (DESA declara 7,6 %) |
| Casas que roban | 5 % | **Supuesto** (fijo; la calibración ajustó denuncias y peso de la zona) |
| Robo con medidor | Por defecto factura el 65 % de lo que consume. Con `recetas_robo: tdd2022`, cada tramo de robo sortea una de 4 recetas de TDD2022 llevadas al mes | **Dato** (rango 0,1–0,8 de TDD2022 [3]) **+ supuesto** (cómo se pasa de horas a meses) |
| Robo sin medidor | 30 % de la energía robada | **Supuesto.** En Misiones 75 de cada 100 actas fueron sin medidor (cuenta actas, no energía) |
| Efecto sobre los vecinos | 3 hallazgos ⇒ 1 vecino deja 8 semanas | **Dato de otro servicio** (licencia de TV [4]); la duración es supuesto |
| Infractor encontrado | Deja de robar 26 semanas y vuelve con prob. 0,5 | **Supuesto**; no hay datos publicados de reincidencia |
| Cobro hacia atrás | Mitad de hasta 12 meses | **Supuesto** dentro del rango de los reglamentos (Córdoba y Entre Ríos: 1 año; Bariloche: 4) |
| Denuncias | Por semana, 0,30 si roba y 0,05 si no | **Calibrado** para que el criterio actual acierte ≈ 19 % |
| Consumos | Sintéticos (lognormal, estacionalidad ±18 %). Con `fuente_consumos: ecd_uy`, hogares reales de Uruguay | **Supuesto** / **Dato** (ECD-UY [5]) |
| Tarifa y costo de visita | 150 ARS/kWh y 30.000 ARS | **Supuesto.** Una cooperativa cordobesa recuperó 36,5 M ARS por 117.787 kWh en 2025/26 (≈ 310 ARS/kWh) |

Las conclusiones valen para este simulador y bajo estos supuestos.

### 3.3 Qué ve la política (POMDP) y qué decide

La política no sabe quién roba. De cada casa ve 9 números: la factura del último mes cerrado, el
promedio de su transformador, si hay denuncia esta semana, si alguna vez se le encontró robo, la tasa
de hallazgos de su zona, el balance de su transformador (y si ya hay uno disponible), si ya fue elegida
esta semana y una **memoria de inspección sin hallazgo** que vale 1 la semana siguiente a una
inspección negativa y se apaga en 26 semanas. La acción es elegir **una** casa entre las disponibles;
las 3 de la semana se eligen de a una y sin repetir.

### 3.4 El historial

Generamos 2 años de visitas en 50 pueblos de entrenamiento y 10 de test (otras semillas) con el
criterio actual: puntaje = 2·denuncia + reincidencia + 2·tasa de la zona − 2·memoria (la tasa entra como 0,1·tasa/0,05), elegido con
un softmax casi determinista, más una fracción **ε** de visitas al azar. Con ε = 5 % el criterio
acierta 19,1 visitas de cada 100 en entrenamiento y 18,7 en test, dentro del rango publicado.
Guardamos la probabilidad con que se eligió cada visita.

### 3.5 Recompensa

La recompensa con la que entrenamos es **simple**: +1 si la visita encuentra un robo y −0,1 si no.
El simulador también calcula una recompensa **económica**: lo cobrado menos el costo de la visita
menos la energía perdida por todo el pueblo en el mes que se cierra. En la sección 6.4 (E6) comparamos
las dos y una tercera, lo cobrado por visita.

## 4. Métodos

Todos usan la misma red y las mismas features normalizadas con estadísticas solo de entrenamiento.

**Red tipo Deep Sets.** Como la cantidad de casas cambia y el orden no importa, cada red resume el
pueblo con la media y el máximo de una transformación por casa, y puntúa cada casa con
`f(casa, resumen, visitas restantes)`. Así Q(s, i), V(s) y la política π(i | s) son invariantes a
reordenar las casas (lo verificamos con tests).

**IQL.** Entrena dos Q con objetivo `r + γ·V(s')`. Aprende V con regresión por expectil τ (τ = 0,7)
sobre el mínimo de las dos Q objetivo en las acciones del historial, y extrae la política con regresión
ponderada por ventaja: peso `exp(β·(Q − V))` con ese mismo mínimo, β = 10 y tope 100. Nunca evalúa Q en acciones que
no están en el historial. **BC** maximiza la verosimilitud de las acciones del historial. **DQN
offline** usa el objetivo `r + γ·max Q(s', ·)` sobre todas las casas, sin corrección. Entrenamos
10.000 pasos con lotes de 64 y 3 semillas.

**Clasificador + top-k.** El enfoque habitual en detección de robo es supervisado [1]. Usamos regresión logística y gradient boosting (scikit-learn) que predicen si una casa
visitada tenía robo, entrenados con las visitas del historial. La política va siempre a la casa
de mayor probabilidad (`prob`) o de mayor probabilidad × energía esperada a cobrar (`valor`). Se ajustan
con 40 pueblos del historial y los otros 10 quedan de validación (IQL, BC y DQN usan los 50). La regla
práctica de **no volver a una casa inspeccionada sin hallazgo en las últimas 26 semanas** (`sin revisita`)
la aplicamos como envoltorio a cualquier política, sin reentrenar.

**Referencias.** Azar, el criterio actual y un oráculo que conoce la verdad.

**Términos.** Llamamos **aciertos** a las visitas con hallazgo cada 100 visitas, y **casa limpia** a una
casa inspeccionada sin hallazgo en las últimas 26 semanas. El **argmax de Q** es la política que elige
la casa de mayor Q. Para las políticas de π reportamos dos modos: **greedy** (la casa de mayor
probabilidad) y **muestreada** (se sortea según π). Decimos que una política cae en un **bucle** cuando
vuelve una y otra vez a casas limpias (sección 7).

**Evaluación.** Cada política corre en vivo los 10 pueblos de test, 2 años. Reportamos aciertos,
infractores distintos encontrados, porcentaje de tramos de robo encontrados, kWh cobrados y
**resultado neto**: lo cobrado, menos el costo de las visitas, menos la energía que pierde todo el
pueblo, valuada a la tarifa. Como todas las políticas corren en los mismos pueblos, las comparamos con
la **diferencia pareada por pueblo**: promediamos las semillas dentro de cada pueblo y damos el IC del
95 % con t de 9 gl. Un ± junto a una diferencia entre políticas es ese IC; junto a un valor absoluto,
el desvío entre las 3 semillas.

## 5. Desarrollo y callejones sin salida

- **12/11.** Tema aprobado. La cátedra pidió pensar bien cómo simular la adulteración del medidor y el
  efecto sobre los vecinos, y comparar contra supervisado + top-k.
- **19/11. Pueblo v0 y balance.** En tres pueblos de la primera versión del simulador, el azar encontró 4,5 robos cada 100 visitas, una
  regla fija 18,2 y el oráculo 100. La regla subía su acierto **volviendo a las mismas casas** (69 de 85
  aciertos fueron reinspecciones): encontró menos infractores distintos (16) que el azar (20). Fue la
  primera señal de que "acertar más" y "encontrar más" no son lo mismo. El balance separa zonas con y
  sin robo (mediana −0,5 kWh contra 137 kWh), pero las distribuciones se solapan.
- **20/11. Pueblo de juguete.** Para depurar IQL armamos un pueblo de 50 casas donde se sabe cuál es la
  mejor política posible con lo observable. **Callejón:** IQL y DQN no pasaban de 37–43 % cuando la mejor
  regla daba 50 %. El problema no era el método: sin una feature que recuerde "la inspeccioné y estaba
  limpia", toda política determinista desempata igual y vuelve cada semana a las mismas casas honestas.
  La mejor regla, con el mismo desempate, cayó de 50 % a 25,5 %. Agregamos esa memoria: la mejor regla
  posible subió a 65 % e IQL llegó a 57 % (BC 36 %). Elegimos β = 10 con la cuenta de cuánto tiene que pesar una buena
  acción para ganarle a la favorita del historial.
- **20/11. Dinámica y recompensa económica.** Con freno, vecinos, reposición y cobro, la recompensa
  económica quedó dominada por la energía perdida del pueblo entero, imputada a la visita que cierra
  el mes. Decidimos entrenar con la recompensa simple y dejar la pregunta para un experimento (E6).
- **24/11. Historial calibrado y normalización.** Calibramos denuncias y peso de zona con una regla
  fijada antes de mirar resultados. Con features crudas BC acertaba 1,4 % (peor que el azar);
  normalizadas, 10–13 %.
- **24/11. argmax de Q debajo del azar.** Caso de la sección 7.
- **25/11.** Corrida completa en GCP (E1–E4, 36 modelos).
- **29/11.** Clasificador + top-k, métricas económicas, recetas de TDD2022, consumos reales de ECD-UY y
  experimento de recompensa.
- **03/12. Evaluación pareada.** Intervalos por pueblo en lugar de entre semillas, y la regla de no
  revisitar aplicada a todas las políticas: es el experimento discriminante de la sección 7.

## 6. Resultados

### 6.1 E1: todos los métodos con ε = 5 %

La Tabla 2 compara todas las políticas en la corrida `20261125T143946Z_pueblo_e005_2` (3 semillas) y con
el clasificador, todos entrenados con el historial de ε = 5 % (`e005`) y reevaluados en los mismos 10 pueblos de test (`outputs/results/e1_pareado.md`).

**Tabla 2.** E1. Entre paréntesis, diferencia contra el criterio ± IC95 pareado.

| Política | Aciertos cada 100 visitas | Infractores distintos (2 años) | Tramos encontrados |
|---|---:|---:|---:|
| Azar | 5,2 (−13,5 ± 1,7) | 15,6 (−19,5 ± 2,7) | 14,3 % |
| Criterio actual | 18,7 | 35,1 | 37,3 % |
| BC muestreada | 18,9 (+0,2 ± 1,4) | 36,0 (+0,9 ± 2,2) | 37,6 % |
| DQN offline | 1,0 (−17,6 ± 1,6) | 3,2 (−31,9 ± 3,0) | 3,1 % |
| Argmax de Q de IQL | 1,3 (−17,4 ± 1,9) | 3,9 (−31,2 ± 3,0) | 3,7 % |
| IQL greedy | 24,6 (+6,0 ± 2,0) | 47,0 (+11,9 ± 3,6) | 43,4 % |
| **IQL muestreada** | **30,1 (+11,5 ± 1,2)** | **58,6 (+23,5 ± 1,9)** | **48,2 %** |
| Top-k (prob): logística / GBM | 1,2 / 13,0 | 3,6 / 40,5 | 3,4 / 29,2 % |
| *Con la regla de no revisitar:* | | | |
| DQN offline | 14,4 (−4,3 ± 2,4) | 41,6 (+6,5 ± 4,9) | 30,8 % |
| Argmax de Q de IQL | 23,7 (+5,0 ± 2,3) | 73,9 (+38,8 ± 5,9) | 43,7 % |
| IQL muestreada | 30,9 (+12,2 ± 1,6) | 63,1 (+28,0 ± 2,5) | 49,5 % |
| Top-k logística (prob) | 27,1 (+8,5 ± 2,9) | 61,8 (+26,7 ± 7,2) | 46,5 % |
| Top-k GBM (prob) | 24,3 (+5,6 ± 2,0) | 75,3 (+40,2 ± 5,5) | 44,0 % |
| Oráculo | 100 | 193 | 83,1 % |

IQL muestreada encuentra 23,5 ± 1,9 infractores distintos más que el criterio actual con las mismas
visitas (+67 %) y acierta 11,5 ± 1,2 puntos más. BC imita al criterio, como se espera: su diferencia no se
distingue de cero. DQN, el argmax de Q y la logística sin reglas extra quedan **por debajo del azar**, y el
GBM, por debajo del criterio (sección 7). Con la regla de no volver a una casa limpia, los que eligen por
el máximo se recuperan: el clasificador acierta 24–27 % y el argmax de Q de IQL, 23,7 %; DQN, solo en
parte (14,4 %). IQL muestreada
casi no cambia con la regla (30,1 → 30,9 %) porque ya no iba a casas limpias (sección 8): lo aprendió del
historial, mientras que al clasificador hubo que escribírselo. Los modelos supervisados son
deterministas, así que las 3 semillas dan lo mismo y su intervalo refleja solo la variación entre pueblos.

**Acertar más no es encontrar a más.** Contra los clasificadores con la regla, IQL muestreada acierta
más (+3,0 ± 2,6 puntos contra la logística, +5,8 ± 2,3 contra el GBM), pero encuentra igual o menos
infractores distintos (−3,2 ± 6,3 y −16,7 ± 6,0): parte de sus aciertos son reincidentes a los que
vuelve (sección 8). Si el objetivo es encontrar más infractores distintos, el clasificador con la regla es
tan bueno o mejor; si es acertar por visita, gana IQL.

**El clasificador depende de que el historial tenga visitas al azar.** Con ε = 0, aun sin revisitar,
el clasificador cae a 10,5–11,3 % (el criterio da 19,4 %), mientras IQL muestreada se mantiene en 29 %.
Sin exploración, casi todas las visitas etiquetadas tienen denuncia y el clasificador no aprende a ordenar
casas que el criterio nunca eligió.

Con más visitas al azar (ε = 20 %) o sin efecto vecinos, la logística sin revisita acierta 27,1–27,6 %.
Sin la regla, la logística cae en el bucle con todos los historiales (91–98 % de sus visitas van a casas
limpias), y el boosting solo con ε = 5 %. Que caiga o no depende de detalles del historial que el AUC no
muestra.

**¿No alcanzaba con una regla?** Probamos tres reglas escritas a mano con lo que IQL elige más:
reincidentes, factura baja frente al transformador y balance del transformador. Los pesos se fijaron
antes de correr. Ninguna supera al criterio sin visitas al azar (20,2 %); la mejor da 19,4 %. Con las
mismas features, pesos aprendidos del historial (logística sin revisita) llegan a 27,1 % e IQL a 30,1 %.
La comparación justa de IQL contra el criterio es entonces +9,9 puntos (+49 %): el criterio actual
pierde 1,5 puntos por sus visitas al azar. Límite: son tres reglas; un experto podría escribir una
mejor.

**¿Y en términos económicos?** Repetimos E1 en la VM con las métricas económicas. Es otro
entrenamiento de los mismos métodos, por eso IQL muestreada acierta 30,4 % y no 30,1 % (corrida
`20261130T022529Z_pueblo_e005`). La Tabla 3 muestra los totales de 2 años. El resultado neto es negativo para
todas, incluso el oráculo: incluye la energía que pierde todo el pueblo y, con la tarifa y el costo
provisorios, lo cobrado no alcanza a pagar las visitas. La comparación entre políticas vale; el signo
del resultado, no.

**Tabla 3.** Resultado económico de E1 en 2 años.

| Política | Aciertos | kWh cobrados | Resultado neto |
|---|---:|---:|---:|
| Oráculo | 100 % | 47.055 | −26,0 M ARS |
| Logística por valor, sin revisita | 24,3 % | **42.421** | **−32,1 M ARS** |
| GBM por valor, sin revisita | 20,6 % | 38.870 | −33,3 M ARS |
| IQL muestreada | **30,4 %** | 28.745 | −37,3 M ARS |
| Criterio actual | 18,7 % | 19.392 | −39,3 M ARS |
| Azar | 5,2 % | 8.573 | −42,7 M ARS |

En términos económicos ganan los clasificadores que ordenan por probabilidad × energía esperada y no
revisitan: aciertan menos, pero van a casas que roban más. La ventaja se acumula pareja durante los 2
años: semana a semana, la logística por valor le saca al criterio +7,2 M al final, IQL +2,0 M y el
oráculo +13,3 M; no hay un despegue tardío. IQL se entrenó para acertar; la sección 6.4 muestra qué pasa
si se lo entrena para cobrar.

### 6.2 E2: valor estimado contra retorno real

DQN estima Q ≈ 117 para sus elecciones y su retorno real es −8,4: sobreestima en 125. El argmax de Q de
IQL también sobreestima (+16). En cambio, las políticas de IQL **subestiman**: Q ≈ 5–6 contra un
retorno real de 13–19 (Figura 1). Proponemos dos explicaciones. Con τ = 0,7, V se acerca al valor de las
acciones del historial, no al de la política mejorada. Y la observación no dice cuántas semanas quedan:
Q queda casi plano en todo el episodio, mientras que el retorno real baja de ≈ 30 a 0. Es consistente
con que Q aprenda un promedio en el tiempo del valor del historial: el retorno del criterio baja de 14
a 0 y su promedio ronda 7. Se podría probar agregando las semanas restantes como feature.

![E2: valor estimado (Q) contra retorno real a lo largo del episodio, por política](../../outputs/figures/e2_valor_20261125T143946Z_pueblo_e005_2.png)

### 6.3 E3 y E4: sensibilidad

**E3 (τ y vecinos).** Con τ ∈ {0,5; 0,7; 0,9} y con o sin efecto vecinos, IQL muestreada queda entre
30,1 y 30,7 %. El efecto vecinos casi no cambia el historial (mueve el acierto del criterio menos de
1 punto), así que tampoco cambia lo que se aprende.

**E4 (ε).** Con ε = 0, 5 y 20 %, IQL muestreada queda en 29,0, 30,1 y 30,1 % (Figura 2). El criterio y
BC bajan con más azar (19,4 → 16,7 y 19,6 → 17,3). El argmax de Q de IQL mejora mucho con ε = 20 %
(1,3 → 10,8 %): con más visitas al azar hay más soporte en la zona donde extrapolaba. En términos
económicos el cuadro cambia: IQL muestreada queda entre −37,6 y −39,1 M ARS con cualquier ε, cerca del
criterio (−38,5 a −40,0 M). La logística que ordena por valor llega a −32,1 M, pero solo si el historial
tiene visitas al azar: con ε = 0 cae a −37,9 M.

![E4: aciertos según la fracción ε de visitas al azar del historial](../../outputs/figures/e4_epsilon.png)

### 6.4 E6: diseño de la recompensa

Entrenamos IQL con tres recompensas, cada una escalada para que tenga el mismo desvío que la simple:
- la simple (+1 por hallazgo, −0,1 por visita vacía);
- el cobro de la visita (tarifa × kWh cobrados − costo de la visita);
- la económica, que además resta la pérdida del pueblo al cierre de cada mes.

**Tabla 4.** E6. IQL muestreada entrenado con cada recompensa (2 años).

| IQL muestreada entrenado con… | Aciertos | kWh cobrados | Pérdida del pueblo (kWh) | Resultado neto (2 años) |
|---|---:|---:|---:|---:|
| Recompensa simple | **30,4 %** | 28.745 | 215.114 | −37,3 M ARS |
| Cobro de la visita | 27,0 % | **34.738** | **192.234** | **−33,0 M ARS** |
| Económica | 19,3 % | 21.328 | 216.224 | −38,6 M ARS |
| Criterio actual | 18,7 % | 19.392 | 218.964 | −39,3 M ARS |

Pagarle por kWh cobrados hace que IQL priorice a los que más roban (Tabla 4). Acierta 3,5 puntos menos,
pero recupera 21 % más energía en total (412 kWh por hallazgo contra 303), baja la pérdida del pueblo y es la
mejor de las tres en resultado neto. Queda cerca de los clasificadores por valor (−32,1 M), sin
superarlos.

La recompensa económica, que parecía la "correcta", empeora todo. En el historial tiene correlación
0,06 con lo que pasa en la visita: la pérdida del pueblo cargada al cierre del mes depende de todas las
casas, no de la elegida, y para Q es ruido. **La lección es de diseño: la recompensa tiene que medir lo
que la acción controla.**

### 6.5 E5 y E7: recetas de robo de TDD2022 y consumos reales

TDD2022 define 6 formas de adulterar un medidor horario. Si la cooperativa lee una vez por mes, dos
no cambian la suma del mes (reportar el promedio e invertir el orden de las lecturas), así que no son
robo para ella. Las otras cuatro sí (Figura 3): una fracción fija entre 0,1 y 0,8, cortes de algunas
horas o días, una fracción distinta cada mes y una fracción del consumo típico, que deja la factura
plana.

![Las cuatro recetas de robo de TDD2022 que cambian la factura mensual, sobre un hogar](../../outputs/figures/recetas_robo.png)

**E5: recetas de robo.** Con las recetas, el criterio acierta lo mismo (18,7 %), porque no mira el
consumo. IQL, en cambio, sube (Tabla 5):

**Tabla 5.** E5. Aciertos cada 100 visitas con consumos sintéticos.

| Aciertos cada 100 visitas | Robo de fracción fija | Recetas | Recetas + cambio de consumo propio |
|---|---:|---:|---:|
| Criterio | 18,7 | 18,7 | 18,7 |
| BC muestreada | 18,9 | 18,9 | 18,5 |
| IQL muestreada | 30,1 | 36,0 | **37,1** |
| Argmax de Q de IQL | 1,3 | 5,5 | 25,5 ± 6,6 |

Con consumos sintéticos, la ventaja de IQL crece con robos más variados: encuentra el doble de
infractores distintos que el criterio (72 contra 35). La feature de cambio de consumo propio suma poco a
la política, pero saca bastante al argmax de Q del bucle (5,5 → 25,5 %, con mucha variación entre
semillas).

**E7: consumos reales.** Reemplazamos los consumos sintéticos por series mensuales de 10.000 hogares
uruguayos de ECD-UY. Los pueblos de entrenamiento y los de test usan hogares distintos (6.000 y 4.000).
El historial tiene las mismas visitas y los mismos hallazgos; cambia lo que ve la política.

**Tabla 6.** E7. Aciertos cada 100 visitas con consumos sintéticos y reales.

| Aciertos cada 100 visitas | Sintético, robo fijo | Sintético, recetas | Real, robo fijo | Real, recetas |
|---|---:|---:|---:|---:|
| Criterio | 18,7 | 18,7 | 18,7 | 18,7 |
| BC muestreada | 18,9 | 18,5 | 19,4 | 18,5 |
| IQL muestreada | 30,1 | 37,1 | **28,9** | 29,6 |
| Argmax de Q de IQL | 1,3 | 25,5 | 6,7 | 2,9 |

Con consumos reales, IQL sigue 10 puntos arriba del criterio (Tabla 6): 56 infractores distintos contra
35, y +6,9 M ARS en 2 años. **Lo que no se sostiene es la mejora de las recetas.** En una casa honesta
real, la factura cae por debajo de 0,65 × su media en el 14 % de los meses (vacaciones, casa vacía, meses
en 0); en el consumo sintético, en el 1,5 %. Con consumos reales, que la factura baje deja de ser una
señal limpia de robo. Es una explicación consistente con esos números; no la probamos aparte. Leemos E5
como una cota optimista y E7 como el número más parecido a un pueblo real.

## 7. Caso de diagnóstico: el argmax de Q elige peor que el azar

**Síntoma.** En la prueba corta del pueblo grande (corrida `20261125T012127Z_pueblo_e005`, commit
`f6dac96` del PR #27, que entró a `main` como `52b41aa`), la política que elige la casa de mayor Q acertó
2,9 % (DQN) y 3,7 % (IQL), contra 5,2 % del azar. Con más entrenamiento empeoraba: DQN pasó de 2,5 % a
1.000 pasos a 0,6 % a 6.000, mientras el Q medio subía de 1,2 a 25 sin cota y las casas distintas
visitadas bajaban de 20 a 6. En la corrida completa la curva es la misma (Figura 4): el Q medio de DQN
crece sin cota hasta ≈ 70 a los 10.000 pasos, mientras el de IQL queda cerca de 6.

![Curvas de entrenamiento de la corrida completa: el Q medio de DQN crece sin cota](../../outputs/figures/curvas_20261125T143946Z_pueblo_e005_2.png)

**Hipótesis.** (1) Un bug en la red o en la normalización. (2) Sobreestimación de Q fuera de la
distribución del historial, que se realimenta. (3) Falta de entrenamiento.

**Experimentos discriminantes.** Comparamos la versión factorizada de la red contra la original en 512
estados (difieren en ≤ 1e-6) y el normalizador de los checkpoints con el del archivo (idénticos):
descarta (1). Más pasos empeoran: descarta (3). Para (2), miramos qué casas elige el argmax: tienen
memoria de inspección sin hallazgo ≈ 0,6, contra 0,03 en las acciones del historial. La combinación
"memoria alta y sin antecedente" aparece en **3 de 15.600** acciones del historial. En el historial,
memoria alta casi siempre viene con antecedente positivo y acierta la mitad de las veces (frenados que
vuelven), y Q extrapola "memoria ⇒ bueno". Se arma un bucle: visita negativa → memoria 1 → Q la vuelve a
elegir. En un pueblo de test DQN visitó solo 22 casas distintas y repitió una 91 veces. Dentro de la
distribución Q sí aprendió: AUC 0,65 (DQN) y 0,75 (IQL) sobre las acciones del historial.

**El mismo síntoma en el clasificador.** El clasificador supervisado cae en la misma trampa por la misma
razón (sesgo de selección: solo hay etiquetas donde el criterio fue). La regresión logística le da
coeficiente +5,3 a la memoria y pasa el 98 % de sus visitas en casas con memoria alta y sin
antecedente: acierta 1,2 %, menos que el azar, aunque su AUC en las visitas del historial es 0,77.
Con la regla de no volver a casas limpias vuelve a 27,1 %.

**El experimento que separa soporte de aprendizaje.** Si Q no hubiera aprendido nada, prohibirle las
casas limpias no la salvaría. Reevaluamos los mismos checkpoints, sin reentrenar, con esa regla: el
argmax de Q de IQL pasa de 1,3 % a 23,7 % (+5,0 ± 2,3 puntos sobre el criterio) y encuentra 73,9
infractores distintos; DQN pasa de 1,0 % a 14,4 %. Q ordena bien las casas que el historial cubre; lo que
falla es tomar el máximo en la zona que no cubre. DQN se recupera menos, consistente con que su objetivo
`max Q(s', ·)` propaga la sobreestimación (E2: +125) también a las casas con soporte (hipótesis).

**Lección.** Un buen AUC en el historial no dice nada de lo que pasa cuando la política elige casas
que el historial no cubre. IQL evita el bucle porque su política solo pondera acciones del historial;
su propio argmax de Q cae igual. Antes de comparar métodos hay que mirar **adónde va** cada política,
no solo cuánto acierta.

## 8. Qué aprendió la política

Volvimos a correr las políticas en los pueblos de test y anotamos las features de cada casa elegida
(71.760 visitas; corrida `20261130T031712Z_comportamiento_20261130T022529Z_pueblo_e005`). La Tabla 7 y
la Figura 5 resumen qué casas elige cada una.

**Tabla 7.** Características de las casas que elige cada política.

| | Criterio | IQL muestreada | Argmax de Q / DQN |
|---|---:|---:|---:|
| Visitas con denuncia | 95 % | 100 % | 7–8 % |
| Visitas a casas con robo encontrado antes | 29 % | 48 % | 0 % |
| Visitas a casas limpias | 0,2 % | **0 %** | **97 %** |
| Factura / promedio del transformador (mediana) | 0,88 | **0,70** | 0,29–0,34 |
| Balance del transformador (kWh) | 87 | **165** | 156–365 |
| Aciertos en primeras visitas | 16,6 % | **36,9 %** | — |
| Aciertos en revisitas | 22,8 % | 23,7 % | — |

![Qué casas elige cada política: visitas a casas limpias, factura relativa y balance del transformador](../../outputs/figures/p4_comportamiento.png)

**Lo que aprendió IQL.** Entre las casas con denuncia, IQL va a las de factura baja frente a su
transformador y a las de transformadores con faltante: dos señales que el criterio no usa. Vuelve a los
reincidentes (el 97 % de sus revisitas son a casas con robo encontrado) y nunca a casas limpias. Dos
tercios de su ventaja vienen de elegir mejor casas nuevas (+24 hallazgos por episodio) y el tercio
restante, de volver más a reincidentes (+13). Las reglas de la sección 6.1 usaban las mismas señales con
pesos fijados a mano y no superaban al criterio: lo que suma IQL es cómo las combina.

**Los que fallan buscan lo mismo en el lugar equivocado.** El argmax de Q y DQN van a facturas todavía más
bajas, pero de casas limpias: 9 casas distintas por episodio. Es el bucle de la sección 7 visto desde las
casas elegidas.

**Una explicación nuestra que no se sostuvo.** Atribuíamos la ventaja de la muestreada sobre la greedy
(30,4 contra 24,0 %) a que sortear reparte el esfuerzo entre más casas. Las dos visitan casi las mismas
casas distintas (159 y 161). La diferencia está en el acierto de las primeras visitas (36,9 contra
28,3 %), y todavía no sabemos por qué.

## 9. Conclusiones

- Con el mismo cupo de visitas, IQL aprendido solo del historial sesgado encuentra 23,5 ± 1,9
  infractores más que el criterio actual en 2 años (+67 %) y acierta 11,5 ± 1,2 puntos más. El resultado
  se sostiene con ε entre 0 y 20 % y con τ entre 0,5 y 0,9. Aprendió a mirar la factura frente al
  transformador y el balance, que el criterio ignora.
- IQL acierta más que un clasificador con la regla de no revisitar, pero no encuentra más infractores
  distintos: vuelve a los reincidentes. Lo que sí hace sin ayuda es no volver a casas limpias, una regla
  que al clasificador hubo que escribirle.
- Si el objetivo es el resultado económico y no los aciertos, un clasificador que ordena por energía
  esperada con la regla de no revisitar es tan bueno o mejor que IQL, incluso entrenado para cobrar.
- Los métodos que eligen por el máximo de una estimación aprendida del historial (DQN, el argmax de Q y
  la logística top-k) caen por debajo del azar por extrapolar en una zona sin datos. La causa es el
  sesgo de selección del historial, no la red: con la regla de no revisitar, el argmax de Q de IQL pasa
  de 1,3 a 23,7 %.
- La recompensa tiene que medir lo que la acción controla: pagar por kWh cobrados mejora el resultado
  económico; cargar la pérdida del pueblo lo empeora.
- Con consumos reales de hogares uruguayos, IQL sigue 10 puntos arriba del criterio (28,9 contra
  18,7 %). La mejora extra que daban las recetas de robo con consumos sintéticos (hasta 37 %) desaparece:
  el consumo real cae por sí solo mucho más seguido y una factura baja dice menos.
- **Límites.** Todo es simulado; los parámetros sin dato (reincidencia, efecto vecinos, tarifa y costo)
  pueden cambiar el ranking económico. Usamos 3 semillas por método y 10 pueblos de test, así que las
  diferencias chicas entre métodos quedan dentro de los intervalos. Un paso siguiente sería probarlo con
  el historial real de una cooperativa, comparando contra lo que ya encontraron con el mismo número de
  visitas.

## Referencias

[1] P. Jokar, N. Arianpoo y V. Leung, "Electricity theft detection in AMI using customers' consumption
patterns", *IEEE Trans. Smart Grid*, vol. 7, n.º 1, 2016, doi: 10.1109/TSG.2015.2425222.

[2] I. Kostrikov, A. Nair y S. Levine, "Offline reinforcement learning with implicit Q-learning",
arXiv:2110.06169, 2021.

[3] S. Zidi et al., "Theft detection dataset for benchmarking and machine learning based classification
in a smart grid environment", *J. King Saud Univ. – Comput. Inf. Sci.*, 2023,
doi: 10.1016/j.jksuci.2022.05.007. Datos: Mendeley Data c3c7329tjj, v3.

[4] J. Rincke y C. Traxler, "Enforcement spillovers", *Rev. Econ. Stat.*, vol. 93, n.º 4, 2011.

[5] J. P. Chavat, S. Nesmachnow, J. Graneri y G. Alvez, "ECD-UY, detailed household electricity
consumption dataset of Uruguay", *Sci. Data*, vol. 9, art. 21, 2022.
