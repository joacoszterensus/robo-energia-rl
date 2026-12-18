# Bitácora

Registro de cada problema, decisión o callejón sin salida: qué vimos, qué probamos para entenderlo y cómo
lo resolvimos, con la corrida o el commit que lo respalda. Sirve para el desarrollo cronológico y el caso de
diagnóstico del informe, y para preparar la defensa: cada fila del mapa lleva a la entrada con el detalle.

## Mapa: problemas y cómo se resolvieron

| Problema | Cómo se resolvió | Entrada |
|---|---|---|
| El oráculo necesita la verdad, pero los métodos no pueden verla | `elegir` recibe solo la observación; la verdad queda en `info`. Cada transición guarda su descuento y distingue "desconocido" de cero | 19/11, qué puede ver una política |
| La cantidad de casas cambia y el orden no importa | Redes Deep Sets: resumen por media y máximo, máscara al elegir. Tests de invariancia a reordenar | 19/11, Deep Sets |
| Una regla fija "acertaba" volviendo a las mismas casas (69 de 85 aciertos) | Medir también infractores distintos, no solo aciertos por visita | 19/11, azar contra regla fija |
| Cómo ver el robo sin medidor | Balance mensual del transformador (entrada − facturado − 7 % técnico, con ruido). Separa zonas (−0,5 contra 137 kWh), pero no dice qué casa | 19/11, robo sin medidor |
| IQL y DQN no pasaban de 37–43 % en el juguete (la mejor regla daba 50 %) | No era el método: faltaba una feature de "inspeccionada sin hallazgo". Con esa memoria, IQL llega a 57 % | 20/11, políticas deterministas |
| Qué β usar en IQL | Cuenta de cuánto tiene que pesar una buena acción frente a la favorita del historial: β ≈ 12. β = 3 imita a BC, β = 30 satura el tope. Elegimos 10 | 20/11, β de IQL |
| La recompensa económica quedaba dominada por la pérdida del pueblo | Entrenar con la simple y dejar la pregunta para E6 | 20/11, dinámica y recompensa |
| Hacía falta un historial creíble | Criterio actual calibrado con una regla fijada antes de mirar: acierta 19,1 / 18,7 %, dentro del rango publicado (13–25 %) | 24/11, historial offline |
| Con features crudas BC acertaba 1,4 % (peor que el azar) | Normalizar con estadísticas solo de entrenamiento: 10–13 % | 24/11, pueblo grande |
| El argmax de Q elegía peor que el azar | Descartamos bug y falta de entrenamiento; era extrapolación a "memoria alta sin antecedente" (3 de 15.600 acciones del historial). Con la regla de no revisitar, el argmax de Q de IQL pasa de 1,3 a 23,7 % | 24/11, argmax de Q; 06/12 |
| El clasificador con AUC 0,77 acertaba 1,2 % | Mismo bucle por sesgo de selección. Con la regla de no revisitar, 27,1 %. Lección: buen AUC no es buena política | 29/11, clasificador + top-k |
| ¿Alcanza con reglas escritas a mano? | Tres reglas con pesos fijados antes de correr: ninguna supera al criterio. IQL suma por cómo combina las señales | 30/11, ¿alcanza con una regla? |
| ¿Con qué recompensa entrenar? | E6: la económica empeora (correlación 0,06 con la visita); la de cobro mejora la plata. La recompensa tiene que medir lo que la acción controla | 29/11, diseño de la recompensa |
| ¿La ventaja depende del robo de fracción fija o de los consumos sintéticos? | E5 (recetas de TDD2022): IQL sube a 36–37 %. E7 (consumos reales de ECD-UY): IQL sigue 10 puntos arriba, pero la mejora de las recetas desaparece | 29/11, recetas y ECD-UY |
| El informe tenía intervalos entre semillas, y la variación entre pueblos es mayor | Diferencia pareada por pueblo con IC95. IQL acierta más que el clasificador con la regla, pero encuentra igual o menos infractores distintos | 06/12, evaluación pareada |
| Se elegía mirando el test, e IQL no tenía validación | Protocolo de validación: ajuste con 40 pueblos, validación con 10 y test solo con una config congelada y commiteada | 14/12, protocolo de validación |
| El cupo fijo reponía ladrones al encontrarlos e inspeccionar no bajaba el robo | Entrada y salida de ladrones (λ, μ) sin cupo; λ calibrada para 5 % ± 1 con el criterio | 14/12, entrada y salida de ladrones |
| Denuncias demasiado buenas (125 por semana; el criterio acertaba con ellas y IQL ordenaba 120 casas) y ladrones idénticos | Tipo (medidor o colgado) e intensidad Beta por casa; denuncias según el tipo a 0,5 por 1000 usuarios por semana (supuesto); criterio recalibrado con caída de consumo y balance | 14/12, robo distinto por casa (#58) |
| Desempates por índice y corridas que no coinciden | Desempate sorteado con semilla por (modelo, pueblo), modo determinista de torch y entorno registrado en cada corrida | 14/12, protocolo de validación |
| La red veía solo la denuncia de la semana y no sabía cuándo se encontró a un reincidente; el final del episodio cortaba el bootstrap | Historia por casa (denuncias en 4 y 12 semanas, años desde el hallazgo, inspecciones previas) y opción `truncar_final` | 14/12, historia de la casa (#59) |
| La Q de IQL no convergía en 10.000 pasos y no había cómo elegir el corte | Checkpoints cada 5.000 pasos, curva en validación y regla de corte fijada en la config; 100.000 pasos en GPU | 14/12, preparación para entrenar |

## Plantilla

```
### AAAA-MM-DD — Título corto
**Síntoma:** qué se vio (curva, número, gráfico en runs/...).
**Hipótesis:**
1. ...
2. ...
**Experimento discriminante:** qué corrimos para separar las hipótesis.
**Evidencia:** corridas `runs/...`, commit `abc1234`, issue #n.
**Conclusión / lección:** ...
```

Plantilla para cuando se elige en validación (una por versión del protocolo):

```
### AAAA-MM-DD — Qué se eligió en validación (versión vN)
**Historial:** variante, corrida del historial, commit. Ajuste: 40 pueblos (semillas); validación: 10 (semillas); test: (semillas).
**Comparador principal:** criterio_e0 (criterio sin azar).
**Elegido en validación:** pasos, β, τ, temperatura / modo (greedy o muestreada), umbral de "no inspeccionar", regla de no revisitar (sí/no), clasificador y variante.
**Corridas de validación:** runs/... (y `analizar_resultados.py pareada` contra criterio_e0).
**Config congelada:** configs/....yaml, `hash_config`, commit.
**Test (una sola vez):** corrida runs/..., fecha, resultado.
```

---

### 2026-11-12 — Setup del repo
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

### 2026-11-19 — Qué casas entran en el resumen de Deep Sets (#11)

Una casa ya visitada sigue aportando información sobre su transformador.
`RedQ`, `RedV` y `RedPolitica` resumen todas las casas por media y máximo
y reciben las visitas restantes de la semana. La máscara se aplica al elegir
la próxima casa. Al terminar el año, el ambiente devuelve una máscara vacía y
el indicador de fin permite al método cortar el cálculo del retorno.

Las pruebas verifican que reordenar las casas conserva V y reordena Q y las
probabilidades de la misma manera. También calculan gradientes en CPU para
16 pueblos de 2.000 casas.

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

### 2026-11-20 — Pueblo de juguete para depurar IQL (#10)
Necesitábamos un ambiente donde la mejor política fuera conocida para depurar
IQL sin referencia externa. El juguete tiene 50 casas, 3 visitas por semana y
10 semanas, y siempre hay 5 ladrones. Un ladrón encontrado deja de robar y otro
empieza en una casa al azar. La `senal` se enciende en el 80 % de los ladrones
y en el 10 % de las honestas. La `denuncia` se sortea cada semana con prob. 0,3
en todas las casas, así que no informa nada. El historial lo genera un criterio
que prioriza denuncias, con un 10 % de visitas al azar. Por construcción, imitar
el historial debería rendir poco y un método que aprende de las recompensas
debería acercarse a "visitar casas con señal todavía no inspeccionadas".

### 2026-11-20 — Las políticas deterministas se estancaban en el juguete (#12)
**Síntoma.** Con 3.000 y con 10.000 pasos, y con β ∈ {3, 10, 30} y
τ ∈ {0,5; 0,7; 0,9}, IQL no pasaba del 37,5 % de visitas con hallazgo. La
política "argmax de Q" de IQL tampoco pasaba del 39 %, y DQN llegaba al 43 %.
La regla óptima observable (casas con señal, desempate al azar) acertaba el
50 %. Con β = 3 y β = 10 la política de IQL daba exactamente los mismos números
que BC (35,3 %, retorno 7,98).

**Hipótesis.**
1. Q aprende mal: pocas visitas fuera del criterio de denuncias (ε = 10 %) y la
   red no generaliza a casas con señal y sin denuncia.
2. La extracción de la política (AWR) no se aleja de BC: con β chico los pesos
   son ≈ 1 y π copia el historial.
3. El estado es ambiguo: nada registra que una casa se inspeccionó y estaba
   limpia, así que una política determinista desempata siempre igual (menor
   índice) y vuelve cada semana a las mismas casas honestas con señal. La regla
   óptima no sufre esto porque desempata al azar.

**Experimento discriminante.** Correr la misma regla óptima observable con
desempate por índice en vez de al azar. Si la hipótesis 3 es cierta, tiene que
caer al nivel de los métodos aprendidos sin tocar ninguna red.

**Evidencia.** La regla óptima pasó de 50,3 % a 25,5 % de aciertos solo por
cambiar el desempate (50 episodios de test). Agregamos la feature
`inspeccionada_limpia`, que el diseño ya preveía ("resultados de inspecciones
pasadas"). Con 3.000 pasos y semilla 0, el argmax de Q de IQL subió a 64,9 % y
DQN a 61,8 %, ambos cerca de la nueva óptima observable (62,7 %). Los números
idénticos entre BC e IQL se explican porque las features son binarias: dos
políticas que ordenan igual las 32 combinaciones eligen las mismas casas.
Barridos en commit `126d191` (PR #23, en `main` como `382102a`).

**Lección.** Antes de tocar hiperparámetros, verificar que la mejor política
posible con *esas* observaciones rinde lo que creemos, evaluándola con el mismo
desempate que usan los métodos. **Para el pueblo grande (#8):** hoy las features
solo guardan `antecedente_positivo`; falta una memoria de inspecciones sin
hallazgo, o la regla fija y los métodos van a repetir el mismo problema.

### 2026-11-20 — β de IQL en el juguete (#12)
Con la feature nueva y 3.000 pasos (semilla 0, ε = 10 %): β = 3 deja la
política igual a BC (38,7 %), β = 10 llega a 56,5 % (τ = 0,7) y 57,2 %
(τ = 0,9), y β = 30 vuelve a caer a 38,8 %. Con β = 30, el 12 % de los pesos
AWR toca el tope de 100: las acciones buenas y las regulares pesan lo mismo y
se pierde la señal. Con ε = 10 % la acción favorita del historial tiene prob.
≈ 0,9 y una casa al azar ≈ 0,002, así que π necesita exp(β·ΔA) del orden de
450 para preferir la casa buena; con ΔA ≈ 0,5 eso pide β ≈ 12. Elegimos β = 10.
La brecha entre la política (57 %) y el argmax de Q (65 %) es el costo de
quedarse dentro del soporte del historial; E4 (ε = 0/5/20 %) debería mostrarla.

### 2026-11-20 — Validación de IQL en el juguete con 3 semillas (#10, #12, #13)
Tres semillas (historial y entrenamiento), 300 episodios de historial con
ε = 10 % (9.000 transiciones), 3.000 pasos de entrenamiento con lotes de 256,
50 episodios de test con semillas distintas a las del historial. Corrida
`runs/20261120T214417Z_juguete`, código `126d191` (en `main` como `382102a`) con el árbol limpio.
[Tabla](../outputs/results/juguete.csv).

| Política | Aciertos cada 100 visitas | Retorno descontado |
|---|---|---|
| Azar | 8,9 | −0,05 |
| Comportamiento (historial) | 26,0 | 5,12 |
| BC | 36,3 ± 0,8 | 8,24 ± 0,25 |
| DQN offline | 56,7 ± 1,8 | 14,60 ± 0,53 |
| IQL (τ = 0,7, β = 10) | 57,1 ± 1,2 | 14,54 ± 0,33 |
| IQL (τ = 0,9, β = 10) | 57,2 ± 1,2 | 14,55 ± 0,33 |
| Óptima observable | 64,7 | 16,88 |
| Oráculo | 100 | 27,44 |

IQL más que duplica los aciertos del historial, supera a BC en todas las
semillas y queda a 7,5 puntos de la mejor política posible con estas
observaciones. Damos el criterio de #12 por cumplido en el juguete.

DQN empata con IQL. En el juguete las features son 5 binarias, así que DQN casi
no tiene acciones "fuera de distribución" que sobreestimar: toda combinación de
features aparece en el historial gracias al 10 % al azar. Al final del
entrenamiento, el Q medio sobre las acciones del historial es 6,1–6,9 en DQN y
2,4 en IQL. No es evidencia de sobreestimación: DQN estima el valor de su
política greedy y IQL con τ = 0,7 uno cercano al del historial. E2 tiene que
compararlos contra el retorno real medido en el simulador, y es más probable que
la diferencia aparezca en el pueblo grande, con features continuas.

### 2026-11-20 — Dinámica, reposición, cobro y recompensa económica (#6, #8)
El pueblo ahora puede cambiar durante el año. Todo está detrás de flags
apagados por default: con ellos apagados la salida de v0 es idéntica bit a bit
(se verificó con una huella sha256 de features, recompensas y balances en tres
configuraciones, y con un test de regresión contra `outputs/results/pueblo_v0.csv`).
La configuración que lo enciende todo es `configs/pueblo_dinamica.yaml`.

Supuestos de la implementación:

- **Memoria de inspección (#8).** La feature `inspeccion_sin_hallazgo_reciente`
  vale 1 la semana siguiente a una inspección negativa, baja 1/H por semana
  (H = 26) y es 0 si la casa nunca se inspeccionó o la última fue positiva. Va
  como última columna, después del balance, así los índices existentes no se
  mueven. La regla fija le resta 2 veces su valor.
- **Cupos.** El total de ladrones es K = round(n·prevalencia). Ocupan cupo las
  casas que roban, las frenadas por vecino y las frenadas tras un hallazgo que
  van a volver. La reposición sortea casas nuevas solo para los cupos libres,
  así el total queda en K y los activos nunca pasan de K.
- **Frenado.** Un hallado deja de robar 26 semanas exactas y vuelve con
  probabilidad 0,5. Cada 3 hallazgos en un transformador se frena 8 semanas a un
  ladrón activo de ese transformador (vuelve seguro). Si no queda ninguno
  activo, ese cruce se pierde.
- **Foto mensual.** Factura, promedio por transformador, balance y robo en kWh de
  un mes se fijan al abrirlo con la foto de quién roba en ese momento. Un cambio
  a mitad de mes recién se ve en la factura del mes siguiente.
- **Cobro retroactivo.** Al encontrar una casa se cobra 0,5 del robo de los meses
  cerrados (hasta 12 en total) más la antigüedad previa al episodio. Los ladrones
  iniciales tienen antigüedad U{0..24} meses, con consumo típico·(1 − fracción
  facturada) por mes; los ladrones nuevos, 0. Los meses cobrados no se vuelven a
  cobrar. La antigüedad se sortea en un generador propio (cuarta semilla) y solo
  si el cobro está activo.
- **Recompensa económica** (requiere balance):
  `tarifa·cobro_kwh − costo_visita − tarifa·Σ balances cerrados en el paso`. La
  energía perdida se imputa a la visita que cierra el mes. `info` trae siempre
  `r_simple`; con balance también `r_economica` y `cobro_kwh`. La `verdad` de
  `info` se arma antes del cierre de la semana.

Valores provisorios, a confirmar: tarifa 150 ARS/kWh, costo por visita 30.000
ARS y 20 casas por transformador.

Escala: la energía perdida domina la recompensa económica. Con estos valores
una visita cuesta 30.000 ARS, pero cada mes cerrado pierde varios miles de kWh en
todo el pueblo (millones de ARS). Ni siquiera el oráculo llega a ganancia
positiva en el año: pierde unos 10 a 12,5 millones de ARS contra 20 a 22 del
azar. La señal útil es la diferencia entre políticas, no el signo.

| Semilla | Azar | Regla fija | Oráculo |
|---|---|---|---|
| 0 | 3,2 | 9,0 | 100 |
| 1 | 5,8 | 7,1 | 100 |
| 2 | 3,8 | 4,5 | 100 |

Aciertos cada 100 visitas con `configs/pueblo_dinamica.yaml`. Con la reposición y
los frenos el pueblo se renueva, así que la regla fija pierde la ventaja que
tenía por los antecedentes (en v0 ronda 20 a 25). El oráculo dinámico siempre
encuentra un ladrón.

#### Pendiente de decisión del grupo

La recompensa económica imputa la energía perdida de todo el pueblo a la visita
que cierra el mes. Con la regla fija y la semilla 0, 12 de 156 pasos traen
alrededor de −1,48 M y el cobro máximo es de unos 168 k: la pérdida explica casi
toda la varianza y ninguna feature indica la semana del mes, así que para Q es
ruido. Alternativa propuesta: acreditar a la visita lo que cambia,
`tarifa·(cobro_kwh + robo_mensual_casa·meses_frenados_esperados) − costo_visita`,
y dejar la pérdida total como métrica de evaluación. Mientras tanto, entrenar
con la recompensa simple.

Los cupos invierten el incentivo: un hallado que no vuelve libera su cupo y se
repone enseguida, mientras que uno que vuelve ocupa cupo sin robar 26 semanas.
Detener para siempre vale menos que detener temporalmente. Opciones: que el
frenado sin retorno reduzca K, o dejarlo como supuesto.
Resuelto en producción por #57 (ver 2026-12-14, entrada y salida de ladrones).

Calibración: con la dinámica, la regla fija cae a cerca de 7 % porque
`tasa_hallazgos_zona` empuja hacia zonas que el frenado ya vació (solo con
denuncias da cerca de 13,7 %). Ajustar en #7.

Después de la revisión se agregó `factura_mes_cerrado` (la observación muestra la
factura del último mes cerrado, para no filtrar quién empezó a robar al abrir el
mes; activo en `pueblo_dinamica.yaml`), la antigüedad pasó a un generador propio
(`spawn(5)`) y los hallados dejaron de ser candidatos a vecino frenado.

### 2026-11-24 — Historial offline con el criterio actual (#7)
**Criterio.** Para cada casa disponible, `s = 2·denuncia + w_a·antecedente + w_z·tasa_zona/0,05 − 2·memoria`.
La casa se elige con `π(a) = (1−ε)·softmax(s/T)[a] + ε/n_disponibles`, con `T = 0,05` (reparte
los empates al azar). La propensión exacta de cada visita se guarda en `prob_accion`. El ruido de las
denuncias es el del simulador; no hay mecanismo nuevo. `PoliticaReglaFija` no se tocó.

**Episodio de 2 años.** `ConfiguracionPueblo.anios` (por defecto 1, sin cambios para v0: la huella de
las tres corridas de control es idéntica). Con `anios=2` hay 104 semanas y 312 visitas por pueblo, y
los meses siguen de 1 a 24.

**Calibración.** Regla fijada antes de mirar los resultados: en ambas variantes de vecinos, media de
aciertos en [13, 25] y al menos 90 % de los pueblos en [13, 25]. Gana la media (promedio de las dos
variantes) más cercana a 19; empate, menor `prob_denuncia_con_robo` y luego mayor `peso_zona`. Grilla
de 32 combinaciones con ε = 0, 2 años y los 50 pueblos de entrenamiento (`scripts/calibrar_criterio.py`, hoy `generar_historial.py --calibrar`,
tabla completa en `outputs/results/calibracion_criterio.csv`).

`peso_antecedente` quedó fijo en 1 como **corrección de diseño**, no como reajuste a posteriori: la
primera calibración lo había dejado libre en la grilla (y eligió 0), pero el criterio actual es zona +
reincidencia + denuncias. El historial tiene que conservar el sesgo de reincidencia que IQL debería poder
corregir: con el frenado el hallado no roba 26 semanas y el criterio igual vuelve a visitarlo. Con la
reincidencia fija, la regla elige la misma combinación. Algunas filas (media con vecinos / sin vecinos,
% en rango con / sin):

| p_den_robo | w_z | media con / sin | % en rango con / sin |
|---|---|---|---|
| 0,15 | 0 | 15,6 / 15,6 | 88 / 84 |
| 0,20 | 0 | 18,4 / 18,4 | 100 / 100 |
| 0,25 | 0 | 21,2 / 21,0 | 100 / 100 |
| 0,25 | 0,1 | 18,1 / 17,9 | 98 / 100 |
| 0,30 | 0 | 23,1 / 23,3 | 78 / 80 |
| 0,30 | 0,1 | **19,6 / 19,6** | **98 / 98** |
| 0,30 | 0,3 | 12,6 / 12,5 | 38 / 40 |

Elegida: `prob_denuncia_con_robo = 0,30`, `peso_zona = 0,1`, `peso_antecedente = 1`. Se escribió
`prob_denuncia_con_robo: 0,30` en `configs/pueblo_dinamica.yaml` (el default del dataclass sigue en
0,15). **La tabla del 20/11 (azar 3 a 6, regla fija 4 a 9) se midió con 0,15**; con 0,30 las
denuncias son más informativas y esos números cambian. Con `w_z = 0,3` el rendimiento cae (la zona
empuja hacia zonas ya vaciadas). El efecto de los vecinos mueve la media menos de 1 punto, así que E3
puede dar diferencias chicas entre `e005` y `e005_sin_vecinos`.

**Datos generados** (`scripts/generar_historial.py`; `data/processed/` no se versiona, la procedencia
queda en `runs/*_historial_*` y en la copia de `config.yaml` de cada variante, con árbol limpio).
Variantes, cada una con 50 pueblos de entrenamiento (semillas 1000 a 1049) y 10 de test
(semillas 900000 a 900009), semilla del criterio 7:

| Variante | ε | Vecinos | Aciertos medios (entrenamiento / test) |
|---|---|---|---|
| e000 | 0 | sí | 19,6 / 19,4 |
| e005 | 0,05 | sí | 19,1 / 18,7 |
| e020 | 0,20 | sí | 17,2 / 16,7 |
| e005_sin_vecinos | 0,05 | no | 19,4 / 18,8 |

Cada variante ocupa unos 15 MB (≈0,25 MB por pueblo, 61 MB en total). En disco se guardan, por pueblo,
una foto de las features al empezar cada semana y las visitas con su recompensa, descuento, fin y
propensión; no se guarda la verdad del pueblo. `DatasetHistorial` reconstruye en memoria la observación
y la siguiente, y los tests las comparan con las del simulador vivo.

Hoy los pueblos de test salen del mismo generador sintético que los de entrenamiento (solo cambia la
semilla), hasta que exista #2.

IQL en el pueblo grande tarda ≈ 1,4 s por paso con lote 256 en CPU: el muestreo del dataset es ≈ 7 ms y
el costo son las pasadas de red sobre 256 × 2.000 casas, así que 10.000 pasos serían ≈ 4 h. Queda para
planificar en #15 (lote 32 a 64, MPS o GCP).

**Entrenamiento.** Se entrena con la recompensa simple. La económica también se guarda, ver
"Pendiente de decisión del grupo" más arriba.

### 2026-11-24 — Entrenamiento en el pueblo grande (#15)
Se agregó `scripts/entrenar_pueblo.py` con `configs/pueblo_e005.yaml`: entrena BC, DQN e IQL sobre el historial `e005` (50 pueblos, 15.600 transiciones, 9 features, 2.000 casas) y evalúa en vivo en los 10 pueblos de test, siempre desde el checkpoint (`runs/<corrida>/modelos/*.pt`). `--reevaluar` evalúa una corrida sin entrenar. Los pueblos de test se recrean con el manifiesto y `criterio` en vivo da exactamente el 18,65 % del historial de test (consistencia gratis); el oráculo da 100 %. Las métricas de recompensa simple salen de `info["r_simple"]`, porque el `r` de `step` es el económico.

**Normalización** (`normalizacion.py`; estadísticas solo con las fotos de entrenamiento, guardadas en `normalizador.json` y dentro de cada checkpoint):

| Feature | Tipo |
|---|---|
| consumo_facturado_kwh, consumo_facturado_promedio_transformador_kwh | `log_z` (log1p, media y desvío) |
| tasa_hallazgos_zona, balance_transformador_kwh | `z` |
| visitada_esta_semana, denuncia_semana, antecedente_positivo, balance_disponible, inspeccion_sin_hallazgo_reciente | `identidad` |

`visitada_esta_semana` vale siempre 0 en las fotos (desvío 0), por eso va `identidad`. Evidencia: BC con 300 pasos y features crudas acierta 1,4 cada 100 visitas (peor que el azar); normalizado, 10,0 a 300 pasos y 9,7 a 13,4 a 1.000 pasos.

**Velocidad.** Cabeza factorizada en `redes.py` (la primera capa se parte en columnas de casa y de contexto, sin materializar `[B, N, 2h+1]`) y `puntaje_de` (Q solo de la acción elegida). No cambia parámetros ni checkpoints; el juguete da los mismos números a 300 pasos. IQL con lote 64 pasa de 298 a 194 ms por paso en CPU. Medido por el planificador (lote 64, `dim_oculta` 64, CPU 8 hilos): IQL 194 ms, BC y DQN 65 a 80 ms; con MPS ≈ 20 % menos. El costo escala lineal con lote y `dim_oculta` (limitado por memoria), 8 hilos rinde como 4 y `torch.compile` no ayuda. Medido por el script en la prueba corta (CPU, 8 hilos): BC 71 ms, DQN 67 ms, IQL 218 ms por paso.

**Greedy vs muestreada.** Misma lección que el 20/11: la política greedy pierde mucho frente a muestrear de π (BC a 1.000 pasos: 9,7 a 13,4 greedy vs 19,7 muestreada en 3 pueblos). Se reportan los dos modos; DQN solo tiene greedy.

**Prueba corta** (1.000 pasos, semilla 0, lote 64, CPU, 10 pueblos de test; corrida `runs/20261125T012127Z_pueblo_e005`, commit `f6dac96` del PR #27, en `main` como `52b41aa`, árbol limpio):

| Política | Aciertos cada 100 visitas | Retorno | Infractores distintos |
|---|---|---|---|
| azar | 5,2 | -5,66 | 15,6 |
| criterio | 18,7 | 14,40 | 35,1 |
| oráculo | 100 | 131,65 | 193,0 |
| bc_greedy | 10,5 | 4,41 | 18,7 |
| bc_muestreada | 19,0 | 15,79 | 35,2 |
| dqn_greedy | 2,9 | -5,40 | 9,1 |
| iql_greedy | 26,4 | 28,12 | 50,9 |
| iql_muestreada | 30,6 | 33,96 | 60,7 |
| iql_argmax_q | 3,7 | -3,96 | 11,5 |

BC muestreada imita al criterio (19,0 vs 18,7) y IQL ya lo supera con 1.000 pasos. Nada se ajustó mirando los pueblos de test. Lo que no cierra es el argmax de Q, que queda por debajo del azar; se diagnostica en la entrada siguiente.

### 2026-11-24 — argmax de Q por debajo del azar en el pueblo grande (#15)
**Síntoma.** El argmax de Q rinde menos que el azar: DQN greedy 2,9 % e IQL argmax Q 3,7 %, contra azar 5,2 % (prueba corta, corrida `runs/20261125T012127Z_pueblo_e005`, commit `f6dac96`).

**Hipótesis.**
1. H1: bug en las redes o en la normalización (cabeza factorizada, `puntaje_de`, normalizador distinto al entrenar y al evaluar).
2. H2: sobreestimación de Q fuera de la distribución del historial, que se realimenta.
3. H3: falta de entrenamiento (Q se propaga lento).

**Experimento discriminante.** Comparar el forward nuevo con la concatenación vieja y `puntaje_de` con `gather` en 512 estados; comparar el normalizador del JSON con el de los checkpoints; entrenar DQN e IQL con más pasos; mirar qué casas elige argmax Q (features crudas) frente a las acciones del historial; medir Q en la casa elegida y en la acción del historial; AUC de Q sobre las acciones del historial.

**Evidencia.**
- H1 descartada: el forward nuevo difiere de la concatenación vieja en ≤ 1e-6 y `puntaje_de` de `gather` en ≤ 5e-7; el normalizador es idéntico en el JSON y en los checkpoints.
- H3 descartada: DQN da 2,5 % a 1k pasos, 0,85 % a 2k, 1,07 % a 3k y 0,64 % a 6k; las casas distintas visitadas bajan de 20 a 6–7 y `q_medio` sube de 1,2 a 25 sin cota. IQL argmax Q da 3,8 % a 1k y 0,85 % a 2k. Más entrenamiento empeora.
- H2 confirmada: las casas que elige argmax Q tienen memoria de inspección sin hallazgo ≈ 0,61–0,62, y en las acciones del historial es 0,026. La combinación "memoria > 0,5 y antecedente 0" aparece en 3 de 15.600 acciones del historial, las 3 sin hallazgo. En el historial, memoria > 0 casi siempre viene con antecedente 1 y acierta el 50 % (frenados que vuelven), y Q extrapola "memoria → bueno". Se arma un bucle: visita negativa → la memoria sube a 1 → Q la vuelve a elegir. En el pueblo 900000 DQN visita solo 22 casas distintas y repite una 91 veces. Q en la casa elegida es 3,02 y en la acción del historial 2,53; el retorno real de DQN greedy es −7,6 con Q estimado 2,96. Dentro de la distribución Q sí aprendió: AUC sobre las acciones del historial 0,65 (DQN) y 0,75 (IQL).
- Ahora `metricas.csv` guarda `frac_visitas_memoria_sin_antecedente` (fracción de visitas a casas con memoria > 0,5 y antecedente 0, en features crudas) para documentar el bucle en el informe.

**Lección.** Es el resultado esperado de E2, no un bug: DQN sin correcciones sobreestima fuera de la distribución y la política greedy se mete en la zona sin soporte. Con 10.000 pasos DQN va a empeorar. IQL evita esto porque su política (AWR) solo pondera acciones del historial, mientras que su argmax Q cae en la misma trampa.

**Nota para E1 y #9.** Un clasificador miope (MLP sobre las 9 features de las acciones del historial, greedy) da 25,8 % en test, casi igual que IQL greedy (26,4 %); la mayor parte de la señal viene del consumo facturado (los ladrones facturan el 65 %). IQL muestreada (30,6 %) le gana por poco. El baseline de #9 va a ser exigente.

**Corrida completa** (10.000 pasos, 3 semillas, 3 métodos): ≈ 57 min por semilla en la Mac con los tiempos medidos (IQL 218 ms × 10.000 ≈ 36 min, BC ≈ 12, DQN ≈ 11), ≈ 3 h en total en CPU. En GCP la misma config con `--dispositivo cuda --trabajos 3` (no medido). Falta: la corrida completa con 3 semillas, la recompensa económica y el clasificador con top-k (#9, dejado enganchado en `metodos/fabrica.py` y `evaluacion.py`). Si se ajustan β o pasos, hay que separar los últimos pueblos de entrenamiento como validación. Los números del juguete pueden cambiar en algún decimal por la cabeza factorizada (redondeo, ≈ 1e-7), no es un cambio de método.

### 2026-11-29 — Métricas económicas y de demora (#14)
**Cuentas del episodio.** `cobro_kwh_total` suma el cobro retroactivo y `perdida_kwh_total` suma
los balances de todos los meses cerrados y todos los transformadores. El balance mide la energía
entregada y no facturada, con el ajuste por pérdida técnica y el ruido de medición. `energia_no_recuperada_kwh`
es pérdida menos cobro. Es un saldo contable que puede incluso quedar negativo porque el cobro
incluye meses previos al episodio y recupera solo una fracción del robo. El resultado de las
inspecciones es `tarifa·cobro_kwh_total − costo_visita·visitas`. El resultado neto es la recompensa
económica total e incluye además `−tarifa·perdida_kwh_total`.

**Demora.** Un tramo son las semanas consecutivas en que una casa figura robando al abrir la semana.
Tomamos el primer hallazgo de cada tramo y restamos la semana de comienzo a la del hallazgo. Para
los tramos ya activos en la semana 1, la demora observada arranca ahí. Esos tramos están censurados
a izquierda, así que también damos la media de los tramos nuevos encontrados. El porcentaje usa
todos los tramos que existieron como denominador, incluidos los que quedaron sin encontrar.
La verdad de `info` solo se usa en el evaluador para estas cuentas.

**Resumen.** Para cada métrica nueva promediamos los pueblos con valor definido dentro de cada
semilla del modelo y después promediamos las semillas con el mismo peso. `<m>_ic95` guarda el
margen a sumar y restar a la media, `t(0,975; n−1)·s/√n`, con desvío muestral `s` (Bessel).
Con menos de dos semillas válidas el margen queda en `NaN`. Las columnas de desvío conservan
el desvío poblacional que ya usaban.

**Referencias.** `python scripts/evaluar_referencias.py` en
los 10 pueblos de test de `e005` (semillas 900000 a 900009). Corrida
`runs/20261129T183321Z_referencias_e005`, commit `a662693`, árbol limpio ([resumen](../outputs/results/referencias_e005.csv)). El azar usa la semilla
20261124 y el criterio la 7, combinadas con la de cada pueblo. El criterio reprodujo los aciertos
del historial pueblo por pueblo. Se evaluaron dos años corridos y 312 visitas por pueblo. Los CSV
guardan totales por episodio y la tabla divide por dos las magnitudes en ARS y kWh. Las referencias
tienen una sola evaluación por pueblo y el IC entre semillas del modelo queda en `NaN`.

| Métrica | Azar | Criterio | Oráculo |
|---|---:|---:|---:|
| Aciertos cada 100 visitas | 5,19 | 18,65 | 100,00 |
| Resultado neto (ARS/año) | -21.356.994 | -19.647.887 | -12.995.952 |
| Cobro (kWh/año) | 4.287 | 9.696 | 23.527 |
| Pérdida (kWh/año) | 115.467 | 109.482 | 78.967 |
| Energía no recuperada (kWh/año) | 111.180 | 99.786 | 55.440 |
| Ingreso por cobro (ARS/año) | 642.995 | 1.454.385 | 3.529.099 |
| Costo de visitas (ARS/año) | 4.680.000 | 4.680.000 | 4.680.000 |
| Resultado de inspecciones (ARS/año) | -4.037.005 | -3.225.615 | -1.150.901 |
| Semanas hasta encontrar | 47,62 | 21,72 | 6,93 |
| Semanas hasta encontrar, tramos nuevos | 27,87 | 7,12 | 2,22 |
| Tramos encontrados (%) | 14,26 | 37,29 | 83,08 |

**Lectura.** En estas referencias, al subir los aciertos también subió el ingreso por cobro y cayó
la pérdida medida del pueblo. El ingreso por cobro quedó por debajo del costo de visitas incluso
para el oráculo. La demora se lee junto con la cobertura de tramos: el azar detectó el 14,26 % y
su media de 47,62 semanas corresponde a ese grupo.

### 2026-11-29 — Clasificador + top-k (#9)
**Diseño.** Cada fila del dataset supervisado contiene las 9 features crudas de
la casa justo antes de inspeccionarla, el hallazgo y los kWh cobrados. Se agregó
`cobro_kwh` al `.npz`. Los historiales viejos cargan con NaN en esa columna.
Usamos logística con los mismos tipos de normalización que las redes y
estadísticas de las visitas de ajuste. El boosting usa las features crudas.
El regresor de cobro se ajusta a visitas con hallazgo y cobro conocido,
incluidos los cobros de cero kWh. Los hiperparámetros quedaron fijos en
[`configs/clasificador_e005.yaml`](../configs/clasificador_e005.yaml).

`prob` elige la casa disponible con mayor probabilidad de hallazgo y `valor`
multiplica esa probabilidad por el cobro esperado dado un hallazgo (con piso
de cero kWh). En empates gana el menor índice de casa (desde el 14/12 se sortea con semilla: ver
"Protocolo de validación y reproducibilidad"). La máscara del pueblo
deja afuera a las ya visitadas, así que tres elecciones completan el top-3
semanal. La comparación con las referencias usa `evaluar_politicas` como #15,
con dos años por pueblo y los diez pueblos de test del manifiesto.

**Sesgo de selección.** Solo hay etiquetas donde el criterio del historial
decidió ir. El AUC y el log-loss sobre esas visitas describen esa distribución.
La precisión top-3 se mide en vivo y cuenta los hallazgos de las tres
inspecciones semanales elegidas por cada política. Dejamos los pueblos
1040–1049 para validación y ajustamos con los 40 anteriores. Las métricas de
test se calculan en los pueblos 900000–900009. Los hiperparámetros se fijaron
antes de correr la evaluación.

**Regla sin revisita.** Para separar el modelo del bucle, cada política tiene
una variante `_sin_revisita`: saca de las disponibles las casas con
`inspeccion_sin_hallazgo_reciente > 0` (inspeccionadas sin hallazgo en las
últimas 26 semanas), salvo que no quede ninguna. Es la regla práctica "no volver
a una casa limpia" y no usa nada que el criterio no vea.

**Evidencia en e005.** Corrida `runs/20261129T183952Z_clasificador_e005`
(commit `f301f77`, árbol limpio), con el historial de
`runs/20261129T181542Z_historial_e005`. Media de los diez pueblos de test. Los
modelos son deterministas: las semillas 0, 1 y 2 dan lo mismo (desvío 0).
[Tabla de resultados](../outputs/results/clasificador_e005.csv).

| Política | Aciertos (%) | Infractores distintos | Recompensa económica (M ARS) | Visitas en memoria sin antecedente |
|---|---:|---:|---:|---:|
| azar | 5,19 | 15,6 | −42,71 | 1,4 % |
| criterio | 18,65 | 35,1 | −39,30 | 0,2 % |
| oráculo | 100,00 | 193,0 | −25,99 | 0 % |
| `clf_logistica_prob` | 1,15 | 3,6 | −44,81 | 97,8 % |
| `clf_logistica_valor` | 1,25 | 3,9 | −43,12 | 96,6 % |
| `clf_gbm_prob` | 11,31 | 35,3 | −42,75 | 55,3 % |
| `clf_gbm_valor` | 9,23 | 28,8 | −37,63 | 58,7 % |
| `clf_logistica_prob_sin_revisita` | **27,15** | 61,8 | −40,31 | 0 % |
| `clf_logistica_valor_sin_revisita` | 24,26 | 75,5 | −32,12 | 0 % |
| `clf_gbm_prob_sin_revisita` | 24,39 | 75,8 | −39,39 | 0 % |
| `clf_gbm_valor_sin_revisita` | 20,64 | 64,4 | −33,25 | 0 % |

En las visitas del historial de test, la logística dio AUC 0,765 y el boosting
0,792. En vivo, la precisión top-3 equivale al porcentaje de aciertos de la
tabla, porque se hacen tres visitas por semana.

**Lección 1: buen AUC no es buena política.** La logística discrimina las
visitas que eligió el criterio y se queda por debajo del azar cuando elige ella.
La memoria de inspección negativa tiene coeficiente +5,31 en el logit y
`clf_logistica_prob` pasa el 97,8 % de las visitas en casas con memoria > 0,5 y
antecedente cero. En el ajuste esa combinación aparece en 3 de 12.480 visitas,
las tres sin hallazgo: el modelo extrapola donde no hay datos. Es el mismo bucle
que el argmax de Q del 24/11. Con la regla sin revisita, la misma logística
acierta 27,15 %: entre IQL greedy (24,6) e IQL muestreada (30,1) de E1.

**Barrido.** Los cuatro historiales, semillas 0, 1 y 2. Aciertos cada 100
visitas (desvío entre semillas 0 en todos).

| Historial | Corrida | Criterio | Logística prob | GBM prob | Logística prob sin revisita | GBM prob sin revisita | AUC test (log. / GBM) |
|---|---|---:|---:|---:|---:|---:|---:|
| [e000](../outputs/results/clasificador_e000.csv) | `runs/20261129T185223Z_clasificador_e000` | 19,36 | 0,32 | 1,47 | 11,31 | 10,51 | 0,753 / 0,781 |
| [e005](../outputs/results/clasificador_e005.csv) | `runs/20261129T183952Z_clasificador_e005` | 18,65 | 1,15 | 11,31 | 27,15 | 24,39 | 0,765 / 0,792 |
| [e020](../outputs/results/clasificador_e020.csv) | `runs/20261129T222019Z_clasificador_e020` | 16,67 | 1,67 | 24,68 | 27,15 | 24,52 | 0,795 / 0,836 |
| [e005 sin vecinos](../outputs/results/clasificador_e005_sin_vecinos.csv) | `runs/20261129T231148Z_clasificador_e005_sin_vecinos` | 18,81 | 1,44 | 24,81 | 27,60 | 25,26 | 0,763 / 0,789 |

Las corridas de e000, e020 y e005 sin vecinos quedaron marcadas `dirty: true`
solo porque las anteriores del mismo barrido ya habían copiado su
`outputs/results/clasificador_*.csv` (archivo sin seguimiento). El código es el
del commit registrado: `f301f77` para e000 y `f4dd5aa` para las otras dos, que
solo cambia un test.

**Lección 2: el clasificador necesita visitas al azar; IQL casi no.** Con ε = 0,
aun sin revisitar, el clasificador acierta 10,5–11,3 %, por debajo del criterio
(19,4). IQL muestreada en el mismo historial acierta 29,0 % (E4). Sin
exploración, todas las visitas etiquetadas tienen denuncia y el clasificador no
aprende a ordenar las casas sin denuncia, que son las que tiene que elegir cuando
se le acaban las denunciadas. **Lección 3:** sin la regla, el boosting sale del
bucle cuando el historial tiene más casos raros (e020) o cuando no hay efecto
vecinos, y cae en él con e005; la logística cae siempre (91–98 % de las visitas).
Que caiga o no depende de detalles del historial que no se ven en el AUC.

### 2026-11-29 — Descarga y agregación de ECD-UY (#2)
Sumamos los kWh por hogar y mes calendario de Montevideo (UTC−3). Conservamos
los fragmentos que cruzan el corte de mes entre tars y los reunimos al
consolidar. El tar de noviembre de 2020 puede aportar lecturas al cierre local
de octubre. Noviembre queda fuera de la muestra porque el último mes es parcial.

El corte de outliers es 10 kWh en 15 minutos (40 kW sostenidos). El umbral fijo
permite procesar cada tar sin cruzarlo con potencia contratada. Contamos como
outliers las lecturas que exceden el corte, las negativas, las vacías y las no
finitas. `n_registros` incluye todas las filas leídas y `n_ceros` cuenta los
ceros exactos. Para medir cobertura descontamos los outliers y contamos los
ceros como lecturas válidas.

Cada hogar tiene que alcanzar el 95 % de las lecturas válidas esperadas
(96 por día) en cada uno de los 22 meses completos, tener consumo medio
positivo y figurar en `customers.csv`. La cobertura usa el conteo de filas y
supone una lectura por hogar e intervalo. Sumamos lo observado sin imputar
huecos. Calculamos la estacionalidad por mes del año sobre la muestra.

**Cuántos hogares.** De 110.953 hogares observados, 96.236 no llegan al 95 % de
lecturas válidas en los 22 meses, 37 tienen consumo medio cero y ninguno falta en
`customers.csv`: quedan **14.680 elegibles**. El plan era sortear unos 5.000 y
reservar 1.000 para test, pero un pueblo tiene 2.000 casas y se sortean sin
reposición, así que con 1.000 no se arma ni un pueblo de test. Sorteamos
**10.000 hogares** sin reemplazo con semilla `20261129`: 6.000 de entrenamiento y
4.000 de test. Cada pueblo de entrenamiento sortea un tercio de su grupo y cada
pueblo de test la mitad. La separación por hogar evita reutilizar el mismo perfil
en ambos grupos. Con los datos mensuales, el tamaño ya no es un costo.

**Evidencia.** Descarga en paralelo, con reintentos porque Figshare corta
conexiones largas (≈ 0,5 MB/s por conexión): 23 tars, unos 24 GB transferidos,
crudos borrados al terminar cada mes. Consolidación en
`runs/20261129T233103Z_ecd_uy_consolidacion` (commit `71843c0`, árbol limpio),
con los MD5 de cada tar y de cada agregado mensual.
Los parquet quedan fuera de git; las estadísticas se copiaron a
[`outputs/results/ecd_uy_estadisticas.csv`](../outputs/results/ecd_uy_estadisticas.csv):

| Dato de la muestra (10.000 hogares × 22 meses) | Valor |
|---|---:|
| Consumo medio por hogar y mes | 301 kWh |
| Consumo mediano | 222 kWh |
| Meses en cero | 1,9 % |
| Mes de mayor consumo medio | julio, 362 kWh |
| Mes de menor consumo medio | abril, 263 kWh |
| Lecturas descartadas como outlier en la muestra | 670 |

**Lección.** Los consumos reales difieren del pueblo sintético en dos cosas que
pueden importar: la estacionalidad tiene el pico en invierno (julio, +20 % sobre
la media) y no en enero como el coseno sintético, y la dispersión entre hogares
es mayor (media 301 contra mediana 222). Eso es lo que prueba E7: si las
políticas aprendidas siguen funcionando con consumos que no salen del modelo que
generó el historial sintético.

### 2026-11-30 — ¿Alcanza con una regla?
**Pregunta.** IQL acierta 30,1 % y el criterio actual 18,7 %. ¿Se consigue lo mismo con una regla
escrita a mano que mire lo que mira IQL? En la prueba corta del análisis de comportamiento (#21),
IQL eligió más casas con antecedente (47 % de sus visitas contra 26 % del criterio), con factura
más baja que el promedio de su transformador (0,77 contra 0,97) y en transformadores con más
balance.

**Reglas, fijadas antes de correr.** Todas son el puntaje del criterio
(`2·denuncia + peso_antecedente·antecedente + 0,1·tasa_zona/0,05 − 2·memoria`), softmax con
temperatura 0,05 y **ε = 0**:

- `criterio_e0`: el criterio actual tal cual, sin exploración.
- `regla_reincidentes`: `peso_antecedente = 2` (en vez de 1).
- `regla_factura`: la anterior + `2 · clip(1 − factura / promedio_del_transformador, 0, 1)`.
- `regla_balance`: la anterior + `1 · balance_disponible · clip(balance_transformador / B, 0, 1)`,
  con B = percentil 90 del balance en las fotos de entrenamiento (≈ 252 kWh).

No se probaron otras reglas ni otros pesos. `CriterioActual` solo cambió de forma (el puntaje pasó a
un método propio): el historial e005 regenerado coincide byte a byte con el anterior.

**Evidencia.** Corridas `runs/20261129T235050Z_reglas_e000`, `runs/20261129T235057Z_reglas_e005` y
`runs/20261129T235104Z_reglas_e020` (commit `efcb17b`, árbol limpio). 10 pueblos de test, 2 años,
semillas de sorteo 7, 8 y 9; media ± IC 95 % entre semillas. Las reglas no dependen del historial
(salvo B), así que dan casi lo mismo en los tres; acá va e005.
[e000](../outputs/results/reglas_e000.csv) · [e005](../outputs/results/reglas_e005.csv) ·
[e020](../outputs/results/reglas_e020.csv).

| Política (e005) | Aciertos cada 100 visitas | Infractores distintos | Resultado neto (M ARS) | Tramos encontrados (%) |
|---|---:|---:|---:|---:|
| criterio del historial (ε = 5 %) | 18,65 | 35,1 | −39,30 | 37,3 |
| `criterio_e0` | **20,20 ± 1,82** | 39,2 | −38,68 | 39,1 |
| `regla_reincidentes` | 17,23 ± 1,66 | 31,5 | −39,66 | 35,3 |
| `regla_factura` | 16,58 ± 0,30 | 29,3 | −44,22 | 34,2 |
| `regla_balance` | 19,38 ± 0,80 | 35,9 | −43,49 | 36,9 |
| Logística sin revisita (#9) | 27,15 | 61,8 | −40,31 | — |
| IQL muestreada (E1) | 30,1 ± 0,4 | 58,6 | — | — |

**Lección.** Con estas reglas no alcanza. Ninguna supera al criterio sin exploración:
- Más peso a los reincidentes baja a 17,2 %.
- Sumar factura baja frente al transformador baja a 16,6 %.
- El balance lo recupera a 19,4 %.

Con las mismas features, la logística con pesos aprendidos del historial y la regla sin revisita
llega a 27,2 %, e IQL a 30,1 %. Lo que aprendió IQL no es "factura baja" sola, sino una combinación
que no sale sumando términos con pesos razonables.

Hipótesis, sin probar: la factura baja frente al transformador la tienen sobre todo los hogares que
consumen poco. El consumo típico es lognormal con σ = 0,45, más ancho que la parte robada, así que
con peso 2 el término compite con la denuncia y desplaza visitas a casas que no roban.

**Comparación justa con el criterio.** Sin las visitas al azar, el criterio sube de 18,65 a 20,20.
La comparación justa contra IQL es entonces 30,1 contra 20,2: +9,9 puntos, +49 %, en vez de +61 %.

**Límite.** Probamos solo tres reglas. Buscar pesos mirando test sería sobreajustar, y ajustarlos
con entrenamiento es, en los hechos, entrenar un modelo como la logística de #9.

### 2026-11-29 — Diseño de la recompensa: aciertos, cobro y pérdida del pueblo (#20)
**Síntoma.** Como quedó anotado el 20/11, la recompensa económica le imputa a la visita que
cierra el mes la pérdida de todo el pueblo. Ese cargo explica casi toda la varianza de la
recompensa y la observación no identifica la semana del mes. A Q le cuesta distinguir cuánto
del resultado se debe a la casa elegida.

**Hipótesis.**

1. La pérdida imputada al cierre de mes funciona como ruido para Q. Entrenar con `economica`
   no mejora el resultado neto frente a `simple` y `cobro`.
2. Entrenar con `cobro` cambia qué casas elige IQL frente a `simple`. Recupera más energía
   por hallazgo a cambio de acertar menos visitas.
3. Entrenar con `simple` ya captura casi todo el valor económico porque el cobro y el acierto
   están muy correlacionados.

**Experimento.** Entrenar IQL con `simple`, `cobro` (tarifa por kWh cobrado menos costo de
visita) y `economica` (la que guarda el simulador). Usar el mismo historial e005, las mismas
semillas, hiperparámetros y cantidad de pasos. Multiplicar cada recompensa por un factor
positivo para igualar su desvío al de `simple` en las transiciones de entrenamiento. Evaluar
`iql_muestreada` en los mismos pueblos de test y reportar las medias y los IC entre semillas,
junto con azar, criterio y oráculo. Comparar los aciertos, el cobro, el resultado de las
inspecciones, el resultado neto y la cobertura de tramos.

Las tres corridas usan configs gemelas (`configs/e6_recompensa_{simple,cobro,economica}.yaml`),
que solo cambian la recompensa y su escala, en la misma máquina. Las comparó
`scripts/comparar_recompensas.py` (hoy `analizar_resultados.py recompensas`).

Para la tercera hipótesis no fijamos de antemano un margen de "casi todo el valor", así que esa
parte queda descriptiva. Los hallazgos también cambian la pérdida futura del pueblo, así que la
comparación de políticas no separa cuánto del efecto viene del ruido de los cierres.

**Evidencia.** Corridas en la VM de GCP (L4, `cuda`), commit `76c95ff`, árbol limpio:
`runs/20261129T232534Z_e6_recompensa_simple`, `runs/20261129T234336Z_e6_recompensa_cobro` y
`runs/20261130T000141Z_e6_recompensa_economica`. Escalas calculadas en entrenamiento: 1 para
simple, 1,51 × 10⁻⁵ para cobro y 1,17 × 10⁻⁶ para económica. Historial e005 regenerado en la VM:
coincide con el de la Mac en acciones, fotos, hallazgos y recompensa simple, y difiere solo en
redondeos de float64 (≤ 1e-9 ARS en la económica).

La corrida simple reproduce E1, entrenado por Joaquín en otra máquina: IQL muestreada da
30,45 ± 0,42 contra 30,1 ± 0,4, e IQL greedy 24,0 contra 24,6.

Totales de 2 años, media ± desvío entre las 3 semillas.
[Tabla completa](../outputs/results/e6_recompensa.csv).

| IQL muestreada entrenado con… | Aciertos cada 100 visitas | Ladrones distintos | Cobro (kWh) | kWh por hallazgo | Pérdida del pueblo (kWh) | Resultado neto (M ARS) | Tramos encontrados (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `simple` | **30,45 ± 0,42** | **59,2** | 28.745 | 303 | 215.114 | −37,32 ± 0,98 | **48,8** |
| `cobro` | 27,00 ± 0,72 | 53,4 | **34.738** | **412** | **192.234** | **−32,98 ± 0,49** | 46,0 |
| `economica` | 19,34 ± 0,38 | 37,2 | 21.328 | 353 | 216.224 | −38,59 ± 0,09 | 38,2 |
| criterio (referencia) | 18,65 | 35,1 | 19.392 | 333 | 218.964 | −39,30 | 37,3 |
| oráculo (referencia) | 100,00 | 193,0 | 47.055 | 151 | 157.934 | −25,99 | 83,1 |

En las transiciones de entrenamiento, la recompensa simple y la de cobro tienen correlación 0,71.
La económica tiene 0,06 con cualquiera de las dos: lo que pasó en la visita no explica casi nada
de su varianza.

**Lección.**
1. **Hipótesis 1, se sostiene.** Entrenado con la recompensa económica, IQL queda peor que con
   la simple en todo, incluso en plata (−38,6 contra −37,3 M), y casi empata con el criterio.
   La pérdida del pueblo cargada al cierre de mes es, para Q, ruido que la casa elegida no
   explica (correlación 0,06).
2. **Hipótesis 2, se sostiene.** Pagarle por kWh cobrados cambia qué casas elige:
   - Acierta 3,5 puntos menos, pero recupera 36 % más kWh por hallazgo y 21 % más energía en total.
   - Es la mejor de las tres en resultado neto (+4,3 M frente a simple).
   - Baja la pérdida del pueblo en 23.000 kWh: encontrar a los que más roban también corta más robo.
3. **Hipótesis 3, no se sostiene en plata.** La simple no captura todo el valor. Si el objetivo es
   la caja, conviene la recompensa de cobro; si es encontrar ladrones distintos o tramos, la simple.

Con estos supuestos de tarifa y costo, ninguna política cubre las visitas, ni el oráculo. La
comparación relativa vale; el signo del resultado depende de dos números que todavía son
provisorios.

### 2026-11-29 — Recetas de robo de TDD2022 a escala mensual (#3, #8)
La factura baja siempre en la misma proporción con la receta fija. Probamos si IQL sigue
superando al criterio con recetas que pueden variar entre casas y meses, y le damos a la
política una comparación con el consumo anterior de la misma casa.

**Fuentes consultadas el 29/11/2026.** TDD2022 (Mendeley Data, v3, CC BY 4.0) aplica las recetas
a lecturas horarias de 16 tipos de edificios comerciales del DOE. El artículo de Zidi et al.
(2023, *J. King Saud Univ. – Comput. Inf. Sci.*) cita a Jokar, Arianpoo y Leung
(2016, *IEEE Trans. Smart Grid* 7(1)), de donde tomamos la notación h1–h6. Sea
`x_t` el consumo real y `y_t` el reportado en la hora t.
[TDD2022](https://data.mendeley.com/datasets/c3c7329tjj/3), [Zidi et al.](https://doi.org/10.1016/j.jksuci.2022.05.007),
[Jokar et al.](https://doi.org/10.1109/TSG.2015.2425222).

| Receta | En las lecturas horarias | Filas en `df.csv` |
|---|---|---:|
| h1 | `y_t = α·x_t`, con un único `α ~ U(0,1; 0,8)` | 51.083 |
| h2 | `y_t = 0` durante un corte aleatorio y `y_t = x_t` fuera del corte. Los cortes observados duran de 8 a 72 h. | 22.973 |
| h3 | `y_t = γ_t·x_t`, con `γ_t ~ U(0,1; 0,8)` independiente por hora | 44.349 |
| h4 | `y_t = γ_t·media(x)`, con `γ_t ~ U(0,1; 0,8)` independiente por hora | 41.460 |
| h5 | `y_t = media(x)` | 33.553 |
| h6 | Invierte el orden de las lecturas del día. | 35.413 |

Con una lectura mensual excluimos h5 y h6. Reemplazar las lecturas por su media o
reordenarlas dentro del día conserva el total mensual, así que ninguna reduce lo que cobra
la cooperativa. Para h1–h4, la factura de la receta se compara con el consumo base del mes.

**De dónde sale cada número.**

| Parámetro | Valor | Origen |
|---|---|---|
| h1, factor por tramo de robo | `α ~ U(0,1; 0,8)` | Dato de TDD2022. El factor se conserva en todos los meses del tramo. |
| h2, probabilidad y duración del corte | `p_corte = 0,5`, `d ~ U(0,1; 0,6)` | Supuestos. Mezclamos meses con y sin corte y cubrimos cortes parciales de distinta intensidad. Suponemos `(1 − d)·x` en un mes con corte, es decir, la misma proporción de tiempo y de energía omitida. Con `d = 1` la receta reportaría cero antes del reparto con carga fuera del medidor. |
| h3, factor variable | `γ_m ~ U(0,1; 0,8)` | Intervalo de TDD2022. Sortear por mes es un supuesto para conservar variación. Con sorteos por hora la suma del mes se concentraría cerca de `0,45·x`. |
| h4, factor sobre el consumo típico | `γ_m ~ U(0,1; 0,8)`, factura `min(x, γ_m·típico)` | Intervalo de TDD2022. Usamos el consumo típico de la casa como referencia constante y sorteamos por mes. Eso quita la estacionalidad de la referencia. El tope evita sobrefacturar en meses de consumo bajo. |
| Pesos de h1 a h4 | 31,95 %, 14,37 %, 27,74 %, 25,93 % | Frecuencias observadas en `df.csv` divididas por 159.865 (las filas de esas cuatro clases). |
| Factura esperada para el cobro previo | h1: `α`, h2: 0,825, h3 y h4: 0,45 | Fracciones derivadas para un mes de consumo típico. En h2, `1 − 0,5·0,35`. En h4 el tope queda inactivo en ese mes de referencia. |

**Simulador.** `recetas_robo: tdd2022` sortea un tramo al inicio, en cada reposición y
al volver de un freno, con la sexta semilla hija de `SeedSequence`. La foto se fija al
abrir cada mes. La diferencia entre el consumo base y la factura de la receta da los
kWh robados. Con balance, se mantiene el reparto entre adulteración y carga fuera del
medidor. El cobro usa el robo de los meses cerrados y, para la antigüedad inicial, el
consumo típico por la fracción de robo esperada. Con `recetas_robo: fija`, las huellas
de features, recompensas y balances coincidieron bit a bit con `main` en v0 y en el
pueblo dinámico de dos años, con las semillas 0, 1 y 2.

**Cambio de consumo propio.** Con `usar_cambio_consumo: true`, la última columna
divide la factura del último mes cerrado visible por la media de las facturas anteriores
de esa casa en el episodio. Vale 1 cuando falta una factura anterior o su media es cero.
La factura del mes que abre queda fuera del cociente. Usamos `log_z` en
`configs/e5_recetas.yaml`: `log1p` admite ceros y comprime los rebotes tras facturas
bajas, y las estadísticas salen de las fotos de entrenamiento.

**Figura.** Un año sintético, con consumo típico de 250 kWh/mes y la amplitud
estacional (0,18) y dispersión lognormal mensual (σ = 0,15) del simulador. La
semilla ilustrativa es 29. [Consumo real y cuatro recetas](../outputs/figures/recetas_robo.png).
Corrida `runs/20261129T184424Z_recetas_robo_figura`.

**Historial.** `e005_recetas` usa ε = 0,05, semilla del criterio 7 y los mismos
50 pueblos de entrenamiento y 10 de test que `e005`, con 312 visitas por pueblo. Las acciones, propensiones,
hallazgos y recompensas simples de los 60 pueblos coinciden con `e005`: el criterio
puntúa denuncia, antecedente, zona y memoria.

| Split | Pueblos | Aciertos cada 100 visitas | Pueblos en [13, 25] |
|---|---:|---:|---:|
| Entrenamiento | 50 | 19,06 | 100 % |
| Test | 10 | 18,65 | 100 % |

Las medias cumplen el rango del 24/11 y todos los pueblos pasan el umbral individual.
Se conservó la calibración. Datos en `data/processed/historial/e005_recetas`.
Corridas `runs/20261129T184137Z_historial_e005_recetas` y
`runs/20261129T184132Z_historial_e005` (control). El registro marca el commit
`52b41aa` y árbol sucio, igual que en la figura.

**Prueba corta.** Una semilla y 1.000 pasos, con recetas y feature juntas
(`runs/20261129T184208Z_pueblo_e005_recetas`, árbol sucio). IQL muestreada acertó 34,8 % e
IQL greedy 37,1 %. Quedaba separar cuánto aporta cada cambio.

**Corrida completa.** BC e IQL, 3 semillas y 10.000 pasos, en la VM de GCP (L4, `cuda`), commit
`1033490`:
- `runs/20261130T001949Z_pueblo_e005_recetas`: recetas y feature de cambio de consumo.
- `runs/20261130T005216Z_pueblo_e005_recetas_sin_cambio`: solo las recetas.

La segunda quedó marcada `dirty` solo porque la primera ya había copiado su CSV a
`outputs/results/`; el código es el del commit. Los 10 pueblos de test son los de e005, con las
recetas activadas. Media ± desvío entre semillas.
[Con feature](../outputs/results/pueblo_e005_recetas.csv) ·
[sin feature](../outputs/results/pueblo_e005_recetas_sin_cambio.csv).

| Política | Robo fijo, E1 (aciertos) | Recetas sin feature (aciertos) | Recetas con feature (aciertos) | Recetas con feature (ladrones distintos) |
|---|---:|---:|---:|---:|
| azar | 5,2 | 5,2 | 5,2 | 15,6 |
| criterio | 18,7 | 18,7 | 18,7 | 35,1 |
| BC muestreada | 18,9 ± 0,2 | 18,9 ± 0,1 | 18,5 ± 0,6 | 35,0 |
| IQL greedy | 24,6 ± 0,5 | 34,8 ± 0,1 | 38,0 ± 2,3 | 73,0 |
| IQL muestreada | 30,1 ± 0,4 | 36,0 ± 0,8 | 37,1 ± 0,6 | 71,8 |
| IQL argmax de Q | 1,3 ± 0,1 | 5,5 ± 0,2 | 25,5 ± 6,6 | 77,1 |
| oráculo | 100 | 100 | 100 | 193,0 |

El resultado neto del criterio pasa de −39,3 M a −51,9 M ARS: con las recetas se roba más energía
(la factura esperada va de 0,45 a 0,825 del consumo, contra 0,65 fija).

**Lección.**
1. **La ventaja de IQL no es un artefacto del robo de fracción fija; con robos más variados crece.**
   El criterio no mira el consumo, así que acierta lo mismo (18,7). IQL muestreada pasa de 30,1 a
   36–37 % y encuentra el doble de ladrones distintos (72 contra 35).
   Hipótesis, sin probar: con las recetas, la factura de un ladrón cae más y de formas más
   variables (α hasta 0,1, meses de corte, factura plana), y eso es más fácil de ver frente a la
   del transformador.
2. **La feature de cambio de consumo propio suma poco a la política y mucho al argmax de Q.**
   - A la política: +1,1 puntos en la muestreada y +3,2 en la greedy, esta última con más
     variación entre semillas.
   - Al argmax de Q: pasa de 5,5 a 25,5 %, con mucha variación entre semillas.
   - Es consistente con que Q extrapole menos cuando tiene una señal directa de la propia casa,
     pero no lo probamos aparte.
3. BC sigue imitando al criterio en los dos casos.

### 2026-11-29 — Consumos reales de ECD-UY en el pueblo y E7 (#2)
**Qué cambia en el simulador.** Con `fuente_consumos: ecd_uy`, el pueblo toma sus consumos de los
dos parquets procesados el 29/11 (6.000 hogares de entrenamiento y 4.000 de test). Se cargan una vez
por proceso. En cada `reset(seed)` el pueblo sortea 2.000 hogares sin reposición de su grupo, con una
séptima semilla hija de `SeedSequence`. Las seis anteriores no cambian de lugar, así que infractores,
denuncias, balance, dinámica y recetas salen iguales que con consumos sintéticos. El manifiesto del
historial registra el grupo de cada split y la evaluación en vivo usa el de test, así que ningún hogar
de test se ve en entrenamiento. Los manifiestos anteriores siguen admitiendo el valor común en
`grupo_hogares`.

**Supuesto de calendario.** El episodio arranca en enero de 2019 y recorre en orden los 22 meses
completos, hasta octubre de 2020. Un episodio tiene 24 meses, así que los dos últimos repiten enero y
febrero de 2019. Se conservan los meses en 0 kWh. El consumo típico, que usan h4 y el robo previo para
el cobro, es la media de los 22 meses originales.

**Control sintético.** Con `fuente_consumos` sin definir, los 10 arrays de un episodio de dos años
(semilla 0 del pueblo, 7 del criterio) coinciden bit a bit antes y después del cambio:
`runs/20261129T185701Z_huella_sintetica_antes_ecd` y `runs/20261129T190131Z_huella_sintetica_con_ecd`.
La segunda corrida quedó con el árbol sucio en `ad4582a`.

**Preguntas de E7.** Las anotamos al leer la corrida, no antes; por eso hablamos de preguntas y no de hipótesis.
1. El criterio no mira el consumo, así que con consumos reales acierta lo mismo.
2. IQL sigue superando al criterio con consumos reales, aunque el consumo real es más ruidoso
   que el sintético.
3. La mejora que dieron las recetas en E5 se mantiene con consumos reales.

**Historiales.** ε = 0,05, semilla del criterio 7, los mismos 50 + 10 pueblos que `e005`. Corridas
en la VM, commit `704580f`, árbol limpio:
`runs/20261130T012235Z_historial_e005_ecd` y `runs/20261130T012238Z_historial_e005_ecd_recetas`.

| Historial | Aciertos medios de entrenamiento | Aciertos medios de test | Pueblos en [13, 25] |
|---|---:|---:|---:|
| `e005` (sintético) | 19,06 % | 18,65 % | 100 % |
| `e005_ecd` | 19,06 % | 18,65 % | 100 % |
| `e005_ecd_recetas` | 19,06 % | 18,65 % | 100 % |

Las acciones y los hallazgos coinciden con `e005`. Cambian las features de consumo: la factura media
pasa de 275 a 298 kWh y su P90 de 455 a 577.

**Corridas de E7.** BC e IQL, 3 semillas y 10.000 pasos, en la VM (L4, `cuda`), commit `704580f`:
- `runs/20261130T012244Z_pueblo_e005_ecd`: consumos reales, robo de fracción fija.
- `runs/20261130T015222Z_pueblo_e005_ecd_recetas`: consumos reales, recetas y feature de cambio de
  consumo propio.

La segunda quedó `dirty` solo por el CSV que la primera copió a `outputs/results/`. Media ± desvío
entre semillas, en los 10 pueblos de test con hogares del grupo de test.
[Consumos reales](../outputs/results/pueblo_e005_ecd.csv) ·
[con recetas](../outputs/results/pueblo_e005_ecd_recetas.csv).

| Aciertos cada 100 visitas | Sintético, robo fijo (E1) | Sintético, recetas (E5) | Real, robo fijo | Real, recetas |
|---|---:|---:|---:|---:|
| criterio | 18,7 | 18,7 | 18,7 | 18,7 |
| BC muestreada | 18,9 ± 0,2 | 18,5 ± 0,6 | 19,4 ± 0,8 | 18,5 ± 0,6 |
| IQL greedy | 24,6 ± 0,5 | 38,0 ± 2,3 | 25,9 ± 1,4 | 26,3 ± 1,0 |
| IQL muestreada | 30,1 ± 0,4 | 37,1 ± 0,6 | **28,9 ± 0,5** | **29,6 ± 0,0** |
| IQL argmax de Q | 1,3 ± 0,1 | 25,5 ± 6,6 | 6,7 ± 3,0 | 2,9 ± 1,6 |

Con consumos reales y robo fijo, IQL muestreada encuentra 56,4 ladrones distintos contra 35,1 del criterio.
Resultado neto en 2 años: criterio −41,9 M ARS, IQL muestreada
−35,0 M e IQL greedy −33,2 M.

**Cuánto varía el consumo real.** Calculamos sobre los 4.000 hogares de test, sin robo:

| Indicador | ECD-UY | Sintético |
|---|---:|---:|
| Desvío del log del cambio mes a mes (mediana entre casas) | 0,20 | 0,22 |
| Meses con factura < 0,65 × la media de la propia casa | **14,3 %** | 1,5 % |
| Casas con algún mes en 0 kWh | 8,0 % | 0 % |

**Lección.**
1. **El criterio no cambia.** El criterio acierta 18,7 con los dos tipos de consumo.
2. **IQL sigue ganando con consumos reales.** Con consumos reales IQL muestreada acierta 28,9 %, 1,2 puntos
   menos que con sintéticos, y sigue 10 puntos arriba del criterio. Gana además en plata:
   +6,9 M ARS en 2 años.
3. **La mejora de las recetas no se mantiene.** Con consumos reales, las recetas suben IQL apenas a 29,6 %,
   cuando en el sintético llegaban a 37,1 %. La ganancia de E5 dependía de que el consumo sintético
   casi nunca cae por sí solo.
   - Una caída de factura que en el sintético solo aparece por robo, en una casa real aparece en
     1 de cada 7 meses (vacaciones, casa vacía, meses en 0).
   - Es una explicación consistente con la tabla, no la probamos aparte.
   - Para el informe: la mejora de E5 hay que leerla como cota optimista. El número que más se parece
     a un pueblo real es el de E7: unos +10 puntos sobre el criterio.
4. El argmax de Q vuelve a caer cerca del azar con consumo real: la feature de cambio de consumo deja
   de sacarlo del bucle.

### 2026-11-30 — Qué casas elige cada política (#21)
**Pregunta.** E1 dice cuánto acierta cada política, pero no a qué casas va. Queremos saber qué mira IQL
que el criterio no mira, y si sus hallazgos extra vienen de elegir mejor las casas nuevas o de volver a
las mismas.

**Método.** `scripts/analizar_comportamiento.py` recrea los pueblos de test del manifiesto y evalúa en
vivo desde los checkpoints, con los mismos modos y semillas de decisión que la evaluación habitual. Antes
de cada visita registra las features crudas de la casa elegida y la media de las casas disponibles en ese
paso. El hallazgo sale de `info["hallazgo"]`. Una revisita es cualquier vuelta a una casa dentro del
episodio. La factura relativa es la factura de la casa dividida por el promedio de su transformador.

**Corridas.** En la VM (L4), commit `576f71b`, árbol limpio:
- `runs/20261130T022522Z_historial_e005`: historial regenerado.
- `runs/20261130T022529Z_pueblo_e005`: E1 completo (BC, DQN, IQL; 3 semillas, 10.000 pasos), ya con las
  métricas económicas de #14. Coincide con la corrida simple de E6: IQL muestreada 30,45 %.
- `runs/20261130T030814Z_clasificador_e005`: clasificador, mismos aciertos que el 29/11 y ahora con cobro.
- `runs/20261130T031712Z_comportamiento_20261130T022529Z_pueblo_e005`: el análisis, sobre los 10 pueblos
  de test (71.760 visitas).

[Tabla](../outputs/results/comportamiento_20261130T022529Z_pueblo_e005.csv) ·
[Figura](../outputs/figures/comportamiento_20261130T022529Z_pueblo_e005.png).

Cada par es media de las casas visitadas / media de las casas disponibles. Promedios por episodio.

| Política | Denuncia (%) | Antecedente (%) | Memoria sin antecedente (%) | Factura relativa (mediana) | Balance (kWh) | Revisitas (%) | Casas distintas | Hallazgos | Aciertos (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| criterio | 95 / 6 | 29 / 1 | 0,2 / 1,1 | 0,88 | 87 / 90 | 33 | 209 | 58 | 18,7 |
| BC muestreada | 96 / 6 | 27 / 1 | 0,1 / 1,1 | 0,89 | 90 / 89 | 32 | 214 | 57 | 18,3 |
| IQL greedy | 100 / 6 | 41 / 1 | 0 / 0,8 | 0,61 | 187 / 93 | 48 | 161 | 75 | 24,0 |
| **IQL muestreada** | 100 / 6 | **48** / 2 | **0** / 0,6 | **0,70** | **165** / 89 | 49 | 159 | **95** | **30,4** |
| argmax de Q (IQL) | 8 / 6 | 0 / 0,2 | **97** / 0,1 | 0,29 | 156 / 98 | 97 | 9 | 4 | 1,3 |
| DQN | 7 / 6 | 0 / 0,1 | **97** / 0,1 | 0,34 | 365 / 97 | 97 | 9 | 3 | 1,1 |
| GBM (prob) | 60 / 6 | 0 / 1 | 55 / 0,8 | 0,49 | 276 / 97 | 64 | 112 | 35 | 11,3 |
| GBM (prob) sin revisita | 90 / 6 | 0,1 / 2 | 0 / 1,4 | 0,52 | 229 / 95 | 11 | 278 | 76 | 24,4 |

**De dónde salen los hallazgos extra de IQL muestreada** (por episodio, contra el criterio):

| | Visitas | Hallazgos | Aciertos |
|---|---:|---:|---:|
| Primeras visitas, criterio | 209 | 34,6 | 16,6 % |
| Primeras visitas, IQL muestreada | 159 | **58,8** | **36,9 %** |
| Revisitas, criterio | 103 | 23,6 | 22,8 % |
| Revisitas, IQL muestreada | 153 | **36,2** | 23,7 % |

**Lectura.**
1. **IQL mira lo que el criterio ignora.** Las dos van casi siempre a casas con denuncia. Entre ellas,
   IQL elige las de factura más baja frente a su transformador (mediana 0,70 contra 0,88) y las de
   transformadores con más balance (165 contra 87 kWh).
2. **Dos tercios de la ventaja vienen de elegir mejor casas nuevas.** En primeras visitas IQL acierta
   36,9 % contra 16,6 %: +24 hallazgos por episodio. El tercio restante sale de volver más a reincidentes:
   el 97 % de sus revisitas son a casas con antecedente, y aciertan como las del criterio (24 contra 23 %).
3. **IQL no vuelve a casas limpias** (memoria sin antecedente: 0 %). El argmax de Q, DQN y el GBM sin regla
   sí: 97, 97 y 55 % de sus visitas, con 9 casas distintas por episodio en los dos primeros. Es el bucle
   de la sección del 24/11 visto desde las casas elegidas.
4. **La explicación que dábamos para greedy contra muestreada no se sostiene.** Decíamos que sortear
   reparte el esfuerzo entre más casas. Las dos visitan casi las mismas casas distintas (161 y 159). La
   diferencia está en las primeras visitas: greedy acierta 28,3 % y muestreada 36,9 %. No tenemos una
   explicación probada.

**Plata (E1 con las métricas de #14).** Totales de 2 años, supuestos provisorios de tarifa y costo:

| Política | Aciertos (%) | kWh cobrados | Resultado neto (M ARS) |
|---|---:|---:|---:|
| Logística valor sin revisita | 24,3 | **42.421** | **−32,1** |
| GBM valor sin revisita | 20,6 | 38.870 | −33,3 |
| IQL muestreada (recompensa simple) | **30,4** | 28.745 | −37,3 |
| BC muestreada | 18,3 | 20.460 | −38,8 |
| criterio | 18,7 | 19.392 | −39,3 |
| IQL greedy | 24,0 | 20.086 | −40,2 |
| DQN | 1,1 | 1.102 | −44,5 |

Con la recompensa de cobro (E6), IQL muestreada llega a −33,0 M: queda cerca de los clasificadores por
valor, pero no los supera. IQL entrenado con aciertos maximiza aciertos; si el objetivo es la caja, hay
que decírselo en la recompensa, y aun así un clasificador que ordena por energía esperada con la regla de
no revisitar es tan bueno o mejor.

### 2026-11-30 — Notebooks de recorrido
Se reemplazaron `parte1_pueblo.ipynb` y `parte2_balance.ipynb` por cuatro notebooks livianos (`parte1_pueblo.ipynb`, `parte2_historial.ipynb`, `parte3_resultados.ipynb`, `parte4_que_aprendio.ipynb`) que solo leen CSV de `outputs/results/` y arman sus tablas y figuras en sus propias celdas:
- Parte 1: consumo sintético vs ECD-UY, recetas de TDD2022 a escala mensual, denuncias y balance por transformador, y dinámica a 2 años.
- Parte 2: qué visita el criterio en `e000`/`e005`/`e020`, aciertos por tipo, casas nunca visitadas (~90 %) y el hueco de "memoria alta sin antecedente" (3 de 15.600 visitas en `e005`).
- Parte 3: comparación E1, reglas a mano vs IQL, E4 (ε), E3 (τ y vecinos) y resultado económico; recompensa de entrenamiento (E6) y robustez con recetas y consumos reales (E5/E7). La figura de plata usa la corrida completa de la VM con las métricas de #14 (`outputs/results/pueblo_e005_completo.csv` y `clasificador_e005_completo.csv`, copias de los `resumen.csv` de `runs/20261130T022529Z_pueblo_e005` y `runs/20261130T030814Z_clasificador_e005`).
- Parte 4: qué casas elige cada política (#21, corrida completa), sobreestimación de Q (E2) y el bucle de revisitas en el clasificador.

Los insumos derivados de simulaciones e historiales se precalcularon con `scripts/preparar_notebooks.py` (`runs/20261130T001957Z_preparar_notebooks`).

### 2026-11-30 — E4 en plata (#19)
#19 pedía el resultado neto contra ε, y solo teníamos los aciertos. No hizo falta correr nada: el neto ya
estaba en `outputs/results/resultados_pueblo.csv` (corridas de E1–E4 del 25/11) y en
`clasificador_e0{00,05,20}.csv`. Figura en el notebook 3.

| Resultado neto en 2 años (M ARS) | ε = 0 | ε = 5 % | ε = 20 % |
|---|---:|---:|---:|
| Criterio del historial | −38,5 | −39,3 | −40,0 |
| BC muestreada | −38,8 | −39,0 | −39,1 |
| IQL muestreada | −39,1 ± 0,7 | −37,6 ± 1,0 | −38,1 ± 0,4 |
| Logística por valor, sin revisita | −37,9 | **−32,1** | −32,8 |

**Lectura.** La ventaja de IQL en aciertos (+10 puntos con cualquier ε) casi no se traduce en plata:
encuentra más casos, pero no de los que más roban. La logística por valor sí gana en plata, pero depende
de que el historial explore, igual que en aciertos. Con ε = 0, IQL queda 0,6 M debajo del criterio, dentro
de su desvío entre semillas, así que no lo leemos como una diferencia.

### 2026-11-30 — Resultado neto semana a semana (#16)
#16 pedía el resultado neto acumulado por semana, y las corridas solo guardaban el total del episodio.
`evaluar_comportamiento` ahora registra, por visita, la semana, la recompensa económica y el cobro.
`scripts/analizar_comportamiento.py` escribe además `neto_semanal.csv`: suma por semana, acumula, promedia
los pueblos de cada semilla y después las semillas. También evalúa la logística por valor sin revisita,
que es la mejor en plata en E1.

**Corrida.** En la Mac, sobre los modelos de `runs/20261130T022529Z_pueblo_e005` y
`runs/20261130T030814Z_clasificador_e005`: `runs/20261130T042448Z_comportamiento_20261130T022529Z_pueblo_e005` (commit `db6ed8c`, árbol limpio).
- **Control 1:** el resumen de comportamiento coincide con el de la VM del 30/11 (diferencia máxima 0,03,
  una casa en 30 episodios), así que la tabla de esa entrada sigue valiendo.
- **Control 2:** el neto acumulado de la semana 104 coincide con el total de E1 de cada política
  (criterio −39,30 M, IQL muestreada −37,32 M, logística por valor −32,12 M).

| Diferencia acumulada contra el criterio (M ARS) | Semana 13 | Semana 52 | Semana 104 |
|---|---:|---:|---:|
| Oráculo | +1,9 | +7,3 | +13,3 |
| Logística por valor, sin revisita | +1,2 | +4,5 | **+7,2** |
| IQL muestreada | +0,3 | +1,2 | +2,0 |
| BC muestreada | +0,0 | −0,0 | +0,5 |
| Azar | −0,4 | −2,1 | −3,4 |

**Lectura.** Las ventajas crecen parejo: no se ve un efecto de largo plazo (vecinos, reincidencia) que
haga despegar a IQL en el segundo año. Figura en el notebook 3.

### 2026-12-06 — Evaluación pareada en el informe y versión LaTeX (#42, #45, #21)
#50 dejó la evaluación pareada y la regla de no revisitar para cualquier política, pero el informe
seguía con la tabla del 30/11 (media ± desvío entre semillas). Con `outputs/results/e1_pareado.md`
(reevaluación de `runs/20261125T143946Z_pueblo_e005_2` y del clasificador `e005`, sin reentrenar):

- **§3:** una sola convención de intervalo: IC95 de la diferencia pareada contra el criterio (semillas
  promediadas por pueblo, t con 9 gl). El clasificador se ajusta con 40 pueblos y 10 de validación.
- **§5.1:** tabla de E1 con diferencias pareadas, % de tramos encontrados y las filas con la regla de no
  revisitar. Párrafo nuevo: IQL muestreada acierta más que el clasificador con la regla (+3,0 ± 2,6
  contra la logística) pero encuentra igual o menos infractores distintos (−3,2 ± 6,3 y −16,7 ± 6,0 contra
  el GBM), porque vuelve a los reincidentes.
- **§6:** el argmax de Q con la regla (1,3 → 23,7 %; DQN 1,0 → 14,4 %) como experimento discriminante: Q
  aprendió dentro del soporte del historial; lo que falla es tomar el máximo fuera de él.
- **README (#45):** 100 transformadores de 20 casas, las 9 features reales, la recompensa con la que se
  entrena, la convención de IC y la entrega del 06/12.

**Callejón chico.** Al revisar cada número del informe contra los CSV apareció un error del borrador
nuevo: decía que todos los que eligen por el máximo sin la regla quedaban debajo del azar. El GBM top-k
acierta 13,0 % (azar 5,2 %): queda debajo del criterio, no del azar. Solo DQN, el argmax de Q y la
logística caen debajo del azar. Corregido en §5.1 y §8. El resto de los números (E2–E7, plata, §6 y §7)
coincide con `outputs/results/` y con esta bitácora.

**LaTeX.** `docs/informe/md_a_tex.py` genera `informe.tex` desde el `.md`, que sigue siendo la fuente, y
se compila con tectonic (XeLaTeX). A4, 11 pt: 9 páginas de cuerpo y las referencias en la 10.

### 2026-12-14 — Protocolo de validación y reproducibilidad (#62, #64)
**Síntoma.** Las elecciones (regla de no revisitar, política del titular, hiperparámetros) se hicieron
mirando los 10 pueblos de test, que ya no sirven para estimar nada; IQL no tenía validación propia; el GBM
`prob` dio 13,0 % en la tabla principal y otro número en la corrida económica (causa sin verificar: se
repiten las corridas en GCP); IQL dio 30,1 o 30,4 % según la máquina; y los empates se resolvían por menor
índice, lo que sesga hacia las primeras casas y transformadores.

**Qué cambió.**
- **Splits desde el manifiesto, sin regenerar.** Ajuste = los primeros 40 pueblos del split `entrenamiento`;
  validación = los últimos 10 (`historial.splits_efectivos`); test = los 10 del manifiesto. El normalizador y
  la escala de la recompensa se calculan con los 40 de ajuste. `--split validacion` es el default de
  `entrenar_pueblo.py` y `entrenar_clasificador.py`.
- **Test una sola vez.** `--split test` exige `congelada: true` en la config, el archivo commiteado y sin
  cambios (`registro.verificar_config_congelada`); el hash del archivo queda en `hash_config`. Una config
  congelada no se pisa desde la línea de comandos (`--pasos`, `--semillas`, `--historial`, `--pueblos-test`,
  `--sin-revisita`) y `--reevaluar ... --split test` solo vale con corridas entrenadas con `--split test` (tienen
  `hash_config`); una corrida se reevalúa en el split en que se evaluó. Las
  corridas viejas (entrenaron con los 50) no se reevalúan en validación.
- **Test nuevo.** `configs/historial.yaml` pasa a 910000–910009 (nunca mirado). El test viejo 900000–900009
  quedó gastado. Los historiales actuales siguen con el viejo hasta regenerarlos (#57–#59).
- **Comparador principal.** `criterio_e0` (criterio con ε = 0, misma semilla) es la cuarta referencia y el
  default de `analizar_resultados.py pareada`: es lo que haría una cooperativa. `criterio` (con el ε del
  historial) sigue reproduciendo exactamente las acciones guardadas.
- **Desempate sembrado.** Antes ganaba el menor índice. Ahora las políticas greedy, argmax de Q y top-k
  sortean los empates con `rng_desempate(semilla_modelo, semilla_pueblo)` (`SEMILLA_DESEMPATE = 20261126`).
  `entrenar_clasificador.py` deja `empates.csv` (qué tan seguido empatan los puntajes, medida aproximada).
- **Reproducibilidad.** `fijar_determinismo` prende `torch.use_deterministic_algorithms(True)`. Garantiza
  mismo resultado en la misma máquina y con las mismas versiones, no entre hardware distinto: por eso cada
  corrida registra `entorno` (Python, numpy, torch, scikit-learn, plataforma, dispositivo y GPU/CUDA).
- **Bug arreglado.** `entrenar_clasificador.py` evaluaba la validación con el grupo de hogares de test (con
  ECD-UY los pueblos de validación se recreaban con otros hogares). Ahora la fábrica de pueblos elige el
  grupo según el split.

**Lo que falta (fuera de este cambio).**
- Regenerar los historiales con el test 910000 tras #57–#59 y elegir de verdad en validación; congelar la
  primera config.
- `evaluar_reglas.py` ahora tiene `--split` (validación por defecto); `preparar_notebooks.py`
  (`SEMILLA_PUEBLO_SINTETICO = 900000`) sigue en el test viejo.
- `calcular_escala_balance` usa los 50 pueblos de entrenamiento (solo afecta a `regla_balance`, que no
  entrena).
- Temperatura y umbral de "no inspeccionar" todavía no existen como parámetros.
- Correr el clasificador en GCP (deja `empates.csv`), repetir las dos corridas del GBM, verificar el modo
  determinista en CUDA y medir IQL entre máquinas con `entorno`. `PoliticaReglaFija` y el juguete siguen
  con argmax.
- Con ECD-UY la validación usa el mismo grupo de hogares que el ajuste y el test usa hogares distintos: en
  E7 la validación puede salir optimista frente al test.
- Los números anteriores (40 contra 50 pueblos, validación, desempates) no son comparables con los nuevos.

### 2026-12-14 — Entrada y salida de ladrones en vez de reponer el cupo (#57)
**Síntoma.** El cupo repone un ladrón en una casa cualquiera cada vez que se encuentra uno: el robo futuro no
baja aunque la política sea buena y se invierte el incentivo (ya anotado el 20/11). Es una razón por la que
τ, vecinos y γ casi no cambian nada. El profesor lo marcó en la defensa.

**Hipótesis.** Con entrada y salida independientes de los hallazgos, encontrar ladrones baja la prevalencia y
aparece el valor de largo plazo de inspeccionar.

**Decisión.**
- **Dinámica.** Paso 4 alternativo de `_aplicar_dinamica` (después de hallados, vecinos y vencimientos):
  cada semana una casa libre (no roba y no está frenada) empieza a robar con prob. λ y un ladrón activo deja
  con prob. μ. Es excluyente con `reponer_ladrones` (lo valida la config).
- **Generador propio.** `SeedSequence(seed).spawn(8)[7]`, un uniforme por casa y por semana, siempre la misma
  cantidad: dos políticas en el mismo pueblo ven los mismos números. Con λ = μ = 0 no se consume nada y las
  huellas de v0, `pueblo_dinamica` y del historial no cambian.
- **Antigüedad y recetas.** El que sale pierde la antigüedad previa; el que entra arranca sin antigüedad y,
  con `recetas_robo: tdd2022`, sortea su tramo desde el próximo mes a facturar.
- **Métricas nuevas** (`Pueblo.resumen_robo`): prevalencia media y final (% de casas que roban cada semana)
  y kWh robados en el pueblo; entran en `METRICAS_RESUMEN`.
- **Configs nuevas.** `configs/pueblo_produccion.yaml` (copia de `pueblo_dinamica.yaml` sin cupo) y
  `configs/historial_produccion.yaml` (variante `prod_e005`). Las viejas no cambian: el informe se reproduce
  con ellas. Los números con `pueblo_produccion` no son comparables con los del informe (pueblo con cupo).
- Las casas frenadas (por hallazgo con retorno o por vecino) no están expuestas a μ durante el freno: el
  retorno efectivo es 0,5 y no 0,5·(1−μ)^26 ≈ 0,39.
- Si un ex ladrón vuelve a entrar y lo encuentran dentro de los 12 meses, se le cobra también el robo del
  tramo anterior que quedó en `_robo_kwh`.
- `robo_kwh_total` usa la foto de quién roba al abrir cada mes: un hallado en la primera semana del mes suma
  el mes completo.
- **μ = 1/104 por semana es un supuesto a confirmar** (duración media del robo: 2 años). Sin dato publicado.
- Sin calentamiento: se arranca con 5 %, que queda cerca del estado del criterio.

**Calibración de λ.** Regla fijada y commiteada antes de correrla (`edaa6b8`): con el criterio con ε = 0,05 en
los 40 pueblos de ajuste, la λ cumple si la prevalencia media de los 2 años y la final están en 5 % ± 1;
gana la de media más cercana a 5 %. El rango de la grilla (17 valores de 0,0004 a 0,0012, de a 0,00005) salió
de un prototipo descartable en 10 pueblos de ajuste (1000–1009) que miró 5 valores de λ solo para que la
grilla contuviera la solución. Corrida `runs/20261214T195342Z_calibracion_entrada` (árbol limpio, commit
`edaa6b8`, ≈ 15 s con 8 procesos). Elegida **λ = 0,0007** (no está en un borde; coincide con el valor
provisorio):

| λ | prevalencia media | final | aciertos del criterio |
|---|---|---|---|
| 0,0006 | 4,69 % | 4,63 % | 18,9 % |
| 0,00065 | 4,82 % | 4,89 % | 19,6 % |
| **0,0007** | **5,01 %** | **5,19 %** | **19,8 %** |
| 0,00075 | 5,18 % | 5,51 % | 20,1 % |
| 0,0008 | 5,33 % | 5,75 % | 19,8 % |

Tabla completa en `outputs/results/calibracion_entrada.csv` (la de #57: `git show 3126547:outputs/results/calibracion_entrada.csv`; desde #58 el archivo tiene el re-chequeo).

**Evidencia.** Referencias con λ = 0,0007 en 10 pueblos de ajuste (`outputs/results/prevalencia_referencias.csv`; la de #57: `git show 3126547:outputs/results/prevalencia_referencias.csv`; desde #58 el archivo tiene el re-chequeo):

| política | prevalencia media | final | kWh robados | aciertos |
|---|---|---|---|---|
| azar | 5,46 % | 5,88 % | 251.709 | 5,7 % |
| criterio | 4,89 % | 5,10 % | 227.207 | 20,6 % |
| criterio_e0 | 4,94 % | 5,23 % | 228.331 | 19,2 % |
| oráculo | 1,75 % | 0,57 % | 85.832 | 99,8 % |

Los aciertos del criterio siguen dentro del rango publicado (13–25 %). Las huellas existentes pasan sin
cambiar sus valores.

**Lo que se ve.** Con 3 visitas por semana en 2.000 casas, el criterio baja la prevalencia solo ≈ 0,5 puntos
frente al azar, mientras que el oráculo la baja a casi cero. Es esperable; el barrido de sensibilidad dirá
cuánto depende de μ. Además la prevalencia deriva dentro del episodio (el tiempo de relajación es del orden
de las 104 semanas).

**Pendiente (fuera de este cambio).**
- Regenerar los historiales (`historial_produccion.yaml`, en GCP) y correr la comparación principal con el
  protocolo de #62, después de #58 y #59; harán falta configs de entrenamiento que apunten a
  `data/processed/historial/prod_e005`.
- Barrido de sensibilidad de λ y μ en GCP.
- Contagio por transformador y disuasión por hallazgos recientes en λ.
- Calentamiento con el criterio antes de la semana 1, solo si la deriva lo justifica.
- Agregar prevalencia y kWh robados a `analisis.METRICAS_PAREADAS` y a las figuras.
- Revisar `pct_tramos_encontrados` y `semanas_hasta_encontrar_censurada`: un tramo que termina solo (por μ)
  cuenta como no encontrado y vale 104 semanas en la censurada (resuelto: ver 14/12, preparación para entrenar).
- Con recetas tdd2022, los que entran sortean receta con `_rng_recetas` y la cantidad de sorteos depende de
  la política (ya pasaba con la reposición); no afecta a `pueblo_produccion`, que no usa recetas.
- Variante ECD-UY / recetas del pueblo de producción.
- Confirmar μ con un dato o con el profesor.

### 2026-12-14 — Robo distinto por casa y denuncias según el tipo (#58)
**Síntoma.** En el pueblo de producción todos los ladrones eran iguales (facturan 0,755 del consumo base, todos
con la misma fracción fuera del medidor) y las denuncias eran demasiado buenas: con prob. 0,30 si roba y 0,05
si no, salen ≈ 125 denuncias por semana en 2.000 casas (62,5 cada 1000 usuarios), con P(roba | denuncia) ≈ 24 %.
Con 3 visitas por semana el criterio visita casi siempre una casa denunciada (≈ 100 %) y IQL aprendía a ordenar
unas 120 casas por semana con ese dato. Una cooperativa real recibe muchas menos denuncias que visitas.

**Hipótesis.** (1) Con un tipo e intensidad de robo por casa, y denuncias que dependen del tipo y son raras, el
problema se parece más al real. (2) Con denuncias escasas el criterio solo con denuncias, antecedente y zona
queda por debajo del rango publicado, y hay que sumarle las alertas que usa una cooperativa (caída de consumo y
pérdidas por transformador).

**Decisión.** Cada número está marcado como dato, supuesto o calibrado.
- **Tipo de robo (supuesto).** Atributo fijo de la casa durante el episodio: *medidor* o *conexión directa*
  (colgado de la red). Se sortea en `reset` para todas las casas (si roba, roba así) con un generador propio,
  `SeedSequence(seed).spawn(9)[8]`; `spawn(9)[k] == spawn(8)[k]` para k < 8, así que nada existente se mueve y la
  cantidad de números sorteados no depende de la política. Fracción de colgados 0,30 (SUPUESTO): con la
  intensidad independiente del tipo, conserva en esperanza el 70/30 por energía de #5.
- **Intensidad (supuesto).** `q` = kWh robados por kWh de consumo base ~ Beta(m·κ, (1 − m)·κ), con
  m = 1 − `fraccion_facturada` = 0,35 y κ = 10 (SUPUESTO) ⇒ Beta(3,5; 6,5): p5 = 0,13, mediana 0,34,
  p95 = 0,60. Misma distribución para los dos tipos. La media es la de antes.
- **Qué ve la factura y qué el balance.** Medidor: factura (1 − q)·base, entregado = base. Conexión directa:
  factura = base (normal), entregado = (1 + q)·base. Es la convención de antes con `fraccion_robo_sin_medidor`
  en 0 o 1 por casa. El balance (entregado − facturado) ve el robo de los dos tipos, como en la física real; la
  factura solo ve el del medidor. `_robo_kwh = base·q` para los dos y el cobro no cambia de fórmula
  (`_robo_previo_kwh = consumo_tipico·q`). Con `robo_por_casa` son excluyentes las recetas tdd2022.
- **Denuncias.** Independientes por semana (Bernoulli por casa y semana, como antes) con probabilidad según el
  tipo: `prob_denuncia_conexion_directa`, `prob_denuncia_medidor` y `prob_denuncia_sin_robo`. Mismo generador
  (`semillas[1]`) y mismo único uniforme por casa y semana. Con denuncias más raras que las visitas, el criterio
  visita cada denuncia la misma semana, así que dejarla abierta hasta inspeccionar cambiaría poco; una denuncia
  persistente por casa sería una etiqueta del tipo. Una cola de denuncias abiertas queda como alternativa para
  #46. El nivel *actual* reproduce las denuncias de antes.
- **Niveles de volumen (supuesto, a confirmar con la cooperativa en #46).** X = denuncias por semana cada 1000
  usuarios. Con N = 2000 y prevalencia 5 %: 30 colgados, 70 de medidor y 1900 honestos. V = 30·p_dir + 70·p_med
  + 1900·p_sin por semana. P(roba | denuncia) = 1/3 y un colgado se denuncia 10 veces más que un medidor
  adulterado ("el medidor casi nunca se denuncia; el colgado se ve desde la calle"). Derivación: T = P·V =
  370·p_med ⇒ p_med = T/370, p_dir = 10·p_med, p_sin = (1 − P)·V/1900, redondeado a 2 cifras.

| Nivel | p_dir | p_med | p_sin | V/semana | X (‰/sem) | P(roba \| denuncia) |
|---|---|---|---|---|---|---|
| actual | 0,30 | 0,30 | 0,05 | 125 | 62,5 | 24,0 % |
| media | 0,036 | 0,0036 | 0,0014 | 3,99 | 2,0 | 33,4 % |
| baja | 0,009 | 0,0009 | 0,00035 | 1,00 | 0,5 | 33,4 % |
| nula | 0 | 0 | 0 | 0 | 0 | — |

- **Nivel de producción: *baja* (SUPUESTO FUERTE, confirmar).** ≈ 26 denuncias por 1000 usuarios por año.
  Con *media* el criterio solo con denuncias acierta ≈ 24 % en el prototipo y ningún peso nuevo lo baja: la regla
  13–25 % en ≥ 90 % de los pueblos no se podía cumplir. El rango publicado es coherente con denuncias más
  escasas que las visitas.
- **Criterio.** Se suman dos términos a `CriterioActual`: caída de consumo, `peso_caida·clip(1 − cambio, 0, 1)`
  (con `cambio_consumo_propio`), y balance del transformador,
  `peso_balance·disponible·clip(balance/escala, 0, 1)` con `escala_balance_kwh = 200` (SUPUESTO fijado antes de
  calibrar: ≈ 2 ladrones medios de 0,35·250 kWh por transformador, ≈ 3,7 desvíos del ruido de 54 kWh). Los pesos
  valen 0 por defecto: con ellos en 0 no se hace ninguna operación nueva y el historial es bit a bit igual.
  `peso_balance` y la escala se mudaron de `ConfigRegla` al criterio; en `regla_balance` el orden de las sumas
  pasa de (criterio + factura + balance) a (criterio + balance + factura): las propensiones pueden diferir en el
  último bit (las reglas no entrenan y no se reportan en este PR) y su `peso_balance` pisa el del criterio de
  producción: revisar las reglas a mano cuando se usen con producción. El desempate de `elegir_combinacion`
  agrega menor `peso_caida + peso_balance` y menor `peso_balance` (valen 0 en las grillas viejas).
- **Compatibilidad.** Con `robo_por_casa: false` y pesos 0 las huellas no cambian (`HUELLAS_V0`,
  `HUELLAS_DINAMICA`, `pueblo_v0.csv`, huella del historial y los tests de que el criterio reproduce el
  historial pasan sin cambiar los valores esperados). Los manifiestos viejos cargan (los pesos nuevos valen 0).
- **`--calibrar` usa los 40 pueblos de ajuste** (antes los 50, validación incluida; #62) salvo que la config
  diga `calibracion.pueblos: entrenamiento`: `historial.yaml` sigue con los 50 para reproducir la tabla del
  24/11 e `historial_produccion.yaml` usa los 40 de ajuste. La copia de salida es configurable
  (`calibracion.salida`).
- **Métricas nuevas** por episodio: `pct_visitas_denunciadas`, `denuncias_por_mil_semana`,
  `pct_denuncias_con_robo` (P(roba | denuncia) empírica) y `pct_hallazgos_conexion_directa`.

**Calibración del criterio.** Regla escrita y commiteada antes de correrla (commit `a4be9c9`):
pueblo de producción con denuncias *baja* y λ = 0,0007, criterio con ε = 0, 40 pueblos de ajuste; cumple si
la media de aciertos está en 13–25 % y al menos el 90 % de los pueblos también; gana la media más cercana a 19 %;
empate: menor `peso_caida + peso_balance`, después menor `peso_balance`. Grilla: `peso_caida` en
{0; 0,5; 1; 1,5; 2; 3} × `peso_balance` en {0; 0,5; 1; 2}. El rango salió de un prototipo descartable en 10
pueblos de ajuste (1000–1009) que solo sirvió para elegir la grilla y el nivel de producción (no se reporta como
resultado). Corrida `runs/20261214T202424Z_calibracion_criterio` (24 × 40 = 960 episodios, ≈ 20 s). Elegidos
**peso_caida = 0,5 y peso_balance = 0,5** (media 19,3 %, 100 % de los pueblos en rango; no está en el borde
superior de la grilla):

| peso_caida | peso_balance | media de aciertos | % de pueblos en rango |
|---|---|---|---|
| 0 | 0 | 15,5 | 82,5 |
| 0 | 1 | 17,9 | 97,5 |
| 0,5 | 0 | 17,8 | 100 |
| **0,5** | **0,5** | **19,3** | **100** |
| 0,5 | 1 | 20,6 | 100 |
| 1 | 0 | 20,7 | 100 |
| 1,5 | 0 | 22,8 | 92,5 |
| 2 | 0 | 24,9 | 55 |

Sin los términos nuevos (0 y 0) no cumple (82,5 % de los pueblos en rango): hace falta alguna alerta más.
Tabla completa en `outputs/results/calibracion_criterio_produccion.csv`.

**Re-chequeo de λ.** Con el criterio nuevo se corrió `--calibrar-entrada` con la regla de #57 sin cambios
(`runs/20261214T202501Z_calibracion_entrada`): la elegida sigue siendo **λ = 0,0007** (media 5,07 %, final
5,14 %), así que no hizo falta repetir `--calibrar`. Vecinas: 0,00065 → 4,90 / 4,86 %; 0,00075 → 5,23 / 5,42 %.
Las tablas de `outputs/results/calibracion_entrada.csv` y `prevalencia_referencias.csv` se sobrescribieron con
el pueblo nuevo; las de #57 quedan en el commit `3126547`. Referencias en 10 pueblos de ajuste: criterio_e0
5,02 / 5,10 % de prevalencia y 18,0 % de aciertos; azar 5,46 / 5,88 % y 5,7 %; oráculo 1,75 / 0,57 % y 99,8 %.

**Barrido de denuncias** (`--barrido-denuncias`, `runs/20261214T202531Z_barrido_denuncias`, 160 episodios en
los 10 pueblos de **validación**, 9 s en la Mac; no se eligió nada con esto). Referencias sin entrenar, mismo
criterio calibrado para *baja*, medias entre pueblos:

| Nivel | Política | Aciertos | % de visitas a denunciadas | Denuncias ‰/sem | P(roba \| den.) | Prev. media | Prev. final | % hallazgos colgados |
|---|---|---|---|---|---|---|---|---|
| actual | azar | 5,4 | 6,5 | 63,8 | 26,0 | 5,56 | 6,01 | 27,8 |
| actual | criterio_e0 | 32,1 | 100 | 61,3 | 22,0 | 4,52 | 4,60 | 18,0 |
| actual | oráculo | 99,9 | 30,4 | 54,6 | 10,0 | 1,81 | 0,84 | 28,3 |
| media | azar | 5,4 | 0,3 | 2,0 | 34,4 | 5,56 | 6,01 | 27,8 |
| media | criterio_e0 | 26,4 | 84,0 | 1,8 | 24,7 | 4,72 | 4,74 | 69,4 |
| media | oráculo | 99,9 | 1,6 | 1,6 | 13,5 | 1,81 | 0,84 | 28,3 |
| baja | azar | 5,4 | 0,03 | 0,48 | 33,9 | 5,56 | 6,01 | 27,8 |
| baja | criterio_e0 | 18,7 | 29,2 | 0,45 | 29,6 | 5,02 | 5,25 | 51,9 |
| baja | oráculo | 99,9 | 0,45 | 0,38 | 13,6 | 1,81 | 0,84 | 28,3 |
| nula | azar | 5,4 | 0 | 0 | — | 5,56 | 6,01 | 27,8 |
| nula | criterio_e0 | 14,9 | 0 | 0 | — | 5,17 | 5,42 | 16,0 |
| nula | oráculo | 99,9 | 0 | 0 | — | 1,81 | 0,84 | 28,3 |

Tabla completa (con `criterio`) en `outputs/results/barrido_denuncias_validacion.csv`. Las denuncias por mil
observadas (61,3 / 1,8 / 0,45 / 0) son algo menores que las supuestas (62,5 / 2 / 0,5 / 0) porque el criterio
baja la prevalencia. Con el nivel *actual* el criterio visita una casa denunciada el 100 % de las veces, y de
los denunciados roba el 22 % (24 % nominal); el oráculo visita una denunciada el 30 % de las veces.

**Lo que se ve.** (1) Con denuncias *actuales* el criterio acierta 32 % (por encima del rango publicado: el
rango implica denuncias más escasas). (2) A medida que las denuncias escasean el criterio cae de 32 a 26, 19 y
15 % y deja de visitar casas denunciadas. (3) Sin denuncias, el criterio encuentra casi solo medidores por la
caída de consumo; el colgado solo aparece por el balance de la zona (12–16 % de los hallazgos son colgados,
contra el 28 % de la población de ladrones): resultado esperado, no un bug. (4) El oráculo no depende del
nivel. (5) Los niveles *media* y *baja* no son comparables con el resto sin tener en cuenta que el criterio
fue calibrado solo para *baja*.

**Riesgos.**
- La alerta de caída es optimista: solo la muestran los ladrones con medidor que *empiezan* en el episodio (λ)
  o vuelven de un freno; los iniciales robaban desde antes y su cambio ≈ 1. Con variación mensual i.i.d.
  σ = 0,15 una caída de 0,35 casi no se confunde con ruido; en ECD-UY la variación es mayor (revisar en #46).
- Supuestos fuertes: X, P = 1/3, 10:1, 30 % de colgados, κ, nivel de producción *baja* y escala de 200 kWh. Los
  resultados del barrido son condicionales a ellos.
- Con el nivel *media* (4 denuncias/semana > 3 visitas) las denuncias no visitadas se pierden a la semana; con
  una cola persistente el criterio rendiría algo más. Anotado como alternativa para #46.
- `pct_tramos_encontrados` y la demora censurada siguen contando como "no encontrado" al que deja por μ (resuelto: ver 14/12, preparación para entrenar).

**Pendiente (fuera de este cambio).**
- Barrido con la logística por valor sin revisita e IQL muestreada en diferencia pareada: necesita regenerar
  `historial_produccion.yaml` y entrenar, en GCP después de #59. La config de entrenamiento de producción tiene
  que declarar `cambio_consumo_propio: log_z` en los tipos del normalizador (como `configs/e5_recetas.yaml`).
- Confirmar X, P(roba | denuncia), 10:1, la fracción de colgados y la intensidad con la cooperativa (#46).
- Todo lo de #46 (máscaras, balance degradado, curva de historial). Con `robo_por_casa`, #46 tiene que usar las
  probabilidades por tipo.
- Recetas tdd2022 con robo por casa (hoy excluyentes); ECD-UY con robo por casa está permitido pero no se probó.
- Agregar las métricas nuevas a `analisis.METRICAS_PAREADAS` y a las figuras.
- Revisar las reglas a mano (`evaluar_reglas.py`) con el criterio de producción.

### 2026-12-14 — Historia de la casa en la observación y final como truncamiento (#59)
**Síntoma.** La observación solo traía la denuncia de la semana: una casa denunciada tres veces en un mes se veía
igual que una denunciada una vez, y la red no sabía cuándo se encontró a un reincidente (IQL visitaba reincidentes
el 48 % de las veces sin saber hace cuánto se los halló). Además el último paso de cada episodio era terminal
(`done = 1`), y el valor real baja de ≈ 30 al comienzo a 0 al final, sin que la observación diga cuántas semanas quedan: un final artificial, porque en producción la
cooperativa sigue operando.

**Hipótesis.** (1) Un resumen de la historia de cada casa, hecho solo con lo que la cooperativa registra, da a la
red lo que hoy tiene que adivinar. (2) Tratar el final como truncamiento (bootstrapear con V(s′) de la foto final)
saca la caída artificial de V sin tocar las fórmulas de IQL y DQN.

**Decisión.**
- **Cuatro columnas nuevas, detrás de `usar_historia_casa` (apagado por defecto),** al final de
  `nombres_features`: `denuncias_4_semanas` y `denuncias_12_semanas` (cuentan la semana actual, así que son ≥ que
  `denuncia_semana`), `anios_desde_hallazgo` (años desde el último hallazgo, tope 1; 1 si nunca) e
  `inspecciones_previas` (con y sin hallazgo). Las denuncias se anotan al sortearlas; hallazgos e inspecciones
  entran al cerrar la semana, igual que `antecedente_positivo`, así que dentro de la semana no cambian y la foto
  semanal del historial sigue reconstruyendo la observación viva (`verificar=True` pasa). Nada mira `_robando`,
  el tipo, la intensidad ni los frenos (test que recalcula las columnas solo con el registro).
- **Ventanas de denuncias en vez de decaimiento:** es un conteo que la cooperativa tiene y se explica en una
  frase.
- **Años con tope 1 y "nunca" = 1,** no semanas con `z` ni "0 si nunca": con 0 la feature no es monótona (0 =
  nunca, 1 = recién hallada). En semanas con `z` la columna tenía media 51,7 y desvío 3,2 en el prototipo, y una
  casa hallada hace una semana quedaba en z ≈ −16, un extremo que domina el máximo de Deep Sets. En años con
  `identidad` queda en (0, 1].
- **Conteos con `identidad`, no `z`.** En producción las denuncias son rarísimas: `denuncias_12_semanas` vale 0 el
  99,5 % del tiempo (desvío 0,072) y con `z` un 1 sería z ≈ 14; las inspecciones previas llegan a 8 (z de 3 ≈ 7).
- **Tope de 8 en `inspecciones_previas`.** 8 es el máximo que alcanza el criterio en producción; sin tope, una
  política que vuelve a los reincidentes llega a 30 inspecciones de una casa en un episodio y sale del rango visto
  en entrenamiento (columna `identidad`, pooling por máximo). La huella de producción no cambia por el tope (el
  oráculo no llega a 8).
- **Compatibilidad.** El estado nuevo se guarda siempre pero no sortea nada: con el flag prendido `info`, las
  columnas viejas y el estado de los tres generadores no cambian (test). Con el flag apagado las huellas viejas
  (`HUELLAS_V0`, `HUELLAS_DINAMICA`, historial, producción de #58) dan lo mismo. `inspecciones_previas` y no
  `visitas_previas`, porque `PoliticaConRegistro` ya escribe esa clave.
- **`truncar_final` es una opción de entrenamiento, no del historial** (`DatasetHistorial(..., truncar_final)` y
  `entrenamiento.truncar_final`, por defecto `false`): sirve con cualquier historial porque el `.npz` ya guarda la
  foto final. La última transición se arma como un cambio de semana: s′ = foto final sin marcas, todas las casas
  disponibles, una semana de visitas y `done = 0`, con el γ de la transición (0,98). Las fórmulas de IQL y DQN no
  cambian: solo se extrajo `objetivo_q` para poder testearlo con un lote armado a mano. `DatasetOffline` y la
  generación del historial no cambian (se sigue guardando `done = 1`).
- **Aproximación de s′.** La foto final es la de la semana 104 con el balance del mes que se acaba de cerrar: no
  incluye los hallazgos ni las inspecciones de las 3 visitas de esa semana, ni denuncias ni dinámica nuevas, y la factura y el cambio de consumo siguen siendo los del mes anterior (el balance es del último mes). Simular
  de verdad la semana 105 obligaría a sortear y a facturar un mes 24 que no existe, y cambiaría la foto final de los
  historiales viejos. Afecta a 1 transición de 312 por pueblo.
- **Catálogo de tipos y checkpoints.** `TIPOS_PUEBLO` pasa a ser el catálogo de todas las features posibles (suma
  `cambio_consumo_propio` y las cuatro nuevas); como `Normalizador.ajustar` exige tipos y features iguales, los
  tests toman el subconjunto con `tipos_de`. `guardar_modelo` verifica que el normalizador tenga las features del
  modelo y `cargar_modelo` acepta `nombres_features` para verificar contra el pueblo donde se evalúa.
- **Producción.** `pueblo_produccion.yaml` prende `usar_historia_casa`.

**Verificación.** Con el flag prendido, en los 40 pueblos de ajuste y con los dos criterios (ε = 0 y 0,05):
`accion`, `prob_accion`, `hallazgo`, `r_economica`, `cobro_kwh` y las 10 columnas viejas de `fotos` idénticas bit a
bit. Las calibraciones de #57 y #58 siguen valiendo: `calibrar` con (0,5; 0,5) da media 19,26 % y 100 % en rango, y
`calibrar_entrada` con λ = 0,0007 da prevalencia media 5,07 % y final 5,14 %, idénticas con y sin el flag. La huella
del pueblo de producción cambia a propósito (entran 4 columnas al hash): `15dcf14b…a5ea`; con el flag apagado
recupera la de #58 (`eba2c680…9bd3`), así que la trayectoria es la misma.

**Riesgos.**
- V(s′) puede quedar apenas alto: un ladrón hallado en la última semana sigue "sin antecedente" en la foto final.
- Con γ = 0,98 por semana el horizonte efectivo es ≈ 50 semanas: los valores crecen respecto del entrenamiento
  terminal (útil al leer las curvas). El override de γ es del PR de #43 (hecho: ver 14/12, preparación para entrenar).
- E2 (`valores.csv`) compara Q con el retorno truncado a 2 años; con `truncar_final` Q estima el valor sin final y
  cerca del final Q > retorno real por diseño: la comparación deja de ser directa.
- Memoria en GCP: las fotos pasan de 10 a 14 features (40 pueblos × 105 × 2000 × 14 × 4 B ≈ 470 MB por proceso,
  antes ≈ 336 MB; con `trabajos > 1` cada proceso carga su copia) y el `.npz` crece ≈ 40 %.
- Señal débil: con denuncias *baja* (≈ 1 por semana en el pueblo) las ventanas valen casi siempre 0 o 1.
- `inspecciones_previas` y `antecedente_positivo` cuentan desde el inicio del episodio (2 años); en producción
  habría que contarlas en una ventana de 2 años para no salir del rango de entrenamiento. Al empezar el episodio
  nadie tiene historia, a diferencia de una cooperativa real.

**Pendiente.**
- Ablación (IQL y logística con y sin cada grupo de features, en validación) en GCP, con la tanda de entrenamiento;
  su resultado cierra el "terminado cuando" del issue.
- Regenerar `historial_produccion` en GCP (con el flag ya prendido) y la config de entrenamiento de producción, que
  tiene que declarar los tipos de las 14 features y decidir `truncar_final: true`.
- Simular una semana 105 real, contar `inspecciones_previas` en ventana fija y la cola de denuncias abiertas (#46).

### 2026-12-14 — Preparación para entrenar: cortes en validación, γ por config y tramos que terminan solos (#61, #43)
**Síntoma.** La Q de IQL seguía subiendo a los 10.000 pasos (tabla de #61) y el checkpoint se guardaba solo al
final. No había forma de pisar γ sin regenerar el historial (#43). La demora censurada valía 104 para un tramo que
terminaba solo por μ. Y no había config de entrenamiento de producción ni lanzador para la máquina con GPU.

**Decisión.**
- **Checkpoints** (`entrenamiento.cada_checkpoint`, null por defecto) en `runs/<corrida>/checkpoints/`, fuera de
  `modelos/` para que la evaluación final no los levante. El callback no toca el método ni el generador: entrenar con
  o sin cortes da el mismo modelo, y entrenar k pasos da el corte k.
- **Corte en validación.** Se evalúan todos los cortes en los mismos 10 pueblos (sin estimador de valor, más barato)
  y se escribe `curva_validacion.csv` y `corte_validacion.csv`. Regla fijada en la config (`corte`): el primer paso a
  ≤ 0,5 puntos del máximo de `aciertos_pct`; prefiere menos pasos y no persigue un máximo aislado. En test no se
  evalúan cortes (`cada_checkpoint` tiene que ser null).
- **Reentrenar en test** hasta el paso elegido (`metodos.<m>.pasos` en la config congelada) en vez de reevaluar el
  checkpoint de validación: se mantiene la regla de #62 (el test sale solo de una config congelada y commiteada) y,
  en la misma máquina, el modelo de test tiene que ser igual al checkpoint elegido (control gratis de #64;
  `analizar_resultados.py iguales` compara corridas sin los tiempos).
- **γ por config** (`gamma_entre_semanas`, `gamma_dentro_semana`, #43): se pisa en `DatasetHistorial` según la
  posición en la semana, no por "γ ≠ 1". Con null no se toca nada.
- **Tramos que terminan por μ.** El pueblo informa `info["salieron"]` al cerrar la semana (solo con μ > 0). Se
  cuentan aparte (`pct_tramos_terminados_solos`, columna nueva al final) y no se excluyen: μ no depende de la
  política y un ladrón hallado no puede salir, así que los que salen son justo los que no se encontraron a tiempo;
  excluirlos premiaría a la política lenta (con el azar, 8,3 % de encontrados pasaría a 14,4 %). Siguen siendo "no
  encontrados" en `pct_tramos_encontrados`, y en la censurada valen lo que robaron sin ser encontrados en vez de
  104. Prototipo (pueblo de producción, validación 1040–1042): azar 8,3 % encontrados, 42,2 % terminados solos,
  censurada 97,9 antes y 68,7 ahora; criterio 22,0 %, 36,5 %, 85,8 y 59,9; oráculo 86,6 %, 8,9 %, 19,6 y 12,4.
  Fuera de este arreglo: el tramo que termina porque lo frena un vecino sigue valiendo 104 (cambiarlo alteraría las
  métricas de `pueblo_dinamica`).
- **Configs `prod_*`:** 100.000 pasos (la Q seguía subiendo; horizonte ≈ 50 semanas con γ = 0,98 y `truncar_final`),
  cortes cada 5.000, `truncar_final: true`. Las de γ = 0 usan 50.000 pasos (sin bootstrap, o a lo sumo 3 pasos, la Q
  converge antes) y una segunda β = 30 porque con γ = 0 la ventaja tiene otra escala y #43 pide igualar el peso medio
  de AWR. `dispositivo: cuda`: en CPU 100.000 pasos de IQL serían ≈ 66 h por semilla.
- **Lanzador y runbook:** `scripts/tanda.sh` y `docs/tanda-gpu.md` (PC de escritorio con Windows, vía WSL2 con
  Ubuntu). `historial_produccion.yaml` suma las variantes `prod_e000` y `prod_e020`.

**Verificación.** Las huellas (`HUELLAS_V0`, `HUELLAS_DINAMICA`, `HUELLA_PRODUCCION`, `HUELLA_PRODUCCION_58`) y los
tests viejos no cambiaron. Entrenar con checkpoints da el mismo modelo; el checkpoint k es igual a entrenar k pasos;
la misma corrida dos veces en CPU da lo mismo, incluidos los cortes (`diferencias_entre_corridas`). Tests nuevos de
cortes, curva, γ, tramos, configs de producción (coherentes con `TIPOS_PUEBLO` y con las configs que nombra
`tanda.sh`) y una corrida chica de punta a punta. `pytest -q --ignore=tests/test_ecd_uy.py`: 392 pasan y 5 errores previos de `pyarrow` en la Mac; `ruff check src scripts tests` limpio.

**Riesgos.**
- Velocidad en la GPU de escritorio sin medir: el paso 6 del runbook la mide antes de lanzar.
- Determinismo en CUDA: solo se garantiza en la misma máquina y con las mismas versiones.
- 10 pueblos y 3 semillas: la tolerancia reduce el sesgo de elegir el máximo, pero no lo anula.
- Los cortes se evalúan sin estimador: la E2 por corte no queda (sale de la evaluación final).
- E2 (`valores.csv`) no es comparable en las configs `prod_e005_gamma0*`: Q se entrenó con γ = 0 y se compara contra el retorno con el γ del pueblo.
- β = 30 para γ = 0 es una apuesta; si ninguno iguala el peso medio, se agrega otro β.
- `truncar_final` hace crecer la Q: 100.000 pasos pueden no alcanzar. No hay reanudación desde los cortes (no guardan
  optimizadores ni redes objetivo).
- Si se corta la luz o se reinicia a mitad de una config, se pierde esa config (hasta ≈ 7 h): la reanudación es por
  config, no por modelo.
- En WSL2, revisar el límite de memoria (≈ 6 GB con 3 trabajos).

**Pendiente.** Regenerar los historiales de producción, la tanda, elegir en validación, congelar, test, E2 con el
crítico convergido, figuras de `v_medio` y de la curva de validación, y agregar `pct_tramos_terminados_solos` a
`analisis.METRICAS_PAREADAS`. Vecinos en los tramos.

### 2026-12-15 — Clasificador que se queda en el soporte del criterio (#63)

**Síntoma.** IQL se queda en el soporte del historial (99,8 % de sus visitas a casas denunciadas en el simulador
viejo) y el clasificador ordena las 2000 casas; con ε = 0 el clasificador con la regla cae a 10,5–11,3 %. En
producción "tener denuncia" ya no define el soporte (≈ 1 denuncia por semana en el pueblo).

**Hipótesis.** Si un clasificador restringido al soporte del criterio se acerca a IQL, lo que aporta IQL es quedarse
en el soporte y no el horizonte.

**Decisión.**
- π = propensión del criterio del manifiesto **con ε = 0**, recalculada en vivo con `CriterioActual.probabilidades(obs)`
  (solo features observables). Con el ε del historial π es casi binaria (ver evidencia) y las variantes `umbral` y
  `alfa` degeneran; con ε = 0 es continua y es la fórmula que tiene la cooperativa (`criterio_e0`).
- Tres variantes en `PoliticaTopK` (campos `criterio`, `soporte`, `parametro_soporte`; sin soporte todo igual): `top_n`
  (las N de mayor π, los empates en la N-ésima entran), `umbral` (π ≥ umbral; si ninguna llega, la de π máxima) y
  `alfa` (puntaje · π^α). Se aplican en `elegir`, así `medir_empates` no cambia; con la regla de no revisitar, sobre
  las casas permitidas.
- Grillas fijadas mirando solo π, nunca resultados (transparencia: el prototipo de tiempos del planificador imprimió
  los aciertos de un GBM sin soporte en los pueblos de validación 1040–1041; no se eligió nada con eso): N ∈ {3, 10, 30, 100, 300}, umbral ∈ {1e-4, 1e-8, 1e-12, 1e-16},
  α ∈ {0,01; 0,03; 0,1; 0,3}; bases `prob` y `valor`, con y sin la regla: 52 políticas nuevas por modelo y semilla.
- Elección en validación por familia (modelo, base, tipo y regla): mayor `aciertos_pct` medio; empate, el primero de la
  grilla. Queda en `soporte_validacion.csv`. Nunca se mira test.
- Configs `clasificador_prod_{e000,e005,e020}.yaml` (14 features, `hilos: 2`); `tanda.sh` las lanza con
  `entrenar_clasificador.py` (CPU). La comparación pareada contra IQL (`analizar_resultados.py pareada --corte
  --todos-los-clasificadores`) suma el resultado neto y toma IQL en el corte elegido en validación.

**Evidencia (prototipo descartable, pueblos de ajuste 1000–1009, semanas 2–103).** Casas con π ≥ umbral (criterio ε = 0,
p10 / mediana / p90):

| umbral | `prod_e000` | `prod_e005` | `prod_e020` |
|---|---|---|---|
| 1e-4 | 1 / 2 / 334 | 1 / 2 / 198 | 1 / 2 / 194 |
| 1e-8 | 1 / 3 / 1748 | 1 / 3 / 1519 | 1 / 3 / 1423 |
| 1e-12 | 2 / 8 / 1971 | 2 / 9 / 1971 | 2 / 10 / 1966 |
| 1e-16 | 9 / 798 / 1985 | 9 / 790 / 1984 | 9 / 806 / 1980 |
| 1e-20 | 930 / 1968 / 1994 | 931 / 1967 / 1994 | 911 / 1963 / 1992 |

Con el ε del historial, π_β de la casa de mayor puntaje (mediana de las semanas 20, 40, 60, 80, 100): 0,949 en `prod_e005` y
0,795 en `prod_e020`, y la segunda casa vale 6·10⁻⁴ y 5·10⁻³; con esos valores un umbral solo deja la primera casa o todas.
El recálculo de π_β con el ε del manifiesto reproduce `prob_accion` bit a bit (test `test_criterio_sin_azar_reproduce_la_propension_del_historial`).
Tiempos del plan (Mac M2, 1 hilo, por episodio): GBM `prob` 2,35 s, GBM `valor` 3,8 s, logística `prob` 0,06 s,
logística `valor` 1,5 s; el soporte suma ≈ 0,04 s.

**Verificación.** Tests viejos sin cambios. Control bit a bit: la misma corrida chica (historial sintético de los tests,
config `clasificador_e005.yaml`, 1 semilla) en `main` y en la rama da iguales `metricas.csv`, `resumen.csv`,
`clasificacion.csv` y `empates.csv` sin la columna `segundos` (el historial `e005` de la Mac no tiene `cobro_kwh`, así
que no sirvió para el control). `pytest -q --ignore=tests/test_ecd_uy.py` en un worktree limpio: 419 pasan y 5 errores previos de
`pyarrow`; `ruff check src scripts tests` limpio.

**Riesgos.**
- ε = 0 en vez del π_β exacto: es una decisión. Para el exacto basta no hacer `replace(..., epsilon=0.0)` en
  `criterio_sin_azar` y sacar la validación de ε de `_validar_soporte`.
- El umbral es inestable entre semanas (con 1e-8 el soporte va de 1 casa a ≈ 1500 según la semana); `top_n` es el
  soporte estable.
- Empates de `top_n`: en las primeras semanas el criterio con ε = 0 empata en muchas casas y `top_n` deja más de N
  casas en ≈ 8 % de los pasos (máximo 2000); en esos pasos la variante actúa como el clasificador solo.
- PyYAML lee `1e-8` como texto: las configs usan `1.0e-8` y `variantes_de_soporte` rechaza valores que no son números.
- Se elige entre 13 valores en 10 pueblos de validación, y el corte de IQL también se eligió ahí: la comparación de
  validación es optimista para los dos; la definitiva es en test, con configs congeladas.
- Con la regla de no revisitar, π se renormaliza sobre las casas permitidas: el soporte puede incluir alguna casa más.
- `hilos: 2`: la logística (BLAS) puede diferir en el último bit si cambia la cantidad de hilos.
- No hacer `git pull` en la VM mientras corre `tanda.sh`.

**Pendiente.** Correr las tres configs en la VM (paso 11 del runbook), la comparación pareada y la tabla con la frase del
"terminado cuando" (si un clasificador con soporte alcanza a IQL, con qué ε); congelar y correr test una sola vez;
historiales viejos (`e000`, `e005`, `e020`) con una config propia.

### 2026-12-15 — Greedy contra muestreada: temperatura y soporte (#44)

**Pregunta.** En las corridas viejas la greedy acierta menos que la muestreada (IQL 24 contra 30 %, BC 9 contra
18 %), aunque las dos usan los mismos puntajes de `RedPolitica`. Dos hipótesis: (1) soporte, la greedy cae en casas
que el criterio casi no elige; (2) factura baja, la greedy va a facturas relativas bajas (casas que consumen poco) y
acierta menos en las primeras visitas.

**Método.** Todo sale de `scripts/analizar_comportamiento.py`, que reevalúa en vivo sin reentrenar.
- `--corte` evalúa un solo checkpoint por método y semilla: el del corte de `<m>_muestreada` (`<m>_greedy` en DQN).
  La greedy y todas las T usan la misma red, así que la comparación es solo de la regla de decisión.
- `--temperaturas 0.5 2` suma `<m>_muestreada_t<T>` = softmax(logits / T), con el mismo rng que la oficial.
  T = 1 queda bit a bit igual (`x / 1,0 == x`). T → 0 da la greedy de π, no el límite sin KL (ese es β → ∞); T no
  cambia el entrenamiento.
- Soporte: cada visita registra la propensión del criterio de la casa elegida (`prop_criterio` con el ε del
  historial, `prop_criterio_e0` con ε = 0) y `n_disponibles`. `soporte_criterio.csv` informa la propensión relativa
  π_β·n (1 = como el azar): mediana del log10 y % bajo el azar, más memoria y antecedente, en todas las visitas y
  en las primeras. El criterio está muy concentrado (temperatura 0,05), por eso no se usan medias.
- `quintiles.csv`: aciertos en las primeras visitas por quintil de `factura_relativa_zona` y de `balance`, con bordes
  comunes a las políticas comparadas. `temperaturas.csv`: media por pueblo y diferencia pareada contra T = 1.

**Decisión.** La política oficial sigue siendo la muestreada con T = 1. Las otras T son sensibilidad, solo en
validación (`--temperaturas` y `--corte` rechazan el split de test).

**Verificación.** Tests nuevos: temperatura (chica = greedy, T = 1 igual que antes, inválidas), nombres y
políticas extra sin cambiar las actuales, propensión del criterio sin cambiar las columnas viejas, métricas desde
las visitas iguales a `correr_episodio`, tablas a mano y el script de punta a punta con una corrida chica (la fila
T = 1 coincide con `valor_elegido` del corte). `pytest -q --ignore=tests/test_ecd_uy.py`: 409 pasan y 5 errores
previos de `pyarrow`; `ruff check src scripts tests` limpio.

**Resultado.** En producción la greedy empata o mejora a la muestreada. En `e020`, BC sube de 17,2 a 19,9 % e IQL de 22,8 a 23,1 % (`temperaturas_*_prod_e020.csv`).
La brecha de las corridas viejas no se repite, y el soporte la explica al revés: ahora la que sale del soporte es la muestreada. En las primeras visitas de IQL, la propensión cae bajo el azar en 5,2 % con greedy y 37,8 % con muestreo (`soporte_criterio_*_prod_e020.csv`).
Se descarta la factura baja como explicación de una caída. En ese historial, el quintil de menor factura da 46,8 % de acierto para IQL greedy y el mayor, 24,4 % (`quintiles_*_prod_e020.csv`).
Ver la lectura de la tanda del 2026-12-17 (#44).

Comando, en la VM `tanda-robo` y por cada `prod_e005`, `prod_e000`, `prod_e020`:
`python scripts/analizar_comportamiento.py --corrida "$corrida" --corte --temperaturas 0.5 2`.

```bash
# En la Mac: llevar la rama a la VM (no tiene remoto de GitHub).
git bundle create /tmp/rama44.bundle feature/44-temperatura-soporte
gcloud compute scp /tmp/rama44.bundle tanda-robo:~/rama44.bundle --project spartan-concord-500318-f7 --zone us-central1-c

# En la VM: traer la rama sin cambiar el árbol.
cd ~/TPF_RL && source .venv/bin/activate && export PYTHONPATH=src
git fetch ~/rama44.bundle feature/44-temperatura-soporte:feature/44-temperatura-soporte
# NO hacer checkout hasta ver "Tanda completa." en runs/tanda/tanda.log: los procesos con spawn
# vuelven a importar el código del disco.
git merge-base --is-ancestor <commit_vm> feature/44-temperatura-soporte && echo ok   # commit_vm = el de la tanda
git checkout feature/44-temperatura-soporte
for nombre in prod_e005 prod_e000 prod_e020; do
  corrida="$(cat runs/tanda/$nombre.hecho)"
  python scripts/analizar_comportamiento.py --corrida "$corrida" --corte --temperaturas 0.5 2 \
    > "runs/tanda/comportamiento_$nombre.log" 2>&1
done
```

Antes de volver a lanzar `tanda.sh` (por ejemplo para el clasificador de #71): volver al commit de la tanda
(`git checkout <commit_vm>`) y mover o hacer `git stash -u` de los CSV nuevos de `outputs/results/`, porque
`tanda.sh` se niega a correr con el árbol sucio.
Control: `aciertos_pct_media` de T = 1 igual, a menos de 1e-9, al `valor_elegido` de `corte_validacion.csv` (la diferencia sale de sumar en distinto
orden; en IQL difiere en un ulp).

**Riesgos.**
- El corte se eligió maximizando la muestreada (T = 1) en los mismos 10 pueblos de validación: T = 1 tiene una
  pequeña ventaja de selección. Mitigación: correr también sin `--corte` (modelo final); `curva_validacion.csv`
  trae la brecha greedy/muestreada en cada paso.
- Con 10 pueblos los IC95 pareados son anchos: T no se elige con esto.
- La propensión se mide en los estados que visita cada política, no en la densidad del historial: "fuera del
  dataset" es una aproximación.
- Bins finos en los quintiles: la tabla trae `visitas` para leerlo con cuidado.
- Las trayectorias con distinta T divergen tras la primera elección distinta, aunque el rng sea el mismo.
- Comparar contra el control en otra máquina puede no ser exacto (punto flotante): correr en la VM.

### 2026-12-15 — No inspeccionar: regla de umbral (#60, parte 1)

**Síntoma.** Hoy hay que usar siempre las 3 visitas de la semana, aunque la mejor casa disponible tenga poca chance de
robo. El issue pide dejar que la política no inspeccione y comparar una regla de umbral sobre la logística calibrada
(este PR) con IQL con la acción nueva (PR B, otra rama).

**Decisión.**
- **D1. La acción es `n_casas`** (el índice que sigue a la última casa), con el helper `no_inspeccionar(obs)`. No es
  `None` porque `Politica.elegir` devuelve `int` y el historial guarda la acción en `int16`; no es `-1` porque
  `features[-1]` tomaría la última casa en silencio (con `n_casas` una indexación olvidada da `IndexError`). Sin flag
  en `ConfiguracionPueblo`: la acción siempre es válida y ningún criterio, referencia ni modelo existente la devuelve,
  así que no cambia ninguna config, manifiesto ni huella.
- **D2. El paso.** Consume el lugar (`_visitas += 1`, cierre de semana, facturación y γ igual). Sin hallazgo: `r_simple = 0`,
  `cobro_kwh = 0`, y no cambia nada del registro (marca, memoria, antecedente, tasa de la zona, inspecciones previas, años
  desde el hallazgo). No hay sorteos nuevos. Recompensa económica = `−tarifa·pérdida_imputada`: no se paga la visita pero la
  pérdida de los meses que cierra el paso se imputa igual. `info` gana `inspeccion` (bool, siempre) y no trae
  `conexion_directa` al saltear. El lugar no usado se pierde.
- **D3. Métricas.** `visitas` sigue siendo la cantidad de pasos (156 por año); `inspecciones` cuenta las que revisaron una
  casa. `aciertos_pct` pasa a ser hallazgos por inspección (NaN si no hubo ninguna); `costo_visitas_ars`,
  `resultado_inspecciones_ars`, `frac_visitas_memoria_sin_antecedente`, `pct_visitas_denunciadas` y `casas_distintas` se
  miden sobre inspecciones. El inicio de semana para contar denuncias se detecta por `info["semana"]` (con `disponibles.all()`
  un salto en el primer lugar las contaría 3 veces). `METRICAS_RESUMEN` suma `inspecciones`, `hallazgos` y
  `recompensa_total` al final (esta última no estaba en el plan: hace falta para elegir el umbral de la recompensa
  simple). **Aviso:** `aciertos_pct` se infla inspeccionando poco, así que nada que saltee se elige por aciertos.
- **D4. Puntaje y calibración.** La regla elige la casa como siempre (puntaje crudo, sin revisita) y **después** compara el
  puntaje calibrado de esa casa con el umbral; si no llega, `no_inspeccionar`. La calibración se ajusta **en vivo** en los
  40 pueblos de ajuste con la casa que elige la propia política base sin umbral: Platt para `prob`
  (σ(a + b·logit p̂), `LogisticRegression(C=1e6)`) y recta para `valor` (E[cobro] = máx(0, a + b·p̂·k̂)). Son dos números
  y suaves: la isotónica deja mesetas (varios umbrales dan la misma política). Si `b ≤ 0` el script falla ("el puntaje no
  ordena"). Solo la logística; sin soporte en la config por defecto (el mecanismo compone: basta nombrar una base como
  `prob_top10`).
- **D5. Umbrales teóricos** (**SUPUESTOS**, a confirmar con la cooperativa en #46): recompensa simple, inspeccionar si
  P > 0,1/1,1 = 1/11 ≈ 0,0909 (**SUPUESTO**: la penalidad de −0,1 por visita sin hallazgo es de diseño); cobro,
  inspeccionar si E[cobro] > `costo_visita / tarifa_kwh` = 30.000 / 150 = 200 kWh (**SUPUESTOS**: costo por visita de
  30.000 ARS y tarifa de 150 ARS/kWh, ambos "provisorios" desde el 20/11, sin derivación en el repo; y **SUPUESTO** de que la
  cuadrilla no se paga igual cuando no sale: si se paga igual, el costo evitable es casi 0 y no inspeccionar casi nunca
  conviene).
- **D6. Elección en validación** con regla fijada antes de correr (`configs/clasificador_umbral_prod_e005.yaml`): por
  familia (modelo, base) el umbral con mayor `<objetivo>_media` en los 10 pueblos de validación; candidatos: la base sin
  umbral (0) y la grilla; empate, el menor. Objetivo de `prob`: `recompensa_total`; de `valor`:
  `recompensa_economica_total` (neto), y además se reporta el que maximiza `resultado_inspecciones_ars` (cobro − costo, el
  miope). Sensibilidad al costo sin volver a simular (el neto es lineal en el costo):
  `neto(c) = neto_medio + (costo_visita − c)·inspecciones_media`, para c ∈ {0; 10.000; 30.000; 60.000} ARS (**SUPUESTOS**).
  `umbral_validacion.csv` trae además las diferencias pareadas (IC95) del elegido contra la base sin umbral y contra
  `criterio_e0`.
- **D7. Dónde corre.** Los tests y una corrida chica en la Mac. La corrida real (`prod_e005`, 3 semillas) va a la VM
  `tanda-robo` cuando termine la tanda: calibración ≈ 6,5 min + grilla ≈ 16 min + bases y referencias ≈ 3 min ≈ 25–30 min
  en un proceso (`hilos: 2`), sin GPU. Requiere `data/processed/historial/prod_e005`.

**Evidencia (prototipo descartable, solo pueblos de AJUSTE 1000–1011, nunca validación ni test).** Con la logística
(C = 1) y el GBM de cobro entrenados con 1000–1007:
- Sobre las visitas del criterio (fuera de muestra, 1008–1011) la logística está bien calibrada: p̂ medio 0,178 contra 0,184
  real. En vivo, sobre la casa que elige el top-k, sobreestima: `prob` sin revisita da p̂ 0,352 contra 0,264 real (bin ≥ 0,6:
  0,660 → 0,214); `valor`, p̂·k̂ de 149 kWh contra 83 kWh de cobro real (×1,8). Es la maldición del ganador más un
  cambio de distribución: hay que calibrar en vivo (por eso la calibración no se ajusta con las visitas del historial).
- Barrido con calibración isotónica en 1000–1007 y umbrales en 1008–1011 (2 años, media de 4 pueblos, sin IC; solo orienta la
  grilla; costos de hoy, **SUPUESTOS**):

| base | umbral calibrado | inspecciones | hallazgos | aciertos % | cobro − costo (M ARS) | neto (M ARS) |
|---|---|---|---|---|---|---|
| prob | 0 (sin umbral) | 312 | 82,5 | 26,4 | −5,89 | −39,15 |
| prob | 0,25 | 223 | 60,0 | 26,9 | −3,94 | −39,20 |
| prob | 0,30 | 72 | 21,8 | 30,4 | −0,98 | −39,57 |
| valor | 0 | 312 | 72,2 | 23,2 | −5,21 | −38,81 |
| valor | 75 kWh | 202 | 49,8 | 24,6 | −2,81 | −38,34 |
| valor | 100 kWh | 75 | 20,5 | 27,4 | −0,40 | −38,70 |
| valor | 200 kWh (teórico de cobro) | 18,5 | 6,0 | 32,4 | +0,33 | −39,29 |

  Con la recompensa simple no inspeccionar no conviene nunca (la casa elegida siempre tiene P calibrada ≥ 0,2, muy por encima
  de 1/11). Con la de cobro el umbral miope (200 kWh) corta el 94 % de las inspecciones y deja la caja de las inspecciones en
  positivo, pero el neto (que cuenta la pérdida del pueblo, que crece si se inspecciona menos) empeora; el mejor neto está
  en un umbral intermedio de unos 75 kWh. Los aciertos por inspección suben poco (26 a 30–33 %).

**Resultado.** Pendiente de la corrida en la VM: se completa con la tabla de validación (10 pueblos, 3 semillas, totales por
año; IC95 pareado contra la base) con las columnas política, umbral (unidad), inspecciones por año, ahorradas, hallazgos por
año, perdidos, hallazgos por inspección, cobro − costo y neto, para `criterio_e0`, la logística `prob` y `valor` sin umbral,
y el umbral elegido con `recompensa_total`, con el neto a 30.000 ARS y con cobro − costo; más la tabla por decil de
`calibracion_umbral.csv` y la sensibilidad al costo (umbral elegido e inspecciones por año para 0, 10, 30 y 60 mil ARS).
Al pie: "Costos y tarifa: SUPUESTOS a confirmar con la cooperativa (#46)". La frase del "terminado cuando" dirá cuántas
inspecciones ahorra la regla y cuántos hallazgos cuesta.

```bash
# En la VM, cuando termine la tanda (mismo procedimiento que #44: bundle de la rama, git fetch y checkout recién después de "Tanda completa.").
python scripts/entrenar_clasificador.py --config configs/clasificador_umbral_prod_e005.yaml
python scripts/analizar_resultados.py pareada runs/<clasificador_umbral_prod_e005> --contra clf_logistica_prob_sin_revisita \
  --salida outputs/results/umbral_prod_e005_pareado
# copiar curva_umbral.csv y umbral_validacion.csv a outputs/results/umbral_prod_e005_{curva,validacion}.csv
```

**Verificación.** Tests nuevos (22): en `test_pueblo.py` el salto no toca el pueblo ni sortea nada, recompensa económica a mano,
episodio entero de saltos, índices inválidos y robo por casa; en `test_evaluacion.py` inspecciones, denuncias sin duplicar y
política que nunca inspecciona; en `test_clasificador.py` umbral `None` igual a 0 (con y sin soporte), calibrado a mano,
ajuste y pendiente negativa, `puntajes_en_vivo`, grilla, elección y sensibilidad a mano, `.joblib` viejo y el script de
punta a punta con una corrida chica (no cambian `clasificacion.csv` ni `empates.csv`). Las huellas y todos los tests viejos
pasan sin cambiar valores esperados. Control bit a bit: la misma corrida chica (historial sintético, `clasificador_e005.yaml`,
1 semilla) en `main` y en la rama da `metricas.csv`, `clasificacion.csv`, `empates.csv` y `resumen.csv` iguales en las
columnas viejas (`metricas.csv` suma `inspecciones` antes de `segundos` y `resumen.csv` suma columnas al final).
`pytest -q --ignore=tests/test_ecd_uy.py` en un worktree limpio: 458 pasan y 5 errores previos de `pyarrow`;
`ruff check src scripts tests` limpio.

**Riesgos.**
- Todo depende de supuestos de costo (**SUPUESTOS** de costo por visita, tarifa y −0,1); los números se presentan como
  condicionales y la sensibilidad al costo va en la tabla.
- La calibración en vivo es de la política sin umbral: con umbral, las semanas salteadas cambian la dinámica (menos frenos) y
  la distribución se corre un poco (efecto de segundo orden).
- `valor` es lineal y la relación del prototipo es algo cóncava (crudo 97/137/212 → 69/79/107): la tabla por decil de
  `calibracion_umbral.csv` lo muestra. Si el desvío es grande, la alternativa es Platt para p̂ por un factor de escala para k̂.
- Se elige entre ≈ 11 umbrales en 10 pueblos de validación: el elegido es optimista y el neto es ruidoso (la pérdida del
  pueblo domina). Van IC pareados contra la base; la cifra definitiva sale en test con config congelada.
- Doble uso de los pueblos de ajuste (logística y regresor con las visitas del criterio, calibración con episodios en vivo): 2
  parámetros sobre ≈ 12.500 puntos, sobreajuste despreciable, anotado igual.
- `aciertos_pct` pasa a ser por inspección: las selecciones viejas por aciertos (corte de #61, soporte de #63) siguen valiendo
  porque ahí no hay saltos, pero nada que saltee se puede elegir por aciertos.
- `aciertos_pct_media` queda NaN para toda la política si en un solo episodio no hubo ninguna inspección (la curva usa el
  cociente de medias y la pareada filtra los NaN); `aciertos_pct` sigue en `_METRICAS_ANTERIORES`.
- `diferencias_entre_corridas` va a marcar como distintas una corrida de `main` y una de la rama, porque hay columnas nuevas
  (`inspecciones`, `hallazgos`, `recompensa_total` en el resumen y `inspeccion` en `valores.csv`).
- En las filas `neto_costo_<c>` de `umbral_validacion.csv`, el neto, cobro − costo y sus pareadas se recalculan al costo `c`
  (`neto_a_costo_media`); el resto de las filas va al costo de la config.
- `info` siempre trae `inspeccion` y `pasos`/`valores.csv` ganan una columna al final: puede romper código externo que compare
  dicts o columnas exactas (en el repo no hay).

**Pendiente.** PR B (rama `feature/60-iql-no-inspeccionar`): transiciones contrafácticas en `DatasetHistorial`, logit de no
inspeccionar en las redes e IQL con la acción nueva, comparado en diferencia pareada contra esta regla; la corrida en la VM de
este PR; congelar (`clasificador_umbral_prod_e005_congelada.yaml`, un valor por base; si validación elige umbral 0 en una base,
sacarla de `bases`, porque la base sin umbral ya se evalúa sola) y correr test una sola vez; confirmar
costo, tarifa y si la cuadrilla se paga igual con la cooperativa (#46). `PoliticaConRegistro` y `analizar_comportamiento.py`
no manejan saltos todavía.

### 2026-12-15 — No inspeccionar con IQL: transiciones contrafácticas (#60, parte 2)

**Síntoma.** El historial nunca saltea un lugar, así que ni AWR ni Q pueden aprender la acción de no inspeccionar: la
regla del PR A (umbral calibrado) es la única forma de saltear, y queda afuera de lo que IQL podría descubrir.

**Decisión** (rama `feature/60b-iql-no-inspeccionar`, apilada sobre el PR A, #73).
- **Transiciones contrafácticas pareadas, no filas sueltas.** Cada transición real trae su gemela
  `(s, no, r_no, s′_no)` con la misma `s`, `γ` y `done`. `len(dataset)` no cambia, los lotes reales salen idénticos a los de
  IQL sin la acción con la misma semilla (la comparación contra el control es pareada también en los datos) y Q(s, no) sale
  del mismo resumen del pueblo que Q(s, a); no hay una proporción arbitraria de saltos.
- **s′ contrafáctica del historial, sin volver a simular.** Dentro de la semana: la misma foto con las marcas de los lugares
  previos y una visita menos. En el último lugar: la foto de la semana siguiente con el registro de esa casa y de su zona sin
  esa inspección (`registro_sin_inspeccion`: memoria, años desde el hallazgo y tasa de la zona, en float64 como el
  simulador). No se excluyen las transiciones con hallazgo en el último lugar: excluirlas seleccionaría estados por la
  etiqueta a cambio de casi nada.
- **Recompensa del salto:** 0 para `simple` y `cobro`; `−tarifa·pérdida_imputada` para `economica`; misma escala, calculada
  solo con las transiciones reales.
- **IQL:** Q(s, no) por TD con V(s′_no); V es el expectil de max(Q_obj(s, a), Q_obj(s, no)) (el salto tiene soporte en todos
  los estados, así que el máximo no extrapola; el expectil de una mezcla de filas dependería de una proporción arbitraria
  de saltos y cambiaría la escala de V respecto del control); AWR sobre N + 1 logits con el peso del salto aparte. La
  candidata principal es argmax Q sobre N + 1 (`<m>_argmax_q_sin_revisita`): el umbral aprendido. Peso 1 para el salto y sin
  perilla.
- **Redes:** `cabeza_no = _mlp(h + 1, h, 1)` sobre el contexto del resumen, creada después de `cabeza`, solo con
  `con_no_inspeccionar`; sin la opción el `state_dict` y las salidas no cambian. `cargar_modelo` la reconstruye desde
  `params`.
- **Corte por recompensa:** `recompensa_total` y `recompensa_economica_total` entran a `METRICAS_CORTE`. Simple:
  `recompensa_total`, tolerancia 1,7 (0,5 puntos de aciertos a 312 inspecciones, 0,005 · 312 · 1,1). Cobro: neto,
  tolerancia 100.000 ARS (1,56 hallazgos × 412 kWh × 150 ARS/kWh ≈ 96.000; los 412 kWh son los de IQL con cobro en E6, con
  el criterio del historial `prod_e005` serían 302 kWh y unos 71.000 ARS). Las dos tolerancias son SUPUESTOS fijados antes
  de mirar validación y no se cambian. Regla de borde: si el corte cae en 1.000, se
  agrega una corrida con cortes cada 250 hasta 2.000.
- **Configs:** `prod_e005_no_inspeccionar.yaml` (simple, `iql` e `iql_no`) y `prod_e005_no_inspeccionar_cobro.yaml`
  (`iql_cobro` e `iql_cobro_no`), 20.000 pasos con cortes cada 1.000, 6 procesos de 1 hilo.
- **Comparación en validación:** `METRICAS_PAREADAS` y `METRICAS_CONTRA_CLASIFICADORES` suman `hallazgos`, `inspecciones`
  y el neto (y `resultado_inspecciones_ars` contra los clasificadores), todo como diferencia pareada por pueblo con IC95.

**Evidencia** (prototipos descartables sobre los 40 pueblos de ajuste de producción, sin mirar validación ni test).
Repitiendo cada paso con `copy.deepcopy` del pueblo y `step(n_casas)` contra la s′ armada solo con el historial:

| clase de paso | cantidad | % | s′ distinta del simulador |
|---|---:|---:|---:|
| dentro de la semana (lugares 1 y 2) | 8.320 | 66,7 | 0 |
| último lugar, la inspección real no encontró | 3.473 | 27,8 | 0 |
| último lugar, la inspección real encontró | 647 | 5,2 | 3 (0,46 % de esa clase) |
| último paso del episodio | 40 | 0,3 | 0 |

Las 3 diferencias son solo en `denuncia_semana`, `denuncias_4_semanas` y `denuncias_12_semanas` de la semana siguiente
(de esa casa y, por el efecto vecinos y los frenos, de alguna otra; sacar el hallazgo cambia el contador de la zona y el
consumo de `_rng_dinamica`; 0,024 % de todas las contrafácticas): con `factura_mes_cerrado: true` la factura, el balance y el
cambio de consumo visibles son de meses ya cerrados, y lo único latente son las denuncias, que usan el mismo uniforme por
casa y semana. Con `factura_mes_cerrado: false` (pueblo chico de los tests) las transiciones con hallazgo en el último lugar
difieren además en `consumo_facturado_kwh` y en el promedio del transformador; las demás siguen exactas. Recompensa
contrafáctica: `r_simple = 0` y `cobro_kwh = 0` en los 312 pasos probados, y la fórmula de la económica coincide con el
simulador (1,8·10⁻¹² ARS). En el repo, `cobro` es `tarifa·cobro_kwh − costo_visita` y no incluye la pérdida del pueblo, por eso
su contrafáctica es 0.

**Resultado.** Pendiente de la VM (`TRABAJOS=6 bash scripts/tanda.sh configs/prod_e005_no_inspeccionar.yaml
configs/prod_e005_no_inspeccionar_cobro.yaml`, ≈ 2,7 h las dos). Se completa con la tabla de validación por recompensa:

| política | corte | inspecciones/año | salteadas/año | hallazgos/año | hallazgos por inspección | cobro − costo | neto |
|---|---|---|---|---|---|---|---|

con IC95 pareado contra IQL sin la acción y contra la regla elegida del PR A (`clf_logistica_prob_u*_sin_revisita` para la
simple, `clf_logistica_valor_u*_sin_revisita` para cobro), y la frase del "terminado cuando": cuántas inspecciones ahorra IQL
y cuántos hallazgos cuesta, contra la regla. Costos y tarifa: SUPUESTOS a confirmar con la cooperativa (#46). Si IQL rinde
igual que la regla, conviene quedarse con la regla.

**Verificación.** Tests nuevos (39): `registro_sin_inspeccion` a mano; la gemela contra el simulador (con `copy.deepcopy` y
`step(n_casas)`, en tres combinaciones de historia de la casa y factura del mes cerrada, con y sin `truncar_final`, y las
tres clases de paso presentes); lote por defecto sin cambios; recompensa contrafáctica; cabeza de no inspeccionar en las
redes (`state_dict`, parámetros comunes, `puntaje_de`, logits); objetivo de Q, V con el máximo, entrenamiento de las cabezas,
políticas que saltean y checkpoint; corte por recompensa; columnas nuevas de la pareada; las dos configs corriendo de punta a
punta en un historial chico. Las huellas y todos los tests viejos pasan sin cambiar valores esperados; solo cambia el conteo
de configs `prod_*` (6 a 8). `pytest -q --ignore=tests/test_ecd_uy.py` en un worktree limpio: 497 pasan y 5 errores previos
de `pyarrow`; `ruff check src scripts tests` limpio. Control bit a bit: la misma corrida chica (historial sintético con
historia de la casa y cambio de consumo, `prod_e005.yaml` con bc, dqn e iql, 40 pasos, cortes cada 20) en
`feature/60-no-inspeccionar` y en esta rama da `analizar_resultados.py iguales` sin diferencias (modelos, checkpoints, CSV de
entrenamiento, métricas, valores, resumen y cortes). Además, el `iql` de una config con `iql` e `iql_no` es igual
tensor a tensor al de la config sin `iql_no`.

**Riesgos.**
- argmax Q compara Q(s, no), que está dentro de la distribución, con el máximo de Q sobre 2000 casas, que incluye casas que
  el criterio nunca eligió y se sobreestima (maldición del ganador): puede saltear de menos de lo conveniente. La métrica
  que importa es `inspecciones` en validación; `frac_no_mejor` de `entrenamiento.csv` compara contra la acción del historial.
- La s′ del salto dentro de la semana (marcas + visitas = V − 1) no aparece en el historial: V extrapola un poco. Dos saltos
  seguidos nunca aparecen en los datos.
- V con máximo sesga un poco hacia arriba y su escala puede diferir del control: E2 (`valores.csv`) no es comparable entre
  `iql` e `iql_no`, y en los pasos salteados `v` y `q` quedan en NaN. La cabeza nueva consume números del generador al
  crearse, así que, con la misma semilla, las redes que se crean después arrancan distinto que en el control.
- **Expectativa con `cobro` (I1).** Se espera que IQL con `cobro` saltee casi todo y repita el umbral miope del PR A. Medido
  en 20 pueblos de ajuste de `prod_e005`: P(hallazgo) del criterio 0,19; cobro medio por hallazgo 302 kWh (unos 45.250 ARS);
  el equilibrio miope frente a 30.000 ARS por visita es P ≈ 0,66; además el cobro retroactivo premia dejar robar. Plan para la
  VM: mirar `inspecciones` y `frac_no_mejor` en el primer corte de `iql_cobro_no` y cortar la corrida si ya saltea el 100 %.
- **La greedy de π (I2).** `<m>_no_greedy` también queda sesgada hacia no inspeccionar: AWR da π(no|s) ≈ w_no/(w_a + w_no)
  ≈ 0,5 y la masa de las casas se reparte entre casas parecidas. No es candidata: solo lo son argmax Q sobre N + 1 y su
  variante sin revisita.
- La muestreada (AWR) arranca con 50 % de "no" (una acción real y un salto por estado con el mismo peso); con β = 10 puede
  saltear de más. Por eso la candidata es argmax Q.
- La recompensa de cobro no ve la pérdida del pueblo: IQL con cobro puede aprender a saltear casi todo, como el umbral miope
  del PR A. El corte por neto lo mitiga.
- Aproximación con hallazgo en el último lugar: ver la tabla; queda en el docstring y en el test.
- Selección optimista (20 cortes × 6 políticas en 10 pueblos de validación) y todo depende de los supuestos de costo (#46).
- `pareada` suma columnas (`hallazgos`, `inspecciones`, neto) y la tabla markdown de IQL contra clasificadores sigue con
  sus tres columnas; las nuevas van en el CSV `_iql_vs_clasificadores.csv`.

**Pendiente.** La corrida en la VM y la tabla de arriba; congelar la config ganadora
(`prod_e005_no_inspeccionar*_congelada.yaml`, con `metodos.<m>.pasos` = el corte, `cada_checkpoint: null`, `congelada: true`)
y correr test una sola vez junto con la regla congelada del PR A; BC y DQN con la acción, estados "después de un salto" y una
perilla de peso para las contrafácticas quedan fuera; `PoliticaConRegistro` y `analizar_comportamiento.py` no manejan saltos.

### 2026-12-16 — Tanda de producción en GCP: resultados en validación (#61, #43, #60, #63, #44)

**Qué se corrió.** VM `tanda-robo` en GCP (g2-standard-8 con una L4, us-central1-c, código de `main` en `bc478df` para la
tanda y en `d40692e` para lo demás). Del 14/12 23:40 UTC al 16/12 16:43 UTC, sin errores:

| config | corrida | duración |
|---|---|---|
| `prod_e005` | `20261214T234042Z_prod_e005` | 8 h 15 min |
| `prod_e000` | `20261215T075612Z_prod_e000` | 5 h 38 min |
| `prod_e020` | `20261215T133356Z_prod_e020` | 5 h 36 min |
| `prod_e005_gamma0` | `20261215T190940Z_prod_e005_gamma0` | 3 h 06 min |
| `prod_e005_gamma0_semana` | `20261215T221553Z_prod_e005_gamma0_semana` | 1 h 55 min |
| `clasificador_prod_e005` / `e000` / `e020` | `20261216T001419Z`, `20261216T021642Z`, `20261216T123604Z` | ≈ 2 h c/u (CPU, 2 hilos) |
| `clasificador_umbral_prod_e005` | `20261216T153250Z_clasificador_prod_e005` | 30 min |
| `prod_e005_no_inspeccionar` | `20261216T123605Z_prod_e005_no_inspeccionar` | 2 h 01 min |
| `prod_e005_no_inspeccionar_cobro` | `20261216T143654Z_prod_e005_no_inspeccionar_cobro` | 1 h 53 min |
| `analizar_comportamiento.py --corte --temperaturas 0.5 2` | `prod_e005`, `prod_e000`, `prod_e020` | ≈ 4 min c/u |

Las carpetas completas (modelos, checkpoints, `valores.csv`, `comportamiento.csv`) quedaron en la Mac, en `runs/vm/`, fuera
de git. Al repo van `corte_validacion.csv` y `resumen.csv` de cada corrida en `outputs/results/tanda_gcp/<config>/`, los
CSV del clasificador y del umbral, los logs de la tanda y los CSV de `analizar_comportamiento.py` y de la pareada del umbral
en `outputs/results/`.

**Incidentes.**
- El script que seguía a la tanda (`post_tanda.sh`, en tmux) murió el 16/12 a las 06:12 UTC, a mitad del clasificador de
  `prod_e020`: al cerrarse la última sesión SSH, systemd paró `user@1001` (`Linger=no`) y con él los paneles de tmux, que en
  Ubuntu 24.04 viven en scopes del user manager. La VM quedó ≈ 6,5 h prendida sin hacer nada. Se arregló con
  `sudo loginctl enable-linger <usuario>` y se relanzó lo que faltaba (CPU y GPU en paralelo). **En una VM nueva, activar
  linger antes de dejar tmux corriendo.** La corrida cortada quedó en `runs/vm/runs/cortadas/`.
- Al terminar no había L4 libres en la zona (STOCKOUT) y la VM no arrancaba; tampoco se puede cambiar a una máquina sin GPU.
  Los resultados se leyeron con un snapshot del disco montado en una VM e2 temporal. Después se borraron la VM, el disco y el
  snapshot.

**IQL en validación (#61, #43).** Aciertos en el corte elegido (primer paso a 0,5 puntos del máximo), promedio de 3 semillas
y 10 pueblos de validación. Es **optimista**: el corte se eligió en esos mismos 10 pueblos.

| corrida | `iql_argmax_q_sin_revisita` | `iql_greedy_sin_revisita` | `dqn_greedy_sin_revisita` |
|---|---|---|---|
| `prod_e005` (γ = 0,98) | **35,9 %** (5.000) | 26,2 % (5.000) | 34,6 % (5.000) |
| `prod_e000` | 33,8 % (5.000; máx. 34,1 % en 10.000) | 26,5 % (5.000) | — |
| `prod_e020` | 35,0 % (5.000) | 26,8 % (5.000) | — |
| `prod_e005_gamma0` (γ = 0) | **37,6 %** (10.000) | 26,1 % (5.000) | — |
| `prod_e005_gamma0_semana` | 36,1 % (5.000) | 26,3 % (5.000) | — |

Referencias en `prod_e005`: criterio 18,6 %, criterio_e0 18,7 %, azar 5,4 %, oráculo 99,9 %.

- **#61.** El corte cae casi siempre en 5.000, el primer checkpoint: el máximo puede estar antes. A 100.000 pasos los modelos
  están peor (`iql_argmax_q_sin_revisita` 23,8 % y DQN 26,1 % en `prod_e005`). La próxima tanda necesita cortes cada 1.000
  pasos antes del 5.000. La Q media de DQN creció hasta ≈ 118 (sobreestimación); la de IQL quedó en ≈ 14–16.
- **#43.** IQL miope (γ = 0) da igual o mejor que γ = 0,98: 37,6 % contra 35,9 %. Mirar varias semanas no suma por ahora; lo
  que gana es la Q como ranking de casas. Falta confirmarlo con la pareada y en test.
- Elegir por argmax de Q le gana a la greedy de π en las cinco corridas (≈ +9 puntos), y el orden se repite en los tres
  historiales (`e000`, `e005`, `e020`).

**No inspeccionar con IQL (#60, parte 2).** En validación, en el corte elegido por recompensa, promedio por pueblo en dos
años (312 lugares de visita):

| política | recompensa del corte | inspecciones | hallazgos | acierto | recompensa simple | neto (ARS) |
|---|---|---|---|---|---|---|
| `iql_argmax_q_sin_revisita` (sin la acción) | simple | 312 | **113,6** | 36,4 % | **93,8** | **−35,8 M** |
| `iql_no_argmax_q_sin_revisita` | simple | 312 | 109,2 | 35,0 % | 88,9 | −36,3 M |
| `iql_no_greedy_sin_revisita` | simple | 181,7 | 54,9 | 30,2 % | 42,2 | −39,0 M |
| `iql_cobro_argmax_q_sin_revisita` (sin la acción) | cobro | 312 | 66,0 | 21,1 % | 41,4 | −38,9 M |
| `iql_cobro_no_argmax_q_sin_revisita` | cobro | **52,5** | 23,1 | 44,0 % | 20,2 | −38,2 M |

- Con la recompensa simple, IQL con la acción **no saltea nunca** y queda apenas por debajo de IQL sin la acción. Era lo
  esperado (#60, parte 1): saltear no paga con esa recompensa. La greedy de π saltea el 42 % y pierde, como se anticipó.
- Con la recompensa de cobro, IQL **saltea el 83 %** de los lugares: sube el acierto a 44 % pero encuentra un tercio de los
  ladrones. Su neto (−38,2 M) es peor que el de IQL con la recompensa simple (−35,8 M).
- **La recompensa de cobro es un mal objetivo aunque se mida plata**: encontrar al ladrón corta el robo de los meses que
  siguen y el cobro no lo ve. Para optimizar plata hay que entrenar con la recompensa `economica`, que incluye la pérdida.

**Pendiente.** Ver la lectura de los CSV del 2026-12-17. Falta la pareada contra IQL en el corte, congelar las configs ganadoras y correr test una sola vez (#62).

### 2026-12-16 — Calibración contra datos públicos: el simulador supone demasiado robo

**Fuente.** Un relevamiento propio de datos públicos de inspecciones y pérdidas no técnicas (Argentina, Uruguay, Brasil,
Chile y otros), con el paper UTE–Udelar de 2015 (Kosut et al., ISGT LATAM) y los de EJESA (JAIIO 2026) y OLADE/BID
("Recuperando Energía", 2026). El informe y los papers están fuera del repo. Se mandaron mails pidiendo datos de
inspecciones (EJESA/UNJu y otros); respondieron y compartieron dos papers más, todavía sin leer.

| parámetro | simulador (`pueblo_produccion.yaml`) | dato público | cómo queda |
|---|---|---|---|
| casas que roban | 5 % (`prevalencia: 0.05`, `tasa_entrada_ladrones: 0.0007`) | ≈ 1–1,5 % (UTE 1,2 % en un recambio de medidores no dirigido; el embudo de UTE 2015 da ≈ 1,2 %) | **unas 4 veces más alto** |
| acierto del criterio | 18,6 % | 13–16 % con la política tradicional (EJESA 13,4 %, EPE 13 %) | algo alto |
| acierto de IQL | ≈ 35 % (optimista) | 20–31 % con ML (EJESA 20,1 %, EPE 25 %) | por encima del techo real |
| rendimiento del criterio sobre el azar | 18,6 / 5,4 ≈ ×3,4 | UTE: expertos ≈ 4 % sobre ≈ 1,2 % de base ≈ ×3,3 | **coincide** |
| duración del robo | 2 años (`tasa_salida_ladrones`) | ≈ 1,4 años (Ofgem, Reino Unido) | dato de otro país |
| kWh cobrados por caso | ≈ 260–300 | ≈ 630 facturados (EPE 2025, con comercios y recargo) | bajo, pero no comparable directo |
| recupero | 12 meses, `fraccion_cobro: 0.5`, sin recargo | OCEBA (Buenos Aires): 12 meses con 40 % de recargo | falta el recargo |
| precio del kWh | 150 ARS | 96–164 ARS según subsidio (OCEBA, EDENOR R1); costo de compra 46–124 ARS (CAMMESA) | en rango |
| costo por visita, tasa de denuncias, mezcla de tipos de robo, reincidencia | SUPUESTOS | no existen públicamente | siguen siendo supuestos |

**Lectura.**
- Con 5 % de casas que roban, los aciertos absolutos de todas las políticas están inflados. Los resultados hay que leerlos
  relativos al criterio, no como porcentajes sueltos.
- La estructura relativa sí se valida: el criterio rinde frente al azar casi lo mismo que los expertos de UTE frente a la
  tasa base. Es la primera validación externa del simulador.
- Los datos públicos dicen que la prevalencia es muy desigual por zona (la EPE da de 4 % a 40 % con el mismo operativo).
- Todos los aciertos publicados vienen de inspecciones dirigidas (sesgo de selección; Glauner et al. con 820.000
  inspecciones en Brasil). Para evaluar offline con datos reales hay que guardar con qué probabilidad se eligió cada casa o
  sortear una fracción de las inspecciones, como el sorteo dentro del grupo marcado de UTE–Udelar 2012 (#47).
- UTE usa variables que el simulador no tiene: atraso en el pago, proporción de lecturas reales y si el medidor está afuera
  de la casa (#49).

**Pendiente.** Variante del pueblo con 1–1,5 % de casas que roban y focos por zona, recargo del 40 % y duración de 1,4 años,
como prueba de robustez y sin reemplazar la config de producción.

### 2026-12-17 — Lectura de la tanda: clasificador con soporte, umbral y temperatura (#63, #60, #44)

**Pregunta (#63).** ¿Un clasificador que se queda en el soporte del criterio alcanza a IQL? ¿Con qué ε del historial?

**Método.** Acierto medio en validación. Para cada base se tomó la variante de soporte con más aciertos en
`soporte_validacion.csv`. Todas las ganadoras son sin revisita. `alfa` pondera el puntaje por la propensión del
`criterio_e0` elevada a α. `umbral` y `top_n` filtran las candidatas por esa propensión. Los sufijos de las corridas
identifican el ε del historial de entrenamiento.

| Política | `e000` (ε = 0) | `e005` (ε = 0,05) | `e020` (ε = 0,20) |
|---|---:|---:|---:|
| `criterio` | 18,69 % | 18,59 % | 17,24 % |
| `criterio_e0` | 18,69 % | 18,69 % | 18,69 % |
| Logística `prob` con soporte | 33,17 % (`umbral` 10⁻¹⁶) | 32,31 % (`umbral` 10⁻¹²) | 31,19 % (`umbral` 10⁻¹⁶) |
| Logística `prob` sin soporte | 33,24 % | 32,02 % | 31,41 % |
| Logística `valor` con soporte | 26,09 % (`umbral` 10⁻¹²) | 27,66 % (`alfa` 0,03) | 26,41 % (`top_n` 30) |
| Logística `valor` sin soporte | 22,05 % | 25,26 % | 21,89 % |
| GBM `prob` con soporte | **39,62 %** (`alfa` 0,03) | **40,09 %** (`alfa` 0,03) | **40,15 %** (`alfa` 0,03) |
| GBM `prob` sin soporte | 35,66 % | 36,96 % | 39,21 % |
| GBM `valor` con soporte | 36,13 % (`alfa` 0,03) | 35,67 % (`alfa` 0,03) | 35,19 % (`alfa` 0,03) |
| GBM `valor` sin soporte | 32,90 % | 32,20 % | 33,58 % |
| `iql_argmax_q_sin_revisita` (corte en 5.000 pasos) | 33,75 % | 35,93 % | 35,03 % |

Datos de `outputs/results/tanda_gcp/clasificador_prod_{e000,e005,e020}/{resumen,soporte_validacion}.csv`
y `outputs/results/tanda_gcp/prod_{e000,e005,e020}/corte_validacion.csv`.

**Resultado.** En validación, el GBM `prob` con soporte supera el corte de IQL con los tres ε, incluido el historial
sin exploración. El mejor filtro estricto también lo supera. Da 39,36 %, 39,87 % y 39,64 %, respectivamente, con
umbrales de propensión de 10⁻¹², 10⁻¹² y 10⁻¹⁶. El GBM `prob` sin soporte ya supera a IQL en los tres historiales y ponderar por α suma entre
0,94 y 3,95 puntos. La logística queda por debajo de IQL. El AUC sobre las visitas del historial va de 0,868 a 0,876
para GBM y de 0,789 a 0,799 para logística. En `prob`, el GBM empata en el corte del ranking en 0,38–1,83 % de las
semanas y la logística en 0 %. Datos de los CSV de la tabla y de `clasificador_prod_{e000,e005,e020}/{clasificacion,empates}.csv`
bajo `outputs/results/tanda_gcp/`.

**Riesgos.** La comparación en validación es optimista para los clasificadores con soporte y para IQL. El parámetro
de soporte y el corte de IQL se eligieron en los mismos 10 pueblos (`resumen.csv`, `soporte_validacion.csv` y
`corte_validacion.csv` de la tabla). Quedan pendientes la pareada contra IQL en su corte y el test con configs
congeladas (#62).

**Método (#60, parte 1).** En `e005`, la logística sin revisita calibra en vivo la probabilidad de hallazgo (`prob`,
Platt) y el cobro esperado (`valor`, recta en kWh). La regla compara con el umbral el puntaje calibrado de la casa
que encabeza el ranking. Datos de `outputs/results/tanda_gcp/clasificador_umbral_prod_e005/{calibracion_umbral,clasificacion,curva_umbral,umbral_validacion}.csv`.

**Resultado.** La recompensa simple para `prob` y el neto para `valor` a 30.000 ARS por visita eligen umbral **0**.
Se usan las 3 visitas semanales, con 312 inspecciones por pueblo y episodio. El objetivo cobro menos costo elige
**200 kWh** de cobro esperado. Ahorra 304,5 inspecciones y cae el neto que incluye la pérdida del pueblo. Datos de
`umbral_validacion.csv` y `resumen.csv` de la carpeta del umbral, `outputs/results/umbral_prod_e005_pareado.csv`
y `outputs/results/neto_semanal_20261214T234042Z_prod_e005.csv` para la duración del episodio.

| Comparación del umbral de 200 kWh contra el cupo completo | Δ inspecciones | Δ hallazgos | Δ infractores distintos | Δ neto (M ARS) | Δ cobro menos costo (M ARS) |
|---|---:|---:|---:|---:|---:|
| Contra logística `valor` sin umbral | −304,5 ± 2,7 | −76,0 ± 7,7 | −58,5 (sin IC) | −2,30 ± 1,30 | +5,30 ± 0,47 |
| Contra logística `prob` sin umbral | −304,5 ± 2,7 | −97,1 ± 4,8 | −67,2 ± 3,9 | −2,79 ± 1,19 | +5,96 ± 0,42 |

Diferencias por pueblo y episodio, con semiancho del IC95 pareado. Con 200 kWh quedan 7,5 inspecciones, 2,8 hallazgos,
2,6 infractores distintos y un neto de −39,89 M ARS. El IC de infractores distintos contra `valor` sin umbral no se
puede reconstruir con los CSV agregados. La pareada publicada usa `prob` sin umbral como referencia. Datos de
`outputs/results/tanda_gcp/clasificador_umbral_prod_e005/umbral_validacion.csv` y `outputs/results/umbral_prod_e005_pareado.csv`.
El costo por visita y la tarifa son supuestos a confirmar con la cooperativa (#46).

**Pregunta (#44).** ¿La greedy pierde por salir del soporte del criterio o por elegir facturas bajas?

**Resultado.** En esta tanda la greedy iguala o mejora a la muestreada. En los cortes elegidos para la muestreada,
enfriar a T = 0,5 acerca los aciertos a los de la greedy y calentar a T = 2 los baja.

| Historial | Modelo | Greedy (%) | T = 0,5 (%) | T = 1 (%) | T = 2 (%) | Greedy − T = 1 (puntos ± IC95) |
|---|---|---:|---:|---:|---:|---:|
| `e000` | BC | 19,81 | 19,70 | 18,61 | 17,66 | +1,20 ± 0,63 |
| `e005` | BC | 19,74 | 19,34 | 18,11 | 8,85 | +1,63 ± 0,42 |
| `e020` | BC | 19,89 | 19,27 | 17,23 | 6,94 | +2,66 ± 0,61 |
| `e000` | IQL | 23,27 | 23,22 | 23,10 | 21,58 | +0,17 ± 0,41 |
| `e005` | IQL | 23,15 | 23,01 | 22,38 | 19,22 | +0,77 ± 0,41 |
| `e020` | IQL | 23,08 | 22,87 | 22,78 | 13,29 | +0,30 ± 0,47 |

**Lectura.** Queda el soporte como explicación compatible con la brecha. La muestreada sale más del soporte.
En las primeras visitas de `e020`, la propensión cae por debajo de la del azar
en 2,0 / 32,3 / 94,0 % para BC y en 5,2 / 37,8 / 92,2 % para IQL (greedy / T = 1 / T = 2). El orden se repite con
los otros historiales y al medir propensión con `criterio_e0`. La propensión se mide en los estados que visita cada
política, así que el resultado es descriptivo. Datos de `outputs/results/temperaturas_*_prod_*.csv` y
`outputs/results/soporte_criterio_*_prod_*.csv`.

La factura baja se descarta como explicación de una caída en esta tanda. En `e020`, la factura relativa media de
IQL greedy es 0,82 frente a 0,85 de la muestreada. En las primeras visitas de la greedy, el quintil de menor factura
acierta 46,8 % y el de mayor factura 24,4 %. En BC greedy son 43,9 % y 19,8 %. El mismo orden se repite en los otros
historiales. Datos de `outputs/results/comportamiento_*_prod_*.csv` y `outputs/results/quintiles_*_prod_*.csv`.

**Lectura para el producto**

- Llevar el GBM `prob` sin revisita como candidato al piloto. La versión sin soporte da una referencia simple para medir si vale la pena sumar la ponderación del criterio.
- La logística es una referencia más fácil de explicar. Para el GBM, mostrar el puntaje, las señales que pesaron en el ranking y cómo intervino el criterio si se usa soporte.
- GBM y logística se entrenaron en CPU y permiten un piloto sin GPU. Mantener IQL en la comparación hasta ver si la pareada y el test justifican su costo operativo.
- Para planificar cuadrillas, mirar hallazgos, infractores distintos y neto junto con las visitas ahorradas. El umbral de cobro solo tiene sentido como candidato si la cooperativa valida el costo evitable y el objetivo del operativo.

### 2026-12-17 — Motivo por visita (#49, parte B)

**Método.** Para cada visita se parte de la foto previa a la primera inspección de la semana. Se ordenan las casas
disponibles por puntaje, aplicando la regla sin revisita cuando corresponde. El empate se resuelve por índice de casa.
La referencia son hasta 50 candidatas desde el puesto 4 para el cupo de 3. En cada contrafactual se reemplaza un grupo
entero por sus medianas columna por columna y se vuelve a puntuar. Las plantillas muestran hasta dos grupos de aporte
positivo, del mayor al menor. La factura relativa de referencia es el cociente de las dos medianas que recibe el
modelo. La marca de visita de la semana queda fuera de los grupos.

**Fidelidad.** Se vuelve a ubicar la casa neutralizando solo el grupo principal, con el resto de los puntajes y
el orden de prioridad por revisita fijos. Se cuenta cuántas casas salen del top-3 y cuántos puestos pierden.
La corrida chica usó `prod_e005`, 12 pueblos de ajuste (1000–1011), la semilla de modelo 0 y los pueblos de
validación 1040 y 1041. Cada modelo hizo 624 visitas en las 104 semanas de cada pueblo. La logística puntúa en
kWh esperados y el GBM por probabilidad. Los dos usan la regla sin revisita.

| Política | Salen del top-3 | Fidelidad | Control | Hallazgos |
|---|---:|---:|---:|---:|
| Logística por valor | 615 / 624 | 98,56 % | 20,03 % (120 / 599) | 149 |
| GBM por probabilidad | 617 / 624 | 98,88 % | 15,63 % (93 / 595) | 204 |

El control neutraliza, en la misma visita, el grupo que menos aporta entre los que cambian (sin el principal). Si
neutralizar cualquier grupo sacara la casa del top-3, la fidelidad no diría nada; con 98–99 % contra 16–20 %, el
grupo citado es el que sostiene la elección.

| Grupo principal | Logística por valor | GBM por probabilidad |
|---|---:|---:|
| Factura relativa | 243 (38,94 %) | 280 (44,87 %) |
| Balance | 218 (34,94 %) | 59 (9,46 %) |
| Caída de consumo | 63 (10,10 %) | 104 (16,67 %) |
| Zona | 37 (5,93 %) | 4 (0,64 %) |
| Historia de inspecciones | 36 (5,77 %) | 135 (21,63 %) |
| Denuncias | 27 (4,33 %) | 42 (6,73 %) |
| Sin motivo dominante | 0 (0,00 %) | 0 (0,00 %) |

Datos en `outputs/results/motivos_logistica_s0_valor_sin_revisita.{csv,md}` y
`outputs/results/motivos_gbm_s0_prob_sin_revisita.{csv,md}`. La lista de ejemplo usa el GBM sobre el pueblo 1040
exportado con el criterio de producción, para el lunes 2025-01-06. Está en
`outputs/results/lista_semana_ejemplo.csv`.

**Veinte ejemplos del segundo año.** Muestra elegida para leer los seis grupos, con y sin hallazgo.
El comentario juzga si el contraste se entiende y alcanza para justificar la prioridad en campo.
Un saldo del transformador puede ubicar la zona a revisar. La factura o la evolución de consumo ayudan a precisar la casa.
Un motivo puede mover muchos puestos aunque cueste justificarlo en campo.

**Logística por valor**

| Pueblo / semana / casa | Motivo | Hallazgo | Lectura |
|---|---|---|---|
| 1041 / 87 / casa_132 | Factura: 0,26 del promedio de su transformador (las siguientes: 0,56 del promedio de su transformador) | Sí | Claro. La factura relativa queda muy por debajo de las siguientes. |
| 1040 / 91 / casa_594 | Balance del transformador: +382 kWh sin explicar (las siguientes: +264 kWh sin explicar). Su consumo cayó a 0,63 de su promedio (las siguientes: 0,77) | Sí | Claro. La señal del transformador viene acompañada de una caída propia. |
| 1041 / 54 / casa_457 | Su consumo cayó a 0,44 de su promedio (las siguientes: 1,00). Factura: 0,60 del promedio de su transformador (las siguientes: 0,69 del promedio de su transformador) | Sí | Claro. La caída propia es marcada y las siguientes se mantienen. |
| 1040 / 83 / casa_1488 | Denuncia esta semana (0 de las 50 siguientes con denuncia). Tasa de hallazgos en su zona: 11,11 % (las siguientes: 9,09 %) | Sí | Creíble. La denuncia distingue a esta casa de las siguientes. |
| 1041 / 59 / casa_1684 | Denuncia esta semana (1 de las 50 siguientes con denuncia). Denuncias en 12 semanas: 2 (mediana de las siguientes: 0). Factura: 0,88 del promedio de su transformador (las siguientes: 0,58 del promedio de su transformador) | Sí | Claro. La denuncia reciente y la acumulación histórica distinguen esta visita. |
| 1041 / 83 / casa_1812 | Con hallazgo previo (2 de las 50 siguientes con hallazgo previo). Inspecciones previas: 1 (mediana de las siguientes: 0). Tasa de hallazgos en su zona: 12,50 % (las siguientes: 7,41 %) | Sí | Creíble. El antecedente de esta casa es infrecuente entre las siguientes. |
| 1040 / 96 / casa_200 | Tasa de hallazgos en su zona: 4,76 % (las siguientes: 11,77 %). Factura: 0,42 del promedio de su transformador (las siguientes: 0,80 del promedio de su transformador) | Sí | **Dudoso.** La menor tasa de zona queda como motivo principal y su sentido cuesta justificar. |
| 1041 / 58 / casa_1807 | Factura: 0,97 del promedio de su transformador (las siguientes: 0,57 del promedio de su transformador). Balance del transformador: +534 kWh sin explicar (las siguientes: +348 kWh sin explicar) | Sí | **Dudoso.** La contribución de factura es principal aunque facture cerca del promedio. El texto deja sin explicar ese signo. |
| 1040 / 103 / casa_1994 | Balance del transformador: +908 kWh sin explicar (las siguientes: +318 kWh sin explicar). Su consumo cayó a 0,91 de su promedio (las siguientes: 0,96) | No | Entendible. El saldo sirve para revisar el transformador. La caída propia que distingue esta casa es chica. |
| 1040 / 99 / casa_1974 | Factura: 0,41 del promedio de su transformador (las siguientes: 0,67 del promedio de su transformador) | No | Claro. La factura relativa es baja frente a candidatas cercanas. |

**GBM por probabilidad**

| Pueblo / semana / casa | Motivo | Hallazgo | Lectura |
|---|---|---|---|
| 1040 / 54 / casa_1215 | Factura: 0,23 del promedio de su transformador (las siguientes: 0,58 del promedio de su transformador). Su consumo cayó a 0,64 de su promedio (las siguientes: 1,04) | Sí | Claro. La factura relativa baja y la caída propia se refuerzan. |
| 1041 / 58 / casa_1836 | Factura: 0,21 del promedio de su transformador (las siguientes: 0,49 del promedio de su transformador). Su consumo cayó a 0,76 de su promedio (las siguientes: 1,02) | No | Creíble como señal para revisar. La caída también es visible contra el promedio propio. |
| 1040 / 74 / casa_1750 | Balance del transformador: +573 kWh sin explicar (las siguientes: +248 kWh sin explicar). Su consumo cayó a 0,66 de su promedio (las siguientes: 0,85) | Sí | Creíble. La caída de esta casa da un motivo individual en un transformador con saldo alto. |
| 1040 / 97 / casa_1504 | Su consumo cayó a 0,45 de su promedio (las siguientes: 0,91) | Sí | Claro. La caída propia sola alcanza para distinguir la visita. |
| 1040 / 53 / casa_1227 | Con hallazgo previo (2 de las 50 siguientes con hallazgo previo). Último hallazgo hace 0,65 años (mediana de las siguientes: hace un año o más, o sin hallazgo). Inspecciones previas: 1 (mediana de las siguientes: 0). Su consumo cayó a 0,67 de su promedio (las siguientes: 1,05) | Sí | Creíble. El antecedente diferencia a la casa y la caída aporta contexto actual. |
| 1041 / 79 / casa_1684 | Con hallazgo previo (6 de las 50 siguientes con hallazgo previo). Último hallazgo hace 0,52 años (mediana de las siguientes: hace un año o más, o sin hallazgo). Inspecciones previas: 1 (mediana de las siguientes: 0) | No | Entendible. El antecedente es verificable. Por sí solo da una señal débil sobre esta semana. |
| 1040 / 72 / casa_1873 | Denuncia esta semana (1 de las 50 siguientes con denuncia). Tasa de hallazgos en su zona: 13,64 % (las siguientes: 8,51 %) | Sí | Claro. Pocas candidatas cercanas tienen una denuncia esta semana. |
| 1041 / 57 / casa_812 | Denuncia esta semana (0 de las 50 siguientes con denuncia). Su consumo subió a 1,34 de su promedio (las siguientes: 1,04) | No | La denuncia se entiende. **Dudoso** que la suba de consumo refuerce el motivo. |
| 1041 / 57 / casa_802 | Su consumo subió a 1,29 de su promedio (las siguientes: 1,04). Factura: 1,62 del promedio de su transformador (las siguientes: 0,46 del promedio de su transformador) | No | **Dudoso.** El texto muestra una suba y una factura alta. Falta una razón operativa para asociarlas con la visita. |
| 1041 / 84 / casa_224 | Tasa de hallazgos en su zona: 4,55 % (las siguientes: 9,72 %). Su consumo cayó a 0,45 de su promedio (las siguientes: 0,67) | No | **Dudoso.** La caída propia se entiende. Falta contexto para que una tasa de zona menor sea la señal principal. |

### 2026-12-17 — Qué datos necesita una cooperativa (#46)

**Pregunta.** ¿El clasificador sigue por encima del criterio si la cooperativa no tiene registradas las denuncias por
suministro, no mide en el transformador o tiene poco historial? Sale de acá qué pedirle para un piloto.

**Método.** Historial `prod_e005` (el criterio de producción, que sí usa las denuncias, generó las visitas). Nueve
brazos del clasificador sin soporte, 3 semillas, evaluados en los 10 pueblos de validación (#62), commit `2798b98`
con el árbol limpio. "Sin denuncias" oculta `denuncia_semana`, `denuncias_4_semanas` y `denuncias_12_semanas` (tipo
`oculta`: la columna queda en cero en entrenamiento y evaluación); "sin balance", `balance_transformador_kwh` y
`balance_disponible`. La curva de tamaño entrena con los primeros 1, 3, 10 o 25 pueblos de ajuste (cada pueblo son
312 inspecciones en dos años; la base usa 40). "Balance degradado" es otro historial: 20 transformadores de 100 casas
y 5 % de ruido en el balance (el criterio cambia de acierto). Diferencias pareadas por pueblo con IC95 (t de 9 gl).
Tabla completa en `outputs/results/valor_datos.csv`. El brazo de "denuncias realistas" del issue ya está en la base:
producción usa el nivel "baja" desde #58.

**Resultado.** Aciertos (= hallazgos cada 100 visitas) y diferencia contra el criterio del mismo brazo.

| Brazo | Criterio | GBM prob sin revisita | Δ GBM | Logística prob sin revisita | Δ logística |
|---|---:|---:|---:|---:|---:|
| Base (todo, 40 pueblos) | 18,6 | 37,0 | +18,4 ± 2,5 | 32,1 | +13,5 ± 2,0 |
| Sin denuncias | 18,6 | 31,4 | +12,9 ± 2,9 | 27,1 | +8,5 ± 2,1 |
| Sin balance | 18,6 | 32,8 | +14,2 ± 2,5 | 32,8 | +14,2 ± 2,0 |
| Sin las dos | 18,6 | 29,3 | +10,7 ± 2,5 | 26,1 | +7,5 ± 2,4 |
| 1 pueblo (312 inspecciones) | 18,6 | 21,3 | +2,7 ± 2,6 | 23,4 | +4,8 ± 1,8 |
| 3 pueblos (936) | 18,6 | 30,7 | +12,1 ± 2,6 | 24,6 | +6,0 ± 1,7 |
| 10 pueblos (3.120) | 18,6 | 34,0 | +15,4 ± 1,6 | 29,1 | +10,5 ± 1,6 |
| 25 pueblos (7.800) | 18,6 | 36,1 | +17,5 ± 2,5 | 31,1 | +12,5 ± 2,0 |
| Balance degradado | 16,2 | 32,8 | +16,7 ± 1,6 | 33,3 | +17,1 ± 1,3 |

- **Ningún dato es imprescindible para ganarle al criterio**, pero cada uno suma: sin denuncias ni balance el GBM
  sigue 10,7 puntos arriba (un 57 % más de hallazgos), con todo queda 18,4 arriba.
- **El historial es lo que más pesa.** Con 312 inspecciones (un pueblo, dos años) la mejora del GBM es chica y el IC
  toca el cero; con ≈ 900 ya está 12 puntos arriba, y desde ≈ 3.000 se acerca a la base. La logística rinde algo
  mejor que el GBM con muy poco historial.
- **El balance degradado casi no le cambia nada al clasificador** (−4,2 ± 1,7 contra su base) y sí al criterio (−2,4 ± 1,1).
- Las variantes por **valor** dependen de las denuncias: sin ellas el GBM por valor cae 17,6 puntos y queda debajo del
  criterio (`valor_datos.csv`). Para un piloto, puntuar por probabilidad.

**Qué pedirle a la cooperativa** (en orden de lo que más vale en este simulador):

| Dato | Para qué | Si falta |
|---|---|---|
| Inspecciones con resultado, positivas **y negativas**, ≥ 900 (idealmente ≥ 3.000) | Entrenar y medir | Con ~300 la mejora es chica e incierta; sin negativas no se puede entrenar |
| Facturación mensual por suministro, con transformador | Factura relativa y caída de consumo | Imprescindible |
| Denuncias o reclamos por suministro y fecha | +5,5 puntos (GBM) | Sigue 12,9 puntos arriba del criterio |
| Macromedición mensual por transformador | +4,1 puntos (GBM) | Sigue 14,2 puntos arriba |

**Riesgos.** Es el simulador con 5 % de casas que roban (los aciertos absolutos están inflados, #76); el valor de
cada dato depende de supuestos (ruido del balance, casas por transformador, tasa de denuncias). Validación, no test.
Falta IQL en los brazos (el issue lo pedía): queda pendiente porque en validación el GBM ya le gana (#63).

### 2026-12-17 — Cuadrillas: jornada por zona y barrido de transformador (#48)

**Antecedentes.** El informe ya menciona que las cuadrillas eligen por denuncias, antecedentes y zona. La
bitácora de #60 distingue el costo por visita del costo que se puede ahorrar si la cuadrilla no sale. La
lista semanal de #49 ordena por puntaje y motivo. No se revisó cómo resuelven los recorridos herramientas
existentes como Energizados del BID.

**SUPUESTOS.** El pueblo sintético tiene 100 transformadores de 20 casas. Cinco transformadores contiguos por
índice forman cada una de las 20 zonas. Una jornada semanal tiene 6 unidades, cada visita gasta 1 y cada cambio
de zona después de la primera gasta 1. Seis visitas en una zona gastan 6 y tres en tres zonas gastan 5. El
traslado gasta capacidad. Los pesos salen de la tarifa y el costo de visita provisorios de producción y de la
pérdida imputada al cierre de mes. La zona por índice aproxima cercanía y el presupuesto no usa tiempos de
viaje medidos.

**Método.** Se puntúa la foto al empezar la semana, se arma el plan y se ejecuta en ese orden. El pueblo
deja seis lugares y los sobrantes se completan con `no_inspeccionar` (#60). `libre` toma el prefijo del
ranking que entra con traslados. `zona` usa una mochila de prefijos por zona que maximiza la suma de
puntajes dentro del presupuesto y visita juntas las casas de cada zona. `barrido` elige el transformador
elegible de mayor balance del último mes cerrado si supera el umbral y sigue su ranking hasta llenar la
jornada o agotar sus candidatas. Si ningún transformador cumple, usa `zona`. La grilla es 0, 100, 200, 400
y 800 kWh. Los modelos postergan las casas con memoria de una visita sin hallazgo mientras queden casas
disponibles sin esa memoria.

Se usaron la logística `valor_sin_revisita` (kWh esperados) y el GBM `prob_sin_revisita` (probabilidad
de hallazgo), semillas 0–2 de `20261217T224627Z_datos46_base`, y el puntaje crudo del criterio de
producción con ε = 0 y desempate por índice. Los modelos desempataron con una semilla por modelo y pueblo.
La referencia de tres visitas sin restricción usó el top-3. Se evaluaron dos años por pueblo en 1040–1049,
los diez pueblos de validación de `prod_e005` (#62). Se promediaron las semillas de modelo dentro de cada
pueblo y se calcularon diferencias pareadas con IC95 por pueblo. El saldo suma `r_economica` y los
infractores distintos se cuentan una vez por episodio.

**Resultado.** Diferencia de `zona` contra `libre` de la misma política. Las diferencias son por pueblo
en dos años y los márgenes corresponden a IC95.

| Puntuador | Cambios de zona por jornada, libre → zona | Δ visitas | Δ hallazgos | Δ kWh cobrados | Δ infractores distintos | Δ saldo (millones de ARS) |
|---|---:|---:|---:|---:|---:|---:|
| Criterio | 1,83 → 0,85 | +174,1 ± 7,6 | +19,6 ± 5,0 | +7.273 ± 2.255 | +14,5 ± 2,8 | −2,54 ± 0,75 |
| Logística | 1,64 → 0,23 | +202,3 ± 5,8 | +13,4 ± 6,2 | +5.067 ± 3.521 | +11,0 ± 4,8 | −3,40 ± 0,86 |
| GBM | 1,98 → 1,10 | +176,5 ± 5,0 | +24,9 ± 5,0 | +6.050 ± 1.608 | +15,5 ± 3,7 | −2,53 ± 1,01 |

Agrupar las visitas recuperó capacidad y subió los hallazgos y los kWh cobrados en los tres casos. Con
el costo supuesto de ARS 30.000 por visita, el saldo cayó entre ARS 2,53 y 3,40 millones por pueblo.
Frente a la referencia de tres visitas semanales, `zona` sumó 24,9 hallazgos con el criterio, 27,9 con
la logística y 29,5 con GBM. El saldo cayó ARS 3,20, 3,66 y 2,74 millones, respectivamente. Esa comparación
incluye la ampliación de capacidad semanal de tres a seis lugares.

**Umbral de barrido.** Saldo de `barrido` menos `zona`, en millones de ARS por pueblo, con margen IC95.
Entre paréntesis, la cantidad media de jornadas barridas sobre 104.

| Umbral (kWh) | Criterio | Logística | GBM |
|---|---:|---:|---:|
| 0, 100 o 200 | −4,70 ± 0,77 (99,0) | −4,17 ± 0,99 (99,0) | −5,97 ± 1,41 (99,0) |
| 400 | −2,53 ± 1,14 (69,9) | −1,76 ± 1,16 (55,4) | −1,56 ± 1,22 (55,2) |
| 800 | +0,19 ± 0,39 (2,9) | −0,12 ± 0,33 (1,9) | +0,12 ± 0,44 (1,9) |

Los umbrales hasta 400 kWh empeoraron el saldo frente a `zona`. A 400 kWh el GBM cobró 3.587 ± 2.378
kWh más, con 30,7 ± 7,3 hallazgos menos. A 800 kWh hubo pocos barridos y los tres IC95 de saldo
incluyen cero. En GBM también bajaron los infractores distintos (−0,77 ± 0,65). Con esta grilla y estos
supuestos, no apareció un balance a partir del cual barrer mejore el saldo.

**Costo por jornada en vez de por visita.** El simulador cobra `costo_visita` (ARS 30.000, SUPUESTO) por cada
inspección, pero una cuadrilla cuesta sobre todo por día de trabajo. `libre` y `zona` usan las mismas jornadas, así
que con un costo fijo por jornada ese costo se cancela y el saldo de `zona` contra `libre` es Δ saldo + Δ visitas ×
30.000: **+2,68 M (criterio), +2,67 M (logística) y +2,77 M (GBM) por pueblo en dos años**, a favor de `zona`
(cuenta sobre las medias, sin IC). El signo del saldo depende de cómo cobre la cuadrilla: es la pregunta para la
cooperativa, no un resultado del modelo.

**Reproducción.** `python scripts/cuadrillas.py` (validación, un hilo) deja `outputs/results/cuadrillas.csv` con
58.240 jornadas, 560 episodios, 24 medias y 180 diferencias pareadas, y el Markdown del mismo nombre. La corrida
sobre el commit del planificador con el árbol limpio dio un CSV idéntico byte a byte al de la primera corrida.

### 2026-12-17 — STEG (Zindi): no se usa (#49, parte opcional)

Se leyeron las reglas y la descripción de datos de la competencia "Fraud Detection in Electricity and Gas Consumption
Challenge" (zindi.world, 17/12). (1) No nombran una licencia; los datos son "sole property of Zindi and the
competition host", se prohíbe redistribuirlos "to any party not participating in the Competition (this includes
uploading the data to any public site such as Kaggle or GitHub)" y no dicen nada de uso comercial ni de
investigación fuera de la competencia (los Terms of Use generales no se leyeron). (2) `Target` está definido solo
como "fraud: 1, not fraud: 0": no dice si 0 es "inspeccionado sin fraude" o "no marcado". (3) `Reading_remarque` son
notas del lector en la visita ("if the counter shows something wrong, the agent gives a bad score") y puede filtrar la
etiqueta. Con eso no sirve para un producto ni para medir acierto de inspecciones: se cierra esta parte. Para usarlo
en investigación habría que pedir permiso a Zindi y a STEG.

### 2026-12-17 — Evaluar antes de desplegar: propensión estimada y OPE (#47, parte 1)

**Método.** Para cada historial de producción (ε = 0, 0,05 y 0,20), se ajustó el logit condicional por máxima
verosimilitud en las 12.480 visitas de los 40 pueblos de ajuste. Cada decisión usa el conjunto de casas que
quedaba disponible esa semana. La variante con todo incorpora también las dos señales recortadas del criterio
(caída de consumo y balance disponible). Con ε conocido, es la cota optimista. El segundo ajuste oculta las
tres columnas de denuncias con ε conocido. El tercero usa todas las señales y ajusta ε en la mezcla con uniforme.
Se compararon contra la propensión registrada de la casa elegida en las 3.120 visitas de validación.

IPS y DR estiman acierto por decisión. DR usa una logística de hallazgo ajustada también en los 40 pueblos de
ajuste. Se recortaron los pesos π/μ en 20 y se midió la masa de π por encima de μ = 0,00005. Se marcó «no sé»
cuando la cobertura media quedó debajo de 90 % o el tamaño efectivo con pesos recortados quedó debajo de 100.
Estos cortes son diagnósticos fijados para el barrido. El comparador en vivo usa los mismos 10 pueblos de
validación (1040–1049), con el criterio ε = 0 a T = 0,05 y a T = 0,10, GBM a T = 0,02, 0,05 y 0,10,
logística a T = 0,05 y mezclas del criterio con GBM T = 0,05 al 25 %, 50 % y 75 %. Se incluyeron los límites
top-k, con desempate por índice. GBM y logística conservan la regla sin revisita y se promedian sobre las tres
semillas guardadas de `20261217T224627Z_datos46_base` (#46).

**Propensión.** El ε ajustado fue prácticamente 0, 0,0526 y 0,1943, respectivamente. Con todas las señales,
el error relativo absoluto medio de la propensión elegida fue 2,12 %, 1,83 % y 1,55 %. Al sacar las denuncias
subió a 86,06 %, 50,33 % y 45,72 %. En e005, el log-loss pasó de 2,182 con la propensión verdadera a 2,183
con todas las señales y 5,024 sin denuncias. El ε libre dio 2,183.

**OPE.** Con propensión verdadera, 9 de las 12 políticas quedaron en «no sé» tanto en e000 como en e005,
y 4 en e020. La tabla muestra el acierto en vivo, el error de DR (estimado menos acierto en vivo) y su
margen IC95 pareado por pueblo. El asterisco marca «no sé».

| Política | Acierto en vivo | Error DR e000 (pp) | Error DR e005 (pp) | Error DR e020 (pp) |
|---|---:|---:|---:|---:|
| Criterio ε = 0 | 18,69 % | +0,14 ± 0,30 | +0,90 ± 1,01 | +1,54 ± 1,24 |
| Mezcla 50 % GBM | 31,06 % | −4,63 ± 2,34* | −1,69 ± 6,23* | −5,46 ± 2,21 |
| GBM T = 0,02 | 36,87 % | −3,73 ± 4,34* | −1,74 ± 6,69* | −7,79 ± 3,60* |
| GBM top-k | 36,83 % | −3,98 ± 3,57* | −3,38 ± 4,10* | −8,97 ± 4,86* |

El GBM top-k cubrió 38,2 %, 42,1 % y 100,0 % de su masa. En e020 el piso uniforme cubre todas las casas
con el umbral elegido, pero el GBM top-k tuvo un tamaño efectivo de 22 entre 3.120 visitas. Con e005,
el logit sin denuncias dio un error de −11,38 puntos incluso para el criterio ε = 0. En e020 la mezcla
50:50 pasó los cortes de cobertura y tamaño efectivo, con un error DR de −5,46 puntos. La tabla completa
incluye ambos estimadores y las cuatro propensiones en [el CSV](../outputs/results/ope_franja.csv)
y [el informe](../outputs/results/ope_franja.md).

**Piloto.** Para la mezcla 50:50 contra el criterio ε = 0, se usó la varianza por decisión de la diferencia
pareada de DR con propensión verdadera y sin recorte. Para un margen IC95 de 5 puntos, la cuenta
`techo(1,96² × varianza / 0,05²)` dio 105.658 visitas de propensión conocida en e005 (≈ 5.283 uniformes)
y 1.430.895 en e020 (≈ 286.179 uniformes). La cuenta supone visitas independientes y describe precisión,
sin fijar potencia. Una sola decisión aportó el 86,3 % de la suma de cuadrados de e005 y el 93,1 % de e020.
Los tamaños quedaron dominados por visitas de peso extremo y son inestables como presupuesto de piloto.
En validación de e005, el azar acertó 5,42 % y el criterio 18,59 %. Mandar **1 de cada 20
visitas al azar te cuesta 0,66 hallazgos esperados cada 100 visitas**, valuando cada reemplazo con esa
diferencia de acierto. Con 1 de cada 5, cuesta 2,63 hallazgos cada 100 visitas.

**Riesgos.** La aproximación de bandido ignora cómo elegir otras casas cambia las fotos, las visitas que
quedan en la semana y los hallazgos futuros. El recorte reduce la influencia de los pesos grandes a costa
de sesgo. Las propensiones estimadas pueden aparentar superposición donde el criterio casi nunca visitó.
El arXiv 2608.12489 que menciona el issue no se revisó.

**Lectura para el piloto.**
- Con su propio historial, una cooperativa **no puede validar** un top-k antes de usarlo: el GBM queda en «no sé» o
  con un DR 4–9 puntos por debajo de la verdad, aun con la propensión verdadera. La comparación tiene que ser en vivo:
  semanas o zonas sorteadas entre la lista nueva y el criterio, con hallazgos cada 100 visitas como métrica.
- Desde el primer día del piloto hay que **registrar con qué probabilidad se eligió cada visita** (o sortear una
  franja): sin denuncias en el registro la propensión estimada se equivoca 46–86 %, porque el criterio las usa.
- La franja al azar sale barata: 1 de cada 20 visitas cuesta 0,66 hallazgos cada 100. Sirve para reentrenar sin
  degradarse (parte 2, pendiente) más que para la OPE.

**Reproducción.** `PYTHONPATH=src python scripts/generar_historial.py --config configs/historial_produccion.yaml
--variantes prod_e000 prod_e005 prod_e020` y `python scripts/ope_franja.py` (144 filas, ≈ 4 min con un hilo). Los
50 pueblos de e005 regenerados coincidieron byte por byte con los de #46.

### 2026-12-17 — Variante de baja prevalencia: 1,25 % de casas que roban y focos por zona (#76)

**Pregunta.** Con la prevalencia de los datos públicos (≈ 1–1,5 %, unos 25 ladrones en 2.000 casas), ¿el aprendizaje
le sigue ganando al criterio? La variante no reemplaza a `pueblo_produccion.yaml`: es una prueba de robustez.

**Cambios en el simulador** (apagados por defecto; las huellas de producción no cambian):
- `recargo_cobro`: lo cobrado se multiplica por (1 + recargo). OCEBA, Subanexo E: 12 meses con 40 % de recargo.
- `concentracion_zonas` (κ): riesgo Gamma(κ, 1/κ) por transformador (media 1, varianza 1/κ) que pondera los ladrones
  iniciales y multiplica λ en cada casa. Usa una décima semilla y re-elige los ladrones iniciales después del sorteo
  uniforme, así consumos, ruido del balance y el resto de los sorteos son los mismos que sin focos.

**Config** (`configs/historial_produccion_baja.yaml`, fijada antes de mirar resultados): prevalencia inicial 1,25 %,
duración media del robo 1,4 años (Ofgem: μ = 1/(1,4·52) = 0,0137363), recargo 0,4 y κ = 3. Con κ = 3 el 54 % de las
zonas queda entre 1 y 3 % y el cociente entre la zona del percentil 95 y la del 5 es ≈ 8 (EPE: 4–40 % con el mismo
operativo, ≈ 10); con κ = 2 sería 13 y 48 %. Mismo criterio que producción, sin recalibrar: cambia cuánto se roba, no
cómo elige la cooperativa. Mismos pueblos (ajuste 1000–1039, validación 1040–1049).

**Calibración de λ** (regla de #57 con objetivo 1,25 % ± 0,25; `runs/20261217T220413Z_calibracion_entrada`, árbol
limpio; `outputs/results/calibracion_entrada_baja.csv`): gana λ = 0,00026, con prevalencia media y final de 1,27 %.
En 10 pueblos de ajuste el criterio acierta 9,3 %, el azar 1,2 % (×7,8; en producción ×3,4) y el oráculo 38,6 % (no
hay ladrones para llenar las visitas). Historial `baja_e005`: criterio 9,4 % en entrenamiento y 8,7 % en test, igual
en la Mac y en la VM.

**Qué se corrió** (código igual en los dos commits: `8d322de` y `7bdfbb4` solo difieren en tests y docs; árbol limpio):
IQL y BC con `configs/prod_baja_e005.yaml` en la VM (`runs/20261217T223649Z_prod_baja_e005`, 20.000 pasos, cortes
cada 1.000, 2 h 04 min en la L4) y el clasificador con soporte con `configs/clasificador_prod_baja_e005.yaml` en la Mac
(`runs/20261217T221213Z_clasificador_baja_e005`). Además, `scripts/evaluar_soporte.py --corte` sobre la corrida de IQL
(2 min 23 s en la Mac). Tablas en `outputs/results/tanda_gcp/prod_baja_e005/`, `clasificador_baja_e005*.csv` y
`pareada_baja_e005*`.

**Resultado en validación** (10 pueblos, 3 semillas; IQL y BC en su corte; diferencia contra `criterio_e0` ± IC95
pareado por pueblo; resultado neto en ARS por pueblo en 2 años):

| Política | Aciertos | Δ aciertos | Infractores distintos | Hallazgos por infractor | Δ resultado neto |
|---|---:|---:|---:|---:|---:|
| `azar` | 1,1 % | −8,2 ± 1,6 | 3,4 | — | — |
| `criterio_e0` | 9,3 % | — | 21,2 | 1,37 | — |
| `bc_greedy_sin_revisita` (corte 1.000) | 12,0 % | +2,7 ± 0,9 | 24,6 | — | — |
| `iql_greedy_sin_revisita` (corte 1.000) | 13,3 % | +4,0 ± 0,9 | 28,0 | — | — |
| `iql_argmax_q_sin_revisita` (corte 3.000) | 14,9 % | +5,6 ± 0,8 | 35,3 | 1,31 | +1,78 M ± 0,53 M |
| ídem con soporte `umbral1e-16` | 15,2 % | +5,9 ± 0,8 | 36,1 | 1,31 | +1,91 M ± 0,57 M |
| `clf_logistica_prob_sin_revisita` | 14,1 % | +4,8 ± 1,3 | 32,1 | — | — |
| `clf_gbm_prob_sin_revisita` | 14,7 % | +5,4 ± 1,6 | 29,4 | 1,56 | — |
| `clf_gbm_prob_umbral1e-12_sin_revisita` | 15,8 % | +6,5 ± 1,5 | 31,6 | 1,56 | — |
| `oraculo` | 39,2 % | +29,9 ± 1,8 | 76,0 | — | — |

IQL contra el GBM, pareado en los mismos pueblos:

| Comparación | Δ aciertos | Δ infractores distintos | Δ resultado neto |
|---|---:|---:|---:|
| `iql_argmax_q_sin_revisita` − `clf_gbm_prob_sin_revisita` | +0,1 ± 1,5 | +5,9 ± 2,8 | +0,80 M ± 0,60 M |
| `iql_argmax_q_sin_revisita` − `clf_gbm_prob_umbral1e-12_sin_revisita` | −1,0 ± 1,5 | +3,7 ± 2,6 | +0,24 M ± 0,57 M |
| ídem, IQL con soporte `umbral1e-16` | −0,6 ± 1,5 | +4,5 ± 2,8 | +0,36 M ± 0,56 M |

**Lectura.**
- **Sí: con ≈ 25 ladrones, IQL le sigue ganando al criterio**, por +5,6 ± 0,8 puntos (de 9,3 a 14,9 %, ×1,6) y con
  14 infractores distintos más por pueblo. En producción (5 %) la ganancia era ×1,9 (18,7 → 35,9 %). La caída relativa es esperable: con
  menos ladrones también baja el techo (oráculo 39 %, contra 99,9 % en producción).
- **IQL y el GBM empatan en aciertos, pero no encuentran a los mismos ladrones.** El GBM repite infractores (1,56
  hallazgos por infractor) y IQL reparte (1,31): IQL encuentra 3,7 a 5,9 infractores distintos más por pueblo. Una
  hipótesis, no comprobada: el GBM aprende que un antecedente positivo predice el próximo hallazgo y vuelve a esa casa,
  mientras IQL, con γ = 0,98, valora también lo que la visita destapa a futuro. Para una cooperativa, más infractores
  distintos es más robo que se corta, no solo más multas.
- **El soporte del criterio casi no le suma a IQL** (+0,3 puntos, contra +1,1 al GBM). Es lo que se espera de IQL, que
  aprende solo con acciones del historial (regresión de expectiles dentro de la muestra): ya se queda cerca del soporte.
- **La Q de IQL se sobreajusta con los pasos:** `iql_argmax_q_sin_revisita` llega a su máximo en el paso 3.000
  (14,9 %) y cae a 11,5 % a los 20.000. La greedy de π queda estable (13,3–13,7 %). Por eso hay que elegir el corte.
- **Las cifras de validación son optimistas** para los dos: el corte de IQL sale del máximo de 20 cortes y el soporte
  del GBM del mejor de 4–5 valores, mirando los mismos 10 pueblos. Por eso se mira test.

**Pre-registro para test** (se escribe antes de correrlo):
- `configs/prod_baja_e005_congelada.yaml`: IQL reentrenado hasta su corte (3.000 pasos) y BC hasta el suyo (1.000), en
  CPU. Política elegida: `iql_argmax_q_sin_revisita`, sin soporte (`evaluar_soporte.py` no corre en test).
- `configs/clasificador_prod_baja_e005_congelada.yaml`: base `prob` y un valor por tipo de soporte (top_n 300, umbral
  1e-12, alfa 0,1). Política elegida: `clf_gbm_prob_umbral1e-12_sin_revisita`.
- Se reportan IQL contra criterio_e0, GBM contra criterio_e0 e IQL contra GBM (aciertos, infractores distintos y
  resultado neto), en los 10 pueblos de test (semillas 910000+ de este historial). La ventaja de IQL en infractores
  distintos se toma como confirmada solo si el IC95 no cruza el cero.
- Los pueblos de test usan la misma semilla de casas que los de `prod_e005` (otra prevalencia, otro sorteo de robo).
  Nada de lo que salga se usa para elegir la congelada de `prod_e005`.

### 2026-12-17 — Motivo por visita con IQL (#49)

**Método.** Con el normalizador del checkpoint se puntúa la foto de apertura de la semana. El contexto incluye
todas las casas y el cupo restante. Se calcula una vez y se conserva al reemplazar un grupo de features de una
casa por las medianas de las 50 candidatas que siguen al top-3. Solo se vuelve a calcular el embedding de esa
fila y su puntaje. Para IQL se usó Q1 (`argmax_q`). El modo `greedy` de IQL y BC usa los logits de π. La
lista ordena por prioridad sin revisita y puntaje, con desempate por índice. Completa el cupo con las
postergadas si hace falta.

**Error del contexto fijo.** En la foto de apertura de la semana 53 del pueblo 1040, después de 52 semanas con
IQL, se neutralizó por separado cada grupo que cambiaba en las tres elegidas (13 contrafácticos). Para cada uno
se reemplazó esa fila en el pueblo de 2.000 casas y se recalcularon todos los puntajes con Q1. El error absoluto
en el puntaje de la casa reemplazada fue de **0,010454** como máximo y **0,001676** de mediana. Se mantuvo la
prioridad sin revisita de la foto real en los dos rankings. El top-3 ordenado coincidió en 13 de 13
contrafácticos. Frente a la foto real, el top-3 ordenado cambió en 5 de 13 casos con cada método.
La medición corresponde a una sola semana y se hizo con un script descartable (no está en el repo); el test
`test_motivos_red.py` sí fija que, sin neutralizar, el puntuador da los puntajes de la red bit a bit.

**Validación de baja prevalencia (#76).** IQL del paso 3.000 y GBM por probabilidad, ambos con semilla de modelo 0
y regla sin revisita. Cada modelo armó sus propias listas en los pueblos 1040–1049 durante las 104 semanas del
episodio (3.120 visitas por modelo). La fidelidad mide cuántas elegidas salen del top-3 al neutralizar su grupo
principal. El control mide lo mismo para el grupo alternativo de menor aporte absoluto, entre las visitas que
tienen otro grupo que cambia.

| Política | Grupo principal más frecuente | Fidelidad | Control |
|---|---|---:|---:|
| IQL `argmax_q_sin_revisita` | Caída de consumo, 1.235 (39,58 %) | 99,04 % (3.090 / 3.120) | 25,59 % (771 / 3.013) |
| GBM `prob_sin_revisita` | Factura relativa, 1.189 (38,11 %) | 99,49 % (3.104 / 3.120) | 15,15 % (454 / 2.997) |

La lista explicada es el top-3 de la foto de apertura, no la elección visita por visita de la evaluación: con
IQL acierta 14,94 % (semilla 0) y la política secuencial en el mismo corte, 14,62 %; con el GBM, 14,78 % y 14,71 %.
El control de IQL quedó 10,44 puntos porcentuales por encima del de GBM. Los CSV guardan los motivos por visita
y los informes tienen las frecuencias de todos los grupos. [IQL CSV](../outputs/results/motivos_iql_s0_argmax_q_sin_revisita.csv)
[IQL informe](../outputs/results/motivos_iql_s0_argmax_q_sin_revisita.md)
[GBM CSV](../outputs/results/motivos_baja_gbm_s0_prob_sin_revisita.csv)
[GBM informe](../outputs/results/motivos_baja_gbm_s0_prob_sin_revisita.md)

**Lectura.** Los dos motores se explican igual de bien con el mismo método (fidelidad ≈ 99 %, control 15–26 %), pero
miran cosas distintas: IQL elige sobre todo por **caída del consumo propio** y el GBM por **factura baja contra su
transformador**. El control más alto de IQL dice que sus elecciones dependen de más de un grupo a la vez. La lista
semanal puede salir de cualquiera de los dos con su motivo.

**Ejemplos del pueblo 1040.**

| Política | Semana / casa | Motivo | Hallazgo |
|---|---|---|---|
| IQL | 53 / 1759 | Su consumo cayó a 0,73 de su promedio (las siguientes: 0,99). Factura: 0,37 del promedio de su transformador (las siguientes: 0,58 del promedio de su transformador) | Sí |
| IQL | 54 / 1542 | Su consumo cayó a 0,83 de su promedio (las siguientes: 1,02). Tasa de hallazgos en su zona: 8,00 % (las siguientes: 7,41 %) | No |
| GBM | 52 / 155 | Factura: 0,27 del promedio de su transformador (las siguientes: 0,50 del promedio de su transformador) | No |
| GBM | 53 / 112 | Factura: 0,68 del promedio de su transformador (las siguientes: 0,51 del promedio de su transformador). Su consumo cayó a 0,99 de su promedio (las siguientes: 0,98) | No |

**Reproducción.** Con el historial `baja_e005` generado y los modelos de las corridas de #76 en `runs/`:

```sh
historial=data/processed/historial/baja_e005/manifiesto.yaml
python scripts/motivos.py runs/vm/20261217T223649Z_prod_baja_e005/checkpoints/iql_s0_p003000.pt "$historial" \
  --modo argmax_q --nombre-salida motivos_iql_s0_argmax_q_sin_revisita
python scripts/motivos.py runs/20261217T221213Z_clasificador_baja_e005/modelos/gbm_s0.joblib "$historial" \
  --variante prob_sin_revisita --nombre-salida motivos_baja_gbm_s0_prob_sin_revisita
```

### 2026-12-17 — Baja prevalencia en test: los dos motores le ganan al criterio; IQL contra GBM, sin diferencia clara (#76)

**Qué se corrió**, una sola vez, con las configs congeladas en `bf143ff` (commit de las corridas `c84a0a0`, árbol
limpio, en la Mac): `runs/20261218T005725Z_prod_baja_e005_congelada` (IQL 3.000 pasos y BC 1.000, 28 min;
`hash_config` 2f409d2) y `runs/20261218T005731Z_clasificador_baja_e005` (20 min; `hash_config` 84b4c80). 10 pueblos de
test, 3 semillas. Resúmenes en `outputs/results/prod_baja_e005_congelada.csv` y `clasificador_baja_e005.csv` (el de
validación pasó a `clasificador_baja_e005_validacion.csv`, como lo nombra el script); pareada en
`pareada_baja_e005_test*`.

| Política | Aciertos | Δ contra `criterio_e0` | Infractores distintos | Hallazgos por infractor |
|---|---:|---:|---:|---:|
| `criterio_e0` | 9,0 % | — | 22,5 | 1,25 |
| `bc_greedy_sin_revisita` | 11,8 % | +2,7 ± 0,9 | 26,0 | — |
| `iql_greedy_sin_revisita` | 14,1 % | +5,1 ± 1,0 | 30,4 | — |
| **`iql_argmax_q_sin_revisita`** (elegida) | 14,7 % | +5,6 ± 1,1 | 35,9 | 1,28 |
| `clf_gbm_prob_sin_revisita` | 14,5 % | +5,5 ± 1,6 | 30,7 | 1,47 |
| **`clf_gbm_prob_umbral1e-12_sin_revisita`** (elegida) | 16,0 % | +7,0 ± 1,8 | 33,5 | 1,50 |
| `oraculo` | 39,2 % | +30,1 ± 2,6 | 74,7 | — |

Comparaciones pre-registradas (diferencia ± IC95 pareado por pueblo; resultado neto en ARS por pueblo en 2 años):

| Comparación | Δ aciertos | Δ infractores distintos | Δ resultado neto |
|---|---:|---:|---:|
| IQL − `criterio_e0` | +5,6 ± 1,1 | +13,4 ± 2,7 | +1,55 M ± 0,63 M |
| GBM − `criterio_e0` | +7,0 ± 1,8 | +11,0 ± 2,6 | +1,59 M ± 0,65 M |
| IQL − GBM | −1,4 ± 1,3 | +2,4 ± 2,6 | −0,04 M ± 0,40 M |

**Lectura.**
- **Confirmado en test: con ≈ 25 ladrones en 2.000 casas, IQL le gana al criterio** (9,0 → 14,7 %, ×1,6; 13 infractores
  distintos más y 1,55 M más por pueblo en dos años). Las cifras quedaron a 0,2 puntos de las de validación.
- **IQL contra el GBM con soporte: no hay diferencia clara.** La ventaja de IQL en infractores distintos, que en
  validación era +3,7 ± 2,6, quedó en +2,4 ± 2,6 y **no se confirma** según la regla pre-registrada. El GBM con soporte
  acierta 1,4 ± 1,3 puntos más, en el borde de lo significativo, y el resultado neto empata.
- El patrón de fondo se repite: el GBM vuelve a encontrar a los mismos infractores (1,47–1,50 hallazgos por infractor) e
  IQL reparte (1,28). Contra el GBM **sin** soporte, IQL empata en aciertos (+0,2 ± 1,3) y encuentra 5,1 ± 2,8 infractores
  distintos más, pero esa comparación no era la pre-registrada.
- Para el producto: con la evidencia de hoy los dos motores sirven y rinden parecido. El GBM con soporte es el más simple
  de entrenar y de operar (CPU, minutos). IQL encuentra más infractores distintos y explica sus elecciones con el mismo
  método. La comparación definitiva en producción (`prod_e005`, 5 %) sale de la tanda "fino" (#61, #62).

### 2026-12-18 — Despliegue simulado por rondas (#47, parte 2): método

La ronda 0 ajusta en los 40 pueblos de `prod_e005` (1000–1039). Se usan tres semillas de modelo para
IQL `argmax_q_sin_revisita` y GBM `prob_sin_revisita`, cada uno con ε = 0 y ε = 0,05. Los empates
se resuelven por índice para que la propensión base sea 1 en la elegida. El azar de la mezcla tiene semilla
fija por pueblo y puede elegir cualquiera de las casas disponibles esa semana, incluidas las que posterga
la regla sin revisita. Cada ronda usa la política de la ronda anterior durante dos años en 40 pueblos nuevos,
suma los episodios al historial de ese brazo y reentrena desde cero. Las semillas de los pueblos nuevos son
comunes a todos los brazos de la ronda (2000–2119 en total).

Cada estrategia tiene dos controles a ε = 0 en validación. Uno conserva el modelo y el historial de la ronda 0.
El otro reentrena con 40 pueblos más por ronda, generados por el criterio de producción con ε = 0,05 sobre las
mismas semillas nuevas. Así se compara el efecto de aprender de las visitas propias con el de tener más datos.
En la ronda 0 cada estrategia y semilla comparte un único modelo entre los brazos. IQL usa 4.000 pasos fijos, el
corte de validación de `iql_argmax_q_sin_revisita` en `prod_e005_fino`. El GBM usa los
hiperparámetros de `clasificador_prod_e005.yaml`.

**Desvíos del issue.** Todas las rondas se evalúan en los diez pueblos de validación (1040–1049), según #62.
El test se mira una sola vez, con la configuración congelada. Después de #63 y #76 las candidatas para el producto
son el GBM y el argmax de Q de IQL, en lugar de la logística por valor y la política muestreada de IQL del issue.

**Medición.** Se registran aciertos, infractores distintos y recompensa económica total. Las diferencias parean cada
pueblo con `criterio_e0` y con la ronda 0 de la misma estrategia, con la misma semilla y ε de evaluación.
La primera caída es la primera ronda cuya diferencia media de aciertos contra el criterio es negativa.
Para estimar cobertura se ajusta el logit condicional de #47 con las features crudas y ε libre. Se toma una semana
sorteada por mitad del episodio en cada pueblo del historial acumulado y se conservan todas las visitas de esas
semanas. Ajustar sobre las 104 semanas de los 160 pueblos de un brazo llevaría a considerar más de 33 millones
de alternativas casa-semana en cada pasada del optimizador. La cobertura cuenta qué fracción de las acciones
realmente tomadas en validación supera la propensión estimada de 5 × 10⁻⁵. El criterio y el control congelado usan
el ajuste de cobertura inicial.

**Costo.** Con 4.000 pasos fijos son 30 ajustes de IQL (120.000 pasos) y 30 de GBM.
Hay 1.560 episodios nuevos (1.440 propios y 120 del criterio, compartidos), 670 episodios de evaluación
y 40 ajustes de logit. A 40 ms por paso de IQL por proceso, la referencia de `docs/tanda-gpu.md`, el
entrenamiento de IQL solo suma unos 40 min de pared con dos procesos ocupados. Extrapolar la recolección
y la validación del humo en CPU por cantidad de episodios da unos 20 min más con dos procesos, antes
del GBM, la carga de historiales y los logits completos. El tiempo depende de la GPU, la concurrencia y
el corte elegido. El humo tardó 5 min 24 s en CPU con un proceso, una semilla de modelo, dos pueblos de
ajuste, dos nuevos, diez de validación y 200 pasos de IQL por ajuste. La corrida guarda los tiempos por
etapa en `runs/*_bucle_despliegue/tiempos.csv`.

El comando de la VM se ejecuta desde la raíz con `prod_e005` ya generado.

```sh
PYTHONPATH=src python scripts/bucle_despliegue.py --config configs/bucle_despliegue.yaml
```

### 2026-12-18 — Dos papers de UTE–Udelar que llegaron por los mails (#46, #76, #47)

**Fuentes.** Las mandaron los contactos que respondieron los pedidos de datos. Los PDF quedan fuera del repo.
- Acevedo, Schmidt, Silva, Mariño, Gómez, Fernández, Martins, Caudullo y Berois, "NTL Detection: Multi-Modal
  Architecture for Smart Meter Fraud Detection in a Realistic Deployment" (ISGT, aceptado). DeepDAICE contra DAICE, el
  modelo en producción de UTE.
- Cardozo, Mariño y Gómez, "Leveraging Self Supervised Learning for Non-Technical Loss Detection" (ICPRAM 2026,
  pp. 371-379). Preentrenamiento autosupervisado sobre lecturas cada 15 minutos de 1,6 millones de clientes.

**Datos nuevos que sirven al simulador y al producto**

| Dato | Valor | Fuente | Qué hacemos con él |
|---|---|---|---|
| Fracción de clientes inspeccionados por año en UTE | 5–10 % | ISGT e ICPRAM | El simulador inspecciona 312 casas de 2.000 en 2 años, **7,8 % por año**: el cupo está en el rango real |
| Tasa base de irregularidades estimada (Canelones) | ≈ 6 % | ISGT, sección IX | Junto con el 1,2 % del recambio de medidores de UTE (2018-19), acota la prevalencia entre ≈ 1 y 6 %. Las dos variantes del simulador (`pueblo_produccion` al 5 % y `historial_produccion_baja` al 1,25 %) quedan en los extremos. "Irregularidad" incluye fallas del medidor, no solo robo |
| Acierto histórico del modelo de UTE en campo | 14,6 % (DAICE, XGBoost con consumo mensual y 17 variables de contexto) | ISGT | Referencia de "política con datos" en campo, entre la tradicional (13–16 %) y las de ML publicadas (20–31 %) |
| Piloto 1 (Canelones, nov-2024) | 17,1–17,4 % con DeepDAICE en 437 inspecciones; varía por oficina de 4,8 % a más de 40 % | ISGT | Las mejoras dependen mucho de la zona, como los focos de #76 |
| Piloto 2 (Montevideo, mar-2025) | DAICE 35,7 % contra DeepDAICE 24,0 % en 163 inspecciones | ISGT | **Un modelo mejor offline perdió en campo**: el piloto tiene que comparar contra el modelo vigente en la misma zona y período, con sorteo (#47) |
| Irregulares entre los inspeccionados | 4,4–6,7 % (124.000 y 172.000 clientes) | ISGT | Inspecciones dirigidas que incluyen barridos de barrio y edificios enteros: no es prevalencia |
| Acuerdo entre dos modelos | Kendall τ = 0,48 entre DAICE y DeepDAICE; un promedio ponderado de los dos puntajes mejora a cada uno en casi toda la curva | ISGT, tabla IV y fig. 2 | **Nuevo para correr:** IQL y el GBM encuentran infractores distintos (#76); probar el ensamble |
| Variables de contexto de UTE | días de atraso en el pago, irregularidades e inspecciones previas, tiempo desde el último contrato, la última inspección y la instalación del medidor, potencia contratada, tarifa | ISGT, sección III | Las de historia ya están en el simulador. Atraso en el pago y fecha del contrato van al contrato de datos (#49) |
| Lecturas cada 15 minutos y alarmas del medidor | mejoran P@10 de 0,30 a 0,34, pero solas rinden poco (0,18) | ISGT e ICPRAM | No aplica a cooperativas sin medidores inteligentes. Queda fuera |
| Partición temporal | entrenamiento antes de una fecha de corte y test después | ISGT e ICPRAM | Con datos reales hay que partir por fecha, no por cliente (#49, #62) |

**Lectura.** Los papers confirman el cupo de inspecciones y que las ganancias de un modelo varían mucho por zona. Dejan
dos cosas para hacer: (1) probar el **ensamble de IQL y el GBM**, porque los dos motores no eligen a los mismos
infractores; y (2) diseñar el piloto **contra el modelo vigente, en la misma zona y período**, porque en Montevideo el
modelo nuevo perdió en campo pese a ganar offline. El preentrenamiento autosupervisado (ICPRAM) queda fuera: necesita
lecturas cada 15 minutos, empata con el modelo supervisado y pide GPU A100.

### 2026-12-18 — Ensamble de IQL y el GBM por promedio de rangos (#78): método

En cada paso, IQL (`argmax_q`) y el GBM (`prob`) puntúan las casas disponibles. Cada puntaje pasa a rango en [0, 1]
(el mejor = 1; los empates comparten el rango medio), se promedian con peso fijo 0,5 y se elige el máximo; los empates
del promedio los gana el menor índice. Se aplica la regla sin revisita como a los demás. El peso no se busca en validación.
Sin reentrenar: se empareja la semilla `s` de IQL (checkpoint del corte de `corte_validacion.csv`, o `--paso`) con
`gbm_s{s}.joblib`. Se reportan aciertos, infractores distintos, hallazgos por infractor y resultado neto del ensamble,
de IQL solo, del GBM solo y de `criterio_e0` en los mismos pueblos, con diferencias pareadas ± IC95. Si el GBM elegido
lleva soporte, el ensamble puntúa con su `prob` sin filtrar. En test el script exige `--config` congelada.

```
python scripts/evaluar_ensamble.py --corrida-iql runs/<prod_e005_fino> --corrida-gbm runs/<clasificador_prod_e005> --copia
python scripts/evaluar_ensamble.py --corrida-iql runs/<prod_baja_e005> --corrida-gbm runs/<clasificador_baja_e005> --copia
```

**Resultado: pendiente.** Se pasa a test solo si en validación le gana a los dos motores en infractores distintos sin
perder aciertos (IC95 pareado); en ese caso se congela y se mira test una sola vez (#62).

### 2026-12-18 — Producción en validación: qué se eligió y pre-registro para test (#62, #63)

**Qué se corrió** (commit `067bc35`, árbol limpio, en la VM con GPU): `configs/prod_e005_fino.yaml`
(`runs/20261218T004135Z_prod_e005_fino`, BC, DQN e IQL hasta 20.000 pasos con cortes cada 1.000, 2 h 48 min) y
`configs/clasificador_prod_e005.yaml` (`runs/20261217T224735Z_clasificador_prod_e005`, CPU). El clasificador repitió
byte a byte las tablas de la tanda anterior (`outputs/results/tanda_gcp/clasificador_prod_e005/`). Además,
`scripts/evaluar_soporte.py --corte` sobre la corrida de IQL (5 min 33 s en la Mac; reproduce el 36,03 % de la VM).
Tablas en `outputs/results/tanda_gcp/prod_e005_fino/` y pareada en `outputs/results/pareada_prod_e005_fino*`.

**Cortes** (regla de #62: primer checkpoint a ≤ 0,5 puntos del máximo): `iql_argmax_q_sin_revisita` en **4.000 pasos**
(36,0 %; la tanda anterior, con cortes cada 5.000, lo había puesto en 5.000 con 35,9 %), `iql_greedy_sin_revisita` en
1.000, `dqn_greedy_sin_revisita` en 2.000 y `bc_greedy_sin_revisita` en 1.000.

**Resultado en validación** (10 pueblos, 3 semillas; diferencia contra `criterio_e0` ± IC95 pareado por pueblo;
resultado neto en ARS por pueblo en 2 años):

| Política | Aciertos | Δ aciertos | Infractores distintos | Hallazgos por infractor | Δ resultado neto |
|---|---:|---:|---:|---:|---:|
| `azar` | 5,4 % | −13,3 ± 0,7 | 16,5 | — | — |
| `criterio_e0` | 18,7 % | — | 42,7 | 1,37 | — |
| `bc_greedy_sin_revisita` (corte 1.000) | 23,9 % | +5,3 ± 1,2 | 47,7 | — | — |
| `iql_greedy_sin_revisita` (corte 1.000) | 26,4 % | +7,7 ± 1,0 | 53,3 | — | — |
| `dqn_greedy_sin_revisita` (corte 2.000) | 35,3 % | +16,6 ± 1,8 | 83,5 | 1,32 | +5,01 M ± 1,00 M |
| `iql_argmax_q_sin_revisita` (corte 4.000) | 36,0 % | +17,3 ± 1,6 | 86,3 | 1,30 | +5,47 M ± 0,83 M |
| ídem con soporte `umbral1e-16` | 36,5 % | +17,9 ± 1,7 | 86,8 | 1,31 | +5,76 M ± 0,81 M |
| `clf_logistica_prob_sin_revisita` | 32,0 % | +13,3 ± 1,4 | 69,8 | 1,43 | +4,38 M ± 1,30 M |
| `clf_gbm_prob_sin_revisita` | 37,0 % | +18,3 ± 2,3 | 75,1 | 1,54 | +5,21 M ± 1,16 M |
| `clf_gbm_prob_umbral1e-12_sin_revisita` | 39,9 % | +21,2 ± 2,2 | 78,8 | 1,58 | +6,45 M ± 0,98 M |
| `clf_gbm_prob_alfa0.03_sin_revisita` | 40,1 % | +21,4 ± 2,1 | 80,7 | 1,55 | +6,19 M ± 1,22 M |
| `oraculo` | 99,9 % | +81,2 ± 0,8 | 193,7 | — | — |

IQL contra el GBM, pareado en los mismos pueblos:

| Comparación | Δ aciertos | Δ infractores distintos | Δ resultado neto |
|---|---:|---:|---:|
| `iql_argmax_q_sin_revisita` − `clf_gbm_prob_sin_revisita` | −0,9 ± 1,8 | +11,2 ± 3,7 | +0,26 M ± 0,72 M |
| `iql_argmax_q_sin_revisita` − `clf_gbm_prob_alfa0.03_sin_revisita` | −4,1 ± 1,8 | +5,6 ± 2,9 | −0,72 M ± 0,66 M |
| `iql_argmax_q_sin_revisita` − `clf_gbm_prob_umbral1e-12_sin_revisita` | −3,9 ± 2,0 | +7,5 ± 3,3 | −0,98 M ± 0,55 M |
| ídem con soporte, contra `alfa0.03` | −3,5 ± 1,9 | +6,1 ± 3,2 | −0,43 M ± 0,73 M |

La fila de IQL con soporte sale de `soporte_metricas.csv` de la corrida de IQL, pareada con el mismo cálculo que
`analizar_resultados.py pareada` (que no lee ese archivo; las demás filas coinciden con su salida).

**Lectura.**
- **En producción (5 %) el GBM con soporte acierta más que IQL**: 40,1 contra 36,0 %, −4,1 ± 1,8 puntos para IQL, y
  0,7–1,0 M menos de resultado neto por pueblo, en el borde de lo significativo. Sin soporte, el GBM e IQL empatan en
  aciertos (−0,9 ± 1,8).
- **IQL encuentra más infractores distintos** (+5,6 ± 2,9 contra el GBM elegido, +11,2 ± 3,7 contra el GBM sin
  soporte). Es el mismo patrón que en baja prevalencia (#76): el GBM vuelve a los mismos infractores (1,55 hallazgos
  por infractor) e IQL reparte (1,30).
- **El soporte casi no le suma a IQL** (+0,5 puntos), como en #76; al GBM le suma 3,1.
- **DQN en su corte queda cerca de IQL** (35,3 contra 36,0 %). La ventaja de IQL sobre DQN en producción es chica.
- Las cifras de validación son optimistas para los dos: el corte sale del máximo de 20 y el soporte del mejor de 4–5
  valores, mirando los mismos 10 pueblos. Por eso se mira test.

**Pre-registro para test** (se escribe antes de correrlo):
- `configs/prod_e005_fino_congelada.yaml`: IQL reentrenado hasta su corte (4.000 pasos), BC hasta 1.000 y DQN hasta
  2.000, en la VM con GPU (las mismas versiones que la validación). Política elegida: `iql_argmax_q_sin_revisita`, sin
  soporte (`evaluar_soporte.py` no corre en test).
- `configs/clasificador_prod_e005_congelada.yaml`: base `prob` y un valor por tipo de soporte (top_n 300, umbral 1e-12,
  alfa 0,03), en la VM. Política elegida: `clf_gbm_prob_alfa0.03_sin_revisita`.
- Se reportan IQL contra `criterio_e0`, GBM contra `criterio_e0` e IQL contra GBM (aciertos, infractores distintos y
  resultado neto), en los 10 pueblos de test del historial `prod_e005` (semillas 910000+). Una diferencia se toma como
  confirmada solo si su IC95 no cruza el cero. Las dos que se ponen a prueba: el GBM acierta más que IQL e IQL
  encuentra más infractores distintos que el GBM.
- Nada de lo que salga de test se usa para elegir otra cosa. El ensamble de #78 se valida aparte y, si pasa, tiene su
  propia congelada.

### 2026-12-18 — Crítico convergido, τ, tasa del objetivo y γ con cortes cada 1.000 (#61, #43)

**Qué se corrió** (VM con GPU, árbol limpio; 20.000 pasos con cortes cada 1.000, 3 semillas, 10 pueblos de validación):

| config | corrida | commit | duración |
|---|---|---|---|
| `prod_e005_fino` (τ 0,7, λ 0,005, γ 0,98) | `20261218T004135Z_prod_e005_fino` | `067bc35` | 2 h 48 min |
| `prod_e005_gamma0_fino` | `20261218T032914Z_prod_e005_gamma0_fino` | `067bc35` | 1 h 01 min |
| `prod_e005_tau_fino` (τ 0,5 y 0,9) | `20261218T043143Z_prod_e005_tau_fino` | `1fecc3e` | 1 h 59 min |
| `prod_e005_tasa_objetivo_fino` (λ 0,01 y 0,05) | `20261218T063025Z_prod_e005_tasa_objetivo_fino` | `1fecc3e` | 2 h 00 min |
| `prod_e005_gamma0_semana_fino` | `20261218T083019Z_prod_e005_gamma0_semana_fino` | `1fecc3e` | 59 min |
| `prod_e005_gamma0_b30_fino` | `20261218T092918Z_prod_e005_gamma0_b30_fino` | `1fecc3e` | 59 min |

Entre los dos commits no cambió el código de entrenamiento ni de evaluación (solo módulos nuevos); las referencias
(criterio, azar, oráculo) dan lo mismo pueblo por pueblo en las dos. Cortes y resúmenes en
`outputs/results/tanda_gcp/<config>/`; curvas en `outputs/figures/curvas_<corrida>.png` (fino, τ y tasa del objetivo).

**El crítico (#61).** `q_medio` de `entrenamiento.csv`, promedio de 3 semillas:

| | 1.000 | 4.000 | 8.000 | 12.000 | 16.000 | 20.000 |
|---|---:|---:|---:|---:|---:|---:|
| IQL τ 0,7, λ 0,005 (fino) | 0,44 | 2,26 | 4,44 | 6,26 | 7,75 | 9,02 |
| IQL τ 0,5 | 0,35 | 1,56 | 2,97 | 4,05 | 4,82 | 5,39 |
| IQL τ 0,9 | 0,62 | 3,74 | 7,56 | 10,79 | 13,53 | 15,89 |
| IQL λ 0,01 | 0,92 | 4,42 | 8,14 | 10,91 | 12,96 | 14,49 |
| IQL λ 0,05 | 4,67 | 15,53 | 20,19 | 21,25 | 21,21 | 21,02 |
| DQN (fino) | 1,88 | 9,92 | 20,72 | 31,63 | 41,92 | 51,61 |

- Con la tasa por defecto (λ = 0,005) la Q sigue subiendo a los 20.000 pasos. **Con λ = 0,05 converge**: se aplana en
  ≈ 21 desde el paso 12.000. DQN crece en línea recta.
- **Converger no mejora el ranking.** `iql_argmax_q_sin_revisita` tiene su corte en 4.000 (36,0 %) con λ 0,005; con
  λ 0,05 el corte cae en 1.000 (34,6 %, −1,4 ± 1,1 contra fino) y a los 20.000 pasos todas dan 33,4–33,7 %. La Q que
  mejor elige casas es la de los primeros pasos, que todavía refleja ventajas de corto plazo. El número de pasos
  elegido en validación es 4.000 (#62).

**E2 con el crítico convergido** (`outputs/results/e2_critico_convergido.csv`). Modelo a los 20.000 pasos (los cortes se
evalúan sin estimador); Q de la acción tomada contra el retorno descontado real desde esa visita, truncado a 2 años;
promedio de 10 pueblos y 3 semillas, en la primera semana del episodio, donde el truncado pesa menos:

| | Q | retorno real | Q / retorno |
|---|---:|---:|---:|
| `iql_argmax_q_sin_revisita`, λ 0,005 | 6,5 | 31,5 | 0,21 |
| `iql_argmax_q_sin_revisita`, λ 0,05 (convergido) | 16,5 | 31,8 | 0,52 |
| `iql_greedy_sin_revisita`, λ 0,05 (convergido) | 16,4 | 23,7 | 0,69 |
| `iql_t09_argmax_q_sin_revisita`, λ 0,005 | 12,5 | 31,1 | 0,40 |
| `criterio_e0`, retorno desde el inicio (`resumen.csv`) | — | 13,1 | — |

- La subestimación se achica al converger (0,21 → 0,52) pero no desaparece, y es lo esperable en IQL: la Q se aprende
  con el expectil (τ = 0,7) de las acciones del historial, así que estima el valor de una política cercana a la del
  criterio (≈ 13 desde el inicio), no el de la greedy sobre Q, que acierta el doble. Con τ = 0,9 la Q sube. El "cree
  5–6 y obtiene 13–19" del informe se explica por las dos cosas: el crítico no había convergido y la Q valúa una
  política dentro del soporte. DQN, en cambio, sobreestima: Q ≈ 49 contra un retorno de 24,5 (`valores.csv` de fino).

**β (#61).** `frac_peso_recortado` en los cortes: 0,6–2,4 % en todas las corridas con γ = 0,98 (1,7 % en fino a los 4.000
pasos; 1,2 % con λ 0,05). Los pesos no se saturan: no hace falta volver a elegir β.

**τ y λ (#61)**, cada uno en su corte, pareados contra fino (`outputs/results/pareada_e61_tau_tasa.md`, de
`analizar_resultados.py pareada --corte --contra iql_argmax_q_sin_revisita`):

| Variante | Corte de `argmax_q_sin_revisita` | Aciertos | Δ aciertos | Δ infractores distintos | Δ aciertos de `greedy_sin_revisita` |
|---|---:|---:|---:|---:|---:|
| τ 0,7, λ 0,005 (fino) | 4.000 | 36,0 % | — | — | — |
| τ 0,5 | 4.000 | 36,7 % | +0,7 ± 0,4 | +1,5 ± 0,5 | −0,2 ± 0,2 |
| τ 0,9 | 4.000 | 35,3 % | −0,7 ± 0,6 | −2,5 ± 1,2 | −0,1 ± 0,2 |
| λ 0,01 | 4.000 | 35,5 % | −0,5 ± 0,5 | −2,7 ± 1,0 | −0,2 ± 0,4 |
| λ 0,05 | 1.000 | 34,6 % | −1,4 ± 1,1 | −3,8 ± 2,1 | +0,0 ± 0,2 |

- τ cambia poco: un τ más bajo mejora apenas el ranking de la Q (+0,7) y la π no se mueve. Es con λ 0,005; la
  sensibilidad a τ con λ 0,05 no se corrió, pero con λ 0,05 el ranking ya empeora, así que no es el régimen útil.

**γ (#43)**, cada uno en su corte, pareado contra γ = 0,98 (`outputs/results/e43_gamma_pareada.csv`; las corridas
comparten nombres de política, así que se pareó con `diferencia_pareada` entre corridas, el mismo cálculo de
`analizar_resultados.py pareada`):

| γ | β | Corte | Aciertos (Δ) | Infractores distintos (Δ) | Tramos encontrados (Δ) | Δ greedy | Δ muestreada |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0,98 | 10 | 4.000 | 36,0 % | 86,3 | 38,8 % | — | — |
| 0 | 10 | 8.000 | 37,4 % (+1,4 ± 0,7) | 86,2 (−0,1 ± 1,2) | 40,1 % (+1,2 ± 0,6) | −0,1 ± 0,2 | +0,3 ± 0,5 |
| 0 | 30 | 8.000 | 37,4 % (+1,4 ± 0,7) | 86,2 (−0,1 ± 1,2) | 40,1 % (+1,2 ± 0,6) | +0,9 ± 0,4 | +1,0 ± 0,8 |
| 0 entre semanas, 1 dentro | 10 | 6.000 | 36,2 % (+0,2 ± 0,6) | 85,1 (−1,2 ± 1,7) | 39,0 % (+0,2 ± 0,6) | +0,0 ± 0,2 | +0,1 ± 0,4 |

Las columnas Δ greedy y Δ muestreada son aciertos de `greedy_sin_revisita` y `muestreada_sin_revisita`, cada una en su
propio corte.

- **Mirar varias semanas no suma.** IQL de un paso (γ = 0) acierta 1,4 ± 0,7 puntos más que con γ = 0,98, con los
  mismos infractores distintos, y la Q de γ = 0,98 que más acierta es la apenas entrenada (4.000 pasos, ver arriba).
  Lo que aporta IQL es extraer la política dentro del soporte de los datos (AWR) y ordenar por Q, no el horizonte. Con
  `reponer_ladrones` la cantidad de ladrones queda fija y una inspección no baja el robo futuro: el único valor de
  largo plazo es de información.
- **Los dos β con γ = 0.** La Q no depende de β (los mismos resultados con 10 y con 30), como corresponde en IQL: β solo
  entra en la extracción de la política. Con γ = 0, β = 10 ya da un recorte (1,3 % en el corte) y un peso medio (3,1)
  parecidos a los de γ = 0,98 (1,7 % y 3,4): la escala de la ventaja no cambió tanto como se temía. β = 30 recorta el
  6,3 % (peso medio 8,9) y mejora la π en +0,9 puntos.
- Desvío del issue: se evaluó en validación (#62), no en test. El test se mira una vez, con la config congelada.

**Pre-registro para test (#43)** (se escribe antes de correrlo):
- `configs/prod_e005_gamma0_fino_congelada.yaml`: IQL con γ = 0 y β = 10, reentrenado hasta su corte (8.000 pasos), en
  la VM.
- Comparación: `iql_argmax_q_sin_revisita` con γ = 0 menos la misma política de `prod_e005_fino_congelada` (γ = 0,98,
  4.000 pasos), pareada por pueblo en los 10 pueblos de test: aciertos, infractores distintos y % de tramos
  encontrados. Se toma como confirmada solo si el IC95 no cruza el cero.
- Nada de esto se usa para elegir el IQL de la comparación contra el GBM (#62), que ya está pre-registrada.

### 2026-12-18 — No inspeccionar: IQL con la acción contra la regla de umbral, pareado (#60)

**Qué se corrió** (VM `tpf-gpu-2`, árbol limpio): `prod_e005_no_inspeccionar` (`runs/20261218T102908Z_prod_e005_no_inspeccionar`,
commit `1fecc3e`, 2 h 37 min), `prod_e005_no_inspeccionar_cobro` (`runs/20261218T130628Z_prod_e005_no_inspeccionar_cobro`,
`1fecc3e`, 2 h 37 min) y la regla de umbral `clasificador_umbral_prod_e005` (`runs/20261218T021706Z_clasificador_prod_e005`,
`067bc35`, CPU). Son repeticiones de las corridas del 16/12, cuyas métricas por pueblo no quedaron (la VM del equipo se
borró). Tabla completa en `outputs/results/e60_no_inspeccionar_pareada.csv` (diferencias por pueblo entre corridas con
`diferencia_pareada`, IQL en su corte de `corte_validacion.csv`; 10 pueblos de validación, 3 semillas).

**Reproducción.**
- La regla de umbral dio byte a byte las mismas tablas que la del 16/12 (`outputs/results/tanda_gcp/clasificador_umbral_prod_e005/`).
- IQL **no se reprodujo exacto**. Cambiaron la VM (la del equipo, borrada, contra `tpf-gpu-2`, las dos con una L4) y el
  commit (`bc478df` o `d40692e`, los de la tanda del 16/12, contra `1fecc3e`), así que no se puede atribuir la diferencia a una sola causa (#64). Con la recompensa simple, los cortes de
  `iql_no_argmax_q_sin_revisita` (1.000) y de `iql_argmax_q_sin_revisita` (4.000) quedaron iguales, con valores a menos de
  1,3 de recompensa. Con la de cobro, el corte de `iql_cobro_no_argmax_q_sin_revisita` **pasó de 4.000 a 15.000**: la
  curva del neto es casi plana y la tolerancia es de 100.000 ARS. A 4.000 pasos la repetición da 47,9 inspecciones y
  −38,3 M de neto (la del 16/12, `20261216T143654Z_prod_e005_no_inspeccionar_cobro`, 52,5 y −38,2 M); a 15.000, 101,3
  inspecciones y −37,8 M. La tabla del 16/12 queda como estaba y la de abajo usa la repetición.
- Con la recompensa simple el corte de `iql_no_argmax_q_sin_revisita` cayó en 1.000, el primer checkpoint: por la regla
  fijada en la config se agrega `configs/prod_e005_no_inspeccionar_250.yaml` (cortes cada 250 hasta 2.000), en cola.

**Resultado** (promedio por pueblo en dos años; 312 lugares de visita):

| Política | Inspecciones | Hallazgos | Aciertos | Infractores distintos | Neto (M ARS) | Cobro menos costo (M ARS) |
|---|---:|---:|---:|---:|---:|---:|
| `criterio_e0` | 312 | 58,3 | 18,7 % | 42,7 | −41,48 | −6,68 |
| IQL sin la acción, simple (corte 4.000) | 312 | 112,4 | 36,0 % | 86,3 | −36,00 | −5,76 |
| IQL con la acción, simple (corte 1.000) | 312 | 109,3 | 35,0 % | 86,1 | −36,32 | −5,74 |
| IQL con la acción, cobro (corte 15.000) | 101,3 | 37,4 | 37,4 % | 35,9 | −37,82 | −1,10 |
| Logística `prob`, umbral elegido 0 | 312 | 99,9 | 32,0 % | 69,8 | −37,10 | −5,91 |
| Logística `valor`, umbral elegido 0 (neto a 30.000 ARS por visita) | 312 | 78,8 | 25,3 % | 61,1 | −37,59 | −5,25 |
| Logística `valor`, umbral 200 kWh (cobro menos costo) | 7,5 | 2,8 | 35,8 % | 2,6 | −39,89 | +0,05 |

| Comparación | Δ inspecciones | Δ hallazgos | Δ infractores distintos | Δ neto (M ARS) | Δ cobro menos costo (M ARS) |
|---|---:|---:|---:|---:|---:|
| IQL con la acción (simple) − logística `prob` umbral 0 | 0 | +9,4 ± 6,0 | +16,3 ± 5,1 | +0,78 ± 0,89 | +0,17 ± 0,43 |
| IQL con la acción (simple) − IQL sin la acción | 0 | −3,1 ± 2,5 | −0,2 ± 2,2 | −0,32 ± 0,28 | +0,02 ± 0,15 |
| IQL con la acción (cobro) − umbral 200 kWh | +93,8 ± 9,4 | +34,6 ± 4,2 | +33,3 ± 3,9 | +2,07 ± 0,89 | −1,16 ± 0,25 |
| IQL con la acción (cobro) − logística `valor` umbral 0 | −210,7 ± 8,1 | −41,4 ± 5,9 | −25,2 ± 3,7 | −0,23 ± 1,10 | +4,15 ± 0,43 |
| IQL con la acción (cobro) − IQL sin la acción (simple) | −210,7 ± 8,1 | −75,0 ± 5,3 | −50,4 ± 4,9 | −1,81 ± 0,82 | +4,66 ± 0,26 |

**Cuánto ahorra y cuánto cuesta** (lo que pide el issue):
- **Regla de umbral:** con la recompensa simple o con el neto a 30.000 ARS por visita elige umbral 0 y no ahorra
  inspecciones. Con cobro menos costo elige 200 kWh: ahorra 304,5 de 312 inspecciones y cuesta 97 hallazgos contra la
  logística `prob` sin umbral (0,32 hallazgos por inspección ahorrada) y 2,8 M de neto (16/12, misma tabla de umbral).
- **IQL con la acción:** con la recompensa simple no saltea nunca y queda 1,0 ± 0,8 puntos debajo de IQL sin la acción.
  Con la de cobro ahorra 210,7 inspecciones (el 68 %) y cuesta 75 hallazgos y 50 infractores distintos contra IQL sin la
  acción (0,36 hallazgos por inspección ahorrada), con 1,81 ± 0,82 M menos de neto.
- **IQL contra la regla:** con cobro, IQL se queda entre las dos elecciones de la regla. Inspecciona 94 veces más que el
  umbral de 200 kWh y le gana en neto (+2,07 ± 0,89 M), pero pierde en el objetivo con que se eligió ese umbral (cobro
  menos costo, −1,16 ± 0,25 M). Contra la logística `valor` sin umbral empata en neto con 211 inspecciones menos.
- **Lectura.** Saltear visitas solo paga si el costo de la visita se ahorra de verdad (la cuadrilla no sale) y si el
  objetivo es cobro menos costo. Con el neto que incluye la pérdida del pueblo, lo mejor sigue siendo usar todas las
  visitas con el mejor ranking. El riesgo del issue se cumple a medias: la regla de umbral es más simple, pero no hay
  una única regla para comparar, porque el umbral elegido depende del objetivo. **Supuestos a confirmar con la
  cooperativa:** costo de la visita (30.000 ARS), cuánto de ese costo se ahorra si la cuadrilla no sale y la tarifa
  (150 ARS/kWh).

### 2026-12-18 — Producción en test: los dos motores le ganan al criterio; el GBM acierta más e IQL encuentra más infractores distintos (#62, #63)

**Qué se corrió**, una sola vez, con las configs congeladas en `3a4cfc0` (árbol limpio, en la VM con GPU):
`runs/20261218T154323Z_prod_e005_fino_congelada` (IQL 4.000 pasos, BC 1.000 y DQN 2.000; 20 min; `hash_config`
fd66a09) y `runs/20261218T153922Z_clasificador_prod_e005` (CPU, 25 min; `hash_config` 58bff04). 10 pueblos de test
(semillas 910000+ del historial `prod_e005`), 3 semillas. Resúmenes en `outputs/results/prod_e005_fino_congelada.csv` y
`outputs/results/clasificador_prod_e005.csv`; pareada en `outputs/results/pareada_prod_e005_test*`.

| Política | Aciertos | Δ contra `criterio_e0` | Infractores distintos | Hallazgos por infractor | Tramos encontrados |
|---|---:|---:|---:|---:|---:|
| `criterio_e0` | 18,5 % | — | 42,1 | 1,37 | 22,1 % |
| `bc_greedy_sin_revisita` | 22,9 % | +4,4 ± 1,2 | 47,4 | — | — |
| `iql_greedy_sin_revisita` | 25,6 % | +7,1 ± 0,9 | 52,9 | — | — |
| `dqn_greedy_sin_revisita` | 35,3 % | +16,8 ± 2,0 | 85,0 | 1,29 | 38,8 % |
| **`iql_argmax_q_sin_revisita`** (elegida) | 36,5 % | +18,0 ± 2,4 | 88,6 | 1,28 | 39,8 % |
| `clf_logistica_prob_sin_revisita` | 32,1 % | +13,7 ± 2,6 | 72,0 | — | — |
| `clf_gbm_prob_sin_revisita` | 38,9 % | +20,5 ± 2,1 | 79,5 | 1,53 | 41,9 % |
| **`clf_gbm_prob_alfa0.03_sin_revisita`** (elegida) | 40,6 % | +22,1 ± 2,1 | 82,0 | 1,54 | 43,3 % |
| `oraculo` | 99,6 % | +81,2 ± 1,1 | 195,8 | — | — |

Comparaciones pre-registradas (diferencia ± IC95 pareado por pueblo; resultado neto en ARS por pueblo en 2 años):

| Comparación | Δ aciertos | Δ infractores distintos | Δ resultado neto |
|---|---:|---:|---:|
| IQL − `criterio_e0` | +18,0 ± 2,4 | +46,5 ± 5,4 | +5,42 M ± 1,16 M |
| GBM − `criterio_e0` | +22,1 ± 2,1 | +39,9 ± 4,0 | +5,99 M ± 0,82 M |
| IQL − GBM | −4,1 ± 1,3 | +6,6 ± 3,6 | −0,57 M ± 0,87 M |

**Lectura.**
- **Confirmado en test: los dos motores le ganan al criterio** en aciertos, infractores distintos y resultado neto. IQL
  pasa de 18,5 a 36,5 % de aciertos (×2,0) y el GBM a 40,6 % (×2,2). Las cifras quedaron a 0,5 puntos de las de
  validación.
- **Las dos hipótesis pre-registradas se confirman:** el GBM con soporte acierta más que IQL (−4,1 ± 1,3 puntos para IQL)
  e IQL encuentra más infractores distintos (+6,6 ± 3,6). El resultado neto empata (−0,57 ± 0,87 M).
- El patrón de #76 se repite con 5 % de prevalencia: el GBM vuelve a los mismos infractores (1,54 hallazgos por
  infractor) e IQL reparte (1,28). El GBM encuentra una fracción algo mayor de los tramos de robo (43,3 contra 39,8 %).
- No pre-registrado, como referencia: contra el GBM sin soporte, IQL acierta −2,5 ± 1,5 y encuentra +9,1 ± 4,0
  infractores distintos; contra el umbral 1e-12, −1,9 ± 1,9 y +11,1 ± 4,8; contra el top 300, −2,1 ± 1,7 y +10,1 ± 4,6.
  DQN en su corte queda cerca de IQL (35,3 %).
- **Respuesta a #63:** sí, un clasificador que se queda en el soporte del criterio alcanza y supera a IQL en aciertos.
  En validación lo hace con los tres ε del historial (0, 5 y 20 %, 2026-12-17) y en baja prevalencia empata (#76). En
  test, con el simulador de producción y ε = 5 %, acierta 4,1 puntos más. Lo que IQL conserva es encontrar más
  infractores distintos. La comparación se hizo contra `iql_argmax_q_sin_revisita` y no contra la muestreada del issue,
  porque la muestreada quedó 11 puntos abajo en validación.
- **Para el producto:** el GBM con soporte es la opción por defecto (más aciertos, CPU, minutos de entrenamiento).
  IQL es la alternativa cuando importa cortar más conexiones distintas y no volver a las mismas casas. El ensamble de
  los dos (#78) apunta justo a esa diferencia.

### 2026-12-18 — Motivo por visita en los pueblos de test, con los modelos congelados (#49)

**Qué se corrió.** `scripts/motivos.py --split test` con los modelos de las corridas congeladas de producción, semilla de
modelo 0, en los 10 pueblos de test (910000–910009), 104 semanas cada uno (3.120 visitas por modelo): la logística
por valor y el GBM por probabilidad de `runs/20261218T153922Z_clasificador_prod_e005` y el IQL de
`runs/20261218T154323Z_prod_e005_fino_congelada` (`argmax_q`, 4.000 pasos). Los tres con la regla sin revisita. En
test el script exige que el modelo venga de una corrida congelada que ya se evaluó en test: explica, no elige nada.
Los modelos de la VM (scikit-learn 1.9.1) cargados en la Mac (1.10.0) dan los mismos aciertos por semilla en el pueblo
910000 que la corrida de test.

| Política | Grupo principal más frecuente | Fidelidad | Control | Aciertos de la lista explicada |
|---|---|---:|---:|---:|
| Logística por valor | Balance, 1.241 (39,8 %) | 98,46 % (3.072 / 3.120) | 19,59 % (588 / 3.002) | 25,1 % |
| GBM por probabilidad | Factura relativa, 898 (28,8 %) | 98,59 % (3.076 / 3.120) | 9,05 % (271 / 2.995) | 38,9 % |
| IQL `argmax_q` | Caída de consumo, 1.359 (43,6 %) | 99,33 % (3.099 / 3.120) | 15,75 % (472 / 2.997) | 36,7 % |

- La fidelidad se sostiene en test (98,5–99,3 %, contra 9–20 % del control): el grupo citado es el que sostiene la
  elección.
- Los tres motores miran cosas distintas, como en validación y en baja prevalencia (#76): la logística por valor se
  apoya en el **balance del transformador**, el GBM reparte entre **factura relativa, caída de consumo e historia de
  inspecciones** (esta última, en el 33 % de sus hallazgos: vuelve a casas con antecedente) e IQL en la **caída del
  consumo propio** (56 % de sus hallazgos).
- La lista explicada es el top-3 de la foto de apertura de cada semana; acierta lo mismo que la política secuencial
  en test (GBM 38,9 contra 38,9 % del promedio de semillas; IQL 36,7 contra 36,5 %).

Datos en `outputs/results/motivos_test_{logistica_s0_valor,gbm_s0_prob,iql_s0_argmax_q}_sin_revisita.{csv,md}`. El
issue pedía un único `motivos.csv`; quedó un archivo por modelo, con las mismas columnas. Los 20 ejemplos leídos a mano
y la lista de ejemplo son de validación (17/12, parte B).

**Reporte de calidad de ejemplo.** `outputs/results/reporte_calidad_ejemplo.{md,csv}`: el pueblo de producción exportado
con `scripts/exportar_pueblo.py` (semilla 0, criterio de producción) y resumido con `scripts/reporte_calidad.py`. El
simulador no genera lecturas estimadas, ceros ni cambios de medidor, así que esos indicadores dan 0 o "sin dato"; con
una exportación real son los primeros que hay que mirar.

### 2026-12-18 — γ = 0 en test: IQL de un paso acierta más que con γ = 0,98 (#43)

**Qué se corrió**, una sola vez, con `configs/prod_e005_gamma0_fino_congelada.yaml` (commit `35be810`, árbol limpio, en la
VM; `hash_config` 6a459c0): `runs/20261218T160439Z_prod_e005_gamma0_fino_congelada`, IQL γ = 0 y β = 10 hasta 8.000
pasos, 3 semillas, 10 pueblos de test. Los modelos son idénticos bit a bit a los checkpoints de 8.000 pasos de la
validación, y las referencias (criterio, `criterio_e0`, azar, oráculo) dan lo mismo pueblo por pueblo que en
`prod_e005_fino_congelada`. Tabla en `outputs/results/e43_gamma_test.csv` (pareada entre corridas con
`diferencia_pareada`).

| `iql_argmax_q_sin_revisita` | γ = 0,98 | γ = 0 | Δ (γ = 0 − γ = 0,98) |
|---|---:|---:|---:|
| Aciertos | 36,5 % | 38,4 % | **+1,9 ± 0,7** |
| Infractores distintos | 88,6 | 89,6 | +1,0 ± 1,8 |
| Tramos encontrados | 39,8 % | 41,6 % | **+1,8 ± 0,6** |
| Resultado neto (no pre-registrado) | −34,59 M | −34,01 M | +0,58 M ± 0,31 M |

- **Confirmado en test: mirar varias semanas no suma.** IQL de un paso acierta 1,9 ± 0,7 puntos más y encuentra 1,8 ±
  0,6 puntos más de los tramos de robo. En infractores distintos no hay diferencia. En validación había dado +1,4 ±
  0,7. La greedy y la muestreada de π no cambian (−0,3 ± 0,3 y −0,1 ± 0,6).
- No pre-registrado, como referencia: IQL con γ = 0 contra el GBM con soporte elegido acierta −2,2 ± 1,1 puntos y
  encuentra +7,7 ± 2,5 infractores distintos, con el neto empatado (+0,01 M ± 0,68 M). La brecha de aciertos con el GBM
  se achica de 4,1 a 2,2 puntos.
- **Para el informe (§5.3):** la respuesta a "¿hace falta RL de varios pasos?" es que no, en este simulador. Lo que
  aporta IQL es aprender dentro del soporte del historial y ordenar las casas por su Q; con `reponer_ladrones` una
  inspección no cambia cuántos ladrones habrá después, y el valor de largo plazo que queda (información) no alcanza
  para que el horizonte sume.

### 2026-12-18 — Cuadrillas con los puntajes de IQL (#48)

**Qué cambió.** El planificador acepta un puntuador que mira la foto entera (`puntajes_foto`): IQL puntúa cada casa
con un resumen de todo el pueblo, así que no se puede puntuar solo las candidatas. Se usó **IQL de un paso**
(γ = 0, el congelado de #43, `runs/20261218T160439Z_prod_e005_gamma0_fino_congelada`, semillas 0–2), no el de γ = 0,98.
La mochila de `zona` suma puntajes y necesita un valor por visita. La Q de γ = 0,98 es valor futuro con una base
común a todas las casas: en una prueba con un pueblo, la mochila llenó siempre los seis lugares en una sola zona
(0,00 cambios por jornada). Además, correr los puntajes en una constante cambió `zona` (624 → 540 visitas) y dejó
iguales `libre` y la referencia. Con γ = 0 la Q se ajusta a la recompensa inmediata, así que P̂ = (Q + 0,1) / 1,1 es
una probabilidad de hallazgo en la misma escala que el GBM. La red se entrenó con tres lugares por semana: se puntúa con
el cupo recortado a 3 (SUPUESTO). La referencia de tres visitas de IQL es el top-3 de la foto de apertura, sin
traslados y sin revisitar, no la política secuencial. Sin IQL, el script reproduce byte a byte el CSV y el Markdown
anteriores, y con IQL las filas de los otros puntuadores no cambian.

**Resultado** (validación, 10 pueblos, 3 semillas; `outputs/results/cuadrillas.{csv,md}`). `zona` contra `libre`, por
pueblo en dos años:

| Puntuador | Cambios de zona por jornada, libre → zona | Δ visitas | Δ hallazgos | Δ kWh cobrados | Δ infractores distintos | Δ saldo (M ARS) |
|---|---:|---:|---:|---:|---:|---:|
| Criterio | 1,83 → 0,85 | +174,1 ± 7,6 | +19,6 ± 5,0 | +7.273 ± 2.255 | +14,5 ± 2,8 | −2,54 ± 0,75 |
| Logística | 1,64 → 0,23 | +202,3 ± 5,8 | +13,4 ± 6,2 | +5.067 ± 3.521 | +11,0 ± 4,8 | −3,40 ± 0,86 |
| GBM | 1,98 → 1,10 | +176,5 ± 5,0 | +24,9 ± 5,0 | +6.050 ± 1.608 | +15,5 ± 3,6 | −2,53 ± 1,01 |
| IQL de un paso | 1,98 → 0,80 | +210,7 ± 1,9 | +16,7 ± 3,5 | +5.892 ± 1.095 | +12,6 ± 2,4 | −3,66 ± 0,77 |

Saldo de `barrido` menos `zona` con IQL (millones de ARS por pueblo; jornadas barridas sobre 104): umbral 0, 100 o 200
kWh, −5,58 ± 0,85 (99,0); 400 kWh, −0,81 ± 0,53 (55,2); 800 kWh, +0,06 ± 0,33 (1,5).

- **IQL se comporta como los demás:** agrupar por zona recupera capacidad (+16,7 hallazgos, +12,6 infractores
  distintos) y, con el costo por visita de ARS 30.000, el saldo cae 3,66 M. Con un costo fijo por jornada, el saldo
  de `zona` contra `libre` es +2,66 M por pueblo en dos años (−3,66 M + 210,7 × 30.000; cuenta sobre las medias).
- **El barrido tampoco paga con IQL:** hasta 400 kWh empeora el saldo y a 800 kWh casi no barre. Lo mismo que con los
  otros tres puntuadores: con esta grilla y estos supuestos no aparece un balance desde el cual barrer convenga.
- **Cuánto cuesta hacer la lista ejecutable:** con la misma capacidad semanal no se pierde. `libre` respeta los
  traslados y ya da +2,9 ± 1,3 hallazgos sobre el top-3 de la foto, porque usa los lugares que sobran. Lo que cambia el
  saldo es cómo se cobra la cuadrilla (por visita o por jornada), una pregunta para la cooperativa.

**Reproducción.** `python scripts/cuadrillas.py` usa por defecto los modelos de `../elec-datos/runs/20261217T224627Z_datos46_base`
(logística y GBM) y `runs/vm/20261218T160439Z_prod_e005_gamma0_fino_congelada` (IQL). Las dos carpetas están fuera de git
y solo en la Mac donde se corrió; sin ellas hay que pasar `--modelos` y `--modelos-iql` (o `--sin-iql`).

### 2026-12-18 — Qué datos necesita una cooperativa: IQL en los nueve brazos (#46)

**Qué se corrió.** `configs/datos46_iql_<brazo>.yaml` (nueve configs), en la VM con GPU, commit `6d25573` con el árbol
limpio, 2 h 29 min en total (`runs/20261218T160436Z_datos46_iql_base` a `runs/20261218T182024Z_datos46_iql_balance_degradado`).
Son `prod_e005_fino` con solo IQL, **4.000 pasos fijos** (el corte de producción elegido en validación, #62) y la
misma máscara, tamaño o historial que el brazo del clasificador del 17/12. Se reporta `iql_argmax_q_sin_revisita`, la
política elegida en validación. El issue pedía la muestreada, pero en validación quedó 11 puntos abajo. Las referencias
(criterio, criterio sin azar, azar, oráculo) son idénticas pueblo por pueblo entre cada brazo de IQL y su brazo del
clasificador. El clasificador corrió en la Mac, con commit `2798b98`. `scripts/valor_datos.py` une los dos y las filas
del clasificador no cambian. Tablas: `outputs/results/valor_datos.csv` (los 18 brazos, contra el criterio y contra la
base) y `outputs/results/valor_datos_iql_pareada.csv` (IQL contra el GBM, la logística y el criterio sin azar). La
segunda se calculó a mano con `evaluacion.diferencia_pareada(..., metricas_b=<corrida del clasificador del brazo>)`:
IQL sale de la corrida de la VM y la política de referencia, de la corrida de la Mac. Las diferencias se toman sobre
los 10 pueblos de validación, con las semillas promediadas dentro de cada pueblo.

**Resultado.** Aciertos y diferencia contra el criterio del mismo brazo. En las dos últimas columnas, IQL menos el GBM
`prob` sin revisita, pareado por pueblo.

| Brazo | Criterio | GBM | Logística | IQL | Δ IQL vs. criterio | IQL − GBM, aciertos | IQL − GBM, infractores distintos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (todo, 40 pueblos) | 18,6 | 37,0 | 32,1 | 36,0 | +17,4 ± 2,1 | −0,9 ± 1,8 | +11,2 ± 3,7 |
| Sin denuncias | 18,6 | 31,4 | 27,1 | **33,7** | +15,1 ± 2,4 | **+2,3 ± 1,4** | +14,1 ± 3,1 |
| Sin balance | 18,6 | 32,8 | 32,8 | 32,0 | +13,4 ± 2,0 | −0,9 ± 2,2 | +10,7 ± 3,4 |
| Sin las dos | 18,6 | 29,3 | 26,1 | **30,8** | +12,2 ± 2,3 | **+1,5 ± 1,3** | +14,4 ± 2,0 |
| 1 pueblo (312 inspecciones) | 18,6 | 21,3 | **23,4** | 16,0 | **−2,6 ± 1,6** | −5,3 ± 2,2 | −4,2 ± 4,2 |
| 3 pueblos (936) | 18,6 | **30,7** | 24,6 | 22,3 | +3,7 ± 1,6 | −8,4 ± 1,4 | −6,3 ± 2,6 |
| 10 pueblos (3.120) | 18,6 | 34,0 | 29,1 | 32,2 | +13,6 ± 1,7 | −1,8 ± 1,7 | +8,2 ± 2,2 |
| 25 pueblos (7.800) | 18,6 | 36,1 | 31,1 | 34,7 | +16,2 ± 2,1 | −1,4 ± 1,5 | +9,5 ± 3,4 |
| Balance degradado | 16,2 | 32,8 | 33,3 | 32,5 | +16,4 ± 2,0 | −0,3 ± 1,5 | +9,5 ± 2,7 |

**Con qué datos gana cada uno** (lo que pedía el "Terminado cuando"):
- **IQL sigue por encima del criterio con cualquier combinación de denuncias y balance** y desde ≈ 900 inspecciones
  de historial. Sin denuncias es el que menos pierde: −2,3 ± 1,0 contra su base, contra −5,5 del GBM y −5,0 de la
  logística. Sin denuncias, solas o junto con el balance, le gana al GBM en aciertos (+2,3 ± 1,4 y +1,5 ± 1,3). Con
  ≥ 3.000 inspecciones encuentra entre 8 y 14 infractores distintos más que el GBM en todos los brazos.
- **Con poco historial gana la logística.** Con 312 inspecciones, solo la logística queda claramente arriba del
  criterio (+4,8 ± 1,8). El GBM queda apenas arriba e IQL queda **debajo** (−2,6 ± 1,6, y −2,7 ± 1,0 contra el
  criterio sin azar). Con ≈ 900, el GBM le saca 8,4 puntos a IQL. Con ≈ 3.000, IQL ya está 13,6 puntos arriba del
  criterio y encuentra +8,2 ± 2,2 infractores distintos más que el GBM, pero el GBM todavía acierta 1,8 ± 1,7
  puntos más (el IC no cruza el cero). IQL empata con el GBM en aciertos recién desde ≈ 7.800 inspecciones
  (−1,4 ± 1,5).
- **No hay brazo en el que no gane ninguno:** en todos, al menos un modelo queda arriba del criterio.
- **El balance degradado** le cuesta a IQL −3,5 ± 1,2 contra su base y lo deja empatado con el GBM.

**Para la tabla de qué pedirle a la cooperativa** (17/12): con IQL, la denuncia vale +2,3 puntos y el balance +4,1. El
historial pesa más con IQL que con el clasificador. Con ≥ 3.000 inspecciones con resultado, IQL le gana al criterio
y encuentra más infractores distintos que el GBM. Para empatarlo en aciertos hacen falta ≈ 7.800. Con menos de 3.000,
arrancar con la logística o el GBM.

**Riesgos y desvíos.**
- Validación, no test. Lo de IQL contra el GBM no estaba pre-registrado: no cuenta como confirmado.
- Los 4.000 pasos fijos son el corte de la base. Con 1 o 3 pueblos, IQL ve 312 o 936 decisiones y probablemente
  sobreajusta en esa cantidad de pasos. No se verificó: las corridas guardan solo el último checkpoint, y elegir el
  corte por brazo mirando validación cambiaría el protocolo.
- IQL corrió en la VM y el clasificador en la Mac. Las referencias coinciden pueblo por pueblo, pero los modelos no
  son comparables bit a bit entre máquinas (#64).

### 2026-12-18 — No inspeccionar: la regla de borde con cortes cada 250 no cambia nada (#60)

**Qué se corrió.** `configs/prod_e005_no_inspeccionar_250.yaml` (`runs/20261218T183412Z_prod_e005_no_inspeccionar_250`,
VM `tpf-gpu-2`, commit `35be810` con el árbol limpio, 29 min). Es la regla de borde fijada en
`prod_e005_no_inspeccionar.yaml` antes de mirar validación: el corte de `iql_no_argmax_q_sin_revisita` había caído en
1.000, el primer checkpoint. Esta corrida es la misma configuración con cortes cada 250 hasta 2.000. En el paso 1.000,
las métricas por pueblo de las dos políticas `argmax_q_sin_revisita` son idénticas a las de la corrida original (commit
`1fecc3e`, misma VM). La grilla fina refina la original, no la reemplaza.

**Corte.** Con la misma regla (recompensa total, tolerancia 1,7), el corte de `iql_no_argmax_q_sin_revisita` pasa de
1.000 a **1.500**: recompensa 89,7, con el máximo en 1.750 (91,0). La curva está plana desde 1.000 (35,0 a 35,6 % de
aciertos). En ningún checkpoint saltea una visita: hace las 312 inspecciones.

**Resultado con el corte nuevo** (filas agregadas a `outputs/results/e60_no_inspeccionar_pareada.csv`; 10 pueblos de
validación, 3 semillas, `diferencia_pareada` entre corridas):

| Comparación | Δ inspecciones | Δ hallazgos | Δ aciertos | Δ infractores distintos | Δ neto (M ARS) |
|---|---:|---:|---:|---:|---:|
| IQL con la acción (simple, 1.500) − logística `prob` umbral 0 | 0 | +10,0 ± 5,1 | +3,2 ± 1,6 | +16,1 ± 4,3 | +0,77 ± 1,00 |
| IQL con la acción (simple, 1.500) − IQL sin la acción (4.000) | 0 | −2,5 ± 2,4 | −0,8 ± 0,8 | −0,4 ± 1,8 | −0,32 ± 0,32 |

**Lectura.** Con la grilla fina, la tabla del 18/12 sigue valiendo. Con la recompensa simple, IQL con la acción no
saltea nunca y queda apenas debajo de IQL sin la acción (−0,8 ± 0,8 puntos). La acción solo se usa con la recompensa
de cobro (ahorra 210,7 de 312 inspecciones, tabla del 18/12). Nada de esto cambia la lectura ni los supuestos de costo.

### 2026-12-18 — Despliegue simulado por rondas: reentrenar con las visitas propias mejora, no degrada (#47, parte 2)

**Qué se corrió.** `configs/bucle_despliegue.yaml` (`runs/20261218T160435Z_bucle_despliegue`, VM `tpf-gpu-2`, commit
`6d25573` con el árbol limpio, 3 h 24 min). El método está en la sección del 18/12. El entrenamiento se lleva ≈ 38 min
por ronda. Salidas: `outputs/results/bucle_despliegue.{csv,md}` (960 filas: 4 rondas × 8 brazos × 3 semillas × 10
pueblos de validación) y `outputs/figures/bucle_despliegue.png`. La pareada está en
`outputs/results/bucle_despliegue_pareada.csv`, calculada a mano con `evaluacion.diferencia_pareada` sobre el CSV, con
las semillas promediadas dentro de cada pueblo y t de 9 gl.

**Ronda 3 contra la ronda 0** (aciertos; el criterio sin azar da 18,7 %):

| Estrategia | Ronda 0 | Propio, ε = 0 | Propio, ε = 0,05 | Más datos del criterio | Congelado |
|---|---:|---:|---:|---:|---:|
| GBM `prob` sin revisita | 36,8 | 42,2 (+5,4 ± 1,3) | 41,5 (+5,5 ± 1,6) | 38,5 (+1,6 ± 1,7) | 36,8 |
| IQL `argmax_q` sin revisita | 36,0 | 39,0 (+2,9 ± 1,3) | 38,9 (+3,6 ± 0,9) | 36,1 (+0,1 ± 0,6) | 36,0 |

Con ε = 0,05, el Δ es contra la ronda 0 con ε = 0,05 (35,96 % el GBM y 35,29 % IQL).

| Comparación, ronda 3 | Δ aciertos | Δ infractores distintos | Δ neto (M ARS) |
|---|---:|---:|---:|
| GBM propio − GBM con más datos del criterio | +3,8 ± 1,1 | +8,1 ± 2,4 | +1,30 ± 0,53 |
| IQL propio − IQL con más datos del criterio | +2,9 ± 1,3 | +3,5 ± 2,0 | +0,34 ± 0,60 |
| GBM ε = 0,05 − GBM ε = 0 | −0,7 ± 0,6 | −0,7 ± 1,5 | −0,13 ± 0,18 |
| IQL ε = 0,05 − IQL ε = 0 | −0,0 ± 1,0 | +1,0 ± 1,6 | −0,16 ± 0,35 |
| IQL − GBM, propio ε = 0 (en la ronda 0: −0,8 ± 1,7 y +11,3 ± 3,6) | −3,3 ± 1,3 | +3,4 ± 1,3 | −0,91 ± 0,63 |

**Lectura.**
- **Sin exploración, ninguna estrategia se degrada en tres rondas: mejoran.** Ningún brazo cae debajo del criterio.
  El GBM gana casi todo en la primera ronda (+4,4 ± 1,1) y después se estabiliza. IQL mejora desde la segunda.
- **Es aprender de las visitas propias, no tener más datos.** Sumar la misma cantidad de episodios del criterio casi
  no mueve a ninguno de los dos. Una hipótesis, no verificada, es que las visitas propias concentran los positivos donde
  decide la política. El historial del criterio cubre bien sus propias visitas (cobertura ≈ 99 %), pero no las de los
  modelos. Las del congelado y del control con más datos del criterio quedan en 16–24 % en promedio. La de los brazos
  propios llega a ≈ 100 % porque el logit se ajusta sobre un historial que incluye sus visitas.
- **El GBM aprovecha más el bucle que IQL.** En la ronda 0 empataban en aciertos. En la ronda 3 el GBM acierta 3,3
  puntos más y la ventaja de IQL en infractores distintos baja de 11,3 a 3,4.
- **La frase para el informe: mandar 1 de cada 20 visitas al azar cuesta 0,66 hallazgos cada 100 visitas (parte 1)
  y no hace falta para no degradarse en tres rondas.** En el bucle cuesta entre 0 y 2 puntos según la ronda (−2,0 ± 0,7
  el GBM en la ronda 2; en la ronda 3, −0,7 ± 0,6). Sirve para poder **medir**: sin sorteo, la cooperativa no puede
  validar la lista nueva con su historial (parte 1).

**Tamaño del piloto en vivo.** Se compara la lista con el criterio, sorteando semanas o zonas. Las cuentas son por
brazo, con α = 0,05 bilateral, potencia 0,8 y visitas independientes:
n = (z₀,₉₇₅ + z₀,₈)² · (p₁q₁ + p₂q₂) / (p₂ − p₁)². Aciertos de validación: criterio 18,7 % y GBM 36,8 %.

| Diferencia a detectar | Visitas por brazo |
|---|---:|
| La del simulador (18,7 → 36,8 %) | 92 |
| La mitad (18,7 → 27,8 %) | 337 |
| 5 puntos sobre el criterio (18,7 → 23,7 %) | 1.045 |
| 5 puntos entre dos modelos (36,8 → 41,8 %), como el nuevo contra el vigente del piloto de Montevideo | 1.495 |

Los aciertos absolutos del simulador están inflados (#76), así que conviene presupuestar con la fila de "la mitad" o
con la de 5 puntos. Si se sortean zonas o semanas, las visitas no son independientes. Hay que multiplicar por el
efecto de diseño, que no se conoce y se estima con las primeras semanas del piloto. Esta cuenta complementa la de la
parte 1, que salió de la OPE y era inestable.

**Riesgos y desvíos.**
- Validación, no test (#62).
- Tres rondas. Cada ronda usa pueblos nuevos, así que no mide el efecto acumulado sobre la cantidad de ladrones
  (riesgo del issue).
- IQL usa 4.000 pasos fijos aunque el historial crece de 40 a 160 pueblos.
- Las estrategias son el GBM y el argmax de Q, no la logística por valor y la muestreada del issue (sección de método).

### 2026-12-18 — Ensamble de IQL y el GBM en validación: no pasa el pre-registro (#78)

**Corrida.**
- **Dónde:** VM `tanda-robo` (L4), commit 1cbeb0d.
- **Producción:** IQL de `prod_e005_fino` (corte 4.000) con `clasificador_prod_e005` (GBM `prob_sin_revisita`).
- **Baja prevalencia:** IQL de `prod_baja_e005` (corte de su `corte_validacion.csv`) con `clasificador_prod_baja_e005`.
- **Evaluación:** 10 pueblos de validación, 3 semillas, peso 0,5 fijo.
- **Tablas:** `outputs/results/ensamble/{prod_e005,baja_e005}/`.

**Resultado** (validación, diferencias pareadas, media ± IC95 sobre 10 pueblos)

| Variante | Política | Aciertos | Ensamble − política: aciertos | Ensamble − política: infractores distintos | Ensamble − política: neto (M$) |
|---|---|---:|---:|---:|---:|
| 5 % | Ensamble | 36,9 % | | | |
| 5 % | IQL | 36,4 % | +0,5 ± 0,6 | **−1,7 ± 1,8** | −0,05 ± 0,14 |
| 5 % | GBM | 37,0 % | −0,1 ± 1,6 | +10,3 ± 2,6 | +0,65 ± 0,24 |
| 1,25 % | Ensamble | 14,7 % | | | |
| 1,25 % | IQL | 14,8 % | −0,1 ± 0,8 | **−1,8 ± 1,5** | **−0,23 ± 0,21** |
| 1,25 % | GBM | 14,7 % | 0,0 ± 0,9 | +4,4 ± 1,6 | +0,38 ± 0,15 |

**Lectura.** El ensamble **no pasa el pre-registro**: tenía que ganarle a los dos motores en infractores distintos sin
perder aciertos, y queda **por debajo de IQL** en infractores distintos en las dos variantes (en baja prevalencia
también en neto). No va a test. Los tres empatan en aciertos. IQL solo encuentra 6 a 12 infractores distintos más que
el GBM y deja 0,6 a 0,7 M$ más de neto. Mezclar los rangos con el GBM le saca a IQL justamente lo que lo distingue.
A diferencia de DAICE y DeepDAICE, que usan datos distintos, acá los dos motores ven las mismas variables y la
complementariedad es menor. El GBM con soporte (#63, 40,1 % de aciertos en validación) no entró al ensamble: el
ensamble usa el `prob` crudo.

**Control del despliegue por rondas (#47).** Se repitió sin querer en esta VM con la misma config y 4.000 pasos.
- El GBM da idéntico.
- IQL difiere en menos de 0,6 puntos por ronda (36,4 contra 36,0 % en la ronda 0), por el no determinismo entre
  máquinas con GPU.
- Las conclusiones de la entrada de Martín no cambian.

### 2026-12-18 — Decisión: qué motor va al piloto y cuántas inspecciones hacer (#65)

Junta lo que ya está medido. No hay corridas nuevas. Salvo donde dice validación, los números son de test, con las
configs congeladas (#62, #63, #76 y #43).

**¿RL o clasificador?** El GBM con soporte (`clf_gbm_prob_alfa0.03_sin_revisita`) es la opción por defecto. IQL queda
como alternativa.

| Test, 5 % de prevalencia | `criterio_e0` | GBM con soporte | IQL γ = 0,98 | IQL γ = 0 |
|---|---:|---:|---:|---:|
| Aciertos | 18,5 % | 40,6 % | 36,5 % | 38,4 % |
| Infractores distintos | 42,1 | 82,0 | 88,6 | 89,6 |
| Prevalencia final (arranca en 5 %) | 5,00 % | 3,76 % | 3,90 % | — |
| kWh robados en 2 años | 223.896 | 187.951 | 194.109 | — |

- **Los dos le ganan al criterio** en aciertos, infractores distintos y neto. Entre ellos el neto empata
  (IQL − GBM: −0,57 ± 0,87 M). El GBM acierta más (4,1 ± 1,3 puntos) e IQL γ = 0,98 encuentra más infractores distintos
  (+6,6 ± 3,6).
- **Con 1,25 % de prevalencia** también le ganan al criterio. Entre ellos no hay diferencia confirmada en infractores
  distintos (+2,4 ± 2,6) y el neto empata.
- **El GBM es más simple de operar:** CPU, minutos de entrenamiento, y aprovecha mejor reentrenar con sus propias visitas
  (42,2 contra 39,0 % en la ronda 3, validación, #47).
- **El RL de varios pasos no hizo falta:** γ = 0 acierta 1,9 ± 0,7 puntos más que γ = 0,98 (#43). Si se usa IQL, que sea el
  de un paso.
- **Con poco historial cambia el orden** (validación, #46): con ≈ 300 inspecciones con resultado, la logística; desde
  ≈ 900, el GBM. IQL recién conviene mirarlo desde ≈ 3.000.

**¿Cuántas inspecciones?** Las tres por semana que hay. Depende de qué se cuente (validación, #60):
- **Si cuenta la energía que deja de perderse,** conviene usar todas las visitas. Saltear el 68 % ahorra 210,7
  inspecciones y empeora el neto en 1,81 ± 0,82 M por pueblo.
- **Si cuenta solo cobrar menos el costo de la visita,** casi ninguna se paga: la regla elige 7,5 de 312. Vale solo si
  la cuadrilla que no sale ahorra de verdad los ARS 30.000, que es un supuesto.
- **No se probó una capacidad mayor a tres por semana,** así que no se sabe desde qué visita deja de convenir sumar otra.

**Cuánto baja la prevalencia con cada política** (lo pedía #57). Promedios de test, sin pareada: azar 5,76 %, criterio sin
azar 5,00 %, IQL 3,90 %, GBM con soporte 3,76 % y oráculo 0,53 % al final de los dos años. Con 1,25 %: azar 1,59 %, criterio
1,13 %, IQL 0,96 %, GBM (umbral 1e-12) 0,81 % y oráculo 0,06 %.

**Errata a las dos entradas de γ (#43) de hoy.** Explican que el horizonte no suma porque "con `reponer_ladrones` la
cantidad de ladrones queda fija". En producción no es así: `prod_e005` tiene `reponer_ladrones: false` y entrada y salida
de ladrones (#57), e inspeccionar sí baja el robo futuro, como muestra la tabla. **El resultado medido no cambia, la
explicación sí**, y queda sin verificar. Una hipótesis es que el efecto de cada hallazgo es chico y casi igual para
cualquier ladrón, así que elegir por la recompensa inmediata ya elige bien a futuro. #81 la pone a prueba con robos que
duran más.

**Lo que puede cambiar esta decisión.** Los supuestos sin dato: duración del robo y volumen de denuncias (#81), y costo de
la visita y tarifa. Y sobre todo el campo: los aciertos del simulador están inflados (#76) y en Montevideo el modelo que
ganaba con datos históricos perdió. Los números sirven para ordenar políticas, no para prometer aciertos.

### 2026-12-18 — Sensibilidad a la duración del robo y a las denuncias: método y λ (#81)

**Qué falta probar.** Los barridos que quedaron pendientes en #57 y #58, con modelos entrenados. Las comparaciones están
fijadas en el issue, antes de correr, y es todo validación.

**λ recalibrada** con la regla de #57, para cambiar la duración sin cambiar la prevalencia (40 pueblos de ajuste, criterio
con ε = 0,05). La regla y las grillas se commitearon antes de correrlas, y ninguna elegida cae en un borde:

| Duración media | μ | λ elegida | Prevalencia media | Final | Final con el oráculo | Corrida |
|---|---:|---:|---:|---:|---:|---|
| 6 meses | 1/26 | 0,0022 | 4,95 % | 5,02 % | 3,30 % | `20261218T214920Z_calibracion_entrada` |
| 2 años (producción) | 1/104 | 0,0007 | 5,07 % | 5,14 % | 0,57 % | `20261214T202501Z_calibracion_entrada` |
| 6 años | 1/312 | 0,00035 | 5,07 % | 5,18 % | 0,09 % | `20261218T214939Z_calibracion_entrada` |

Las dos nuevas corrieron en la Mac. La columna del oráculo sale de 10 pueblos de ajuste y muestra cuánto robo futuro se
puede evitar: poco si los robos terminan solos a los 6 meses, casi todo si duran años. Ahí es donde el horizonte tendría que
valer, si vale.

**Cómo se corre.** `bash scripts/sensibilidad.sh` en la máquina con GPU: seis variantes, con IQL γ = 0,98, IQL γ = 0 y los
clasificadores en cada una. Resultado pendiente.

### 2026-12-18 — τ con el crítico convergido: la Q calibra mejor con τ alto, pero el ranking no mejora (#61)

**Qué se corrió.** `configs/prod_e005_tau_tasa05_fino.yaml` (`runs/20261218T190331Z_prod_e005_tau_tasa05_fino`, VM
`tpf-gpu-2`, commit `1ea2031` con el árbol limpio, 3 h 21 min). Son τ 0,5 y τ 0,9 con `tasa_objetivo` λ 0,05, 20.000
pasos con cortes cada 1.000, 3 semillas y 10 pueblos de validación. τ 0,7 con λ 0,05 es `iql_to05` de
`20261218T063025Z_prod_e005_tasa_objetivo_fino`, con commit `1fecc3e`. Entre los dos commits, `src/` solo suma funciones
nuevas (ensamble, cuadrillas): no cambia el entrenamiento ni la evaluación. Las referencias son iguales pueblo por pueblo.

Las pareadas y la E2 se calcularon a mano con `diferencia_pareada` entre corridas, sobre `cortes_metricas.csv` en el
paso indicado, y con `valores.csv` en la primera semana (paso < 3). Están en `outputs/results/e61_tau_tasa05_pareada.csv`
y `outputs/results/e2_critico_convergido_tau.csv`. Cortes y resumen: `outputs/results/tanda_gcp/prod_e005_tau_tasa05_fino/`.
Curvas: `outputs/figures/curvas_20261218T190331Z_prod_e005_tau_tasa05_fino.png`.

**La Q converge con los tres τ** (`q_medio`, promedio de 3 semillas):

| λ 0,05 | 1.000 | 4.000 | 8.000 | 12.000 | 16.000 | 20.000 |
|---|---:|---:|---:|---:|---:|---:|
| τ 0,5 | 3,00 | 9,71 | 12,46 | 12,90 | 12,75 | 12,45 |
| τ 0,7 | 4,67 | 15,53 | 20,19 | 21,25 | 21,21 | 21,02 |
| τ 0,9 | 7,85 | 27,23 | 35,36 | 37,96 | 38,55 | 38,57 |

**Ranking de `iql_argmax_q_sin_revisita`.** El Δ es contra τ 0,7 con λ 0,05 en el mismo paso: en el corte (1.000 para
los tres) y a los 20.000 pasos, con el crítico convergido. Δ aciertos ± IC95 pareado.

| λ 0,05 | Aciertos en el corte | Δ en el corte | Aciertos a 20.000 | Δ a 20.000 | Δ infractores distintos a 20.000 |
|---|---:|---:|---:|---:|---:|
| τ 0,5 | 35,1 % | +0,5 ± 0,6 | 33,8 % | +0,4 ± 0,8 | +1,3 ± 1,5 |
| τ 0,7 | 34,6 % | — | 33,4 % | — | — |
| τ 0,9 | 33,5 % | −1,1 ± 0,6 | 32,5 % | −1,0 ± 0,5 | −1,4 ± 1,0 |

Ninguna variante con λ 0,05 alcanza a la elegida (τ 0,7, λ 0,005, 4.000 pasos, 36,0 %): en el corte quedan entre −0,9
y −2,6 puntos, y a 20.000 pasos entre −2,2 y −3,6. La π (`greedy_sin_revisita`) no se mueve con τ: ±0,3 puntos contra
τ 0,7 con λ 0,05 en el mismo paso.

**Subestimación (E2, primera semana, modelo de 20.000 pasos):**

| λ 0,05 | Q | Retorno real | Q / retorno |
|---|---:|---:|---:|
| τ 0,5 | 8,6 | 32,0 | 0,27 |
| τ 0,7 | 16,5 | 31,8 | 0,52 |
| τ 0,9 | 32,2 | 31,3 | 1,03 |

**Lectura (lo que pedía el "Terminado cuando").**
- **Con el crítico convergido, la sensibilidad a τ es la misma que sin converger.** τ más bajo da apenas un mejor
  ranking y τ 0,9, uno peor: con λ 0,05, +0,5 ± 0,6 y −1,1 ± 0,6; con λ 0,005 (18/12), +0,7 ± 0,4 y −0,7 ± 0,6. La π
  no cambia.
- **La subestimación depende de τ.** Con τ 0,9 la Q convergida coincide con el retorno real de la política greedy sobre
  Q (1,03), porque el expectil alto se acerca al máximo del soporte. Pero esa Q ordena peor las casas (−1,0 ± 0,5). Una
  Q bien calibrada no es una Q que rankea mejor. Para elegir casas importa el orden, no el nivel.
- **El acierto no mejora al converger.** Lo mejor sigue siendo τ 0,7, λ 0,005 y 4.000 pasos, la config congelada que
  se miró en test (#62). Con esto queda contestado #61: dónde converge la Q, el número de pasos (4.000), y si con el
  crítico convergido cambian el acierto (no mejora), la subestimación (depende de τ) y la sensibilidad a τ (igual).

**Riesgos y desvíos.**
- Validación, no test.
- Con λ 0,05 el corte de los tres τ cae en 1.000, el primer checkpoint. El máximo podría estar antes y no se refinó:
  esa config no tenía regla de borde. No cambia la lectura, porque las diferencias contra τ 0,7 se repiten a 20.000.
- β: `frac_peso_recortado` en el corte es 1,4 % (τ 0,5) y 0,5 % (τ 0,9). No se satura.
