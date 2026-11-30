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

### 2026-11-20 — Pueblo de juguete para depurar IQL (#10)  (Joaquin)

Necesitábamos un ambiente donde la mejor política fuera conocida para depurar
IQL sin referencia externa. El juguete tiene 50 casas, 3 visitas por semana y
10 semanas, y siempre hay 5 ladrones. Un ladrón encontrado deja de robar y otro
empieza en una casa al azar. La `senal` se enciende en el 80 % de los ladrones
y en el 10 % de las honestas. La `denuncia` se sortea cada semana con prob. 0,3
en todas las casas, así que no informa nada. El historial lo genera un criterio
que prioriza denuncias, con un 10 % de visitas al azar. Por construcción, imitar
el historial debería rendir poco y un método que aprende de las recompensas
debería acercarse a "visitar casas con señal todavía no inspeccionadas".

### 2026-11-20 — Las políticas deterministas se estancaban en el juguete (#12)  (Joaquin)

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
Barridos en commit `126d191`.

**Lección.** Antes de tocar hiperparámetros, verificar que la mejor política
posible con *esas* observaciones rinde lo que creemos, evaluándola con el mismo
desempate que usan los métodos. **Para el pueblo grande (#8):** hoy las features
solo guardan `antecedente_positivo`; falta una memoria de inspecciones sin
hallazgo, o la regla fija y los métodos van a repetir el mismo problema.

### 2026-11-20 — β de IQL en el juguete (#12)  (Joaquin)

Con la feature nueva y 3.000 pasos (semilla 0, ε = 10 %): β = 3 deja la
política igual a BC (38,7 %), β = 10 llega a 56,5 % (τ = 0,7) y 57,2 %
(τ = 0,9), y β = 30 vuelve a caer a 38,8 %. Con β = 30, el 12 % de los pesos
AWR toca el tope de 100: las acciones buenas y las regulares pesan lo mismo y
se pierde la señal. Con ε = 10 % la acción favorita del historial tiene prob.
≈ 0,9 y una casa al azar ≈ 0,002, así que π necesita exp(β·ΔA) del orden de
450 para preferir la casa buena; con ΔA ≈ 0,5 eso pide β ≈ 12. Elegimos β = 10.
La brecha entre la política (57 %) y el argmax de Q (65 %) es el costo de
quedarse dentro del soporte del historial; E4 (ε = 0/5/20 %) debería mostrarla.

### 2026-11-20 — Validación de IQL en el juguete con 3 semillas (#10, #12, #13)  (Joaquin)

Tres semillas (historial y entrenamiento), 300 episodios de historial con
ε = 10 % (9.000 transiciones), 3.000 pasos de entrenamiento con lotes de 256,
50 episodios de test con semillas distintas a las del historial. Corrida
`runs/20261120T214417Z_juguete`, código `126d191` con el árbol limpio.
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

IQL, BC, DQN, el juguete y los tests se escribieron con asistencia de Claude
Code (Claude Opus 5.5).

### 2026-11-20 — Dinámica, reposición, cobro y recompensa económica (#6, #8)  (Joaquin)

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

El plan lo hizo Claude Opus 5.5 y lo implementó Claude Sonnet 5.5, con Claude
Code.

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

Calibración: con la dinámica, la regla fija cae a cerca de 7 % porque
`tasa_hallazgos_zona` empuja hacia zonas que el frenado ya vació (solo con
denuncias da cerca de 13,7 %). Ajustar en #7.

Después de la revisión se agregó `factura_mes_cerrado` (la observación muestra la
factura del último mes cerrado, para no filtrar quién empezó a robar al abrir el
mes; activo en `pueblo_dinamica.yaml`), la antigüedad pasó a un generador propio
(`spawn(5)`) y los hallados dejaron de ser candidatos a vecino frenado.

### 2026-11-24 — Historial offline con el criterio actual (#7)  (Joaquin)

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
de 32 combinaciones con ε = 0, 2 años y los 50 pueblos de entrenamiento (`scripts/calibrar_criterio.py`,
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

El plan y la revisión los hizo Claude Opus 5.5 y la implementación, Claude Sonnet 5.5, con Claude Code.

### 2026-11-24 — Entrenamiento en el pueblo grande (#15)  (Joaquin)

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

**Prueba corta** (1.000 pasos, semilla 0, lote 64, CPU, 10 pueblos de test; corrida `runs/20261125T012127Z_pueblo_e005`, commit `f6dac96`, árbol limpio):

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

### 2026-11-24 — argmax de Q por debajo del azar en el pueblo grande (#15)  (Joaquin)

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

El plan y la revisión los hizo Claude Opus 5.5 y la implementación, Claude Sonnet 5.5, con Claude Code.

### 2026-11-29 — Recetas de robo de TDD2022 a escala mensual (#3, #8)  (Martin)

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

Se implementó con asistencia de Codex (GPT-6.2 Sol); la corrida completa y su lectura, con Claude Code (Claude Opus 5.5).
