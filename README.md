# Robo de energía con RL offline

TPF de **I404 Aprendizaje por Refuerzo** (UdeSA, primavera 2026).
Grupo: Martin Bianchi, Joaquin Szterensus, Matias Lein.

## Problema

Una cooperativa eléctrica tiene que elegir qué casas inspeccionar por robo de energía.
Solo tiene un historial **sesgado** de inspecciones pasadas, así que aprendemos la política
**offline**. Implementamos **IQL desde cero en PyTorch** (sin librerías de RL) y lo comparamos
contra otras políticas en un simulador propio.

## Diseño en una página

| Tema | Decisión |
|---|---|
| Pueblo | 2.000 casas, 100 transformadores de 20 casas, 3 inspecciones por semana (7,8 % del pueblo por año) |
| Paso / año | Un paso = una visita; un año = 156 pasos |
| Consumos | Sintéticos por defecto (lognormal con estacionalidad). Con `fuente_consumos: ecd_uy`, series mensuales reales de [ECD-UY](https://www.nature.com/articles/s41597-022-01122-x): 10.000 hogares con datos completos (6.000 de entrenamiento, 4.000 de test), de enero de 2019 a octubre de 2020 |
| Robos con medidor | Por defecto, fracción fija de 0,65 del consumo base (si se activa el balance, solo la parte adulterada del robo reduce la factura). Con `recetas_robo: tdd2022`, cada tramo sortea una de las cuatro recetas de [TDD2022](https://data.mendeley.com/datasets/c3c7329tjj/3) que pueden reducir el total mensual. En producción (#58, `robo_por_casa`) cada ladrón es de un tipo fijo (70 % medidor, 30 % colgado de la red) con intensidad Beta de media 0,35 (supuestos). |
| Robos sin medidor | Con `usar_balance`, el 30 % de los kWh robados por cada infractor se consume fuera del medidor. El transformador mide el balance al cierre de cada mes, con 7 % de pérdidas técnicas sobre la entrada y ruido configurable. En producción (#58) el colgado factura normal y solo aparece en el balance, que ve el robo de los dos tipos; las denuncias dependen del tipo y son escasas (0,5 por 1000 usuarios por semana, supuesto). |
| Dinámica | 5 % roba al inicio. Al encontrado lo frenamos 26 semanas y vuelve con prob. 0,5. Por cada 3 robos encontrados, 1 vecino del transformador deja de robar 8 semanas (Rincke y Traxler, 2011). Se reponen ladrones para que la cantidad quede estable. En producción (`configs/pueblo_produccion.yaml`, #57) no hay cupo: cada semana una casa libre empieza a robar con prob. λ (calibrada para 5 % con el criterio) y un ladrón deja por su cuenta con prob. μ = 1/104 (supuesto: 2 años de robo en promedio); el informe usa la reposición. Cobro hacia atrás: hasta 12 meses, se cobra la mitad |
| Historial | 2 años de visitas con el criterio actual (zona + reincidencia + denuncias con ruido) + fracción ε al azar. 50 pueblos de entrenamiento (40 de ajuste y 10 de validación) y 10 de test (hogares distintos) |
| Calibración | El criterio actual acierta entre 13 y 25 de cada 100 visitas. El de producción suma la caída de consumo propio y el balance del transformador (pesos 0,5 y 0,5 calibrados en #58) |
| Estado (POMDP) | Por casa (9 features; 14 en producción, #58 y #59): factura del último mes cerrado, promedio de su transformador, denuncia de la semana, antecedente positivo, tasa de hallazgos de la zona, balance del transformador y si ya está disponible, si ya fue elegida esta semana y memoria de inspección sin hallazgo (se apaga en 26 semanas). Con `usar_cambio_consumo`, además el cambio de consumo propio (E5, E7). Con `usar_historia_casa` (#59): denuncias de las últimas 4 y 12 semanas, años desde el último hallazgo (tope 1; 1 si nunca) e inspecciones previas; hallazgos e inspecciones entran al cerrar la semana |
| Acción | Elegir las 3 casas de la semana de a una, sin repetir |
| Descuento | 1 dentro de la semana, 0,98 entre semanas; con `entrenamiento.truncar_final: true` el último paso no es terminal y bootstrapea con la foto final (#59) |
| Red | Deep Sets: Q(s,i) = f(casa i, resumen del pueblo); V(s) = g(resumen); política = softmax sobre casas no elegidas |
| Recompensa | Entrenamos con la simple: +1 por robo encontrado, −0,1 por visita vacía. El simulador también calcula la económica (cobrado − costo de visita − energía perdida) y E6 compara las dos con el cobro por visita |

**Métodos:** IQL, behavioral cloning, DQN offline sin correcciones, clasificador + top-k
(logística y gradient boosting, variante prob × energía esperada), criterio actual, azar, oráculo.

**Experimentos:** E1 todos los métodos con ε = 5 %. E2 valor estimado vs real (DQN vs IQL).
E3 τ = 0,5/0,7/0,9 × con/sin efecto vecinos. E4 ε = 0/5/20 % para IQL e imitación.
Medimos el resultado neto y el saldo de las inspecciones por año, los robos cada 100 visitas,
la demora y el porcentaje de tramos encontrados, y la energía no recuperada por año.
Reportamos la diferencia de cada política contra el criterio con IC del 95 % pareado por pueblo (t con 9 gl
sobre los 10 pueblos de test, semillas promediadas dentro de cada pueblo; [`e1_pareado.md`](outputs/results/e1_pareado.md)).
El desvío entre semillas va aparte.

## Fechas

| Fecha | Hito |
|---|---|
| 15/11 | Simulador calibrado |
| 19/11 | Métodos andando |
| 22/11 | Corte para extensiones |
| 24/11 | Experimentos E1–E4 |
| ~~29/11~~ 06/12, 23:59 | Entrega en Campus (se postergó) |
| a confirmar | Defensa oral |

## Estructura

```
parte1_pueblo.ipynb       1 · ¿Cómo es el pueblo que simulamos y qué ve la cooperativa?
parte2_historial.ipynb    2 · ¿Qué datos deja la forma actual de inspeccionar?
parte3_resultados.ipynb   3 · ¿Cuánto mejora cada método?
parte4_que_aprendio.ipynb 4 · ¿Qué aprendió IQL y por qué fallan DQN y el clasificador?
configs/          configuraciones YAML de pueblos, métodos y experimentos
data/             datos crudos y procesados (no se versionan)
docs/bitacora.md  bitácora para el caso de diagnóstico del informe
outputs/results/  tablas (CSV) de cada paso; los notebooks las leen
outputs/figures/  figuras que citan el informe y la bitácora
runs/             configuración y métricas por corrida (no se versionan)
scripts/          un script por paso del pipeline (más abajo)
src/robo_energia/ código del proyecto (más abajo)
tests/            tests con pytest
```

Como en TP2, los notebooks se leen desde la raíz. El código que simula, entrena
y evalúa va en `src/robo_energia/`. [Plantilla de organización de TP2](docs/formato-tp2.md).

### `src/robo_energia/`

| Archivo | Qué tiene |
|---|---|
| [`pueblo.py`](src/robo_energia/pueblo.py) | El simulador: observaciones, recetas de robo, el pueblo y las políticas de referencia (azar, oráculo, regla fija) |
| [`historial.py`](src/robo_energia/historial.py) | Historial offline: el criterio actual, su generación y su lectura como dataset (con las transiciones contrafácticas de no inspeccionar) |
| [`ecd_uy.py`](src/robo_energia/ecd_uy.py) | Carga de los consumos mensuales de ECD-UY ya procesados |
| [`datos.py`](src/robo_energia/datos.py) | Transiciones a tensores, lotes y normalización de las features |
| [`redes.py`](src/robo_energia/redes.py) | Redes Deep Sets de las políticas y los valores (con la cabeza opcional de no inspeccionar) |
| [`metodos/iql.py`](src/robo_energia/metodos/iql.py) | IQL desde cero: V por expectil, dos Q y política por AWR |
| [`metodos/bc.py`](src/robo_energia/metodos/bc.py) | Behavioral cloning |
| [`metodos/dqn.py`](src/robo_energia/metodos/dqn.py) | DQN offline sin correcciones |
| [`metodos/clasificador.py`](src/robo_energia/metodos/clasificador.py) | Clasificador supervisado (logística y gradient boosting) con política top-k |
| [`metodos/comun.py`](src/robo_energia/metodos/comun.py) | Loop de entrenamiento y evaluación por episodios compartidos por los métodos |
| [`metodos/__init__.py`](src/robo_energia/metodos/__init__.py) | Creación de los métodos y sus checkpoints |
| [`evaluacion.py`](src/robo_energia/evaluacion.py) | Evaluación en vivo en los pueblos de validación o de test: referencias, episodios, resúmenes y registro de las casas elegidas |
| [`analisis.py`](src/robo_energia/analisis.py) | Lectura de corridas: tablas de resultados, diferencias pareadas, sobreestimación de Q (E2), recompensas y neto semanal |
| [`registro.py`](src/robo_energia/registro.py) | Configuración, semillas y registro de cada corrida en `runs/`; comparación bit a bit de corridas |
| [`juguete.py`](src/robo_energia/juguete.py) | Pueblo de juguete de 50 casas para validar los métodos |

### Pipeline de `scripts/`

Los scripts se corren desde la raíz con `PYTHONPATH=src`, en este orden (los detalles de cada uno
están más abajo; entrenar y evaluar se corre en la máquina con GPU, ver `docs/tanda-gpu.md`, no en una laptop):

| Paso | Script | Qué hace | Deja |
|---|---|---|---|
| 0 | [`descargar_ecd_uy.py`](scripts/descargar_ecd_uy.py) | Baja y consolida los consumos reales (solo si se usa ECD-UY) | `data/processed/ecd_uy/` |
| 1 | [`generar_historial.py`](scripts/generar_historial.py) | Genera el historial con el criterio actual (`e000`, `e005`, `e020`, ...) o lo calibra (`--calibrar`, `--calibrar-entrada`) o barre niveles de denuncias (`--barrido-denuncias`) | `data/processed/historial/` |
| 2 | [`entrenar_pueblo.py`](scripts/entrenar_pueblo.py) | Entrena y evalúa BC, DQN e IQL | `runs/<corrida>/` |
| 3 | [`entrenar_clasificador.py`](scripts/entrenar_clasificador.py) | Entrena y evalúa el clasificador con top-k | `outputs/results/clasificador_*.csv` |
| 4 | [`evaluar_reglas.py`](scripts/evaluar_reglas.py) | Evalúa azar, criterio, oráculo y las reglas a mano | `outputs/results/reglas_*.csv` y `referencias_*.csv` |
| 5 | [`analizar_resultados.py`](scripts/analizar_resultados.py) y [`analizar_comportamiento.py`](scripts/analizar_comportamiento.py) | Consolidan las corridas: tablas, figuras, diferencias pareadas y qué casas elige cada política | `outputs/results/`, `outputs/figures/` |
| 6 | [`preparar_notebooks.py`](scripts/preparar_notebooks.py) | Calcula los CSV que piden simulación o historiales (`p1_*`, `p2_*`, `p4_*`) | `outputs/results/p*.csv` |

Aparte, [`validar_juguete.py`](scripts/validar_juguete.py) prueba los tres métodos en el pueblo de juguete.

### Parámetros del pueblo de producción

Los de [`pueblo_produccion.yaml`](configs/pueblo_produccion.yaml) y [`historial_produccion.yaml`](configs/historial_produccion.yaml);
"supuesto" quiere decir que no hay dato y hay que confirmarlo, "calibrado" que lo fijó una regla escrita antes
de mirar (detalle en la [bitácora](docs/bitacora.md)).

| Parámetro | Valor | Origen | Dónde |
|---|---|---|---|
| Casas y transformadores | 2.000 = 100 × 20 | supuesto provisorio (#46) | `pueblo_produccion.yaml` |
| Visitas por semana | 3 | supuesto | `pueblo_produccion.yaml` |
| Prevalencia objetivo | 5 % | supuesto (#4) | `pueblo_produccion.yaml` |
| Intensidad media del robo | 0,35 del consumo base | supuesto (#4) | `fraccion_facturada` |
| Concentración de la intensidad | κ = 10 (Beta(3,5; 6,5)) | supuesto (#58) | `concentracion_intensidad` |
| Colgados (conexión directa) | 30 % | supuesto (#5, #58) | `fraccion_conexion_directa` |
| Pérdida técnica y ruido del balance | 7 % y 1 % | supuesto (#5) | `pueblo_produccion.yaml` |
| Variación mensual y estacionalidad | σ = 0,15 y 18 % | supuesto | `pueblo.py` |
| Historia de la casa | denuncias 4 y 12 semanas, tope de 1 año | diseño (#59) | `usar_historia_casa` |
| Denuncias | 0,5 por 1000 usuarios por semana (nivel *baja*) | supuesto, a confirmar en #46 | `prob_denuncia_*` |
| P(roba \| denuncia) y razón colgado:medidor | 1/3 y 10:1 | supuesto, a confirmar en #46 | `prob_denuncia_*` |
| Rango de aciertos del criterio | 13–25 % | dato publicado | `calibracion.rango` |
| Pesos del criterio: denuncia, antecedente, memoria, temperatura | 2, 1, 2, 0,05 | de #7, no calibrados; antecedente fijo por diseño | `historial_produccion.yaml` |
| Peso de la zona | 0,1 | calibrado (#7) | `historial_produccion.yaml` |
| Peso de la caída de consumo y del balance | 0,5 y 0,5 | calibrado (#58) | `historial_produccion.yaml` |
| Escala del balance | 200 kWh | supuesto (#58) | `escala_balance_kwh` |
| λ (entrada de ladrones) | 0,0007 por semana | calibrado (#57), re-chequeado en #58 | `tasa_entrada_ladrones` |
| μ (salida de ladrones) | 1/104 por semana | supuesto (#57) | `tasa_salida_ladrones` |
| Freno al hallado y retorno | 26 semanas y 0,5 | supuesto | `pueblo_produccion.yaml` |
| Vecinos | 3 hallazgos frenan 1 vecino 8 semanas | Rincke y Traxler (2011) | `pueblo_produccion.yaml` |
| Cobro retroactivo | 12 meses, 50 % | supuesto | `pueblo_produccion.yaml` |
| Tarifa y costo de visita | 150 ARS/kWh y 30.000 ARS | supuesto provisorio; deciden el umbral de no inspeccionar (#60) | `pueblo_produccion.yaml` |
| Penalidad por visita sin hallazgo | −0,1 | supuesto de diseño, umbral 1/11 (#60) | `pueblo.py` |

## Reparto

| Quién | Issues |
|---|---|
| Simulador | #4, #5, #6, #7 |
| IQL / BC / DQN en el juguete | #10, #11, #12, #13 |
| Datos, clasificador y evaluación | #2, #3, #8, #9, #14 |
| Joaquin (setup) | #1, con el contrato de interfaces acordado entre los tres el primer día |

Los issues de GitHub son la fuente de verdad del trabajo.

## Cómo trabajamos

- Una rama por issue (`feature/<n>-descripcion`). Corré `pytest` antes de integrar
  en `main`. CI corre la suite en los PRs y en cada push a `main`.
- **Toda corrida guarda config, semilla y commit** en `runs/<fecha>_<nombre>/`. Sin eso no
  podemos citarla en el informe.
- Callejones sin salida, bugs raros y decisiones van a `docs/bitacora.md` el mismo día.

## Instalación

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
python -m pytest -q
```

### Notebooks

Los cuatro notebooks recorren el proyecto en orden sin entrenar ni simular adentro. Cada celda lee los CSV
de `outputs/results/`, arma la tabla con pandas y la figura con matplotlib, y un texto antes de cada figura
dice qué mirar:

1. [`parte1_pueblo.ipynb`](parte1_pueblo.ipynb) — Consumos sintéticos vs ECD-UY, recetas de TDD2022, señales (denuncias y balance) y dinámica a 2 años.
2. [`parte2_historial.ipynb`](parte2_historial.ipynb) — Composición de visitas del criterio actual (`e000`/`e005`/`e020`), tasas por tipo y el hueco en "memoria alta sin antecedente".
3. [`parte3_resultados.ipynb`](parte3_resultados.ipynb) — Comparación E1 (`e005`), reglas a mano, efecto de ε (E4) y de τ/vecinos (E3), resultado económico, recompensa de entrenamiento (E6) y robustez con recetas de robo y consumos reales (E5, E7).
4. [`parte4_que_aprendio.ipynb`](parte4_que_aprendio.ipynb) — Qué casas elige cada política, sobreestimación de Q (E2) y el bucle de revisitas del clasificador y de `argmax Q`.

Las figuras se ven en el notebook. Solo dos se guardan en `outputs/figures/` porque las cita el informe:
`recetas_robo.png` (notebook 1) y `p4_comportamiento.png` (notebook 4).

Para ejecutarlos desde la raíz y dejar guardadas sus salidas (hace falta `python -m pip install jupyterlab`
en el mismo entorno):

```bash
for nb in parte1_pueblo.ipynb parte2_historial.ipynb parte3_resultados.ipynb parte4_que_aprendio.ipynb; do
  python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 "$nb"
done
```

Los CSV `p1_*`, `p2_*` y `p4_bucle_memoria.csv` salen de simular pueblos y recorrer historiales, y los arma
`scripts/preparar_notebooks.py` (paso 6 del pipeline). Solo hace falta volver a correrlo si cambian el
simulador o los historiales:

```bash
PYTHONPATH=src python scripts/preparar_notebooks.py
```

## Datos reales: ECD-UY

Desde la raíz, con el entorno del proyecto activado, corré la descarga y después
la consolidación:

```bash
PYTHONPATH=src python scripts/descargar_ecd_uy.py
PYTHONPATH=src python scripts/descargar_ecd_uy.py --consolidar
```

`--listar` muestra tamaño y MD5 por mes. `--meses 201901 201902` limita la
descarga a esos archivos y también obtiene `customers.csv` si falta. Podés
retomar la descarga con el mismo comando: los agregados existentes se saltean.
Reservá unos 2 GB de disco para el crudo más grande (1,38 GB) y los parquet. Se
transfieren unos 24,1 GB en total. A 100 Mbps son unos 32 minutos de transferencia
ideal, más el procesamiento. Calculá de una a varias horas según la conexión y
el equipo. El CSV se lee dentro del tar y el tar se borra al terminar bien.
Si el repo está en una carpeta sincronizada (Google Drive, Dropbox), mandá los
crudos afuera con `ECD_UY_CRUDOS=/ruta/local` para no subir gigas a la nube.

En `data/processed/ecd_uy/` quedan los `mensual_AAAAMM.parquet` de cada tar de
origen. Cada fila usa el mes de Montevideo, por lo que un mes local puede
aparecer en dos archivos. `--consolidar` reúne esos fragmentos sin usar la red y
genera `consumo_mensual.parquet`, `hogares.parquet` y `estadisticas.csv` para los
22 meses completos (enero de 2019 a octubre de 2020). Cada hogar de la muestra
tiene al menos el 95 % de las lecturas válidas esperadas en cada mes y consumo
medio positivo. La suma mensual excluye lecturas de más de 10 kWh por cuarto de
hora y valores negativos, vacíos o no finitos. El registro de `runs/` guarda la
configuración y los MD5 de los insumos.

Los datos tienen licencia CC BY 4.0.
[Chavat et al. (2022)](https://doi.org/10.1038/s41597-022-01122-x),
[colección de Figshare](https://figshare.com/collections/_/5428608).

## Métodos offline y pueblo de juguete

[`juguete.py`](src/robo_energia/juguete.py) es un pueblo de 50 casas con la
misma interfaz que el pueblo grande, donde la mejor política observable es
conocida: visitar casas con `senal` que todavía no se encontraron. El historial
lo genera un criterio que prioriza denuncias (que en el juguete no informan)
más una fracción ε al azar. Sirve para depurar los métodos antes de usarlos en
el pueblo.

Los métodos están en [`metodos/`](src/robo_energia/metodos/) y usan las redes
Deep Sets de [`redes.py`](src/robo_energia/redes.py):

- [`iql.py`](src/robo_energia/metodos/iql.py): IQL con V por expectil, dos Q
  con mínimo de las redes objetivo y política por AWR.
- [`bc.py`](src/robo_energia/metodos/bc.py): behavioral cloning.
- [`dqn.py`](src/robo_energia/metodos/dqn.py): DQN offline sin correcciones.

[`datos.py`](src/robo_energia/datos.py) apila una lista de `Transicion` en
tensores, muestrea lotes y normaliza las features;
[`comun.py`](src/robo_energia/metodos/comun.py) tiene el loop de entrenamiento y
la evaluación por episodios, y [`metodos/__init__.py`](src/robo_energia/metodos/__init__.py)
crea los métodos y guarda y carga sus checkpoints.

```bash
python scripts/validar_juguete.py --config configs/juguete.yaml
```

Entrena los tres métodos con 3 semillas, evalúa en 50 episodios de test y
guarda la corrida en `runs/` y la tabla en
[`outputs/results/juguete.csv`](outputs/results/juguete.csv).

En el pueblo grande (historial `e005`, #15):

```bash
python scripts/entrenar_pueblo.py --config configs/pueblo_e005.yaml
python scripts/entrenar_pueblo.py --pasos 1000 --semillas 0 --sin-copia   # prueba corta
```

Protocolo (#62): ajusta con 40 pueblos y evalúa en los 10 de validación por defecto. Se elige mirando la
validación y recién entonces se congela la config (`congelada: true`, commiteada y sin cambios). El test se
mira una sola vez, con esa config:

```bash
python scripts/entrenar_pueblo.py --config configs/<congelada>.yaml --split test
python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --split test   # solo corridas entrenadas con --split test
python scripts/analizar_resultados.py pareada runs/<corrida>               # contra criterio_e0 (criterio sin azar)
```

Una config congelada no se pisa desde la línea de comandos. Cada corrida registra el `entorno`
(versiones y dispositivo) y entrena en modo determinista de torch: el mismo resultado vale en la misma
máquina y con las mismas versiones, no entre hardware distinto.

Con `entrenamiento.truncar_final: true` (#59) el último paso de cada episodio no es terminal: la observación
siguiente es la foto final, sin marcas de visitadas y con todas las casas disponibles y una semana de visitas, y
`done = 0`, así IQL y DQN bootstrapean con ella (en producción la cooperativa sigue operando). Es una opción de
entrenamiento: sirve con cualquier historial, sin regenerarlo, y por defecto es `false` (terminal, como antes).
Para un historial de producción (14 features) el bloque `normalizacion` es el de `configs/prod_e005.yaml`:

```yaml
normalizacion:
  consumo_facturado_kwh: log_z
  consumo_facturado_promedio_transformador_kwh: log_z
  visitada_esta_semana: identidad
  denuncia_semana: identidad
  antecedente_positivo: identidad
  tasa_hallazgos_zona: z
  balance_transformador_kwh: z
  balance_disponible: identidad
  inspeccion_sin_hallazgo_reciente: identidad
  cambio_consumo_propio: log_z
  denuncias_4_semanas: identidad
  denuncias_12_semanas: identidad
  anios_desde_hallazgo: identidad
  inspecciones_previas: identidad
```

**Preparación para entrenar en producción (#61, #43).**
- `entrenamiento.cada_checkpoint: N` (null por defecto) guarda un corte cada N pasos en `checkpoints/`, sin
  cambiar el modelo final. Con `--split validacion` (el default) se evalúan todos los cortes en los mismos
  pueblos de validación y quedan `curva_validacion.csv` y `corte_validacion.csv`; la regla, fijada en
  `entrenamiento.corte`, elige por política el primer paso a `tolerancia` (0,5 puntos) o menos del máximo de la
  métrica (`aciertos_pct`). Los cortes se evalúan sin estimador de valor. En test `cada_checkpoint` tiene que ser
  null.
- Cada método puede traer su propio `pasos` (`metodos.<m>.pasos`): la config congelada para test lo usa para
  reentrenar hasta el corte elegido en validación (`congelada: true`, `cada_checkpoint: null`, sin `corte`).
- `entrenamiento.gamma_entre_semanas` y `gamma_dentro_semana` (null = el γ del historial) pisan el γ del último
  paso de cada semana y el de los demás (#43).
- Configs `configs/prod_*.yaml` (14 features, 100.000 pasos, 50.000 las de γ = 0; `dispositivo: cuda`) y lanzador
  `scripts/tanda.sh`; el paso a paso está en `docs/tanda-gpu.md`. `tanda.sh` también lanza las configs
  `clasificador_*` (en CPU, paso 11 del runbook).

**No inspeccionar con IQL (#60, parte 2).** `metodos.<m>.no_inspeccionar: true` (solo IQL) agrega la acción `n_casas` a
las redes y entrena con las transiciones contrafácticas de `DatasetHistorial(contrafacticas=True)`: cada transición real
trae su gemela `(s, no inspeccionar, r, s′)` con la misma `s`, `γ` y `done`, armada solo con el historial. Es exacta salvo,
con hallazgo en el último lugar de la semana, lo latente de la semana siguiente (denuncias de la semana siguiente, de esa casa y, por el
efecto vecinos y los frenos, de alguna otra; sacar el hallazgo cambia el contador de la zona y el consumo de `_rng_dinamica`: 0,024 % de las
gemelas en producción; sin `factura_mes_cerrado`, también la factura del mes que abre). La cabeza de no inspeccionar sale
del resumen del pueblo; V es el expectil de max(Q(s, a), Q(s, no)); `<m>_argmax_q_sin_revisita` es el umbral aprendido: salta
si Q(s, no) supera a la mejor casa. El corte de estas configs va por `recompensa_total` (simple) o
`recompensa_economica_total` (cobro), no por aciertos, que con saltos se inflan. Configs: `prod_e005_no_inspeccionar.yaml`
(simple, `iql` contra `iql_no`) y `prod_e005_no_inspeccionar_cobro.yaml` (`iql_cobro` contra `iql_cobro_no`). La
comparación pareada contra la regla del PR A y contra IQL sin la acción:
```bash
python scripts/analizar_resultados.py pareada runs/<prod_e005_no_inspeccionar> runs/<clasificador_umbral_prod_e005> \
  --corte --contra iql_argmax_q_sin_revisita --iql iql_no_argmax_q_sin_revisita \
  --salida outputs/results/no_inspeccionar_prod_e005_pareado
```

### Qué casas elige cada política

```bash
python scripts/analizar_comportamiento.py --corrida runs/<corrida_torch> --clasificador runs/<corrida_clf>
```

Vuelve a evaluar en vivo los checkpoints de la corrida, en los mismos pueblos del split de la corrida (validación por defecto) y con las mismas
semillas, y registra las features de cada casa elegida junto con la media de las casas disponibles en ese
paso, junto con la plata de esa visita. `--clasificador` agrega las dos variantes de probabilidad del GBM y
la logística por valor sin revisita; `--pueblos-test 2` sirve de prueba corta. Deja el detalle en la
corrida de Torch, una tabla y una figura con su nombre en `outputs/results/` y `outputs/figures/`, y
`neto_semanal_<corrida>.csv` con el resultado neto acumulado por semana.

Greedy contra muestreada (#44):

```bash
python scripts/analizar_comportamiento.py --corrida runs/<prod_e005> --corte --temperaturas 0.5 2
```

`--corte` evalúa el checkpoint de `corte_validacion.csv` de la muestreada de cada método (el de `<m>_greedy`
en DQN, que no tiene muestreada; el mismo para la greedy y para todas las T). `--temperaturas` suma la muestreada con softmax(logits / T), con el mismo rng que
T = 1, y escribe `temperaturas.csv` con la diferencia pareada contra T = 1. Siempre se escriben `soporte_criterio.csv` y
`quintiles.csv` (también publicados como `outputs/results/<tabla>_<corrida>.csv`), y `comportamiento.csv` suma
`prop_criterio`, `prop_criterio_e0` y `n_disponibles`. La política oficial es T = 1; las otras T son
sensibilidad y solo en validación.

### Clasificador supervisado con top-k (#9)

```bash
python scripts/generar_historial.py --config configs/historial.yaml
python scripts/entrenar_clasificador.py --config configs/clasificador_e005.yaml              # validación
python scripts/entrenar_clasificador.py --config configs/<congelada>.yaml --split test        # test, una vez
```

Si ya tenés un historial sin `cobro_kwh`, regeneralo con `--sobrescribir`. La
logística y el gradient boosting aprenden de las visitas registradas. Cada uno
ordena las casas por probabilidad de hallazgo (`prob`) o por kWh esperados de
cobro (`valor`). El resumen de validación (el split por defecto) queda en
`outputs/results/clasificador_e005_validacion.csv`; `clasificador_e005.csv` es el de test (hoy, el
resultado viejo sobre el test gastado).
La corrida guarda también `clasificacion.csv` con AUC y log-loss sobre las visitas
del historial y la precisión semanal top-3 en el simulador, en el split evaluado, y `empates.csv` con
qué tan seguido empatan los puntajes (los empates se sortean con semilla).
Usá `--historial data/processed/historial/e020` para cambiar de variante, o
`--semillas 0 --pueblos-test 1 --sin-copia` para una prueba corta. Cada modelo
se evalúa también `_sin_revisita`, que no vuelve a casas inspeccionadas sin
hallazgo en las últimas 26 semanas. En e005, la logística acierta 1,2 % sola y
27,2 % con esa regla (criterio 18,7, IQL muestreada 30,1).

**Soporte del criterio (#63).** IQL se queda en lo que el historial cubre y el clasificador ordena las 2000 casas.
Con un bloque `soporte` en la config, el clasificador también se queda cerca de lo que el criterio inspecciona,
según π, la propensión del criterio del manifiesto con ε = 0 (recalculada en vivo con lo que ve la política: con el
ε del historial π es casi binaria y las variantes b y c degeneran):
- `top_n`: solo las N casas disponibles de mayor π (los empates en la N-ésima entran);
- `umbral`: solo las de π ≥ umbral (si ninguna llega, la de π máxima);
- `alfa`: puntaje · π^α (α = 0 es el clasificador solo).

El bloque (`bases: [prob, valor]`, `top_n`, `umbral` con punto, p. ej. `1.0e-8`, y `alfa`) está en
`configs/clasificador_prod_{e000,e005,e020}.yaml`; sin él nada cambia. Las políticas se llaman
`clf_<tipo>_<base>_<top|umbral|alfa><valor>[_sin_revisita]` y, en validación, `soporte_validacion.csv` deja el valor
elegido por familia (mayor `aciertos_pct`; en empate, el primero de la grilla).

```bash
python scripts/entrenar_clasificador.py --config configs/clasificador_prod_e005.yaml
python scripts/analizar_resultados.py pareada runs/<prod_e005> runs/<clasificador_prod_e005> --corte --todos-los-clasificadores
```

`--corte` toma IQL en el corte elegido en validación y `--todos-los-clasificadores` incluye las variantes sin la
regla de no revisitar; la tabla pareada agrega el resultado neto.

Para BC, DQN e IQL, `python scripts/evaluar_soporte.py --corrida runs/<prod_e005> --corte --trabajos 3` evalúa
sin reentrenar en los mismos pueblos de validación. `--corte` evalúa cada modo (greedy, argmax_q) en el corte de
su política base sin revisita y, sin él,
se usan los modelos finales. La grilla se puede pisar con `--top-n`, `--umbral` y `--alfa` (solo para logits).
Deja `soporte_{metricas,resumen,validacion}.csv` en la corrida. Con `--copia` publica el resumen como
`outputs/results/soporte_<corrida>.csv`, junto con el detalle y la selección por familia.

Ensamble (#78): `python scripts/evaluar_ensamble.py --corrida-iql runs/<prod_e005> --corrida-gbm runs/<clasificador_prod_e005> --copia`
promedia con peso 0,5 los rangos de IQL (`argmax_q`) y del GBM (`prob`) y lo compara pareado contra cada motor y `criterio_e0`, sin reentrenar.

En test, la config congelada lleva un solo valor por tipo (el elegido en validación; con más de uno, el script corta).
Si los ganadores difieren entre modelos o bases, se arma una congelada por modelo o por base, y en test se reporta
solo la fila de cada familia que figura en `soporte_validacion.csv`. Ojo con los empates de `top_n`: en las primeras
semanas el criterio con ε = 0 empata en muchas casas y `top_n` deja más de N casas en ≈ 8 % de los pasos (hasta
2000); en esos pasos la variante actúa como el clasificador solo.

**No inspeccionar (#60).** La acción `n_casas` (el índice que sigue a la última casa) deja el lugar de la semana sin
usar: no cambia el registro de las casas ni sortea nada, la recompensa es 0 más la pérdida imputada (no se paga la visita).
`visitas` sigue contando los lugares (156 por año) e `inspecciones` las que revisaron una casa; `aciertos_pct` es hallazgos
por inspección y el costo de visitas se cobra por inspección. Ningún criterio ni modelo existente la usa: solo la regla de
umbral. Con un bloque `no_inspeccionar` en la config (`configs/clasificador_umbral_prod_e005.yaml`), la política
`<base>_sin_revisita` elige la casa como siempre y la inspecciona solo si su puntaje calibrado llega al umbral. La
calibración (Platt para `prob`, recta para `valor`) se ajusta en vivo en los pueblos de ajuste y el umbral se elige en
validación (nada mira test). Los umbrales teóricos son **SUPUESTOS** a confirmar con la cooperativa (#46): 1/11 para la
recompensa simple (por la penalidad de −0,1) y `costo_visita / tarifa_kwh` = 30.000 / 150 = 200 kWh para el cobro (por el
costo de visita y la tarifa provisorios; si la cuadrilla se paga igual cuando no sale, el costo evitable es casi 0).

```bash
python scripts/entrenar_clasificador.py --config configs/clasificador_umbral_prod_e005.yaml   # en la VM, no en la Mac
python scripts/analizar_resultados.py pareada runs/<clasificador_umbral_prod_e005> --contra clf_logistica_prob_sin_revisita
```

Deja `calibracion_umbral.csv` (por decil: puntaje crudo, calibrado y real), `curva_umbral.csv` (inspecciones, hallazgos y
neto según el umbral) y `umbral_validacion.csv` (umbral elegido por familia, con la sensibilidad al costo por visita y las
diferencias pareadas contra la base y contra `criterio_e0`). Las políticas se llaman
`clf_<tipo>_<base>_u<umbral>_sin_revisita`. En test, cada lista de umbrales lleva un solo valor; si validación elige umbral 0 (probable en `prob`), esa base se saca
de `bases` en la config congelada, porque la base sin umbral ya se evalúa sola. En las filas `neto_costo_<c>` de
`umbral_validacion.csv`, el neto, cobro − costo y sus diferencias pareadas están calculados al costo `c` (`neto_a_costo_media`).
Ojo: `aciertos_pct_media` queda NaN para toda la política si en un solo episodio no hubo ninguna inspección; la curva usa el
cociente de `hallazgos_media` e `inspecciones_media` y la pareada descarta los NaN.

## Reglas escritas a mano

¿Alcanza con una regla que mire lo mismo que IQL? `scripts/evaluar_reglas.py` evalúa el criterio
actual sin exploración y tres reglas de puntaje con pesos fijados antes de correr (más peso a
reincidentes, factura baja frente al transformador, balance del transformador) en los 10 pueblos
de test del historial:

```bash
PYTHONPATH=src python scripts/generar_historial.py --config configs/historial.yaml --variantes e000 e005 e020
PYTHONPATH=src python scripts/evaluar_reglas.py --historial data/processed/historial/e005
```

Copia el resumen a `outputs/results/reglas_<variante>_validacion.csv` (con `--split test`, sin sufijo). Con `--solo-referencias` evalúa solo azar,
criterio y oráculo y deja `outputs/results/referencias_<variante>.csv`. Ninguna regla supera al criterio sin
exploración (20,2 %); IQL muestreada acierta 30,1 %.

## Contrato y registro de corridas

El ambiente devuelve una observación con una fila por casa, una máscara de casas
disponibles y las visitas restantes de la semana. Cada llamada a `step(casa)`
devuelve también la recompensa, el descuento del paso, el indicador de fin y un
diccionario de diagnóstico. `step(n_casas)` es la acción de no inspeccionar (#60): consume el lugar sin tocar nada más. La política recibe únicamente la observación. El
contrato completo y los campos de una transición offline están en
[`pueblo.py`](src/robo_energia/pueblo.py).

Desde la raíz del repo, `crear_corrida` guarda los parámetros, la semilla, el
commit y si había cambios locales en `runs/<fecha>_<nombre>/config.yaml`.
`guardar_metricas` escribe `metricas.csv` en esa misma carpeta. Las funciones
para leer la configuración YAML y fijar las semillas están en
[`registro.py`](src/robo_energia/registro.py).
