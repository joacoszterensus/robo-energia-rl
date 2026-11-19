# Formato de entrega para un trabajo práctico de RL

## Instrucción para copiar en otro proyecto

Organizá el TP como el TP2 de Reinforcement Learning. Dejá los notebooks numerados en la raíz, en el orden en que se leen y ejecutan. Poné el código reutilizable en `src/`. Cada notebook importa esas funciones, corre el experimento, muestra los resultados y explica qué significan. Guardá las salidas por tipo en `outputs/`. El `README.md` tiene que permitir que otra persona instale las dependencias, sepa qué notebook abrir primero y encuentre el código y los resultados de cada parte.

## Estructura de referencia

```text
mi_tp/
├── README.md
├── requirements.txt
├── parte1_<tema>.ipynb
├── parte2_<tema>.ipynb
├── parte3_comparacion.ipynb
├── src/
│   ├── __init__.py
│   ├── envs.py           # Ambientes, observaciones y recompensas
│   ├── <metodo>.py       # Un módulo por agente o algoritmo
│   ├── training.py       # Entrenamiento y corridas con varias semillas
│   ├── evaluation.py     # Evaluación con la política congelada
│   ├── figures.py        # Funciones para graficar y guardar figuras
│   ├── video.py          # Grabación de episodios, cuando corresponde
│   └── utils.py          # Guardar y cargar resultados
└── outputs/
    ├── results/          # Historiales, métricas o tablas
    ├── figures/          # Gráficos que se muestran en los notebooks
    ├── videos/           # Episodios grabados
    ├── models/           # Pesos y archivos de exportación, por ambiente
    └── runs/             # Logs de entrenamiento, por corrida y semilla
```

Usá los módulos y carpetas que necesite la consigna. En TP2, por ejemplo, hay un `competencia.py` porque MountainCar pide evaluar y exportar la política. Si una parte tiene dos ambientes, podés darles dos notebooks con el mismo número de parte.

## Cómo escribir cada notebook

1. **Pregunta.** Abrí con un título y un párrafo que diga qué querés averiguar, en qué ambiente y contra qué referencia vas a comparar.
2. **Configuración.** Mostrá los parámetros, las semillas y la métrica que permiten interpretar la corrida. Si la parte depende de un archivo anterior, indicá qué notebook lo genera.
3. **Ejecución.** Usá celdas cortas que llamen a las funciones de `src/`. Dejá allí los bucles de entrenamiento, la evaluación y el armado de las figuras.
4. **Evidencia.** Mostrá la tabla, curva o episodio que responde la pregunta. Identificá los ejes, las unidades y qué representa cada banda. Para porcentajes, incluí el numerador y el denominador.
5. **Lectura.** Después de cada resultado importante, escribí qué observaste con números, cómo se compara con la referencia y qué supuesto limita la conclusión. Cuando la consigna pida una bitácora, registrá el cambio, el motivo y el resultado.
6. **Reproducción.** Ejecutá el notebook de arriba abajo desde un kernel nuevo. Guardalo con las salidas visibles y con rutas relativas a la raíz del proyecto.

En TP2, `parte3_comparacion.ipynb` carga las corridas de DQN guardadas por la parte 2. Así el lector puede comparar DQN con REINFORCE sin volver a entrenar DQN.

## Esqueleto del README

```markdown
# <Nombre del TP>

<Problema, ambiente y métodos que se comparan, en dos o tres líneas.>

## Notebooks

1. `parte1_<tema>.ipynb` — <pregunta y resultado que produce>.
2. `parte2_<tema>.ipynb` — <experimento y archivo que guarda>.
3. `parte3_comparacion.ipynb` — <qué resultados carga y qué compara>.

## Código (`src/`)

- `<archivo>.py` — <qué implementa>.

## Salidas (`outputs/`)

- `results/<archivo>` — <qué contiene y qué notebook lo genera>.
- `figures/<archivo>` — <qué muestra>.

## Entorno

Python <versión>. Creá un entorno virtual e instalá las dependencias con
`python -m pip install -r requirements.txt`. Abrí el primer notebook desde la raíz.
```

## Cómo se aplica a TPFINAL

El proyecto de robo de energía conserva este orden con su paquete `src/robo_energia/`. Los notebooks están en la raíz y las tablas y figuras de entrega van en `outputs/results/` y `outputs/figures/`. Las configuraciones viven en `configs/`. Cada corrida deja su configuración, semilla, commit y métricas en `runs/` en la raíz. Las decisiones experimentales van en `docs/bitacora.md` y las pruebas automatizadas en `tests/`.
