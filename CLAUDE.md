# Reglas del repo

Valen para las tres personas del grupo y para el asistente de código de cada una. Los issues de GitHub son la
fuente de verdad del trabajo: qué se hace, quién lo está haciendo y qué salió. Lo más importante de este
archivo es la sección 1. Ante la duda, preguntar en el issue antes de tocar algo.

## 1. Coordinación: no pisarnos

**Antes de empezar cualquier tarea** (código, corrida, análisis o doc), en este orden:

1. **Mirar qué está en curso.**
   ```sh
   gh issue list --label en-curso      # lo que alguien tiene tomado ahora
   gh pr list                          # PRs abiertos
   git fetch && git log --oneline origin/main -15
   gh issue view <n> --comments        # el issue que vas a tocar, con los últimos comentarios
   ```
2. **Si no hay issue, crearlo.** Tiene que decir qué se hace y un "Terminado cuando" verificable. Una tarea, un
   issue: si crece, se parte.
3. **Si alguien ya lo tiene tomado, no arrancar.** Está tomado si tiene la etiqueta `en-curso` o si el último aviso
   "En curso" no tiene un "Liberado" o un cierre después. Preguntar en el issue o a la persona. Si el aviso lleva más
   de 2 días sin actividad, también preguntar en el issue antes de tomarlo: nunca tomarlo en silencio.
4. **Tomarlo antes de escribir una línea o lanzar una corrida:** comentar el aviso y poner la etiqueta.
   ```sh
   gh issue comment <n> --body-file aviso.md
   gh issue edit <n> --add-label en-curso
   ```
   Formato del aviso:
   ```
   **En curso** · <persona> · <AAAA-MM-DD>
   - Qué: <qué parte del issue tomo>
   - Dónde: rama `feature/<n>-...` | directo a main | VM `tpf-gpu-2` (`~/robo2`, tmux `cola5`) | PC propia
   - Toca: <archivos o carpetas principales>
   - Estimado: <cuándo termina o la próxima actualización>
   ```
5. **Mientras se trabaja:** si cambia el alcance, los archivos que se tocan o se lanza una corrida larga (dónde
   corre y cuándo termina), comentarlo en el issue. Si una tarea toca algo de otro issue tomado, avisar en ese issue.
6. **Al terminar:** comentario de cierre (ver sección 7), sacar la etiqueta y cerrar el issue si se cumple el
   "Terminado cuando". **Si se deja a medias:** comentario "**Liberado**" con el estado y lo que falta, y sacar
   la etiqueta.

Para el asistente de código: al arrancar una sesión, correr el paso 1 y decirle a la persona qué está tomado y por
quién antes de proponer trabajo. No tomar un issue de otro aunque parezca abandonado: preguntar.

**Archivos que tocamos todos** (alto riesgo de conflicto): `docs/bitacora.md`, `README.md`, `configs/prod_*.yaml`
(hay un test que las cuenta) y `scripts/tanda.sh`. Para la bitácora: secciones nuevas siempre **al final**, nunca
reescribir secciones de otros (una corrección va como errata o sección nueva) y `git pull --rebase` justo antes de
commitear.

**Recursos compartidos.** La VM con GPU del proyecto GCP `tpf-robo-energia-rl` no existe entre corridas: queda solo
el snapshot `tpf-gpu-2-20261218` (Ubuntu, driver NVIDIA, `~/venv` con torch para CUDA, `~/robo` y `~/robo2`), que cuesta
≈ USD 1 por mes. El crédito es limitado: la VM prendida cuesta ≈ USD 0,85 por hora y su disco, ≈ USD 10 por mes
(precios de lista). El proyecto es de una cuenta personal de Martin y hoy nadie más tiene acceso: para usarla, pedirle
acceso o que la cree. Anunciarlo en el issue y crearla desde el snapshot en una zona con L4 libre (la cuota es una sola L4):
```sh
gcloud compute instances create tpf-gpu-2 --project tpf-robo-energia-rl --zone us-central1-b \
  --machine-type g2-standard-8 --maintenance-policy TERMINATE --metadata install-nvidia-driver=True \
  --create-disk=boot=yes,source-snapshot=tpf-gpu-2-20261218,size=100,type=pd-balanced,auto-delete=yes
```
Los clones de la VM pueden estar atrasados: `git pull` antes de lanzar. No lanzar nada en un árbol de la VM donde corre
otra cosa. Al terminar: bajar las corridas, sacar un snapshot nuevo, borrar la VM y su disco (no dejarla parada: el
disco se cobra igual) y avisarlo en el issue. Los assignees de cada issue los maneja cada persona: no cambiar los de otros.

## 2. Git

- **Código:** rama por issue (`feature/<n>-descripcion`) y PR con la plantilla; CI corre `pytest`. **Bitácora,
  tablas de resultados y configs sin código** pueden ir directo a `main`.
- Antes de pushear: `git pull --rebase` y `python -m pytest -q` en verde.
- Commits atómicos en castellano, un cambio lógico cada uno, con el issue al final: `Cortes de validación (#62)`.
  Sin líneas `Co-Authored-By` ni menciones a asistentes en commits, PRs, issues ni docs.
- Nunca force-push a `main`. Nunca commitear secretos, `.env`, credenciales ni `data/` o `runs/` (no se versionan).

## 3. Protocolo experimental (#62)

- Splits: ajuste 1000–1039, validación 1040–1049, test 910000+ (historiales de producción). Todo lo que se elige
  (pasos, β, τ, soporte, umbral, regla sin revisita) **se elige en validación**.
- Corte: el primer checkpoint a ≤ 0,5 puntos del máximo de la curva de validación (`corte` en la config).
- **Test se mira una sola vez por config**, congelada (`congelada: true`, commiteada; `--split test` lo exige) y con
  un **pre-registro en la bitácora antes de correr**: qué política, qué comparaciones y qué cuenta como confirmado.
  Nada que salga de test se usa para elegir otra cosa.
- Comparador principal: `criterio_e0` (el criterio sin azar, lo que hace una cooperativa). Se reportan diferencias
  pareadas por pueblo con IC95 (t de 9 gl sobre 10 pueblos, semillas promediadas dentro de cada pueblo). Una
  diferencia está confirmada solo si su IC95 no cruza el cero, y solo si estaba pre-registrada.

## 4. Corridas y reproducibilidad

- Cada corrida queda en `runs/<fecha>_<nombre>/` con config, semilla, commit y si el árbol estaba sucio. Correr con
  el árbol limpio: `scripts/tanda.sh` lo exige y un archivo sin trackear también lo ensucia.
- **No hacer `pull` ni editar `src/` en un árbol con una corrida en marcha**: usar `git worktree add` o un clon aparte.
- Comparar corridas de la misma máquina: los resultados cambian entre la Mac y la VM (scikit-learn 1.10 contra 1.9.1)
  e IQL en GPU no es bit a bit entre máquinas (#64). Las corridas largas van con `tmux` y se anuncian en el issue.
- Resúmenes en `outputs/results/` (test: `<nombre>.csv`; validación: `<nombre>_validacion.csv`) y figuras en
  `outputs/figures/`. Si una tabla sale de un cálculo hecho a mano, la bitácora dice cómo se calculó.

## 5. Bitácora (`docs/bitacora.md`)

Una sección por resultado o decisión, el mismo día, con título `### AAAA-MM-DD — Qué pasó (#n)`. Lleva qué se corrió
(config, corrida, commit, duración), la tabla, una lectura corta y los riesgos o desvíos del issue. Números con coma
decimal. Los callejones sin salida también van.

## 6. Código

- Python 3.12: `python3.12 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt -e .`
- Tests: `python -m pytest -q` (≈ 1 min). Todo lo nuevo lleva tests. Los scripts se corren desde la raíz.
- El código va en `src/robo_energia/`, un script por paso en `scripts/`, las configs en `configs/` (YAML). Nombres y
  comentarios en castellano.
- Antes de escribir algo, buscar si ya existe: `evaluacion.py` (`diferencia_pareada`, `media_por_pueblo`),
  `analisis.py`, `registro.py`.

## 7. Cerrar un issue

Comentario de cierre con: qué se hizo; los resultados con su IC; dónde están (sección de la bitácora, CSV, corridas);
los desvíos respecto del issue y lo que quedó afuera. Revisar el "Terminado cuando" punto por punto antes de cerrar.
