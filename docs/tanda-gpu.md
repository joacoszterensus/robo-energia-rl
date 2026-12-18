# Tanda de entrenamiento en la PC de escritorio (GPU NVIDIA)

Runbook para correr la tanda de producción (#61, #43) en la PC de escritorio con Windows y GPU NVIDIA. El camino
principal es **WSL2 con Ubuntu**: `scripts/tanda.sh`, `tmux` y `rsync` funcionan sin cambios y CUDA anda dentro
de WSL2 con el driver de NVIDIA de Windows (no se instala CUDA dentro de Ubuntu). Al final hay una nota corta
para Windows nativo.

Variables que usa el doc (reemplazarlas por los valores reales): `MAC=usuario@ip-de-la-mac`,
`ESCRITORIO=usuario@ip-del-escritorio`. En el escritorio (Ubuntu) el repo está en `REPO=~/TPF_RL`; en los comandos
que se corren desde la Mac, como `rsync`, usar `REPO=TPF_RL` (rsync lo toma relativo al home remoto) o
`REPO='~/TPF_RL'` con comillas simples: sin ellas, la Mac expande `~` a su propio home.

## Estimación de horas

Sale de ≈ 40 ms por paso para IQL y ≈ 20 ms por paso para BC y DQN, en una GPU tipo RTX 3060 a 4070 con 3 procesos
(rango razonable ×0,7 a ×1,5). El paso 6 la reemplaza por lo medido.

| Config | Horas |
|---|---:|
| `prod_e005` | ≈ 7 |
| `prod_e000` | ≈ 5,2 |
| `prod_e020` | ≈ 5,2 |
| `prod_e005_gamma0` | ≈ 3,5 |
| `prod_e005_gamma0_semana` | ≈ 1,9 |
| **Total** | **≈ 23 (rango 16 a 34)** |
| `prod_e005_tasa_objetivo_fino` (opcional, 20.000 pasos) | ≈ 2 |
| Clasificador con soporte, las tres en paralelo (#63), después de la tanda | ≈ 2 (CPU) |

## 0. Requisitos

- GPU NVIDIA con un driver reciente de Windows. Dentro de Ubuntu **no** se instala ningún driver.
- Espacio: unos cientos de MB para los historiales y los checkpoints.
- RAM: ≈ 1,5 GB por proceso (fotos 40 × 105 × 2000 × 14 × 4 B ≈ 470 MB más el contexto de CUDA); con
  `TRABAJOS=3`, ≈ 6 GB. VRAM: menos de 2 GB por proceso.
- Python 3.11 (o 3.12), `git` y `tmux` dentro de Ubuntu.

## 1. Instalar WSL2 con Ubuntu

1. En PowerShell **como administrador**: `wsl --install -d Ubuntu`, y reiniciar Windows.
2. Abrir "Ubuntu" desde el menú de inicio, crear usuario y contraseña.
3. Dentro de Ubuntu: `nvidia-smi`. Tiene que mostrar la placa y la versión de CUDA que soporta el driver. Si
   falla, actualizar el driver de NVIDIA en Windows y ejecutar `wsl --shutdown` en PowerShell.
4. Paquetes: `sudo apt update && sudo apt install -y git gh tmux zip unzip python3-venv python3-pip`. Revisar
   `python3 --version`: tiene que ser 3.11 o 3.12 (Ubuntu 24.04 trae 3.12). Si es otra, instalar 3.11 con el PPA
   deadsnakes (`sudo add-apt-repository ppa:deadsnakes/ppa`, `sudo apt install python3.11 python3.11-venv`) y usar
   `python3.11` en el paso 3.
5. Límite de memoria de WSL: por defecto WSL2 usa como máximo la mitad de la RAM de Windows. Con `TRABAJOS=3`
   hacen falta ≈ 6 GB (más con más trabajos). Crear `%UserProfile%\.wslconfig` en Windows con

   ```ini
   [wsl2]
   memory=16GB
   networkingMode=mirrored
   ```

   y aplicar con `wsl --update` y `wsl --shutdown` en PowerShell. `networkingMode=mirrored` hace que WSL comparta la
   IP de Windows, que sirve para entrar por SSH a Ubuntu (paso 4, opción A).

## 2. Clonar el repo en el filesystem de Linux

Clonar dentro de `~/` y **no** en `/mnt/c`: ese camino atraviesa Windows y es mucho más lento para leer y escribir
los `.npz` y los checkpoints.

```bash
gh auth login        # el repo es privado: cuenta joacoszterensus (o una clave SSH)
git clone https://github.com/joacoszterensus/robo-energia-rl.git $REPO
cd $REPO
git checkout feature/61-preparar-entrenamiento   # o main, si ya está mergeado
```

## 3. Entorno con torch y CUDA

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "torch>=2.3"            # antes que el resto: requirements.txt solo dice torch>=2.3
pip install -r requirements.txt -e .
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Tiene que decir `True` y el nombre de la placa. El `torch` de PyPI para Linux ya trae CUDA 12. Si la GPU es muy
nueva (serie RTX 50) o el driver es viejo, instalar torch con el índice de PyTorch que corresponda a lo que
muestra `nvidia-smi`, por ejemplo `pip install torch --index-url https://download.pytorch.org/whl/cu128` (o
`cu124`, `cu126`; la tabla está en pytorch.org). Después:

```bash
python -m pytest -q --ignore=tests/test_ecd_uy.py
```

Acá `pyarrow` se instala con `requirements.txt`, así que esos tests tienen que pasar (en la Mac fallan 5 por falta de `pyarrow`).

## 4. Copiar desde la Mac lo que no está en git (solo si hace falta)

**No hace falta para la tanda**: los historiales de producción se generan en el escritorio (paso 5). Solo sirve
para reproducir el informe y para `--reevaluar` corridas viejas:

- `runs/` (≈ 50 MB);
- `data/processed/historial/` (≈ 61 MB): los historiales viejos `e000`, `e005`, `e020` y `e005_sin_vecinos`.

Opción A, por red (hace falta `sudo apt install openssh-server` y `sudo service ssh start` en Ubuntu, y que la
PC sea alcanzable por la IP; con `networkingMode=mirrored` (paso 1) el puerto 22 de Ubuntu es el de la IP de
Windows, y puede hacer falta abrirlo en el firewall de Windows). Desde la Mac:

```bash
rsync -av runs/ $ESCRITORIO:$REPO/runs/
rsync -av data/processed/historial/ $ESCRITORIO:$REPO/data/processed/historial/
```

Opción B, más simple: en la Mac, `zip -r copia.zip runs data/processed/historial`; pasar el zip por pendrive o
carpeta compartida a una carpeta de Windows y, en Ubuntu:

```bash
cd $REPO
unzip /mnt/c/<carpeta-donde-quedo>/copia.zip
```

## 5. Generar los historiales de producción

```bash
PYTHONPATH=src python scripts/generar_historial.py --config configs/historial_produccion.yaml --procesos 8
```

- Genera `prod_e005`, `prod_e000` y `prod_e020`, en minutos y en CPU.
- Verificar que imprime aciertos del criterio en rango (≈ 19 % en `prod_e005`) y que `git status` sigue limpio
  (`data/` está ignorado).
- Anotar en la bitácora la corrida `runs/<fecha>_historial_prod_*`.

## 6. Medir la velocidad y verificar el bit a bit en GPU (#64)

Dos corridas cortas iguales:

```bash
export PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8
for r in a b; do
  python scripts/entrenar_pueblo.py --config configs/prod_e005.yaml --pasos 500 --semillas 0 \
    --pueblos-test 2 --sin-copia --raiz-runs runs/verificacion_$r || exit 1
done
python scripts/analizar_resultados.py iguales runs/verificacion_a/* runs/verificacion_b/*
```

- Tiene que decir "Bit a bit iguales". Si no, anotar en la bitácora qué difiere y **no** lanzar la tanda hasta
  entenderlo (por ejemplo, una operación de CUDA no determinista que torch no avisa).
- El tiempo por paso sale de `[iql s0] listo: X ms por paso` y de la columna `seg_por_paso` de
  `runs/verificacion_a/*/entrenamiento.csv`. Estimación de horas: pasos × `seg_por_paso` por modelo, dividido por
  los procesos en paralelo. Con `--semillas 0` corren 3 tareas en paralelo (BC, DQN e IQL, `trabajos: 3`); con las 3 semillas de la tanda serían 9 tareas en tandas de 3 y la GPU se reparte igual, así que la medición puede ser algo optimista.
- Opcional: la misma corrida con `--dispositivo cpu`; se espera que difiera de la de GPU, solo se anota.
- Borrar `runs/verificacion_*` después.

## 7. Que la PC no se duerma ni se reinicie

- En Configuración de Windows, Sistema > Inicio/apagado y batería (Energía): **suspensión en "Nunca"** mientras
  corre la tanda (con la pantalla se puede apagar).
- **Pausar Windows Update** (Configuración > Windows Update > Pausar actualizaciones) para que no reinicie la PC.
- Si igual se reinicia: abrir Ubuntu otra vez y volver a correr el mismo comando de `tanda.sh` (paso 8); retoma.
- WSL se apaga solo cuando no queda ninguna terminal abierta: dejar la ventana de Ubuntu abierta, o usar `tmux`
  dentro de una terminal abierta (cerrar la ventana de la terminal apaga WSL aunque `tmux` esté corriendo).
- Memoria de WSL: ver `.wslconfig` en el paso 1.

## 8. Lanzar la tanda en segundo plano

```bash
cd $REPO
tmux new -s tanda
source .venv/bin/activate
mkdir -p runs/tanda
bash scripts/tanda.sh 2>&1 | tee -a runs/tanda/tanda.log
```

- `tanda.sh` exige que `git status` esté limpio (si no, las corridas quedan marcadas `dirty`).
- Desconectar con `Ctrl-b d` (sin cerrar la ventana de Ubuntu); volver con `tmux attach -t tanda`.
- Sin `tmux`: `nohup bash scripts/tanda.sh > runs/tanda/tanda.log 2>&1 &`.
- Seguimiento:
  - `tail -f runs/tanda/<config>.log`: cada 500 pasos aparecen `q_medio`, `v_medio`, `frac_peso_recortado`, etc.;
  - `nvidia-smi` (en Ubuntu) y `ls runs/tanda/*.hecho`.
- **Reanudar si se corta** (luz, reinicio): `cd $REPO && source .venv/bin/activate && bash scripts/tanda.sh`.
  Saltea las configs con `.hecho`. Borrar la carpeta a medias de la config cortada: es la que no tiene
  `corte_validacion.csv`. Si una config falla, la tanda se corta: arreglar el problema y volver a lanzar el mismo
  comando.
- Si se cortó solo la evaluación (hay `modelos/` completos pero no `corte_validacion.csv`):
  `python scripts/entrenar_pueblo.py --reevaluar runs/<corrida> --sin-copia`; esto también rehace la curva de
  validación. Después, `echo runs/<corrida> > runs/tanda/<nombre>.hecho` a mano.
- La opcional se lanza aparte: `bash scripts/tanda.sh configs/prod_e005_tasa_objetivo_fino.yaml`.

## 9. Traer los resultados a la Mac

Desde la Mac (si no anda la red, copiar `runs/` con un zip como en el paso 4):

```bash
rsync -av $ESCRITORIO:$REPO/runs/ runs/
for hecho in runs/tanda/*.hecho; do
  nombre=$(basename "$hecho" .hecho)
  corrida=runs/$(basename "$(cat "$hecho")")
  case "$nombre" in
    clasificador_*)
      cp "$corrida/resumen.csv" "outputs/results/${nombre}_validacion.csv"
      cp "$corrida/soporte_validacion.csv" "outputs/results/${nombre}_soporte_validacion.csv" ;;
    *)
      cp "$corrida/resumen.csv" "outputs/results/${nombre}_validacion.csv"
      cp "$corrida/curva_validacion.csv" "outputs/results/${nombre}_curva_validacion.csv"
      cp "$corrida/corte_validacion.csv" "outputs/results/${nombre}_corte_validacion.csv" ;;
  esac
done
```

`.hecho` tiene la ruta absoluta del escritorio; por eso se usa el `basename`. Commitear los CSV desde la Mac, con
la corrida y el commit de la tanda en la bitácora (entrada "Qué se eligió en validación").

## 10. Después: test, fuera de esta tanda

- Escribir la config congelada (README, protocolo de #62: `congelada: true`, `cada_checkpoint: null`,
  `metodos.<m>.pasos` con el paso elegido, `pasos` igual al máximo de los elegidos y sin `corte`) y commitearla.
- `tanda.sh` no pasa `--split test`; correr a mano, en la misma máquina:
  `python scripts/entrenar_pueblo.py --config configs/<congelada>.yaml --split test --trabajos 3 --sin-copia`.
  Con `--sin-copia` no se escribe en `outputs/results/` (así dos congeladas seguidas no dejan el árbol sucio);
  copiar `resumen.csv` a mano. Usar el mismo entorno y la misma versión de torch que en validación.
- Verificar que el modelo de test es igual al checkpoint elegido de validación:

  ```python
  import torch
  from robo_energia import registro

  corte = torch.load("runs/<validacion>/checkpoints/iql_s0_p035000.pt", weights_only=True)
  final = torch.load("runs/<test>/modelos/iql_s0.pt", weights_only=True)
  print(registro.estructuras_iguales(corte["estado"], final["estado"]))
  ```

  (El paso del checkpoint lleva 6 dígitos: `p035000` es el paso 35.000.) Tiene que imprimir `True`. Repetirlo para cada método y semilla en un bucle `for`.

## 11. Clasificador con soporte (#63), después de la tanda

1. Esperar a que la tanda termine ("Tanda completa." en `runs/tanda/tanda.log`, 5 archivos `.hecho`). **No hacer
   `git pull` mientras corre `tanda.sh`**: bash lee el script a medida que lo ejecuta y cambiarlo puede romper la tanda.
2. `cd $REPO && source .venv/bin/activate && git pull` (trae #63; `git status` limpio).
3. En `tmux`, las tres configs en paralelo:

   ```bash
   for v in prod_e000 prod_e005 prod_e020; do
     bash scripts/tanda.sh configs/clasificador_$v.yaml > runs/tanda/tanda_clasificador_$v.log 2>&1 &
   done
   wait
   ```

   Usan CPU (3 procesos × 2 hilos); la GPU no se usa. Seguimiento: `tail -f runs/tanda/clasificador_prod_e005.log`
   ("Evaluado logistica_s0.joblib", ...). Si se corta: borrar la carpeta a medias (la que no tiene `resumen.csv`) y
   volver a lanzar la misma línea (saltea las que tienen `.hecho`).
4. Tiempo esperado: ≈ 2 h en total (rango 1,5 a 3 h). Si hay apuro, `soporte.bases: [prob]` en las tres configs
   (commit aparte) lo baja a ≈ 50 min.
5. Traer los resultados con el paso 9 (el `case` ya distingue las corridas de clasificador) y, en la Mac, la
   comparación pareada contra IQL (solo lee CSV, segundos):

   ```bash
   for v in prod_e000 prod_e005 prod_e020; do
     iql=runs/$(basename "$(cat runs/tanda/$v.hecho)")
     clf=runs/$(basename "$(cat runs/tanda/clasificador_$v.hecho)")
     for rival in iql_muestreada iql_muestreada_sin_revisita; do
       python scripts/analizar_resultados.py pareada "$iql" "$clf" --corte --todos-los-clasificadores \
         --iql "$rival" --salida "outputs/results/soporte_${v}_vs_${rival}"
     done
   done
   ```

   Cada salida deja `<salida>.csv` y `.md` (todas las políticas contra `criterio_e0`) y
   `<salida>_iql_vs_clasificadores.csv` (IQL menos cada variante: aciertos, infractores distintos y resultado neto,
   IC95 pareado sobre los 10 pueblos de validación). La fila que va a la bitácora es la del valor elegido en
   `*_soporte_validacion.csv`.
6. Para test: la congelada lleva un solo valor por tipo de soporte (el script corta si hay más). Si los ganadores
   difieren entre modelos o bases, se arma una congelada por modelo o por base; en test se reporta solo la fila de
   cada familia que figura en `soporte_validacion.csv`.

## Alternativa: Windows nativo (sin WSL2)

No hay `tmux` y `rsync` no viene instalado. Sirve Git Bash para `scripts/tanda.sh` (con `python` del venv de
Windows) y `scp` o carpeta compartida para copiar. Si no, en PowerShell, por cada config y con la ventana abierta:

```powershell
$env:PYTHONPATH="src"; $env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python scripts\entrenar_pueblo.py --config configs\prod_e005.yaml --trabajos 3 --sin-copia *> runs\tanda\prod_e005.log
```

La reanudación es a mano (volver a correr las que no terminaron). Mismas precauciones del paso 7: suspensión en
"Nunca" y Windows Update en pausa.
