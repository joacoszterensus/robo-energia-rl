#!/usr/bin/env bash
# Tanda de entrenamiento de producción en una máquina con GPU NVIDIA (#61, #43). Ver docs/tanda-gpu.md.
# Uso:
#   bash scripts/tanda.sh                          # las configs de CONFIGS, de a una
#   bash scripts/tanda.sh configs/prod_e005.yaml   # solo las que se pasan
#   TRABAJOS=4 bash scripts/tanda.sh               # procesos en paralelo por config (default 3)
#   bash scripts/tanda.sh configs/clasificador_prod_e005.yaml   # clasificador con soporte (#63), en CPU
# Cada config deja su log en runs/tanda/<config>.log y, al terminar bien, runs/tanda/<config>.hecho con la
# carpeta de la corrida. Si se corta, se vuelve a correr el mismo comando: saltea las hechas y la que quedó a
# medias empieza de nuevo en otra carpeta (la vieja no tiene corte_validacion.csv; borrarla). Una corrida de
# clasificador cortada es la que no tiene resumen.csv.
# Si una config falla, la tanda se corta: se arregla y se vuelve a lanzar el mismo comando.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # modo determinista de torch en CUDA (#64)

CONFIGS=(
  configs/prod_e005.yaml
  configs/prod_e000.yaml
  configs/prod_e020.yaml
  configs/prod_e005_gamma0.yaml
  configs/prod_e005_gamma0_semana.yaml
)
if [ "$#" -gt 0 ]; then
  CONFIGS=("$@")
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "Hay cambios sin commitear: las corridas quedarían marcadas dirty. Commitealos o descartalos." >&2
  exit 1
fi
mkdir -p runs/tanda

for config in "${CONFIGS[@]}"; do
  nombre="$(basename "$config" .yaml)"
  if [ -f "runs/tanda/$nombre.hecho" ]; then
    echo "$nombre: ya está en $(cat "runs/tanda/$nombre.hecho")"
    continue
  fi
  echo "$(date '+%F %T') $nombre: empieza"
  if [[ "$nombre" == clasificador_* ]]; then
    comando=(python scripts/entrenar_clasificador.py --config "$config" --sin-copia)  # CPU, sin --trabajos
  else
    comando=(python scripts/entrenar_pueblo.py --config "$config" --trabajos "${TRABAJOS:-3}" --sin-copia)
  fi
  "${comando[@]}" > "runs/tanda/$nombre.log" 2>&1
  corrida="$(grep -m1 '^Corrida: ' "runs/tanda/$nombre.log" | cut -d' ' -f2 || true)"
  if [ -z "$corrida" ]; then
    echo "$nombre: no se encontró la carpeta de la corrida en runs/tanda/$nombre.log" >&2
    exit 1
  fi
  echo "$corrida" > "runs/tanda/$nombre.hecho"
  echo "$(date '+%F %T') $nombre: terminó en $(cat "runs/tanda/$nombre.hecho")"
done
echo "Tanda completa."
