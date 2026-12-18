#!/usr/bin/env bash
# Barrido de sensibilidad (#81): duración del robo y volumen de denuncias, con modelos entrenados.
# Uso:
#   bash scripts/sensibilidad.sh                                # las seis variantes
#   bash scripts/sensibilidad.sh sens_dura_larga prod_e005      # solo las que se pasan
#   TRABAJOS=2 bash scripts/sensibilidad.sh                     # procesos en paralelo por entrenamiento (default 3)
# Genera los historiales que falten y, por variante, corre IQL con γ = 0,98, IQL con γ = 0 y los clasificadores.
# Cada corrida deja su log en runs/sensibilidad/<variante>__<config>.log y, al terminar bien, un .hecho con su carpeta.
# Si se corta, se vuelve a lanzar el mismo comando: saltea las hechas y empieza de nuevo la que quedó a medias.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # modo determinista de torch en CUDA (#64)

VARIANTES=(prod_e005 sens_dura_larga sens_dura_corta sens_den_actual sens_den_media sens_den_nula)
if [ "$#" -gt 0 ]; then
  VARIANTES=("$@")
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "Hay cambios sin commitear: las corridas quedarían marcadas dirty. Commitealos o descartalos." >&2
  exit 1
fi
mkdir -p runs/sensibilidad

config_de_historial() {
  case "$1" in
    prod_e005) echo configs/historial_produccion.yaml ;;
    sens_den_*) echo configs/historial_sens_denuncias.yaml ;;
    *) echo "configs/historial_$1.yaml" ;;
  esac
}

for variante in "${VARIANTES[@]}"; do
  historial="data/processed/historial/$variante"
  if [ ! -f "$historial/manifiesto.yaml" ]; then
    echo "$(date '+%F %T') $variante: genera el historial"
    python scripts/generar_historial.py --config "$(config_de_historial "$variante")" --variantes "$variante" \
      --sobrescribir > "runs/sensibilidad/$variante.historial.log" 2>&1
  fi
  for config in sens_iql_gamma098 sens_iql_gamma0 sens_clasificador; do
    nombre="${variante}__${config}"
    if [ -f "runs/sensibilidad/$nombre.hecho" ]; then
      echo "$nombre: ya está en $(cat "runs/sensibilidad/$nombre.hecho")"
      continue
    fi
    echo "$(date '+%F %T') $nombre: empieza"
    if [ "$config" = sens_clasificador ]; then
      comando=(python scripts/entrenar_clasificador.py)
    else
      comando=(python scripts/entrenar_pueblo.py --trabajos "${TRABAJOS:-3}")
    fi
    "${comando[@]}" --config "configs/$config.yaml" --historial "$historial" --sin-copia \
      > "runs/sensibilidad/$nombre.log" 2>&1
    corrida="$(grep -m1 '^Corrida: ' "runs/sensibilidad/$nombre.log" | cut -d' ' -f2 || true)"
    if [ -z "$corrida" ]; then
      echo "$nombre: no se encontró la carpeta de la corrida en el log" >&2
      exit 1
    fi
    echo "$corrida" > "runs/sensibilidad/$nombre.hecho"
    echo "$(date '+%F %T') $nombre: terminó en $corrida"
  done
done
echo "Barrido completo."
