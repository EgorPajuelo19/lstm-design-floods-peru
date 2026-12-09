#!/usr/bin/env bash
# Lanza N procesos simultáneos en la misma GPU que se reparten las 15 corridas (5 grupos × 3 semillas)
# de un experimento. Cada proceso entrena sus corridas una tras otra y escribe su propio log.
#
# Uso (desde /workspace/proyecto):
#     bash cloud/lanzar_paralelo.sh configs/e1_nsepeak.yml e1 3
#     bash cloud/lanzar_paralelo.sh configs/e2_cmal.yml    e2 3
#
# - nohup + '&': los procesos siguen aunque cierres el navegador o la terminal.
# - Reanudable: si se corta, vuelve a lanzar el mismo comando; las corridas con model_epoch030.pt se saltan
#   (solo se re-evalúan).
# - Mismos hiperparámetros que la laptop: solo se pasan --base, --prefijo, --folds y --semillas.
# - La tabla results/tables/05_<PREFIJO>_spatial_cv_metrics.csv se rehace completa tras cada corrida.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${1:?Falta la plantilla, p. ej. configs/e1_nsepeak.yml}"
PREFIJO="${2:?Falta el prefijo, p. ej. e1}"
N="${3:-3}"
[ -f "$BASE" ] || { echo "ERROR: no existe $BASE"; exit 1; }
mkdir -p runs results/tables

# Las 15 corridas en el mismo orden que en la laptop (grupo -> semilla)
CORRIDAS=()
for f in 0 1 2 3 4; do
    for s in 42 43 44; do
        CORRIDAS+=("$f $s")
    done
done

echo "Experimento $PREFIJO ($BASE): ${#CORRIDAS[@]} corridas en $N procesos"
for ((p = 0; p < N; p++)); do
    # Reparto alterno: el proceso p toma las corridas p, p+N, p+2N...
    mias=()
    for ((i = p; i < ${#CORRIDAS[@]}; i += N)); do
        mias+=("${CORRIDAS[$i]}")
    done
    LOG="runs/${PREFIJO}_proc${p}.log"
    lista=$(printf '%s;' "${mias[@]}")
    echo "  proceso $p -> ${#mias[@]} corridas [${lista%;}] | log: $LOG"
    nohup bash -c '
        IFS=";" read -ra pares <<< "$3"
        for par in "${pares[@]}"; do
            [ -z "$par" ] && continue
            read -r f s <<< "$par"
            python -u -m src.entrenar_cv --base "$1" --prefijo "$2" --folds "$f" --semillas "$s" \
                || echo "!!! FALLÓ ${2}_fold${f}_seed${s} (se sigue con la siguiente)"
        done
        echo "=== PROCESO TERMINADO $(date "+%Y-%m-%d %H:%M") ==="
    ' _ "$BASE" "$PREFIJO" "$lista" > "$LOG" 2>&1 &
    sleep 20   # escalonar el arranque: la carga de datos usa mucha CPU y RAM al principio
done

echo ""
echo "Lanzados. Vigila con:   nvidia-smi        y   bash cloud/estado.sh $PREFIJO"
echo "Log de un proceso:      tail -f runs/${PREFIJO}_proc0.log"
