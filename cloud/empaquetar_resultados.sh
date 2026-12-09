#!/usr/bin/env bash
# Comprime los resultados de un experimento para descargarlos:
#   runs/<prefijo>_*/config.yml, output.log, test/, model_epoch030.pt y train_data/ (el escalador
#   train_data_scaler.yml hace falta para volver a evaluar el modelo en la laptop),
#   más la tabla results/tables/05_<PREFIJO>_spatial_cv_metrics.csv y los logs de los procesos.
#   NO incluye los .pt intermedios (época 5, 10...) ni los estados del optimizador.
# Uso (desde /workspace/proyecto):  bash cloud/empaquetar_resultados.sh e1
set -euo pipefail
cd "$(dirname "$0")/.."
PREFIJO="${1:?Falta el prefijo, p. ej. e1}"
SALIDA="resultados_${PREFIJO}.tar.gz"
MAYUS=$(echo "$PREFIJO" | tr '[:lower:]' '[:upper:]')

python -m src.entrenar_cv --prefijo "$PREFIJO" --solo_unir      # tabla final completa

LISTA=$(mktemp)
for run in runs/${PREFIJO}_fold*_seed*_*/; do
    run=${run%/}
    for f in config.yml output.log model_epoch030.pt; do
        [ -e "$run/$f" ] && echo "$run/$f" >> "$LISTA"
    done
    for d in test train_data; do
        [ -d "$run/$d" ] && echo "$run/$d" >> "$LISTA"
    done
done
ls runs/${PREFIJO}_proc*.log 2>/dev/null >> "$LISTA" || true
[ -f "results/tables/05_${MAYUS}_spatial_cv_metrics.csv" ] && \
    echo "results/tables/05_${MAYUS}_spatial_cv_metrics.csv" >> "$LISTA"

n_runs=$(ls -d runs/${PREFIJO}_fold*_seed*_*/ 2>/dev/null | wc -l)
tar -czf "$SALIDA" -T "$LISTA"
rm -f "$LISTA"
echo "Creado $(pwd)/$SALIDA ($(du -h "$SALIDA" | cut -f1)) con $n_runs carpetas de corridas."
echo "Descárgalo desde JupyterLab (clic derecho -> Download) y descomprímelo en la raíz del proyecto de la laptop."
