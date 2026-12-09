#!/usr/bin/env bash
# Prueba de humo en RunPod: 2 épocas de E1, grupo 0, semilla 42. Imprime el tiempo total.
# Referencia: en la laptop (RTX 4060) tomó 4.9 min, entrenamiento + evaluación.
# Uso (desde /workspace/proyecto):  bash cloud/humo.sh
set -euo pipefail
cd "$(dirname "$0")/.."

inicio=$(date +%s)
python -u -m src.entrenar_cv --base configs/e1_nsepeak.yml --prefijo humo_e1 \
       --folds 0 --semillas 42 --epocas 2 2>&1 | tee runs/humo_e1.log
fin=$(date +%s)

seg=$((fin - inicio))
echo ""
echo "=== Prueba de humo terminada en $((seg / 60)) min $((seg % 60)) s (laptop: 4.9 min) ==="
echo "Métricas de prueba (2 épocas, no comparables con 30): results/tables/05_HUMO_E1_spatial_cv_metrics.csv"
