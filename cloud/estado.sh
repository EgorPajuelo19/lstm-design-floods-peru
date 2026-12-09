#!/usr/bin/env bash
# Muestra cuántas corridas de un experimento terminaron y qué hacen los procesos.
# Uso (desde /workspace/proyecto):  bash cloud/estado.sh e1
cd "$(dirname "$0")/.."
PREFIJO="${1:?Falta el prefijo, p. ej. e1}"

listas=$(ls runs/${PREFIJO}_fold*_seed*_*/model_epoch030.pt 2>/dev/null | wc -l)
evaluadas=$(ls runs/${PREFIJO}_fold*_seed*_*/test/model_epoch030/test_metrics.csv 2>/dev/null | wc -l)
vivos=$(pgrep -fc "src.entrenar_cv --base .* --prefijo ${PREFIJO} " || true)
echo "Experimento ${PREFIJO}: ${listas}/15 entrenadas | ${evaluadas}/15 evaluadas | procesos python activos: ${vivos}"
for log in runs/${PREFIJO}_proc*.log; do
    [ -f "$log" ] || continue
    # Última línea útil del log (las barras de progreso usan \r)
    ultima=$(tr '\r' '\n' < "$log" | grep -v '^\s*$' | tail -1 | cut -c1-110)
    echo "  $(basename "$log"): $ultima"
done
if [ "$evaluadas" -eq 15 ]; then
    echo ">>> TERMINADO: ya puedes ejecutar  bash cloud/empaquetar_resultados.sh ${PREFIJO}"
fi
