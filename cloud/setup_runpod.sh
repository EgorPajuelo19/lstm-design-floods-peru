#!/usr/bin/env bash
# Prepara el pod de RunPod (plantilla PyTorch, Linux) para entrenar E1/E2.
# Uso:  bash setup_runpod.sh [ruta/al/paquete_runpod.zip]     (por defecto /workspace/paquete_runpod.zip)
#
# 1. Descomprime el paquete en /workspace/proyecto (el disco /workspace persiste si se apaga el pod).
# 2. Revisa torch y CUDA de la plantilla. Si son compatibles, NO reinstala torch ni numpy.
# 3. Instala NeuralHydrology 1.13 sin dependencias y luego solo lo que falte, con torch y numpy congelados.
# 4. Imprime versiones y el nombre de la GPU.
set -euo pipefail

ZIP="${1:-/workspace/paquete_runpod.zip}"
DEST=/workspace/proyecto
PY=python

echo "=== 1/4 Descomprimiendo $ZIP en $DEST ==="
[ -f "$ZIP" ] || { echo "ERROR: no encuentro $ZIP. Súbelo a /workspace primero."; exit 1; }
mkdir -p "$DEST"
$PY -m zipfile -e "$ZIP" "$DEST"          # no depende de que exista el programa unzip
find "$DEST" -name "*.sh" -exec chmod +x {} \;
mkdir -p "$DEST/runs" "$DEST/results/tables"

echo "=== 2/4 Revisando torch y CUDA de la plantilla ==="
set +e          # aquí queremos leer el código de salida, no abortar
$PY - <<'EOF'
import sys
try:
    import torch, numpy
except ImportError as e:
    print("FALTA:", e); sys.exit(2)
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print(f"torch {torch.__version__} | CUDA de torch {torch.version.cuda} | numpy {numpy.__version__}")
print("cuda disponible:", torch.cuda.is_available())
if not torch.cuda.is_available() or v < (2, 0):
    print("INCOMPATIBLE"); sys.exit(3)
print("COMPATIBLE: no se reinstala torch ni numpy")
EOF
estado=$?
set -e
if [ $estado -ne 0 ]; then
    echo "torch de la plantilla no sirve (código $estado)."
    echo "Elige en RunPod una plantilla 'PyTorch 2.x' con CUDA 12.x y vuelve a ejecutar este script."
    echo "(No se reinstala torch automáticamente: rompería numpy, ver PROJECT_NOTES.md.)"
    exit 1
fi

echo "=== 3/4 Instalando NeuralHydrology 1.13 y dependencias que falten ==="
# Congelar las versiones exactas de torch y numpy: si algún paquete quisiera cambiarlas, pip falla en vez
# de reemplazarlas en silencio.
$PY -c "import torch, numpy; print(f'torch=={torch.__version__}'); print(f'numpy=={numpy.__version__}')" > /tmp/congelar.txt
cat /tmp/congelar.txt
$PY -m pip install --quiet --no-deps "neuralhydrology==1.13.0"
$PY -m pip install --quiet -c /tmp/congelar.txt -r "$DEST/requirements_runpod.txt"

echo "=== 4/4 Versiones ==="
cd "$DEST"
$PY - <<'EOF'
import importlib.metadata as md
import torch, numpy, pandas, scipy, xarray
print("python        ", __import__("sys").version.split()[0])
print("torch         ", torch.__version__, "| CUDA", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
print("numpy         ", numpy.__version__)
print("pandas        ", pandas.__version__)
print("scipy         ", scipy.__version__)
print("xarray        ", xarray.__version__)
print("neuralhydrology", md.version("neuralhydrology"))
print("GPU           ", torch.cuda.get_device_name(0))
# Comprobación rápida de que el proyecto importa bien (incluida la pérdida propia de E1)
from src.perdidas import registrar; registrar()
import pandas as pd; pd.date_range("2000-01-01", periods=3)   # el segfault de numpy aparecía aquí
n_nc = len(list(__import__("pathlib").Path("data/processed/nh/time_series").glob("*.nc")))
print("netCDF        ", n_nc, "(deben ser 104)")
EOF
echo "Listo. Siguiente paso: cd $DEST && bash cloud/humo.sh"
