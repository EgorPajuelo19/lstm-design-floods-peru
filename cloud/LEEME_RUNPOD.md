# Entrenar E1 y E2 en RunPod (RTX 4090), paso a paso

Esta guía es para alguien que nunca usó RunPod. Cada bloque `bash` se copia y se pega en la terminal
del pod. Todo ocurre dentro de `/workspace`, el disco que se conserva aunque apagues el pod.

## 0. Qué vas a subir

Desde la laptop se suben **dos archivos** de la carpeta `cloud/`: `setup_runpod.sh` y `paquete_runpod.zip`
(~60–70 MB). El zip contiene:

- `data/processed/nh/`: las 104 series netCDF y los atributos;
- `src/` y `configs/` (base, e1, e2 y folds);
- `requirements_runpod.txt`;
- `cloud/`: estos scripts y esta guía.

No lleva `data/raw/`, `runs/` ni `results/`.

## 1. Crear el pod

1. En runpod.io, ve a **Pods → Deploy**.
2. GPU: **RTX 4090** (24 GB).
3. Plantilla: **RunPod PyTorch 2.x** (la oficial, con CUDA 12.x).
4. **Volume Disk: al menos 20 GB.** E2 guarda ~140–280 MB de muestras por corrida, unos 4 GB las 15.
   El *Container Disk* puede quedarse en su valor por defecto.
5. Pulsa **Deploy** y espera a que el pod diga *Running*.
6. Pulsa **Connect → Jupyter Lab** (puerto 8888). Se abre JupyterLab en el navegador.

## 2. Subir el paquete

1. En JupyterLab, en el panel de archivos de la izquierda, entra a `/workspace`.
2. Arrastra `paquete_runpod.zip` y `setup_runpod.sh` desde tu computadora a ese panel y espera a que
   terminen las barras de subida.
3. Abre una terminal: **File → New → Terminal**.

## 3. Instalar (unos 2–3 minutos)

```bash
cd /workspace
bash setup_runpod.sh paquete_runpod.zip
```

Qué hace el script:

1. Descomprime todo en `/workspace/proyecto`.
2. Revisa el torch de la plantilla. Si funciona con CUDA, **no reinstala torch ni numpy**, para evitar
   el problema de numpy del PROJECT_NOTES.md.
3. Instala NeuralHydrology 1.13 y lo que falte, sin tocar torch ni numpy.
4. Al final imprime las versiones y el nombre de la GPU.

Debes ver algo así:

```
torch          2.x.x+cu12x | CUDA 12.x ...
neuralhydrology 1.13.0
GPU            NVIDIA GeForce RTX 4090
netCDF         104 (deben ser 104)
```

Si dice **INCOMPATIBLE** o la GPU no aparece, borra el pod y créalo con otra plantilla PyTorch 2.x.

**Anota las versiones de torch y CUDA que imprime:** van en la metodología del artículo.

## 4. Prueba de humo (unos 3–5 minutos)

```bash
cd /workspace/proyecto
bash cloud/humo.sh
```

Entrena E1 durante 2 épocas en el grupo 0 y lo evalúa. Al final imprime el tiempo total; en la laptop
fueron 4.9 min, y en la 4090 debería ser menos. Si aparece `Traceback`, copia el error y no sigas.

## 5. Lanzar un experimento (3 procesos en paralelo)

```bash
cd /workspace/proyecto
bash cloud/lanzar_paralelo.sh configs/e1_nsepeak.yml e1 3
```

- Las 15 corridas se reparten en 3 procesos de 5 corridas cada uno: el proceso 0 hace la semilla 42,
  el 1 la semilla 43 y el 2 la semilla 44, en los 5 grupos.
- Usan `nohup`: **puedes cerrar el navegador** y siguen corriendo. El pod sí debe seguir encendido.
- Cada proceso escribe su log en `runs/e1_proc0.log`, `runs/e1_proc1.log` y `runs/e1_proc2.log`.

Para E2, cuando termine E1 o en otro pod:

```bash
bash cloud/lanzar_paralelo.sh configs/e2_cmal.yml e2 3
```

Lanzar E1 y E2 a la vez (6 procesos) puede quedarse sin memoria de la GPU o del sistema. Mejor
uno tras otro.

## 6. Vigilar

**GPU** (se actualiza cada 5 s; sal con `Ctrl+C`):

```bash
watch -n 5 nvidia-smi
```

En la tabla, fíjate en `GPU-Util` (lo ideal es 80–100 %), en `Memory-Usage` (3 procesos usan
pocos GB de los 24 disponibles) y en la lista de abajo, donde deben aparecer 3 procesos `python`.

**Avance del experimento:**

```bash
bash cloud/estado.sh e1
```

Muestra cuántas corridas terminaron (`x/15 entrenadas | y/15 evaluadas`), cuántos procesos siguen
vivos y la última línea de cada log.

**Log en vivo** (sal con `Ctrl+C`; el proceso sigue corriendo):

```bash
tail -f runs/e1_proc0.log
```

**RAM del sistema:** con `free -h`, la columna `available` debe quedar por encima de ~4 GB.

## 7. Cómo saber que terminó

Hay tres señales:

- `bash cloud/estado.sh e1` dice **`15/15 evaluadas`** y `>>> TERMINADO`.
- Cada log termina con `=== PROCESO TERMINADO <fecha> ===`.
- `nvidia-smi` ya no muestra procesos `python`.

Si un log dice `!!! FALLÓ e1_foldX_seedY`, mira el error en ese log y vuelve a lanzar el **mismo**
comando del paso 5. Las corridas ya terminadas se saltan, y solo se rehace la que falló.

## 8. Descargar los resultados

```bash
cd /workspace/proyecto
bash cloud/empaquetar_resultados.sh e1
```

Crea `resultados_e1.tar.gz` con, por cada corrida, `config.yml`, `output.log`, `test/`,
`model_epoch030.pt` y `train_data/`, más la tabla `results/tables/05_E1_spatial_cv_metrics.csv`
y los logs. No incluye los modelos intermedios.

En JupyterLab, clic derecho sobre `resultados_e1.tar.gz` → **Download**. En la laptop, descomprímelo en
la raíz del proyecto con PowerShell:

```powershell
tar -xzf resultados_e1.tar.gz
```

Así quedan `runs/e1_*` y la tabla donde el resto del código los espera.

## 9. Apagar el pod (importante: cobra por hora)

- **Stop**: deja de cobrar la GPU, pero el volumen sigue cobrando un poco y conservas `/workspace`.
- **Terminate**: borra todo. Hazlo solo después de descargar y revisar los `.tar.gz`.

## Notas

- Mismos hiperparámetros que la laptop: los scripts solo pasan `--base`, `--prefijo`, `--folds` y
  `--semillas`. Los YAML de cada corrida se regeneran en el pod con rutas relativas (POSIX).
- Con otra GPU y otra versión de torch, los números no salen idénticos bit a bit a los de la laptop
  (cuDNN no es determinista). Se compara con media ± desviación de 3 semillas, así que no afecta las
  conclusiones, pero el hardware se reporta en la metodología.
