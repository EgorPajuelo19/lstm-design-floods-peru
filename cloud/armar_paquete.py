"""Arma cloud/paquete_runpod.zip con lo mínimo para entrenar E1/E2 en RunPod (Linux).

Incluye: data/processed/nh/, src/*.py, configs/{base_lstm,e1_nsepeak,e2_cmal}.yml, configs/folds/,
requirements_runpod.txt (en la raíz del zip) y cloud/ (scripts y guía).
Excluye: data/raw/, runs/, results/, configs/runs/ (se regeneran en el pod) y __pycache__.

Los archivos de texto se guardan con finales de línea Unix (LF) para que bash no falle en Linux,
y todas las rutas dentro del zip usan '/'.

Uso (desde la raíz del proyecto):  python cloud/armar_paquete.py
"""
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "cloud" / "paquete_runpod.zip"
TEXTO = {".py", ".sh", ".yml", ".yaml", ".txt", ".md", ".csv"}


def archivos():
    yield from sorted((RAIZ / "data" / "processed" / "nh").rglob("*"))
    yield from sorted((RAIZ / "src").glob("*.py"))
    for nombre in ["base_lstm.yml", "e1_nsepeak.yml", "e2_cmal.yml"]:
        yield RAIZ / "configs" / nombre
    yield from sorted((RAIZ / "configs" / "folds").glob("*.txt"))
    for p in sorted((RAIZ / "cloud").iterdir()):
        if p.suffix in {".sh", ".md", ".txt"}:
            yield p


def main():
    n, bytes_ = 0, 0
    with zipfile.ZipFile(SALIDA, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in archivos():
            if p.is_dir() or "__pycache__" in p.parts:
                continue
            nombre = p.relative_to(RAIZ).as_posix()
            if p.suffix in TEXTO:
                datos = p.read_bytes().replace(b"\r\n", b"\n")
                z.writestr(nombre, datos)
            else:
                z.write(p, nombre)
            n += 1
            bytes_ += p.stat().st_size
        # requirements en la raíz, donde lo busca setup_runpod.sh
        req = (RAIZ / "cloud" / "requirements_runpod.txt").read_bytes().replace(b"\r\n", b"\n")
        z.writestr("requirements_runpod.txt", req)
    print(f"{SALIDA.name}: {n + 1} archivos, {bytes_ / 2**20:.1f} MB sin comprimir, "
          f"{SALIDA.stat().st_size / 2**20:.1f} MB comprimido")


if __name__ == "__main__":
    main()
