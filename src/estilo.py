"""Estilo común de figuras de revista (Elsevier / MDPI).

- Ancho: 90 mm (1 columna) o 190 mm (2 columnas).
- Fuente sans-serif de 8 pt (rótulos y ejes) a 9 pt (títulos de panel); nada por debajo de 7.5 pt.
- Colores por método: paleta Okabe–Ito (apta para daltónicos), la MISMA en todas las figuras.
- Vertientes: paleta "muted" de Paul Tol (también apta para daltónicos), distinta de la de métodos.
- Salida: PDF vectorial (fuentes incrustadas como TrueType) y PNG a 600 dpi.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
UNA_COL = 90 * MM
DOS_COL = 190 * MM

COLOR_METODO = {
    "Observed": "#000000",
    "Base LSTM": "#0072B2",
    "E1 nsepeak": "#56B4E9",
    "E2 CMAL mean": "#CC79A7",
    "E2 CMAL median": "#009E73",
    "E2 CMAL q-CV": "#F0E442",
    "Donor: nearest": "#E69F00",
    "Donor: most similar": "#D55E00",
    "flow_sim": "#999999",
}
COLOR_REGION = {"Pacific": "#882255", "Atlantic": "#44AA99", "Titicaca": "#DDCC77"}
MARCA_REGION = {"Pacific": "o", "Atlantic": "s", "Titicaca": "^"}

# Nombre corto (figuras) de cada método de las tablas
CORTO = {
    "Base LSTM (ensemble)": "Base LSTM",
    "E1 nsepeak (ensemble)": "E1 nsepeak",
    "E2 CMAL mean (ensemble)": "E2 CMAL mean",
    "E2 CMAL median (ensemble)": "E2 CMAL median",
    "E2 CMAL quantile q-CV (ensemble)": "E2 CMAL q-CV",
    "Donor: nearest": "Donor: nearest",
    "Donor: most similar": "Donor: most similar",
    "LSTM ensemble": "Base LSTM",
    "flow_sim (gauged reference)": "flow_sim",
}


def aplicar():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def guardar(fig, carpeta, nombre):
    """Guarda <nombre>.pdf (vectorial) y <nombre>.png (600 dpi)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    # dpi=600 solo afecta a las partes en mapa de bits del PDF (imshow, barras de color): ASCE pide >= 300 dpi
    fig.savefig(carpeta / f"{nombre}.pdf", dpi=600)
    fig.savefig(carpeta / f"{nombre}.png", dpi=600)
    plt.close(fig)


def etiqueta_panel(ax, letra, x=-0.02, y=1.02):
    ax.text(x, y, f"({letra})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
