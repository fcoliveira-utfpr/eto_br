"""Estilo comum das figuras: cores, fontes, nomes dos cenários e gravação em PNG (300 dpi)."""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
RAIZ = Path(__file__).resolve().parents[1]
DADOS, FIG = RAIZ / "dados", RAIZ / "figures"
sys.path.insert(0, str(RAIZ / "scripts"))

AZUL, LARANJA, VERDE, AMARELO, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TINTA, TINTA2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("azul", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SEQ2 = LinearSegmentedColormap.from_list("laranja", ["#fef3ec", "#fbcfb4", "#f47230", "#b5440f", "#6b2506"])
DIV = LinearSegmentedColormap.from_list("div", ["#a82527", "#ec4647", "#f5a9a6", "#efefef", "#9dc8f7", "#257de0", "#0f4a96"])

CENARIOS = {"T": "Temperature", "T+RH": "Temperature and humidity", "T+RH+u2": "Temperature, humidity and wind",
            "T+Rs": "Temperature and radiation", "T+RH+Rs": "Temperature, humidity and radiation",
            "T+RH+u2+Rs": "All variables"}
CURTO = {"T": "T", "T+RH": "T + RH", "T+RH+u2": "T + RH + u₂", "T+Rs": "T + Rs", "T+RH+Rs": "T + RH + Rs",
         "T+RH+u2+Rs": "All"}
MESES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8,
    "axes.labelcolor": TINTA2, "text.color": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": EIXO, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRADE,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "legend.fontsize": 7.5,
    "savefig.facecolor": "white", "mathtext.default": "regular"})


def num(v, casas=2):
    """Número com sinal de menos tipográfico."""
    return f"{v:.{casas}f}".replace("-", "−")


def eixo_num(eixo, casas=1):
    eixo.set_major_formatter(lambda v, _: num(v, casas))


def salvar(fig, nome):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nome}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(nome, flush=True)


def mapa_calor(ax, tabela, cmap, casas=2, vmin=None, vmax=None, cor=None):
    """Mapa de calor anotado. `cor` (opcional) define o tom; o texto mostra sempre `tabela`."""
    c = tabela if cor is None else cor
    im = ax.pcolormesh(c.to_numpy(float)[::-1], cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=1.5)
    for i, linha in enumerate(tabela.to_numpy(float)[::-1]):
        for j, v in enumerate(linha):
            if v == v:
                r, g, b, _ = im.cmap(im.norm(c.to_numpy(float)[::-1][i, j]))
                claro = 0.299 * r + 0.587 * g + 0.114 * b > 0.55
                ax.text(j + .5, i + .5, num(v, casas), ha="center", va="center", fontsize=7, color=TINTA if claro else "white")
    ax.set_xticks([x + .5 for x in range(tabela.shape[1])], tabela.columns)
    ax.set_yticks([y + .5 for y in range(tabela.shape[0])], tabela.index[::-1])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im
